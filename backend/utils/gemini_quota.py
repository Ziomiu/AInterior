from datetime import datetime, timedelta, timezone
import logging
import os

from fastapi import HTTPException
from pymongo import ReturnDocument

from database.mongo import db

logger = logging.getLogger(__name__)
usage_collection = db["gemini_daily_usage"]
_INDEX_CREATED = False


def get_admin_api_key() -> str:
    return (os.getenv("GEMINI_ADMIN_API_KEY") or "").strip()


def _parse_non_negative_int(name: str, default: int) -> int:
    raw = (os.getenv(name) or "").strip()
    if not raw:
        return default
    try:
        return max(0, int(raw))
    except ValueError:
        logger.warning("Invalid integer for %s; falling back to %d", name, default)
        return default


def get_admin_daily_limit() -> int:
    return _parse_non_negative_int("GEMINI_ADMIN_DAILY_LIMIT", 20)


def get_admin_per_user_daily_limit() -> int:
    return _parse_non_negative_int("GEMINI_ADMIN_PER_USER_DAILY_LIMIT", 5)


def _today_utc() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _next_reset_utc() -> str:
    now = datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return tomorrow.isoformat()


def _seconds_until_reset() -> int:
    now = datetime.now(timezone.utc)
    tomorrow = (now + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
    return max(1, int((tomorrow - now).total_seconds()))


async def _ensure_ttl_index() -> None:
    global _INDEX_CREATED
    if _INDEX_CREATED:
        return
    await usage_collection.create_index("expires_at", expireAfterSeconds=0)
    _INDEX_CREATED = True


async def get_quota_status(user_id: str) -> dict:
    configured = bool(get_admin_api_key())
    global_limit = get_admin_daily_limit()
    user_limit = get_admin_per_user_daily_limit()
    day = _today_utc()

    if not configured or global_limit <= 0 or user_limit <= 0:
        return {
            "admin_key_configured": configured,
            "admin_quota_enabled": False,
            "admin_daily_limit": global_limit,
            "admin_per_user_daily_limit": user_limit,
            "admin_used_today": 0,
            "admin_remaining_today": 0,
            "user_used_today": 0,
            "user_remaining_today": 0,
            "resets_at_utc": _next_reset_utc(),
        }

    global_doc = await usage_collection.find_one({"_id": f"global:{day}"})
    user_doc = await usage_collection.find_one({"_id": f"user:{day}:{user_id}"})
    global_used = int((global_doc or {}).get("count", 0))
    user_used = int((user_doc or {}).get("count", 0))

    return {
        "admin_key_configured": True,
        "admin_quota_enabled": True,
        "admin_daily_limit": global_limit,
        "admin_per_user_daily_limit": user_limit,
        "admin_used_today": global_used,
        "admin_remaining_today": max(0, global_limit - global_used),
        "user_used_today": user_used,
        "user_remaining_today": max(0, user_limit - user_used),
        "resets_at_utc": _next_reset_utc(),
    }


async def _try_increment(doc_id: str, limit: int, day: str) -> bool:
    expires_at = datetime.now(timezone.utc) + timedelta(days=14)
    # First ensure the document exists with count=0 without racing on duplicate key errors.
    await usage_collection.update_one(
        {"_id": doc_id},
        {"$setOnInsert": {"count": 0, "day": day, "expires_at": expires_at}},
        upsert=True,
    )
    updated = await usage_collection.find_one_and_update(
        {"_id": doc_id, "count": {"$lt": limit}},
        {"$inc": {"count": 1}},
        return_document=ReturnDocument.AFTER,
    )
    return updated is not None


async def reserve_admin_quota(user_id: str) -> str:
    if not get_admin_api_key():
        raise HTTPException(
            status_code=503,
            detail="Server Gemini API key is not configured. Provide your own key instead.",
        )

    global_limit = get_admin_daily_limit()
    user_limit = get_admin_per_user_daily_limit()
    if global_limit <= 0 or user_limit <= 0:
        raise HTTPException(
            status_code=429,
            detail="Server Gemini daily quota is disabled.",
        )

    await _ensure_ttl_index()
    day = _today_utc()
    retry_after = str(_seconds_until_reset())

    global_id = f"global:{day}"
    user_id_key = f"user:{day}:{user_id}"

    if not await _try_increment(global_id, global_limit, day):
        raise HTTPException(
            status_code=429,
            detail="Daily server Gemini API limit has been reached. Try again tomorrow or use your own API key.",
            headers={"Retry-After": retry_after},
        )

    if not await _try_increment(user_id_key, user_limit, day):
        await usage_collection.update_one(
            {"_id": global_id, "count": {"$gt": 0}},
            {"$inc": {"count": -1}},
        )
        raise HTTPException(
            status_code=429,
            detail="Your daily quota for the server Gemini API key has been reached. Use your own API key or try again tomorrow.",
            headers={"Retry-After": retry_after},
        )

    return day


async def refund_admin_quota(user_id: str, day: str) -> None:
    try:
        await usage_collection.update_one(
            {"_id": f"global:{day}", "count": {"$gt": 0}},
            {"$inc": {"count": -1}},
        )
        await usage_collection.update_one(
            {"_id": f"user:{day}:{user_id}", "count": {"$gt": 0}},
            {"$inc": {"count": -1}},
        )
    except Exception:
        logger.warning("Failed to refund Gemini daily quota for day=%s", day)
