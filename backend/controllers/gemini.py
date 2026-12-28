import asyncio
import base64
import binascii
from io import BytesIO
import logging
import os
import re

from fastapi import APIRouter, Depends, Header, HTTPException
from fastapi.responses import JSONResponse
import httpx
from PIL import Image, ImageOps

from schemas.gemini import (
    GEMINI_ASPECT_RATIOS,
    GEMINI_IMAGE_MODELS,
    GEMINI_IMAGE_SIZES,
    GeminiGenerateRequest,
)
from utils import gemini_quota
from utils.auth_helpers import get_current_user
from utils.saving_images_helpers import save_image_record

gemini_router = APIRouter()
logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
_MAX_IMAGE_BYTES = 5 * 1024 * 1024
_MAX_IMAGE_SIDE = 4096
_MAX_KEY_LENGTH = 256
_KEY_PATTERN = re.compile(r"^[A-Za-z0-9._\-]{16,256}$")
_NO_STORE_HEADERS = {"Cache-Control": "no-store"}


def _get_timeout_seconds() -> float:
    raw = (os.getenv("GEMINI_REQUEST_TIMEOUT_SECONDS") or "").strip()
    try:
        return max(10.0, min(300.0, float(raw))) if raw else 120.0
    except ValueError:
        return 120.0


def _redact(text: str, secret: str) -> str:
    safe = (text or "")[:300]
    if secret:
        safe = safe.replace(secret, "[REDACTED]")
    return safe


def _validate_api_key_header(raw_key: str | None) -> str:
    key = (raw_key or "").strip()
    if not key:
        raise HTTPException(
            status_code=400,
            detail="Missing Gemini API key in X-Gemini-Api-Key header.",
        )
    if len(key) > _MAX_KEY_LENGTH or not _KEY_PATTERN.fullmatch(key):
        raise HTTPException(
            status_code=400,
            detail="Invalid Gemini API key format.",
        )
    return key


def _decode_and_normalize_image(data: str, field_name: str) -> tuple[str, str]:
    """Validate base64 image payload and return (normalized_png_base64, 'image/png')."""
    if "," in data and data.lstrip().startswith("data:image/"):
        data = data.split(",", 1)[1]
    try:
        raw = base64.b64decode(data, validate=True)
        if len(raw) > _MAX_IMAGE_BYTES:
            raise HTTPException(status_code=413, detail=f"{field_name} must be at most 5 MB")
        with Image.open(BytesIO(raw)) as img:
            if max(img.size) > _MAX_IMAGE_SIDE or img.width * img.height > 16_777_216:
                raise HTTPException(status_code=413, detail=f"{field_name} dimensions exceed the limit")
            img = ImageOps.exif_transpose(img).convert("RGB")
            buf = BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii"), "image/png"
    except HTTPException:
        raise
    except (binascii.Error, ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=400, detail=f"Invalid {field_name}") from exc


def _build_instruction(req: GeminiGenerateRequest) -> str:
    user_prompt = (req.prompt or "").strip()
    neg = (req.negative_prompt or "").strip()
    avoid_clause = f" Avoid: {neg}." if neg else ""

    if req.mode == "furniture-replace":
        if req.reference_image_base64:
            ref_label = f' "{req.reference_name.strip()}"' if (req.reference_name or "").strip() else ""
            base = (
                "Edit the first image (the room photo). "
                "The second image is a binary mask where white pixels mark the exact region to replace "
                "and black pixels must remain unchanged. "
                f"Replace the object inside the white masked region with the furniture item{ref_label} "
                "shown in the third image (product reference). "
                "Match the room's camera perspective, lighting direction, shadows, floor contact, and scale realistically. "
                "Keep all unmasked areas of the room identical."
            )
            if user_prompt:
                base += f" Additional instructions: {user_prompt}."
            return base + avoid_clause
        return (
            "Edit the first image (the room photo). "
            "The second image is a binary mask where white pixels mark the exact region to replace "
            "and black pixels must remain unchanged. "
            f"Replace the object inside the white masked region with: {user_prompt}. "
            "Match the room's camera perspective, lighting direction, shadows, floor contact, and scale realistically. "
            "Keep all unmasked areas of the room identical."
            + avoid_clause
        )

    if req.mode == "inpainting":
        return (
            "Edit the first image using the second image as a binary mask (white pixels indicate the area to edit, "
            "black pixels must stay unchanged). "
            f"Change only the white masked region to: {user_prompt}. "
            "Preserve perspective, lighting, and surrounding pixels seamlessly."
            + avoid_clause
        )

    if req.mode == "image-to-image":
        return f"Transform the provided image according to these instructions: {user_prompt}.{avoid_clause}"

    return f"{user_prompt}{avoid_clause}"


def _build_generate_payload(
    req: GeminiGenerateRequest,
    normalized_image: str | None = None,
    normalized_mask: str | None = None,
    normalized_ref: str | None = None,
) -> dict:
    parts: list[dict] = []
    if normalized_image:
        parts.append({"inlineData": {"mimeType": "image/png", "data": normalized_image}})
    if normalized_mask:
        parts.append({"inlineData": {"mimeType": "image/png", "data": normalized_mask}})
    if normalized_ref:
        parts.append({"inlineData": {"mimeType": "image/png", "data": normalized_ref}})
    parts.append({"text": _build_instruction(req)})

    model_info = GEMINI_IMAGE_MODELS[req.model]
    image_config: dict[str, str] = {"aspectRatio": req.aspect_ratio}
    if model_info.get("supports_image_size"):
        image_config["imageSize"] = req.image_size

    # Avoid temperature/topP/topK here; native Gemini image models can return HTTP 400 with them.
    return {
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {
            "responseModalities": ["TEXT", "IMAGE"],
            "imageConfig": image_config,
        },
    }


def _extract_gemini_output(payload: dict) -> tuple[str, int, int, str]:
    """Extract first generated image as PNG base64 plus dimensions and any text note."""
    candidates = payload.get("candidates") or []
    if not candidates:
        block_reason = ((payload.get("promptFeedback") or {}).get("blockReason") or "").strip()
        if block_reason:
            raise HTTPException(
                status_code=400,
                detail=f"Gemini refused the prompt (reason: {block_reason}).",
            )
        raise HTTPException(status_code=502, detail="Gemini returned no candidates.")

    first = candidates[0]
    finish_reason = (first.get("finishReason") or "").strip()
    parts = ((first.get("content") or {}).get("parts")) or []
    image_b64 = None
    notes: list[str] = []

    for part in parts:
        if not isinstance(part, dict):
            continue
        if isinstance(part.get("text"), str) and part["text"].strip():
            notes.append(part["text"].strip())
        inline = part.get("inlineData") or part.get("inline_data")
        if isinstance(inline, dict) and isinstance(inline.get("data"), str) and image_b64 is None:
            image_b64 = inline["data"]

    if not image_b64:
        if finish_reason and finish_reason not in ("STOP", "MAX_TOKENS"):
            raise HTTPException(
                status_code=400,
                detail=f"Gemini did not return an image (finish reason: {finish_reason}).",
            )
        raise HTTPException(
            status_code=502,
            detail="Gemini response did not include an image.",
        )

    try:
        raw = base64.b64decode(image_b64, validate=True)
        with Image.open(BytesIO(raw)) as img:
            img = img.convert("RGB")
            width, height = img.size
            buf = BytesIO()
            img.save(buf, format="PNG")
            return base64.b64encode(buf.getvalue()).decode("ascii"), width, height, "\n".join(notes)[:1000]
    except (binascii.Error, ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(status_code=502, detail="Gemini returned an invalid image payload.") from exc


def _map_upstream_error(response: httpx.Response, api_key: str) -> HTTPException:
    upstream_msg = ""
    try:
        data = response.json()
        err = data.get("error") or {}
        if isinstance(err, dict):
            upstream_msg = str(err.get("message") or "")
    except ValueError:
        upstream_msg = response.text or ""
    safe_msg = _redact(upstream_msg, api_key)

    status = response.status_code
    if status in (401, 403):
        return HTTPException(
            status_code=401,
            detail="Gemini API key was rejected or lacks permission for this model.",
        )
    if status == 429:
        return HTTPException(
            status_code=429,
            detail="Gemini API rate limit or quota exceeded. Please try again later.",
        )
    if status == 400:
        detail = f"Gemini rejected the request: {safe_msg}" if safe_msg else "Gemini rejected the request."
        return HTTPException(status_code=400, detail=detail)
    if status == 404:
        return HTTPException(
            status_code=404,
            detail="The selected Gemini model is unavailable for this API key.",
        )
    return HTTPException(
        status_code=502,
        detail="Upstream Gemini API error. Please try again later.",
    )


@gemini_router.get("/status")
async def gemini_status(current_user: dict = Depends(get_current_user)):
    quota = await gemini_quota.get_quota_status(str(current_user["_id"]))
    return JSONResponse(
        content={
            "models": list(GEMINI_IMAGE_MODELS.values()),
            "aspect_ratios": list(GEMINI_ASPECT_RATIOS),
            "image_sizes": list(GEMINI_IMAGE_SIZES),
            "quota": quota,
            "terms_url": "https://ai.google.dev/gemini-api/terms",
            "ai_studio_url": "https://aistudio.google.com/apikey",
        },
        headers=_NO_STORE_HEADERS,
    )


@gemini_router.post("/check-key")
async def check_gemini_key(
    current_user: dict = Depends(get_current_user),
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
):
    api_key = _validate_api_key_header(x_gemini_api_key)
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(15.0, connect=5.0)) as client:
            response = await client.get(
                f"{GEMINI_API_BASE}/models",
                params={"pageSize": 1},
                headers={"x-goog-api-key": api_key},
            )
    except httpx.TimeoutException as exc:
        raise HTTPException(status_code=504, detail="Timed out contacting Gemini API.") from exc
    except httpx.RequestError as exc:
        raise HTTPException(status_code=502, detail="Could not reach Gemini API.") from exc

    if not response.is_success:
        raise _map_upstream_error(response, api_key)

    return JSONResponse(content={"valid": True}, headers=_NO_STORE_HEADERS)


@gemini_router.post("/generate")
async def generate_with_gemini(
    req: GeminiGenerateRequest,
    current_user: dict = Depends(get_current_user),
    x_gemini_api_key: str | None = Header(default=None, alias="X-Gemini-Api-Key"),
):
    user_id = str(current_user["_id"])
    reserved_day: str | None = None

    if req.use_admin_key:
        api_key = gemini_quota.get_admin_api_key()
        reserved_day = await gemini_quota.reserve_admin_quota(user_id)
        key_source = "admin"
    else:
        api_key = _validate_api_key_header(x_gemini_api_key)
        key_source = "byok"

    normalized_image = None
    normalized_mask = None
    normalized_ref = None
    if req.image_base64:
        normalized_image, _ = await asyncio.to_thread(
            _decode_and_normalize_image, req.image_base64, "image"
        )
    if req.mask_base64:
        normalized_mask, _ = await asyncio.to_thread(
            _decode_and_normalize_image, req.mask_base64, "mask"
        )
    if req.reference_image_base64:
        normalized_ref, _ = await asyncio.to_thread(
            _decode_and_normalize_image, req.reference_image_base64, "reference image"
        )

    payload = _build_generate_payload(req, normalized_image, normalized_mask, normalized_ref)
    url = f"{GEMINI_API_BASE}/models/{req.model}:generateContent"

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(_get_timeout_seconds(), connect=10.0)
        ) as client:
            response = await client.post(
                url,
                headers={
                    "x-goog-api-key": api_key,
                    "Content-Type": "application/json",
                },
                json=payload,
            )
    except httpx.TimeoutException as exc:
        if reserved_day:
            await gemini_quota.refund_admin_quota(user_id, reserved_day)
        raise HTTPException(status_code=504, detail="Gemini image generation timed out.") from exc
    except httpx.RequestError as exc:
        if reserved_day:
            await gemini_quota.refund_admin_quota(user_id, reserved_day)
        raise HTTPException(status_code=502, detail="Could not reach Gemini API.") from exc

    if not response.is_success:
        if reserved_day and response.status_code != 429:
            await gemini_quota.refund_admin_quota(user_id, reserved_day)
        raise _map_upstream_error(response, api_key)

    try:
        body = response.json()
    except ValueError as exc:
        if reserved_day:
            await gemini_quota.refund_admin_quota(user_id, reserved_day)
        raise HTTPException(status_code=502, detail="Gemini returned invalid JSON.") from exc

    try:
        image_base64, width, height, note = await asyncio.to_thread(_extract_gemini_output, body)
    except HTTPException:
        if reserved_day:
            await gemini_quota.refund_admin_quota(user_id, reserved_day)
        raise

    image_id = None
    if req.save_to_gallery:
        metadata = {
            "provider": "gemini",
            "key_source": key_source,
            "model": req.model,
            "mode": req.mode,
            "prompt": req.prompt,
            "negative_prompt": req.negative_prompt,
            "aspect_ratio": req.aspect_ratio,
            "image_size": req.image_size if GEMINI_IMAGE_MODELS[req.model].get("supports_image_size") else None,
            "width": width,
            "height": height,
        }
        if req.reference_name:
            metadata["reference_name"] = req.reference_name
        saved = await save_image_record(user_id=user_id, image_base64=image_base64, metadata=metadata)
        image_id = str(saved)

    quota = await gemini_quota.get_quota_status(user_id) if req.use_admin_key else None
    return JSONResponse(
        content={
            "image": image_base64,
            "image_id": image_id,
            "model": req.model,
            "provider": "gemini",
            "key_source": key_source,
            "width": width,
            "height": height,
            "note": note,
            "quota": quota,
        },
        headers=_NO_STORE_HEADERS,
    )
