import asyncio
import base64
import binascii
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from io import BytesIO
import hashlib
import logging
import os
import re
from uuid import UUID, uuid4

from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
import httpx
from PIL import Image, ImageOps

from database.mongo import db
from schemas.furniture import (
    FurnitureDetectRequest, FurnitureFitCheckRequest, FurnitureFlux2ReplaceRequest,
    FurnitureMatchRequest, FurnitureProductRequest, FurnitureReplaceRequest,
    FurnitureSegmentRequest,
)
from utils.auth_helpers import get_current_user
from utils import gpu_queue
from utils.gpu_handover import prepare_comfy_family
from utils.flux2 import (
    FLUX2_MODEL_ID,
    blend_context_replacement,
    build_flux2_edit_workflow,
    build_furniture_replace_prompt,
    compute_context_crop,
    describe_mask_location,
    fit_flux2_dimensions,
)
from utils.sota_replace import (
    ACE_DEFAULT_GUIDANCE,
    ACE_DEFAULT_STEPS,
    BRUSHNET_DEFAULT_CFG,
    BRUSHNET_DEFAULT_STEPS,
    apply_iclight_frequency_transfer,
    build_ace_plus_prompt,
    build_ace_plus_workflow,
    build_brushnet_sdxl_workflow,
    build_iclight_relight_workflow,
    composite_ace_plus_result,
    composite_strict_mask,
    dilate_mask,
    fit_dimensions,
    prepare_ace_plus_inputs,
    prepare_iclight_inputs,
)
from utils.saving_images_helpers import image_to_string, save_image_record, string_to_image

furniture_router = APIRouter()
logger = logging.getLogger(__name__)
jobs_collection = db["furniture_jobs"]
images_collection = db["generated_images"]
products_collection = db["furniture_products"]
_GPU_QUEUE_ACQUIRE_TIMEOUT_SECONDS = float(os.getenv("GPU_QUEUE_ACQUIRE_TIMEOUT_SECONDS", "900"))
_GPU_SERVICE_TIMEOUT_SECONDS = _GPU_QUEUE_ACQUIRE_TIMEOUT_SECONDS + 120
_ASSET_PATH = re.compile(r"/(?:results/(?:masks/)?|catalog-images/)[a-f0-9-]{32,36}(?:_stage1)?\.png\Z")
_MAX_ASSET_BYTES = 64 * 1024 * 1024
_THUMBNAIL_CACHE: OrderedDict[str, str] = OrderedDict()
_THUMBNAIL_CACHE_MAX = 256
_KNOWN_STAGES = frozenset({
    "queued", "waiting_for_gpu", "preparing", "loading", "detecting", "segmenting",
    "analyzing_geometry", "classifying", "cleaning", "generating", "relighting",
    "harmonizing", "compositing", "saving", "done", "failed",
})
_flux2_tasks: set[asyncio.Task] = set()


async def _service(
    method: str,
    path: str,
    gpu_ticket_id: str | None = None,
    timeout: float = 60,
    **kwargs,
):
    url = os.getenv("FURNITURE_SERVICE_URL", "http://furniture-replace:8000").rstrip("/")
    key = os.getenv("FURNITURE_SERVICE_KEY", "")
    try:
        headers = {}
        if key:
            headers["X-Service-Key"] = key
        if gpu_ticket_id is not None:
            headers["X-GPU-Ticket"] = gpu_ticket_id
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, connect=5), follow_redirects=False) as client:
            response = await client.request(method, url + path, headers=headers, **kwargs)
        if response.status_code in (400, 413, 422):
            raise HTTPException(response.status_code, response.json().get("detail", "Invalid replacement request"))
        if response.status_code >= 400:
            raise HTTPException(503, "Furniture service unavailable")
        return response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise HTTPException(503, "Furniture service unavailable") from exc


async def _new_gpu_ticket(user_id, operation: str) -> str:
    try:
        return await gpu_queue.enqueue(str(user_id), f"furniture:{operation}")
    except gpu_queue.QueueFullError as exc:
        raise HTTPException(429, str(exc), headers={"Retry-After": "30"}) from exc


async def _cancel_gpu_ticket(ticket_id: str, reason: str) -> None:
    try:
        await gpu_queue.cancel(ticket_id, reason)
    except Exception:
        logger.exception("Failed to cancel unsubmitted GPU ticket %s", ticket_id)


async def _gpu_service(method: str, path: str, current_user: dict, operation: str, **kwargs):
    ticket_id = await _new_gpu_ticket(current_user["_id"], operation)
    try:
        return await _service(
            method, path, gpu_ticket_id=ticket_id,
            timeout=_GPU_SERVICE_TIMEOUT_SECONDS, **kwargs,
        )
    except BaseException:
        await _cancel_gpu_ticket(ticket_id, "upstream_request_failed")
        raise


async def _asset(path: str) -> str:
    if not _ASSET_PATH.fullmatch(path):
        raise HTTPException(502, "Invalid image path returned by furniture service")
    url = os.getenv("FURNITURE_SERVICE_URL", "http://furniture-replace:8000").rstrip("/")
    key = os.getenv("FURNITURE_SERVICE_KEY", "")
    headers = {"X-Service-Key": key} if key else {}
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=False) as client:
            async with client.stream("GET", url + path, headers=headers) as response:
                response.raise_for_status()
                content = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(content) + len(chunk) > _MAX_ASSET_BYTES:
                        raise HTTPException(502, "Furniture image exceeds the size limit")
                    content.extend(chunk)
        return base64.b64encode(content).decode("ascii")
    except httpx.HTTPError as exc:
        raise HTTPException(503, "Furniture image unavailable") from exc


def _encode_thumbnail(raw_b64: str, max_side: int = 280) -> str:
    raw = base64.b64decode(raw_b64)
    with Image.open(BytesIO(raw)) as img:
        img = ImageOps.exif_transpose(img).convert("RGB")
        img.thumbnail((max_side, max_side), Image.LANCZOS)
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=82, optimize=True)
        return base64.b64encode(buf.getvalue()).decode("ascii")


async def _thumbnail_asset(path: str) -> str:
    cached = _THUMBNAIL_CACHE.get(path)
    if cached is not None:
        _THUMBNAIL_CACHE.move_to_end(path)
        return cached
    full_b64 = await _asset(path)
    try:
        thumb = await asyncio.to_thread(_encode_thumbnail, full_b64)
    except Exception:
        thumb = full_b64
    _THUMBNAIL_CACHE[path] = thumb
    if len(_THUMBNAIL_CACHE) > _THUMBNAIL_CACHE_MAX:
        _THUMBNAIL_CACHE.popitem(last=False)
    return thumb


def _validate_image(data: str) -> tuple[int, int]:
    try:
        content = base64.b64decode(data, validate=True)
        if len(content) > 5 * 1024 * 1024:
            raise HTTPException(413, "Image must be at most 5 MB")
        with Image.open(BytesIO(content)) as image:
            if max(image.size) > 4096 or image.width * image.height > 16_777_216:
                raise HTTPException(413, "Image dimensions exceed the limit")
            image = ImageOps.exif_transpose(image)
            image.load()
            return image.size
    except (binascii.Error, ValueError, OSError, Image.DecompressionBombError) as exc:
        raise HTTPException(400, "Invalid image") from exc


async def _owned_job(job_id: UUID, current_user: dict):
    job = await jobs_collection.find_one({"_id": str(job_id), "user_id": current_user["_id"]})
    if job is None:
        raise HTTPException(404, "Furniture job not found")
    return job


async def _refresh(job: dict) -> dict:
    if job["status"] in ("done", "failed") or job.get("operation") == "replace_flux2":
        return job
    upstream = await _service("GET", f"/v1/jobs/{job['_id']}")
    status = upstream.get("status")
    if status not in ("queued", "running", "done", "failed"):
        raise HTTPException(502, "Invalid furniture job status")
    updates = {"status": status}
    stage = upstream.get("stage")
    if isinstance(stage, str) and stage in _KNOWN_STAGES:
        updates["stage"] = stage
    if status == "done":
        result = dict(upstream.get("result") or {})
        if job["operation"] == "detect":
            objects = result.get("objects")
            if not isinstance(objects, list) or any(
                not isinstance(obj, dict) or not isinstance(obj.get("mask_url"), str)
                or not _ASSET_PATH.fullmatch(obj["mask_url"])
                for obj in objects
            ):
                raise HTTPException(502, "Invalid furniture detection result")
        else:
            field = "mask_url" if job["operation"] == "segment" else "result_url"
            if not isinstance(result.get(field), str) or not _ASSET_PATH.fullmatch(result[field]):
                raise HTTPException(502, "Invalid furniture job result")
        updates["service_result"] = result
    if status == "failed":
        updates["error"] = str(upstream.get("error", "Inference failed"))[:500]
    await jobs_collection.update_one({"_id": job["_id"], "user_id": job["user_id"]}, {"$set": updates})
    return {**job, **updates}


async def _mask(req, current_user):
    job = await _refresh(await _owned_job(req.mask_job_id, current_user))
    if job["operation"] not in ("segment", "detect") or job["status"] != "done":
        raise HTTPException(409, "Segmentation must finish first")
    dimensions = await asyncio.to_thread(_validate_image, req.image)
    if list(dimensions) != job["dimensions"]:
        raise HTTPException(400, "Image does not match the segmentation dimensions")
    if hashlib.sha256(req.image.encode("ascii")).hexdigest() != job["image_hash"]:
        raise HTTPException(400, "Segment this image before replacing furniture")
    if req.mask:
        if await asyncio.to_thread(_validate_image, req.mask) != dimensions:
            raise HTTPException(400, "Mask dimensions must match the image")
        return {"image_base64": req.mask}, dimensions
    if job["operation"] == "detect":
        objects = job["service_result"].get("objects") or []
        if not objects:
            raise HTTPException(400, "Select a detected furniture object first")
        return {"image_url": objects[0]["mask_url"]}, dimensions
    return {"image_url": job["service_result"]["mask_url"]}, dimensions


async def _submit(operation: str, payload: dict, current_user: dict, dimensions, metadata=None):
    await jobs_collection.create_index("expires_at", expireAfterSeconds=0)
    ticket_id = await _new_gpu_ticket(current_user["_id"], operation)
    try:
        upstream = await _service("POST", f"/v1/{operation}", gpu_ticket_id=ticket_id, json=payload)
        job_id = str(UUID(upstream["job_id"]))
    except (KeyError, ValueError, TypeError) as exc:
        await _cancel_gpu_ticket(ticket_id, "invalid_upstream_job")
        raise HTTPException(502, "Invalid furniture job ID") from exc
    except BaseException:
        await _cancel_gpu_ticket(ticket_id, "upstream_submit_failed")
        raise
    now = datetime.now(timezone.utc)
    await jobs_collection.insert_one({
        "_id": job_id, "user_id": current_user["_id"], "operation": operation,
        "status": "queued", "dimensions": list(dimensions), "metadata": metadata or {},
        "gallery_id": ObjectId(), "created_at": now, "expires_at": now + timedelta(days=2),
        "image_hash": hashlib.sha256(payload["image"]["image_base64"].encode("ascii")).hexdigest(),
    })
    return {"job_id": job_id, "status": "queued"}


@furniture_router.get("/health")
async def health(current_user: dict = Depends(get_current_user)):
    return await _service("GET", "/v1/health")


@furniture_router.post("/segment")
async def segment(req: FurnitureSegmentRequest, current_user: dict = Depends(get_current_user)):
    dimensions = await asyncio.to_thread(_validate_image, req.image)
    if not any(point.label for point in req.points) or any(point.x >= dimensions[0] or point.y >= dimensions[1] for point in req.points):
        raise HTTPException(400, "Include a foreground click inside the image")
    return await _submit("segment", {
        "image": {"image_base64": req.image}, "points": [point.model_dump() for point in req.points],
    }, current_user, dimensions)


@furniture_router.post("/detect")
async def detect(req: FurnitureDetectRequest, current_user: dict = Depends(get_current_user)):
    dimensions = await asyncio.to_thread(_validate_image, req.image)
    return await _submit("detect", {
        "image": {"image_base64": req.image},
        "max_objects": req.max_objects,
        "box_threshold": req.box_threshold,
    }, current_user, dimensions)


@furniture_router.post("/fit-check")
async def fit_check(req: FurnitureFitCheckRequest, current_user: dict = Depends(get_current_user)):
    product_name = req.product_name
    product_category = req.product_category
    product_description = req.product_description
    if req.product_id is not None:
        record = await products_collection.find_one({"_id": str(UUID(str(req.product_id)))})
        if not _can_access_product(record, current_user):
            raise HTTPException(404, "Reference product not found")
        product_name = product_name or record.get("name")
        product_category = product_category or record.get("category")
        product_description = product_description or record.get("description")
    return await _service("POST", "/v1/fit-check", timeout=15, json={
        "geometry": req.geometry,
        "product_name": product_name,
        "product_category": product_category,
        "product_description": product_description,
        "target_category": req.target_category,
    })


@furniture_router.get("/jobs/{job_id}")
async def job_status(job_id: UUID, current_user: dict = Depends(get_current_user)):
    job = await _refresh(await _owned_job(job_id, current_user))
    result = None
    if job["status"] == "done":
        upstream = job["service_result"]
        if job["operation"] == "segment":
            result = {"mask": await _asset(upstream["mask_url"]), "bbox": upstream.get("bbox"), "score": upstream.get("score")}
            for field in ("classification", "mask_review_required", "geometry"):
                if field in upstream:
                    result[field] = upstream[field]
        elif job["operation"] == "detect":
            hydrated = []
            for obj in upstream.get("objects", []):
                hydrated.append({
                    **{k: v for k, v in obj.items() if k != "mask_url"},
                    "mask": await _asset(obj["mask_url"]),
                })
            result = {
                "objects": hydrated,
                "image_width": upstream.get("image_width"),
                "image_height": upstream.get("image_height"),
                "elapsed_seconds": upstream.get("elapsed_seconds"),
            }
        elif job["operation"] == "replace_flux2":
            result = {**upstream, **job["metadata"]}
        else:
            result = {"image": await _asset(upstream["result_url"]), "elapsed_seconds": upstream.get("elapsed_seconds"), **job["metadata"]}
    response = {"job_id": job["_id"], "status": job["status"], "result": result, "error": job.get("error")}
    stage = job.get("stage")
    if isinstance(stage, str) and stage in _KNOWN_STAGES:
        response["stage"] = stage
    return response


def _can_access_product(product, current_user):
    return product is not None and product.get("status", "ready") == "ready" and (
        product.get("shared") is True or product.get("user_id") == current_user["_id"]
    )


async def _product_access(product_id, current_user):
    product = await products_collection.find_one({"_id": str(UUID(str(product_id)))})
    return _can_access_product(product, current_user)


async def _products(rows, current_user, limit=20):
    visible = []
    for product in rows:
        record = await products_collection.find_one({"_id": str(UUID(product["product_id"]))})
        if _can_access_product(record, current_user):
            metadata = {field: record[field] for field in (
                "description", "brand", "source_url", "article_number", "fetched_at", "color", "material",
            ) if field in record}
            visible.append({**{key: value for key, value in product.items() if key != "image_url"},
                            **metadata,
                            "image": await _thumbnail_asset(product["image_url"])})
            if len(visible) >= limit:
                break
    return visible


async def _visible_product_ids(current_user):
    query = {
        "$and": [
            {"$or": [{"shared": True}, {"user_id": current_user["_id"]}]},
            {"$or": [{"status": "ready"}, {"status": {"$exists": False}}]},
        ]
    }
    cursor = products_collection.find(query, {"_id": 1})
    return [str(product["_id"]) async for product in cursor]


@furniture_router.get("/products")
async def products(current_user: dict = Depends(get_current_user)):
    data = await _service("GET", "/v1/catalog/products", params={"limit": 200})
    return {"products": await _products(data["products"], current_user, limit=200)}


@furniture_router.post("/products")
async def ingest(req: FurnitureProductRequest, current_user: dict = Depends(get_current_user)):
    await asyncio.to_thread(_validate_image, req.image)
    product_id = str(uuid4())
    await products_collection.insert_one({"_id": product_id, "user_id": current_user["_id"], "status": "pending"})
    result = await _gpu_service("POST", "/v1/catalog/products", current_user, "catalog-ingest", json={
        "image": {"image_base64": req.image}, "name": req.name, "category": req.category, "product_id": product_id,
    })
    try:
        returned_id = str(UUID(result["product_id"]))
    except (KeyError, ValueError, TypeError) as exc:
        raise HTTPException(502, "Invalid reference product ID returned by furniture service") from exc
    if returned_id != product_id:
        raise HTTPException(502, "Reference product ID does not match its owner record")
    await products_collection.update_one({"_id": product_id, "user_id": current_user["_id"]}, {"$set": {"status": "ready"}})
    return {"product_id": product_id, "name": req.name, "category": req.category, "image": req.image}


@furniture_router.post("/match")
async def match(req: FurnitureMatchRequest, current_user: dict = Depends(get_current_user)):
    mask, _ = await _mask(req, current_user)
    product_ids = await _visible_product_ids(current_user)
    if not product_ids:
        return {"matches": []}
    data = await _gpu_service("POST", "/v1/match", current_user, "match", json={
        "image": {"image_base64": req.image}, "mask": mask,
        "top_k": 50, "category_filter": req.category_filter, "product_ids": product_ids,
    })
    return {"matches": await _products(data["matches"], current_user, req.top_k)}


@furniture_router.post("/replace")
async def replace(req: FurnitureReplaceRequest, current_user: dict = Depends(get_current_user)):
    mask, dimensions = await _mask(req, current_user)
    if req.product_id is not None and not await _product_access(req.product_id, current_user):
        raise HTTPException(404, "Reference product not found")
    metadata = req.model_dump(mode="json", exclude={"image", "mask", "mask_job_id"})
    payload = {**metadata, "image": {"image_base64": req.image}, "mask": mask}
    return await _submit("replace", payload, current_user, dimensions, metadata)


def _decode_rgb_exif(data: str) -> Image.Image:
    raw = base64.b64decode(data)
    with Image.open(BytesIO(raw)) as img:
        return ImageOps.exif_transpose(img).convert("RGB")


async def _set_job_stage(job_id: str, user_id, stage: str) -> None:
    await jobs_collection.update_one(
        {"_id": job_id, "user_id": user_id},
        {"$set": {"stage": stage}},
    )


async def _save_comfy_input(img: Image.Image, prefix: str, temp_paths: list[str]) -> str:
    os.makedirs("input_images", exist_ok=True)
    name = f"{prefix}_{uuid4().hex}.png"
    path = os.path.join("input_images", name)
    await asyncio.to_thread(img.save, path, "PNG")
    temp_paths.append(path)
    return name


async def _load_reference_image(req: FurnitureFlux2ReplaceRequest) -> Image.Image:
    ref_b64 = None
    if req.product_id is not None:
        try:
            ref_b64 = await _asset(f"/catalog-images/{req.product_id}.png")
        except HTTPException:
            ref_b64 = req.reference_image
    else:
        ref_b64 = req.reference_image
    if not ref_b64:
        raise HTTPException(400, "Reference product image is required")
    await asyncio.to_thread(_validate_image, ref_b64)
    return await asyncio.to_thread(_decode_rgb_exif, ref_b64)


def _pad_reference_square(ref_img: Image.Image, size: int = 512, inner: int = 512) -> Image.Image:
    copy = ref_img.convert("RGB").copy()
    copy.thumbnail((inner, inner), Image.LANCZOS)
    canvas = Image.new("RGB", (size, size), (255, 255, 255))
    canvas.paste(copy, ((size - copy.width) // 2, (size - copy.height) // 2))
    return canvas


async def _erase_old_furniture(
    user_id,
    req: FurnitureFlux2ReplaceRequest,
    mask_ref: dict,
) -> Image.Image | None:
    erase_res = await _gpu_service(
        "POST",
        "/v1/erase",
        {"_id": user_id},
        "erase",
        json={
            "image": {"image_base64": req.image},
            "mask": mask_ref,
            "mask_growth": max(int(req.mask_growth), 10),
            "shadow_expansion": True,
        },
    )
    stage1_url = erase_res.get("result_url")
    if isinstance(stage1_url, str) and _ASSET_PATH.fullmatch(stage1_url):
        cleaned_b64 = await _asset(stage1_url)
        return await asyncio.to_thread(_decode_rgb_exif, cleaned_b64)
    return None


def _build_product_meta(req: FurnitureFlux2ReplaceRequest, product_record: dict | None) -> dict:
    return {
        "name": (product_record or {}).get("name") or req.reference_name,
        "color": (product_record or {}).get("color"),
        "material": (product_record or {}).get("material"),
    }


def _build_relight_prompt(req: FurnitureFlux2ReplaceRequest, product_meta: dict) -> str:
    if req.mode == "prompt":
        return (req.prompt or "modern furniture").strip()
    name = (product_meta.get("name") or req.target_category or "furniture").strip()
    extra = (req.prompt or "").strip()
    return f"{name}, {extra}" if extra else name


async def _run_iclight_relight_stage(
    job_id: str,
    user_id,
    orig_img: Image.Image,
    replaced_img: Image.Image,
    mask_img: Image.Image,
    prompt_text: str,
    seed: int,
    temp_paths: list[str],
    run_comfyui_workflow,
) -> Image.Image:
    await _set_job_stage(job_id, user_id, "relighting")
    fg_small, bg_small, crop_box, mask_crop = await asyncio.to_thread(
        prepare_iclight_inputs, orig_img, replaced_img, mask_img
    )
    fg_name = await _save_comfy_input(fg_small, "iclight_fg", temp_paths)
    bg_name = await _save_comfy_input(bg_small, "iclight_bg", temp_paths)
    workflow = build_iclight_relight_workflow(
        fg_image_name=fg_name,
        bg_image_name=bg_name,
        prompt=prompt_text,
        seed=seed,
    )
    await prepare_comfy_family("iclight")
    relit_b64 = await run_comfyui_workflow(workflow, user_id, "furniture-iclight")
    relit_crop = await asyncio.to_thread(string_to_image, relit_b64)
    return await asyncio.to_thread(
        apply_iclight_frequency_transfer,
        replaced_img,
        relit_crop,
        crop_box,
        mask_crop,
    )


async def _run_flux2_job(
    job_id: str,
    user_id,
    req: FurnitureFlux2ReplaceRequest,
    mask_ref: dict,
    product_record: dict | None,
):
    started = datetime.now(timezone.utc)
    temp_paths: list[str] = []
    engine = req.resolved_engine()
    try:
        await jobs_collection.update_one(
            {"_id": job_id, "user_id": user_id},
            {"$set": {"status": "running", "stage": "preparing"}},
        )
        mask_b64 = mask_ref["image_base64"] if "image_base64" in mask_ref else await _asset(mask_ref["image_url"])
        room_img = await asyncio.to_thread(_decode_rgb_exif, req.image)
        mask_img = await asyncio.to_thread(_decode_rgb_exif, mask_b64)
        product_meta = _build_product_meta(req, product_record)

        from controllers.model import get_image as run_comfyui_workflow

        erased_plate = False
        relight_applied = False

        if engine == "ace_plus":
            ref_img = await _load_reference_image(req) if req.mode == "reference" else None
            canvas_img, canvas_mask, crop_box, left_w, right_size = await asyncio.to_thread(
                prepare_ace_plus_inputs,
                room_img,
                mask_img,
                ref_img,
                max(int(req.mask_growth), 8),
            )
            canvas_name = await _save_comfy_input(canvas_img, "ace_canvas", temp_paths)
            mask_name = await _save_comfy_input(canvas_mask.convert("RGB"), "ace_mask", temp_paths)
            instruction = build_ace_plus_prompt(
                mode=req.mode,
                target_category=req.target_category,
                user_prompt=req.prompt,
                product_meta=product_meta,
                scale_guidance=req.scale_guidance,
            )
            workflow = build_ace_plus_workflow(
                canvas_image_name=canvas_name,
                mask_image_name=mask_name,
                prompt=instruction,
                seed=req.seed,
                use_subject_lora=(req.mode == "reference"),
                steps=req.steps or ACE_DEFAULT_STEPS,
                guidance=req.guidance_scale if req.guidance_scale is not None else ACE_DEFAULT_GUIDANCE,
            )
            await _set_job_stage(job_id, user_id, "generating")
            await prepare_comfy_family("ace_plus")
            generated_b64 = await run_comfyui_workflow(workflow, user_id, "furniture-ace-plus")
            await _set_job_stage(job_id, user_id, "compositing")
            generated_canvas = await asyncio.to_thread(string_to_image, generated_b64)
            final_img = await asyncio.to_thread(
                composite_ace_plus_result,
                room_img,
                generated_canvas,
                crop_box,
                mask_img,
                left_w,
                right_size,
                max(int(req.mask_growth), 8),
                min(int(req.edge_blend), 10),
            )
            model_name = "ace-plus-flux1-fill" if req.mode == "reference" else "flux1-fill-dev"

        elif engine == "brushnet_sdxl":
            await _set_job_stage(job_id, user_id, "cleaning")
            cleaned = await _erase_old_furniture(user_id, req, mask_ref)
            base_plate = cleaned if cleaned is not None else room_img
            erased_plate = cleaned is not None

            ww, wh = fit_dimensions(room_img.width, room_img.height, max_side=1024, mult=8)
            growth_px = max(int(req.mask_growth), 6)
            mask_d = await asyncio.to_thread(
                dilate_mask,
                mask_img.resize(room_img.size, Image.NEAREST),
                growth_px,
            )
            plate_name = await _save_comfy_input(base_plate.resize((ww, wh), Image.LANCZOS), "bnxl_plate", temp_paths)
            mask_name = await _save_comfy_input(mask_d.resize((ww, wh), Image.NEAREST).convert("RGB"), "bnxl_mask", temp_paths)

            ref_name = None
            if req.mode == "reference":
                ref_img = await _load_reference_image(req)
                ref_sq = await asyncio.to_thread(_pad_reference_square, ref_img, 512, 480)
                ref_name = await _save_comfy_input(ref_sq, "bnxl_ref", temp_paths)
                prod_label = (product_meta.get("name") or req.target_category or "modern furniture").strip()
                extra = (req.prompt or "").strip()
                prompt_text = (
                    f"a modern {prod_label}, {extra}, realistic interior photography, matching the room lighting and shadows"
                    if extra else
                    f"a modern {prod_label}, realistic interior photography, matching the room lighting and shadows"
                )
            else:
                prompt_text = f"{(req.prompt or '').strip()}, realistic interior photography, matching the room lighting and shadows"

            workflow = build_brushnet_sdxl_workflow(
                plate_image_name=plate_name,
                mask_image_name=mask_name,
                prompt=prompt_text,
                negative_prompt=req.negative_prompt,
                ref_image_name=ref_name,
                seed=req.seed,
                steps=req.steps or BRUSHNET_DEFAULT_STEPS,
                cfg=req.guidance_scale if req.guidance_scale is not None else BRUSHNET_DEFAULT_CFG,
                ip_scale=req.ip_scale,
            )
            await _set_job_stage(job_id, user_id, "generating")
            await prepare_comfy_family("brushnet_sdxl")
            generated_b64 = await run_comfyui_workflow(workflow, user_id, "furniture-brushnet-sdxl")
            await _set_job_stage(job_id, user_id, "compositing")
            generated_img = await asyncio.to_thread(string_to_image, generated_b64)
            final_img = await asyncio.to_thread(
                composite_strict_mask,
                room_img,
                generated_img,
                mask_img,
                growth_px,
                min(int(req.edge_blend), 8),
            )
            model_name = "lama+brushnet-sdxl+ip-adapter" if req.mode == "reference" else "lama+brushnet-sdxl"

        else:
            # FLUX.2 Klein 4B family: flux2 | flux2_iclight | lama_flux2
            base_room_img = room_img
            if engine == "lama_flux2" or req.erase_first:
                await _set_job_stage(job_id, user_id, "cleaning")
                cleaned = await _erase_old_furniture(user_id, req, mask_ref)
                if cleaned is not None:
                    base_room_img = cleaned
                    erased_plate = True

            crop_box = await asyncio.to_thread(compute_context_crop, base_room_img.size, mask_img)
            crop_img = base_room_img.crop(crop_box)
            crop_mask = mask_img.resize(base_room_img.size, Image.NEAREST).crop(crop_box)
            location = await asyncio.to_thread(describe_mask_location, crop_img.size, crop_mask)
            work_w, work_h = fit_flux2_dimensions(crop_img.width, crop_img.height, max_side=768)

            room_name = await _save_comfy_input(crop_img.resize((work_w, work_h), Image.LANCZOS), "flux2_room", temp_paths)

            ref_name = None
            if req.mode == "reference":
                ref_img = await _load_reference_image(req)
                ref_sq = await asyncio.to_thread(_pad_reference_square, ref_img, 512, 512)
                ref_name = await _save_comfy_input(ref_sq, "flux2_ref", temp_paths)
                instruction = build_furniture_replace_prompt(
                    mode="reference",
                    location=location,
                    target_category=req.target_category,
                    user_prompt=req.prompt,
                    product_meta=product_meta,
                    scale_guidance=req.scale_guidance,
                    erased_plate=erased_plate,
                )
            else:
                instruction = build_furniture_replace_prompt(
                    mode="prompt",
                    location=location,
                    target_category=req.target_category,
                    user_prompt=req.prompt,
                    scale_guidance=req.scale_guidance,
                    erased_plate=erased_plate,
                )

            workflow = build_flux2_edit_workflow(
                room_image_name=room_name,
                prompt=instruction,
                width=work_w,
                height=work_h,
                seed=req.seed,
                ref_image_name=ref_name,
            )
            await _set_job_stage(job_id, user_id, "generating")
            await prepare_comfy_family("flux2")
            generated_b64 = await run_comfyui_workflow(workflow, user_id, "furniture-flux2")

            await _set_job_stage(job_id, user_id, "harmonizing" if req.harmonize_lighting else "compositing")
            generated_crop = await asyncio.to_thread(string_to_image, generated_b64)
            final_img = await asyncio.to_thread(
                blend_context_replacement,
                base_room_img,
                generated_crop,
                crop_box,
                mask_img,
                req.mask_growth,
                req.edge_blend,
                18.0,
                req.harmonize_lighting,
            )

            should_relight = (engine == "flux2_iclight") or bool(req.relight_iclight)
            if should_relight:
                relight_prompt = _build_relight_prompt(req, product_meta)
                final_img = await _run_iclight_relight_stage(
                    job_id,
                    user_id,
                    room_img,
                    final_img,
                    mask_img,
                    relight_prompt,
                    req.seed,
                    temp_paths,
                    run_comfyui_workflow,
                )
                relight_applied = True

            model_name = f"lama+{FLUX2_MODEL_ID}" if erased_plate else FLUX2_MODEL_ID
            if relight_applied:
                model_name = f"{model_name}+iclight"

        final_b64 = await asyncio.to_thread(image_to_string, final_img)
        elapsed_seconds = round((datetime.now(timezone.utc) - started).total_seconds(), 1)

        await _set_job_stage(job_id, user_id, "saving")
        image_id = None
        if req.save_to_gallery:
            saved_id = await save_image_record(
                user_id=str(user_id),
                image_base64=final_b64,
                metadata={
                    "mode": "furniture-replace",
                    "replacement_mode": req.mode,
                    "engine": engine,
                    "model": model_name,
                    "erase_first": erased_plate,
                    "relight_iclight": relight_applied,
                    "prompt": req.prompt or "",
                    "reference_name": req.reference_name,
                    "seed": req.seed,
                    "harmonize_lighting": req.harmonize_lighting,
                    "width": room_img.width,
                    "height": room_img.height,
                },
            )
            image_id = str(saved_id)

        await jobs_collection.update_one(
            {"_id": job_id, "user_id": user_id},
            {
                "$set": {
                    "status": "done",
                    "stage": "done",
                    "service_result": {
                        "image": final_b64,
                        "image_id": image_id,
                        "elapsed_seconds": elapsed_seconds,
                        "seed": req.seed,
                        "engine": engine,
                        "model": model_name,
                        "erase_first": erased_plate,
                        "relight_iclight": relight_applied,
                    },
                }
            },
        )
    except HTTPException as exc:
        await jobs_collection.update_one(
            {"_id": job_id, "user_id": user_id},
            {"$set": {"status": "failed", "stage": "failed", "error": str(exc.detail)[:500]}},
        )
    except Exception as exc:
        logger.exception("ComfyUI furniture replacement job %s (engine=%s) failed", job_id, engine)
        await jobs_collection.update_one(
            {"_id": job_id, "user_id": user_id},
            {"$set": {"status": "failed", "stage": "failed", "error": str(exc)[:500] or "Furniture replacement failed"}},
        )
    finally:
        for temp_path in temp_paths:
            if temp_path and os.path.exists(temp_path):
                try:
                    os.remove(temp_path)
                except OSError:
                    pass


@furniture_router.post("/replace/flux2")
async def replace_flux2(req: FurnitureFlux2ReplaceRequest, current_user: dict = Depends(get_current_user)):
    mask_ref, dimensions = await _mask(req, current_user)
    product_record = None
    if req.product_id is not None:
        product_record = await products_collection.find_one({"_id": str(UUID(str(req.product_id)))})
        if not _can_access_product(product_record, current_user):
            raise HTTPException(404, "Reference product not found")

    await jobs_collection.create_index("expires_at", expireAfterSeconds=0)
    job_id = str(uuid4())
    now = datetime.now(timezone.utc)
    metadata = req.model_dump(mode="json", exclude={"image", "mask", "mask_job_id", "reference_image"})
    await jobs_collection.insert_one({
        "_id": job_id,
        "user_id": current_user["_id"],
        "operation": "replace_flux2",
        "status": "queued",
        "stage": "queued",
        "dimensions": list(dimensions),
        "metadata": metadata,
        "gallery_id": ObjectId(),
        "created_at": now,
        "expires_at": now + timedelta(days=2),
        "image_hash": hashlib.sha256(req.image.encode("ascii")).hexdigest(),
    })

    task = asyncio.create_task(
        _run_flux2_job(job_id, current_user["_id"], req, mask_ref, product_record)
    )
    _flux2_tasks.add(task)
    task.add_done_callback(_flux2_tasks.discard)
    return {"job_id": job_id, "status": "queued"}


@furniture_router.post("/jobs/{job_id}/save")
async def save(job_id: UUID, current_user: dict = Depends(get_current_user)):
    job = await _refresh(await _owned_job(job_id, current_user))
    if job["operation"] != "replace" or job["status"] != "done":
        raise HTTPException(409, "Replacement must finish before saving")
    existing = await images_collection.find_one({"_id": job["gallery_id"], "user_id": current_user["_id"]})
    if existing is None:
        image = await _asset(job["service_result"]["result_url"])
        metadata = job["metadata"]
        await images_collection.update_one({"_id": job["gallery_id"], "user_id": current_user["_id"]}, {"$setOnInsert": {
            "image_base64": image, "created_at": datetime.now(timezone.utc), **metadata,
            "mode": "furniture-replace", "replacement_mode": metadata["mode"],
            "model": "sdxl-inpainting" if metadata["quality"] == "quality" else "sd1.5-inpainting",
            "width": job["dimensions"][0], "height": job["dimensions"][1], "furniture_job_id": job["_id"],
        }}, upsert=True)
    return {"image_id": str(job["gallery_id"])}