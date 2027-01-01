"""
Auto-detection (Grounded-SAM 2 + Depth-Anything-V2), shadow-expanded LaMa erase,
and CPU physical geometry fit-check endpoints.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid

import numpy as np
from fastapi import APIRouter, HTTPException, Request
from PIL import Image

from app.catalog.store import catalog_store
from app.config import settings
from app.gpu_queue import gpu_slot, ticket_id_from_request
from app.jobs.queue import job_queue, report_stage
from app.models.detection import FurnitureDetector
from app.models.geometry import (
    DepthEstimator,
    analyze_object_geometry,
    estimate_product_dimensions_cm,
    evaluate_furniture_fit,
)
from app.models.manager import model_manager
from app.models.matching import ClipEmbedder
from app.models.segmentation import Segmenter
from app.pipeline import run_lama_erase
from app.schemas import DetectRequest, EraseRequest, FitCheckRequest
from app.utils.images import crop_object_on_white, load_mask, load_rgb, mask_to_bbox, save_png

router = APIRouter(prefix="/v1", tags=["detect"])
logger = logging.getLogger("detect")


def _fuse_detector_and_clip(det_category: str, det_score: float, clip_cls: dict | None) -> dict:
    """
    Combine Grounding DINO detection category with Hybrid Qdrant+CLIP classification.
    Eliminates false 'unknown' labels on obvious furniture items while preserving
    CLIP/Qdrant precision when confident.
    """
    if clip_cls and not clip_cls.get("uncertain") and clip_cls.get("category") not in (None, "unknown"):
        if clip_cls["category"] == det_category:
            return {
                **clip_cls,
                "confidence": round(min(0.99, max(float(clip_cls.get("confidence", 0.6)), det_score) + 0.08), 4),
                "confidence_kind": "grounded_qdrant_clip",
            }
        # If CLIP+Qdrant is very confident, prefer it; otherwise prefer Grounding DINO
        if float(clip_cls.get("confidence", 0.0)) >= 0.78:
            return clip_cls

    return {
        "category": det_category,
        "label": det_category.replace("_", " "),
        "confidence": round(min(0.98, max(0.55, det_score + 0.25)), 4),
        "uncertain": False,
        "confidence_kind": "grounding_dino",
    }


@router.post("/detect")
async def detect(req: DetectRequest, request: Request):
    """
    Automatically detect & segment all replaceable furniture in a room photo:
      1. Grounding DINO-tiny detects furniture bounding boxes.
      2. SAM 2.1 encodes the image ONCE and decodes pixel-accurate masks.
      3. Hybrid Qdrant k-NN + CLIP classifies each cropped object.
      4. Depth-Anything-V2-Small estimates physical clearance & scale per object.
    """
    gpu_ticket_id = ticket_id_from_request(request)
    image = await asyncio.to_thread(load_rgb, req.image)

    def task() -> dict:
        t0 = time.time()
        report_stage("detecting")
        with model_manager.use("detector") as det:
            assert isinstance(det, FurnitureDetector)
            boxes_meta = det.detect(
                image,
                box_threshold=req.box_threshold,
                max_objects=req.max_objects,
            )

        if not boxes_meta:
            return {
                "objects": [],
                "image_width": image.width,
                "image_height": image.height,
                "elapsed_seconds": round(time.time() - t0, 2),
            }

        report_stage("segmenting")
        boxes = [item["bbox"] for item in boxes_meta]
        with model_manager.use("segmenter") as seg:
            assert isinstance(seg, Segmenter)
            seg_outputs = seg.segment_boxes(image, boxes)

        # Monocular depth map once for the whole room (~0.12s on GPU)
        depth_map: np.ndarray | None = None
        try:
            report_stage("analyzing_geometry")
            with model_manager.use("depth") as depth_est:
                assert isinstance(depth_est, DepthEstimator)
                depth_map = depth_est.predict_depth(image)
        except Exception:
            logger.exception("Depth estimation failed; using fallback geometry heuristics")

        objects: list[dict] = []
        report_stage("classifying")
        with model_manager.use("clip") as clip:
            assert isinstance(clip, ClipEmbedder)
            for idx, (meta, (mask_arr, sam_score)) in enumerate(zip(boxes_meta, seg_outputs)):
                mask_img = Image.fromarray((mask_arr * 255).astype("uint8"), mode="L")
                bbox = mask_to_bbox(mask_img)
                if bbox is None:
                    continue
                coverage = float((mask_arr > 0).mean())
                if coverage < 0.003 or coverage > 0.85:
                    continue

                clip_cls = None
                try:
                    cropped = crop_object_on_white(image, mask_img)
                    neighbors = None
                    try:
                        vec = clip.embed_image(cropped)
                        neighbors = catalog_store.search(vec, top_k=5)
                    except Exception:
                        pass
                    clip_cls = (
                        clip.classify_object(cropped, neighbors=neighbors)
                        if neighbors
                        else clip.classify_object(cropped)
                    )
                except Exception:
                    logger.debug("CLIP classification skipped for detected object %d", idx)

                classification = _fuse_detector_and_clip(meta["category"], meta["score"], clip_cls)
                geometry = analyze_object_geometry(
                    mask_arr,
                    depth_map,
                    category=classification["category"],
                )

                mask_id = uuid.uuid4().hex
                save_png(mask_img, settings.masks_dir / f"{mask_id}.png")
                objects.append({
                    "object_id": f"obj_{idx + 1}_{mask_id[:8]}",
                    "mask_url": f"/results/masks/{mask_id}.png",
                    "bbox": list(bbox),
                    "score": round(float(sam_score), 4),
                    "detector_score": round(float(meta["score"]), 4),
                    "detector_label": meta["raw_label"],
                    "area_ratio": round(coverage, 4),
                    "classification": classification,
                    "geometry": geometry,
                })

        return {
            "objects": objects,
            "image_width": image.width,
            "image_height": image.height,
            "elapsed_seconds": round(time.time() - t0, 2),
        }

    job = job_queue.submit(task, gpu_ticket_id)
    return {"job_id": job.id, "status": job.status}


@router.post("/erase")
async def erase(req: EraseRequest, request: Request):
    """
    Synchronous GPU-slotted LaMa erase (Stage 1 for two-stage LaMa + FLUX.2 flow).
    Removes the old furniture item and its cast floor shadows, returning a clean
    room plate under /results/<id>.png.
    """
    gpu_ticket_id = ticket_id_from_request(request)
    image = await asyncio.to_thread(load_rgb, req.image)
    mask = await asyncio.to_thread(load_mask, req.mask, size=image.size)
    if mask_to_bbox(mask) is None:
        raise HTTPException(400, "Mask must contain a selected region")

    def run_sync() -> dict:
        t0 = time.time()
        with gpu_slot(gpu_ticket_id):
            cleaned = run_lama_erase(
                image,
                mask,
                mask_growth=req.mask_growth,
                shadow_expansion=req.shadow_expansion,
            )
        result_id = uuid.uuid4().hex
        save_png(cleaned, settings.results_dir / f"{result_id}_stage1.png")
        return {
            "result_url": f"/results/{result_id}_stage1.png",
            "elapsed_seconds": round(time.time() - t0, 2),
        }

    return await asyncio.to_thread(run_sync)


@router.post("/fit-check")
async def fit_check(req: FitCheckRequest) -> dict:
    """Instant CPU geometry/fit check comparing a product to a segmented object's clearance."""
    dims = estimate_product_dimensions_cm(
        name=req.product_name,
        category=req.product_category,
        description=req.product_description,
    )
    return evaluate_furniture_fit(
        scene_geometry=req.geometry,
        product_dims=dims,
        product_name=req.product_name,
        target_category=req.target_category,
    )
