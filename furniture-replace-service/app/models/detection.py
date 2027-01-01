"""
Open-vocabulary interior furniture detection using Grounding DINO-tiny.

Runs once on room photo upload to propose bounding boxes for all replaceable
furniture items, which are then refined into pixel-accurate masks by SAM 2.1
in a single image-encoding pass (Grounded-SAM 2 architecture).
"""
from __future__ import annotations

import logging
import re

import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.models.classification import FURNITURE_CATEGORIES
from app.models.manager import model_manager

logger = logging.getLogger("detection")

# Period-separated phrases as required by Grounding DINO
FURNITURE_DETECTION_PROMPT = (
    "armchair. chair. sofa. couch. coffee table. dining table. side table. table. "
    "bed. cabinet. wardrobe. bookshelf. bookcase. desk. stool. bench. "
    "floor lamp. table lamp. lamp. ottoman. nightstand. dresser. tv stand. rug."
)

_PHRASE_TO_CATEGORY = {
    "armchair": "chair",
    "chair": "chair",
    "sofa": "sofa",
    "couch": "sofa",
    "coffee table": "table",
    "dining table": "table",
    "side table": "table",
    "table": "table",
    "bed": "bed",
    "cabinet": "cabinet",
    "wardrobe": "cabinet",
    "bookshelf": "shelf",
    "bookcase": "shelf",
    "shelf": "shelf",
    "desk": "desk",
    "stool": "stool",
    "bench": "bench",
    "floor lamp": "lamp",
    "table lamp": "lamp",
    "lamp": "lamp",
    "ottoman": "ottoman",
    "nightstand": "nightstand",
    "dresser": "dresser",
    "tv stand": "tv_stand",
    "rug": "rug",
}


def normalize_detected_label(raw_label: str) -> str:
    cleaned = re.sub(r"[^a-z\s]", " ", (raw_label or "").lower()).strip()
    cleaned = re.sub(r"\s+", " ", cleaned)
    if cleaned in _PHRASE_TO_CATEGORY:
        return _PHRASE_TO_CATEGORY[cleaned]
    for phrase, cat in _PHRASE_TO_CATEGORY.items():
        if phrase in cleaned:
            return cat
    for cat in FURNITURE_CATEGORIES:
        if cat.replace("_", " ") in cleaned:
            return cat
    return "unknown"


def _box_iou(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(1, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / float(area_a + area_b - inter)


def filter_and_nms_detections(
    detections: list[dict],
    image_size: tuple[int, int],
    iou_threshold: float = 0.55,
    min_area_ratio: float = 0.005,
    max_area_ratio: float = 0.78,
    max_objects: int = 8,
) -> list[dict]:
    """Filter degenerate boxes, apply class-agnostic NMS, and keep top replaceable items."""
    w, h = image_size
    total_area = max(1, w * h)
    valid: list[dict] = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        x1 = max(0, min(w - 1, int(round(x1))))
        y1 = max(0, min(h - 1, int(round(y1))))
        x2 = max(x1 + 1, min(w, int(round(x2))))
        y2 = max(y1 + 1, min(h, int(round(y2))))
        area_ratio = ((x2 - x1) * (y2 - y1)) / float(total_area)
        if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
            continue
        cat = normalize_detected_label(det.get("raw_label", ""))
        if cat == "unknown":
            continue
        valid.append({
            "bbox": (x1, y1, x2, y2),
            "score": float(det["score"]),
            "raw_label": det.get("raw_label", cat),
            "category": cat,
            "area_ratio": round(area_ratio, 4),
        })

    # Prefer higher confidence detections during class-agnostic NMS
    valid.sort(key=lambda item: item["score"], reverse=True)
    kept: list[dict] = []
    for cand in valid:
        if any(_box_iou(cand["bbox"], existing["bbox"]) >= iou_threshold for existing in kept):
            continue
        kept.append(cand)
        if len(kept) >= max_objects:
            break

    # Sort left-to-right for intuitive UI ordering
    kept.sort(key=lambda item: (item["bbox"][0], item["bbox"][1]))
    return kept


class FurnitureDetector:
    """Zero-shot furniture bounding-box detector backed by Grounding DINO."""

    def __init__(self, model, processor) -> None:
        self.model = model
        self.processor = processor
        self.device = "cpu"
        self.backend = "grounding-dino-tiny"

    def to(self, device: str) -> "FurnitureDetector":
        self.model.to(device)
        self.device = device
        return self

    @torch.inference_mode()
    def detect(
        self,
        image: Image.Image,
        box_threshold: float = 0.26,
        text_threshold: float = 0.22,
        max_objects: int = 8,
    ) -> list[dict]:
        rgb = image.convert("RGB")
        inputs = self.processor(
            images=rgb,
            text=FURNITURE_DETECTION_PROMPT,
            return_tensors="pt",
        ).to(self.device)
        outputs = self.model(**inputs)

        # transformers 4.49 supports `threshold` + `text_threshold`
        post_kwargs = {
            "target_sizes": [(rgb.height, rgb.width)],
            "text_threshold": text_threshold,
        }
        try:
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                threshold=box_threshold,
                **post_kwargs,
            )
        except TypeError:
            results = self.processor.post_process_grounded_object_detection(
                outputs,
                inputs.input_ids,
                box_threshold=box_threshold,
                **post_kwargs,
            )

        if not results:
            return []
        res = results[0]
        raw_boxes = res["boxes"].detach().cpu().numpy().tolist()
        raw_scores = res["scores"].detach().cpu().numpy().tolist()
        raw_labels = res.get("text_labels") or res.get("labels") or []

        candidates = [
            {
                "bbox": tuple(box),
                "score": float(score),
                "raw_label": str(label),
            }
            for box, score, label in zip(raw_boxes, raw_scores, raw_labels)
        ]
        return filter_and_nms_detections(
            candidates,
            rgb.size,
            max_objects=max_objects,
        )


def _load_detector() -> FurnitureDetector:
    from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

    processor = AutoProcessor.from_pretrained(settings.detector_model)
    model = AutoModelForZeroShotObjectDetection.from_pretrained(settings.detector_model)
    model.eval()
    return FurnitureDetector(model, processor)


def register_detection_models() -> None:
    model_manager.register(
        "detector",
        loader=_load_detector,
        to_device_fn=lambda det, dev: det.to(dev),
    )
