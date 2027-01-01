"""
Physical geometry, monocular depth clearance, and scale/fit verification.

Solves a classic failure mode in furniture replacement: attempting to insert an
oversized product (e.g., a 202 cm tall bookcase or 218 cm 3-seat sofa) into a
compact nook previously occupied by an 80 cm armchair or under-window space.

Pipeline:
1. Parse real-world product dimensions (W x D x H in cm) from catalog product
   name/description, falling back to empirically grounded category priors.
2. Estimate a dense relative depth map using Depth-Anything-V2-Small (~98 MB).
3. Calibrate local pixels-per-centimeter (`px_per_cm`) from the segmented
   target object's height/width and category prior, then ray-cast horizontally
   and upward across the depth map to estimate physical clearance before hitting
   foreground occluders, adjacent furniture, walls, or frame boundaries.
4. Compare candidate product dimensions against both available clearance and
   original object dimensions to emit a fit verdict (`fits`, `tight`,
   `too_large`) plus concise scale guidance for the generative model.
"""
from __future__ import annotations

import logging
import re
from typing import Any

import numpy as np
import torch
from PIL import Image

from app.config import settings
from app.models.manager import model_manager

logger = logging.getLogger("geometry")

# Realistic physical priors in cm: (width, depth, height)
CATEGORY_PRIORS_CM: dict[str, tuple[float, float, float]] = {
    "chair": (78.0, 82.0, 88.0),
    "sofa": (210.0, 90.0, 85.0),
    "table": (100.0, 60.0, 48.0),
    "bed": (150.0, 200.0, 92.0),
    "cabinet": (85.0, 40.0, 110.0),
    "shelf": (80.0, 30.0, 185.0),
    "desk": (125.0, 60.0, 75.0),
    "stool": (45.0, 45.0, 78.0),
    "bench": (110.0, 38.0, 45.0),
    "lamp": (38.0, 38.0, 150.0),
    "rug": (200.0, 140.0, 2.0),
    "ottoman": (60.0, 50.0, 42.0),
    "nightstand": (48.0, 40.0, 55.0),
    "dresser": (90.0, 48.0, 95.0),
    "tv_stand": (150.0, 42.0, 50.0),
    "mirror": (65.0, 5.0, 140.0),
    "artwork": (70.0, 4.0, 90.0),
    "curtain": (145.0, 10.0, 240.0),
    "unknown": (85.0, 60.0, 85.0),
}

_VERTICAL_TWO_DIM_CATS = frozenset({"cabinet", "shelf", "dresser", "mirror", "artwork", "curtain"})
_DIM_3_RE = re.compile(r"(\d{2,3})\s*[x×]\s*(\d{2,3})\s*[x×]\s*(\d{2,3})\s*cm", re.IGNORECASE)
_DIM_2_RE = re.compile(r"(\d{2,3})\s*[x×]\s*(\d{2,3})\s*cm", re.IGNORECASE)
_DIM_1_RE = re.compile(r"\b(\d{2,3})\s*cm\b", re.IGNORECASE)


def estimate_product_dimensions_cm(
    name: str | None = None,
    category: str | None = None,
    description: str | None = None,
) -> dict[str, Any]:
    """
    Parse physical dimensions (width_cm, depth_cm, height_cm) from IKEA/catalog
    metadata, falling back to realistic category priors.
    """
    cat = (category or "unknown").strip().lower().replace(" ", "_")
    base_w, base_d, base_h = CATEGORY_PRIORS_CM.get(cat, CATEGORY_PRIORS_CM["unknown"])
    text = f"{name or ''} {description or ''}".strip()
    lower = text.lower()

    # Sub-type refinements before regex overrides
    if cat == "chair":
        if "wing" in lower:
            base_w, base_d, base_h = (82.0, 96.0, 101.0)
        elif "dining" in lower:
            base_w, base_d, base_h = (48.0, 54.0, 82.0)
    elif cat == "sofa":
        if "2-seat" in lower or "two-seat" in lower or "loveseat" in lower:
            base_w, base_d, base_h = (165.0, 88.0, 85.0)
        elif "corner" in lower or "sectional" in lower:
            base_w, base_d, base_h = (250.0, 155.0, 85.0)
        elif "3-seat" in lower:
            base_w, base_d, base_h = (218.0, 90.0, 85.0)
    elif cat == "bed":
        if "king" in lower:
            base_w, base_d, base_h = (160.0, 205.0, 95.0)
        elif "double" in lower:
            base_w, base_d, base_h = (145.0, 200.0, 92.0)
        elif "single" in lower:
            base_w, base_d, base_h = (95.0, 200.0, 90.0)
    elif cat == "table":
        if "dining" in lower:
            base_w, base_d, base_h = (160.0, 90.0, 75.0)
        elif "coffee" in lower:
            base_w, base_d, base_h = (95.0, 55.0, 45.0)
    elif cat == "cabinet":
        if "wardrobe" in lower or "high cabinet" in lower:
            base_w, base_d, base_h = (100.0, 58.0, 200.0)
        elif "sideboard" in lower:
            base_w, base_d, base_h = (120.0, 40.0, 88.0)

    source = "category_prior"
    w, d, h = base_w, base_d, base_h

    m3 = _DIM_3_RE.search(text)
    if m3:
        w, d, h = float(m3.group(1)), float(m3.group(2)), float(m3.group(3))
        source = "catalog_parsed"
    else:
        m2 = _DIM_2_RE.search(text)
        if m2:
            a, b = float(m2.group(1)), float(m2.group(2))
            if cat in _VERTICAL_TWO_DIM_CATS or "bookcase" in lower or "high cabinet" in lower or "wardrobe" in lower:
                w, h = a, b
            else:
                w, d = a, b
            source = "catalog_parsed"
        else:
            m1 = _DIM_1_RE.search(text)
            if m1:
                val = float(m1.group(1))
                if cat == "lamp":
                    h = val
                elif cat == "stool":
                    h = val + (26.0 if "backrest" in lower else 0.0)
                elif cat == "table":
                    w, d = val, val
                elif cat in ("bench", "sofa", "desk", "tv_stand"):
                    w = val
                else:
                    h = val
                source = "catalog_parsed"

    return {
        "width_cm": round(w, 1),
        "depth_cm": round(d, 1),
        "height_cm": round(h, 1),
        "source": source,
    }


def analyze_object_geometry(
    mask_arr: np.ndarray,
    depth_map: np.ndarray | None,
    category: str | None = None,
) -> dict[str, Any]:
    """
    Estimate local metric scale (`px_per_cm`), current object physical size, and
    available room clearance around the segmented object using monocular depth.

    `depth_map` (optional HxW float32 in [0, 1]) uses Depth-Anything-V2
    convention: higher values are CLOSER to the camera, lower values are FARTHER.
    """
    h_img, w_img = mask_arr.shape[:2]
    ys, xs = np.nonzero(mask_arr > 0)
    if len(xs) == 0:
        return {
            "px_per_cm": 1.0,
            "original_cm": {"width_cm": 0.0, "height_cm": 0.0},
            "available_cm": {"width_cm": 0.0, "height_cm": 0.0},
            "depth_used": False,
        }

    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw = max(1, x2 - x1)
    bh = max(1, y2 - y1)

    cat = (category or "unknown").strip().lower().replace(" ", "_")
    prior_w, _, prior_h = CATEGORY_PRIORS_CM.get(cat, CATEGORY_PRIORS_CM["unknown"])

    # Height is less distorted by furniture yaw angle than width; weight 65/35
    px_per_cm_h = bh / max(15.0, prior_h)
    px_per_cm_w = bw / max(15.0, prior_w)
    if cat == "rug":
        px_per_cm = max(0.25, px_per_cm_w)
    else:
        px_per_cm = max(0.25, 0.65 * px_per_cm_h + 0.35 * px_per_cm_w)

    orig_w_cm = bw / px_per_cm
    orig_h_cm = bh / px_per_cm

    # Default clearance bounds without depth: conservative room envelope around object
    left_limit = max(0, x1 - int(max(bw * 0.65, w_img * 0.14)))
    right_limit = min(w_img, x2 + int(max(bw * 0.65, w_img * 0.14)))
    top_limit = max(0, y1 - int(max(bh * 0.55, h_img * 0.18)))
    depth_used = False

    if depth_map is not None and depth_map.shape[:2] == (h_img, w_img):
        depth_used = True
        obj_depths = depth_map[mask_arr > 0]
        z_obj = float(np.median(obj_depths))
        z_iqr = float(np.percentile(obj_depths, 75) - np.percentile(obj_depths, 25))
        # A pixel is an occluder/adjacent closer object if notably closer than the object
        near_thresh = z_obj + max(0.07, 1.15 * z_iqr)

        band_y1 = min(h_img - 1, y1 + int(bh * 0.20))
        band_y2 = max(band_y1 + 1, y2 - int(bh * 0.12))
        step = max(2, w_img // 200)

        # Scan left from x1
        left_limit = 0
        for x in range(x1 - step, -1, -step):
            col_z = float(np.percentile(depth_map[band_y1:band_y2, x], 75))
            if col_z > near_thresh:
                left_limit = x + step
                break

        # Scan right from x2
        right_limit = w_img
        for x in range(x2 + step, w_img, step):
            col_z = float(np.percentile(depth_map[band_y1:band_y2, x], 75))
            if col_z > near_thresh:
                right_limit = x - step
                break

        # Scan upward from y1 along central 70% of object width
        span_x1 = min(w_img - 1, x1 + int(bw * 0.15))
        span_x2 = max(span_x1 + 1, x2 - int(bw * 0.15))
        top_limit = 0
        v_step = max(2, h_img // 200)
        for y in range(y1 - v_step, -1, -v_step):
            row_z = float(np.percentile(depth_map[y, span_x1:span_x2], 75))
            if row_z > near_thresh:
                top_limit = y + v_step
                break

        # Cap horizontal free expansion to realistic maximum of 2.6x object width
        # unless depth clearly shows open wall/floor, and respect image margin
        left_limit = max(int(w_img * 0.02), left_limit)
        right_limit = min(int(w_img * 0.98), right_limit)
        top_limit = max(int(h_img * 0.03), top_limit)

    avail_w_px = max(bw, right_limit - left_limit)
    avail_h_px = max(bh, y2 - top_limit)

    return {
        "px_per_cm": round(px_per_cm, 3),
        "bbox": [x1, y1, x2, y2],
        "clearance_box": [int(left_limit), int(top_limit), int(right_limit), int(y2)],
        "original_cm": {
            "width_cm": round(orig_w_cm, 1),
            "height_cm": round(orig_h_cm, 1),
        },
        "available_cm": {
            "width_cm": round(avail_w_px / px_per_cm, 1),
            "height_cm": round(avail_h_px / px_per_cm, 1),
        },
        "depth_used": depth_used,
    }


def evaluate_furniture_fit(
    scene_geometry: dict[str, Any],
    product_dims: dict[str, Any],
    product_name: str | None = None,
    target_category: str | None = None,
) -> dict[str, Any]:
    """
    Compare candidate replacement product dimensions against estimated room
    clearance and original object size.
    """
    orig = scene_geometry.get("original_cm") or {}
    avail = scene_geometry.get("available_cm") or {}
    orig_w = max(10.0, float(orig.get("width_cm") or 80.0))
    orig_h = max(10.0, float(orig.get("height_cm") or 80.0))
    avail_w = max(orig_w, float(avail.get("width_cm") or orig_w * 1.4))
    avail_h = max(orig_h, float(avail.get("height_cm") or orig_h * 1.4))

    prod_w = max(10.0, float(product_dims.get("width_cm") or 80.0))
    prod_h = max(10.0, float(product_dims.get("height_cm") or 80.0))

    width_clearance_ratio = prod_w / avail_w
    height_clearance_ratio = prod_h / avail_h
    width_vs_orig = prod_w / orig_w
    height_vs_orig = prod_h / orig_h

    reasons: list[str] = []
    if width_clearance_ratio > 1.12:
        reasons.append(f"width {prod_w:.0f} cm exceeds available ~{avail_w:.0f} cm horizontal clearance")
    if height_clearance_ratio > 1.12:
        reasons.append(f"height {prod_h:.0f} cm exceeds available ~{avail_h:.0f} cm vertical clearance")
    if width_vs_orig > 2.05:
        reasons.append(f"{width_vs_orig:.1f}x wider than the original {target_category or 'item'} (~{orig_w:.0f} cm)")
    if height_vs_orig > 2.05:
        reasons.append(f"{height_vs_orig:.1f}x taller than the original {target_category or 'item'} (~{orig_h:.0f} cm)")

    if reasons:
        verdict = "too_large"
        summary = f"Too large for this spot: {'; '.join(reasons)}."
    elif (
        width_clearance_ratio > 0.88
        or height_clearance_ratio > 0.88
        or width_vs_orig > 1.50
        or height_vs_orig > 1.50
    ):
        verdict = "tight"
        summary = (
            f"Tight fit: product (~{prod_w:.0f}×{prod_h:.0f} cm) uses most of the "
            f"~{avail_w:.0f}×{avail_h:.0f} cm available space."
        )
    else:
        verdict = "fits"
        summary = (
            f"Fits well: product (~{prod_w:.0f}×{prod_h:.0f} cm) fits comfortably within "
            f"the ~{avail_w:.0f}×{avail_h:.0f} cm available space."
        )

    # Concise geometric scale instruction for generative models (FLUX.2 / Gemini)
    clamped_w_ratio = max(0.55, min(1.45, width_vs_orig))
    clamped_h_ratio = max(0.55, min(1.45, height_vs_orig))
    scale_guidance = (
        f"Render the replacement at realistic physical scale (~{prod_w:.0f} cm wide, ~{prod_h:.0f} cm tall, "
        f"roughly {clamped_w_ratio:.2f}x the width and {clamped_h_ratio:.2f}x the height of the original object), "
        "grounded firmly on the exact same floor contact plane without clipping walls or neighboring furniture."
    )

    return {
        "verdict": verdict,
        "fits": verdict != "too_large",
        "summary": summary,
        "product_cm": product_dims,
        "original_cm": {"width_cm": round(orig_w, 1), "height_cm": round(orig_h, 1)},
        "available_cm": {"width_cm": round(avail_w, 1), "height_cm": round(avail_h, 1)},
        "width_clearance_ratio": round(width_clearance_ratio, 3),
        "height_clearance_ratio": round(height_clearance_ratio, 3),
        "width_vs_original": round(width_vs_orig, 3),
        "height_vs_original": round(height_vs_orig, 3),
        "scale_guidance": scale_guidance,
        "product_name": product_name,
    }


class DepthEstimator:
    """Monocular relative depth estimator using Depth-Anything-V2-Small."""

    def __init__(self, model, processor) -> None:
        self.model = model
        self.processor = processor
        self.device = "cpu"
        self.backend = "depth-anything-v2-small"

    def to(self, device: str) -> "DepthEstimator":
        self.model.to(device)
        self.device = device
        return self

    @torch.inference_mode()
    def predict_depth(self, image: Image.Image) -> np.ndarray:
        """Return HxW float32 depth map normalized to [0, 1] (higher = closer)."""
        rgb = image.convert("RGB")
        inputs = self.processor(images=rgb, return_tensors="pt").to(self.device)
        outputs = self.model(**inputs)
        predicted = outputs.predicted_depth
        resized = torch.nn.functional.interpolate(
            predicted.unsqueeze(1),
            size=(rgb.height, rgb.width),
            mode="bicubic",
            align_corners=False,
        ).squeeze().detach().cpu().numpy().astype(np.float32)

        lo, hi = float(resized.min()), float(resized.max())
        if hi - lo < 1e-6:
            return np.zeros((rgb.height, rgb.width), dtype=np.float32)
        return (resized - lo) / (hi - lo)


def _load_depth_estimator() -> DepthEstimator:
    from transformers import AutoImageProcessor, AutoModelForDepthEstimation

    processor = AutoImageProcessor.from_pretrained(settings.depth_model)
    model = AutoModelForDepthEstimation.from_pretrained(settings.depth_model)
    model.eval()
    return DepthEstimator(model, processor)


def register_geometry_models() -> None:
    model_manager.register(
        "depth",
        loader=_load_depth_estimator,
        to_device_fn=lambda est, dev: est.to(dev),
    )
