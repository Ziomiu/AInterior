"""
Replacement orchestration. Keeps the multi-model choreography (resize -> run ->
composite back at full res) out of the HTTP routes. Both entry points run inside
a job-queue worker thread, so they may block on GPU work freely.
"""
from __future__ import annotations

import logging

import numpy as np
import torch
from PIL import Image, ImageFilter

from app.config import settings
from app.jobs.queue import report_stage
from app.models.manager import model_manager
from app.utils.images import dilate_mask

logger = logging.getLogger("pipeline")

# SD1.5 / BrushNet are trained around 512px; running much larger degrades quality
# and VRAM. We process at a bounded working size and composite back at full res.
_MAX_SIDE = 768


def _work_size(w: int, h: int) -> tuple[int, int]:
    scale = min(1.0, _MAX_SIDE / max(w, h))
    nw, nh = int(w * scale), int(h * scale)
    # diffusion pipelines require dimensions divisible by 8
    return max(8, nw - nw % 8), max(8, nh - nh % 8)


def _composite(original: Image.Image, generated: Image.Image, mask: Image.Image, edge_blend: int = 0) -> Image.Image:
    """
    Put the generated pixels back only inside the mask, keeping the original
    background byte-for-byte. Guards against any drift from the resize round-trip.
    """
    generated = generated.resize(original.size, Image.LANCZOS)
    binary = mask.convert("L").resize(original.size, Image.NEAREST)
    selected = np.array(binary) > 127
    alpha = np.array(binary.filter(ImageFilter.GaussianBlur(edge_blend))) / 255.0 if edge_blend else selected.astype(float)
    alpha = np.where(selected, alpha, 0)[..., None]
    out = np.rint(alpha * np.array(generated.convert("RGB")) + (1 - alpha) * np.array(original.convert("RGB")))
    return Image.fromarray(out.astype(np.uint8), "RGB")


def expand_shadow_mask(
    mask: Image.Image,
    mask_growth: int = 12,
    shadow_expansion: bool = True,
) -> Image.Image:
    """
    Dilate the binary mask and optionally extend its lower footprint to cover
    cast floor/contact shadows beneath the furniture before LaMa removal.
    """
    mask_d = dilate_mask(mask, iterations=mask_growth)
    if not shadow_expansion:
        return mask_d

    arr = np.array(mask_d.convert("L")) > 127
    ys, xs = np.nonzero(arr)
    if len(xs) == 0:
        return mask_d

    h, w = arr.shape
    x1, x2 = int(xs.min()), int(xs.max()) + 1
    y1, y2 = int(ys.min()), int(ys.max()) + 1
    bw, bh = x2 - x1, y2 - y1

    out = arr.copy()
    # Expand bottom shadow zone downward and slightly outward along the floor plane
    foot_y1 = max(0, y1 + int(bh * 0.58))
    foot_y2 = min(h, y2 + max(10, int(bh * 0.16)))
    foot_x1 = max(0, x1 - max(8, int(bw * 0.12)))
    foot_x2 = min(w, x2 + max(8, int(bw * 0.12)))

    # Project lower silhouette downward into the floor contact zone
    lower_cols = np.any(arr[foot_y1:y2, :], axis=0)
    col_indices = np.nonzero(lower_cols)[0]
    if len(col_indices) > 0:
        cx1 = max(foot_x1, int(col_indices.min()) - max(8, int(bw * 0.10)))
        cx2 = min(foot_x2, int(col_indices.max()) + max(8, int(bw * 0.10)))
        out[min(h - 1, y2 - max(4, int(bh * 0.12))):foot_y2, cx1:cx2] = True

    return Image.fromarray((out.astype(np.uint8) * 255), mode="L")


def run_lama_erase(
    image: Image.Image,
    mask: Image.Image,
    mask_growth: int = 14,
    shadow_expansion: bool = True,
) -> Image.Image:
    """Erase the masked object (and optionally its cast shadows) with LaMa."""
    erase_mask = expand_shadow_mask(mask, mask_growth=mask_growth, shadow_expansion=shadow_expansion)
    report_stage("loading")
    with model_manager.use("lama") as lama:
        report_stage("cleaning")
        cleaned = lama(image, erase_mask)
    return _composite(image, cleaned, erase_mask, edge_blend=4)


def run_prompt_replace(
    image: Image.Image,
    mask: Image.Image,
    prompt: str,
    negative_prompt: str | None,
    steps: int,
    guidance_scale: float,
    seed: int = 0,
    quality: str = "balanced",
    mask_growth: int = 6,
    edge_blend: int = 2,
    clean_first: bool | None = None,
) -> tuple[Image.Image, Image.Image | None]:
    """LaMa clean -> BrushNet/SD/SDXL paint. Returns (final_composited, stage1_cleaned)."""
    mask_d = dilate_mask(mask, iterations=mask_growth)
    do_clean = settings.prompt_clean_first if clean_first is None else bool(clean_first)

    cleaned_full = None
    if do_clean:
        erase_mask = expand_shadow_mask(mask, mask_growth=max(mask_growth, 12), shadow_expansion=True)
        report_stage("loading")
        with model_manager.use("lama") as lama:
            report_stage("cleaning")
            cleaned_full = _composite(image, lama(image, erase_mask), erase_mask, edge_blend=4)

    w, h = image.size
    ww, wh = _work_size(w, h)
    cleaned = (cleaned_full if cleaned_full is not None else image).resize((ww, wh), Image.LANCZOS)
    mask_work = mask_d.resize((ww, wh), Image.NEAREST)

    report_stage("loading")
    with model_manager.use("prompt_quality" if quality == "quality" else "brushnet") as inpainter:
        generator = torch.Generator(device=model_manager.device).manual_seed(seed)
        report_stage("generating")
        result = inpainter.inpaint(
            image=cleaned,
            mask=mask_work,
            prompt=prompt,
            negative_prompt=negative_prompt,
            steps=steps,
            guidance=guidance_scale,
            generator=generator,
        )

    report_stage("compositing")
    final = _composite(cleaned_full if cleaned_full is not None else image, result, mask_d, edge_blend)
    return final, cleaned_full


def run_reference_replace(
    image: Image.Image,
    mask: Image.Image,
    product_image: Image.Image,
    ip_scale: float,
    steps: int,
    guidance_scale: float,
    seed: int = 0,
    prompt: str | None = None,
    mask_growth: int = 6,
    edge_blend: int = 2,
    negative_prompt: str | None = None,
    clean_first: bool = False,
) -> Image.Image:
    """Optional LaMa clean -> SD1.5-inpainting + IP-Adapter conditioned on the catalog product photo."""
    mask_d = dilate_mask(mask, iterations=mask_growth)
    base_image = image
    if clean_first:
        erase_mask = expand_shadow_mask(mask, mask_growth=max(mask_growth, 12), shadow_expansion=True)
        report_stage("loading")
        with model_manager.use("lama") as lama:
            report_stage("cleaning")
            base_image = _composite(image, lama(image, erase_mask), erase_mask, edge_blend=4)

    w, h = base_image.size
    ww, wh = _work_size(w, h)
    init = base_image.resize((ww, wh), Image.LANCZOS)
    mask_work = mask_d.resize((ww, wh), Image.NEAREST)

    report_stage("loading")
    with model_manager.use("ip_adapter") as pipe:
        pipe.set_ip_adapter_scale(ip_scale)
        generator = torch.Generator(device=model_manager.device).manual_seed(seed)
        report_stage("generating")
        result = pipe(
            prompt=prompt or "a piece of furniture, realistic, well lit, matching the room",
            negative_prompt=negative_prompt if negative_prompt is not None else "blurry, distorted, low quality, deformed",
            image=init,
            mask_image=mask_work,
            width=ww,
            height=wh,
            padding_mask_crop=settings.inpaint_crop_padding or None,
            ip_adapter_image=product_image,
            num_inference_steps=steps,
            guidance_scale=guidance_scale,
            strength=0.99,
            generator=generator,
        ).images[0]

    report_stage("compositing")
    return _composite(base_image, result, mask_d, edge_blend)
