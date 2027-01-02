"""
ComfyUI workflow builders and compositing helpers for SOTA furniture replacement
pipelines evaluated in the AInterior benchmark (RTX 2080 Ti, 11 GB VRAM):

- IC-Light fbc Frequency-Split Relighting (on top of FLUX.2 Klein 4B)
- ACE++ (FLUX.1-Fill-dev GGUF Q4_K_S + ACE++ Subject LoRA, horizontal diptych)
- Real dual-branch BrushNet SDXL (Juggernaut-XL v9 + optional IP-Adapter Plus SDXL)
"""
from __future__ import annotations

from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from utils.flux2 import compute_context_crop

# Verified ungated model weights on biomobi (/ainterior-panorama-models)
ICLIGHT_BASE_CKPT = "stable-diffusion-1-5.safetensors"
ICLIGHT_FBC_MODEL = "iclight_sd15_fbc.safetensors"

ACE_FILL_UNET = "flux1-fill-dev-Q4_K_S.gguf"
ACE_SUBJECT_LORA = "ace_plus_subject_lora16.safetensors"
ACE_T5_CLIP = "t5-v1_1-xxl-encoder-Q4_K_M.gguf"
ACE_CLIP_L = "clip_l.safetensors"
ACE_VAE = "ae.safetensors"
ACE_DEFAULT_STEPS = 16
ACE_DEFAULT_GUIDANCE = 30.0

BRUSHNET_SDXL_CKPT = "Juggernaut-XL_v9_RunDiffusionPhoto_v2.safetensors"
BRUSHNET_SDXL_MODEL = "segmentation_mask_brushnet_sdxl_v1.safetensors"
SDXL_IPADAPTER_MODEL = "ip-adapter-plus_sdxl_vit-h.safetensors"
SDXL_CLIP_VISION = "CLIP-ViT-H-14-laion2B-s32B-b79K.safetensors"
BRUSHNET_DEFAULT_STEPS = 25
BRUSHNET_DEFAULT_CFG = 6.5
BRUSHNET_DEFAULT_NEGATIVE = (
    "blurry, distorted, deformed, low quality, floating furniture, "
    "bad perspective, watermark, empty space"
)


def round_to_multiple(value: int, mult: int, minimum: int = 64, maximum: int = 1024) -> int:
    clamped = max(minimum, min(maximum, int(value)))
    return max(minimum, (clamped // mult) * mult)


def fit_dimensions(width: int, height: int, max_side: int, mult: int = 8) -> tuple[int, int]:
    scale = min(1.0, max_side / max(1, width, height))
    return (
        round_to_multiple(int(width * scale), mult, minimum=64, maximum=max_side),
        round_to_multiple(int(height * scale), mult, minimum=64, maximum=max_side),
    )


def dilate_mask(mask: Image.Image, px: int) -> Image.Image:
    mask_l = mask.convert("L")
    if px <= 0:
        return mask_l
    kernel = max(3, int(px) * 2 + 1)
    return mask_l.filter(ImageFilter.MaxFilter(size=kernel))


def composite_strict_mask(
    original: Image.Image,
    generated: Image.Image,
    mask: Image.Image,
    mask_growth: int = 8,
    edge_blend: int = 4,
) -> Image.Image:
    """Pixel-exact background composite that modifies only the dilated mask interior."""
    orig_rgb = original.convert("RGB")
    gen_resized = generated.convert("RGB").resize(orig_rgb.size, Image.LANCZOS)
    dilated = dilate_mask(mask.resize(orig_rgb.size, Image.NEAREST), mask_growth)
    selected = np.array(dilated) > 127
    if edge_blend > 0:
        alpha = np.array(dilated.filter(ImageFilter.GaussianBlur(edge_blend)), dtype=np.float32) / 255.0
        alpha = np.where(selected, alpha, 0.0)
    else:
        alpha = selected.astype(np.float32)
    a3 = alpha[..., None]
    blended = np.rint(
        a3 * np.array(gen_resized, dtype=np.float32)
        + (1.0 - a3) * np.array(orig_rgb, dtype=np.float32)
    )
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), "RGB")


# ---------------------------------------------------------------------------
# 1. IC-Light fbc Frequency-Split Relighting (post-stage for FLUX.2)
# ---------------------------------------------------------------------------

def prepare_iclight_inputs(
    original: Image.Image,
    replaced: Image.Image,
    mask: Image.Image,
    mask_growth: int = 14,
    max_side: int = 640,
) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int], Image.Image]:
    """
    Prepare (foreground_on_neutral_gray, background_crop, crop_box, dilated_crop_mask)
    for background-conditioned IC-Light fbc inference.
    """
    orig_rgb = original.convert("RGB")
    rep_rgb = replaced.convert("RGB").resize(orig_rgb.size, Image.LANCZOS)
    crop_box = compute_context_crop(orig_rgb.size, mask, expand=2.0)
    x1, y1, x2, y2 = crop_box
    cw, ch = x2 - x1, y2 - y1

    orig_crop = orig_rgb.crop(crop_box)
    rep_crop = rep_rgb.crop(crop_box)
    mask_crop = dilate_mask(mask.resize(orig_rgb.size, Image.NEAREST).crop(crop_box), mask_growth)

    ww, wh = fit_dimensions(cw, ch, max_side=max_side, mult=8)
    mask_small = mask_crop.resize((ww, wh), Image.NEAREST)
    fg_small = Image.composite(
        rep_crop.resize((ww, wh), Image.LANCZOS),
        Image.new("RGB", (ww, wh), (127, 127, 127)),
        mask_small,
    )
    bg_small = orig_crop.resize((ww, wh), Image.LANCZOS)
    return fg_small, bg_small, crop_box, mask_crop


def build_iclight_relight_workflow(
    fg_image_name: str,
    bg_image_name: str,
    prompt: str,
    seed: int = 42,
    steps: int = 20,
    cfg: float = 2.0,
) -> dict[str, Any]:
    """Build ComfyUI graph for IC-Light fbc background-conditioned relighting."""
    pos_text = f"{prompt.strip()}, natural interior lighting, realistic shadows, photographic"
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": ICLIGHT_BASE_CKPT}},
        "2": {
            "class_type": "LoadAndApplyICLightUnet",
            "inputs": {"model": ["1", 0], "model_path": ICLIGHT_FBC_MODEL},
        },
        "3": {"class_type": "LoadImage", "inputs": {"image": fg_image_name}},
        "4": {"class_type": "LoadImage", "inputs": {"image": bg_image_name}},
        "5": {"class_type": "VAEEncode", "inputs": {"pixels": ["3", 0], "vae": ["1", 2]}},
        "6": {"class_type": "VAEEncode", "inputs": {"pixels": ["4", 0], "vae": ["1", 2]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": pos_text, "clip": ["1", 1]}},
        "8": {
            "class_type": "CLIPTextEncode",
            "inputs": {"text": "lowres, bad anatomy, overexposed, flat lighting, cartoon", "clip": ["1", 1]},
        },
        "9": {
            "class_type": "ICLightConditioning",
            "inputs": {
                "positive": ["7", 0],
                "negative": ["8", 0],
                "vae": ["1", 2],
                "foreground": ["5", 0],
                "opt_background": ["6", 0],
                "multiplier": 0.18215,
            },
        },
        "10": {
            "class_type": "KSampler",
            "inputs": {
                "model": ["2", 0],
                "seed": int(seed),
                "steps": int(steps),
                "cfg": float(cfg),
                "sampler_name": "dpmpp_2m",
                "scheduler": "karras",
                "positive": ["9", 0],
                "negative": ["9", 1],
                "latent_image": ["9", 2],
                "denoise": 1.0,
            },
        },
        "11": {"class_type": "VAEDecode", "inputs": {"samples": ["10", 0], "vae": ["1", 2]}},
        "12": {"class_type": "SaveImage", "inputs": {"filename_prefix": "iclight_relight", "images": ["11", 0]}},
    }


def apply_iclight_frequency_transfer(
    replaced: Image.Image,
    relit_crop: Image.Image,
    crop_box: tuple[int, int, int, int],
    mask_crop: Image.Image,
    strength: float = 0.50,
    max_delta: float = 32.0,
    feather: int = 8,
) -> Image.Image:
    """
    Transfer ONLY the smooth low-frequency illumination field from IC-Light fbc
    onto the sharp replaced image inside the masked furniture region.
    Preserves 100% of FLUX.2's high-frequency texture & pattern sharpness while
    harmonizing ambient exposure, color cast, and shadows.
    """
    out = replaced.convert("RGB").copy()
    x1, y1, x2, y2 = crop_box
    cw, ch = x2 - x1, y2 - y1

    rep_crop = out.crop(crop_box)
    relit_full = relit_crop.convert("RGB").resize((cw, ch), Image.LANCZOS)

    blur_r = max(12, int(min(cw, ch) * 0.03))
    rep_lf = np.array(rep_crop.filter(ImageFilter.GaussianBlur(blur_r)), dtype=np.float32)
    relit_lf = np.array(relit_full.filter(ImageFilter.GaussianBlur(blur_r)), dtype=np.float32)

    delta_lf = np.clip(relit_lf - rep_lf, -float(max_delta), float(max_delta))
    rep_arr = np.array(rep_crop, dtype=np.float32)
    relit_sharp = np.clip(rep_arr + float(strength) * delta_lf, 0.0, 255.0)

    mask_aligned = mask_crop.convert("L").resize((cw, ch), Image.NEAREST)
    if feather > 0:
        alpha = np.array(mask_aligned.filter(ImageFilter.GaussianBlur(feather)), dtype=np.float32) / 255.0
    else:
        alpha = (np.array(mask_aligned) > 127).astype(np.float32)
    a3 = alpha[..., None]
    merged = np.rint(a3 * relit_sharp + (1.0 - a3) * rep_arr)
    out.paste(Image.fromarray(np.clip(merged, 0, 255).astype(np.uint8), "RGB"), (x1, y1))
    return out


# ---------------------------------------------------------------------------
# 2. ACE++ (FLUX.1-Fill-dev GGUF Q4_K_S) — Ultra Quality / Exact Background
# ---------------------------------------------------------------------------

def prepare_ace_plus_inputs(
    original: Image.Image,
    mask: Image.Image,
    ref_image: Image.Image | None = None,
    mask_growth: int = 12,
    max_side: int = 640,
) -> tuple[Image.Image, Image.Image, tuple[int, int, int, int], int, tuple[int, int]]:
    """
    Build the ComfyUI canvas and binary mask for ACE++ / FLUX.1-Fill-dev.
    - When `ref_image` is provided (catalog mode): constructs the official
      horizontal diptych `[Reference | RoomCrop]` with mask `[0 | CropMask]`.
    - When `ref_image` is None (prompt mode): returns `(RoomCrop, CropMask)` with
      `left_width = 0` for native FLUX.1-Fill-dev masked inpainting.
    """
    orig_rgb = original.convert("RGB")
    crop_box = compute_context_crop(orig_rgb.size, mask, expand=2.2)
    crop_orig = orig_rgb.crop(crop_box)
    crop_mask = dilate_mask(mask.resize(orig_rgb.size, Image.NEAREST).crop(crop_box), mask_growth)

    rw, rh = fit_dimensions(crop_orig.width, crop_orig.height, max_side=max_side, mult=16)
    right_panel = crop_orig.resize((rw, rh), Image.LANCZOS)
    right_mask = crop_mask.resize((rw, rh), Image.NEAREST)

    if ref_image is None:
        return right_panel, right_mask, crop_box, 0, (rw, rh)

    lw = round_to_multiple(min(512, max(384, int(rh * 0.8))), 16, minimum=256, maximum=512)
    left_panel = Image.new("RGB", (lw, rh), (255, 255, 255))
    rp = ref_image.convert("RGB").copy()
    rp.thumbnail((int(lw * 0.86), int(rh * 0.86)), Image.LANCZOS)
    left_panel.paste(rp, ((lw - rp.width) // 2, (rh - rp.height) // 2))

    diptych = Image.new("RGB", (lw + rw, rh), (255, 255, 255))
    diptych.paste(left_panel, (0, 0))
    diptych.paste(right_panel, (lw, 0))

    diptych_mask = Image.new("L", (lw + rw, rh), 0)
    diptych_mask.paste(right_mask, (lw, 0))
    return diptych, diptych_mask, crop_box, lw, (rw, rh)


def build_ace_plus_prompt(
    mode: str,
    target_category: str | None = None,
    user_prompt: str | None = None,
    product_meta: dict | None = None,
    scale_guidance: str | None = None,
) -> str:
    cat = (target_category or "furniture").strip().lower().replace("_", " ")
    if cat in ("", "unknown", "other object"):
        cat = "furniture"
    extra = (user_prompt or "").strip()
    scale_note = f" {scale_guidance.strip()}" if (scale_guidance or "").strip() else ""

    if mode == "reference":
        meta = product_meta or {}
        name = (meta.get("name") or "furniture piece").strip()
        details = [str(meta[k]).strip() for k in ("color", "material") if meta.get(k) and str(meta[k]).strip()]
        detail_clause = f" ({', '.join(details)})" if details else ""
        base = (
            f"A side-by-side comparison. The left image shows a studio photo of {name}{detail_clause}. "
            f"In the right interior room photo, the exact {name} ({cat}) from the left "
            "is naturally placed in the masked region, matching the room's 3D perspective, realistic scale, "
            "floor contact, natural ambient lighting, and soft cast shadows."
            f"{scale_note}"
        )
        if extra:
            base += f" Additional styling note: {extra}."
        return base

    return (
        f"In this interior room photo, {extra} is naturally placed in the masked region, "
        "matching the room's 3D perspective, realistic scale, floor contact, natural ambient lighting, "
        f"and soft cast shadows.{scale_note}"
    )


def build_ace_plus_workflow(
    canvas_image_name: str,
    mask_image_name: str,
    prompt: str,
    seed: int = 42,
    use_subject_lora: bool = True,
    steps: int = ACE_DEFAULT_STEPS,
    guidance: float = ACE_DEFAULT_GUIDANCE,
) -> dict[str, Any]:
    """Build ComfyUI graph for ACE++ (FLUX.1-Fill-dev GGUF Q4_K_S + optional Subject LoRA)."""
    wf: dict[str, Any] = {
        "1": {"class_type": "UnetLoaderGGUF", "inputs": {"unet_name": ACE_FILL_UNET}},
        "3": {
            "class_type": "DualCLIPLoaderGGUF",
            "inputs": {
                "clip_name1": ACE_T5_CLIP,
                "clip_name2": ACE_CLIP_L,
                "type": "flux",
            },
        },
        "4": {"class_type": "VAELoader", "inputs": {"vae_name": ACE_VAE}},
        "5": {"class_type": "LoadImage", "inputs": {"image": canvas_image_name}},
        "6": {"class_type": "LoadImage", "inputs": {"image": mask_image_name}},
        "7": {"class_type": "ImageToMask", "inputs": {"image": ["6", 0], "channel": "red"}},
        "8": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["3", 0]}},
        "9": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["3", 0]}},
        "10": {"class_type": "FluxGuidance", "inputs": {"conditioning": ["8", 0], "guidance": float(guidance)}},
        "11": {
            "class_type": "InpaintModelConditioning",
            "inputs": {
                "positive": ["10", 0],
                "negative": ["9", 0],
                "vae": ["4", 0],
                "pixels": ["5", 0],
                "mask": ["7", 0],
                "noise_mask": True,
            },
        },
    }

    model_src: list[Any] = ["1", 0]
    if use_subject_lora:
        wf["2"] = {
            "class_type": "LoraLoaderModelOnly",
            "inputs": {
                "model": ["1", 0],
                "lora_name": ACE_SUBJECT_LORA,
                "strength_model": 1.0,
            },
        }
        model_src = ["2", 0]

    wf["12"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": model_src,
            "seed": int(seed),
            "steps": int(steps),
            "cfg": 1.0,
            "sampler_name": "euler",
            "scheduler": "normal",
            "positive": ["11", 0],
            "negative": ["11", 1],
            "latent_image": ["11", 2],
            "denoise": 1.0,
        },
    }
    wf["13"] = {"class_type": "VAEDecode", "inputs": {"samples": ["12", 0], "vae": ["4", 0]}}
    wf["14"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": "ace_plus_fill", "images": ["13", 0]}}
    return wf


def composite_ace_plus_result(
    original: Image.Image,
    generated_canvas: Image.Image,
    crop_box: tuple[int, int, int, int],
    mask: Image.Image,
    left_width: int,
    right_size: tuple[int, int],
    mask_growth: int = 12,
    edge_blend: int = 6,
) -> Image.Image:
    """Extract the room panel from ACE++ output and paste back with pixel-exact background."""
    orig_rgb = original.convert("RGB")
    rw, rh = right_size
    if left_width > 0:
        gen_panel = generated_canvas.convert("RGB").crop((left_width, 0, left_width + rw, rh))
    else:
        gen_panel = generated_canvas.convert("RGB")

    x1, y1, x2, y2 = crop_box
    orig_crop = orig_rgb.crop(crop_box)
    mask_crop = mask.convert("L").resize(orig_rgb.size, Image.NEAREST).crop(crop_box)
    blended_crop = composite_strict_mask(orig_crop, gen_panel, mask_crop, mask_growth=mask_growth, edge_blend=edge_blend)
    out = orig_rgb.copy()
    out.paste(blended_crop, (x1, y1))
    return out


# ---------------------------------------------------------------------------
# 3. Real Dual-Branch BrushNet SDXL (Juggernaut-XL v9 + optional IP-Adapter)
# ---------------------------------------------------------------------------

def build_brushnet_sdxl_workflow(
    plate_image_name: str,
    mask_image_name: str,
    prompt: str,
    negative_prompt: str | None = None,
    ref_image_name: str | None = None,
    seed: int = 42,
    steps: int = BRUSHNET_DEFAULT_STEPS,
    cfg: float = BRUSHNET_DEFAULT_CFG,
    ip_scale: float = 0.80,
) -> dict[str, Any]:
    """
    Build ComfyUI graph for dual-branch BrushNet SDXL on Juggernaut-XL v9.
    Optionally attaches IP-Adapter Plus SDXL (CLIP-ViT-H-14) for catalog mode.
    """
    neg = (negative_prompt or "").strip() or BRUSHNET_DEFAULT_NEGATIVE
    wf: dict[str, Any] = {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": BRUSHNET_SDXL_CKPT}},
        "2": {"class_type": "BrushNetLoader", "inputs": {"brushnet": BRUSHNET_SDXL_MODEL, "dtype": "float16"}},
        "3": {"class_type": "LoadImage", "inputs": {"image": plate_image_name}},
        "4": {"class_type": "LoadImage", "inputs": {"image": mask_image_name}},
        "5": {"class_type": "ImageToMask", "inputs": {"image": ["4", 0], "channel": "red"}},
        "6": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["1", 1]}},
        "7": {"class_type": "CLIPTextEncode", "inputs": {"text": neg, "clip": ["1", 1]}},
    }

    model_src: list[Any] = ["1", 0]
    bn_scale = 1.0
    if ref_image_name:
        wf["20"] = {"class_type": "IPAdapterModelLoader", "inputs": {"ipadapter_file": SDXL_IPADAPTER_MODEL}}
        wf["21"] = {"class_type": "CLIPVisionLoader", "inputs": {"clip_name": SDXL_CLIP_VISION}}
        wf["22"] = {"class_type": "LoadImage", "inputs": {"image": ref_image_name}}
        wf["23"] = {
            "class_type": "IPAdapterAdvanced",
            "inputs": {
                "model": ["1", 0],
                "ipadapter": ["20", 0],
                "image": ["22", 0],
                "clip_vision": ["21", 0],
                "weight": float(ip_scale),
                "weight_type": "linear",
                "combine_embeds": "concat",
                "start_at": 0.0,
                "end_at": 1.0,
                "embeds_scaling": "V only",
            },
        }
        model_src = ["23", 0]
        bn_scale = 0.95

    wf["8"] = {
        "class_type": "BrushNet",
        "inputs": {
            "model": model_src,
            "vae": ["1", 2],
            "image": ["3", 0],
            "mask": ["5", 0],
            "brushnet": ["2", 0],
            "positive": ["6", 0],
            "negative": ["7", 0],
            "scale": bn_scale,
            "start_at": 0,
            "end_at": 10000,
        },
    }
    wf["9"] = {
        "class_type": "KSampler",
        "inputs": {
            "model": ["8", 0],
            "seed": int(seed),
            "steps": int(steps),
            "cfg": float(cfg),
            "sampler_name": "dpmpp_2m",
            "scheduler": "karras",
            "positive": ["8", 1],
            "negative": ["8", 2],
            "latent_image": ["8", 3],
            "denoise": 1.0,
        },
    }
    wf["10"] = {"class_type": "VAEDecode", "inputs": {"samples": ["9", 0], "vae": ["1", 2]}}
    wf["11"] = {"class_type": "SaveImage", "inputs": {"filename_prefix": "brushnet_sdxl", "images": ["10", 0]}}
    return wf
