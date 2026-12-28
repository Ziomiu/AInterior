from PIL import Image, ImageFilter
import numpy as np

FLUX2_MODEL_ID = "flux2-klein-4b"
FLUX2_UNET = "flux-2-klein-4b.safetensors"
FLUX2_CLIP = "qwen_3_4b.safetensors"
FLUX2_VAE = "flux2-vae.safetensors"
FLUX2_DEFAULT_STEPS = 4
FLUX2_DEFAULT_CFG = 1.0


def round_to_16(value: int, minimum: int = 64, maximum: int = 1024) -> int:
    clamped = max(minimum, min(maximum, int(value)))
    return max(minimum, (clamped // 16) * 16)


def fit_flux2_dimensions(width: int, height: int, max_side: int = 768) -> tuple[int, int]:
    scale = min(1.0, max_side / max(width, height))
    return (
        round_to_16(int(width * scale), minimum=64, maximum=max_side),
        round_to_16(int(height * scale), minimum=64, maximum=max_side),
    )


def build_flux2_txt2img_workflow(
    prompt: str,
    width: int,
    height: int,
    seed: int,
    steps: int = FLUX2_DEFAULT_STEPS,
    cfg: float = FLUX2_DEFAULT_CFG,
) -> dict:
    w = round_to_16(width)
    h = round_to_16(height)
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": FLUX2_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": FLUX2_CLIP, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX2_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": w, "height": h}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "9": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": cfg}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "11": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["10", 0],
                "guider": ["9", 0],
                "sampler": ["8", 0],
                "sigmas": ["7", 0],
                "latent_image": ["6", 0],
            },
        },
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"filename_prefix": "flux2_txt2img", "images": ["12", 0]}},
    }


def build_flux2_edit_workflow(
    room_image_name: str,
    prompt: str,
    width: int,
    height: int,
    seed: int,
    ref_image_name: str | None = None,
    steps: int = FLUX2_DEFAULT_STEPS,
    cfg: float = FLUX2_DEFAULT_CFG,
) -> dict:
    w = round_to_16(width)
    h = round_to_16(height)
    workflow = {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": FLUX2_UNET, "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": FLUX2_CLIP, "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": FLUX2_VAE}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": prompt, "clip": ["2", 0]}},
        "5": {"class_type": "CLIPTextEncode", "inputs": {"text": "", "clip": ["2", 0]}},
        "20": {"class_type": "LoadImage", "inputs": {"image": room_image_name}},
        "21": {"class_type": "VAEEncode", "inputs": {"pixels": ["20", 0], "vae": ["3", 0]}},
        "22": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["4", 0], "latent": ["21", 0]}},
        "23": {"class_type": "ReferenceLatent", "inputs": {"conditioning": ["5", 0], "latent": ["21", 0]}},
        "6": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": w, "height": h, "batch_size": 1}},
        "7": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": w, "height": h}},
        "8": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "10": {"class_type": "RandomNoise", "inputs": {"noise_seed": int(seed)}},
        "11": {
            "class_type": "SamplerCustomAdvanced",
            "inputs": {
                "noise": ["10", 0],
                "guider": ["9", 0],
                "sampler": ["8", 0],
                "sigmas": ["7", 0],
                "latent_image": ["6", 0],
            },
        },
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"filename_prefix": "flux2_edit", "images": ["12", 0]}},
    }
    pos_out, neg_out = ["22", 0], ["23", 0]
    if ref_image_name:
        workflow["30"] = {"class_type": "LoadImage", "inputs": {"image": ref_image_name}}
        workflow["31"] = {"class_type": "VAEEncode", "inputs": {"pixels": ["30", 0], "vae": ["3", 0]}}
        workflow["32"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": pos_out, "latent": ["31", 0]}}
        workflow["33"] = {"class_type": "ReferenceLatent", "inputs": {"conditioning": neg_out, "latent": ["31", 0]}}
        pos_out, neg_out = ["32", 0], ["33", 0]
    workflow["9"] = {
        "class_type": "CFGGuider",
        "inputs": {"model": ["1", 0], "positive": pos_out, "negative": neg_out, "cfg": cfg},
    }
    return workflow


def composite_masked_replacement(
    original: Image.Image,
    generated: Image.Image,
    mask: Image.Image,
    mask_growth: int = 6,
    edge_blend: int = 2,
) -> Image.Image:
    """Composite generated pixels strictly inside the dilated mask onto the original image."""
    orig_rgb = original.convert("RGB")
    gen_resized = generated.convert("RGB").resize(orig_rgb.size, Image.LANCZOS)
    mask_l = mask.convert("L").resize(orig_rgb.size, Image.NEAREST)
    if mask_growth > 0:
        kernel = max(3, int(mask_growth) * 2 + 1)
        mask_l = mask_l.filter(ImageFilter.MaxFilter(size=kernel))
    selected = np.array(mask_l) > 127
    if edge_blend > 0:
        alpha = np.array(mask_l.filter(ImageFilter.GaussianBlur(edge_blend)), dtype=np.float32) / 255.0
    else:
        alpha = selected.astype(np.float32)
    alpha = np.where(selected, alpha, 0.0)[..., None]
    blended = np.rint(alpha * np.array(gen_resized, dtype=np.float32) + (1.0 - alpha) * np.array(orig_rgb, dtype=np.float32))
    return Image.fromarray(np.clip(blended, 0, 255).astype(np.uint8), "RGB")
