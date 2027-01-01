import numpy as np
from PIL import Image, ImageFilter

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


def mask_bbox(mask: Image.Image) -> tuple[int, int, int, int] | None:
    arr = np.array(mask.convert("L"))
    ys, xs = np.nonzero(arr > 127)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def compute_context_crop(
    image_size: tuple[int, int],
    mask: Image.Image,
    expand: float = 2.2,
    full_frame_threshold: float = 0.65,
) -> tuple[int, int, int, int]:
    """
    Compute a generous context crop around the masked object so FLUX.2 focuses
    its resolution on the target area while keeping enough room context for
    perspective, lighting, and cast shadows. Falls back to full frame when the
    mask already covers most of the image.
    """
    w, h = image_size
    box = mask_bbox(mask.resize((w, h), Image.NEAREST))
    if box is None:
        return 0, 0, w, h

    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if (bw * bh) / max(1, w * h) >= full_frame_threshold:
        return 0, 0, w, h

    cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
    crop_w = min(w, max(int(bw * expand), int(w * 0.5)))
    crop_h = min(h, max(int(bh * expand), int(h * 0.5)))

    left = int(round(cx - crop_w / 2.0))
    top = int(round(cy - crop_h / 2.0))
    left = max(0, min(w - crop_w, left))
    top = max(0, min(h - crop_h, top))
    return left, top, left + crop_w, top + crop_h


def describe_mask_location(crop_size: tuple[int, int], mask_in_crop: Image.Image) -> str:
    """Return a natural-language spatial anchor (e.g. 'left-center foreground') for the masked object."""
    cw, ch = crop_size
    box = mask_bbox(mask_in_crop.resize((cw, ch), Image.NEAREST))
    if box is None:
        return "in the center of the room"
    x1, y1, x2, y2 = box
    cx = ((x1 + x2) / 2.0) / max(1, cw)
    cy = ((y1 + y2) / 2.0) / max(1, ch)

    horiz = "left" if cx < 0.38 else ("right" if cx > 0.62 else "center")
    vert = "background" if cy < 0.38 else ("foreground" if cy > 0.62 else "midground")
    return f"in the {horiz} {vert}"


def build_furniture_replace_prompt(
    mode: str,
    location: str,
    target_category: str | None = None,
    user_prompt: str | None = None,
    product_meta: dict | None = None,
    scale_guidance: str | None = None,
    erased_plate: bool = False,
) -> str:
    """Build a crisp, unambiguous editing instruction for FLUX.2 Klein 4B."""
    cat = (target_category or "").strip().lower().replace("_", " ")
    target_noun = f"the {cat}" if cat and cat not in ("unknown", "other object") else "the furniture item"
    extra = (user_prompt or "").strip()
    scale_note = f" {scale_guidance.strip()}" if (scale_guidance or "").strip() else ""

    if mode == "reference":
        meta = product_meta or {}
        name = (meta.get("name") or "furniture piece").strip()
        details = [
            str(meta[k]).strip()
            for k in ("color", "material")
            if meta.get(k) and str(meta[k]).strip()
        ]
        detail_clause = f" ({', '.join(details)})" if details else ""
        if erased_plate:
            lead = (
                f"Place the exact {name}{detail_clause} shown in the second image into the cleared "
                f"space located {location} of the first image, sized naturally to match the surrounding furniture."
            )
        else:
            lead = (
                f"Replace ONLY {target_noun} located {location} of the first image with the exact "
                f"{name}{detail_clause} shown in the second image."
            )
        base = (
            f"{lead} "
            "Match the room's camera angle, 3D perspective, realistic scale, floor contact, "
            "natural lighting, and soft cast shadows."
            f"{scale_note} "
            "Do NOT move, remove, or alter any other furniture, walls, artwork, lamps, or decor."
        )
        if extra:
            base += f" Additional styling note: {extra}."
        return base

    if erased_plate:
        lead = f"Place {extra} into the open cleared floor area located {location} of this room."
    else:
        lead = f"Replace ONLY {target_noun} located {location} of this room with: {extra}."
    return (
        f"{lead} "
        "Match the room's camera angle, 3D perspective, realistic scale, floor contact, "
        "natural lighting, and soft cast shadows."
        f"{scale_note} "
        "Do NOT move, remove, or alter any other furniture, walls, artwork, lamps, or decor."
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


def _rgb_to_lab_approx(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Fast opponent-color (luminance, warm-cool, green-magenta) space for lighting alignment."""
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    lum = 0.299 * r + 0.587 * g + 0.114 * b
    rg = r - g
    yb = 0.5 * (r + g) - b
    return lum, rg, yb


def harmonize_lighting_and_shadows(
    orig_crop: np.ndarray,
    gen_crop: np.ndarray,
    context_ring: np.ndarray,
    strength: float = 0.55,
) -> np.ndarray:
    """
    Align color temperature and ambient exposure of the generated crop to the
    unchanged room border ring, preventing warm/cool lighting seams while
    preserving the replacement furniture's true colors.
    """
    if strength <= 0 or not np.any(context_ring):
        return gen_crop

    o_lum, o_rg, o_yb = _rgb_to_lab_approx(orig_crop)
    g_lum, g_rg, g_yb = _rgb_to_lab_approx(gen_crop)

    # Match ambient exposure & white balance gently using the untouched ring
    d_lum = float(np.mean(o_lum[context_ring]) - np.mean(g_lum[context_ring]))
    d_rg = float(np.mean(o_rg[context_ring]) - np.mean(g_rg[context_ring]))
    d_yb = float(np.mean(o_yb[context_ring]) - np.mean(g_yb[context_ring]))

    # Clamp shifts so extreme crops never tint furniture unnaturally
    d_lum = float(np.clip(d_lum, -18.0, 18.0)) * strength
    d_rg = float(np.clip(d_rg, -12.0, 12.0)) * strength
    d_yb = float(np.clip(d_yb, -12.0, 12.0)) * strength

    adj = gen_crop.copy()
    adj[..., 0] += d_lum + 0.5 * d_rg + 0.35 * d_yb
    adj[..., 1] += d_lum - 0.5 * d_rg + 0.35 * d_yb
    adj[..., 2] += d_lum - 0.65 * d_yb
    return np.clip(adj, 0.0, 255.0)


def blend_context_replacement(
    original: Image.Image,
    generated_crop: Image.Image,
    crop_box: tuple[int, int, int, int],
    mask: Image.Image,
    mask_growth: int = 10,
    feather: int = 10,
    diff_threshold: float = 18.0,
    harmonize_lighting: bool = True,
) -> Image.Image:
    """
    Blend a generated context crop back into the full-resolution original room.

    Uses a diff-aware union mask + contact-shadow preservation + optional ambient
    lighting harmonization inside a generous allowed zone around the selected
    furniture:
    - Always replaces the dilated SAM mask (removes old furniture cleanly).
    - Preserves taller/wider replacement silhouettes and realistic floor contact
      shadows detected via pixel & luminance difference inside the allowed zone.
    - Aligns ambient exposure/color temperature to the untouched border ring.
    - Keeps every untouched room pixel byte-for-byte identical at original
      resolution (zero background drift).
    """
    orig_rgb = original.convert("RGB")
    x1, y1, x2, y2 = crop_box
    cw, ch = x2 - x1, y2 - y1

    orig_crop = orig_rgb.crop(crop_box)
    gen_resized = generated_crop.convert("RGB").resize((cw, ch), Image.LANCZOS)
    mask_crop = mask.convert("L").resize(orig_rgb.size, Image.NEAREST).crop(crop_box)

    if mask_growth > 0:
        kernel = max(3, int(mask_growth) * 2 + 1)
        dilated_mask = mask_crop.filter(ImageFilter.MaxFilter(size=kernel))
    else:
        dilated_mask = mask_crop

    base_region = np.array(dilated_mask) > 127

    # Allowed expansion zone: generous padding around the SAM mask inside the crop
    # so taller backs, wide sofas, slim floor lamps with wider shades, tables, and
    # floor shadows are preserved without letting distant objects drift.
    mbox = mask_bbox(mask_crop)
    allowed_zone = np.zeros((ch, cw), dtype=bool)
    shadow_zone = np.zeros((ch, cw), dtype=bool)
    if mbox is not None:
        mx1, my1, mx2, my2 = mbox
        mbw = mx2 - mx1
        mbh = my2 - my1
        # Scale horizontal padding using both width and a fraction of height so
        # slim vertical items (e.g. floor lamps) still get room for wider shades/bases.
        pad_x = max(40, int(max(mbw, mbh * 0.35) * 0.38))
        pad_y_top = max(36, int(max(mbh, mbw * 0.3) * 0.45))
        pad_y_bottom = max(28, int(mbh * 0.25))
        ax1 = max(0, mx1 - pad_x)
        ay1 = max(0, my1 - pad_y_top)
        ax2 = min(cw, mx2 + pad_x)
        ay2 = min(ch, my2 + pad_y_bottom)
        allowed_zone[ay1:ay2, ax1:ax2] = True
        # Floor contact-shadow zone near the bottom of the furniture
        sy1 = max(ay1, my1 + int(mbh * 0.65))
        shadow_zone[sy1:ay2, ax1:ax2] = True
    else:
        allowed_zone[:, :] = True

    orig_arr = np.array(orig_crop, dtype=np.float32)
    gen_arr = np.array(gen_resized, dtype=np.float32)

    if harmonize_lighting:
        context_ring = (~allowed_zone)
        if np.sum(context_ring) < 64:
            context_ring = ~base_region
        gen_arr = harmonize_lighting_and_shadows(orig_arr, gen_arr, context_ring)

    # Detect actual generated object/shadow pixels inside the allowed zone
    delta = np.mean(np.abs(gen_arr - orig_arr), axis=2)
    orig_lum = 0.299 * orig_arr[..., 0] + 0.587 * orig_arr[..., 1] + 0.114 * orig_arr[..., 2]
    gen_lum = 0.299 * gen_arr[..., 0] + 0.587 * gen_arr[..., 1] + 0.114 * gen_arr[..., 2]
    # Preserve soft cast shadows beneath the furniture even when subtle (< diff_threshold)
    contact_shadow = shadow_zone & ((orig_lum - gen_lum) >= 7.0)
    changed = ((delta >= diff_threshold) & allowed_zone) | contact_shadow

    # Smooth the diff mask to close small holes and remove isolated JPEG noise
    changed_img = Image.fromarray((changed.astype(np.uint8) * 255), mode="L")
    changed_img = changed_img.filter(ImageFilter.MinFilter(size=3))
    changed_img = changed_img.filter(ImageFilter.MaxFilter(size=11))
    union_mask = base_region | (np.array(changed_img) > 127)

    # Soft feathering for seamless transitions into floor/wall lighting
    union_img = Image.fromarray((union_mask.astype(np.uint8) * 255), mode="L")
    if feather > 0:
        alpha = np.array(union_img.filter(ImageFilter.GaussianBlur(feather)), dtype=np.float32) / 255.0
        # Keep the interior of the SAM mask at full 1.0 opacity
        alpha = np.maximum(alpha, (np.array(mask_crop) > 127).astype(np.float32))
    else:
        alpha = union_mask.astype(np.float32)

    # Fade alpha cleanly to 0 at crop borders that don't touch the original image edge
    border = min(16, cw // 8, ch // 8)
    if border > 1:
        ramp = np.linspace(0.0, 1.0, border, dtype=np.float32)
        if x1 > 0:
            alpha[:, :border] *= ramp[None, :]
        if x2 < orig_rgb.width:
            alpha[:, -border:] *= ramp[::-1][None, :]
        if y1 > 0:
            alpha[:border, :] *= ramp[:, None]
        if y2 < orig_rgb.height:
            alpha[-border:, :] *= ramp[::-1, None]

    alpha_3 = alpha[..., None]
    blended_crop = np.rint(alpha_3 * gen_arr + (1.0 - alpha_3) * orig_arr)
    blended_img = Image.fromarray(np.clip(blended_crop, 0, 255).astype(np.uint8), "RGB")

    result = orig_rgb.copy()
    result.paste(blended_img, (x1, y1))
    return result


def composite_masked_replacement(
    original: Image.Image,
    generated: Image.Image,
    mask: Image.Image,
    mask_growth: int = 6,
    edge_blend: int = 2,
) -> Image.Image:
    """Strict mask-only composite onto the original image."""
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
