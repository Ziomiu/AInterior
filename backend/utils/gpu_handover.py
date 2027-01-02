"""
Cross-container GPU VRAM handover helpers.

ComfyUI (`comfyui:8188`) and the Furniture Replacement microservice
(`furniture-replace:8000`) share a single RTX 2080 Ti (11 GB VRAM) mediated by
the Mongo-backed admission queue (`gpu_queue_state`).

While the queue prevents concurrent execution, PyTorch caches allocations
inside each container after a job finishes (e.g. ComfyUI retains ~7.8 GB after
FLUX.2, while furniture-replace retains CLIP + last heavy model). Calling the
peer container's unload endpoint right after acquiring the exclusive GPU lock
ensures:
  - Back-to-back jobs on the SAME engine stay 100% warm (only the idle peer is
    pinged, which is a ~1-2 ms no-op when already empty).
  - Switching between ComfyUI (FLUX.2 / SDXL / Panorama) and furniture-replace
    (SAM 2.1 / Grounding DINO / Depth / LaMa / BrushNet / IP-Adapter) always
    starts with clean VRAM and never triggers cross-container CUDA OOM.
"""
from __future__ import annotations

import logging
import os

import httpx

logger = logging.getLogger(__name__)
_HANDOVER_TIMEOUT_SECONDS = 15.0
_last_comfy_family: str | None = None


async def free_comfyui_vram(free_ram: bool = False) -> bool:
    """
    Ask ComfyUI to offload all models from GPU VRAM back to CPU RAM.
    - `free_ram=False` keeps ComfyUI's CPU node cache alive for lightweight
      furniture ops (detect/segment/erase/match), avoiding 160s disk reloads.
    - `free_ram=True` also clears ComfyUI's CPU cache before heavy diffusion
      in furniture-replace (SD 1.5 / IP-Adapter / SDXL) or when switching
      between heavy ComfyUI model families (FLUX.2 / ACE++ / BrushNet SDXL)
      so combined RAM stays well inside the 31 GB host budget without swap thrashing.
    """
    global _last_comfy_family
    url = os.getenv("COMFYUI_URL", "http://comfyui:8188").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(_HANDOVER_TIMEOUT_SECONDS, connect=3.0)) as client:
            resp = await client.post(f"{url}/free", json={"unload_models": True, "free_memory": bool(free_ram)})
            resp.raise_for_status()
            if free_ram:
                _last_comfy_family = None
            return True
    except httpx.HTTPError as exc:
        logger.warning("Could not release ComfyUI VRAM before furniture job: %s", exc)
        return False


async def prepare_comfy_family(family: str) -> None:
    """
    Manage ComfyUI CPU RAM cache across heavy model families on 31 GB RAM hosts.
    - On the first heavy request after a backend restart (`_last_comfy_family is None`)
      or when switching between different heavy families (`flux2` <-> `ace_plus` <-> `brushnet_sdxl`),
      clear ComfyUI's CPU cache (`free_ram=True`) so models never stack past container RAM limits.
    - Running lightweight `iclight` right after `flux2` frees only VRAM (`free_ram=False`)
      so FLUX.2 stays warm in CPU RAM for the next user request.
    """
    global _last_comfy_family
    if family == "iclight":
        await free_comfyui_vram(free_ram=False)
        return
    if _last_comfy_family != family:
        logger.info("Switching ComfyUI model family %s -> %s: releasing cached RAM+VRAM", _last_comfy_family, family)
        await free_comfyui_vram(free_ram=True)
    _last_comfy_family = family


async def offload_furniture_vram() -> bool:
    """Ask furniture-replace-service to offload GPU models and release heavy CPU caches."""
    url = os.getenv("FURNITURE_SERVICE_URL", "http://furniture-replace:8000").rstrip("/")
    key = os.getenv("FURNITURE_SERVICE_KEY", "")
    headers = {"X-Service-Key": key} if key else {}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(_HANDOVER_TIMEOUT_SECONDS, connect=3.0)) as client:
            resp = await client.post(f"{url}/v1/offload", headers=headers)
            resp.raise_for_status()
            return True
    except httpx.HTTPError as exc:
        logger.warning("Could not offload furniture-replace VRAM before ComfyUI job: %s", exc)
        return False


async def prepare_gpu_for(operation: str) -> None:
    """Release the peer container's cached VRAM (and heavy RAM when needed) before running `operation`."""
    if operation.startswith("furniture:"):
        heavy_ram_op = operation == "furniture:replace"
        await free_comfyui_vram(free_ram=heavy_ram_op)
    elif operation.startswith("comfyui:"):
        await offload_furniture_vram()
