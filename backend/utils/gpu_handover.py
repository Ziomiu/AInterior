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


async def free_comfyui_vram() -> bool:
    """
    Ask ComfyUI to offload all models from GPU VRAM back to CPU RAM.
    Keep `free_memory: False` so ComfyUI preserves its CPU node cache and avoids
    160-second cold disk reloads on the next FLUX.2 run while still releasing
    ~7.5 GB of GPU VRAM for furniture-replace.
    """
    url = os.getenv("COMFYUI_URL", "http://comfyui:8188").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(_HANDOVER_TIMEOUT_SECONDS, connect=3.0)) as client:
            resp = await client.post(f"{url}/free", json={"unload_models": True, "free_memory": False})
            resp.raise_for_status()
            return True
    except httpx.HTTPError as exc:
        logger.warning("Could not release ComfyUI VRAM before furniture job: %s", exc)
        return False


async def offload_furniture_vram() -> bool:
    """Ask furniture-replace-service to offload all GPU-resident models to CPU."""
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
    """Release the peer container's cached VRAM before running `operation`."""
    if operation.startswith("furniture:"):
        await free_comfyui_vram()
    elif operation.startswith("comfyui:"):
        await offload_furniture_vram()
