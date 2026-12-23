---
name: add-backend-model
description: >-
  Use this skill when adding a new image generation, panorama, segmentation,
  inpainting, or matching model to either the AInterior ComfyUI backend or the
  furniture-replace-service microservice.
---

# Add a New Model to the AInterior Backend

First decide which execution engine owns the model:
- **Path A — ComfyUI backend (`backend/`)**: text-to-image, img2img, ControlNet, inpainting, outpainting, Panorama 360.
- **Path B — Furniture Replace (`furniture-replace-service/`)**: click segmentation, catalog matching, reference/prompt replacement.

Check **RTX 2080 Ti (11 GB VRAM)** compatibility first (fp16, `--lowvram --cpu-vae`, or `MAX_LOADED_HEAVY_MODELS=1` with CPU offload).

## Path A: ComfyUI Model (`backend/`)
1. Place checkpoint/upscaler in `/home/magisterka/AInterior/models/<subdir>/` or `/home/magisterka/AInterior-prod/extra-models/<subdir>/`.
   - Prefer `safetensors` over `.ckpt`/pickle. Record exact Hugging Face repo + revision SHA.
2. Register the model in code:
   - Standard workflows: update `model_versions`, `model_version_to_input_size`, and `model_version_to_megapixels` in `backend/controllers/model.py`.
   - Panorama 360: add an entry to `PANORAMA_MODELS` in `backend/utils/panorama.py` (`label`, `checkpoint`, `guidance_scale`, optional `width`/`height`).
3. Keep all calls routed through `_generate_with_gpu_slot(...)` so the shared GPU queue and 900s reconciliation monitor protect the GPU.
4. Expose the new model ID in the corresponding `frontend/src/views/workflows/` selector (or rely on `GET /model/panorama/models`, which auto-filters to installed checkpoints).
5. Run backend unit tests (`backend/tests/test_generation_schema.py`, `backend/tests/test_panorama.py`, `backend/tests/test_model_generation_client.py`).
6. Rebuild `backend` (and `frontend` if changed) on `biomobi` using the `biomobi-deploy` skill, and test one generation end-to-end while watching VRAM (`nvidia-smi`).

## Path B: Furniture Replace Model (`furniture-replace-service/`)
1. Add configuration field(s) (model repo ID, variant, default params) to `Settings` in `furniture-replace-service/app/config.py` and document in `.env.example`.
2. Wrap the model with `.to(device)` CPU↔GPU offload contract (follow `LaMaCleaner` / `PromptInpainter` in `app/models/inpainting.py`).
3. Register it lazily in `register_*_models()` (`app/models/segmentation.py`, `matching.py`, or `inpainting.py`) so service startup stays ~1 second and `ModelManager` loads weights only on first request.
4. Weights must cache under `DATA_DIR/weights` (`/srv/data/weights` in Docker) so they persist across container rebuilds.
5. Update `app/schemas.py` and the matching route in `app/api/` if a new request parameter/profile is exposed; mirror it in `backend/schemas/furniture.py`, `backend/controllers/furniture.py`, and `frontend/src/views/workflows/furniture-replace/FurnitureReplace.jsx`.
6. Keep GPU inference inside the shared GPU queue lease (`app/gpu_queue.py`).
7. Add/update unit tests in `furniture-replace-service/tests/` (`test_api.py`, `test_manager.py`, `test_inpainting.py`, or `test_pipeline.py`) and run them inside the `furniture-replace` container.
8. Verify `/v1/health` shows the new model registered, run one real inference on `biomobi`, and check idle offload after 30s (`model_manager` logs + `nvidia-smi`).
