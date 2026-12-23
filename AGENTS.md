# AInterior — Agent Workspace Rules

## Architecture Overview
- `frontend/` — React 18 + Vite + Tailwind CSS, built into `nginx:alpine` in prod and served on host port `80` (proxied by `deployment/nginx.production.conf`).
- `backend/` — FastAPI + Motor/MongoDB (`gunicorn` with `UvicornWorker`, port `5555`, bound to `127.0.0.1:5555` in prod). Owns auth, gallery, canvases, ComfyUI proxy, Furniture Replace proxy, and the shared Mongo-backed GPU admission queue (`gpu_queue_state`).
- `comfyui/` — ComfyUI (`8188`, internal only) with `custom_nodes/ainterior_panorama` and `--lowvram --cpu-vae`.
- `furniture-replace-service/` — Standalone FastAPI GPU microservice (`8000`, internal only): SAM 2.1 click segmentation, CLIP matching, SD1.5/SDXL inpainting + IP-Adapter. Shares the GPU with ComfyUI via `POST /internal/gpu-queue/*`.
- `furniture-qdrant` — Qdrant vector DB (`qdrant/qdrant:v1.12.1`, `6333`, internal only) storing `catalog_products` (512-dim CLIP cosine embeddings).
- `mongo` — MongoDB (`27017`, bound to `127.0.0.1:27017` in prod), DB `pracainz`.
- Public exposure: `ainterior-ngrok.service` (systemd user unit on `biomobi`) forwards `https://utility-rover-fanatic.ngrok-free.dev` → `127.0.0.1:80`.

## Remote GPU Host (`biomobi`)
- Local laptop has weak resources — run GPU/backend/stack tests on `biomobi` (`172.29.96.12`, via `bastion.ii.agh.edu.pl`).
- Production checkout: `/home/magisterka/AInterior-prod` (owned by `lzegar`).
- Single compose file: `docker-compose-production.yml` + `.env` (copied from `.env.production.example`). Do **not** layer old release overrides.
- Shared model & weight caches reused via `.env`:
  - `MODELS_DIR=/home/magisterka/AInterior/models`
  - `EXTRA_MODELS_DIR=/home/magisterka/AInterior-prod/extra-models` (`RealVisXL_V4.0`, `Juggernaut-XL_v9`, `RealESRGAN_x4plus`)
  - `FURNITURE_DATA_DIR=/home/magisterka/AInterior/furniture-replace-service/data` (11 GB HF cache)
- Hardware budget: **RTX 2080 Ti (11 GB VRAM)**, 31 GB RAM. Keep `MAX_LOADED_HEAVY_MODELS=1`, `MODEL_IDLE_OFFLOAD_SECONDS=30`, and ComfyUI `--lowvram --cpu-vae`. Never run heavy ComfyUI and Furniture Replace jobs simultaneously.

## Safety Invariants (Never Violate)
1. **Never delete `praca-inzynierska_db_data`** (MongoDB volume; declared `external: true` in `docker-compose-production.yml`).
2. **Never touch `ainterior-gabi-*`** containers, volumes, or `/home/gabrieladumanska` — they belong to another user.
3. **Never print or commit secrets** (`backend/.env`, `ngrok.yml`, passwords, tokens, API keys). Never ask the user to paste SSH passwords into chat.
4. **`FURNITURE_SERVICE_KEY` is optional** on the isolated Docker network. `deployment/nginx.production.conf` blocks `/api/internal/` and `/api/(docs|redoc|openapi.json)`. Keep `5555` and `27017` bound to `127.0.0.1`.
5. **Preserve GPU queue reconciliation** (`COMFYUI_GENERATION_TIMEOUT_SECONDS = 900.0` and `_reconcile_comfyui_execution` in `backend/controllers/model.py`). Do not revert it.
6. **Before restarting backend/ComfyUI/furniture-replace**, verify `gpu_queue_state.active == null` and `http://comfyui:8188/queue` is empty.

## Verification Standard
After any deploy or feature change affecting backend/frontend/furniture-replace:
- Run unit tests inside the relevant container or Python env.
- Run `deployment/verify_stack.py` against `http://127.0.0.1:80` (creates a fake-email test account `e2e-<ts>@example.test`, checks auth, `/api/furniture/health`, `/api/furniture/products`, `/api/model/panorama/models`, Qdrant count, logs).
- Verify the affected UI route in a browser / Playwright and inspect container logs for tracebacks or 5xx responses.
