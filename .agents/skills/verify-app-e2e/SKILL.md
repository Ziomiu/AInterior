---
name: verify-app-e2e
description: >-
  Use this skill to verify that AInterior came up cleanly after a deploy or code
  change: runs API smoke tests with a fake-email test account, checks Qdrant and
  Mongo state, inspects logs, and verifies key UI flows in Playwright/browser.
---

# Verify AInterior End-to-End

## 1. Automated API & Data Smoke Test
Run `deployment/verify_stack.py` against `http://127.0.0.1:80` (or the ngrok URL):
- Verifies `GET /api/health` returns `200`.
- Verifies nginx blocks `/api/internal/gpu-queue/status` (`404`) and `/api/docs` (`404`).
- Registers a throwaway fake-email account `e2e-<timestamp>@example.test` via `POST /api/auth/register`.
- Logs in via `POST /api/auth/login` and calls `GET /api/auth/me`.
- Calls `GET /api/furniture/health` and `GET /api/furniture/products` (verifies Qdrant catalog count).
- Calls `GET /api/model/panorama/models` (verifies panorama checkpoints are visible to ComfyUI).
- Optionally removes the throwaway test user from Mongo (`pracainz.users`) when `--cleanup` is passed.

## 2. Browser / Playwright UI Verification
1. Open the app (`https://utility-rover-fanatic.ngrok-free.dev` or tunneled `http://localhost:80`).
2. Register or log in with a fake-email account (`e2e-<timestamp>@example.test`) through the AuthModal.
3. Visit:
   - `/views/landing` — loads with zero console/page errors.
   - `/views/workflows/furniture-replace` — catalog loads (expect IKEA products with thumbnails), upload/UI controls render cleanly.
   - `/views/workflows/panorama-360` — model dropdown shows installed checkpoints including `RealVisXL V4` and `Juggernaut XL V9`.
   - `/views/gallery` — loads cleanly.
4. Inspect browser console and network responses: fail if any unexpected `4xx`/`5xx` or uncaught exceptions occur.

## 3. Container Log Check
```bash
docker logs --tail 60 praca-inzynierska-backend-1
docker logs --tail 60 praca-inzynierska-furniture-replace-1
docker logs --tail 40 praca-inzynierska-frontend-1
```
Confirm zero Python tracebacks, zero Mongo/Qdrant connection errors, and `gpu_queue_state.active == null` after checks finish.

## 4. Clean Up Test User
If not using `--cleanup`, delete only the exact `e2e-<timestamp>@example.test` document created during verification. Never delete existing user accounts.
