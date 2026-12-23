---
name: biomobi-deploy
description: >-
  Use this skill when connecting to the remote GPU host biomobi, pulling updates,
  rebuilding or restarting the AInterior production Docker stack, seeding Qdrant,
  checking ngrok, or inspecting live container logs.
---

# Deploy & Operate AInterior on `biomobi`

## 1. Establish SSH Access
Preferred (permanent key, if available):
`ssh -o BatchMode=yes biomobi hostname`

Fallback when `bastion.ii.agh.edu.pl` blocks shell/key login (ask user to run in their own PowerShell terminal, never ask for passwords):
```powershell
ssh -N -L 2222:172.29.96.12:22 lzegar@bastion.ii.agh.edu.pl
```
Then connect via:
```powershell
ssh -o BatchMode=yes -o ConnectTimeout=10 -o HostKeyAlias=172.29.96.12 -p 2222 -i ~/.ssh/id_ed25519_ainterior lzegar@127.0.0.1 "<cmd>"
```

## 2. Pre-Flight Safety Check
Before rebuilding or restarting any container, confirm the GPU queue is idle:
```bash
docker exec praca-inzynierska-mongo-1 mongosh "mongodb://admin:mongo@localhost:27017/pracainz?authSource=admin" --quiet --eval 'printjson(db.gpu_queue_state.findOne({_id:"shared-gpu"}, {active:1, queue:1}))'
docker exec praca-inzynierska-backend-1 curl -fsS --max-time 5 http://comfyui:8188/queue
```
Proceed only when `active: null`, `queue_running: []`, and `queue_pending: []`.

## 3. Update & Rebuild Cleanly
```bash
cd /home/magisterka/AInterior-prod
git pull --ff-only
docker compose -f docker-compose-production.yml build frontend backend furniture-replace
docker compose -f docker-compose-production.yml up -d
```
Do **not** run `docker compose down -v` and do **not** rebuild `comfyui` unless `comfyui/Dockerfile` changed (reusing the cached image saves ~20 minutes).

## 4. Seed or Refresh the IKEA Catalog in Qdrant
The preserved IKEA IE dataset (50 products, 10 categories) lives at `/home/magisterka/AInterior-prod/data/ikea-ie-en`.
Run the seeding script inside `praca-inzynierska-backend-1` (no host Python deps needed; uses internal Docker network `http://furniture-replace:8000` and `mongo`).

## 5. Check Health, ngrok & Logs
```bash
docker ps --format 'table {{.Names}}\t{{.Status}}\t{{.Ports}}'
curl -fsS http://127.0.0.1/api/health
systemctl --user status ainterior-ngrok --no-pager
docker logs --tail 40 praca-inzynierska-backend-1
docker logs --tail 40 praca-inzynierska-furniture-replace-1
```
Public URL: `https://utility-rover-fanatic.ngrok-free.dev`.
If `ngrok` stopped or was restarted, verify `systemctl --user is-active ainterior-ngrok`.

## 6. Clean Up Disk Safely
Never remove `praca-inzynierska_db_data` or `ainterior-gabi-*`.
Safe cleanup:
```bash
docker image prune -f
docker builder prune -af
docker system df
```
