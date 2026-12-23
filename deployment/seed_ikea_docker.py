#!/usr/bin/env python3
"""Seed the IKEA IE manifest into Qdrant (via furniture-replace) and MongoDB.

Designed to run inside the `backend` container where MONGO_URL, MONGO_DATABASE,
FURNITURE_SERVICE_URL, and utils.gpu_queue are already configured:

    docker cp data/ikea-ie-en praca-inzynierska-backend-1:/tmp/ikea-ie-en
    docker cp deployment/seed_ikea_docker.py praca-inzynierska-backend-1:/tmp/seed_ikea_docker.py
    docker exec praca-inzynierska-backend-1 python /tmp/seed_ikea_docker.py /tmp/ikea-ie-en
    docker exec praca-inzynierska-backend-1 rm -rf /tmp/ikea-ie-en /tmp/seed_ikea_docker.py
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import sys
from pathlib import Path

import requests

sys.path.insert(0, "/backend")
from database.mongo import db  # noqa: E402
from utils import gpu_queue  # noqa: E402


async def seed(dataset_dir: Path, refresh: bool = False) -> int:
    manifest_path = dataset_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing {manifest_path}")

    api_url = os.getenv("FURNITURE_SERVICE_URL", "http://furniture-replace:8000").rstrip("/")
    key = os.getenv("FURNITURE_SERVICE_KEY", "")
    headers = {"X-Service-Key": key} if key else {}

    collection = db["furniture_products"]
    products = json.loads(manifest_path.read_text(encoding="utf-8")).get("products", [])
    print(f"Found {len(products)} products in {manifest_path}; target DB={db.name}, API={api_url}", flush=True)

    # Check which IDs are already in Qdrant so we re-index any missing from Qdrant even if present in Mongo
    resp = requests.get(f"{api_url}/v1/catalog/products", params={"limit": 500}, headers=headers, timeout=30)
    resp.raise_for_status()
    qdrant_ids = {row["product_id"] for row in resp.json().get("products", [])}

    seeded = 0
    skipped = 0
    for product in products:
        product_id = product["product_id"]
        in_mongo = await collection.find_one({"_id": product_id, "status": "ready"}) is not None
        if in_mongo and product_id in qdrant_ids and not refresh:
            skipped += 1
            continue

        ref_path = dataset_dir / product["reference"]
        image_b64 = base64.b64encode(ref_path.read_bytes()).decode("ascii")
        payload = {
            "product_id": product_id,
            "name": product["name"],
            "category": product["category"],
            "price": product["price"],
            "currency": product.get("currency", "EUR"),
            "image": {"image_base64": image_b64},
        }
        ticket = await gpu_queue.enqueue("ikea-catalog-seed", "furniture:catalog-ingest")
        try:
            post = await asyncio.to_thread(
                requests.post,
                f"{api_url}/v1/catalog/products",
                headers={**headers, "X-GPU-Ticket": ticket},
                json=payload,
                timeout=120,
            )
            if post.status_code != 200 or post.json().get("product_id") != product_id:
                raise RuntimeError(f"Failed for {product['name']}: HTTP {post.status_code} {post.text[:200]}")
            await collection.update_one(
                {"_id": product_id},
                {"$set": {**product, "shared": True, "status": "ready", "import_source": "ikea-ie-en"}},
                upsert=True,
            )
            seeded += 1
            print(f"  [{seeded}] {product['category']:<8} {product['name']}", flush=True)
        except BaseException:
            await gpu_queue.cancel(ticket, "catalog_seed_failed")
            raise

    print(f"Done: seeded={seeded}, skipped={skipped}, total={len(products)}", flush=True)
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: seed_ikea_docker.py <dataset_dir> [--refresh]", file=sys.stderr)
        return 2
    refresh = "--refresh" in sys.argv[2:]
    return asyncio.run(seed(Path(sys.argv[1]), refresh=refresh))


if __name__ == "__main__":
    raise SystemExit(main())
