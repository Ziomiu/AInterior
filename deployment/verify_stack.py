#!/usr/bin/env python3
"""End-to-end smoke test for a running AInterior stack using a throwaway fake-email account."""
from __future__ import annotations

import argparse
import os
import secrets
import sys
import time

import requests


def check(cond: bool, msg: str) -> None:
    if not cond:
        print(f"FAIL: {msg}", file=sys.stderr)
        raise SystemExit(1)
    print(f"OK:   {msg}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://127.0.0.1:80")
    ap.add_argument("--min-products", type=int, default=1)
    ap.add_argument("--min-panorama-models", type=int, default=1)
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--email-prefix", default="e2e")
    ap.add_argument("--print-creds", action="store_true", help="Print generated fake email/password for Playwright reuse")
    args = ap.parse_args()

    base = args.base_url.rstrip("/")
    s = requests.Session()
    s.headers["ngrok-skip-browser-warning"] = "1"

    # 1. Public landing & health
    r = s.get(f"{base}/", timeout=args.timeout)
    check(r.status_code == 200 and "<html" in r.text.lower(), f"Landing HTTP {r.status_code}")

    r = s.get(f"{base}/api/health", timeout=args.timeout)
    check(r.status_code == 200 and r.json().get("status") == "ok", f"/api/health -> {r.status_code} {r.text}")

    # 2. Verify nginx blocks internal endpoints and API docs
    for blocked in ("/api/internal/gpu-queue/status", "/api/docs", "/api/openapi.json"):
        rb = s.get(f"{base}{blocked}", timeout=args.timeout)
        check(rb.status_code == 404, f"{blocked} blocked (HTTP {rb.status_code})")

    # 3. Register + login throwaway fake-email account
    ts = int(time.time())
    email = f"{args.email_prefix}-{ts}@example.com"
    password = f"Test!{secrets.token_urlsafe(12)}"
    reg = s.post(
        f"{base}/api/auth/register",
        json={"first_name": "E2E", "last_name": "Tester", "email": email, "password": password, "role": "user"},
        timeout=args.timeout,
    )
    check(reg.status_code == 200, f"Register {email} -> HTTP {reg.status_code} {reg.text[:200]}")

    login = s.post(
        f"{base}/api/auth/login",
        json={"email": email, "password": password},
        timeout=args.timeout,
    )
    check(login.status_code == 200 and "access_token" in login.json(), f"Login -> HTTP {login.status_code}")
    token = login.json()["access_token"]
    auth = {"Authorization": f"Bearer {token}"}

    me = s.get(f"{base}/api/auth/me", headers=auth, timeout=args.timeout)
    check(me.status_code == 200 and me.json().get("email") == email, f"/api/auth/me -> {email}")

    # 4. Furniture Replace health & catalog
    fh = s.get(f"{base}/api/furniture/health", headers=auth, timeout=args.timeout)
    check(fh.status_code == 200, f"/api/furniture/health -> HTTP {fh.status_code} ({len(fh.json().get('models', []))} models)")

    fp = s.get(f"{base}/api/furniture/products", headers=auth, timeout=60)
    check(fp.status_code == 200, f"/api/furniture/products -> HTTP {fp.status_code}")
    products = fp.json().get("products", [])
    check(len(products) >= args.min_products, f"Catalog products count = {len(products)} (>= {args.min_products})")

    # 5. Panorama models
    pm = s.get(f"{base}/api/model/panorama/models", headers=auth, timeout=args.timeout)
    check(pm.status_code == 200, f"/api/model/panorama/models -> HTTP {pm.status_code}")
    pmodels = pm.json().get("models", pm.json() if isinstance(pm.json(), list) else [])
    model_ids = [m["id"] if isinstance(m, dict) else m for m in pmodels]
    check(len(model_ids) >= args.min_panorama_models, f"Panorama models = {model_ids}")

    # 6. Gallery loads cleanly
    gal = s.get(f"{base}/api/gallery/", headers=auth, timeout=args.timeout)
    check(gal.status_code == 200, f"/api/gallery/ -> HTTP {gal.status_code}")

    if args.print_creds:
        print(f"TEST_EMAIL={email}")
        print(f"TEST_PASSWORD={password}")
    print("ALL SMOKE CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
