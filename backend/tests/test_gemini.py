import base64
from io import BytesIO
import os
import unittest
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from controllers import gemini as gemini_controller
from schemas.gemini import GeminiGenerateRequest
from utils import gemini_quota
from utils.auth_helpers import get_current_user


def _make_png_b64(color=(120, 140, 160), size=(64, 48)) -> str:
    img = Image.new("RGB", size, color)
    buf = BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _fake_gemini_response(image_b64: str, text: str = "Done"):
    return {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"text": text},
                        {"inlineData": {"mimeType": "image/png", "data": image_b64}},
                    ]
                },
            }
        ]
    }


class _FakeAsyncClient:
    def __init__(self, handler, *args, **kwargs):
        self._handler = handler

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    async def post(self, url, headers=None, json=None):
        return self._handler("POST", url, headers=headers, json=json)

    async def get(self, url, params=None, headers=None):
        return self._handler("GET", url, params=params, headers=headers)


def _mock_httpx_response(status_code: int, json_body: dict):
    resp = MagicMock()
    resp.status_code = status_code
    resp.is_success = 200 <= status_code < 300
    resp.json.return_value = json_body
    resp.text = str(json_body)
    return resp


class GeminiControllerTests(unittest.TestCase):
    def setUp(self):
        self.app = FastAPI()
        self.app.include_router(gemini_controller.gemini_router, prefix="/gemini")
        self.app.dependency_overrides[get_current_user] = lambda: {"_id": "507f1f77bcf86cd799439011"}
        self.client = TestClient(self.app)
        self.sample_png = _make_png_b64()
        self.save_patch = patch.object(
            gemini_controller, "save_image_record", AsyncMock(return_value="507f1f77bcf86cd799439099")
        )
        self.save_mock = self.save_patch.start()

    def tearDown(self):
        self.save_patch.stop()
        self.client.close()

    def test_status_works_without_admin_key(self):
        with patch.dict(os.environ, {"GEMINI_ADMIN_API_KEY": ""}, clear=False):
            response = self.client.get("/gemini/status")
        self.assertEqual(response.status_code, 200)
        body = response.json()
        self.assertFalse(body["quota"]["admin_key_configured"])
        self.assertFalse(body["quota"]["admin_quota_enabled"])
        self.assertIn("gemini-3.1-flash-image-preview", [m["id"] for m in body["models"]])
        self.assertEqual(response.headers.get("cache-control"), "no-store")

    def test_generate_rejects_unknown_model(self):
        response = self.client.post(
            "/gemini/generate",
            json={"model": "../../etc/passwd", "mode": "text-to-image", "prompt": "sofa"},
            headers={"X-Gemini-Api-Key": "AIzaSyTestKey1234567890"},
        )
        self.assertEqual(response.status_code, 422)

    def test_generate_requires_byok_header_when_not_using_admin(self):
        response = self.client.post(
            "/gemini/generate",
            json={"model": "gemini-3.1-flash-image-preview", "mode": "text-to-image", "prompt": "living room"},
        )
        self.assertEqual(response.status_code, 400)
        self.assertIn("X-Gemini-Api-Key", response.json()["detail"])

    def test_generate_byok_sends_expected_payload_and_parses_image(self):
        captured = {}

        def handler(method, url, headers=None, json=None, **kwargs):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return _mock_httpx_response(200, _fake_gemini_response(self.sample_png, "Here you go"))

        with patch.object(gemini_controller.httpx, "AsyncClient", lambda *a, **kw: _FakeAsyncClient(handler)):
            response = self.client.post(
                "/gemini/generate",
                json={
                    "model": "gemini-3.1-flash-image-preview",
                    "mode": "text-to-image",
                    "prompt": "Scandinavian living room",
                    "negative_prompt": "blurry",
                    "aspect_ratio": "16:9",
                    "image_size": "2K",
                },
                headers={"X-Gemini-Api-Key": "AIzaSyValidTestKey_123456"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(captured["url"], "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.1-flash-image-preview:generateContent")
        self.assertEqual(captured["headers"]["x-goog-api-key"], "AIzaSyValidTestKey_123456")
        self.assertNotIn("key=", captured["url"])
        gen_cfg = captured["json"]["generationConfig"]
        self.assertEqual(gen_cfg["responseModalities"], ["TEXT", "IMAGE"])
        self.assertEqual(gen_cfg["imageConfig"], {"aspectRatio": "16:9", "imageSize": "2K"})
        self.assertNotIn("temperature", gen_cfg)
        self.assertNotIn("topP", gen_cfg)
        self.assertIn("Avoid: blurry", captured["json"]["contents"][0]["parts"][0]["text"])

        body = response.json()
        self.assertEqual(body["width"], 64)
        self.assertEqual(body["height"], 48)
        self.assertEqual(body["key_source"], "byok")
        self.assertEqual(body["note"], "Here you go")
        self.save_mock.assert_awaited_once()
        saved_meta = self.save_mock.await_args.kwargs["metadata"]
        self.assertNotIn("AIzaSyValidTestKey_123456", str(saved_meta))

    def test_furniture_replace_sends_room_mask_and_reference_images(self):
        captured = {}

        def handler(method, url, headers=None, json=None, **kwargs):
            captured["json"] = json
            return _mock_httpx_response(200, _fake_gemini_response(self.sample_png))

        with patch.object(gemini_controller.httpx, "AsyncClient", lambda *a, **kw: _FakeAsyncClient(handler)):
            response = self.client.post(
                "/gemini/generate",
                json={
                    "model": "gemini-3-pro-image-preview",
                    "mode": "furniture-replace",
                    "prompt": "Place it naturally",
                    "image_base64": self.sample_png,
                    "mask_base64": self.sample_png,
                    "reference_image_base64": self.sample_png,
                    "reference_name": "STRANDMON Armchair",
                    "save_to_gallery": False,
                },
                headers={"X-Gemini-Api-Key": "AIzaSyValidTestKey_123456"},
            )

        self.assertEqual(response.status_code, 200)
        parts = captured["json"]["contents"][0]["parts"]
        self.assertEqual(len(parts), 4)
        self.assertIn("inlineData", parts[0])
        self.assertIn("inlineData", parts[1])
        self.assertIn("inlineData", parts[2])
        self.assertIn("STRANDMON Armchair", parts[3]["text"])
        self.save_mock.assert_not_awaited()

    def test_error_response_redacts_api_key(self):
        secret = "AIzaSySecretKeyShouldNotLeak123"

        def handler(method, url, headers=None, json=None, **kwargs):
            return _mock_httpx_response(400, {"error": {"message": f"Bad request for key {secret}"}})

        with patch.object(gemini_controller.httpx, "AsyncClient", lambda *a, **kw: _FakeAsyncClient(handler)):
            response = self.client.post(
                "/gemini/generate",
                json={"model": "gemini-3.1-flash-image-preview", "mode": "text-to-image", "prompt": "lamp"},
                headers={"X-Gemini-Api-Key": secret},
            )

        self.assertEqual(response.status_code, 400)
        self.assertNotIn(secret, response.json()["detail"])

    def test_admin_key_quota_refunds_on_upstream_500(self):
        def handler(method, url, headers=None, json=None, **kwargs):
            return _mock_httpx_response(500, {"error": {"message": "internal error"}})

        with patch.dict(os.environ, {"GEMINI_ADMIN_API_KEY": "AIzaSyAdminKey1234567890", "GEMINI_ADMIN_DAILY_LIMIT": "10", "GEMINI_ADMIN_PER_USER_DAILY_LIMIT": "2"}), \
             patch.object(gemini_quota, "reserve_admin_quota", AsyncMock(return_value="2026-12-25")) as reserve_mock, \
             patch.object(gemini_quota, "refund_admin_quota", AsyncMock()) as refund_mock, \
             patch.object(gemini_controller.httpx, "AsyncClient", lambda *a, **kw: _FakeAsyncClient(handler)):
            response = self.client.post(
                "/gemini/generate",
                json={"model": "gemini-3.1-flash-image-preview", "mode": "text-to-image", "prompt": "sofa", "use_admin_key": True},
            )

        self.assertEqual(response.status_code, 502)
        reserve_mock.assert_awaited_once()
        refund_mock.assert_awaited_once_with("507f1f77bcf86cd799439011", "2026-12-25")

    def test_admin_key_disabled_returns_503(self):
        with patch.dict(os.environ, {"GEMINI_ADMIN_API_KEY": ""}, clear=False):
            response = self.client.post(
                "/gemini/generate",
                json={"model": "gemini-3.1-flash-image-preview", "mode": "text-to-image", "prompt": "sofa", "use_admin_key": True},
            )
        self.assertEqual(response.status_code, 503)

    def test_legacy_model_omits_image_size(self):
        req = GeminiGenerateRequest(model="gemini-2.5-flash-image", mode="text-to-image", prompt="chair", image_size="4K")
        payload = gemini_controller._build_generate_payload(req)
        self.assertNotIn("imageSize", payload["generationConfig"]["imageConfig"])
        self.assertEqual(payload["generationConfig"]["imageConfig"]["aspectRatio"], "1:1")


class GeminiQuotaTests(unittest.IsolatedAsyncioTestCase):
    async def test_per_user_limit_rolls_back_global_counter(self):
        store = {}

        class _FakeColl:
            async def create_index(self, *args, **kwargs):
                return None

            async def update_one(self, query, update, upsert=False):
                doc_id = query["_id"]
                if "$setOnInsert" in update and doc_id not in store:
                    store[doc_id] = dict(update["$setOnInsert"])
                if "$inc" in update and doc_id in store:
                    gt = query.get("count", {}).get("$gt")
                    if gt is None or store[doc_id]["count"] > gt:
                        store[doc_id]["count"] += update["$inc"]["count"]

            async def find_one_and_update(self, query, update, return_document=None):
                doc = store.get(query["_id"])
                if doc is None or doc["count"] >= query["count"]["$lt"]:
                    return None
                doc["count"] += update["$inc"]["count"]
                return dict(doc)

            async def find_one(self, query):
                return store.get(query["_id"])

        env = {
            "GEMINI_ADMIN_API_KEY": "AIzaSyAdminTestKey12345",
            "GEMINI_ADMIN_DAILY_LIMIT": "10",
            "GEMINI_ADMIN_PER_USER_DAILY_LIMIT": "1",
        }
        with patch.dict(os.environ, env), \
             patch.object(gemini_quota, "usage_collection", _FakeColl()), \
             patch.object(gemini_quota, "_INDEX_CREATED", False):
            day = await gemini_quota.reserve_admin_quota("user-a")
            status_after_first = await gemini_quota.get_quota_status("user-a")
            self.assertEqual(status_after_first["admin_used_today"], 1)
            self.assertEqual(status_after_first["user_remaining_today"], 0)

            with self.assertRaises(Exception) as ctx:
                await gemini_quota.reserve_admin_quota("user-a")
            self.assertEqual(ctx.exception.status_code, 429)

            status_after_block = await gemini_quota.get_quota_status("user-a")
            self.assertEqual(status_after_block["admin_used_today"], 1)

            await gemini_quota.refund_admin_quota("user-a", day)
            status_after_refund = await gemini_quota.get_quota_status("user-a")
            self.assertEqual(status_after_refund["admin_used_today"], 0)
            self.assertEqual(status_after_refund["user_remaining_today"], 1)

