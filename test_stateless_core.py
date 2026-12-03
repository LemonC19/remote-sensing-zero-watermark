import base64
import json
from unittest import TestCase
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

from core_api import app
from derivation_receipts import render
from watermark_core import Policy, payload, prepare_registration


def encoded(image, **operations):
    return base64.b64encode(render(image, **operations)[1]).decode("ascii")


class StatelessCoreTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(1826)
        grid = rng.integers(30, 220, (64, 64, 3), dtype=np.uint8)
        self.image = cv2.resize(grid, (512, 512), interpolation=cv2.INTER_CUBIC)
        self.request = dict(image_base64=encoded(self.image))

    def extract(self, client, request=None):
        response = client.post("/v1/extract", json=self.request if request is None else request)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["features"]

    def test_image_alone_and_restart_produce_same_serializable_features(self):
        with patch("sqlite3.connect", side_effect=AssertionError("Unexpected database access")):
            with TestClient(app) as client:
                first = json.loads(json.dumps(self.extract(client)))
                self.assertEqual(len(first["regions"]), 25)
                self.assertEqual(len(first["global_fingerprint"]), 63)
                self.assertEqual(first["width"], 512)
                self.assertEqual(first["height"], 512)
                self.assertEqual(first["retrieval_vectors"], [])
                self.assertNotIn("asset_id", first)
                self.assertNotIn("version", first)
            with TestClient(app) as restarted:
                self.assertEqual(first, self.extract(restarted))

    def test_legacy_registration_preserves_identity_bound_watermark(self):
        with TestClient(app) as client:
            result = self.extract(client)
        policy = Policy.from_profile("oversample_retry", 59/63, "none")
        legacy = prepare_registration(self.image, ("sample", "v1"), result["image_sha256"], policy)
        np.testing.assert_array_equal(legacy.watermarks,
                                      np.asarray(result["local_fingerprints"]) ^ payload(legacy.key))

    def test_cropped_query_uses_the_same_single_image_endpoint(self):
        with TestClient(app) as client:
            features = self.extract(client, {"image_base64": encoded(
                self.image, crop=(63, 77, 128, 128), format="jpeg", quality=77)})
            self.assertEqual(features["width"], 128)
            self.assertEqual(features["height"], 128)
            self.assertEqual(len(features["local_fingerprints"]), 25)

    def test_invalid_inputs_are_request_errors(self):
        with TestClient(app) as client:
            for request in ({}, {"image_base64": "not valid base64"},
                            {"image_base64": base64.b64encode(b"not an image").decode()}):
                self.assertEqual(client.post("/v1/extract", json=request).status_code, 422)

    def test_only_image_is_required_in_openapi(self):
        schema = app.openapi()
        self.assertEqual(schema["components"]["schemas"]["ExtractRequest"]["required"], ["image_base64"])
        self.assertNotIn("/v1/verify", schema["paths"])
