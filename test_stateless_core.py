import base64
import json
from unittest import TestCase
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

from core_api import app
from derivation_receipts import render


def encoded(image, **operations):
    return base64.b64encode(render(image, **operations)[1]).decode("ascii")


class StatelessCoreTests(TestCase):
    def setUp(self):
        rng = np.random.default_rng(1826)
        grid = rng.integers(30, 220, (64, 64, 3), dtype=np.uint8)
        self.image = cv2.resize(grid, (512, 512), interpolation=cv2.INTER_CUBIC)
        self.original = encoded(self.image)
        self.request = dict(image_base64=self.original, asset_id="RS-001", version="v1")

    def extract(self, client):
        response = client.post("/v1/extract", json=self.request)
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["record"]

    def test_record_survives_service_restart_without_storage(self):
        with patch("sqlite3.connect", side_effect=AssertionError("Unexpected database access")):
            with TestClient(app) as client:
                record = json.loads(json.dumps(self.extract(client)))
                repeat = self.extract(client)
                self.assertEqual(record, repeat)
                self.assertEqual(len(record["regions"]), 25)
                self.assertEqual(record["retrieval_vectors"], [])
            with TestClient(app) as restarted:
                result = restarted.post("/v1/verify", json={
                    "image_base64": self.original, "record": record})
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(result.json()["status"], "confirmed")
                self.assertEqual(result.json()["source"]["asset_id"], "RS-001")

    def test_crop_replay_requires_caller_original_and_checks_digest(self):
        with TestClient(app) as client:
            record = self.extract(client)
            query = encoded(self.image, crop=(63, 77, 128, 128), format="jpeg", quality=77)
            request = dict(image_base64=query, record=record, original_image_base64=self.original)
            response = client.post("/v1/verify", json=request)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["status"], "candidate_review")
            self.assertEqual(response.json()["evidence"]["recipe"]["bbox"], [63, 77, 128, 128])
            request["original_image_base64"] = encoded(255 - self.image)
            self.assertEqual(client.post("/v1/verify", json=request).status_code, 422)

    def test_feature_verification_without_original(self):
        with TestClient(app) as client:
            record = self.extract(client)
            response = client.post("/v1/verify", json={
                "image_base64": encoded(self.image, format="jpeg", quality=80), "record": record})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["status"], "candidate_review")
            self.assertEqual(response.json()["evidence"]["kind"], "pixel_verification")

    def test_invalid_inputs_are_request_errors(self):
        with TestClient(app) as client:
            invalid = {**self.request, "image_base64": "not valid base64"}
            self.assertEqual(client.post("/v1/extract", json=invalid).status_code, 422)
            self.assertEqual(client.post("/v1/extract", json={**self.request, "asset_id": " "}).status_code, 422)
            record = self.extract(client)
            record["watermarks"][0].pop()
            self.assertEqual(client.post("/v1/verify", json={
                "image_base64": self.original, "record": record}).status_code, 422)

    def test_original_mismatch_rejects_even_with_valid_geometry(self):
        with TestClient(app) as client:
            record = self.extract(client)
            replacement = np.clip(self.image.astype(int) + 1, 0, 255).astype(np.uint8)
            response = client.post("/v1/verify", json={
                "image_base64": encoded(replacement, crop=(51, 72, 128, 128)),
                "record": record, "original_image_base64": self.original})
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["status"], "no_match")

    def test_openapi_documents_both_endpoints(self):
        schema = app.openapi()
        self.assertIn("/v1/extract", schema["paths"])
        self.assertIn("/v1/verify", schema["paths"])
