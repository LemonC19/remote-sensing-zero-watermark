import base64
from copy import deepcopy
from unittest import TestCase
from unittest.mock import patch

import cv2
from fastapi.testclient import TestClient
import numpy as np

from core_api import app
from feature_match import compare_features
from tests.helpers import render


class CompareApiTests(TestCase):
    def extract(self, client, image):
        data = render(image)[1]
        response = client.post("/v1/extract", json={"image_base64": base64.b64encode(data).decode()})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["features"]

    def test_extract_then_compare_needs_only_saved_features(self):
        rng = np.random.default_rng(11026)
        image = cv2.resize(rng.integers(30, 220, (64, 64, 3), dtype=np.uint8), (512, 512))
        with patch("sqlite3.connect", side_effect=AssertionError("Unexpected database access")):
            with TestClient(app) as client:
                reference = self.extract(client, image)
                other = self.extract(client, 255-image)
            # Saved records can be compared after a service restart without original images.
            with TestClient(app) as client:
                result = client.post("/v1/compare", json={
                    "reference_features": reference, "query_features": reference})
                alternate = client.post("/v1/compare", json={
                    "reference_features": other, "query_features": reference})
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(alternate.status_code, 200, alternate.text)
                self.assertEqual(result.json(), compare_features(reference, reference))
                self.assertGreater(result.json()["score"], alternate.json()["score"])
                self.assertEqual(np.asarray(result.json()["affine"]).shape, (2, 3))
                self.assertNotIn("asset_id", result.json())
                self.assertNotIn("confirmed", result.json())

    def test_no_match_is_successful_comparison_with_zero_score(self):
        with TestClient(app) as client:
            empty = self.extract(client, np.zeros((128, 128, 3), np.uint8))
            response = client.post("/v1/compare", json={
                "reference_features": empty, "query_features": empty})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), dict(score=0, inliers=0, matches=0,
                                              descriptor_distance=None, color_error=None, affine=None))

    def test_invalid_records_are_422(self):
        with TestClient(app) as client:
            empty = self.extract(client, np.zeros((128, 128, 3), np.uint8))
            valid = dict(reference_features=deepcopy(empty), query_features=deepcopy(empty))
            requests = [{}, {"reference_features": empty}, {**valid, "asset_id": "not-an-api-parameter"}]
            changes = [dict(algorithm="unsupported"), dict(schema_version=2),
                       dict(points=[[0, 0]]),
                       dict(points=[[0, 0]], sift_descriptors=[[0]*64], point_colors=[[0, 0, 0]]),
                       dict(points=[[0, 0]], sift_descriptors=[[-1]*128], point_colors=[[0, 0, 0]])]
            for change in changes:
                request = deepcopy(valid)
                request["query_features"].update(change)
                requests.append(request)
            for request in requests:
                with self.subTest(request_keys=list(request)):
                    response = client.post("/v1/compare", json=request)
                    self.assertEqual(response.status_code, 422, response.text)

    def test_openapi_describes_two_feature_inputs(self):
        schema = app.openapi()
        self.assertIn("/v1/compare", schema["paths"])
        request = schema["components"]["schemas"]["CompareRequest"]
        self.assertEqual(set(request["required"]), {"reference_features", "query_features"})
        self.assertNotIn("image_base64", request["properties"])
