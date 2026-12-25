import base64
import io
import zipfile
from unittest import TestCase
from unittest.mock import patch

import cv2
import numpy as np
from fastapi.testclient import TestClient

from core_api import app


def archive(entries):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as output:
        for name, data in entries:
            output.writestr(name, data)
    return buffer.getvalue()


class BatchCompareTests(TestCase):
    def setUp(self):
        self.client = self.enterContext(TestClient(app))
        self.image = np.random.default_rng(42).integers(0, 256, (128, 128, 3), np.uint8)
        self.png = cv2.imencode(".png", self.image)[1].tobytes()

    def upload(self, data):
        return self.client.post("/v1/extract/batch", files={"file": ("test.zip", data)})

    def extract(self, data):
        response = self.client.post("/v1/extract", json={"image_base64": base64.b64encode(data).decode()})
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["features"]

    def test_mixed_archive_and_single_tiff(self):
        gray16 = cv2.imencode(".tiff", self.image[:, :, 0].astype(np.uint16) * 16)[1].tobytes()
        rgb = cv2.imencode(".tif", self.image)[1].tobytes()
        contents = archive([("readme.txt", b"ignore"), ("a/图.TIF", rgb), ("bad.jpg", b"bad"),
                            ("b/图.TIFF", gray16), ("__MACOSX/._file.png", b"x"), ("noext", self.png)])
        response = self.upload(contents)
        self.assertEqual(response.status_code, 200, response.text)
        rows = response.json()["results"]
        self.assertEqual([row["filename"] for row in rows], ["a/图.TIF", "bad.jpg", "b/图.TIFF", "noext"])
        self.assertIn("error", rows[1])
        for row, data in zip((rows[0], rows[2], rows[3]), (rgb, gray16, self.png)):
            self.assertEqual(row["features"], self.extract(data))
        self.assertEqual(rows[0]["features"]["global_fingerprint"], rows[3]["features"]["global_fingerprint"])
        self.assertTrue(rows[2]["features"]["points"])

    def test_archive_errors_and_limits(self):
        for data in (b"invalid", archive([("readme.txt", b"text")]), archive([("../bad.png", self.png)])):
            self.assertEqual(self.upload(data).status_code, 422)
        with patch("batch_extract.MAX_IMAGES", 1):
            self.assertEqual(self.upload(archive([("x.png", self.png), ("y.png", self.png)])).status_code, 413)

    def test_compare_in_order_and_select_method(self):
        query = self.extract(self.png)
        blank = self.extract(cv2.imencode(".png", np.zeros_like(self.image))[1].tobytes())
        request = dict(query_features=query, candidates=[blank, query])
        rows = self.client.post("/v1/compare", json=request).json()["results"]
        self.assertEqual([r["index"] for r in rows], [0, 1])
        self.assertEqual(rows[0]["sift_score"], 0)
        self.assertLess(rows[0]["dct_score"], 1)
        self.assertEqual(rows[1]["dct_score"], 1)
        self.assertGreater(rows[1]["sift_score"], 0)
        for method, other in (("dct", "sift"), ("sift", "dct")):
            subset = self.client.post("/v1/compare", json=dict(request, method=method)).json()["results"]
            self.assertNotIn(other + "_score", subset[0])
            self.assertEqual(subset[1][method + "_score"], rows[1][method + "_score"])

    def test_dct_local_and_invalid_records(self):
        query = self.extract(cv2.imencode(".png", np.zeros_like(self.image))[1].tobytes())
        inverse = dict(query, local_fingerprints=[[not v for v in row] for row in query["local_fingerprints"]])
        request = dict(query_features=query, candidates=[inverse], method="dct")
        result = self.client.post("/v1/compare", json=request).json()["results"][0]
        self.assertEqual(result, dict(index=0, dct_score=.5, dct_global=1, dct_local=0))
        for change in (dict(method="unknown"), dict(candidates=[]), dict(candidates=[query]*33),
                       dict(candidates=[dict(query, algorithm="other")]),
                       dict(candidates=[dict(query, sift_descriptors=[[1]])]),
                       dict(candidates=[dict(query, global_fingerprint=[True])])):
            self.assertEqual(self.client.post("/v1/compare", json=request | change).status_code, 422)

    def test_more_formats_and_rgb_uint16(self):
        entries = [(f"image{ext}", cv2.imencode(ext, self.image)[1].tobytes())
                   for ext in (".bmp", ".jpg", ".webp")]
        entries.append(("rgb16.tif", cv2.imencode(".tif", self.image.astype(np.uint16) * 257)[1].tobytes()))
        rows = self.upload(archive(entries)).json()["results"]
        self.assertEqual(len(rows), len(entries))
        self.assertTrue(all(row["features"]["width"] == 128 for row in rows))
        self.assertEqual(rows[-1]["features"]["global_fingerprint"], self.extract(self.png)["global_fingerprint"])
