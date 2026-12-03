import base64
from unittest import TestCase

import cv2
import numpy as np

from image_transforms import render
from feature_match import compare_features, prepare_features
from stateless_core import ExtractRequest, extract_features


class FeatureMatchTests(TestCase):
    def features(self, image, **options):
        data = render(image, **options)[1]
        request = ExtractRequest(image_base64=base64.b64encode(data).decode())
        return extract_features(request).features.model_dump(mode="json")

    def test_geometry_matching_uses_only_serialized_features(self):
        rng = np.random.default_rng(62026)
        image = cv2.resize(rng.integers(30, 220, (64, 64, 3), dtype=np.uint8), (512, 512))
        original = self.features(image)
        query = self.features(image, crop=(71, 83, 256, 256), scale=.63,
                              rotate=11, format="jpeg", quality=70)
        other = self.features(255 - image)
        result = compare_features(prepare_features(original), prepare_features(query))
        alternate = compare_features(other, query)
        self.assertGreater(result["inliers"], 5)
        self.assertGreater(result["score"], alternate["score"])
        self.assertEqual(np.asarray(result["affine"]).shape, (2, 3))

    def test_empty_features_and_invalid_versions(self):
        features = self.features(np.zeros((128, 128, 3), np.uint8))
        self.assertEqual(compare_features(features, features)["score"], 0)
        features["algorithm"] = "image-features-v1"
        with self.assertRaisesRegex(ValueError, "image-features-v2"):
            prepare_features(features)

    def test_inconsistent_shapes_are_rejected(self):
        features = self.features(np.zeros((128, 128, 3), np.uint8))
        features["points"] = [[10, 10]]
        with self.assertRaisesRegex(ValueError, "equal lengths"):
            prepare_features(features)
