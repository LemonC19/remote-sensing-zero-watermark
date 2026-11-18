import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import cv2
import numpy as np

from archive_replay import decode, exact_replays, store_original
from derivation_receipts import render


class ArchiveReplayTests(unittest.TestCase):
    def setUp(self):
        cv2.setNumThreads(2)
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        rng = np.random.default_rng(238)
        field = rng.integers(20, 240, (36, 42, 3), dtype=np.uint8)
        self.image = cv2.resize(field, (218, 180), interpolation=cv2.INTER_CUBIC)
        self.data = render(self.image)[1]
        self.digest = hashlib.sha256(self.data).hexdigest()
        self.record = SimpleNamespace(file_sha256=self.digest)
        self.assertEqual(store_original(self.root, self.digest, self.data, self.image),
                         "archived")

    def replay(self, query, records=None):
        gallery = [self.record] if records is None else records
        return exact_replays(self.root, gallery, decode(query), query, [])

    def test_odd_crop_and_half_area_with_standard_jpeg_tables(self):
        crop = (29, 27, 129, 127)
        query = render(self.image, crop=crop, scale=.5, format="jpeg", quality=74)[1]
        indexes, details = self.replay(query)
        self.assertEqual(indexes, [0])
        self.assertEqual(details["replay_recipes"][self.digest]["operation"],
                         "half_size_area_resampling")

    def test_rotated_native_crop_and_resized_canvas(self):
        patch = cv2.rotate(self.image[14:111, 31:192], cv2.ROTATE_90_CLOCKWISE)
        query = render(patch, format="jpeg", quality=73)[1]
        indexes, details = self.replay(query)
        self.assertEqual(indexes, [0])
        self.assertEqual(details["replay_recipes"][self.digest]["bbox"], [31, 14, 161, 97])
        self.assertEqual(details["replay_recipes"][self.digest]["clockwise_degrees"], 90)
        query = render(self.image, scale=.63)[1]
        indexes, details = self.replay(query)
        self.assertEqual(indexes, [0])
        self.assertEqual(details["replay_recipes"][self.digest]["kernel"], "area")

    def test_integer_rotation_single_canvas(self):
        query = render(self.image, rotate=-19, format="jpeg", quality=83)[1]
        indexes, details = self.replay(query)
        self.assertEqual(indexes, [0])
        self.assertEqual(details["replay_recipes"][self.digest]["counterclockwise_degrees"], -19)

    def test_wrong_pixels_and_damaged_original_are_rejected(self):
        changed = self.image.copy()
        changed[20:35, 23:48] = 0
        self.assertEqual(self.replay(render(changed)[1])[0], [])
        (self.root / self.digest / "original.bin").write_bytes(b"tampered")
        indexes, details = self.replay(self.data)
        self.assertEqual(indexes, [])
        self.assertEqual(details["failed_archive_integrity"], 1)
        with self.assertRaisesRegex(ValueError, "integrity"):
            store_original(self.root, self.digest, self.data, self.image)

    def test_repeated_archiving_and_aliases(self):
        self.assertEqual(store_original(self.root, self.digest, self.data, self.image),
                         "already_archived")
        self.assertEqual(self.replay(self.data, [self.record, self.record])[0], [0, 1])


if __name__ == "__main__":
    unittest.main()
