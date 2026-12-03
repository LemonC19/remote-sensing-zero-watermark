"""Shared image-side zero-watermark computation, independent of persistence."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from io import BytesIO
import json

import cv2
import numpy as np

from archive_replay import decode
from round2 import dct_hash, gallery_tiles, registered_regions
from round2_pipeline import MAX_FEATURES
from watermark import IDENTITY, locate_query, principal_component, region_patches, sift

PROFILE_SETTINGS = {
    "baseline": (64, False),
    "retry": (64, True),
    "oversample": (128, False),
    "oversample_retry": (128, True),
}


@dataclass(frozen=True)
class Policy:
    side: int
    retry_small: bool
    threshold: float
    model_sha256: str

    @classmethod
    def from_profile(cls, profile, threshold, model_sha256):
        return cls(*PROFILE_SETTINGS[profile], threshold, model_sha256)


@dataclass(frozen=True)
class Registration:
    asset_id: str
    version: str
    file_sha256: str
    projection: np.ndarray
    regions: np.ndarray
    points: np.ndarray
    sift_descriptors: np.ndarray
    watermarks: np.ndarray
    sscd_vectors: np.ndarray

    @property
    def key(self):
        return self.asset_id, self.version


def payload(key):
    canonical = json.dumps(key, ensure_ascii=False, separators=(",", ":")).encode()
    digest = hashlib.sha256(b"remote-sensing-zero-watermark-v1\0" + canonical).digest()
    return np.unpackbits(np.frombuffer(digest, dtype=np.uint8))[:63].astype(bool)


def raw_pixels(path):
    data = path.read_bytes()
    return source_pixels(data, path), hashlib.sha256(data).hexdigest()


def source_pixels(data, path):
    try:
        return decode(data)
    except ValueError as exc:
        raise ValueError(f"Expected an 8-bit grayscale or RGB image: {path}") from exc


def fingerprint_windows(gray, regions, side, affine=IDENTITY):
    patches, visible = region_patches(gray, regions, side, affine)
    if not len(visible):
        return np.empty((0, 63), dtype=bool), visible
    return np.stack([dct_hash(patch) for patch in patches]), visible


@dataclass(frozen=True)
class ImageFeatures:
    projection: np.ndarray
    regions: np.ndarray
    points: np.ndarray
    sift_descriptors: np.ndarray
    fingerprints: np.ndarray
    sscd_vectors: np.ndarray


def prepare_image_features(image, side=128, encoder=None):
    gray, projection = principal_component(image)
    regions = registered_regions(gray, "grid", 15)
    fingerprints, visible = fingerprint_windows(gray, regions, side)
    if not len(visible):
        raise ValueError("No usable grid windows in the image.")
    points, descriptors = sift(gray, MAX_FEATURES)
    vectors = encoder(list(gallery_tiles(image))) if encoder else np.empty((0, 512), dtype=np.float32)
    return ImageFeatures(
        projection, regions[visible], np.float32([p.pt for p in points]).reshape(-1, 2),
        descriptors if descriptors is not None else np.empty((0, 128), dtype=np.float32),
        fingerprints, vectors)


def prepare_registration(image, key, digest, policy, encoder=None):
    features = prepare_image_features(image, policy.side, encoder)
    return Registration(
        *key, digest, features.projection, features.regions, features.points,
        features.sift_descriptors, features.fingerprints ^ payload(key), features.sscd_vectors)


def estimate_geometry(record, gray, retry_small):
    if len(record.sift_descriptors) < 2:
        return None, 0, "native"
    affine, inliers = locate_query(record.points, record.sift_descriptors, gray, MAX_FEATURES)
    if affine is not None or not retry_small or min(gray.shape) > 384:
        return affine, inliers, "native"
    upscaled = cv2.resize(gray, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    enlarged, extra_inliers = locate_query(record.points, record.sift_descriptors, upscaled,
                                          MAX_FEATURES)
    if enlarged is None:
        return None, max(inliers, extra_inliers), "retry_2x"
    # cv2.resize maps source pixel centers to 2*x + 0.5 in the enlarged image.
    enlarged = enlarged.copy()
    enlarged[:, 2] -= 0.5
    return enlarged / 2, extra_inliers, "retry_2x"


def verify(record, query, policy, affine=None):
    gray, _ = principal_component(query, record.projection)
    inliers, alignment = None, "given"
    if affine is None:
        affine, inliers, alignment = estimate_geometry(record, gray, policy.retry_small)
    result = dict(status="alignment_failed", score=None, usable=0, inliers=inliers,
                  alignment=alignment, recovered_code=None)
    if affine is None:
        return result
    fingerprints, visible = fingerprint_windows(gray, record.regions, policy.side, affine)
    if not len(visible):
        return {**result, "status": "no_region"}
    restored = fingerprints ^ record.watermarks[visible]
    expected = payload(record.key)
    scores = (restored == expected).mean(axis=1)
    best = int(scores.argmax())
    score = float(scores[best])
    return {**result, "status": "accept" if score > policy.threshold else "below_threshold",
            "score": score, "usable": len(visible),
            "recovered_code": np.packbits(restored[best]).tobytes().hex(),
            "code_exact": bool(np.array_equal(restored[best], expected))}


ARRAYS = ("projection", "regions", "points", "sift_descriptors", "watermarks", "sscd_vectors")


def pack(record):
    with BytesIO() as output:
        np.savez_compressed(output, **{key: getattr(record, key) for key in ARRAYS})
        return output.getvalue()


def unpack(asset_id, version, digest, arrays):
    with np.load(BytesIO(arrays), allow_pickle=False) as archive:
        return Registration(asset_id, version, digest, *(archive[key] for key in ARRAYS))


class Index:
    def __init__(self, records):
        self.records = records
        self.embeddings = np.stack([record.sscd_vectors for record in records])
        self.flat = self.embeddings.reshape(-1, self.embeddings.shape[-1]).T.copy()

    def rank(self, query_vectors):
        scores = (query_vectors @ self.flat).reshape(len(query_vectors), len(self.records), -1)
        scores = scores.max(axis=-1)
        return scores, np.argsort(-scores, axis=1, kind="stable")


def record_identity(asset_id, version, file_sha256):
    return {"asset_id": asset_id, "version": version, "original_sha256": file_sha256}


def tied_leaders(scores, ranking):
    return len(ranking) > 1 and scores[ranking[0]] == scores[ranking[1]]
