"""Content-only image feature extraction with caller-owned output."""
from __future__ import annotations

import base64
import hashlib
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from archive_replay import decode
from content_keypoints import describe
from image_features import dct_hash
from watermark_core import prepare_image_features

Finite = Annotated[float, Field(allow_inf_nan=False)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractRequest(Contract):
    image_base64: str = Field(min_length=1, description="Base64 of the encoded image file.")


class ImageFeatureRecord(Contract):
    schema_version: Literal[1] = 1
    algorithm: Literal["image-features-v2"] = "image-features-v2"
    model_sha256: str
    image_sha256: str
    width: int
    height: int
    fingerprint_sample_side: Literal[128] = 128
    global_fingerprint: list[bool]
    projection: tuple[Finite, Finite, Finite]
    regions: list[tuple[Finite, Finite, Finite, Finite, Finite]]
    local_fingerprints: list[list[bool]]
    points: list[tuple[Finite, Finite]]
    sift_descriptors: list[list[Finite]]
    point_colors: list[tuple[Finite, Finite, Finite]]
    retrieval_vectors: list[list[Finite]]


class ExtractResponse(Contract):
    features: ImageFeatureRecord


def image_bytes(encoded):
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Provide valid Base64 of an image file.") from exc
    return data, decode(data)


def extract_features(request, encoder=None, model_sha256="none"):
    data, image = image_bytes(request.image_base64)
    features = prepare_image_features(image, side=128, encoder=encoder)
    points, descriptors, colors = describe(image)
    return ExtractResponse(features=ImageFeatureRecord(
        model_sha256=model_sha256, image_sha256=hashlib.sha256(data).hexdigest(),
        width=image.shape[1], height=image.shape[0],
        global_fingerprint=dct_hash(image).tolist(), projection=features.projection.tolist(),
        regions=features.regions.tolist(), local_fingerprints=features.fingerprints.tolist(),
        points=points.tolist(), sift_descriptors=descriptors.tolist(), point_colors=colors.tolist(),
        retrieval_vectors=features.sscd_vectors.tolist()))
