"""Content-only image feature extraction with caller-owned output."""
from __future__ import annotations

import base64
import hashlib
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StrictBool, model_validator

from content_keypoints import describe
from image_features import decode_image, dct_hash, grid_fingerprints

Finite = Annotated[float, Field(allow_inf_nan=False)]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExtractRequest(Contract):
    image_base64: str = Field(min_length=1, description="Base64 of the encoded image file.")


Fingerprint = Annotated[list[StrictBool], Field(min_length=63, max_length=63)]
Descriptor = Annotated[list[Annotated[Finite, Field(ge=0, le=255)]], Field(min_length=128, max_length=128)]


class ImageFeatureRecord(Contract):
    schema_version: Literal[1]
    algorithm: Literal["image-features-v2"]
    model_sha256: Literal["none"]
    image_sha256: str
    width: int
    height: int
    fingerprint_sample_side: Literal[128]
    global_fingerprint: Fingerprint
    projection: tuple[Finite, Finite, Finite]
    regions: list[tuple[Finite, Finite, Finite, Finite, Finite]]
    local_fingerprints: list[Fingerprint] = Field(min_length=1, max_length=25)
    points: list[tuple[Finite, Finite]]
    sift_descriptors: list[Descriptor] = Field(max_length=2048)
    point_colors: list[tuple[Finite, Finite, Finite]]
    retrieval_vectors: list[list[Finite]]

    @model_validator(mode="after")
    def check_rows(self):
        if len(self.local_fingerprints) != len(self.regions):
            raise ValueError("Each region requires one DCT fingerprint.")
        if not len(self.points) == len(self.sift_descriptors) == len(self.point_colors):
            raise ValueError("Each point requires one descriptor and color.")
        return self


class ExtractResponse(Contract):
    features: ImageFeatureRecord


def extract_features(request):
    encoded = request.image_base64
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Provide valid Base64 of an image file.") from exc
    return extract_bytes(data)


def extract_bytes(data):
    image = decode_image(data)
    projection, regions, fingerprints = grid_fingerprints(image, side=128)
    points, descriptors, colors = describe(image)
    return ExtractResponse(features=ImageFeatureRecord(
        schema_version=1, algorithm="image-features-v2", fingerprint_sample_side=128,
        model_sha256="none", image_sha256=hashlib.sha256(data).hexdigest(),
        width=image.shape[1], height=image.shape[0],
        global_fingerprint=dct_hash(image).tolist(), projection=projection.tolist(),
        regions=regions.tolist(), local_fingerprints=fingerprints.tolist(),
        points=points.tolist(), sift_descriptors=descriptors.tolist(), point_colors=colors.tolist(),
        retrieval_vectors=[]))


class CompareRequest(Contract):
    query_features: ImageFeatureRecord
    candidates: list[ImageFeatureRecord] = Field(min_length=1, max_length=32)
    method: Literal["both", "dct", "sift"] = "both"


class Comparison(Contract):
    index: int
    dct_score: Finite | None = None
    dct_global: Finite | None = None
    dct_local: Finite | None = None
    sift_score: Finite | None = None
    inliers: int | None = None


class CompareResponse(Contract):
    results: list[Comparison]
