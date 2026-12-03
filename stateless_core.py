"""Image feature extraction and pairwise verification with caller-owned records."""
from __future__ import annotations

import base64
from dataclasses import asdict
import hashlib
from typing import Annotated, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from archive_replay import black_canvas, decode, exact_recipe, quality_candidates
from watermark_core import Policy, Registration, prepare_registration, record_identity, verify

Finite = Annotated[float, Field(allow_inf_nan=False)]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Identity = Annotated[str, Field(min_length=1, pattern=r".*\S.*")]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FeaturePolicy(Contract):
    side: Literal[64, 128]
    retry_small: bool
    threshold: Annotated[Finite, Field(ge=0, lt=1)]
    model_sha256: str


class FeatureRecord(Contract):
    schema_version: Literal[1] = 1
    algorithm: Literal["dct-sift-v1"] = "dct-sift-v1"
    asset_id: Identity
    version: Identity
    original_sha256: Digest
    policy: FeaturePolicy
    projection: tuple[Finite, Finite, Finite] | None
    regions: list[tuple[Finite, Finite, Finite, Finite, Finite]] = Field(min_length=1)
    points: list[tuple[Finite, Finite]]
    sift_descriptors: list[list[Finite]]
    watermarks: list[list[bool]]
    retrieval_vectors: list[list[Finite]]

    @model_validator(mode="after")
    def validate_arrays(self):
        if len(self.regions) != len(self.watermarks) or any(len(r) != 63 for r in self.watermarks):
            raise ValueError("Each region must have a 63-bit watermark.")
        if len(self.points) != len(self.sift_descriptors) or any(
                len(row) != 128 for row in self.sift_descriptors):
            raise ValueError("Each SIFT point must have a 128-dimensional descriptor.")
        if any(region[3] <= 0 for region in self.regions):
            raise ValueError("Region radii must be positive.")
        if self.projection is not None and sum(abs(v) for v in self.projection) < 1e-6:
            raise ValueError("The projection must have a nonzero axis.")
        if any(len(row) != 512 for row in self.retrieval_vectors):
            raise ValueError("Retrieval vectors must have 512 dimensions.")
        if self.policy.model_sha256 != "none" and (
                len(self.policy.model_sha256) != 64 or any(
                    c not in "0123456789abcdef" for c in self.policy.model_sha256)):
            raise ValueError("The model digest must be a SHA-256 value or 'none'.")
        return self

    @classmethod
    def from_registration(cls, record, policy):
        return cls(
            asset_id=record.asset_id, version=record.version, original_sha256=record.file_sha256,
            policy=asdict(policy), projection=record.projection.tolist(),
            regions=record.regions.tolist(), points=record.points.tolist(),
            sift_descriptors=record.sift_descriptors.tolist(), watermarks=record.watermarks.tolist(),
            retrieval_vectors=record.sscd_vectors.tolist())

    def registration(self):
        return Registration(
            self.asset_id, self.version, self.original_sha256,
            np.asarray(self.projection, dtype=np.float32) if self.projection is not None else None,
            np.asarray(self.regions, dtype=np.float32),
            np.asarray(self.points, dtype=np.float32).reshape(-1, 2),
            np.asarray(self.sift_descriptors, dtype=np.float32).reshape(-1, 128),
            np.asarray(self.watermarks, dtype=bool),
            np.asarray(self.retrieval_vectors, dtype=np.float32).reshape(-1, 512))


class ExtractRequest(Contract):
    image_base64: str = Field(min_length=1, description="Base64 of the original encoded image file.")
    asset_id: Identity
    version: Identity


class ExtractResponse(Contract):
    record: FeatureRecord


class VerifyRequest(Contract):
    image_base64: str = Field(min_length=1)
    record: FeatureRecord
    original_image_base64: str | None = Field(
        default=None, description="Candidate original file, required for archive replay verification.")


class Source(Contract):
    asset_id: str
    version: str
    original_sha256: str


class VerifyResponse(Contract):
    status: Literal["confirmed", "candidate_review", "no_match"]
    source: Source
    evidence: dict


def image_bytes(encoded):
    try:
        data = base64.b64decode(encoded, validate=True)
    except (ValueError, TypeError) as exc:
        raise ValueError("Provide valid Base64 of an image file.") from exc
    return data, decode(data)


def extract_features(request, encoder=None, model_sha256="none"):
    data, image = image_bytes(request.image_base64)
    policy = Policy.from_profile("oversample_retry", 59 / 63, model_sha256)
    record = prepare_registration(
        image, (request.asset_id, request.version), hashlib.sha256(data).hexdigest(), policy, encoder)
    return ExtractResponse(record=FeatureRecord.from_registration(record, policy))


def verify_features(request):
    data, image = image_bytes(request.image_base64)
    record = request.record.registration()
    source = record_identity(*record.key, record.file_sha256)
    original = None
    if request.original_image_base64 is not None:
        original_data, original = image_bytes(request.original_image_base64)
        if hashlib.sha256(original_data).hexdigest() != record.file_sha256:
            raise ValueError("The supplied original file differs from the feature record digest.")
    if hashlib.sha256(data).hexdigest() == record.file_sha256:
        return VerifyResponse(status="confirmed", source=source,
                              evidence={"kind": "original_sha256"})
    if original is not None:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        recipe = exact_recipe(original, image, gray, quality_candidates(data), black_canvas(gray))
        return VerifyResponse(
            status="candidate_review" if recipe is not None else "no_match", source=source,
            evidence={"kind": "archive_pixel_replay", "exact_replay": recipe is not None,
                      "recipe": recipe})
    evidence = verify(record, image, Policy(**request.record.policy.model_dump()))
    return VerifyResponse(status="candidate_review" if evidence["status"] == "accept" else "no_match",
                          source=source, evidence={"kind": "pixel_verification", **evidence})
