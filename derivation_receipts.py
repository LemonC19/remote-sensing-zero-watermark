"""Signed, byte-bound receipts from controlled image derivation."""
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

DOMAIN = b"remote-sensing-derivation-receipt-v1\0"
CHAIN_DOMAIN = b"remote-sensing-derivation-receipt-v2\0"
LINK_DOMAIN = b"remote-sensing-derivation-link-v2\0"
CLAIM_KEYS = {
    "schema", "key_id", "asset_id", "version", "original_sha256",
    "derived_sha256", "issued_at", "operations",
}
LINK_KEYS = {"parent_sha256", "parent_receipt_sha256"}
ID_KEYS = ("asset_id", "version", "original_sha256")


class ReceiptError(ValueError):
    """The supplied proof cannot confirm the query."""


def public_key_from_pem(path):
    key = serialization.load_pem_public_key(path.read_bytes())
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("The issuer public key must be an Ed25519 PEM key.")
    return key


def private_key_from_pem(path):
    key = serialization.load_pem_private_key(path.read_bytes(), password=None)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("The signing key must be an Ed25519 private PEM key.")
    return key


def public_bytes(key):
    return key.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)


def key_id(key):
    return hashlib.sha256(public_bytes(key)).hexdigest()


def canonical_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).encode("utf-8")


def claim_bytes(claim):
    domain = DOMAIN if claim["schema"] == 1 else CHAIN_DOMAIN
    return domain + canonical_bytes(claim)


def digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def receipt_hops(receipt):
    if isinstance(receipt, dict) and set(receipt) == {"schema", "receipts"}:
        hops = receipt["receipts"]
        if type(receipt["schema"]) is not int or receipt["schema"] != 2 or (
                not isinstance(hops, list) or len(hops) < 2):
            raise ReceiptError("invalid_chain_structure")
        return hops
    return [receipt]


def link_digest(envelope):
    return digest_bytes(LINK_DOMAIN + canonical_bytes(envelope))


def make_receipt(signing_key, original, derived_bytes, operations, parent=None):
    claim = {
        "schema": 1, "key_id": key_id(signing_key.public_key()), **original,
        "derived_sha256": digest_bytes(derived_bytes),
        "issued_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "operations": operations,
    }
    if parent is None:
        return {"claim": claim, "signature": signing_key.sign(claim_bytes(claim)).hex()}
    hops = receipt_hops(parent)
    previous = hops[-1]
    claim.update(schema=2, parent_sha256=previous["claim"]["derived_sha256"],
                 parent_receipt_sha256=link_digest(previous))
    tail = {"claim": claim, "signature": signing_key.sign(claim_bytes(claim)).hex()}
    return {"schema": 2, "receipts": [*hops, tail]}


def verify_hop(catalog, receipt, index):
    if not isinstance(receipt, dict) or set(receipt) != {"claim", "signature"}:
        raise ReceiptError("invalid_receipt_structure")
    claim = receipt["claim"]
    if not isinstance(claim, dict):
        raise ReceiptError("invalid_receipt_structure")
    schema = 1 if index == 0 else 2
    if type(claim.get("schema")) is not int or claim["schema"] != schema:
        raise ReceiptError("unsupported_receipt_schema")
    required = CLAIM_KEYS if index == 0 else CLAIM_KEYS | LINK_KEYS
    if set(claim) != required:
        raise ReceiptError("invalid_receipt_structure")
    if any(not isinstance(claim[k], str) or not claim[k] for k in
           ("key_id", "asset_id", "version", "original_sha256", "derived_sha256", "issued_at")):
        raise ReceiptError("invalid_receipt_structure")
    if not isinstance(claim["operations"], list) or not all(
            isinstance(op, dict) for op in claim["operations"]):
        raise ReceiptError("invalid_receipt_structure")
    signer = catalog.trusted_signer(claim["key_id"])
    if signer is None:
        raise ReceiptError("unknown_issuer")
    issuer, raw_key = signer
    try:
        signature = bytes.fromhex(receipt["signature"])
        Ed25519PublicKey.from_public_bytes(raw_key).verify(signature, claim_bytes(claim))
    except (TypeError, ValueError, InvalidSignature) as exc:
        raise ReceiptError("invalid_signature") from exc
    return claim, dict(issuer=issuer, key_id=claim["key_id"], issued_at=claim["issued_at"],
                       operations=claim["operations"], derived_sha256=claim["derived_sha256"])


def verify_receipt(catalog, receipt, query_digest):
    envelopes = receipt_hops(receipt)
    steps = []
    for index, envelope in enumerate(envelopes):
        claim, step = verify_hop(catalog, envelope, index)
        if index == 0:
            root_id = tuple(claim[k] for k in ID_KEYS)
        else:
            prev = envelopes[index - 1]
            if (tuple(claim[k] for k in ID_KEYS) != root_id or
                    claim["parent_sha256"] != prev["claim"]["derived_sha256"] or
                    claim["parent_receipt_sha256"] != link_digest(prev)):
                raise ReceiptError("receipt_chain_mismatch")
            step["parent_sha256"] = claim["parent_sha256"]
        steps.append(step)
    if claim["derived_sha256"] != query_digest:
        raise ReceiptError("derived_digest_mismatch")
    original = catalog.identity(*root_id[:2])
    if original is None or original["original_sha256"] != root_id[2]:
        raise ReceiptError("original_registration_mismatch")
    if len(steps) == 1:
        return original, dict(kind="signed_derivation", original_sha256=root_id[2], **steps[0])
    return original, dict(kind="signed_derivation_chain", original_sha256=root_id[2],
                          derived_sha256=query_digest, steps=steps)


def read_receipt_file(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ReceiptError("unreadable_receipt") from exc


def check_receipt_file(catalog, path, query_digest):
    try:
        return verify_receipt(catalog, read_receipt_file(path), query_digest)
    except ReceiptError as exc:
        return None, dict(kind="signed_derivation", status="invalid", reason=str(exc))


def render(image, crop=None, scale=1.0, rotate=0.0, format="png", quality=None):
    operations = []
    if crop is not None:
        x, y, width, height = crop
        if min(x, y) < 0 or min(width, height) <= 0 or (
                x + width > image.shape[1] or y + height > image.shape[0]):
            raise ValueError("The crop must fit inside the source image.")
        image = image[y:y+height, x:x+width]
        operations.append(dict(type="crop", x=x, y=y, width=width, height=height))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be finite and positive.")
    if scale != 1:
        width, height = round(image.shape[1] * scale), round(image.shape[0] * scale)
        if min(width, height) < 1:
            raise ValueError("The scaled image must contain at least one pixel in each dimension.")
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        image = cv2.resize(image, (width, height), interpolation=interpolation)
        operations.append(dict(type="resize", width=width, height=height,
                               kernel="area" if scale < 1 else "bicubic"))
    if not math.isfinite(rotate):
        raise ValueError("Rotation must be finite.")
    if rotate:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), rotate, 1.0)
        image = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT)
        operations.append(dict(type="rotate", degrees=rotate, canvas="same", border="black"))
    if format == "jpeg":
        quality = 90 if quality is None else quality
        if not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be from 1 through 100.")
        extension, options = ".jpg", [cv2.IMWRITE_JPEG_QUALITY, quality]
        operations.append(dict(type="encode", format=format, quality=quality))
    elif format == "png" and quality is None:
        extension, options = ".png", []
        operations.append(dict(type="encode", format=format))
    else:
        raise ValueError("Use PNG or JPEG. JPEG quality applies to JPEG output.")
    success, output = cv2.imencode(extension, image, options)
    if not success:
        raise ValueError("The derivative could not be encoded.")
    return extension, output.tobytes(), operations


def publish_bundle(directory, extension, data, receipt):
    directory = directory.absolute()
    if directory.exists() or directory.is_symlink():
        raise FileExistsError(f"Choose a new bundle directory: {directory}")
    directory.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".derivative-", dir=directory.parent) as stage:
        stage = Path(stage)
        name = "derived" + extension
        (stage / name).write_bytes(data)
        (stage / "receipt.json").write_text(json.dumps(receipt, ensure_ascii=False, indent=2) + "\n",
                                            encoding="utf-8")
        os.rename(stage, directory)
    return directory / name, directory / "receipt.json"
