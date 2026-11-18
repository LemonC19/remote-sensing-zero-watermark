"""Exercise signed derivation evidence on the frozen HLS test sites."""
import argparse
import copy
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import cv2
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from derivation_receipts import ReceiptError, digest_bytes, make_receipt, render, verify_receipt
from round2 import CASES, crop_box
from run import write_csv
from zero_watermark import Catalog, Policy, prepare_registration, raw_pixels


def options(image, case, seed):
    arguments = {}
    if case == "jpeg_q60":
        arguments.update(format="jpeg", quality=60)
    if case == "rotate_15":
        arguments["rotate"] = 15.0
    if case.startswith("crop"):
        area = 0.5 if case == "crop_area_50" else 0.25
        position = np.random.default_rng(seed).uniform(0.05, 0.95, 2)
        arguments["crop"] = crop_box(image.shape, area, position)
    if "scale" in case:
        arguments["scale"] = 0.5
    if case.endswith("jpeg"):
        arguments.update(format="jpeg", quality=60)
    return arguments


def verify_status(catalog, receipt, digest):
    try:
        identity, _ = verify_receipt(catalog, receipt, digest)
    except ReceiptError as error:
        return None, str(error)
    return identity, "confirmed"


def evaluate(manifest, catalog):
    with manifest.open(encoding="utf-8-sig") as handle:
        entries = [row for row in csv.DictReader(handle) if row["split"] == "test"]
    policy = Policy.from_profile("oversample_retry", 59/63, "receipt-only benchmark")
    signing_key = Ed25519PrivateKey.generate()
    untrusted_key = Ed25519PrivateKey.generate()
    catalog.trust_signer("HLS experimental derivation", signing_key.public_key())
    known = {}
    for row in entries:
        source = manifest.parent / row["path"]
        image, digest = raw_pixels(source)
        key = row["asset_id"], row["version"]
        catalog.add(prepare_registration(image, key, digest, policy), policy)
        known[key] = image
    rows = []
    for row in entries:
        key = row["asset_id"], row["version"]
        other = row["other_asset_id"], row["other_version"]
        original = catalog.identity(*key)
        image = known[key]
        seed = crc32(key[0].encode())
        for case in CASES:
            if case == "original":
                continue
            extension, data, operations = render(image, **options(image, case, seed))
            same_digest = digest_bytes(data)
            receipt = make_receipt(signing_key, original, data, operations)
            _, other_bytes, _ = render(known[other], **options(known[other], case, seed))
            decoded = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
            # Preserve decoded pixels while changing the query file's encoding bytes.
            _, reencoded = cv2.imencode(".png", decoded, [cv2.IMWRITE_PNG_COMPRESSION, 0])
            if extension == ".png" and reencoded.tobytes() == data:
                _, reencoded = cv2.imencode(".png", decoded, [cv2.IMWRITE_PNG_COMPRESSION, 9])
            if not np.array_equal(decoded, cv2.imdecode(reencoded, cv2.IMREAD_COLOR)):
                raise ValueError("The re-encoding test must preserve every decoded pixel.")
            rewritten_digest = digest_bytes(reencoded.tobytes())
            if rewritten_digest == same_digest or digest_bytes(other_bytes) == same_digest:
                raise ValueError("Test variants must have different bytes.")
            edited = copy.deepcopy(receipt)
            edited["claim"]["version"] = other[1]
            untrusted = make_receipt(untrusted_key, original, data, operations)
            genuine, status = verify_status(catalog, receipt, same_digest)
            rows.append(dict(
                site=key[0], version=key[1], case=case,
                valid_receipt=status, identity_correct=genuine == original,
                cross_sensor_wrong_file=verify_status(catalog, receipt, digest_bytes(other_bytes))[1],
                reencoded_same_pixels=verify_status(catalog, receipt, rewritten_digest)[1],
                modified_claim=verify_status(catalog, edited, same_digest)[1],
                unauthorized_issuer=verify_status(catalog, untrusted, same_digest)[1]))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as scratch:
        catalog = Catalog(Path(scratch) / "test.sqlite")
        try:
            rows = evaluate(args.manifest, catalog)
        finally:
            catalog.close()
    fields = ("cross_sensor_wrong_file", "reencoded_same_pixels", "modified_claim", "unauthorized_issuer")
    summary = dict(sites=len({r["site"] for r in rows}), authorized_derivatives=len(rows),
                   confirmed_correct=sum(r["valid_receipt"] == "confirmed" and r["identity_correct"]
                                         for r in rows),
                   negative_attempts={col: len(rows) for col in fields},
                   negative_confirmations={col: sum(r[col] == "confirmed" for r in rows)
                                           for col in fields})
    write_csv(args.output / "hls_proof_checks.csv", rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
