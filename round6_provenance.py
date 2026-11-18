"""Validate independent signatures in multi-step processing chains."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import cv2
import numpy as np
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from derivation_receipts import digest_bytes, make_receipt, render
from round2 import crop_box
from round5_provenance import verify_status
from run import write_csv
from zero_watermark import Catalog, Policy, prepare_registration, raw_pixels


def pixels(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def first_crop(image, seed, area):
    rng = np.random.default_rng(seed)
    x, y, width, height = crop_box(image.shape, area, rng.uniform(0.05, 0.95, 2))
    return render(image, crop=(x, y, width, height))


def evaluate(manifest, catalog):
    with manifest.open(encoding="utf-8-sig") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == "test"]
    policy = Policy.from_profile("oversample_retry", 59/63, "chain audit")
    trusted = [Ed25519PrivateKey.generate() for _ in range(3)]
    for order, key in enumerate(trusted, 1):
        catalog.trust_signer(f"experiment processor {order}", key.public_key())
    untrusted = Ed25519PrivateKey.generate()
    images = {}
    for r in rows:
        key = r["asset_id"], r["version"]
        image, digest = raw_pixels(manifest.parent / r["path"])
        catalog.add(prepare_registration(image, key, digest, policy), policy)
        images[key] = image
    checks = []
    for r in rows:
        key = r["asset_id"], r["version"]
        other = r["other_asset_id"], r["other_version"]
        for area in (0.25, 0.5, 0.75):
            for variant in (0, 1):
                seed = crc32(f"{key[0]}:{variant}".encode())
                _, cropped, ops = first_crop(images[key], seed, area)
                origin = catalog.identity(*key)
                first = make_receipt(trusted[0], origin, cropped, ops)
                _, resized, ops = render(pixels(cropped), scale=0.5)
                second = make_receipt(trusted[1], origin, resized, ops, first)
                bad_second = make_receipt(untrusted, origin, resized, ops, first)
                _, encoded, ops = render(pixels(resized), format="jpeg", quality=60)
                third = make_receipt(trusted[2], origin, encoded, ops, second)
                untrusted_middle = make_receipt(trusted[2], origin, encoded, ops, bad_second)
                digest = digest_bytes(encoded)
                identity, state = verify_status(catalog, third, digest)
                a, b, c = third["receipts"]
                _, another_crop, alternate_ops = first_crop(images[other], seed, area)
                alternate_first = make_receipt(trusted[0], catalog.identity(*other),
                                               another_crop, alternate_ops)
                checks.append(dict(
                    site=key[0], version=key[1], area=area, variant=variant,
                    verified=state, identity_correct=identity==origin,
                    omitted_middle=verify_status(catalog, {"schema": 2, "receipts": [a,c]}, digest)[1],
                    reordered=verify_status(catalog, {"schema": 2, "receipts": [b,a,c]}, digest)[1],
                    different_origin=verify_status(
                        catalog, {"schema": 2, "receipts": [alternate_first,b,c]}, digest)[1],
                    unauthorized_middle=verify_status(catalog,untrusted_middle,digest)[1],
                    passed_previous_file=verify_status(catalog,third,digest_bytes(resized))[1]))
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    args.output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        catalog = Catalog(Path(tmp)/"test.sqlite")
        try:
            report = evaluate(args.manifest, catalog)
        finally:
            catalog.close()
    negatives = ("omitted_middle","reordered","different_origin","unauthorized_middle",
                 "passed_previous_file")
    counts = dict(sites=len({r["site"] for r in report}), chains=len(report),
                  confirmed_correct=sum(r["identity_correct"] and r["verified"]=="confirmed"
                                        for r in report),
                  negatives={name:len(report) for name in negatives},
                  negative_confirmations={name:sum(r[name]=="confirmed" for r in report)
                                          for name in negatives})
    write_csv(args.output/"chain_checks.csv",report)
    (args.output/"chain_summary.json").write_text(json.dumps(counts,indent=2)+"\n")
    print(json.dumps(counts,indent=2))


if __name__ == "__main__":
    main()
