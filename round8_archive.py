"""Verify the actual archive search on fresh, geographically disjoint HLS imagery."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import csv
from dataclasses import dataclass
import hashlib
from io import BytesIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from zlib import crc32

import cv2
import numpy as np
from PIL import Image

from archive_replay import decode, exact_replays, store_original
from derivation_receipts import render


@dataclass(frozen=True)
class Asset:
    asset_id: str
    version: str
    file_sha256: str


def crop_window(image, site):
    height, width = image.shape[:2]
    rng = np.random.default_rng(crc32(site.encode()))
    x = round(width * rng.uniform(.06, .34))
    y = round(height * rng.uniform(.06, .34))
    return x, y, round(width * .43) | 1, round(height * .37) | 1


def variants(image, site):
    height, width = image.shape[:2]
    crop = crop_window(image, site)
    xx, yy, cols, rows = crop
    patch = image[yy:yy+rows, xx:xx+cols]
    buffer = BytesIO()
    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(buffer, format="PNG",
                                                                compress_level=2)
    yield "reencode_png", buffer.getvalue()
    yield "native_crop_jpeg71", render(image, crop=crop, format="jpeg", quality=71)[1]
    yield "round7_odd_half_jpeg77", render(image, crop=crop, scale=.5, format="jpeg", quality=77)[1]
    yield "whole_area_063", render(image, scale=.63)[1]
    resized = cv2.resize(image, (round(width*.74), round(height*.74)), interpolation=cv2.INTER_CUBIC)
    yield "whole_cubic_074_jpeg86", render(resized, format="jpeg", quality=86)[1]
    turn = cv2.rotate(patch, cv2.ROTATE_90_CLOCKWISE)
    yield "native_crop_turn90_jpeg73", render(turn, format="jpeg", quality=73)[1]
    yield "whole_rotate_17", render(image, rotate=17)[1]
    yield "whole_rotate_minus23_jpeg83", render(image, rotate=-23, format="jpeg", quality=83)[1]
    yield "severe_crop_scale_rotate_jpeg", render(image, crop=crop, scale=.53, rotate=11,
                                                  format="jpeg", quality=60)[1]


def assess(manifest, output, verify_open=True, workers=1):
    rows = []
    with manifest.open(encoding="utf-8-sig") as handle:
        metadata = list(csv.DictReader(handle))
    with TemporaryDirectory(prefix=".round8-archive-", dir=output) as directory:
        archive = Path(directory)
        gallery, pixels = [], []
        for record in metadata:
            data = (manifest.parent / record["path"]).read_bytes()
            digest = hashlib.sha256(data).hexdigest()
            image = decode(data)
            store_original(archive, digest, data, image)
            gallery.append(Asset(record["asset_id"], record["version"], digest))
            pixels.append(image)
        def test_original(pair):
            asset, image = pair
            results = []
            withheld = [item for item in gallery if item != asset]
            for case, data in variants(image, asset.asset_id):
                query = decode(data)
                trials = {"closed": gallery, "open": withheld} if verify_open else {"closed": gallery}
                for trial, group in trials.items():
                    hits, info = exact_replays(archive, group, query, data, [])
                    values = [group[i] for i in hits]
                    result = ("correct" if values == [asset] else "ambiguous" if len(values) > 1
                              else "wrong" if values else "rejected")
                    detail = info["replay_recipes"].get(asset.file_sha256, {})
                    results.append(dict(site=asset.asset_id, version=asset.version, case=case,
                                        trial=trial, outcome=result, recipe=detail.get("operation"),
                                        candidates=";".join(f"{item.asset_id}/{item.version}" for item in values)))
            return results

        with ThreadPoolExecutor(max_workers=workers) as pool:
            for index, result in enumerate(pool.map(test_original, zip(gallery, pixels)), 1):
                rows.extend(result)
                if index % 4 == 0:
                    print(f"{index}/{len(gallery)} originals", flush=True)
    return rows


def summarize(rows):
    table = {}
    for case in dict.fromkeys(row["case"] for row in rows):
        table[case] = {}
        for trial in dict.fromkeys(row["trial"] for row in rows):
            group = [row for row in rows if row["case"] == case and row["trial"] == trial]
            counts = Counter(row["outcome"] for row in group)
            table[case][trial] = {"n": len(group), **{
                key: counts[key] for key in ("correct", "wrong", "ambiguous", "rejected")}}
    return {"sites": len({row["site"] for row in rows}), "cases": table}


def signed_severe(manifest, output):
    """Use the same severe query bytes with a two-party signed processing chain."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from derivation_receipts import digest_bytes, make_receipt
    from round5_provenance import verify_status
    from run import write_csv
    from zero_watermark import Catalog, Policy, prepare_registration, raw_pixels

    with manifest.open(encoding="utf-8-sig") as handle:
        entries = list(csv.DictReader(handle))
    with TemporaryDirectory(dir=output) as temp:
        catalog = Catalog(Path(temp) / "registry.sqlite")
        try:
            first_key, second_key = (Ed25519PrivateKey.generate() for _ in range(2))
            catalog.trust_signer("crop processor", first_key.public_key())
            catalog.trust_signer("delivery processor", second_key.public_key())
            policy = Policy.from_profile("oversample_retry", 59/63, "signed severe test")
            evidence = {}
            for entry in entries:
                key = entry["asset_id"], entry["version"]
                pixels, digest = raw_pixels(manifest.parent / entry["path"])
                catalog.add(prepare_registration(pixels, key, digest, policy), policy)
                original = catalog.identity(*key)
                crop = crop_window(pixels, key[0])
                _, cropped, operation = render(pixels, crop=crop)
                first = make_receipt(first_key, original, cropped, operation)
                _, query, operation = render(decode(cropped), scale=.53, rotate=11,
                                             format="jpeg", quality=60)
                expected = render(pixels, crop=crop, scale=.53, rotate=11,
                                  format="jpeg", quality=60)[1]
                if query != expected:
                    raise ValueError("Verification must use the same query bytes as the archive test.")
                receipt = make_receipt(second_key, original, query, operation, first)
                evidence[key] = original, digest_bytes(query), receipt

            rows = []
            for entry in entries:
                key = entry["asset_id"], entry["version"]
                counterpart = entry["other_asset_id"], entry["other_version"]
                original, digest, receipt = evidence[key]
                recovered, valid = verify_status(catalog, receipt, digest)
                _, swapped = verify_status(catalog, receipt, evidence[counterpart][1])
                rows.append(dict(site=key[0], version=key[1], verified=valid,
                                 identity_correct=recovered == original, other_sensor=swapped))
        finally:
            catalog.close()
    write_csv(output / "signed_severe.csv", rows)
    return dict(sites=len({r["site"] for r in rows}), positives=len(rows), negatives=len(rows),
                correctly_confirmed=sum(r["verified"] == "confirmed" and r["identity_correct"]
                                        for r in rows),
                swapped_confirmed=sum(r["other_sensor"] == "confirmed" for r in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--closed-only", action="store_true")
    modes.add_argument("--signed-severe", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    cv2.setNumThreads(1 if args.workers > 1 else 2)
    args.output.mkdir(parents=True, exist_ok=True)
    if args.signed_severe:
        summary = signed_severe(args.manifest, args.output)
        payload = json.dumps(summary, indent=2) + "\n"
        (args.output / "signed_severe.json").write_text(payload)
        print(payload, end="")
        return
    rows = assess(args.manifest, args.output, not args.closed_only, args.workers)
    with (args.output / "queries.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows)
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
