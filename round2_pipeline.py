"""Recheck top-ranked SSCD candidates with SIFT and preregistered DCT fingerprints."""
import argparse
from collections import Counter
import csv
import json
from pathlib import Path
from zlib import crc32

import cv2
import numpy as np

from image_features import MAX_FEATURES
from round2 import CASES, dct_hash, registered_regions, transformed
from run import write_csv
from watermark import IDENTITY, load_image, locate_query, principal_component, region_patches, sift

SIDE = 64


def prepare_record(image):
    gray, axis = principal_component(image)
    regions = registered_regions(gray, "grid", 15)
    patches, indices = region_patches(gray, regions, SIDE, IDENTITY)
    if len(indices) != len(regions):
        raise ValueError("A registration window extends beyond the source.")
    keypoints, descriptors = sift(gray, MAX_FEATURES)
    xy = np.float32([point.pt for point in keypoints])
    bits = np.stack([dct_hash(patch) for patch in patches])
    return axis, regions, xy, descriptors, bits


def check_candidate(record, query, threshold):
    axis, regions, coords, descriptors, fingerprints = record
    patch_image, _ = principal_component(query, axis)
    if descriptors is None:
        return dict(status="alignment_failed", inliers=0, usable=0, score=None), None
    estimated, inliers = locate_query(coords, descriptors, patch_image, MAX_FEATURES)
    if estimated is None:
        return dict(status="alignment_failed", inliers=inliers, usable=0, score=None), None
    patches, visible = region_patches(patch_image, regions, SIDE, estimated)
    if not len(visible):
        return dict(status="no_region", inliers=inliers, usable=0, score=None), estimated
    bits = np.stack([dct_hash(patch) for patch in patches])
    score = float((bits == fingerprints[visible]).mean(axis=1).max())
    return dict(status="accept" if score > threshold else "below_threshold",
                inliers=inliers, usable=len(visible), score=score), estimated


def summarize(rows):
    output = {}
    for kind in ("closed", "open"):
        output[kind] = {}
        for case in ("all", *CASES):
            kept = [row for row in rows if row["scenario"] == kind
                    and (case == "all" or row["case"] == case)]
            counts = Counter(row["status"] for row in kept)
            genuine = sum(row["status"] == "accept" and row["candidate"] == row["source"] for row in kept)
            output[kind][case] = dict(
                n=len(kept), accepted_correct=genuine, accepted_wrong=counts["accept"] - genuine,
                alignment_failed=counts["alignment_failed"], no_region=counts["no_region"],
                below_threshold=counts["below_threshold"],
                known_geometry_exceeds_3px=sum(row.get("corner_error_px", 0) > 3 for row in kept),
            )
    return output


def run(images, retrieval, grid_directory):
    with (retrieval / "pairs.csv").open(encoding="utf-8-sig") as handle:
        pairs = list(csv.DictReader(handle))
    with (retrieval / "retrieval_scores.csv").open(encoding="utf-8-sig") as handle:
        rankings = [row for row in csv.DictReader(handle) if row["method"] == "sscd_multiscale"
                    and row["split"] == "test"]
    grid = json.loads((grid_directory / "summary.json").read_text())
    threshold = grid["aligned"]["registered_grid"]["dct_phash"]["threshold"]

    registrations = {}
    for pair in pairs:
        for phase in ("A", "B"):
            name = f'{pair["name"]}:{phase}'
            registrations[name] = prepare_record(load_image(images / phase / pair["name"]))
    print(f"Registered {len(registrations)} original results", flush=True)

    source = None
    rows = []
    for index, ranking in enumerate(rankings):
        name, phase = ranking["source"].rsplit(":", 1)
        if ranking["source"] != source:
            source = ranking["source"]
            image = load_image(images / phase / name)
            height, width = image.shape[:2]
            plane = np.float32([[0, 0, 1], [width - 1, 0, 1],
                                [0, height - 1, 1], [width - 1, height - 1, 1]])
        query, truth, _ = transformed(image, ranking["case"], crc32(name.encode()))
        for scenario, key in (("closed", "top_id"), ("open", "withheld_top")):
            candidate = ranking[key]
            result, affine = check_candidate(registrations[candidate], query, threshold)
            if affine is not None and candidate == ranking["source"]:
                result["corner_error_px"] = float(np.linalg.norm(plane @ (affine - truth).T, axis=1).max())
            rows.append({**result, "source": source, "candidate": candidate,
                         "case": ranking["case"], "scenario": scenario})
        if (index + 1) % 200 == 0:
            print(f"SIFT + DCT: {index + 1}/{len(rankings)} queries", flush=True)
    return rows, threshold


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--retrieval", type=Path, required=True)
    parser.add_argument("--grid", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    cv2.setRNGSeed(123)
    args.output.mkdir(parents=True, exist_ok=True)
    rows, threshold = run(args.data, args.retrieval, args.grid)
    write_csv(args.output / "decisions.csv", rows)
    summary = dict(dct_threshold=threshold, sift_max_features=MAX_FEATURES, **summarize(rows))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({kind: summary[kind]["all"] for kind in ("closed", "open")}, indent=2))


if __name__ == "__main__":
    main()
