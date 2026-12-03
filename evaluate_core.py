"""Reproduce feature-only retrieval with the public single-image core and example matcher."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2

from evaluation_cases import cases
from feature_match import compare_features, prepare_features
from stateless_core import ExtractRequest, extract_features
import base64


def feature(data, cache):
    key = sha256(data).hexdigest()
    path = cache / (key + ".json")
    if path.exists():
        value = json.loads(path.read_text())
        if value["algorithm"] == "image-features-v2":
            return value
    request = ExtractRequest(image_base64=base64.b64encode(data).decode())
    value = extract_features(request).features.model_dump(mode="json")
    with NamedTemporaryFile(mode="w", dir=cache, prefix=".feature-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            json.dump(value, stream)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)
    return value


def evaluate(manifest, split, cache, workers):
    with manifest.open(encoding="utf-8-sig") as stream:
        metadata = [r for r in csv.DictReader(stream) if r["split"] == split]
    if len(metadata) < 2:
        raise ValueError("A benchmark needs at least two source records in the chosen split.")
    data = [(manifest.parent / r["path"]).read_bytes() for r in metadata]
    references = [prepare_features(feature(value, cache)) for value in data]
    # All comparisons below consume only the JSON output. Pixels are used solely to create queries.
    def one_source(item):
        i, row = item
        from archive_replay import decode
        rows = []
        for case, encoded in cases(decode(data[i]), row["asset_id"]):
            query = prepare_features(feature(encoded, cache))
            scores = [compare_features(reference, query)["score"] for reference in references]
            order = sorted(range(len(scores)), key=lambda k: -scores[k])
            first = order[0]
            ties = sum(s == scores[first] for s in scores)
            for trial, leader in (("closed", first), ("open", next(k for k in order if k != i))):
                rank = order.index(i) + 1
                rows.append(dict(
                    site=row["asset_id"], version=row["version"], case=case, trial=trial,
                    correct=leader == i and ties == 1 and scores[leader] > 0,
                    true_rank=rank if scores[i] > 0 else len(scores) + 1,
                    score=scores[leader], tied=ties > 1,
                    candidate=metadata[leader]["asset_id"] + "/" + metadata[leader]["version"]))
        return rows
    all_rows = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for index, rows in enumerate(pool.map(one_source, enumerate(metadata)), 1):
            all_rows.extend(rows)
            print(f"{split} {index}/{len(metadata)} source images", flush=True)
    return all_rows


def summarize(rows, threshold):
    result = {}
    for case in ("all", *dict.fromkeys(r["case"] for r in rows)):
        selected = [r for r in rows if case == "all" or r["case"] == case]
        closed = [r for r in selected if r["trial"] == "closed"]
        negatives = [r for r in selected if r["trial"] == "open"]
        result[case] = dict(
            n=len(closed), top1=sum(r["correct"] for r in closed),
            top5=sum(r["true_rank"] <= 5 for r in closed),
            correct_above_threshold=sum(r["correct"] and r["score"] > threshold for r in closed),
            wrong_above_threshold=sum(not r["correct"] and r["score"] > threshold for r in closed),
            open_false_accept=sum(r["score"] > threshold for r in negatives))
    return result


def write_rows(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--calibration", type=Path)
    source.add_argument("--frozen-threshold", type=Path)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cache = args.output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    if args.calibration:
        rows = evaluate(args.calibration, "calibration", cache, args.workers)
        threshold = max(r["score"] for r in rows if r["trial"] == "open")
        write_rows(args.output / "calibration.csv", rows)
    else:
        threshold = json.loads(args.frozen_threshold.read_text())["threshold"]
    (args.output / "threshold.json").write_text(json.dumps(dict(threshold=threshold)) + "\n")
    heldout = evaluate(args.test, "test", cache, args.workers)
    write_rows(args.output / "holdout.csv", heldout)
    summary = dict(algorithm="image-features-v2", matching="mutual RootSIFT with geometric and color evidence",
                   sites=len({r["site"] for r in heldout}), threshold=threshold,
                   results=summarize(heldout, threshold))
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
