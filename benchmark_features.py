"""Offline integration benchmark using only single-image extractor outputs."""
import argparse
import base64
import csv
from hashlib import sha256
import json
from pathlib import Path
import time

import cv2
import numpy as np
import torch

from archive_replay import decode
from evaluation_cases import cases
from round2 import SSCD
from stateless_core import ExtractRequest, extract_features




def extract(data, encoder, digest, cache):
    key = sha256(data).hexdigest()
    path = cache / (key + ".json")
    if path.exists():
        result = json.loads(path.read_text())
        if result["model_sha256"] == digest and result["algorithm"] == "image-features-v2":
            return result
    request = ExtractRequest(image_base64=base64.b64encode(data).decode())
    result = extract_features(request, encoder, digest).features.model_dump(mode="json")
    path.write_text(json.dumps(result))
    return result


def evaluate(manifest, split, encoder, digest, cache):
    with manifest.open(encoding="utf-8-sig") as stream:
        metadata = [r for r in csv.DictReader(stream) if r["split"] == split]
    registered, images = [], []
    for row in metadata:
        data = (manifest.parent / row["path"]).read_bytes()
        registered.append(extract(data, encoder, digest, cache))
        images.append(decode(data))
    bank = np.asarray([r["retrieval_vectors"] for r in registered], np.float32)
    rows = []
    for source, (item, image) in enumerate(zip(metadata, images)):
        for case, data in cases(image, item["asset_id"]):
            started = time.monotonic()
            query = extract(data, encoder, digest, cache)
            vectors = np.asarray(query["retrieval_vectors"], np.float32)
            # The first output vector is the exact v1.0 SSCD global-query descriptor.
            scores = (vectors[0] @ bank.reshape(-1, 512).T).reshape(len(bank), -1).max(axis=1)
            order = np.argsort(-scores, kind="stable")
            source_rank = int(np.flatnonzero(order == source)[0]) + 1
            withheld = order[order != source]
            first, alternate = int(order[0]), int(withheld[0])
            rows.append(dict(site=item["asset_id"], version=item["version"], case=case,
                             rank=source_rank, top_correct=first == source,
                             top_id=metadata[first]["asset_id"] + "/" + metadata[first]["version"],
                             top_score=float(scores[first]), true_score=float(scores[source]),
                             open_score=float(scores[alternate]),
                             open_id=metadata[alternate]["asset_id"] + "/" + metadata[alternate]["version"],
                             extract_seconds=time.monotonic()-started))
        print(f"{split} {source+1}/{len(metadata)} originals", flush=True)
    return rows


def report(rows, threshold):
    result = {}
    for case in ("all", *dict.fromkeys(r["case"] for r in rows)):
        subset = [r for r in rows if case == "all" or r["case"] == case]
        n = len(subset)
        result[case] = dict(n=n, recall_at_1=sum(r["rank"] == 1 for r in subset),
                            recall_at_5=sum(r["rank"] <= 5 for r in subset),
                            closed_correct=sum(r["top_correct"] and r["top_score"] > threshold for r in subset),
                            closed_wrong=sum(not r["top_correct"] and r["top_score"] > threshold for r in subset),
                            open_false_accept=sum(r["open_score"] > threshold for r in subset))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--test", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    torch.set_num_threads(4)
    cache = args.output / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    digest = sha256(args.model.read_bytes()).hexdigest()
    encoder = SSCD(args.model, args.device, 16)
    calibration = evaluate(args.calibration, "calibration", encoder, digest, cache)
    # Fix the threshold before the held-out set is evaluated.
    threshold = max(r["open_score"] for r in calibration)
    (args.output/"threshold.json").write_text(json.dumps(dict(threshold=threshold, model_sha256=digest)))
    test = evaluate(args.test, "test", encoder, digest, cache)
    for name, rows in (("calibration",calibration),("holdout",test)):
        with (args.output/(name+".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream,rows[0].keys(),lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary = dict(method="single-image SSCD outputs, global query against reference tiles",
                   model_sha256=digest, device=args.device, threshold=threshold,
                   calibration_sites=len({r["site"] for r in calibration}),
                   test_sites=len({r["site"] for r in test}), results=report(test,threshold))
    (args.output/"summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(json.dumps(summary,indent=2))


if __name__ == "__main__":
    main()
