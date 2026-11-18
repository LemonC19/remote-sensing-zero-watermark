"""Command-line entry points and a reproducible LEVIR-CD pilot."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import cv2
import numpy as np
import torch

from train_sdae import load_encoder, train
from watermark import IDENTITY, PAPER_THRESHOLD, load_image, register, sha256, verify

PAPER_WIDTHS = (10_000, 6_724, 4_096)
TRAIN_SCENES = {"2", "55"}
VALIDATION_SCENES = {"77"}
TEST_SCENES = {"102", "121"}


def save_record(destination, record):
    destination.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination.parent, delete=False) as handle:
        temporary = Path(handle.name)
        try:
            np.savez_compressed(handle, **record)
            handle.close()
            temporary.replace(destination)
        finally:
            temporary.unlink(missing_ok=True)


def read_record(path, model_hash):
    with np.load(path, allow_pickle=False) as file:
        record = dict(file)
    metadata = json.loads(record["metadata"].item())
    if metadata["format"] != 1 or metadata["model_sha256"] != model_hash:
        raise ValueError(f"Registration and encoder do not match: {path}")
    return record, metadata


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def scene_group(path):
    return path.stem.split("_")[1]


def image_paths(directory):
    suffixes = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
    return sorted(path for path in directory.iterdir()
                  if path.is_file() and not path.name.startswith(".")
                  and path.suffix.lower() in suffixes)


def check_output(destination, inputs):
    if destination.resolve() in {path.resolve() for path in inputs}:
        raise ValueError(f"Output path refers to an input: {destination}")


def train_model(args):
    if args.train_dir is not None:
        before = image_paths(args.train_dir)
        validation = image_paths(args.validation_dir)
    else:
        sources = sorted((args.data / "A").glob("test_*.png"))
        before = [path for path in sources if scene_group(path) in TRAIN_SCENES]
        validation = [path for path in sources if scene_group(path) in VALIDATION_SCENES]
        for subset in (before, validation):
            subset.extend(args.data / "B" / path.name for path in list(subset))
    if not before or not validation:
        raise ValueError("The training and validation image sets must both be nonempty.")
    if {sha256(path) for path in before} & {sha256(path) for path in validation}:
        raise ValueError("Identical files occur in the training and validation sets.")
    check_output(args.model, [*before, *validation])
    result = train(before, validation, args.model, args.side, PAPER_WIDTHS,
                   args.steps, args.patches, args.seed, args.l2, args.batch_size, args.device)
    print_json(result)


def transformations(image):
    height, width = image.shape[:2]
    _, compressed = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 60])
    jpeg = cv2.imdecode(compressed, cv2.IMREAD_UNCHANGED)
    resized = cv2.resize(image, None, fx=0.75, fy=0.75, interpolation=cv2.INTER_AREA)
    # OpenCV's resize maps pixel centers, including the half-pixel offset.
    resize_affine = np.float32([[0.75, 0, -0.125], [0, 0.75, -0.125]])
    affine = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), 15, 1)
    rotated = cv2.warpAffine(image, affine, (width, height), borderMode=cv2.BORDER_REFLECT_101)
    x0, y0 = width // 8, height // 8
    crop = image[y0:height - y0, x0:width - x0]
    crop_affine = np.float32([[1, 0, -x0], [0, 1, -y0]])
    _, cropped_jpeg = cv2.imencode(".jpg", crop, [cv2.IMWRITE_JPEG_QUALITY, 60])
    yield "original", image, IDENTITY
    yield "jpeg_q60", jpeg, IDENTITY
    yield "scale_075", resized, resize_affine
    yield "rotate_15", rotated, affine
    yield "crop_75_each_axis", crop, crop_affine
    yield "crop_75_and_jpeg", cv2.imdecode(cropped_jpeg, cv2.IMREAD_UNCHANGED), crop_affine


def write_csv(destination, entries):
    keys = list(dict.fromkeys(key for item in entries for key in item))
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys)
        writer.writeheader()
        writer.writerows(entries)


def benchmark(args, encoder, model_hash):
    files = sorted((args.data / "A").glob("test_*.png"))
    held_out = [path for path in files if scene_group(path) in TEST_SCENES]
    if len(held_out) != len(TEST_SCENES):
        raise ValueError("Expected both held-out LEVIR-CD sample scenes.")
    args.output.mkdir(parents=True, exist_ok=True)
    records = {}
    config = {"count": args.regions, "radius_factor": args.radius_factor, "min_scale": args.min_scale}
    all_hashes = {path: sha256(path) for path in files}
    for path in files:
        record = register(path, encoder, path.stem, config, model_hash)
        records[path] = record
        save_record(args.output / "registry" / f"{path.stem}.npz", record)

    results, retrieval = [], []
    for path in held_out:
        source = load_image(path)
        positive_cases = list(transformations(source))
        later_date = load_image(args.data / "B" / path.name)
        cases = [*positive_cases, ("same_place_other_date", later_date, IDENTITY)]
        for case, image, known in cases:
            positive = case != "same_place_other_date"
            for mode, transform in (("known_affine", known), ("sift_ransac", None)):
                result, qr = verify(image, records[path], encoder, args.threshold, transform)
                results.append(dict(source=path.name, case=case, alignment=mode,
                                    expected_match=positive, **result))
                if positive and case == "original" and mode == "known_affine":
                    cv2.imwrite(str(args.output / f"{path.stem}_recovered.png"), qr)
            ranked = []
            for candidate, record in records.items():
                result, _ = verify(image, record, encoder, args.threshold)
                if result["status"] == "match":
                    ranked.append((result["nc"], candidate.name))
            ranked.sort(reverse=True)
            top_score, top_name = ranked[0] if ranked else (None, None)
            retrieval.append(dict(query_from=path.name, case=case, expected=path.name if positive else "",
                                  top_match=top_name, top_nc=top_score,
                                  matches=len(ranked), correct=top_name == (path.name if positive else None)))
        for wrong_path in held_out:
            if path != wrong_path:
                result, _ = verify(load_image(wrong_path), records[path], encoder, args.threshold,
                                   IDENTITY)
                results.append(dict(source=path.name, case="other_scene_known_grid",
                                    alignment="known_affine", expected_match=False,
                                    query=wrong_path.name, **result))

    if any(sha256(path) != digest for path, digest in all_hashes.items()):
        raise RuntimeError("An input file changed during the experiment.")
    write_csv(args.output / "verification.csv", results)
    write_csv(args.output / "retrieval.csv", retrieval)
    summary = {}
    for mode in ("known_affine", "sift_ransac"):
        summary[mode] = {}
        for case in dict.fromkeys(row["case"] for row in results if row["alignment"] == mode):
            rows = [row for row in results if row["alignment"] == mode and row["case"] == case]
            summary[mode][case] = {
                "n": len(rows), "nc": [row["nc"] for row in rows],
                "matches": sum(row["status"] == "match" for row in rows),
                "insufficient": sum(row["status"] == "insufficient_evidence" for row in rows),
                "qr_decoded": sum(row.get("qr_decoded", False) for row in rows),
            }
    summary.update(threshold=args.threshold, test=[p.name for p in held_out],
                   model_sha256=model_hash, lsfr=config, original_sha256_unchanged=True,
                   positive_top1=sum(row["correct"] for row in retrieval if row["expected"]),
                   retrieval_positives=sum(bool(row["expected"]) for row in retrieval),
                   negatives_without_match=sum(row["correct"] for row in retrieval if not row["expected"]),
                   retrieval_negatives=sum(not row["expected"] for row in retrieval))
    features = np.concatenate([
        (record["zero_watermarks"] ^ record["copyright_map"]).reshape(len(record["regions"]), -1)
        for record in records.values()
    ])
    summary["feature_diagnostics"] = {
        "registered_patches": len(features),
        "distinct_bit_vectors": len(np.unique(features, axis=0)),
        "minimum_bit_agreement": float(min((features == item).mean(axis=1).min() for item in features)),
    }
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print_json(summary)


def add_lsfr_options(parser):
    parser.add_argument("--regions", type=int, default=12)
    parser.add_argument("--radius-factor", type=float, default=2.0)
    parser.add_argument("--min-scale", type=float, default=15.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=4)
    commands = parser.add_subparsers(dest="command", required=True)
    train_cmd = commands.add_parser("train")
    train_cmd.add_argument("--data", type=Path, default=Path("data/levir"))
    train_cmd.add_argument("--train-dir", type=Path)
    train_cmd.add_argument("--validation-dir", type=Path)
    train_cmd.add_argument("--model", type=Path, required=True)
    train_cmd.add_argument("--side", type=int, default=64)
    train_cmd.add_argument("--steps", type=int, default=10)
    train_cmd.add_argument("--patches", type=int, default=32)
    train_cmd.add_argument("--seed", type=int, default=20261118)
    train_cmd.add_argument("--l2", type=float, default=1)
    train_cmd.add_argument("--batch-size", type=int, default=32)
    train_cmd.add_argument("--device", default="cpu")

    reg = commands.add_parser("register")
    reg.add_argument("source", type=Path)
    reg.add_argument("record", type=Path)
    reg.add_argument("--payload", required=True)
    reg.add_argument("--model", type=Path, required=True)
    add_lsfr_options(reg)

    ver = commands.add_parser("verify")
    ver.add_argument("query", type=Path)
    ver.add_argument("record", type=Path)
    ver.add_argument("--model", type=Path, required=True)
    ver.add_argument("--threshold", type=float, default=PAPER_THRESHOLD)
    ver.add_argument("--affine", type=float, nargs=6, help="Source pixel to query pixel, row-major.")
    ver.add_argument("--qr", type=Path)

    search = commands.add_parser("search")
    search.add_argument("query", type=Path)
    search.add_argument("registry", type=Path)
    search.add_argument("--model", type=Path, required=True)
    search.add_argument("--threshold", type=float, default=PAPER_THRESHOLD)

    bench = commands.add_parser("benchmark")
    bench.add_argument("--model", type=Path, required=True)
    bench.add_argument("--data", type=Path, default=Path("data/levir"))
    bench.add_argument("--output", type=Path, required=True)
    bench.add_argument("--threshold", type=float, default=PAPER_THRESHOLD)
    add_lsfr_options(bench)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(123)
    if args.command == "train":
        if bool(args.train_dir) != bool(args.validation_dir):
            parser.error("--train-dir and --validation-dir must be provided together.")
        if min(args.batch_size, args.steps, args.patches) < 1 or args.side < 16 or args.l2 < 0:
            parser.error("Specify positive counts, an input side of at least 16, and nonnegative L2.")
        train_model(args)
        return
    model_hash = sha256(args.model)
    encoder = load_encoder(args.model)
    if args.command == "register":
        check_output(args.record, [args.source, args.model])
        config = {"count": args.regions, "radius_factor": args.radius_factor, "min_scale": args.min_scale}
        record = register(args.source, encoder, args.payload, config, model_hash)
        save_record(args.record, record)
        print_json(dict(record=str(args.record), lsfr=len(record["regions"])))
    elif args.command == "verify":
        record, metadata = read_record(args.record, model_hash)
        affine = np.asarray(args.affine).reshape(2, 3) if args.affine else None
        result, qr = verify(load_image(args.query), record, encoder, args.threshold, affine)
        if args.qr and qr is not None:
            check_output(args.qr, [args.query, args.record, args.model])
            if not cv2.imwrite(str(args.qr), qr):
                raise ValueError(f"Could not write QR diagnostic: {args.qr}")
        print_json(dict(source=metadata["source"], **result))
    elif args.command == "search":
        image = load_image(args.query)
        results = []
        for path in sorted(args.registry.glob("*.npz")):
            record, metadata = read_record(path, model_hash)
            result, _ = verify(image, record, encoder, args.threshold)
            results.append(dict(source=metadata["source"], record=path.name, **result))
        print_json(sorted(results, key=lambda row: -(row["nc"] or 0)))
    else:
        benchmark(args, encoder, model_hash)


if __name__ == "__main__":
    main()
