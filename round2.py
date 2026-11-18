"""Compare known-alignment verification and pixel-only retrieval on LEVIR-CD."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
from zlib import crc32

import cv2
import numpy as np
import torch
from PIL import Image

from run import write_csv
from train_sdae import load_encoder
from watermark import IDENTITY, load_image, local_regions, principal_component, region_patches, sha256, sift

CASES = ("original", "jpeg_q60", "scale_050", "rotate_15", "crop_area_50",
         "crop_area_25", "crop_area_25_scale_050_jpeg")
TRAINED_ON = {"test_2.png", "test_55.png", "test_77.png"}
K_VALUES = (1, 5, 10)


@dataclass(frozen=True)
class Pair:
    name: str
    before: Path
    after: Path
    region: str
    split: str


def pair_manifest(data, coordinates):
    before = {p.name: p for p in (data / "A").glob("test_*.png")}
    after = {p.name: p for p in (data / "B").glob("test_*.png")}
    if before.keys() != after.keys() or not before:
        raise ValueError("The A and B directories must contain the same nonempty set of image IDs.")
    names = sorted(before)
    if coordinates is None:
        groups = {}
        for name in names:
            key = "_".join(Path(name).stem.split("_")[:2])
            groups.setdefault(key, []).append(name)
        calibration = {key for key in groups if key + ".png" in TRAINED_ON}
    else:
        coords = json.loads(coordinates.read_text())
        points = {name: np.asarray(coords[name]).reshape(2, 2).mean(axis=0) for name in names}
        # Geographical connected components by center separation, about 2 km.
        groups = {}
        remaining = set(names)
        while remaining:
            key = min(remaining)
            members = [key]
            remaining.remove(key)
            for seed in members:
                neighbors = sorted(name for name in remaining
                                   if np.max(np.abs(points[name] - points[seed])) <= 0.02)
                members.extend(neighbors)
                remaining.difference_update(neighbors)
            groups[key] = members
        calibration = {key for key, members in groups.items() if TRAINED_ON.intersection(members)}
        target = len(names) / 3
        for key, members in sorted(groups.items(), key=lambda item: (len(item[1]), item[0])):
            current = sum(len(groups[item]) for item in calibration)
            if key not in calibration and abs(current + len(members) - target) < abs(current - target):
                calibration.add(key)
    if not calibration or len(calibration) == len(groups):
        raise ValueError("Need nonempty, disjoint calibration and test groups.")
    return [Pair(name, before[name], after[name], key, "calibration" if key in calibration else "test")
            for key, members in sorted(groups.items()) for name in sorted(members)]


def stratified_subset(pairs, limit):
    chosen = set()
    for split in ("calibration", "test"):
        buckets = {}
        for pair in pairs:
            if pair.split == split:
                buckets.setdefault(pair.region, []).append(pair)
        interleaved = [group[index] for index in range(max(map(len, buckets.values())))
                       for group in buckets.values() if index < len(group)]
        chosen.update(pair.name for pair in interleaved[:limit])
    return [pair for pair in pairs if pair.name in chosen]


def jpeg(image):
    ok, packed = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 60])
    if not ok:
        raise ValueError("JPEG encoding failed.")
    return cv2.imdecode(packed, cv2.IMREAD_COLOR)


def crop_box(shape, area, position):
    height, width = shape[:2]
    crop_h, crop_w = round(height * np.sqrt(area)), round(width * np.sqrt(area))
    y = round((height - crop_h) * position[0])
    x = round((width - crop_w) * position[1])
    return x, y, crop_w, crop_h


def transformed(image, case, seed):
    height, width = image.shape[:2]
    box = 0, 0, width, height
    if case == "original":
        return image, IDENTITY, box
    if case == "jpeg_q60":
        return jpeg(image), IDENTITY, box
    if case == "rotate_15":
        angle = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), 15, 1)
        rotated = cv2.warpAffine(image, angle, (width, height), borderMode=cv2.BORDER_CONSTANT)
        return rotated, angle, box
    if case.startswith("crop"):
        position = np.random.default_rng(seed).uniform(0.05, 0.95, 2)
        box = crop_box(image.shape, 0.5 if case == "crop_area_50" else 0.25, position)
    x, y, width, height = box
    patch = image[y:y + height, x:x + width]
    scale = 0.5 if "scale" in case else 1
    if scale == 0.5:
        patch = cv2.resize(patch, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if case.endswith("jpeg"):
        patch = jpeg(patch)
    shift = (scale - 1) / 2
    matrix = np.float32([[scale, 0, shift - scale * x], [0, scale, shift - scale * y]])
    return patch, matrix, box


def oracle_region(box):
    x, y, width, height = box
    return np.float32([[x + (width - 1) / 2, y + (height - 1) / 2, 0,
                        np.floor(0.39 * min(width, height)), -90]])


def dct_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    reduced = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low_frequency = cv2.dct(reduced.astype(np.float32))[:8, :8].ravel()[1:]
    return low_frequency > np.median(low_frequency)


class Descriptors:
    def __init__(self, path, device, bemd):
        self.device = device
        self.encoder = load_encoder(path).to(device) if path else None
        self.side = self.encoder.side if self.encoder else 64
        self.methods = ["sdae", "dct_phash"] if self.encoder else ["dct_phash"]
        if bemd:
            from bemd_dft import fingerprint
            self.bemd = fingerprint
            self.methods.append("bemd_dft")
        else:
            self.bemd = None

    @torch.inference_mode()
    def __call__(self, patches):
        result = {"dct_phash": np.asarray([dct_hash(patch) for patch in patches])}
        if self.encoder is not None:
            flat = torch.from_numpy(patches.reshape(len(patches), -1)).to(self.device, torch.float32)
            value = self.encoder(flat.div_(255)).cpu().numpy()
            result["sdae"] = value < value.mean(axis=1, keepdims=True)
        if self.bemd:
            result["bemd_dft"] = np.stack([self.bemd(patch) for patch in patches])
        return result


def add_scores(rows, pair, case, trial, mode, methods, reference, query, available, count):
    for method in methods:
        if len(available):
            local = (reference[method][available] == query[method]).mean(axis=1)
            score = float(local.max())
            mean = float(local.mean())
        else:
            score = mean = None
        rows.append(dict(pair=pair.name, region=pair.region, split=pair.split, case=case,
                         match=trial, mode=mode, method=method, score=score, mean_score=mean,
                         usable=len(available), registered=count))


def registered_regions(gray, layout, min_scale):
    if layout == "lsfr":
        points, _ = sift(gray)
        return local_regions(gray, points, count=12, radius_factor=2, min_scale=min_scale)
    height, width = gray.shape
    radius = round(0.11 * min(height, width))
    xs = np.linspace(radius, width - 1 - radius, 5)
    ys = np.linspace(radius, height - 1 - radius, 5)
    return np.float32([[x, y, 0, radius, -90] for y in ys for x in xs])


def verify_aligned(pairs, describe, output, min_scale, layout):
    records = []
    registry = output / "registered_fingerprints"
    registry.mkdir(parents=True, exist_ok=True)
    for number, pair in enumerate(pairs):
        before, after = load_image(pair.before), load_image(pair.after)
        if before.shape != after.shape or before.ndim != 3:
            raise ValueError(f"Expected aligned RGB imagery: {pair.name}")
        source_gray, axis = principal_component(before)
        anchors = registered_regions(source_gray, layout, min_scale)
        source_patches, indices = region_patches(source_gray, anchors, describe.side)
        anchors = anchors[indices]
        anchor_desc = describe(source_patches) if len(indices) else {}
        np.savez_compressed(registry / Path(pair.name).with_suffix(".npz"),
                            regions=anchors, projection=axis, source_sha256=sha256(pair.before),
                            **anchor_desc)
        # Query scores in this mode are based on the fingerprints read from the registration.
        with np.load(registry / Path(pair.name).with_suffix(".npz"), allow_pickle=False) as file:
            saved = {method: file[method] for method in describe.methods if method in file}
            anchors, axis = file["regions"], file["projection"]
        for case in CASES:
            seed = crc32(pair.name.encode())
            _, _, box = transformed(before, case, seed)
            common = oracle_region(box)
            local_patches, _ = region_patches(source_gray, common, describe.side)
            oracle_desc = describe(local_patches)
            for trial, image in ((True, before), (False, after)):
                variant, transform, _ = transformed(image, case, seed)
                gray, _ = principal_component(variant, axis)
                oracle_patches, visible = region_patches(gray, common, describe.side, transform)
                query_desc = describe(oracle_patches) if len(visible) else {}
                add_scores(records, pair, case, trial, "oracle_window", describe.methods,
                           oracle_desc, query_desc, visible, 1)
                patches, visible = region_patches(gray, anchors, describe.side, transform)
                query_desc = describe(patches) if len(visible) else {}
                add_scores(records, pair, case, trial, f"registered_{layout}", describe.methods,
                           saved, query_desc, visible, len(anchors))
        if (number + 1) % 10 == 0:
            print(f"Known alignment: {number + 1}/{len(pairs)} pairs", flush=True)
    return records


def auc(positive, negative):
    if not positive or not negative:
        return None
    order = np.subtract.outer(positive, negative)
    return float((order > 0).mean() + 0.5 * (order == 0).mean())


def comparison_at(rows, threshold):
    positives = [row for row in rows if row["match"]]
    negatives = [row for row in rows if not row["match"]]
    def accepted(rows):
        return sum(row["score"] is not None and row["score"] > threshold for row in rows)
    return {
        "positive": len(positives), "negative": len(negatives),
        "false_reject": len(positives) - accepted(positives),
        "false_accept": accepted(negatives),
        "positive_no_region": sum(row["score"] is None for row in positives),
        "negative_no_region": sum(row["score"] is None for row in negatives),
    }


def summarize_aligned(rows):
    summary = {}
    for mode, method in sorted({(row["mode"], row["method"]) for row in rows}):
        select = [row for row in rows if row["mode"] == mode and row["method"] == method]
        calibration = [row["score"] for row in select
                       if row["split"] == "calibration" and not row["match"] and row["score"] is not None]
        test = [row for row in select if row["split"] == "test"]
        item = {}
        if calibration:
            threshold = max(calibration)
            item["threshold"] = threshold
            item["test"] = comparison_at(test, threshold)
        if method == "sdae":
            item["paper_0_75"] = comparison_at(test, 0.75)
        item["auc_available"] = auc([row["score"] for row in test if row["match"] and row["score"] is not None],
                                    [row["score"] for row in test if not row["match"] and row["score"] is not None])
        item["per_case"] = {
            case: comparison_at([row for row in test if row["case"] == case], item["threshold"])
            for case in CASES if "threshold" in item
        }
        summary.setdefault(mode, {})[method] = item
    return summary


def gallery_tiles(image):
    height, width = image.shape[:2]
    yield image
    for fraction in (0.5, 0.70710678):
        side = round(min(height, width) * fraction)
        for y in np.linspace(0, height - side, 3).round().astype(int):
            for x in np.linspace(0, width - side, 3).round().astype(int):
                yield image[y:y + side, x:x + side]


class SSCD:
    def __init__(self, model, device, batch_size):
        self.model = torch.jit.load(str(model), map_location=device).eval()
        self.device = device
        self.batch_size = batch_size
        self.mean = torch.tensor([0.485, 0.456, 0.406], device=device)[None, :, None, None]
        self.std = torch.tensor([0.229, 0.224, 0.225], device=device)[None, :, None, None]

    @torch.inference_mode()
    def __call__(self, images):
        inputs = []
        for image in images:
            rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            inputs.append(np.asarray(Image.fromarray(rgb).resize((320, 320), Image.Resampling.BILINEAR)))
        result = []
        for offset in range(0, len(inputs), self.batch_size):
            batch = torch.as_tensor(np.stack(inputs[offset:offset + self.batch_size]), device=self.device)
            batch = batch.permute(0, 3, 1, 2).float().div_(255)
            embedding = self.model((batch - self.mean) / self.std).float()
            result.append(torch.nn.functional.normalize(embedding, dim=1).cpu().numpy())
        return np.concatenate(result)


def retrieve(pairs, feature):
    ids, gallery, hashes = [], [], []
    for pair in pairs:
        for path in (pair.before, pair.after):
            image = load_image(path)
            ids.append(f"{pair.name}:{path.parent.name}")
            gallery.append(feature(list(gallery_tiles(image))))
            hashes.append(dct_hash(image))
    gallery, hashes = np.stack(gallery), np.stack(hashes)
    # Flatten the gallery once to use BLAS for all queries of one pair.
    flat = gallery.reshape(-1, gallery.shape[-1]).T.copy()
    rows = []
    for index, pair in enumerate(pairs):
        variants = [load_image(path) for path in (pair.before, pair.after)]
        queries = [transformed(image, case, crc32(pair.name.encode()))[0]
                   for image in variants for case in CASES]
        vectors = feature(queries)
        full_and_tiles = (vectors @ flat).reshape(len(queries), len(ids), -1)
        dct_scores = (np.stack([dct_hash(query) for query in queries])[:, None, :] ==
                      hashes[None, :, :]).mean(axis=2)
        for method, scores in (("dct_global", dct_scores), ("sscd_global", full_and_tiles[:, :, 0]),
                               ("sscd_multiscale", full_and_tiles.max(axis=2))):
            for q, (case, ranking) in enumerate(zip(CASES * 2, scores)):
                source_idx = 2 * index + (q >= len(CASES))
                order = np.argsort(-ranking, kind="stable")
                without_source = order[order != source_idx]
                top = int(order[0])
                open_top = int(without_source[0])
                rows.append(dict(
                    pair=pair.name, region=pair.region, split=pair.split, case=case,
                    method=method, source=ids[source_idx], sibling=ids[source_idx ^ 1],
                    rank=int(np.flatnonzero(order == source_idx)[0]) + 1, top_id=ids[top],
                    top_score=float(ranking[top]), top_ties=int((ranking == ranking[top]).sum()),
                    true_score=float(ranking[source_idx]), sibling_score=float(ranking[source_idx ^ 1]),
                    withheld_top=ids[open_top], withheld_score=float(ranking[open_top]),
                ))
        if (index + 1) % 10 == 0:
            print(f"Pixel-only retrieval: {index + 1}/{len(pairs)} pairs", flush=True)
    return rows


def summarize_retrieval(rows):
    summary = {}
    for method in sorted({row["method"] for row in rows}):
        calib = [row for row in rows if row["method"] == method and row["split"] == "calibration"]
        test = [row for row in rows if row["method"] == method and row["split"] == "test"]
        threshold = max(row["withheld_score"] for row in calib)
        summary[method] = {"threshold": threshold, "by_case": {}}
        for case in ("all", *CASES):
            selected = [row for row in test if row["case"] == case or case == "all"]
            correctly_accepted = sum(row["rank"] == 1 and row["top_score"] > threshold
                                     for row in selected)
            wrong_accepted = sum(row["rank"] != 1 and row["top_score"] > threshold for row in selected)
            summary[method]["by_case"][case] = {
                "n": len(selected),
                **{f"recall_at_{k}": sum(row["rank"] <= k for row in selected) for k in K_VALUES},
                "top_score_tied": sum(row["top_ties"] > 1 for row in selected),
                "closed_correct_accept": correctly_accepted, "closed_wrong_accept": wrong_accepted,
                "closed_reject": len(selected) - correctly_accepted - wrong_accepted,
                "open_false_accept": sum(row["withheld_score"] > threshold for row in selected),
                "open_top_is_sibling": sum(row["withheld_top"] == row["sibling"] for row in selected),
            }
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--coordinates", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sdae", type=Path)
    parser.add_argument("--sscd", type=Path)
    parser.add_argument("--aligned", action="store_true", help="Run aligned fingerprints without SDAE.")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--min-scale", type=float, default=6)
    parser.add_argument("--registration", choices=("lsfr", "grid"), default="lsfr")
    parser.add_argument("--bemd", action="store_true")
    parser.add_argument("--max-pairs-per-split", type=int)
    args = parser.parse_args()
    if not (args.aligned or args.sdae or args.sscd):
        parser.error("Supply --aligned, --sdae or --sscd.")
    if args.bemd and not (args.aligned or args.sdae):
        parser.error("--bemd requires --aligned or --sdae.")
    if args.max_pairs_per_split is not None and args.max_pairs_per_split < 1:
        parser.error("--max-pairs-per-split must be positive.")
    torch.set_num_threads(args.threads)
    cv2.setNumThreads(1)
    cv2.setRNGSeed(123)
    pairs = pair_manifest(args.data, args.coordinates)
    if args.max_pairs_per_split is not None:
        pairs = stratified_subset(pairs, args.max_pairs_per_split)
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = [{**vars(pair), "before": str(pair.before), "after": str(pair.after)} for pair in pairs]
    write_csv(args.output / "pairs.csv", manifest)
    originals = {path: sha256(path) for pair in pairs for path in (pair.before, pair.after)}
    summary = dict(pairs=dict(Counter(pair.split for pair in pairs)),
                   zones={split: len({pair.region for pair in pairs if pair.split == split})
                          for split in ("calibration", "test")},
                   gallery_ids=2 * len(pairs), cases=CASES, coordinates=bool(args.coordinates))
    if args.aligned or args.sdae:
        model = Descriptors(args.sdae, args.device, args.bemd)
        rows = verify_aligned(pairs, model, args.output, args.min_scale, args.registration)
        write_csv(args.output / "aligned_scores.csv", rows)
        summary.update(min_scale=args.min_scale, aligned=summarize_aligned(rows))
        if args.sdae:
            summary["sdae_sha256"] = sha256(args.sdae)
    if args.sscd:
        rows = retrieve(pairs, SSCD(args.sscd, args.device, args.batch_size))
        write_csv(args.output / "retrieval_scores.csv", rows)
        summary.update(sscd_sha256=sha256(args.sscd), retrieval=summarize_retrieval(rows))
    if any(sha256(path) != digest for path, digest in originals.items()):
        raise RuntimeError("An original image changed during the experiment.")
    summary["original_files_unchanged"] = True
    (args.output / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps({"pairs": summary["pairs"], "zones": summary["zones"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
