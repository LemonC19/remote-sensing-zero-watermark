"""Reimplementation of the image-side registration and verification in Xu et al."""
from __future__ import annotations

import hashlib
import json
from math import atan2, floor, hypot, sqrt
from pathlib import Path

import cv2
import numpy as np
import qrcode

SIDE = 64
IDENTITY = np.float32([[1, 0, 0], [0, 1, 0]])
PAPER_THRESHOLD = 0.75


def load_image(path):
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise ValueError(f"Cannot read image: {path}")
    if image.dtype != np.uint8 or (image.ndim == 3 and image.shape[2] != 3):
        raise ValueError(f"Expected an 8-bit grayscale or RGB image: {path}")
    return image


def sha256(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def principal_component(image, axis=None):
    if image.ndim == 2:
        return image, None
    vectors = image.reshape(-1, 3)
    if axis is None:
        _, axes = cv2.PCACompute(vectors[::max(1, len(vectors) // 50_000)].astype("float32"),
                                  mean=None, maxComponents=1)
        axis = axes[0]
        if axis.sum() < 0:
            axis = -axis
        # Use the fixed RGB range of the projection, independent of the crop.
        axis /= np.abs(axis).sum()
    axis = np.asarray(axis, dtype=np.float32)
    offset = -255 * axis.clip(max=0).sum()
    gray = cv2.transform(image.astype(np.float32), axis.reshape(1, 3)) + offset
    return gray.round().clip(0, 255).astype(np.uint8), axis


def sift(gray, max_features=0):
    points, descriptors = cv2.SIFT_create(
        nfeatures=max_features, contrastThreshold=0.025).detectAndCompute(gray, None)
    return points, descriptors


def local_regions(gray, points, count=12, radius_factor=2.0, min_scale=15.0):
    if count < 1 or radius_factor <= 0 or not 0 < min_scale <= 27:
        raise ValueError("LSFR requires a positive count and radius factor and a scale in (0, 27].")
    height, width = gray.shape
    candidates = []
    for point in sorted(points, key=lambda p: (-p.size, -p.response, *p.pt)):
        x, y = point.pt
        scale = point.size / 2  # OpenCV reports diameter.
        radius = floor(radius_factor * scale)
        margin = sqrt(2) * radius + 1
        if min_scale <= scale <= 27 and margin <= min(x, y, width - 1 - x, height - 1 - y):
            candidates.append(np.array([x, y, scale, radius, point.angle]))
    if not candidates:
        return np.empty((0, 5), dtype=np.float32)

    groups = []
    for first in candidates[:10]:
        group = [first]
        for item in candidates:
            if all(hypot(*(item[:2] - prior[:2])) >=
                   1.1 * radius_factor * (item[2] + prior[2]) for prior in group):
                group.append(item)
        groups.append(group)
    regions = max(groups, key=lambda group: sum((2 * item[3] + 1) ** 2 for item in group))

    # Use the outermost region in each angular sector, then fill any free slots.
    center = np.array([(width - 1) / 2, (height - 1) / 2])
    sectors = {}
    outer_first = sorted(regions, key=lambda item: -np.linalg.norm((item[:2] - center) / center))
    for index, item in enumerate(outer_first):
        x, y = item[:2] - center
        sector = int((atan2(-y, x) % (2 * np.pi)) * count / (2 * np.pi))
        sectors.setdefault(sector, index)
    chosen = list(sectors.values())
    chosen.extend(i for i in range(len(outer_first)) if i not in sectors.values())
    chosen = [outer_first[i] for i in chosen[:count]]
    return np.asarray(sorted(chosen, key=lambda item: atan2(
        center[1] - item[1], item[0] - center[0])), dtype=np.float32)


def region_patches(gray, regions, side, transform=IDENTITY):
    patches, indices = [], []
    grid = np.linspace(-1, 1, side, dtype=np.float32)
    u, v = np.meshgrid(grid, grid)
    height, width = gray.shape
    for index, (x, y, _, radius, angle) in enumerate(regions):
        # Map the dominant direction in the source image to north in the patch.
        theta = np.deg2rad(angle + 90)
        cosine, sine = np.cos(theta), np.sin(theta)
        map_x = x + radius * (cosine * u - sine * v)
        map_y = y + radius * (sine * u + cosine * v)
        query_x = transform[0, 0] * map_x + transform[0, 1] * map_y + transform[0, 2]
        query_y = transform[1, 0] * map_x + transform[1, 1] * map_y + transform[1, 2]
        if query_x.min() < 0 or query_x.max() > width - 1 or query_y.min() < 0 or query_y.max() > height - 1:
            continue
        patch = cv2.remap(gray, query_x.astype(np.float32), query_y.astype(np.float32), cv2.INTER_LINEAR)
        patches.append(patch)
        indices.append(index)
    return np.array(patches, dtype=np.uint8), np.array(indices, dtype=int)


def locate_query(reference_xy, reference_desc, query_gray, max_features=0):
    """Approximate geographic alignment when the query has no georeference."""
    points, query_desc = sift(query_gray, max_features)
    if query_desc is None or len(query_desc) < 2 or len(reference_desc) < 2:
        return None, 0
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    forward = matcher.knnMatch(reference_desc, query_desc, k=2)
    backward = matcher.knnMatch(query_desc, reference_desc, k=2)
    reverse = {first.queryIdx: first.trainIdx for first, second in backward
               if first.distance < 0.75 * second.distance}
    matches = [first for first, second in forward
               if first.distance < 0.75 * second.distance
               and reverse.get(first.trainIdx) == first.queryIdx]
    if len(matches) < 6:
        return None, len(matches)
    source = np.float32([reference_xy[m.queryIdx] for m in matches])
    dest = np.float32([points[m.trainIdx].pt for m in matches])
    affine, mask = cv2.estimateAffine2D(source, dest, method=cv2.RANSAC,
                                        ransacReprojThreshold=2)
    inliers = int(mask.sum()) if mask is not None else 0
    if affine is None or inliers < 6 or np.linalg.det(affine[:, :2]) <= 0:
        return None, inliers
    return affine, inliers


def make_qr(payload):
    qr = qrcode.QRCode(box_size=1, border=4, error_correction=qrcode.constants.ERROR_CORRECT_M)
    qr.add_data(payload)
    qr.make(fit=True)
    modules = np.asarray(qr.get_matrix(), dtype=bool)
    rows, columns = modules.shape
    if rows > SIDE:
        raise ValueError("The copyright message is too long for a 64 × 64 QR map.")
    top, left = (SIDE - rows) // 2, (SIDE - columns) // 2
    canvas = np.zeros((SIDE, SIDE), dtype=bool)
    canvas[top:top + rows, left:left + columns] = modules
    return canvas


def arnold(value, steps):
    y, x = np.indices((SIDE, SIDE))
    for _ in range(abs(steps)):
        if steps < 0:
            dest_x, dest_y = 5 * x - 3 * y, -3 * x + 2 * y
        else:
            dest_x, dest_y = 2 * x + 3 * y, 3 * x + 5 * y
        shuffled = np.empty_like(value)
        shuffled[dest_y % SIDE, dest_x % SIDE] = value
        value = shuffled
    return value


def register(source, encoder, payload, config, model_hash, steps=5):
    image = load_image(source)
    gray, axis = principal_component(image)
    points, descriptors = sift(gray)
    regions = local_regions(gray, points, **config)
    patches, indices = region_patches(gray, regions, encoder.side)
    if not len(indices):
        raise ValueError("No valid LSFR found. Inspect the source extent and SIFT scale bounds.")
    regions = regions[indices]
    copyright_map = arnold(make_qr(payload), steps)
    return dict(
        metadata=np.array(json.dumps({
            "format": 1, "source": source.name, "sha256": sha256(source), "payload": payload,
            "arnold_steps": steps, "model_sha256": model_hash, "lsfr": config,
        }, ensure_ascii=False)),
        pc1_axis=np.array([]) if axis is None else axis, regions=regions,
        reference_xy=np.float32([p.pt for p in points]), reference_desc=descriptors,
        copyright_map=copyright_map, zero_watermarks=encoder.bits(patches) ^ copyright_map,
    )


def verify(image, record, encoder, threshold=PAPER_THRESHOLD, transform=None):
    axis = record["pc1_axis"]
    gray, _ = principal_component(image, axis if len(axis) else None)
    inliers = None
    if transform is None:
        transform, inliers = locate_query(record["reference_xy"], record["reference_desc"], gray)
    result = {"nc": None, "status": "insufficient_evidence", "lsfr_used": 0,
              "lsfr_registered": len(record["regions"]), "alignment_inliers": inliers}
    if transform is None:
        return result, None
    if not np.isfinite(transform).all() or abs(np.linalg.det(transform[:, :2])) < 1e-8:
        raise ValueError("The source-to-query affine transform must be finite and invertible.")
    patches, indices = region_patches(gray, record["regions"], encoder.side, transform)
    if not len(indices):
        return result, None
    recovered = encoder.bits(patches) ^ record["zero_watermarks"][indices]
    nc = (recovered == record["copyright_map"]).mean(axis=(1, 2))
    best = int(nc.argmax())
    score = float(nc[best])
    metadata = json.loads(record["metadata"].item())
    restored = arnold(recovered[best], -metadata["arnold_steps"])
    qr_image = cv2.resize((~restored).astype(np.uint8) * 255, None, fx=8, fy=8,
                          interpolation=cv2.INTER_NEAREST)
    decoded, _, _ = cv2.QRCodeDetector().detectAndDecode(qr_image)
    result.update(nc=score, lsfr_used=len(indices),
                  status="match" if score > threshold else "no_match",
                  qr_exact=bool(np.array_equal(restored, arnold(
                      record["copyright_map"], -metadata["arnold_steps"]))),
                  qr_decoded=bool(decoded == metadata["payload"]), best_lsfr=int(indices[best]))
    return result, qr_image
