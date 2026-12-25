"""DCT fingerprint similarity and geometric SIFT matching."""
import cv2
import numpy as np
from dataclasses import dataclass


@dataclass(frozen=True)
class PreparedFeatures:
    points: np.ndarray
    descriptors: np.ndarray
    colors: np.ndarray


def prepare_features(features):
    if features.get("algorithm") != "image-features-v2":
        raise ValueError("Local matching requires image-features-v2 on both sides.")
    points = np.asarray(features["points"], np.float32).reshape(-1, 2)
    descriptors = np.asarray(features["sift_descriptors"], np.float32).reshape(-1, 128)
    colors = np.asarray(features["point_colors"], np.float32).reshape(-1, 3)
    if len(points) != len(descriptors) or len(points) != len(colors):
        raise ValueError("Point, descriptor and color arrays must have equal lengths.")
    if not all(np.isfinite(value).all() for value in (points, descriptors, colors)):
        raise ValueError("Feature values must be finite.")
    if np.any(descriptors < 0):
        raise ValueError("SIFT descriptor values must be nonnegative.")
    root = np.sqrt(descriptors / np.maximum(descriptors.sum(axis=1, keepdims=True), 1e-8))
    return PreparedFeatures(points, root, colors)


def compare_features(reference, query):
    """Return geometric matching evidence from two serialized feature objects.

    The score orders source candidates. It is not a correctness probability.
    This function reads no images, files, databases or service state.
    """
    source_features = reference if isinstance(reference, PreparedFeatures) else prepare_features(reference)
    query_features = query if isinstance(query, PreparedFeatures) else prepare_features(query)
    source_points, source_desc, source_colors = source_features.points, source_features.descriptors, source_features.colors
    query_points, query_desc, query_colors = query_features.points, query_features.descriptors, query_features.colors
    empty = dict(score=0., inliers=0, matches=0, descriptor_distance=None,
                 color_error=None, affine=None)
    if min(len(source_desc), len(query_desc)) < 5:
        return empty
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    neighbors = matcher.knnMatch(query_desc, source_desc, k=2)
    reverse = matcher.match(source_desc, query_desc)
    matches = [
        best for best, second in neighbors
        if best.distance < .8 * second.distance and best.distance < .5
        and reverse[best.trainIdx].trainIdx == best.queryIdx
    ]
    if len(matches) < 5:
        return empty
    source = np.float32([source_points[m.trainIdx] for m in matches])
    target = np.float32([query_points[m.queryIdx] for m in matches])
    matrix, mask = cv2.estimateAffinePartial2D(
        source, target, method=cv2.RANSAC, ransacReprojThreshold=2.,
        maxIters=2000, confidence=.995)
    if matrix is None or mask is None:
        return empty
    scale = float(np.sqrt(abs(np.linalg.det(matrix[:, :2]))))
    selected = mask.ravel().astype(bool)
    count = int(selected.sum())
    if not .1 < scale < 10 or count < 5:
        return empty
    if np.linalg.eigvalsh(np.cov(target[selected].T)).min() < 4:
        return empty
    inlier_matches = [m for m, valid in zip(matches, selected) if valid]
    distance = float(np.median([m.distance for m in inlier_matches]))
    color_error = float(np.median([
        np.abs(source_colors[m.trainIdx] - query_colors[m.queryIdx]).mean()
        for m in inlier_matches
    ]))
    score = count * (1 - distance)**3 / (1 + color_error)**2
    return dict(score=score, inliers=count, matches=len(matches),
                descriptor_distance=distance, color_error=color_error, affine=matrix.tolist())


def compare_dct(reference, query):
    """Compare matching bit positions, including corresponding grid cells."""
    def similarity(a, b):
        return float(np.mean(np.equal(a, b)))

    global_score = similarity(reference["global_fingerprint"], query["global_fingerprint"])
    left, right = reference["local_fingerprints"], query["local_fingerprints"]
    if len(left) != len(right) or len(left) != 25:
        # Partial grids do not carry cell indices. Avoid comparing unrelated windows.
        return global_score, global_score, None
    local_score = similarity(left, right)
    return (global_score + local_score) / 2, global_score, local_score


def compare_many(query, candidates, method="both"):
    if method not in ("both", "dct", "sift"):
        raise ValueError("Unknown comparison method.")
    prepared = prepare_features(query) if method != "dct" else None
    results = []
    for index, candidate in enumerate(candidates):
        row = {"index": index}
        if method != "sift":
            row["dct_score"], row["dct_global"], row["dct_local"] = compare_dct(candidate, query)
        if prepared is not None:
            evidence = compare_features(candidate, prepared)
            row.update(sift_score=evidence["score"], inliers=evidence["inliers"])
        results.append(row)
    return results
