"""Contrast-normalized multiscale local features computed from one image."""
import cv2
import numpy as np


def _spatial_selection(points, shape):
    """Keep at most 64 strong keypoints in each of the 4 by 4 spatial cells."""
    counts = {}
    selected = []
    for index in sorted(range(len(points)), key=lambda i: -points[i].response):
        x, y = points[index].pt
        cell = min(3, int(4 * x / shape[1])), min(3, int(4 * y / shape[0]))
        if counts.get(cell, 0) >= 64:
            continue
        counts[cell] = counts.get(cell, 0) + 1
        selected.append(index)
    return selected


def describe(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    # Smooth before range normalization to avoid amplifying quantization steps.
    gray = cv2.GaussianBlur(gray, (0, 0), 1.25)
    low, high = np.percentile(gray, (1, 99))
    if high - low < .25:
        return (np.empty((0, 2), np.float32), np.empty((0, 128), np.float32),
                np.empty((0, 3), np.float32))
    enhanced = np.uint8(np.clip((gray - low) * (255 / (high - low)), 0, 255))
    factors = (1., 2.) if min(gray.shape) < 256 else (1., .5)
    locations, descriptions, colors = [], [], []
    integral = cv2.integral(image, sdepth=cv2.CV_64F)
    height, width = image.shape[:2]
    for factor in factors:
        scaled = cv2.resize(enhanced, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
        detector = cv2.SIFT_create(
            nfeatures=4000, contrastThreshold=.010, edgeThreshold=14)
        points, descriptors = detector.detectAndCompute(scaled, None)
        if descriptors is None:
            continue
        selected = _spatial_selection(points, scaled.shape)
        descriptors = descriptors[selected]
        points = [points[i] for i in selected]
        for point, descriptor in zip(points, descriptors):
            x, y = (np.asarray(point.pt) + .5) / factor - .5
            radius = max(2, point.size / factor * 1.5)
            left, right = max(0, round(x - radius)), min(width, round(x + radius) + 1)
            top, bottom = max(0, round(y - radius)), min(height, round(y + radius) + 1)
            total = (integral[bottom, right] - integral[top, right]
                     - integral[bottom, left] + integral[top, left])
            mean = total / ((bottom - top) * (right - left))
            locations.append((x, y))
            descriptions.append(descriptor)
            colors.append(mean)
    return (np.asarray(locations, np.float32).reshape(-1, 2),
            np.asarray(descriptions, np.float32).reshape(-1, 128),
            np.asarray(colors, np.float32).reshape(-1, 3))
