"""Image-side feature primitives shared by the service and experiments."""
import cv2
import numpy as np

from watermark import local_regions, sift

MAX_FEATURES = 1000


def dct_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    reduced = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low_frequency = cv2.dct(reduced.astype(np.float32))[:8, :8].ravel()[1:]
    return low_frequency > np.median(low_frequency)


def registered_regions(gray, layout, min_scale):
    if layout == "lsfr":
        points, _ = sift(gray)
        return local_regions(gray, points, count=12, radius_factor=2, min_scale=min_scale)
    height, width = gray.shape
    radius = round(0.11 * min(height, width))
    xs = np.linspace(radius, width - 1 - radius, 5)
    ys = np.linspace(radius, height - 1 - radius, 5)
    return np.float32([[x, y, 0, radius, -90] for y in ys for x in xs])


def gallery_tiles(image):
    height, width = image.shape[:2]
    yield image
    for fraction in (0.5, 0.70710678):
        side = round(min(height, width) * fraction)
        for y in np.linspace(0, height - side, 3).round().astype(int):
            for x in np.linspace(0, width - side, 3).round().astype(int):
                yield image[y:y + side, x:x + side]
