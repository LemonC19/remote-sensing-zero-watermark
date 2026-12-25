"""Image decoding and DCT fingerprints used by the current extraction service."""
import cv2
import numpy as np

IDENTITY = np.float32([[1, 0, 0], [0, 1, 0]])


TIFF_HEADERS = (b"II*\x00", b"MM\x00*", b"II+\x00", b"MM\x00+")


def decode_image(data):
    pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is not None and pixels.dtype == np.uint16 and data.startswith(TIFF_HEADERS):
        # Preserve relative band intensities, including 10/12-bit data in a uint16 container.
        pixels = cv2.normalize(pixels, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    if pixels is None or pixels.dtype != np.uint8 or (pixels.ndim == 3 and pixels.shape[2] != 3):
        raise ValueError("Expected grayscale or RGB, 8-bit or unsigned 16-bit TIFF.")
    return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR) if pixels.ndim == 2 else pixels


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


def dct_hash(image):
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
    reduced = cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA)
    low_frequency = cv2.dct(reduced.astype(np.float32))[:8, :8].ravel()[1:]
    return low_frequency > np.median(low_frequency)


def grid_fingerprints(image, side=128):
    gray, projection = principal_component(image)
    height, width = gray.shape
    radius = round(0.11 * min(height, width))
    xs = np.linspace(radius, width - 1 - radius, 5)
    ys = np.linspace(radius, height - 1 - radius, 5)
    regions = np.float32([[x, y, 0, radius, -90] for y in ys for x in xs])
    patches, visible = region_patches(gray, regions, side)
    if not len(visible):
        raise ValueError("No usable grid windows in the image.")
    return projection, regions[visible], np.stack([dct_hash(patch) for patch in patches])
