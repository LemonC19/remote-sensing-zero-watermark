"""Verify supported unsigned image derivatives against archived original pixels."""
from functools import lru_cache
import hashlib
from io import BytesIO
import os
import re
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError


def decode(data):
    pixels = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if pixels is None or pixels.dtype != np.uint8 or (pixels.ndim == 3 and pixels.shape[2] != 3):
        raise ValueError("Expected an 8-bit grayscale or RGB image.")
    return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR) if pixels.ndim == 2 else pixels


def tables(data):
    with Image.open(BytesIO(data)) as image:
        return tuple((k, tuple(v)) for k, v in sorted(image.quantization.items()))


@lru_cache(maxsize=1)
def standard_tables():
    blank = np.zeros((8,8,3), np.uint8)
    return {tables(cv2.imencode(".jpg", blank, [cv2.IMWRITE_JPEG_QUALITY, q])[1].tobytes()): q
            for q in range(1, 101)}


def quality_candidates(data):
    if not data.startswith(b"\xff\xd8"):
        return (None,)
    try:
        quality = standard_tables().get(tables(data))
    except (UnidentifiedImageError, OSError, AttributeError):
        quality = None
    return (quality,) if quality is not None else (40,50,60,70,80,90,95)


def phase_bank(image):
    height, width = image.shape[:2]
    variants = []
    for y in (0,1):
        for x in (0,1):
            rows, cols = (height-y)//2, (width-x)//2
            if min(rows, cols):
                exact = cv2.resize(image[y:y+2*rows,x:x+2*cols], (cols,rows),
                                   interpolation=cv2.INTER_AREA)
                variants.append((exact, cv2.cvtColor(exact, cv2.COLOR_BGR2GRAY), x, y))
    return variants, coarse_preview(image)


def coarse_preview(image):
    height, width = image.shape[:2]
    cropped = image[:height//2*2, :width//2*2]
    if not cropped.size:
        cropped = image
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    half = cv2.resize(gray, (max(1,width//2), max(1,height//2)), interpolation=cv2.INTER_AREA)
    return cv2.resize(half, (max(1,round(half.shape[1]/2)),max(1,round(half.shape[0]/2))),
                      interpolation=cv2.INTER_AREA)


def peak(needle, image):
    height, width = needle.shape
    if min(height,width)<4 or height>image.shape[0] or width>image.shape[1]:
        return None
    scores = cv2.matchTemplate(image, needle, cv2.TM_CCOEFF_NORMED)
    _, maximum, _, xy = cv2.minMaxLoc(scores)
    return float(maximum), xy


def error(patch, target, qualities):
    best = float("inf")
    for quality in qualities:
        if quality is None:
            prediction = patch
        else:
            ok, data = cv2.imencode(".jpg", patch, [cv2.IMWRITE_JPEG_QUALITY,quality])
            if not ok:
                continue
            prediction = cv2.imdecode(data, cv2.IMREAD_COLOR)
        value = float(np.abs(target - prediction).mean())
        best = min(best, value)
    return best


def near_odd_windows(original, query, locations):
    height, width = query.shape[:2]
    raw_height, raw_width = original.shape[:2]
    widths = [w for w in (2*width-1, 2*width, 2*width+1) if round(w/2) == width]
    heights = [h for h in (2*height-1, 2*height, 2*height+1) if round(h/2) == height]
    if min(height,width) < 12 or len(widths)*len(heights) == 1:
        return []
    proposals = set()
    for similarity, x, y in sorted(locations, reverse=True)[:3]:
        if similarity < .60:
            continue
        for w in widths:
            for h in heights:
                if w == 2*width and h == 2*height:
                    continue
                for yy in range(max(0,y-2), min(y+2,raw_height-h)+1):
                    for xx in range(max(0,x-2), min(x+2,raw_width-w)+1):
                        proposals.add((xx,yy,w,h))
    if not proposals:
        return []

    # Rank nearby native-pixel crops using inexpensive block means, then replay
    # the best few at the actual query dimensions and codec.
    recipes = np.asarray(sorted(proposals))
    breaks = np.linspace(0, 1, 13)
    x = recipes[:, 0, None] + np.rint(recipes[:, 2, None] * breaks).astype(int)
    y = recipes[:, 1, None] + np.rint(recipes[:, 3, None] * breaks).astype(int)
    integral = cv2.integral(original, sdepth=cv2.CV_64F)
    sums = (integral[y[:,1:,None],x[:,None,1:]] - integral[y[:,:-1,None],x[:,None,1:]]
            - integral[y[:,1:,None],x[:,None,:-1]] + integral[y[:,:-1,None],x[:,None,:-1]])
    sizes = np.diff(y,axis=1)[:,:,None] * np.diff(x,axis=1)[:,None,:]
    target = cv2.resize(query.astype(np.float32), (12,12), interpolation=cv2.INTER_AREA)
    delta = sums / sizes[..., None] - target
    absolute = np.abs(delta).mean(axis=(1, 2, 3))
    first = np.argsort(absolute, kind="stable")[:12]
    if np.std(target) >= 8:
        return recipes[first]
    # On dark imagery, rounding and compression can shift the channel means
    # more than a one-pixel crop change. Also rank after removing that shift.
    centered = delta - delta.mean(axis=(1, 2), keepdims=True)
    relative = np.argsort(np.abs(centered).mean(axis=(1, 2, 3)), kind="stable")[:36]
    return recipes[list(dict.fromkeys([*first, *relative]))]


def residual(phases, query, gray, qualities, original=None):
    height, width = gray.shape
    target = query.astype(np.int16)
    best = float("inf")
    if original is not None and (height,width) == tuple(round(n/2) for n in original.shape[:2]):
        resized = cv2.resize(original, (width,height), interpolation=cv2.INTER_AREA)
        best = error(resized, target, qualities)
        if best == 0:
            return best
    locations = []
    for rgb, luminance, phase_x, phase_y in phases:
        result = peak(gray, luminance)
        if result is None:
            continue
        similarity, (x,y) = result
        locations.append((similarity, 2*x+phase_x, 2*y+phase_y))
        best = min(best, error(rgb[y:y+height,x:x+width], target, qualities))
        if best == 0:
            return best
    if original is not None:
        for x,y,w,h in near_odd_windows(original, query, locations):
            patch = cv2.resize(original[y:y+h,x:x+w], (width,height), interpolation=cv2.INTER_AREA)
            best = min(best, error(patch, target, qualities))
            if best == 0:
                return best
    return None if np.isinf(best) else best


def turns(image, count):
    rotations = (None, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_180, cv2.ROTATE_90_COUNTERCLOCKWISE)
    return cv2.rotate(image, rotations[count % 4]) if count % 4 else image


def same_aspect(source_shape, target_shape):
    rows, cols = source_shape[:2]
    height, width = target_shape[:2]
    # Each target edge can differ by half a pixel due to rounding.
    return abs(cols * height - rows * width) <= (rows + cols) / 2


def resize_kernels(source, target_shape):
    height, width = target_shape[:2]
    if source.shape[:2] == (height, width):
        yield None, source
        return
    for label, kernel in (("area", cv2.INTER_AREA), ("bilinear", cv2.INTER_LINEAR),
                          ("bicubic", cv2.INTER_CUBIC), ("nearest", cv2.INTER_NEAREST),
                          ("lanczos4", cv2.INTER_LANCZOS4)):
        yield label, cv2.resize(source, (width, height), interpolation=kernel)


COARSE_ANGLES = tuple(range(-45, 46, 5))


def centered_rotation(image, angle):
    height, width = image.shape[:2]
    center = (width - 1) / 2, (height - 1) / 2
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    return cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT)


def black_canvas(gray):
    corners = (gray[0, 0], gray[0, -1], gray[-1, 0], gray[-1, -1])
    return min(gray.shape) >= 48 and sum(pixel <= 12 for pixel in corners) >= 3


def rotation_guesses(reference, gray):
    factor = min(1, 64 / max(gray.shape))
    base = compact(reference.astype(np.float32), factor)
    query = compact(gray.astype(np.float32), factor)

    def distance(angle):
        return float(np.abs(centered_rotation(base, angle) - query).mean())

    coarse = sorted(COARSE_ANGLES, key=distance)[:2]
    nearby = {angle for a in coarse for angle in range(max(-45, a-4), min(45, a+4)+1)
              if angle != 0}
    return sorted(nearby, key=distance)[:5]


def retrieval_rotation_views(gray):
    if not black_canvas(gray):
        return None
    tiny = compact(gray.astype(np.float32), min(1, 40 / max(gray.shape)))
    height, width = tiny.shape
    yy, xx = height // 6, width // 6
    center = np.s_[yy:height-yy, xx:width-xx]
    stack = np.stack([centered_rotation(tiny, -angle)[center] for angle in COARSE_ANGLES])
    return tiny.shape, center, stack, max(2 * float(tiny.std()), .1)


def rotation_rank(preview, views):
    shape, center, stack, spread = views
    if not same_aspect(preview.shape, shape):
        return -1.0
    tiny = cv2.resize(preview.astype(np.float32), shape[::-1], interpolation=cv2.INTER_AREA)
    delta = np.abs(stack - tiny[center])
    return 1 - float(delta.mean(axis=(1, 2)).min()) / spread


def exact_recipe(original, query, gray, qualities, rotate=False):
    target = query.astype(np.int16)
    luminance = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    for turn in range(4):
        upright = turns(gray, -turn)
        match = peak(upright, luminance)
        if match is None or match[0] < .70:
            continue
        x, y = match[1]
        rows, cols = upright.shape
        crop = original[y:y+rows, x:x+cols]
        if error(turns(crop, turn), target, qualities) == 0:
            return dict(operation="native_window", bbox=[x, y, cols, rows],
                        clockwise_degrees=90 * turn)
    for turn in range(4):
        oriented = turns(original, turn)
        if not same_aspect(oriented.shape, query.shape) or oriented.shape == query.shape:
            continue
        for kernel, resized in resize_kernels(oriented, query.shape):
            if error(resized, target, qualities) == 0:
                return dict(operation="whole_frame_resize", kernel=kernel,
                            clockwise_degrees=turn * 90)
    # Preserve the four-phase method for decimated patches, including odd borders.
    phases, _ = phase_bank(original)
    if residual(phases, query, gray, qualities, original) == 0:
        return dict(operation="half_size_area_resampling")
    if rotate and original.shape == query.shape:
        for angle in rotation_guesses(luminance, gray):
            if error(centered_rotation(original, angle), target, qualities) == 0:
                return dict(operation="centered_rotation", counterclockwise_degrees=angle)
    return None


def compact(gray, fraction):
    height, width = gray.shape
    return cv2.resize(gray, (max(1, round(width * fraction)), max(1, round(height * fraction))),
                      interpolation=cv2.INTER_AREA)


def extended_rank(preview, native_views, upright_views):
    best = -1.0
    for native, upright in zip(native_views, upright_views):
        local = peak(native, preview)
        if local is not None:
            best = max(best, local[0])
        if min(preview.shape) >= 4 and same_aspect(preview.shape, upright.shape):
            whole = cv2.resize(upright, preview.shape[::-1], interpolation=cv2.INTER_AREA)
            if whole.std() and preview.std():
                best = max(best, float(peak(whole, preview)[0]))
    return best


def entry(root, digest):
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("The registration has an invalid SHA-256 digest.")
    return root / digest


def store_original(root, digest, data, image):
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError("Archive source bytes differ from the registered digest.")
    destination = entry(root, digest)
    if destination.exists():
        existing = destination / "original.bin"
        if hashlib.sha256(existing.read_bytes()).hexdigest() != digest:
            raise ValueError("The existing archive entry failed integrity verification.")
        return "already_archived"
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".archive-", dir=root) as staging:
        path = Path(staging)
        (path/"original.bin").write_bytes(data)
        ok, preview = cv2.imencode(".png", coarse_preview(image))
        if not ok:
            raise ValueError("Unable to encode the archive preview.")
        (path/"preview.png").write_bytes(preview.tobytes())
        try:
            os.rename(path,destination)
        except OSError:
            # Concurrent registration of the same original can publish first.
            if not destination.is_dir():
                raise
            if hashlib.sha256((destination/"original.bin").read_bytes()).hexdigest()!=digest:
                raise
            return "already_archived"
    return "archived"


def exact_replays(root, records, query, query_bytes, semantic):
    gray = cv2.cvtColor(query, cv2.COLOR_BGR2GRAY)
    rotation_views = retrieval_rotation_views(gray)
    upright = [turns(gray, k) for k in range(4)]
    native = [compact(view, .25) for view in upright]
    coarse, extended, rotation = [], [], []
    present = set()
    small = compact(gray, .5)
    for i, record in enumerate(records):
        directory = entry(root, record.file_sha256)
        try:
            preview = cv2.imdecode(np.frombuffer((directory / "preview.png").read_bytes(), np.uint8),
                                   cv2.IMREAD_GRAYSCALE)
        except OSError:
            continue
        if preview is None:
            continue
        present.add(i)
        result = peak(small, preview)
        if result is not None:
            coarse.append((result[0], i))
        extended.append((extended_rank(preview, native, upright), i))
        if rotation_views is not None:
            rotation.append((rotation_rank(preview, rotation_views), i))
    semantic = [int(i) for i in semantic if i in present][:5]
    ranking = (sorted(bank, reverse=True)[:5] for bank in (coarse, extended, rotation))
    shortlist = list(dict.fromkeys([*semantic, *(i for bank in ranking for score, i in bank
                                                 if score > -1)]))
    rotate = rotation_views is not None
    qualities = quality_candidates(query_bytes)
    recipes, damaged = {}, 0
    for i in shortlist:
        digest = records[i].file_sha256
        if digest in recipes:
            continue
        try:
            data = (entry(root, digest) / "original.bin").read_bytes()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Archive digest mismatch.")
            original = decode(data)
        except (OSError, ValueError):
            damaged += 1
            continue
        recipe = exact_recipe(original, query, gray, qualities, rotate)
        if recipe is not None:
            recipes[digest] = recipe
    # The same archived file can be registered under multiple ID/version aliases.
    indices = [i for i, record in enumerate(records) if record.file_sha256 in recipes]
    details = dict(hypothesis="supported_archive_recipes", indexed_originals=len(present),
                   shortlisted=len(shortlist), failed_archive_integrity=damaged,
                   exact_replay=bool(indices), replay_recipes=recipes)
    return indices, details
