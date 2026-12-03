"""Reproducible image transformations shared by export and evaluation."""
import math
import cv2


def render(image, crop=None, scale=1.0, rotate=0.0, format="png", quality=None):
    operations = []
    if crop is not None:
        x, y, width, height = crop
        if min(x, y) < 0 or min(width, height) <= 0 or (
                x + width > image.shape[1] or y + height > image.shape[0]):
            raise ValueError("The crop must fit inside the source image.")
        image = image[y:y+height, x:x+width]
        operations.append(dict(type="crop", x=x, y=y, width=width, height=height))
    if not math.isfinite(scale) or scale <= 0:
        raise ValueError("Scale must be finite and positive.")
    if scale != 1:
        width, height = round(image.shape[1] * scale), round(image.shape[0] * scale)
        if min(width, height) < 1:
            raise ValueError("The scaled image must contain at least one pixel in each dimension.")
        interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
        image = cv2.resize(image, (width, height), interpolation=interpolation)
        operations.append(dict(type="resize", width=width, height=height,
                               kernel="area" if scale < 1 else "bicubic"))
    if not math.isfinite(rotate):
        raise ValueError("Rotation must be finite.")
    if rotate:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), rotate, 1.0)
        image = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT)
        operations.append(dict(type="rotate", degrees=rotate, canvas="same", border="black"))
    if format == "jpeg":
        quality = 90 if quality is None else quality
        if not 1 <= quality <= 100:
            raise ValueError("JPEG quality must be from 1 through 100.")
        extension, options = ".jpg", [cv2.IMWRITE_JPEG_QUALITY, quality]
        operations.append(dict(type="encode", format=format, quality=quality))
    elif format == "png" and quality is None:
        extension, options = ".png", []
        operations.append(dict(type="encode", format=format))
    else:
        raise ValueError("Use PNG or JPEG. JPEG quality applies to JPEG output.")
    success, output = cv2.imencode(extension, image, options)
    if not success:
        raise ValueError("The derivative could not be encoded.")
    return extension, output.tobytes(), operations
