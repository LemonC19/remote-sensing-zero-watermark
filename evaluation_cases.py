"""Nine processing conditions used in the integration acceptance test."""
import cv2
import numpy as np


def cases(image, site):
    # Keep the nine published processing conditions byte-for-byte reproducible.
    from zlib import crc32
    from image_transforms import render
    from io import BytesIO
    from PIL import Image
    height, width = image.shape[:2]
    rng = np.random.default_rng(crc32(site.encode()))
    x, y = round(width * rng.uniform(.06, .34)), round(height * rng.uniform(.06, .34))
    crop = x, y, round(width * .43) | 1, round(height * .37) | 1
    xx, yy, cols, rows = crop
    buffer = BytesIO()
    Image.fromarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)).save(buffer, format="PNG", compress_level=2)
    yield "reencode_png", buffer.getvalue()
    yield "native_crop_jpeg71", render(image, crop=crop, format="jpeg", quality=71)[1]
    yield "odd_half_jpeg77", render(image, crop=crop, scale=.5, format="jpeg", quality=77)[1]
    yield "whole_area_063", render(image, scale=.63)[1]
    resized = cv2.resize(image, (round(width*.74), round(height*.74)), interpolation=cv2.INTER_CUBIC)
    yield "whole_cubic_074_jpeg86", render(resized, format="jpeg", quality=86)[1]
    turned = cv2.rotate(image[yy:yy+rows, xx:xx+cols], cv2.ROTATE_90_CLOCKWISE)
    yield "native_crop_turn90_jpeg73", render(turned, format="jpeg", quality=73)[1]
    yield "whole_rotate_17", render(image, rotate=17)[1]
    yield "whole_rotate_minus23_jpeg83", render(image, rotate=-23, format="jpeg", quality=83)[1]
    yield "severe_crop_scale_rotate_jpeg", render(image, crop=crop, scale=.53, rotate=11,
                                               format="jpeg", quality=60)[1]
