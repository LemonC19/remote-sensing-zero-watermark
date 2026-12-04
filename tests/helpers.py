"""Image fixtures for service and matching tests."""
import cv2


def render(image, crop=None, scale=1.0, rotate=0.0, format="png", quality=90):
    if crop:
        x, y, width, height = crop
        image = image[y:y+height, x:x+width]
    if scale != 1:
        height, width = image.shape[:2]
        image = cv2.resize(image, (round(width*scale), round(height*scale)), interpolation=cv2.INTER_AREA)
    if rotate:
        height, width = image.shape[:2]
        matrix = cv2.getRotationMatrix2D(((width-1)/2, (height-1)/2), rotate, 1.0)
        image = cv2.warpAffine(image, matrix, (width, height), borderMode=cv2.BORDER_CONSTANT)
    extension = ".jpg" if format == "jpeg" else ".png"
    options = [cv2.IMWRITE_JPEG_QUALITY, quality] if format == "jpeg" else []
    success, data = cv2.imencode(extension, image, options)
    if not success:
        raise ValueError("Could not encode test image.")
    return extension, data.tobytes()
