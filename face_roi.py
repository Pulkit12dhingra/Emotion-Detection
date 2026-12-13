"""Small, side-effect-free helpers for face region extraction."""


def extract_face_roi(gray_image, x, y, width, height):
    """Return the detected face crop, or None for an invalid/empty box.

    Image coordinates are row/column: height controls rows and width controls
    columns. Partially out-of-frame boxes are clipped to the image bounds.
    """
    if gray_image is None or getattr(gray_image, "ndim", 0) < 2:
        return None
    image_height, image_width = gray_image.shape[:2]
    if width <= 0 or height <= 0 or x < 0 or y < 0:
        return None
    x_end = min(x + width, image_width)
    y_end = min(y + height, image_height)
    if x >= image_width or y >= image_height or x_end <= x or y_end <= y:
        return None
    roi = gray_image[y:y_end, x:x_end]
    return roi if roi.size else None
