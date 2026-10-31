"""Pure numpy helpers for preparing raster images that are embedded in figures."""

import numpy as np


def merge_images_horizontal(left_img: np.ndarray, right_img: np.ndarray, split: float = 0.5) -> np.ndarray:
    """Merge the left ``split`` fraction of ``left_img`` with the rest of ``right_img``.

    Both images must have the same shape.
    """
    if left_img.shape != right_img.shape:
        raise ValueError(f"Image shapes differ: {left_img.shape} vs {right_img.shape}")
    mid = int(round(left_img.shape[1] * split))
    out = right_img.copy()
    out[:, :mid] = left_img[:, :mid]
    return out


def crop_image_to_aspect(
    img: np.ndarray,
    target_aspect: float,
    x_center: float = 0.5,
    y_center: float = 0.5,
    zoom: float = 1.0,
) -> np.ndarray:
    """Crop ``img`` to width / height = ``target_aspect`` around a relative center.

    ``zoom`` <= 1 is the fraction of the image width kept (smaller zooms in). The crop window
    is clamped to stay inside the image.
    """
    h, w = img.shape[:2]
    crop_w = int(round(w * zoom))
    crop_h = int(round(crop_w / target_aspect))
    if crop_h > int(round(h * zoom)):
        crop_h = int(round(h * zoom))
        crop_w = int(round(crop_h * target_aspect))
    cx = int(round(x_center * w))
    cy = int(round(y_center * h))
    x0 = max(0, min(w - crop_w, cx - crop_w // 2))
    y0 = max(0, min(h - crop_h, cy - crop_h // 2))
    return img[y0 : y0 + crop_h, x0 : x0 + crop_w]

