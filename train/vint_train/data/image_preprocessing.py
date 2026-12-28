"""Versioned RGB preprocessing shared by simulation data and model metadata."""

from functools import lru_cache

import numpy as np
from PIL import Image


FISHEYE_LETTERBOX = "fisheye_letterbox_v1"


def validate_image_preprocessing(mode):
    """An omitted field keeps the original 4:3 crop and resize."""
    if mode is not None and mode != FISHEYE_LETTERBOX:
        raise ValueError(f"Unsupported image_preprocessing: {mode!r}")
    return mode


@lru_cache(maxsize=4)
def _fisheye_mask(width, height):
    # Same pixel-center convention and 180° circle as valid_mask.png. Rebuild
    # from geometry so live RGB and JPEG files share exactly the same mask.
    y, x = np.ogrid[:height, :width]
    valid = (2 * x + 1 - width)**2 + (2 * y + 1 - height)**2 <= width**2
    return Image.fromarray(valid.astype(np.uint8) * 255)


def fisheye_letterbox(image, size):
    """Mask invalid rays and center the full 180° × 135° raster on black."""
    width, height = image.size
    if width * 3 != height * 4:
        raise ValueError(f"{FISHEYE_LETTERBOX} expects a 4:3 fisheye, got {image.size}")
    source = Image.new("RGB", image.size)
    source.paste(image, mask=_fisheye_mask(width, height))
    out_w, out_h = size
    scale = min(out_w / width, out_h / height)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    resized = source.resize((w, h), resample=Image.BICUBIC)
    output = Image.new("RGB", (out_w, out_h))
    output.paste(resized, ((out_w - w) // 2, (out_h - h) // 2))
    return output
