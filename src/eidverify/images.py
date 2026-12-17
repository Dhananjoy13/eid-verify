"""Decode uploaded image bytes into BGR arrays (OpenCV/InsightFace convention)."""

from __future__ import annotations

import io

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

# Refuse decompression bombs: a 10 MB JPEG can claim billions of pixels.
MAX_PIXELS = 40_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


class InvalidImage(ValueError):
    """The upload is not a decodable image."""


def decode_image(data: bytes) -> np.ndarray:
    """Return an HxWx3 uint8 BGR array.

    Applies the EXIF orientation tag first: phone photos are often stored sideways
    with a rotation flag, and the face detector does not handle rotated faces.
    """
    if not data:
        raise InvalidImage("empty file")
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            rgb = np.asarray(im.convert("RGB"))
    except UnidentifiedImageError as e:
        raise InvalidImage("unknown or corrupt image format") from e
    except Image.DecompressionBombError as e:
        raise InvalidImage(f"more than {MAX_PIXELS} pixels") from e
    except OSError as e:
        raise InvalidImage("truncated or corrupt image") from e
    return np.ascontiguousarray(rgb[:, :, ::-1])
