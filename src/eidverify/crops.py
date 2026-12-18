"""Face crops for the liveness (PAD) model.

One function, used by both the training data scripts and the live API, so the
model sees the same framing in training as in deployment.

PAD needs context around the face: the edge of a printed photo, a phone bezel,
screen moire and glare often sit outside a tight face box. So the crop is a
square of `scale` x the larger box side, centred on the box. Areas outside the
image are filled with black rather than replicated, so padding never invents
texture the model could learn from.
"""

from __future__ import annotations

import cv2
import numpy as np

PAD_CROP_SCALE = 2.0
PAD_CROP_SIZE = 320


def square_crop(
    img: np.ndarray,
    bbox: np.ndarray,
    scale: float = PAD_CROP_SCALE,
    size: int = PAD_CROP_SIZE,
) -> np.ndarray:
    x1, y1, x2, y2 = (float(v) for v in bbox[:4])
    cx, cy = (x1 + x2) / 2, (y1 + y2) / 2
    half = max(x2 - x1, y2 - y1) * scale / 2
    # Affine map from the square [cx-half, cx+half]^2 to [0, size]^2.
    s = size / (2 * half)
    m = np.array([[s, 0, -(cx - half) * s], [0, s, -(cy - half) * s]], dtype=np.float32)
    interp = cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR
    return cv2.warpAffine(
        img, m, (size, size), flags=interp, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
