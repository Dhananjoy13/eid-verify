"""Morphing attack detection (MAD) on the ID document photo.

Placeholder until the trained model lands (week 4). It reports a morph score of
0.0 and names itself "stub" in every response and audit record.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .match import Face


class MorphDetector(Protocol):
    name: str

    def score(self, img_bgr: np.ndarray, face: Face) -> float:
        """Probability that the ID photo is a morph, in [0, 1]."""
        ...


class StubMorphDetector:
    name = "stub"

    def score(self, img_bgr: np.ndarray, face: Face) -> float:
        return 0.0
