"""Liveness / presentation attack detection (PAD) on the selfie.

Placeholder until the trained model lands (weeks 2-3). It reports a score of 1.0
("live") and names itself "stub" in every response and audit record, so nobody
can mistake a stubbed decision for a real one.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from .match import Face


class LivenessChecker(Protocol):
    name: str

    def score(self, img_bgr: np.ndarray, face: Face) -> float:
        """Probability that the face is a live person (bona fide), in [0, 1]."""
        ...


class StubLiveness:
    name = "stub"

    def score(self, img_bgr: np.ndarray, face: Face) -> float:
        return 1.0
