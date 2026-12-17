"""Run the checks on an (ID photo, selfie) pair and make the decision."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

from .config import Thresholds
from .mad import MorphDetector
from .match import Face, cosine
from .pad import LivenessChecker

# Decisions
ACCEPT, REJECT, RETRY = "accept", "reject", "retry"

# Reason codes. RETRY reasons are capture problems the user can fix;
# REJECT reasons are failed checks.
NO_FACE_ID = "NO_FACE_ID"
NO_FACE_SELFIE = "NO_FACE_SELFIE"
MULTIPLE_FACES_SELFIE = "MULTIPLE_FACES_SELFIE"
FACE_MISMATCH = "FACE_MISMATCH"
SELFIE_LIVENESS_FAIL = "SELFIE_LIVENESS_FAIL"
ID_MORPH_SUSPECTED = "ID_MORPH_SUSPECTED"


class Detector(Protocol):
    name: str

    def detect(self, img_bgr: np.ndarray) -> list[Face]: ...


@dataclass
class Result:
    decision: str
    reasons: list[str]
    scores: dict[str, float | None]
    thresholds: dict[str, float]
    models: dict[str, str]
    extra: dict = field(default_factory=dict)


class Verifier:
    def __init__(
        self,
        matcher: Detector,
        liveness: LivenessChecker,
        morph: MorphDetector,
        thresholds: Thresholds,
    ):
        self.matcher = matcher
        self.liveness = liveness
        self.morph = morph
        self.thresholds = thresholds

    @property
    def models(self) -> dict[str, str]:
        return {
            "face_match": self.matcher.name,
            "liveness": self.liveness.name,
            "morph": self.morph.name,
        }

    def _result(self, decision, reasons, scores=None, **extra) -> Result:
        return Result(
            decision=decision,
            reasons=reasons,
            scores=scores or {"face_match": None, "liveness": None, "morph": None},
            thresholds=self.thresholds.as_dict(),
            models=self.models,
            extra=extra,
        )

    def verify(self, id_img: np.ndarray, selfie_img: np.ndarray) -> Result:
        id_faces = self.matcher.detect(id_img)
        selfie_faces = self.matcher.detect(selfie_img)

        retry = []
        if not id_faces:
            retry.append(NO_FACE_ID)
        if not selfie_faces:
            retry.append(NO_FACE_SELFIE)
        elif len(selfie_faces) > 1:
            # A second face in a selfie is a capture problem at best and a held-up
            # photo at worst. ID documents legitimately carry a second, smaller
            # "ghost" portrait, so the ID side just uses its largest face.
            retry.append(MULTIPLE_FACES_SELFIE)
        if retry:
            return self._result(
                RETRY, retry, faces={"id": len(id_faces), "selfie": len(selfie_faces)}
            )

        id_face, selfie_face = id_faces[0], selfie_faces[0]
        t = self.thresholds
        scores = {
            "face_match": cosine(id_face.embedding, selfie_face.embedding),
            "liveness": float(self.liveness.score(selfie_img, selfie_face)),
            "morph": float(self.morph.score(id_img, id_face)),
        }

        reasons = []
        if scores["face_match"] < t.face_match:
            reasons.append(FACE_MISMATCH)
        if scores["liveness"] < t.liveness:
            reasons.append(SELFIE_LIVENESS_FAIL)
        if scores["morph"] >= t.morph:
            reasons.append(ID_MORPH_SUSPECTED)

        scores = {k: round(v, 4) for k, v in scores.items()}
        return self._result(REJECT if reasons else ACCEPT, reasons, scores)
