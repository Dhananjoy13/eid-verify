"""Test doubles. No model weights and no real face images are needed.

Synthetic solid-colour images stand in for photos. The fake matcher reads the
colour to decide what it "sees":
  black          -> no face
  red == 255     -> two faces
  otherwise      -> one face whose identity is the blue channel value
"""

from __future__ import annotations

import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from eidverify.api import create_app
from eidverify.audit import AuditLog
from eidverify.config import Thresholds
from eidverify.mad import StubMorphDetector
from eidverify.match import Face
from eidverify.pad import StubLiveness
from eidverify.pipeline import Verifier


def png(bgr: tuple[int, int, int], size: int = 64) -> bytes:
    b, g, r = bgr
    arr = np.zeros((size, size, 3), dtype=np.uint8)
    arr[:] = (r, g, b)  # PIL is RGB
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def _face(identity: int, size: float) -> Face:
    emb = np.zeros(512, dtype=np.float32)
    emb[identity % 512] = 1.0
    return Face(bbox=np.array([0, 0, size, size], np.float32), det_score=0.9, embedding=emb)


class FakeMatcher:
    name = "fake"

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        b, g, r = (int(v) for v in img_bgr[0, 0])
        if (b, g, r) == (0, 0, 0):
            return []
        if r == 255:
            return [_face(b, 40), _face(b + 1, 20)]
        return [_face(b, 40)]


class FixedScore:
    def __init__(self, name: str, value: float):
        self.name, self.value = name, value

    def score(self, img_bgr, face) -> float:
        return self.value


@pytest.fixture
def make_client(tmp_path):
    def _make(liveness=None, morph=None):
        verifier = Verifier(
            matcher=FakeMatcher(),
            liveness=liveness or StubLiveness(),
            morph=morph or StubMorphDetector(),
            thresholds=Thresholds(face_match=0.3, liveness=0.5, morph=0.5),
        )
        audit = AuditLog(tmp_path / "audit.jsonl")
        app = create_app(verifier=verifier, audit=audit)
        return TestClient(app), audit.path

    return _make


@pytest.fixture
def client(make_client):
    with make_client()[0] as c:
        yield c
