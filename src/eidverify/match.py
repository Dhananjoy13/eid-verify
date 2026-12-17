"""Face detection and face match with InsightFace buffalo_l (SCRFD + ArcFace R50).

The model pack is not in the repo: InsightFace downloads it on first use. Its
licence is non-commercial research only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

MODEL_PACK = "buffalo_l"


@dataclass
class Face:
    bbox: np.ndarray  # x1, y1, x2, y2 in pixels
    det_score: float
    embedding: np.ndarray  # L2-normalised, shape (512,)
    kps: np.ndarray | None = None  # 5 landmarks, shape (5, 2)

    @property
    def area(self) -> float:
        x1, y1, x2, y2 = self.bbox
        return float(max(0.0, x2 - x1) * max(0.0, y2 - y1))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def l2norm(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-12)


class FaceMatcher:
    """Wraps InsightFace. Import is lazy so tests and CI never load the models."""

    name = f"insightface-{MODEL_PACK}"

    def __init__(
        self,
        root: str = "~/.insightface",
        det_size: tuple[int, int] = (640, 640),
        det_thresh: float = 0.5,
        providers: list[str] | None = None,
    ):
        from insightface.app import FaceAnalysis

        self._app = FaceAnalysis(
            name=MODEL_PACK,
            root=root,
            allowed_modules=["detection", "recognition"],
            providers=providers or ["CPUExecutionProvider"],
        )
        self._app.prepare(ctx_id=-1, det_thresh=det_thresh, det_size=det_size)
        self._rec = self._app.models["recognition"]

    def detect(self, img_bgr: np.ndarray) -> list[Face]:
        """All faces in the image, largest first, each with an embedding."""
        faces = [
            Face(
                bbox=f.bbox.astype(np.float32),
                det_score=float(f.det_score),
                embedding=l2norm(f.embedding.astype(np.float32)),
                kps=None if f.kps is None else f.kps.astype(np.float32),
            )
            for f in self._app.get(img_bgr)
            if getattr(f, "embedding", None) is not None
        ]
        return sorted(faces, key=lambda f: f.area, reverse=True)

    def embed_aligned(self, crops_bgr: list[np.ndarray]) -> np.ndarray:
        """Embeddings for crops already aligned to the ArcFace 112x112 template."""
        return l2norm(self._rec.get_feat(crops_bgr).astype(np.float32))
