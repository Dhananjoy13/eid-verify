"""Runtime settings, read from environment variables with safe defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Thresholds:
    """Operating points. Scores are compared as: accept if score >= threshold.

    face_match: cosine similarity between ID and selfie embeddings.
    liveness:   probability the selfie is a live (bona fide) face.
    morph:      probability the ID photo is a morph; flagged if score >= morph.
    """

    face_match: float
    liveness: float = 0.5
    morph: float = 0.5

    @classmethod
    def from_yaml(cls, path: str | Path) -> Thresholds:
        with open(path) as f:
            data = yaml.safe_load(f) or {}
        return cls(**{k: float(v) for k, v in data.items() if k in cls.__dataclass_fields__})

    def as_dict(self) -> dict[str, float]:
        return {"face_match": self.face_match, "liveness": self.liveness, "morph": self.morph}


@dataclass(frozen=True)
class Settings:
    thresholds_path: Path = field(
        default_factory=lambda: Path(
            os.environ.get("EIDV_THRESHOLDS", REPO_ROOT / "configs" / "thresholds.yaml")
        )
    )
    audit_log: Path = field(
        default_factory=lambda: Path(os.environ.get("EIDV_AUDIT_LOG", "logs/audit.jsonl"))
    )
    model_root: str = field(
        default_factory=lambda: os.environ.get("EIDV_MODEL_ROOT", "~/.insightface")
    )
    max_upload_bytes: int = field(
        default_factory=lambda: int(os.environ.get("EIDV_MAX_UPLOAD_BYTES", 10 * 1024 * 1024))
    )
