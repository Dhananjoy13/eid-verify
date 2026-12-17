"""HTTP API: POST /verify with an ID photo and a selfie."""

from __future__ import annotations

import logging
import time
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool

from . import __version__
from .audit import AuditLog, new_audit_id, sha256
from .config import Settings, Thresholds
from .images import InvalidImage, decode_image
from .mad import StubMorphDetector
from .pad import StubLiveness
from .pipeline import Verifier

log = logging.getLogger("eidverify")


def build_verifier(settings: Settings) -> Verifier:
    from .match import FaceMatcher

    return Verifier(
        matcher=FaceMatcher(root=settings.model_root),
        liveness=StubLiveness(),
        morph=StubMorphDetector(),
        thresholds=Thresholds.from_yaml(settings.thresholds_path),
    )


def create_app(
    verifier: Verifier | None = None,
    audit: AuditLog | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Load models once at startup, not per request.
        app.state.verifier = verifier or build_verifier(settings)
        app.state.audit = audit or AuditLog(settings.audit_log)
        log.info("ready: models=%s", app.state.verifier.models)
        yield

    app = FastAPI(title="eid-verify", version=__version__, lifespan=lifespan)

    async def read_upload(f: UploadFile, field: str) -> bytes:
        data = await f.read(settings.max_upload_bytes + 1)
        if len(data) > settings.max_upload_bytes:
            raise HTTPException(413, f"{field}: larger than {settings.max_upload_bytes} bytes")
        return data

    @app.get("/health")
    def health() -> dict:
        v: Verifier = app.state.verifier
        return {"status": "ok", "version": __version__, "models": v.models}

    @app.post("/verify")
    async def verify(
        id_image: Annotated[UploadFile, File(description="Photo of the ID document")],
        selfie: Annotated[UploadFile, File(description="Selfie of the applicant")],
    ) -> dict:
        t0 = time.perf_counter()
        id_bytes = await read_upload(id_image, "id_image")
        selfie_bytes = await read_upload(selfie, "selfie")
        try:
            id_img = decode_image(id_bytes)
        except InvalidImage as e:
            raise HTTPException(400, f"id_image: not a readable image ({e})") from e
        try:
            selfie_img = decode_image(selfie_bytes)
        except InvalidImage as e:
            raise HTTPException(400, f"selfie: not a readable image ({e})") from e

        v: Verifier = app.state.verifier
        result = await run_in_threadpool(v.verify, id_img, selfie_img)
        latency_ms = round((time.perf_counter() - t0) * 1000, 1)

        now = datetime.now(UTC)
        audit_id = new_audit_id(now)
        response = {
            "decision": result.decision,
            "reasons": result.reasons,
            "scores": result.scores,
            "thresholds": result.thresholds,
            "models": result.models,
            "audit_id": audit_id,
        }
        app.state.audit.write(
            {
                **response,
                **result.extra,
                "timestamp": now.isoformat(),
                "version": __version__,
                "latency_ms": latency_ms,
                "input_sha256": {"id_image": sha256(id_bytes), "selfie": sha256(selfie_bytes)},
            }
        )
        return response

    return app


def __getattr__(name: str):
    # `uvicorn eidverify.api:app` builds the real app lazily, so importing this
    # module (e.g. in tests) never loads the face models.
    if name == "app":
        return create_app()
    raise AttributeError(name)


def main() -> None:
    import uvicorn

    logging.basicConfig(level=logging.INFO)
    uvicorn.run(create_app(), host="0.0.0.0", port=8000)
