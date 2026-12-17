# Build stage: install runtime dependencies only (no dev/train groups, no torch).
FROM python:3.11-slim AS build
RUN apt-get update && apt-get install -y --no-install-recommends g++ \
    && rm -rf /var/lib/apt/lists/*
COPY --from=ghcr.io/astral-sh/uv:0.12.17 /uv /bin/uv
ENV UV_LINK_MODE=copy UV_COMPILE_BYTECODE=1 UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-install-project
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-default-groups --no-editable

# Runtime stage
FROM python:3.11-slim
RUN useradd --create-home --uid 1000 app \
    && mkdir -p /models /app/logs && chown app /models /app/logs
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY configs/thresholds.yaml /app/configs/thresholds.yaml
ENV PATH=/app/.venv/bin:$PATH \
    EIDV_THRESHOLDS=/app/configs/thresholds.yaml \
    EIDV_MODEL_ROOT=/models \
    EIDV_AUDIT_LOG=/app/logs/audit.jsonl
USER app
EXPOSE 8000
# The InsightFace model pack (~280 MB, non-commercial licence) is downloaded on
# first start into /models; mount a volume there to keep it between restarts.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')"
CMD ["uvicorn", "eidverify.api:app", "--host", "0.0.0.0", "--port", "8000"]
