# Model server. Build from the repo root: docker build -f services/recsvc/Dockerfile .
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.10.8 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
# Workspace manifests first, so dependency layers are cached across source edits.
COPY pyproject.toml uv.lock ./
COPY packages/py/winnow_core/pyproject.toml packages/py/winnow_core/
COPY services/recsvc/pyproject.toml services/recsvc/
COPY services/featurizer/pyproject.toml services/featurizer/
COPY services/ingest/pyproject.toml services/ingest/
COPY ml/pyproject.toml ml/
RUN uv sync --frozen --no-dev --package winnow-recsvc --no-install-workspace
COPY packages/py/winnow_core packages/py/winnow_core
COPY services/recsvc services/recsvc
RUN uv sync --frozen --no-dev --package winnow-recsvc --no-editable

FROM python:3.12-slim-bookworm
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY config /app/config
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 RECSVC_HOST=0.0.0.0 RECSVC_PORT=8000 \
    OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    WINNOW_MODELS_DIR=/app/models SERVING_CONFIG=/app/config/serving.yaml \
    RERANK_CONFIG=/app/config/rerank.yaml
USER app
EXPOSE 8000
HEALTHCHECK --interval=10s --timeout=3s --start-period=60s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health').status == 200 else 1)"
CMD ["recsvc"]
