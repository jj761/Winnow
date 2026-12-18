# Feed ingestion worker. Build from the repo root: docker build -f services/ingest/Dockerfile .
FROM python:3.12-slim-bookworm AS build
COPY --from=ghcr.io/astral-sh/uv:0.10.8 /uv /bin/uv
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PYTHON_DOWNLOADS=never
WORKDIR /app
COPY pyproject.toml uv.lock ./
COPY packages/py/winnow_core/pyproject.toml packages/py/winnow_core/
COPY services/recsvc/pyproject.toml services/recsvc/
COPY services/featurizer/pyproject.toml services/featurizer/
COPY services/ingest/pyproject.toml services/ingest/
COPY ml/pyproject.toml ml/
RUN uv sync --frozen --no-dev --package winnow-ingest --no-install-workspace
COPY packages/py/winnow_core packages/py/winnow_core
COPY services/recsvc services/recsvc
COPY services/ingest services/ingest
RUN uv sync --frozen --no-dev --package winnow-ingest --no-editable
# Bake the pinned text encoder into the image, so the worker never downloads weights at run time
# and every container embeds with the same files.
COPY config/text_encoder.yaml config/text_encoder.yaml
ENV HF_HOME=/app/hf
RUN .venv/bin/python -c "import yaml; from sentence_transformers import SentenceTransformer; \
c = yaml.safe_load(open('config/text_encoder.yaml')); m = c['candidates'][c['default']]; \
SentenceTransformer(m['name'], revision=m['revision'], device='cpu')"

FROM python:3.12-slim-bookworm
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
COPY --from=build /app/hf /app/hf
COPY config /app/config
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1 HF_HOME=/app/hf HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=2 WINNOW_MODELS_DIR=/app/models \
    FEEDS_CONFIG=/app/config/feeds.yaml
USER app
EXPOSE 8002
CMD ["ingest"]
