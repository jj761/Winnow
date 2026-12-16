# Featurizer worker. Build from the repo root: docker build -f services/featurizer/Dockerfile .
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
RUN uv sync --frozen --no-dev --package winnow-featurizer --no-install-workspace
COPY packages/py/winnow_core packages/py/winnow_core
COPY services/featurizer services/featurizer
RUN uv sync --frozen --no-dev --package winnow-featurizer --no-editable

FROM python:3.12-slim-bookworm
RUN useradd --create-home --uid 10001 app
WORKDIR /app
COPY --from=build /app/.venv /app/.venv
ENV PATH="/app/.venv/bin:$PATH" PYTHONUNBUFFERED=1
USER app
EXPOSE 8001
CMD ["featurizer"]
