"""Entry point: ``recsvc`` (or ``python -m winnow_recsvc.main``).

Each worker process runs single-threaded numerical libraries: the service scales by processes
(``RECSVC_WORKERS``), and per-library thread pools in every process would only fight over the
same cores. The variables must be set before numpy is imported.
"""

from __future__ import annotations

import os

for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import dataclasses  # noqa: E402
import logging  # noqa: E402

import uvicorn  # noqa: E402
from fastapi import FastAPI  # noqa: E402

from winnow_recsvc.app import Service, create_app  # noqa: E402
from winnow_recsvc.config import ServingConfig, Settings  # noqa: E402


def build() -> FastAPI:
    """App factory (one per worker process; each loads its own model and catalog)."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    settings = Settings()  # pyright: ignore[reportCallIssue]  # values come from the environment
    cfg = ServingConfig.load(settings.serving_config, settings.rerank_config)
    if settings.feature_log_rate is not None:
        cfg = dataclasses.replace(cfg, feature_log_rate=settings.feature_log_rate)
    return create_app(Service(settings, cfg))


def run() -> None:
    """``RECSVC_WORKERS`` processes (default 1). Request handlers hold the GIL while they
    parse Redis replies and run numpy glue, so throughput scales with processes, not threads.

    The supervisor kills a worker that does not answer its ping in time. uvicorn's default of
    5 s is shorter than a worker's start (imports, catalog and index build, warm-up feeds) when
    all workers start at once on shared cores, which made them restart in a loop; the ping
    thread can wait on the GIL behind that work. ``RECSVC_WORKER_TIMEOUT`` (default 60 s)."""
    uvicorn.run(
        "winnow_recsvc.main:build",
        factory=True,
        host=os.environ.get("RECSVC_HOST", "127.0.0.1"),
        port=int(os.environ.get("RECSVC_PORT", "8000")),
        workers=int(os.environ.get("RECSVC_WORKERS", "1")),
        timeout_worker_healthcheck=int(os.environ.get("RECSVC_WORKER_TIMEOUT", "60")),
        log_level="info",
        access_log=False,
    )


if __name__ == "__main__":
    run()
