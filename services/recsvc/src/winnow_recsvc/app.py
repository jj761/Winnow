"""FastAPI app: ``/recommend``, ``/onboard``, ``/explain``, ``/health``, ``/metrics`` and
``/admin/reload``.

The request handlers are plain ``def`` functions, so FastAPI runs them in its thread pool (ONNX
Runtime, numpy and the Redis client are blocking). Explanations are written to Redis after the
response is sent.
"""

from __future__ import annotations

import hmac
import logging
import threading
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime, timedelta
from typing import Any, Literal

import anyio.to_thread
import faiss
import psycopg
import redis
from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Response
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest
from pydantic import BaseModel, Field

from winnow_recsvc.bundle import Bundle
from winnow_recsvc.catalog import Catalog
from winnow_recsvc.config import ServingConfig, Settings
from winnow_recsvc.db import load_articles
from winnow_recsvc.pipeline import Engine, Result

log = logging.getLogger("recsvc")

STAGE_SECONDS = Histogram(
    "recsvc_stage_seconds",
    "Latency of each /recommend stage",
    ["stage"],
    buckets=(0.0005, 0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.05, 0.1, 0.25),
)
REQUESTS = Counter("recsvc_requests_total", "Recommend requests", ["mode"])
ERRORS = Counter("recsvc_errors_total", "Recommend requests that failed", ["mode"])
CANDIDATES = Histogram(
    "recsvc_candidates", "Candidates per request", buckets=(0, 50, 100, 200, 300, 400, 500, 600)
)
INDEX_SIZE = Gauge("recsvc_index_size", "Articles in the HNSW index")
CATALOG_SIZE = Gauge("recsvc_catalog_size", "Articles held in memory")


# ---------------------------------------------------------------------- schemas
class RecommendRequest(BaseModel):
    request_id: str = Field(min_length=1, max_length=64)
    user_id: str = Field(min_length=1, max_length=64)
    n: int = Field(default=20, ge=1, le=100)
    mode: Literal["winnow", "baseline"] = "winnow"
    exclude_ids: list[int] = Field(default_factory=list, max_length=1000)
    topics: list[str] = Field(default_factory=list, max_length=50)


class ItemOut(BaseModel):
    article_id: int
    position: int
    source: str
    score: float
    p_click: float | None
    explore: bool
    explore_prob: float | None
    features: list[float | None] | None = None


class RecommendResponse(BaseModel):
    request_id: str
    model_version: str
    as_of: float
    # when the article and category counters behind the features were read (null: no features)
    counters_as_of: float | None
    pool_size: int
    n_candidates: int
    feature_names: list[str]
    items: list[ItemOut]
    timings_ms: dict[str, float]


class OnboardRequest(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    topics: list[str] = Field(min_length=1, max_length=50)


class OnboardResponse(BaseModel):
    user_id: str
    seeded: list[int]
    as_of: float  # epoch seconds the pseudo-history was stamped with


class Funnel(BaseModel):
    pool: int
    candidates: int
    ranked: int
    reranked: int
    shown: int


class Reason(BaseModel):
    article_id: int
    title: str | None
    similarity: float  # cosine of the two stories' text embeddings
    kind: Literal["read", "topic"]  # "topic": an onboarding pick, not something they read


class ExplainResponse(BaseModel):
    """How one shown article got onto its page (written by ``Engine._explain``)."""

    funnel: Funnel
    source: str
    retrieval_rank: int | None
    retrieval_cosine: float | None
    ranker_rank: int
    p_click: float
    position: int
    moved_by_rerank: int
    explore: bool
    explore_prob: float | None
    because_you_read: list[Reason]
    category: str | None


class HealthResponse(BaseModel):
    ready: bool
    model_version: str | None
    catalog: int
    index: int
    redis: bool


class ReloadRequest(BaseModel):
    version: str = Field(pattern=r"^[A-Za-z0-9_.-]+$")


# ---------------------------------------------------------------------- service
class Service:
    """Owns the live engine and its background jobs. ``engine`` is replaced as a whole on
    reload, so a request always sees one consistent model version."""

    def __init__(self, settings: Settings, cfg: ServingConfig) -> None:
        self.settings, self.cfg = settings, cfg
        self.client = redis.Redis.from_url(settings.redis_url, decode_responses=True)
        self.engine: Engine | None = None
        self.stop = threading.Event()
        self.threads: list[threading.Thread] = []
        self.reload_lock = threading.Lock()

    def build_engine(self, version: str) -> Engine:
        path = self.settings.winnow_models_dir / version
        bundle = Bundle.load(path, version, threads=self.cfg.onnx_threads)
        catalog = Catalog(dim=bundle.dim)
        since = datetime.now(UTC) - timedelta(days=self.cfg.catalog_days)
        with psycopg.connect(self.settings.database_url) as conn:
            rows = catalog.add(load_articles(conn, bundle, since=since))
        engine = Engine(bundle, catalog, self.client, self.cfg)
        engine.store.refresh_cache()
        engine.publish_meta(rows)
        engine.rebuild_index()
        engine.refresh_trending()
        warm = engine.warm_up()
        log.info(
            "model %s: %d articles, %d indexed, warm-up feeds %s ms",
            version,
            len(catalog),
            len(engine.index),
            [round(ms) for ms in warm],
        )
        return engine

    def start(self) -> None:
        self.engine = self.build_engine(self.settings.model_version)
        self._update_gauges()
        for target in (
            self._cache_loop,
            self._trending_loop,
            self._rebuild_loop,
            self._listen_new_articles,
        ):
            t = threading.Thread(target=target, daemon=True, name=target.__name__)
            t.start()
            self.threads.append(t)

    def shutdown(self) -> None:
        self.stop.set()

    def reload(self, version: str) -> Engine:
        with self.reload_lock:
            engine = self.build_engine(version)
            self.engine = engine  # atomic swap: requests in flight keep the old engine
            self._update_gauges()
            return engine

    def _update_gauges(self) -> None:
        if self.engine is not None:
            INDEX_SIZE.set(len(self.engine.index))
            CATALOG_SIZE.set(len(self.engine.catalog))

    def _cache_loop(self) -> None:
        while not self.stop.wait(self.cfg.counter_cache_seconds):
            try:
                if self.engine is not None:
                    self.engine.store.refresh_cache()
            except Exception:
                log.exception("counter cache refresh failed")

    def _trending_loop(self) -> None:
        while not self.stop.wait(self.cfg.trending_refresh_seconds):
            try:
                if self.engine is not None:
                    self.engine.refresh_trending()
            except Exception:
                log.exception("trending refresh failed")

    def _rebuild_loop(self) -> None:
        while not self.stop.wait(self.cfg.index_rebuild_hours * 3600):
            try:
                if self.engine is not None:
                    self.engine.rebuild_index()
                    self._update_gauges()
            except Exception:
                log.exception("index rebuild failed")

    def _listen_new_articles(self) -> None:
        """``articles:new`` carries article ids published by the ingest worker."""
        while not self.stop.is_set():
            try:
                pubsub = self.client.pubsub(ignore_subscribe_messages=True)
                pubsub.subscribe("articles:new")
                while not self.stop.is_set():
                    msg = pubsub.get_message(timeout=1.0)
                    if msg is None or self.engine is None:
                        continue
                    ids = [int(x) for x in str(msg["data"]).split(",") if x.strip().isdigit()]
                    if ids:
                        self.add_articles(ids)
            except Exception:
                log.exception("articles:new listener failed; retrying")
                self.stop.wait(5.0)

    def add_articles(self, ids: list[int]) -> int:
        engine = self.engine
        if engine is None:
            return 0
        with psycopg.connect(self.settings.database_url) as conn:
            batch = load_articles(conn, engine.bundle, ids=ids)
        rows = engine.add_articles(batch)
        self._update_gauges()
        return len(rows)


def _response(req_id: str, res: Result, feature_names: list[str]) -> RecommendResponse:
    return RecommendResponse(
        request_id=req_id,
        model_version=res.model_version,
        as_of=res.as_of,
        counters_as_of=res.counters_as_of,
        pool_size=res.pool_size,
        n_candidates=res.n_candidates,
        feature_names=feature_names,
        items=[ItemOut(**it.__dict__) for it in res.items],
        timings_ms=res.timings_ms,
    )


def create_app(service: Service, start: bool = True) -> FastAPI:
    from winnow_recsvc.pipeline import FEATURE_NAMES

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # CPU-bound handlers: a few in flight per process; more would only queue for the GIL.
        anyio.to_thread.current_default_thread_limiter().total_tokens = service.cfg.concurrency
        faiss.omp_set_num_threads(1)
        if start:
            service.start()
        yield
        service.shutdown()

    app = FastAPI(title="Winnow recsvc", version="1.0", lifespan=lifespan)

    def engine() -> Engine:
        if service.engine is None:
            raise HTTPException(503, "model not loaded")
        return service.engine

    def observe(stage: str, seconds: float) -> None:
        STAGE_SECONDS.labels(stage).observe(seconds)

    @app.post("/recommend", response_model=RecommendResponse)
    def recommend(req: RecommendRequest, tasks: BackgroundTasks) -> RecommendResponse:
        eng = engine()
        REQUESTS.labels(req.mode).inc()
        t0 = time.perf_counter()
        try:
            if req.mode == "baseline":
                res = eng.baseline(req.user_id, req.topics, req.n, req.exclude_ids)
            else:
                res = eng.recommend(req.user_id, req.n, req.exclude_ids, observe=observe)
        except Exception:
            ERRORS.labels(req.mode).inc()
            log.exception("recommend failed for request %s", req.request_id)
            raise
        STAGE_SECONDS.labels("total").observe(time.perf_counter() - t0)
        CANDIDATES.observe(res.n_candidates)
        if res.explain is not None:
            tasks.add_task(eng.store_explain, req.request_id, res.explain)
        return _response(req.request_id, res, FEATURE_NAMES)

    @app.post("/onboard", response_model=OnboardResponse)
    def onboard(req: OnboardRequest) -> OnboardResponse:
        now = time.time()
        seeded = engine().onboard(req.user_id, req.topics, now=now)
        return OnboardResponse(user_id=req.user_id, seeded=seeded, as_of=now)

    @app.get("/explain/{request_id}/{article_id}", response_model=ExplainResponse)
    def explain(request_id: str, article_id: int) -> ExplainResponse:
        out = engine().get_explain(request_id, article_id)
        if out is None:
            raise HTTPException(404, "no explanation for this request and article")
        return ExplainResponse.model_validate(out)

    @app.get("/health", response_model=HealthResponse)
    def health(response: Response) -> HealthResponse:
        eng = service.engine
        try:
            redis_ok = bool(service.client.ping())
        except redis.RedisError:
            redis_ok = False
        ready = eng is not None and redis_ok
        if not ready:
            response.status_code = 503
        return HealthResponse(
            ready=ready,
            model_version=eng.bundle.version if eng else None,
            catalog=len(eng.catalog) if eng else 0,
            index=len(eng.index) if eng else 0,
            redis=redis_ok,
        )

    @app.get("/metrics")
    def metrics() -> Response:
        return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)

    @app.post("/admin/reload")
    def reload(req: ReloadRequest, authorization: str = Header(default="")) -> dict[str, Any]:
        expected = f"Bearer {service.settings.admin_token}"
        if not hmac.compare_digest(authorization.encode(), expected.encode()):
            raise HTTPException(401, "admin token required")
        if not (service.settings.winnow_models_dir / req.version / "manifest.json").exists():
            raise HTTPException(404, f"no model bundle {req.version!r}")
        eng = service.reload(req.version)
        return {
            "model_version": eng.bundle.version,
            "catalog": len(eng.catalog),
            "index": len(eng.index),
        }

    return app
