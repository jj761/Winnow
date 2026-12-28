"""Environment settings (validated at startup) and the serving config file."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


def repo_root() -> Path:
    here = Path(__file__).resolve()
    for p in here.parents:
        if (p / "config" / "serving.yaml").exists():
            return p
    return Path.cwd()


class Settings(BaseSettings):
    """Read from the environment (and ``.env``); a missing or malformed value fails startup
    with pydantic's message naming the variable."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    database_url: str = Field(description="Postgres with the API's migrated schema")
    redis_url: str = Field(description="Redis holding feature state")
    model_version: str = "v1"
    winnow_models_dir: Path = Path("models")
    admin_token: str = Field(min_length=8)
    serving_config: Path = Field(default_factory=lambda: repo_root() / "config" / "serving.yaml")
    rerank_config: Path = Field(default_factory=lambda: repo_root() / "config" / "rerank.yaml")
    feature_log_rate: float | None = Field(
        default=None, ge=0.0, le=1.0, description="overrides serving.yaml (tests log everything)"
    )


@dataclass(frozen=True)
class ServingConfig:
    ann: int = 400
    fresh: int = 50
    trending: int = 50
    topic: int = 20
    topics_max: int = 6
    active_hours: float = 72.0
    catalog_days: float = 30.0
    hnsw_m: int = 32
    ef_construction: int = 200
    ef_search: int = 600
    explore: bool = True
    feature_log_rate: float = 0.05
    trending_refresh_seconds: float = 60.0
    counter_cache_seconds: float = 5.0
    index_rebuild_hours: float = 6.0
    onnx_threads: int = 1
    concurrency: int = 2
    explain_ttl_hours: float = 24.0
    rerank_top: int = 50
    cap: int = 3
    block: int = 10
    dup_threshold: float = 0.92
    lam: float = 0.6

    @classmethod
    def load(cls, serving: Path, rerank: Path) -> ServingConfig:
        s: dict[str, Any] = yaml.safe_load(serving.read_text(encoding="utf-8"))
        r: dict[str, Any] = yaml.safe_load(rerank.read_text(encoding="utf-8"))
        cand: dict[str, Any] = s.get("candidates", {})
        hnsw: dict[str, Any] = s.get("hnsw", {})
        lam = float(r["lambda"]["mind-large"][s.get("rerank_ranker", "O")])
        return cls(
            ann=int(cand.get("ann", 400)),
            fresh=int(cand.get("fresh", 50)),
            trending=int(cand.get("trending", 50)),
            topic=int(cand.get("topic", 20)),
            topics_max=int(cand.get("topics_max", 6)),
            active_hours=float(s.get("active_hours", 72)),
            catalog_days=float(s.get("catalog_days", 30)),
            hnsw_m=int(hnsw.get("m", 32)),
            ef_construction=int(hnsw.get("ef_construction", 200)),
            ef_search=int(hnsw.get("ef_search", 600)),
            explore=bool(s.get("explore", True)),
            feature_log_rate=float(s.get("feature_log_rate", 0.05)),
            trending_refresh_seconds=float(s.get("trending_refresh_seconds", 60)),
            counter_cache_seconds=float(s.get("counter_cache_seconds", 5)),
            index_rebuild_hours=float(s.get("index_rebuild_hours", 6)),
            onnx_threads=int(s.get("onnx_threads", 1)),
            concurrency=int(s.get("concurrency", 2)),
            explain_ttl_hours=float(s.get("explain_ttl_hours", 24)),
            rerank_top=int(r.get("top", 50)),
            cap=int(r.get("cap", 3)),
            block=int(r.get("block", 10)),
            dup_threshold=float(r.get("dup_threshold", 0.92)),
            lam=lam,
        )
