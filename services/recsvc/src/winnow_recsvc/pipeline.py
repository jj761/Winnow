"""The ``/recommend`` pipeline and the baseline ranking.

Winnow mode, per request (stage names are the timing keys):

1. ``state``: user state, the seen and hidden sets (Redis).
2. ``user_tower``: the retrieval user vector from the newest history items.
3. ``candidates``: HNSW top ``ann`` + for each of the reader's ``topics_max`` main history
   topics, its best ``topic`` articles by the same retrieval score + the ``fresh`` newest + the
   ``trending`` list, minus articles that are inactive, already in the history, seen in 24 h,
   hidden or excluded. One user vector favours the reader's biggest topic; the per-topic
   quota keeps a smaller chosen topic in the pool.
4. ``features``: the shared as-of feature code, then the ranker's standardization.
5. ``ranker``: one ONNX batch, calibrated to P(click).
6. ``rerank``: the top ``rerank_top`` by score go through dedupe + MMR with the category cap,
   with the best few of each category below them as a reserve that keeps the cap when the top
   is all one topic. Then exploration fills positions 4 and 9 of each block of 10 with fresh
   articles, at most one per category (Thompson sampling; the selection probability is
   returned for off-policy use), and the cap is checked again.

Baseline mode ranks active articles by ``0.6 * 24 h CTR percentile + 0.4 * freshness`` (70% from
the user's topics, which take turns, and 30% from everything), then the same dedupe and category
cap, with the same kind of reserve below the first 60.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import redis
from numpy.typing import NDArray

from winnow_core.features.compute import beta_ctr, impression_features, seed_user
from winnow_core.features.model_inputs import dense_block
from winnow_core.features.spec import (
    A_CLICK,
    A_VIEW,
    C_CLICK,
    C_VIEW,
    DEFAULT_CTR,
    KAPPA_ARTICLE,
    KAPPA_CATEGORY,
    KIND_PSEUDO,
    STATE_FEATURE_NAMES,
    WINDOWS,
    bucket_of,
)
from winnow_core.features.state import UserState
from winnow_core.rerank import RerankConfig, dedupe, rerank
from winnow_core.rerank.explore import (
    EXPLORE_SLOTS,
    FRESH_MAX_AGE_HOURS,
    beta_params,
    enforce_block_cap,
    fill_explore_slots,
    is_fresh,
    thompson_picks,
)
from winnow_core.rerank.mmr import mmr_order
from winnow_recsvc.bundle import Bundle
from winnow_recsvc.catalog import AnnIndex, ArticleRows, Catalog
from winnow_recsvc.config import ServingConfig
from winnow_recsvc.store import RequestStore, ServingStore

STAGES = ("state", "user_tower", "candidates", "features", "ranker", "rerank")
SRC_ANN, SRC_TOPIC, SRC_FRESH, SRC_TRENDING, SRC_EXPLORE, SRC_BASELINE = (
    "ann",
    "topic",
    "fresh",
    "trending",
    "explore",
    "baseline",
)
FRESHNESS_HOURS = 12.0
BASELINE_TOPIC_SHARE = 0.7


@dataclass
class Timer:
    ms: dict[str, float] = field(default_factory=lambda: {})
    observe: Callable[[str, float], None] | None = None

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        t0 = time.perf_counter()
        try:
            yield
        finally:
            dt = time.perf_counter() - t0
            self.ms[name] = round(dt * 1000.0, 3)
            if self.observe is not None:
                self.observe(name, dt)


@dataclass
class Item:
    article_id: int
    position: int
    source: str
    score: float
    p_click: float | None
    explore: bool = False
    explore_prob: float | None = None
    features: list[float | None] | None = None


@dataclass
class Result:
    items: list[Item]
    timings_ms: dict[str, float]
    model_version: str
    as_of: float
    pool_size: int
    n_candidates: int
    explain: dict[str, Any] | None = None
    counters_as_of: float | None = None  # see ServingStore.counters_as_of


class Engine:
    """Everything one model version needs to serve. Swapped as a whole on reload."""

    def __init__(
        self,
        bundle: Bundle,
        catalog: Catalog,
        client: redis.Redis,
        cfg: ServingConfig,
        seed: int | None = None,
    ) -> None:
        self.bundle, self.catalog, self.cfg, self.r = bundle, catalog, cfg, client
        self.store = ServingStore(client, catalog)
        self.index = AnnIndex(bundle.dim, cfg.hnsw_m, cfg.ef_construction, cfg.ef_search)
        self.trending: NDArray[np.int64] = np.zeros(0, dtype=np.int64)  # catalog rows
        self.rng = np.random.default_rng(seed)
        self.rng_lock = threading.Lock()
        self.add_lock = threading.Lock()
        self.rerank_cfg = RerankConfig(
            lam=cfg.lam, cap=cfg.cap, block=cfg.block, dup_threshold=cfg.dup_threshold
        )

    # ------------------------------------------------------------------ maintenance
    def rebuild_index(self, now: float | None = None) -> int:
        now = time.time() if now is None else now
        c = self.catalog
        rows = c.active_rows(now, self.cfg.active_hours)
        self.index.rebuild(c.tt_vec, rows)
        return len(rows)

    def publish_meta(self, rows: NDArray[np.int64]) -> None:
        """Article metadata into Redis, for the featurizer (same values as the catalog)."""
        if len(rows) == 0:
            return
        c = self.catalog
        self.store.put_articles(
            c.ids[rows].tolist(),
            c.cat[rows].tolist(),
            c.sub[rows].tolist(),
            c.first_seen[rows].tolist(),
            c.title_len[rows].tolist(),
        )

    def add_articles(self, a: ArticleRows, now: float | None = None) -> NDArray[np.int64]:
        """Swap in a catalog extended with ``a`` (one assignment, so a request sees either the
        old catalog or the new one), then announce and index the new rows."""
        with self.add_lock:
            catalog, rows = self.catalog.extended(a)
            self.catalog = catalog
            self.store.catalog = catalog
        self.add_articles_rows(rows, now)
        return rows

    def add_articles_rows(self, rows: NDArray[np.int64], now: float | None = None) -> None:
        now = time.time() if now is None else now
        self.publish_meta(rows)
        c = self.catalog
        active = set(c.active_rows(now, self.cfg.active_hours).tolist())
        self.index.add(c.tt_vec, np.array([r for r in rows if int(r) in active]))

    def refresh_trending(self, now: float | None = None, keep: int = 200) -> NDArray[np.int64]:
        """Active articles by 6 h smoothed CTR x freshness; also written to Redis ``trending``
        (article id -> score) for the API's fallback feed."""
        now = time.time() if now is None else now
        c = self.catalog
        rows = c.active_rows(now, self.cfg.active_hours)
        if len(rows) == 0:
            self.trending = rows
            return rows
        aids = c.ids[rows].tolist()
        b = bucket_of(now)
        n6 = WINDOWS["6h"]
        views = self.store.window_counts(A_VIEW, aids, b, (n6,))[:, 0]
        clicks = self.store.window_counts(A_CLICK, aids, b, (n6,))[:, 0]
        prior = self._category_ctr(c.cat[rows], b)
        ctr = beta_ctr(clicks, views, prior, KAPPA_ARTICLE)
        age_h = np.maximum(now - c.first_seen[rows], 0.0) / 3600.0
        score = ctr * np.exp(-age_h / FRESHNESS_HOURS)
        order = np.argsort(-score, kind="stable")[:keep]
        self.trending = rows[order]
        pipe = self.r.pipeline(transaction=True)
        pipe.delete("trending")
        if len(order):
            pipe.zadd("trending", {str(aids[i]): float(score[i]) for i in order.tolist()})
        pipe.execute()
        return self.trending

    def _category_ctr(self, cats: NDArray[np.int64], b: int) -> NDArray[np.float64]:
        out = np.full(len(cats), DEFAULT_CTR)
        ucats = np.unique(cats[cats >= 0])
        if len(ucats) == 0:
            return out
        day = WINDOWS["24h"]
        cv = self.store.window_counts(C_VIEW, ucats.tolist(), b, (day,))[:, 0]
        cc = self.store.window_counts(C_CLICK, ucats.tolist(), b, (day,))[:, 0]
        cat_ctr = beta_ctr(cc, cv, np.full(len(ucats), DEFAULT_CTR), KAPPA_CATEGORY)
        has = cats >= 0
        out[has] = cat_ctr[np.searchsorted(ucats, cats[has])]
        return out

    # ------------------------------------------------------------------ onboarding
    def onboard(
        self, uid: str, topics: list[str], per_topic: int = 2, now: float | None = None
    ) -> list[int]:
        """Seed a new user's history with the most clicked active articles of each chosen topic
        (pseudo-history: marked as such and not counted as clicks). No-op for a known user."""
        now = time.time() if now is None else now
        c = self.catalog
        codes = {name: i for i, name in enumerate(self.bundle.categories)}
        rows = c.active_rows(now, self.cfg.active_hours)
        if len(rows) == 0:
            return []
        clicks = self.store.window_counts(
            A_CLICK, c.ids[rows].tolist(), bucket_of(now), (WINDOWS["24h"],)
        )[:, 0]
        picked: list[int] = []
        for t in topics:
            code = codes.get(t)
            if code is None:
                continue
            mine = np.flatnonzero(c.cat[rows] == code)
            order = np.lexsort((-c.first_seen[rows[mine]], -clicks[mine]))[:per_topic]
            picked += c.ids[rows[mine[order]]].tolist()
        if not picked:
            return []
        items = list(reversed(picked))  # seed_user takes oldest first; first topic ends newest
        if not seed_user(self.store, uid, items, now, KIND_PSEUDO):
            return []
        return picked

    # ------------------------------------------------------------------ helpers
    def _history_rows(
        self, state: UserState | None, c: Catalog
    ) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
        """(article ids, rows of ``c``) of the user's history, newest first, known articles only.
        Callers pass the catalog they read everything else from."""
        aids, rows, _ = self._history(state, c)
        return aids, rows

    def _history(
        self, state: UserState | None, c: Catalog
    ) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
        """``_history_rows`` plus each item's kind (``KIND_CLICK``, ``KIND_PSEUDO``, ...)."""
        if state is None or len(state.hist_items) == 0:
            z = np.zeros(0, dtype=np.int64)
            return z, z.copy(), z.copy()
        aids = np.frombuffer(state.hist_items, dtype=np.int64)[::-1].copy()
        kinds = np.asarray(state.hist_kind, dtype=np.int64)[::-1].copy()
        rows = c.rows(aids)
        keep = rows >= 0
        return aids[keep], rows[keep], kinds[keep]

    def _log_mask(self, n: int) -> NDArray[np.bool_]:
        with self.rng_lock:
            return self.rng.random(n) < self.cfg.feature_log_rate

    def warm_up(self, rounds: int = 3) -> list[float]:
        """Serve a few feeds for a user nobody has, before the process takes requests. The
        first run of each ONNX graph, the index search and the numpy paths is several times
        slower than later ones (about 280 ms against 50-100 ms), which made a fresh worker miss
        the API's 250 ms deadline. ``recommend`` writes nothing, so this leaves no state.
        Returns each round's total milliseconds."""
        return [self.recommend(WARM_UP_USER, n=20).timings_ms["total"] for _ in range(rounds)]

    # ------------------------------------------------------------------ winnow
    def recommend(
        self,
        uid: str,
        n: int = 20,
        exclude: list[int] | None = None,
        now: float | None = None,
        observe: Callable[[str, float], None] | None = None,
    ) -> Result:
        now = time.time() if now is None else now
        cfg, c, bundle = self.cfg, self.catalog, self.bundle
        timer = Timer(observe=observe)
        t_all = time.perf_counter()

        with timer.stage("state"):
            rs = RequestStore(self.store, uid, len(bundle.categories))
            rs.prefetch(now)
            excluded = rs.excluded | set(exclude or [])
            hist_aids, hist_rows, hist_kinds = self._history(rs.user, c)

        with timer.stage("user_tower"):
            h_tt, mask = bundle.history_input(
                c.tt_vec[hist_rows] if len(hist_rows) else _empty(bundle.dim)
            )
            u = bundle.user_vector(h_tt, mask)

        with timer.stage("candidates"):
            active = c.active_rows(now, cfg.active_hours)
            active_set = set(active.tolist())
            blocked = excluded | set(hist_aids.tolist())
            source: dict[int, str] = {}
            ann_rank: dict[int, tuple[int, float]] = {}
            ann_rows, ann_scores = self.index.search(u, cfg.ann + min(len(blocked), 200))
            for k, (r, s) in enumerate(zip(ann_rows.tolist(), ann_scores.tolist(), strict=True)):
                ann_rank.setdefault(r, (k + 1, float(s)))
            taken = 0
            for r in ann_rows.tolist():
                if taken >= cfg.ann:
                    break
                if r in active_set and int(c.ids[r]) not in blocked and r not in source:
                    source[r] = SRC_ANN
                    taken += 1
            for r in self._topic_candidates(u, active, hist_rows, blocked, source):
                source[r] = SRC_TOPIC
            for src, extra in (
                (SRC_FRESH, c.newest(active, cfg.fresh + len(blocked))),
                (SRC_TRENDING, self.trending),
            ):
                limit = cfg.fresh if src == SRC_FRESH else cfg.trending
                added = 0
                for r in extra.tolist():
                    if added >= limit:
                        break
                    if r in active_set and int(c.ids[r]) not in blocked and r not in source:
                        source[r] = src
                        added += 1
            cand = np.array(list(source), dtype=np.int64)

        if len(cand) == 0:
            timer.ms["total"] = round((time.perf_counter() - t_all) * 1000.0, 3)
            return Result([], timer.ms, bundle.version, now, len(active), 0, None)

        with timer.stage("features"):
            counters_as_of = self.store.counters_as_of(now)
            aids = c.ids[cand]
            raw = impression_features(
                rs, uid, aids, now, c.emb_by_aid, pool=self.store.pool(bucket_of(now))
            )
            dense = dense_block(raw, bundle.norm, bundle.dense_names)

        with timer.stage("ranker"):
            h_rk, _ = bundle.history_input(
                c.rk_vec[hist_rows] if len(hist_rows) else _empty(bundle.dim)
            )
            logits, _ = bundle.rank(h_rk, mask, c.rk_vec[cand], dense, c.cat[cand], c.sub[cand])
            p = bundle.p_click(logits)

        with timer.stage("rerank"):
            by_score = np.argsort(-logits, kind="stable")
            top = by_score[: cfg.rerank_top]
            # Ranked items past n are spares: exploration pushes some down, and the cap check
            # after it swaps them in.
            n_rank = n + cfg.block
            pool = np.concatenate([top, self._reserve(by_score[cfg.rerank_top :], cand, n_rank)])
            spare = np.arange(len(pool)) >= len(top)
            order = pool[
                rerank(
                    logits[pool],
                    c.text_emb[cand[pool]],
                    c.cat[cand[pool]],
                    self.rerank_cfg,
                    n=n_rank,
                    reserve=spare,
                )
            ]
            picks: list[int] = []
            probs: dict[int, float] = {}
            if cfg.explore:
                picks, probs = self._explore(cand, aids, raw, order.tolist(), n, now)
            merged, flags = fill_explore_slots(order.tolist(), picks, cfg.block, EXPLORE_SLOTS)
            if picks:
                merged = enforce_block_cap(
                    merged, flags, c.cat[cand[merged]].tolist(), cfg.cap, cfg.block
                )
            merged, flags = merged[:n], flags[:n]

        log = self._log_mask(len(merged))
        items: list[Item] = []
        for pos, (j, is_exp) in enumerate(zip(merged, flags, strict=True)):
            items.append(
                Item(
                    article_id=int(aids[j]),
                    position=pos,
                    source=SRC_EXPLORE if is_exp else source[int(cand[j])],
                    score=float(logits[j]),
                    p_click=float(p[j]),
                    explore=is_exp,
                    explore_prob=probs.get(j) if is_exp else None,
                    features=_jsonable(raw[j]) if log[pos] else None,
                )
            )
        timer.ms["total"] = round((time.perf_counter() - t_all) * 1000.0, 3)
        explain = self._explain(
            items, cand, aids, merged, top, logits, p, hist_aids, hist_kinds, ann_rank, len(active)
        )
        return Result(
            items, timer.ms, bundle.version, now, len(active), len(cand), explain, counters_as_of
        )

    def _explore(
        self,
        cand: NDArray[np.int64],
        aids: NDArray[np.int64],
        raw: NDArray[np.float64],
        ranked: list[int],
        n: int,
        now: float,
    ) -> tuple[list[int], dict[int, float]]:
        n_slots = sum(1 for pos in range(n) if pos % self.cfg.block in EXPLORE_SLOTS)
        if n_slots == 0:
            return [], {}
        c = self.catalog
        b = bucket_of(now)
        day = WINDOWS["24h"]
        age_h = np.maximum(now - c.first_seen[cand], 0.0) / 3600.0
        young = np.flatnonzero(age_h < FRESH_MAX_AGE_HOURS)
        views = np.zeros(len(cand), dtype=np.int64)
        clicks = np.zeros(len(cand), dtype=np.int64)
        if len(young):
            ya = aids[young].tolist()
            views[young] = self.store.window_counts(A_VIEW, ya, b, (day,))[:, 0]
            clicks[young] = self.store.window_counts(A_CLICK, ya, b, (day,))[:, 0]
        shown = set(ranked[:n])
        pool = [
            int(j)
            for j in young.tolist()
            if is_fresh(float(age_h[j]), int(views[j])) and j not in shown
        ]
        if not pool:
            return [], {}
        cat_ctr = self._category_ctr(c.cat[cand], b)
        idx = np.array(pool)
        a, bb = beta_params(clicks[idx], views[idx], cat_ctr[idx])
        with self.rng_lock:
            # One pick per category: the topics that publish most would take every slot.
            chosen = thompson_picks(a, bb, n_slots, self.rng, groups=c.cat[cand[idx]])
        picks = [int(idx[k]) for k, _ in chosen]
        return picks, {int(idx[k]): prob for k, prob in chosen}

    def _topic_candidates(
        self,
        u: NDArray[np.floating],
        active: NDArray[np.int64],
        hist_rows: NDArray[np.int64],
        blocked: set[int],
        taken: dict[int, str],
    ) -> list[int]:
        """Rows of the best ``topic`` active articles of each of the reader's ``topics_max``
        most frequent history topics (onboarding picks included), by the retrieval score."""
        cfg, c = self.cfg, self.catalog
        if cfg.topic <= 0 or len(hist_rows) == 0 or len(active) == 0:
            return []
        hist_cats = c.cat[hist_rows]
        codes, counts = np.unique(hist_cats[hist_cats >= 0], return_counts=True)
        if len(codes) == 0:
            return []
        ranked_codes = codes[np.argsort(-counts, kind="stable")][: cfg.topics_max]
        active_cats = c.cat[active]
        out: list[int] = []
        for code in ranked_codes.tolist():
            rows = active[active_cats == code]
            if len(rows) == 0:
                continue
            score = c.tt_vec[rows].astype(np.float64) @ np.asarray(u, dtype=np.float64)
            added = 0
            for r in rows[np.argsort(-score, kind="stable")].tolist():
                if added >= cfg.topic:
                    break
                if int(c.ids[r]) not in blocked and r not in taken:
                    out.append(r)
                    added += 1
        return out

    def _reserve(
        self, rest: NDArray[np.int64], cand: NDArray[np.int64], n: int
    ) -> NDArray[np.int64]:
        """From candidates below the re-rank pool (``rest``, best first), the best few of each
        category: enough to fill its cap in every block of an ``n``-item page."""
        if len(rest) == 0:
            return rest
        per_cat = self.cfg.cap * math.ceil(n / self.cfg.block)
        cats = self.catalog.cat[cand[rest]]
        seen: dict[int, int] = {}
        keep: list[int] = []
        for k, code in enumerate(cats.tolist()):
            if seen.get(code, 0) < per_cat:
                seen[code] = seen.get(code, 0) + 1
                keep.append(k)
        return rest[np.array(keep, dtype=np.int64)]

    def _explain(
        self,
        items: list[Item],
        cand: NDArray[np.int64],
        aids: NDArray[np.int64],
        merged: list[int],
        top: NDArray[np.int64],
        logits: NDArray[np.float32],
        p: NDArray[np.float64],
        hist_aids: NDArray[np.int64],
        hist_kinds: NDArray[np.int64],
        ann_rank: dict[int, tuple[int, float]],
        pool_size: int,
    ) -> dict[str, Any]:
        """Per shown article: how it got here. Written to Redis after the response.

        "Because you read" names the history items whose text is closest to the article's (the
        ranker's ``pair_hist_cos_*`` inputs), not the ranker's attention weights: on live
        articles those stay close to uniform (about 1/n each) and barely change with the
        candidate, so their top two say little. Onboarding picks are labelled as such, since
        the reader did not read them."""
        c = self.catalog
        rank_of = {int(j): k + 1 for k, j in enumerate(np.argsort(-logits, kind="stable").tolist())}
        n_hist = len(hist_aids)
        sims = (
            np.asarray(c.emb_by_aid[aids[merged]], dtype=np.float64)
            @ np.asarray(c.emb_by_aid[hist_aids], dtype=np.float64).T
            if n_hist
            else np.zeros((len(merged), 0))
        )
        out: dict[str, Any] = {
            "funnel": {
                "pool": pool_size,
                "candidates": len(cand),
                "ranked": len(cand),
                "reranked": len(top),
                "shown": len(items),
            },
            "items": {},
        }
        for k, (it, j) in enumerate(zip(items, merged, strict=True)):
            r = int(cand[j])
            because: list[dict[str, Any]] = []
            if n_hist:
                w = sims[k]
                # A story can be in the history twice (clicked twice, or an onboarding pick
                # the reader later clicked). Cite it once: copies have the same similarity, and
                # the stable sort keeps the newest, which is the read and not the pick.
                cited: set[int] = set()
                for h in np.argsort(-w, kind="stable").tolist():
                    if len(cited) == 2:
                        break
                    if int(hist_aids[h]) in cited:
                        continue
                    cited.add(int(hist_aids[h]))
                    hr = c.row_of.get(int(hist_aids[h]))
                    because.append(
                        {
                            "article_id": int(hist_aids[h]),
                            "title": c.titles[hr] if hr is not None else None,
                            "similarity": round(float(w[h]), 4),
                            "kind": "topic" if int(hist_kinds[h]) == KIND_PSEUDO else "read",
                        }
                    )
            ar = ann_rank.get(r)
            out["items"][str(it.article_id)] = {
                "source": it.source,
                "retrieval_rank": ar[0] if ar else None,
                "retrieval_cosine": round(ar[1], 4) if ar else None,
                "ranker_rank": rank_of[int(j)],
                "p_click": round(float(p[j]), 5),
                "position": it.position,
                "moved_by_rerank": it.position + 1 - rank_of[int(j)],
                "explore": it.explore,
                "explore_prob": it.explore_prob,
                "because_you_read": because,
                "category": self.bundle.categories[int(c.cat[r])] if c.cat[r] >= 0 else None,
            }
        return out

    def store_explain(self, request_id: str, explain: dict[str, Any]) -> None:
        self.r.set(
            f"explain:{request_id}",
            json.dumps(explain),
            ex=int(self.cfg.explain_ttl_hours * 3600),
        )

    def get_explain(self, request_id: str, article_id: int) -> dict[str, Any] | None:
        raw = self.r.get(f"explain:{request_id}")
        if raw is None:
            return None
        data = json.loads(str(raw))
        item = data["items"].get(str(article_id))
        if item is None:
            return None
        return {"funnel": data["funnel"], **item}

    # ------------------------------------------------------------------ baseline
    def baseline(
        self,
        uid: str,
        topics: list[str],
        n: int = 20,
        exclude: list[int] | None = None,
        now: float | None = None,
    ) -> Result:
        now = time.time() if now is None else now
        timer = Timer()
        t_all = time.perf_counter()
        c = self.catalog
        with timer.stage("state"):
            rs = RequestStore(self.store, uid, 0)
            rs.prefetch(now)
            hist_aids, _ = self._history_rows(rs.user, c)
            blocked = rs.excluded | set(exclude or []) | set(hist_aids.tolist())
        with timer.stage("candidates"):
            rows = c.active_rows(now, self.cfg.active_hours)
            rows = np.array([r for r in rows.tolist() if int(c.ids[r]) not in blocked], np.int64)
        if len(rows) == 0:
            timer.ms["total"] = round((time.perf_counter() - t_all) * 1000.0, 3)
            return Result([], timer.ms, self.bundle.version, now, 0, 0, None)
        with timer.stage("features"):
            b = bucket_of(now)
            day = WINDOWS["24h"]
            aids = c.ids[rows].tolist()
            views = self.store.window_counts(A_VIEW, aids, b, (day,))[:, 0]
            clicks = self.store.window_counts(A_CLICK, aids, b, (day,))[:, 0]
            ctr = beta_ctr(clicks, views, self._category_ctr(c.cat[rows], b), KAPPA_ARTICLE)
            ranked = np.sort(ctr)
            lo = np.searchsorted(ranked, ctr, side="left")
            hi = np.searchsorted(ranked, ctr, side="right")
            pct = (lo + 0.5 * (hi - lo)) / len(ctr)  # mid-rank percentile within the pool
            age_h = np.maximum(now - c.first_seen[rows], 0.0) / 3600.0
            score = 0.6 * pct + 0.4 * np.exp(-age_h / FRESHNESS_HOURS)
        with timer.stage("rerank"):
            codes = {name: i for i, name in enumerate(self.bundle.categories)}
            mine = np.isin(c.cat[rows], [codes[t] for t in topics if t in codes])
            by_score = np.argsort(-score, kind="stable").tolist()
            # The reader's topics take turns, each in score order: with the cap, a single
            # popularity order would let the top topic fill the topic share and push the
            # others out of the page.
            per_topic: dict[int, list[int]] = {}
            for j in by_score:
                if mine[j]:
                    per_topic.setdefault(int(c.cat[rows[j]]), []).append(j)
            queues = list(per_topic.values())
            topic_list = [
                q[k] for k in range(max(map(len, queues), default=0)) for q in queues if k < len(q)
            ]
            global_list = [j for j in by_score if not mine[j]]
            share = BASELINE_TOPIC_SHARE if topic_list else 0.0
            merged: list[int] = []
            ti = gi = 0
            depth = max(3 * n, 50)
            while ti < len(topic_list) or gi < len(global_list):
                want_topic = ti < len(topic_list) and (
                    ti < share * (len(merged) + 1) or gi >= len(global_list)
                )
                if want_topic:
                    merged.append(topic_list[ti])
                    ti += 1
                else:
                    merged.append(global_list[gi])
                    gi += 1
            # The first `depth` of the merged order, plus a reserve of the best few of each
            # category after them: with sparse clicks the order can sort by category (every
            # story of a topic shares its prior), and the cap needs something else to take.
            head = np.array(merged[:depth], dtype=np.int64)
            tail = np.array(merged[depth:], dtype=np.int64)
            per_cat = self.cfg.cap * math.ceil(n / self.cfg.block)
            seen: dict[int, int] = {}
            spare: list[int] = []
            for j in tail.tolist():
                code = int(c.cat[rows[j]])
                if seen.get(code, 0) < per_cat:
                    seen[code] = seen.get(code, 0) + 1
                    spare.append(j)
            chosen = np.concatenate([head, np.array(spare, dtype=np.int64)])
            reserve = np.arange(len(chosen)) >= len(head)
            rank_score = -np.arange(len(chosen), dtype=np.float64)  # merged order
            emb = c.text_emb[rows[chosen]]
            kept = dedupe(rank_score, emb, self.cfg.dup_threshold)
            sub = mmr_order(
                rank_score[kept],
                emb[kept],
                c.cat[rows[chosen[kept]]],
                lam=1.0,
                n=n,
                cap=self.cfg.cap,
                block=self.cfg.block,
                reserve=reserve[kept],
            )
            order = chosen[kept[sub]]
        items = [
            Item(int(c.ids[rows[j]]), pos, SRC_BASELINE, float(score[j]), None)
            for pos, j in enumerate(order.tolist())
        ]
        timer.ms["total"] = round((time.perf_counter() - t_all) * 1000.0, 3)
        return Result(items, timer.ms, "baseline", now, len(rows), len(rows), None)


def _empty(dim: int) -> NDArray[np.float32]:
    return np.zeros((0, dim), dtype=np.float32)


def _jsonable(x: NDArray[np.float64]) -> list[float | None]:
    return [None if math.isnan(v) else float(v) for v in x.tolist()]


FEATURE_NAMES = list(STATE_FEATURE_NAMES)
WARM_UP_USER = "__warm_up__"  # no API user id looks like this (they are UUIDs)
