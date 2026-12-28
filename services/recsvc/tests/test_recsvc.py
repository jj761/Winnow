"""recsvc on the synthetic fixture bundle: the pipeline's guarantees, serving-path feature parity
and the HTTP API. Needs the test Redis (and Postgres for the database tests)."""

from __future__ import annotations

import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
import redis
from fastapi.testclient import TestClient

from winnow_core.features.compute import Event, apply_event, impression_features
from winnow_core.features.redis_store import RedisStateStore
from winnow_core.features.spec import A_CLICK, A_VIEW, C_VIEW, UC_VIEW, WINDOWS, bucket_of
from winnow_core.rerank.explore import EXPLORE_SLOTS
from winnow_recsvc.app import Service, create_app
from winnow_recsvc.bundle import Bundle
from winnow_recsvc.catalog import ArticleRows, Catalog
from winnow_recsvc.config import ServingConfig, Settings
from winnow_recsvc.pipeline import Engine
from winnow_recsvc.store import RequestStore, ServingStore, load_counter_cache

ROOT = Path(__file__).resolve().parents[3]
FIX = ROOT / "tests" / "fixtures" / "serving"
NOW = 1_800_000_000.0  # a fixed "now", well after every fixture article


@pytest.fixture(scope="module")
def bundle() -> Bundle:
    return Bundle.load(FIX / "bundle", "fixture", threads=1)


def fixture_rows(bundle: Bundle, now: float = NOW, hours: float = 60.0) -> ArticleRows:
    arts = pl.read_parquet(FIX / "articles.parquet")
    emb = np.load(FIX / "text_emb.npy")
    cat, sub, _ = bundle.classify(emb)
    tt, rk = bundle.item_vectors(emb, cat, sub)
    n = len(arts)
    rng = np.random.default_rng(0)
    first = now - rng.uniform(0.0, hours, n) * 3600.0
    return ArticleRows(
        ids=np.arange(1, n + 1, dtype=np.int64) * 3,  # ids unlike row numbers, on purpose
        titles=arts["title"].to_list(),
        summaries=arts["abstract"].to_list(),
        urls=[f"https://example.com/{i}" for i in range(n)],
        cat=cat,
        sub=sub,
        first_seen=first,
        expires=first + 72 * 3600.0,
        dup_of=np.full(n, -1, dtype=np.int64),
        text_emb=emb.astype(np.float16),
        tt_vec=tt,
        rk_vec=rk,
    )


@pytest.fixture
def client(redis_url: str) -> Iterator[redis.Redis]:
    r = redis.Redis.from_url(redis_url, decode_responses=True)
    r.flushdb()
    yield r
    r.flushdb()


def make_engine(bundle: Bundle, r: redis.Redis, now: float = NOW, **cfg: Any) -> Engine:
    catalog = Catalog(dim=bundle.dim)
    rows = catalog.add(fixture_rows(bundle, now))
    engine = Engine(bundle, catalog, r, ServingConfig(**cfg), seed=0)
    engine.publish_meta(rows)
    engine.rebuild_index(now)
    engine.store.refresh_cache(now)
    engine.refresh_trending(now)
    return engine


@pytest.fixture
def engine(bundle: Bundle, client: redis.Redis) -> Engine:
    return make_engine(bundle, client)


def some_traffic(engine: Engine, users: int = 30, seed: int = 0, now: float = NOW) -> None:
    """Views and clicks applied through the shared feature code, as the featurizer would."""
    rng = np.random.default_rng(seed)
    store = RedisStateStore(engine.r)
    ids = engine.catalog.ids
    for u in range(users):
        for aid in rng.choice(ids, 12, replace=False).tolist():
            t = now - float(rng.uniform(60, 20 * 3600))
            apply_event(store, Event("view", f"u{u}", int(aid), t))
            if rng.random() < 0.3:
                apply_event(store, Event("click", f"u{u}", int(aid), t + 1))
    engine.store.refresh_cache(now)


# ---------------------------------------------------------------------- pipeline
def split_rows(a: ArticleRows, k: int) -> tuple[ArticleRows, ArticleRows]:
    def part(sel: slice) -> ArticleRows:
        return ArticleRows(
            ids=a.ids[sel],
            titles=a.titles[sel],
            summaries=a.summaries[sel],
            urls=a.urls[sel],
            cat=a.cat[sel],
            sub=a.sub[sel],
            first_seen=a.first_seen[sel],
            expires=a.expires[sel],
            dup_of=a.dup_of[sel],
            text_emb=a.text_emb[sel],
            tt_vec=a.tt_vec[sel],
            rk_vec=a.rk_vec[sel],
        )

    return part(slice(0, k)), part(slice(k, None))


def test_adding_articles_never_changes_a_catalog_being_read(
    bundle: Bundle, client: redis.Redis
) -> None:
    """New articles go into a copy that replaces the catalog in one step. Growing the arrays in
    place let a reader see some of them longer than others (seen live during the M8 soak)."""
    first, rest = split_rows(fixture_rows(bundle), 40)
    catalog = Catalog(dim=bundle.dim)
    catalog.add(first)
    engine = Engine(bundle, catalog, client, ServingConfig(), seed=0)
    engine.rebuild_index(NOW)
    old = engine.catalog
    sizes = {f: len(getattr(old, f)) for f in ("ids", "first_seen", "expires", "dup_of", "tt_vec")}
    rows = engine.add_articles(rest, now=NOW)
    assert {f: len(getattr(old, f)) for f in sizes} == sizes  # the old catalog is untouched
    new = engine.catalog
    assert new is not old and engine.store.catalog is new
    assert len(new) == len(old) + len(rest.ids) and rows.tolist() == list(range(40, len(new)))
    assert {len(getattr(new, f)) for f in sizes} == {len(new)}
    assert new.rows(first.ids).tolist() == old.rows(first.ids).tolist()  # rows keep meaning
    assert np.array_equal(new.emb_by_aid[rest.ids], rest.text_emb.astype(np.float32))
    assert len(engine.index) == len(new.active_rows(NOW, 72))
    again = engine.add_articles(rest, now=NOW)  # already present: nothing changes
    assert len(again) == 0 and engine.catalog is new


def test_feed_has_unique_active_items_with_probabilities(engine: Engine) -> None:
    some_traffic(engine)
    res = engine.recommend("u1", n=20, now=NOW)
    ids = [it.article_id for it in res.items]
    assert len(ids) == 20 and len(set(ids)) == 20
    assert [it.position for it in res.items] == list(range(20))
    active = set(engine.catalog.ids[engine.catalog.active_rows(NOW, 72)].tolist())
    assert set(ids) <= active
    assert all(it.p_click is not None and 0.0 < it.p_click < 1.0 for it in res.items)
    assert set(res.timings_ms) >= {"state", "user_tower", "candidates", "features", "ranker"}
    assert res.n_candidates <= 400 + 50 + 50


def test_history_seen_hidden_and_excluded_articles_never_return(engine: Engine) -> None:
    some_traffic(engine)
    store = RedisStateStore(engine.r)
    state = store.get_user("u2")
    assert state is not None
    hist = set(np.frombuffer(state.hist_items, dtype=np.int64).tolist())
    first = engine.recommend("u2", n=20, now=NOW)
    shown = [it.article_id for it in first.items]
    engine.r.zadd("u:u2:seen", {str(a): NOW - 10 for a in shown[:5]})
    engine.r.sadd("u:u2:hidden", *[str(a) for a in shown[5:8]])
    again = engine.recommend("u2", n=20, exclude=shown[8:10], now=NOW)
    got = {it.article_id for it in again.items}
    assert not got & set(shown[:10])
    assert not got & hist


def test_seen_entries_older_than_a_day_do_not_filter(engine: Engine) -> None:
    first = engine.recommend("fresh-user", n=5, now=NOW)
    a = first.items[0].article_id
    engine.r.zadd("u:fresh-user:seen", {str(a): NOW - 2 * 86400})
    again = engine.recommend("fresh-user", n=5, now=NOW)
    assert a in {it.article_id for it in again.items}


def test_exploration_fills_only_its_slots_with_fresh_articles(engine: Engine) -> None:
    res = engine.recommend("explorer", n=20, now=NOW)
    explored = [it for it in res.items if it.explore]
    assert explored, "the fixture has articles under 6 hours old"
    for it in explored:
        assert it.position % 10 in EXPLORE_SLOTS and it.source == "explore"
        assert it.explore_prob is not None and 0.0 < it.explore_prob <= 1.0
        row = engine.catalog.row_of[it.article_id]
        assert NOW - engine.catalog.first_seen[row] < 6 * 3600
    off = make_engine(engine.bundle, engine.r, explore=False).recommend("explorer", 20, now=NOW)
    assert not any(it.explore for it in off.items)


def test_category_cap_holds_in_each_block_when_possible(engine: Engine) -> None:
    """With every candidate open to the re-ranker there are always other categories, so the
    cap must bind. (With the default top 50 it relaxes when those 50 share one category.)"""
    some_traffic(engine)
    eng = make_engine(engine.bundle, engine.r, explore=False, rerank_top=1000)
    res = eng.recommend("u3", 20, now=NOW)
    cats = [int(engine.catalog.cat[engine.catalog.row_of[it.article_id]]) for it in res.items]
    for b in range(0, 20, 10):
        counts = np.bincount([c for c in cats[b : b + 10] if c >= 0])
        assert counts.max() <= 3


def test_category_cap_holds_with_exploration_merged_in(engine: Engine) -> None:
    """Exploration slots are filled after the re-ranker, so the cap is enforced again on the
    merged page; exploration items keep their slots."""
    some_traffic(engine)
    eng = make_engine(engine.bundle, engine.r, rerank_top=1000)
    for uid in ("u3", "u8", "u12"):
        res = eng.recommend(uid, 20, now=NOW)
        assert any(it.explore for it in res.items)
        cats = [int(eng.catalog.cat[eng.catalog.row_of[it.article_id]]) for it in res.items]
        for b in range(0, 20, 10):
            counts = np.bincount([c for c in cats[b : b + 10] if c >= 0])
            assert counts.max() <= 3, (uid, cats)
        assert all(it.position % 10 in EXPLORE_SLOTS for it in res.items if it.explore)


def test_a_one_topic_ranking_still_gives_a_mixed_page(engine: Engine) -> None:
    """A reader who clicked one topic can get a re-rank pool of nothing else. The reserve from
    lower-ranked candidates keeps the cap; exploration takes each category at most once."""
    some_traffic(engine)
    cats = engine.catalog.cat
    big = int(np.bincount(cats).argmax())
    store = RedisStateStore(engine.r)
    mine = [int(a) for a in engine.catalog.ids if int(cats[engine.catalog.row_of[int(a)]]) == big]
    for k, aid in enumerate(mine[:6]):
        apply_event(store, Event("click", "fan", aid, NOW - 600 + k))
    engine.store.refresh_cache(NOW)
    eng = make_engine(engine.bundle, engine.r, rerank_top=10)  # a pool of about one topic
    res = eng.recommend("fan", 20, now=NOW)
    page = [int(cats[engine.catalog.row_of[it.article_id]]) for it in res.items]
    for b in range(0, 20, 10):
        assert np.bincount([c for c in page[b : b + 10] if c >= 0]).max() <= 3, page
    explored = [c for c, it in zip(page, res.items, strict=True) if it.explore and c >= 0]
    assert len(explored) == len(set(explored))


def test_every_history_topic_gets_candidates(engine: Engine) -> None:
    """One user vector leans to the reader's biggest topic; the per-topic quota keeps a smaller
    history topic in the candidate pool, labelled as such."""
    cats = engine.catalog.cat
    counts = np.bincount(cats)
    big = int(counts.argmax())
    small = int(
        min(
            (k for k in range(len(counts)) if k != big and counts[k] >= 10), key=lambda k: counts[k]
        )
    )
    rows_of = {code: [r for r in range(len(cats)) if int(cats[r]) == code] for code in (big, small)}
    store = RedisStateStore(engine.r)
    history = [int(engine.catalog.ids[r]) for r in rows_of[big][:8] + rows_of[small][:1]]
    for k, aid in enumerate(history):
        apply_event(store, Event("click", "mixed", aid, NOW - 600 + k))

    def small_candidates(eng: Engine) -> tuple[int, int]:
        seen: dict[str, Any] = {}
        real = eng.bundle.rank

        def spy(*args: Any) -> Any:
            seen["cats"] = np.asarray(args[4])
            return real(*args)

        eng.bundle.rank = spy  # type: ignore[method-assign]
        try:
            res = eng.recommend("mixed", 10, now=NOW)
        finally:
            eng.bundle.rank = real  # type: ignore[method-assign]
        topic_items = sum(it.source == "topic" for it in res.items)
        return int(np.count_nonzero(seen["cats"] == small)), topic_items

    tight = {"ann": 30, "fresh": 0, "trending": 0, "explore": False}
    without, _ = small_candidates(make_engine(engine.bundle, engine.r, topic=0, **tight))
    with_quota, _ = small_candidates(make_engine(engine.bundle, engine.r, topic=20, **tight))
    active = len(rows_of[small]) - 1  # one is in the history
    assert with_quota >= min(20, active)
    assert with_quota > without


def test_warm_up_serves_feeds_and_leaves_no_state(engine: Engine) -> None:
    some_traffic(engine)
    before = {k: engine.r.type(k) for k in engine.r.scan_iter()}
    times = engine.warm_up(rounds=2)
    assert len(times) == 2 and all(t > 0 for t in times)
    assert {k: engine.r.type(k) for k in engine.r.scan_iter()} == before


def test_unknown_and_corrupt_users_get_a_feed(engine: Engine) -> None:
    assert len(engine.recommend("never-seen", n=10, now=NOW).items) == 10
    engine.r.hset("u:broken:meta", mapping={"n_clicks": "not-a-number", "pseudo": "0"})
    engine.r.rpush("u:broken:hist", "garbage")
    assert len(engine.recommend("broken", n=10, now=NOW).items) == 10


def test_onboarding_seeds_pseudo_history_once(engine: Engine) -> None:
    topics = engine.bundle.categories[:2]
    picked = engine.onboard("newbie", topics, now=NOW)
    assert 1 <= len(picked) <= 4
    state = RedisStateStore(engine.r).get_user("newbie")
    assert state is not None and state.pseudo and state.n_clicks == 0
    for aid in picked:
        cat = int(engine.catalog.cat[engine.catalog.row_of[aid]])
        assert engine.bundle.categories[cat] in topics
    assert engine.onboard("newbie", topics, now=NOW) == []  # known user: unchanged
    res = engine.recommend("newbie", n=10, now=NOW)
    assert not {it.article_id for it in res.items} & set(picked)


def test_explanations_name_history_and_funnel(engine: Engine) -> None:
    some_traffic(engine)
    res = engine.recommend("u4", n=10, now=NOW)
    assert res.explain is not None
    engine.store_explain("req-1", res.explain)
    item = engine.get_explain("req-1", res.items[0].article_id)
    assert item is not None
    assert item["funnel"]["shown"] == 10 and item["funnel"]["candidates"] == res.n_candidates
    because = item["because_you_read"]
    assert 1 <= len(because) <= 2
    assert because[0]["title"] and {b["kind"] for b in because} == {"read"}
    # The cited stories are the reader's closest by text, most similar first.
    emb = engine.catalog.emb_by_aid.astype(np.float64)
    state = RedisStateStore(engine.r).get_user("u4")
    assert state is not None
    hist = list(state.hist_items)
    sims = emb[hist] @ emb[res.items[0].article_id]
    assert because[0]["article_id"] == hist[int(np.argmax(sims))]
    assert because[0]["similarity"] == pytest.approx(float(sims.max()), abs=1e-4)
    assert because[0]["similarity"] >= because[-1]["similarity"]
    assert engine.get_explain("req-1", -5) is None


def test_onboarding_picks_are_not_called_reading(engine: Engine) -> None:
    picked = engine.onboard("fresh", engine.bundle.categories[:2], now=NOW)
    res = engine.recommend("fresh", n=10, now=NOW)
    assert res.explain is not None
    for it in res.items:
        for b in res.explain["items"][str(it.article_id)]["because_you_read"]:
            assert b["kind"] == "topic" and b["article_id"] in picked


def test_a_story_in_the_history_twice_is_cited_once(engine: Engine) -> None:
    """A double click, or an onboarding pick the reader then clicks, puts one story in the
    history twice. "Because you read" must not name it twice, and a pick that was read is
    labelled as read."""
    picked = engine.onboard("twice", engine.bundle.categories[:2], now=NOW)
    store = RedisStateStore(engine.r)
    apply_event(store, Event("click", "twice", picked[0], NOW + 1))
    other = next(a for a in engine.catalog.row_of if a not in picked)
    apply_event(store, Event("click", "twice", other, NOW + 2))
    apply_event(store, Event("click", "twice", other, NOW + 3))
    state = store.get_user("twice")
    assert state is not None and list(state.hist_items).count(other) == 2
    res = engine.recommend("twice", n=20, now=NOW + 4)
    assert res.explain is not None
    for it in res.items:
        because = res.explain["items"][str(it.article_id)]["because_you_read"]
        ids = [b["article_id"] for b in because]
        assert len(ids) == len(set(ids)) == 2
        for b in because:
            if b["article_id"] in (other, picked[0]):
                assert b["kind"] == "read"


def test_baseline_mixes_topics_and_respects_the_cap(engine: Engine) -> None:
    some_traffic(engine)
    topic = engine.bundle.categories[int(np.bincount(engine.catalog.cat).argmax())]
    res = engine.baseline("u5", [topic], n=20, now=NOW)
    assert len(res.items) == 20 and len({it.article_id for it in res.items}) == 20
    cats = [
        engine.bundle.categories[engine.catalog.cat[engine.catalog.row_of[it.article_id]]]
        for it in res.items
    ]
    assert sum(c == topic for c in cats) >= 6  # the cap allows 3 per block of 10
    for b in range(0, 20, 10):
        assert max(cats[b : b + 10].count(c) for c in set(cats[b : b + 10])) <= 3


def test_baseline_keeps_the_cap_when_one_topic_outscores_the_others(engine: Engine) -> None:
    """With sparse clicks every story of a topic shares its prior, so the popularity order can
    put a whole topic first. Popular must still keep the cap and show the reader's other
    topics, from the stories below the first 60."""
    cats = engine.catalog.cat
    counts = np.bincount(cats)
    big, other = (int(k) for k in np.argsort(-counts)[:2])
    store = RedisStateStore(engine.r)
    rows_big = [r for r in range(len(cats)) if int(cats[r]) == big]
    for k, r in enumerate(rows_big):  # every story of `big` gets a view and a click
        aid = int(engine.catalog.ids[r])
        apply_event(store, Event("view", f"fan{k}", aid, NOW - 600))
        apply_event(store, Event("click", f"fan{k}", aid, NOW - 599))
    engine.store.refresh_cache(NOW)
    names = engine.bundle.categories
    res = engine.baseline("reader", [names[big], names[other]], n=20, now=NOW)
    page = [int(cats[engine.catalog.row_of[it.article_id]]) for it in res.items]
    for b in range(0, 20, 10):
        assert page[b : b + 10].count(big) <= 3, page
    assert other in page


# ---------------------------------------------------------------------- feature parity
def test_serving_features_equal_the_shared_feature_code_on_redis(engine: Engine) -> None:
    """The serving path (catalog metadata, counter cache, one-round-trip user prefetch) must
    give exactly the features of the plain Redis store."""
    some_traffic(engine, users=40, seed=3)
    plain = RedisStateStore(engine.r)
    c = engine.catalog
    for uid in ("u0", "u7", "u21", "nobody"):
        rows = c.active_rows(NOW, 72)[:150]
        aids = c.ids[rows]
        want = impression_features(plain, uid, aids, NOW, c.emb_by_aid)
        rs = RequestStore(engine.store, uid, len(engine.bundle.categories))
        rs.prefetch(NOW)
        got = impression_features(
            rs, uid, aids, NOW, c.emb_by_aid, engine.store.pool(bucket_of(NOW))
        )
        np.testing.assert_array_equal(got, want)


def test_counter_cache_matches_redis(client: redis.Redis) -> None:
    store = RedisStateStore(client)
    rng = np.random.default_rng(1)
    b_now = bucket_of(NOW)
    for ns in (A_VIEW, A_CLICK, C_VIEW, UC_VIEW):
        for k in range(30):
            key: Any = (f"user{k}", k % 4) if ns == UC_VIEW else k
            for b in rng.integers(b_now - 320, b_now + 1, 5).tolist():
                store.incr(ns, [key], [int(rng.integers(1, 4))], int(b))
    cache = load_counter_cache(client, NOW)
    lengths = (WINDOWS["1h"], WINDOWS["6h"], WINDOWS["24h"])
    keys = list(range(35))  # 30..34 have no counters
    for ns in (A_VIEW, A_CLICK, C_VIEW):
        for last in (b_now, b_now - 1):
            np.testing.assert_array_equal(
                cache.window_counts(ns, keys, last, lengths),
                store.window_counts(ns, keys, last, lengths),
            )
        assert sorted(int(str(k)) for k in cache.active_keys(ns, b_now - 288)) == sorted(
            int(str(k)) for k in store.active_keys(ns, b_now - 288)
        )
    serving = ServingStore(client, Catalog(dim=8))
    serving.cache = cache
    np.testing.assert_array_equal(
        serving.window_counts(UC_VIEW, [("user1", 1)], b_now, lengths),
        store.window_counts(UC_VIEW, [("user1", 1)], b_now, lengths),
    )


# ---------------------------------------------------------------------- HTTP API
@pytest.fixture
def api(engine: Engine, redis_url: str) -> Iterator[TestClient]:
    settings = Settings(
        database_url="postgres://unused",
        redis_url=redis_url,
        admin_token="test-admin-token",
        winnow_models_dir=FIX,
    )
    service = Service(settings, engine.cfg)
    service.engine = engine
    with TestClient(create_app(service, start=False)) as tc:
        yield tc


def test_recommend_endpoint_and_explain_after_response(api: TestClient) -> None:
    body = {"request_id": "r-100", "user_id": "web-user", "n": 12}
    res = api.post("/recommend", json=body)
    assert res.status_code == 200
    data = res.json()
    assert len(data["items"]) == 12 and data["model_version"] == "fixture"
    assert data["feature_names"][0] == "user_hist_len"
    logged = [it for it in data["items"] if it["features"] is not None]
    for it in logged:
        assert len(it["features"]) == len(data["feature_names"])
    exp = api.get(f"/explain/r-100/{data['items'][0]['article_id']}")
    assert exp.status_code == 200 and exp.json()["position"] == 0
    assert api.get("/explain/r-100/999999999").status_code == 404


def test_request_validation(api: TestClient) -> None:
    assert api.post("/recommend", json={"user_id": "x"}).status_code == 422
    bad_mode = {"request_id": "r", "user_id": "x", "mode": "interleave"}
    assert api.post("/recommend", json=bad_mode).status_code == 422
    assert (
        api.post("/recommend", json={"request_id": "r", "user_id": "x", "n": 0}).status_code == 422
    )


def test_baseline_mode_and_onboarding_endpoints(api: TestClient) -> None:
    topics = ["sports", "news"]
    on = api.post("/onboard", json={"user_id": "ob", "topics": topics})
    assert on.status_code == 200 and on.json()["seeded"]
    res = api.post(
        "/recommend",
        json={"request_id": "r-b", "user_id": "ob", "n": 10, "mode": "baseline", "topics": topics},
    )
    assert res.status_code == 200
    data = res.json()
    assert data["model_version"] == "baseline" and len(data["items"]) == 10
    assert all(it["source"] == "baseline" and it["p_click"] is None for it in data["items"])


def test_health_metrics_and_admin_auth(api: TestClient) -> None:
    h = api.get("/health").json()
    assert h["ready"] and h["index"] > 0 and h["redis"]
    api.post("/recommend", json={"request_id": "m", "user_id": "m"})
    metrics = api.get("/metrics").text
    assert 'recsvc_stage_seconds_count{stage="ranker"}' in metrics
    assert api.post("/admin/reload", json={"version": "bundle"}).status_code == 401
    wrong = {"Authorization": "Bearer nope-nope-nope"}
    assert api.post("/admin/reload", json={"version": "bundle"}, headers=wrong).status_code == 401
    ok = {"Authorization": "Bearer test-admin-token"}
    assert api.post("/admin/reload", json={"version": "missing"}, headers=ok).status_code == 404
    assert api.post("/admin/reload", json={"version": "../x"}, headers=ok).status_code == 422


def test_latency_is_reported_per_stage(engine: Engine) -> None:
    t0 = time.perf_counter()
    res = engine.recommend("timing", n=20, now=NOW)
    assert res.timings_ms["total"] <= (time.perf_counter() - t0) * 1000 + 1
