import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from winnow_core.rerank import RerankConfig, dedupe, mmr_order, rerank
from winnow_core.rerank.explore import (
    EXPLORE_SLOTS,
    beta_params,
    enforce_block_cap,
    fill_explore_slots,
    is_fresh,
    thompson_pick,
)


def unit(rows: list[list[float]]) -> np.ndarray:
    a = np.asarray(rows, dtype=np.float64)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def random_unit(n: int, d: int, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).normal(size=(n, d))
    return x / np.linalg.norm(x, axis=1, keepdims=True)


# --- dedupe ---------------------------------------------------------------------------------


def test_dedupe_keeps_higher_scored_copy() -> None:
    emb = unit([[1, 0, 0], [1, 0.01, 0], [0, 1, 0]])
    kept = dedupe(np.array([0.2, 0.9, 0.5]), emb)
    assert kept.tolist() == [1, 2]  # item 0 duplicates the higher-scored item 1


def test_dedupe_threshold_is_strict() -> None:
    emb = unit([[1, 0], [0.92, np.sqrt(1 - 0.92**2)]])  # cosine exactly 0.92
    assert dedupe(np.array([1.0, 0.5]), emb, threshold=0.92).tolist() == [0, 1]
    assert dedupe(np.array([1.0, 0.5]), emb, threshold=0.91).tolist() == [0]


def test_dedupe_empty() -> None:
    assert dedupe(np.zeros(0), np.zeros((0, 4))).tolist() == []


def test_dedupe_chain_compares_with_kept_only() -> None:
    # a~b and b~c but a not~c: b is dropped (duplicate of a); c survives.
    emb = unit([[1, 0], [np.cos(0.3), np.sin(0.3)], [np.cos(0.6), np.sin(0.6)]])
    assert dedupe(np.array([3.0, 2.0, 1.0]), emb, threshold=0.95).tolist() == [0, 2]


# --- MMR and the category cap ---------------------------------------------------------------


@given(st.integers(1, 40), st.integers(0, 10_000))
@settings(max_examples=50, deadline=None)
def test_lambda_one_is_score_order(m: int, seed: int) -> None:
    rng = np.random.default_rng(seed)
    scores = rng.random(m)
    order = mmr_order(scores, random_unit(m, 8, seed), np.full(m, -1), lam=1.0)
    assert order.tolist() == np.argsort(-scores, kind="stable").tolist()


@given(st.integers(1, 40), st.integers(0, 10_000), st.floats(0.0, 1.0))
@settings(max_examples=50, deadline=None)
def test_mmr_is_a_permutation(m: int, seed: int, lam: float) -> None:
    rng = np.random.default_rng(seed)
    order = mmr_order(rng.random(m), random_unit(m, 8, seed), rng.integers(-1, 4, m), lam=lam)
    assert sorted(order.tolist()) == list(range(m))


def test_mmr_first_pick_is_top_score() -> None:
    rng = np.random.default_rng(0)
    scores = rng.random(20)
    order = mmr_order(scores, random_unit(20, 8, 1), np.zeros(20, dtype=int), lam=0.3, cap=99)
    assert order[0] == int(np.argmax(scores))


def test_mmr_promotes_a_different_item() -> None:
    # Two near-identical high scorers and one different item slightly below.
    emb = unit([[1, 0], [1, 0.05], [0, 1]])
    scores = np.array([1.0, 0.95, 0.9])
    assert mmr_order(scores, emb, np.full(3, -1), lam=1.0).tolist() == [0, 1, 2]
    assert mmr_order(scores, emb, np.full(3, -1), lam=0.5).tolist() == [0, 2, 1]


def test_category_cap_per_block() -> None:
    m = 24
    scores = np.linspace(1.0, 0.0, m)
    cats = np.array([0] * 12 + [1] * 4 + [2] * 4 + [3] * 4)
    order = mmr_order(scores, random_unit(m, 8, 0), cats, lam=1.0, cap=3, block=10)
    assert np.bincount(cats[order[:10]], minlength=4).max() <= 3
    assert order[10:13].tolist() == [3, 4, 5]  # the cap resets in the next block
    # Within the cap, higher scores come first.
    assert order[:3].tolist() == [0, 1, 2]
    assert order[3] == 12


def test_cap_relaxes_when_nothing_fits() -> None:
    cats = np.zeros(6, dtype=int)  # one category only
    order = mmr_order(np.arange(6.0)[::-1], random_unit(6, 4, 0), cats, lam=1.0, cap=2, block=10)
    assert order.tolist() == [0, 1, 2, 3, 4, 5]


def test_unknown_category_is_not_capped() -> None:
    cats = np.full(6, -1)
    order = mmr_order(np.arange(6.0)[::-1], random_unit(6, 4, 0), cats, lam=1.0, cap=1, block=10)
    assert order.tolist() == [0, 1, 2, 3, 4, 5]


def test_cap_resets_each_block() -> None:
    cats = np.array([0, 0, 1, 1, 0, 0])
    order = mmr_order(np.arange(6.0)[::-1], random_unit(6, 4, 0), cats, lam=1.0, cap=1, block=2)
    assert order.tolist() == [0, 2, 1, 3, 4, 5]


def test_n_limits_output() -> None:
    order = mmr_order(np.arange(30.0), random_unit(30, 4, 0), np.full(30, -1), n=10)
    assert len(order) == 10


def test_equal_scores() -> None:
    order = mmr_order(np.ones(5), random_unit(5, 4, 0), np.full(5, -1), lam=0.8)
    assert sorted(order.tolist()) == list(range(5))


# --- full re-rank ---------------------------------------------------------------------------


def test_rerank_drops_duplicates_and_keeps_indices() -> None:
    emb = unit([[1, 0, 0], [1, 0.01, 0], [0, 1, 0], [0, 0, 1]])
    out = rerank(np.array([0.9, 0.8, 0.7, 0.6]), emb, np.array([0, 0, 1, 2]))
    assert 1 not in out.tolist()
    assert sorted(out.tolist()) == [0, 2, 3]
    assert out[0] == 0


def test_rerank_without_dedupe() -> None:
    emb = unit([[1, 0], [1, 0.01]])
    out = rerank(np.array([0.9, 0.8]), emb, np.array([0, 0]), RerankConfig(dedupe=False))
    assert out.tolist() == [0, 1]


# --- exploration ----------------------------------------------------------------------------


def test_freshness() -> None:
    assert is_fresh(1.0, 10)
    assert not is_fresh(6.0, 10)
    assert not is_fresh(1.0, 50)


def test_beta_params_prior_mean() -> None:
    a, b = beta_params(np.array([0]), np.array([0]), np.array([0.05]))
    assert a[0] / (a[0] + b[0]) == pytest.approx(0.05)
    a, b = beta_params(np.array([30]), np.array([20]), np.array([0.05]))  # clicks clipped
    assert a[0] - 0.05 * 20 == pytest.approx(20)
    assert b[0] == pytest.approx(0.95 * 20)


def test_thompson_prefers_strong_article_and_reports_probability() -> None:
    rng = np.random.default_rng(0)
    a, b = beta_params(np.array([0, 40]), np.array([45, 45]), np.array([0.05, 0.05]))
    picks = [thompson_pick(a, b, rng)[0] for _ in range(200)]
    assert np.mean(np.array(picks) == 1) > 0.95
    _, prob = thompson_pick(a, b, rng)
    assert 0.0 < prob <= 1.0  # never 0 for the chosen article


def test_thompson_probability_matches_frequency() -> None:
    rng = np.random.default_rng(1)
    a, b = beta_params(np.zeros(3, int), np.zeros(3, int), np.array([0.05, 0.05, 0.05]))
    results = [thompson_pick(a, b, rng, mc_draws=400) for _ in range(300)]
    freq = np.bincount([r[0] for r in results], minlength=3) / 300
    assert np.allclose(freq, 1 / 3, atol=0.1)
    assert np.mean([r[1] for r in results]) == pytest.approx(1 / 3, abs=0.05)


def test_thompson_empty_raises() -> None:
    with pytest.raises(ValueError):
        thompson_pick(np.zeros(0), np.zeros(0), np.random.default_rng(0))


def test_fill_explore_slots() -> None:
    order = list(range(100, 120))
    merged, flags = fill_explore_slots(order, [7, 8, 9, 10])
    assert [merged[i] for i in range(20) if flags[i]] == [7, 8, 9, 10]
    assert [i for i, f in enumerate(flags) if f] == [EXPLORE_SLOTS[0], EXPLORE_SLOTS[1], 13, 18]
    assert [m for m, f in zip(merged, flags, strict=True) if not f] == order


def test_block_cap_moves_ranked_items_and_never_exploration() -> None:
    # Block 1: two ranked items of category 0 and two exploration picks of it (slots 3 and 8):
    # one category-0 ranked item must leave the block.
    merged = list(range(20))
    cats = [0, 0, 1, 0, 2, 3, 4, 5, 0, 6, 7, 8, 9, 1, 2, 3, 4, 5, 6, 7]
    flags = [i in (3, 8) for i in range(20)]
    out = enforce_block_cap(merged, flags, cats, cap=3, block=10)
    new_cats = [cats[i] for i in out]
    assert new_cats[:10].count(0) == 3
    assert [out[i] for i in (3, 8)] == [3, 8]  # exploration stays in its slots
    assert out[1] == 10 and out[10] == 1  # the lowest-placed ranked offender swapped down
    assert sorted(out) == merged


def test_block_cap_relaxes_when_nothing_can_move() -> None:
    cats = [0] * 6
    flags = [False, False, False, True, False, False]
    assert enforce_block_cap(list(range(6)), flags, cats, cap=3, block=10) == list(range(6))
    # unknown categories (-1) are never capped
    assert enforce_block_cap([0, 1, 2, 3], [False] * 4, [-1] * 4, cap=1) == [0, 1, 2, 3]


def test_fill_explore_removes_duplicates_and_handles_short_lists() -> None:
    merged, flags = fill_explore_slots([1, 2, 3], [2, 9])
    assert merged == [1, 3, 2, 9]
    assert flags == [False, False, True, True]


def test_thompson_picks_are_distinct_with_valid_probabilities() -> None:
    from winnow_core.rerank.explore import thompson_picks

    rng = np.random.default_rng(3)
    a = np.array([30.0, 2.0, 2.0, 2.0, 1.0])
    b = np.array([70.0, 98.0, 98.0, 98.0, 99.0])
    for _ in range(50):
        picks = thompson_picks(a, b, 3, rng)
        idx = [i for i, _ in picks]
        assert len(set(idx)) == 3
        assert all(0.0 < p <= 1.0 for _, p in picks)
    first = [thompson_picks(a, b, 1, rng, mc_draws=400)[0] for _ in range(300)]
    freq = sum(i == 0 for i, _ in first) / len(first)
    mean_prob = float(np.mean([p for i, p in first if i == 0]))
    assert abs(freq - mean_prob) < 0.08  # the estimate tracks the real choice rate
    assert len(thompson_picks(a, b, 10, rng)) == 5


# --- reserve and grouped exploration ----------------------------------------------------------


def test_reserve_keeps_the_cap_when_the_pool_is_one_category() -> None:
    """The main pool is all one category; the reserve holds lower-scored items of others. They
    fill the cap's gaps instead of the cap being relaxed, in score order within the reserve."""
    pool = 12
    scores = np.concatenate([np.linspace(1.0, 0.5, pool), np.linspace(0.4, 0.0, 18)])
    cats = np.array([0] * pool + [1, 2, 3] * 6)  # cap x blocks of each, as serving keeps
    reserve = np.arange(len(scores)) >= pool
    order = mmr_order(
        scores,
        random_unit(len(scores), 8, 1),
        cats,
        lam=1.0,
        n=20,
        cap=3,
        block=10,
        reserve=reserve,
    )
    for b in (0, 10):
        assert np.bincount(cats[order[b : b + 10]]).max() <= 3, cats[order]
    assert order[:3].tolist() == [0, 1, 2]  # the pool still leads
    assert order[3] == pool  # then the best reserve item
    # Without the reserve the same pool relaxes the cap.
    plain = mmr_order(scores[:pool], random_unit(pool, 8, 1), cats[:pool], lam=1.0, cap=3)
    assert np.bincount(cats[plain[:10]]).max() == 10


def test_an_unused_reserve_changes_nothing() -> None:
    m, extra = 30, 10
    rng = np.random.default_rng(4)
    scores = np.concatenate([rng.uniform(0.5, 1.0, m), rng.uniform(0.0, 0.4, extra)])
    cats = rng.integers(0, 8, m + extra)
    emb = random_unit(m + extra, 8, 2)
    reserve = np.arange(m + extra) >= m
    with_reserve = mmr_order(scores, emb, cats, lam=0.6, n=10, reserve=reserve)
    without = mmr_order(scores[:m], emb[:m], cats[:m], lam=0.6, n=10)
    if not reserve[with_reserve].any():  # eight categories: the pool fits the cap
        assert with_reserve.tolist() == without.tolist()
    else:
        pytest.fail("the reserve was used although the pool fits the cap")


def test_rerank_maps_the_reserve_through_dedupe() -> None:
    scores = np.array([1.0, 0.9, 0.8, 0.7, 0.2, 0.1])
    emb = random_unit(6, 8, 5)
    emb[1] = emb[0]  # a duplicate in the pool
    cats = np.array([0, 0, 0, 0, 1, 2])
    reserve = np.array([False, False, False, False, True, True])
    cfg = RerankConfig(lam=1.0, cap=2, block=10)
    order = rerank(scores, emb, cats, cfg, reserve=reserve)
    assert 1 not in order.tolist()
    assert order.tolist()[:3] == [0, 2, 4]  # two of category 0, then the reserve


def test_grouped_thompson_picks_one_per_category() -> None:
    from winnow_core.rerank.explore import thompson_picks

    rng = np.random.default_rng(9)
    a = np.array([30.0, 29.0, 28.0, 2.0, 2.0, 2.0, 2.0])
    b = np.array([70.0, 71.0, 72.0, 98.0, 98.0, 98.0, 98.0])
    groups = np.array([0, 0, 0, 1, 2, -1, -1])  # the strong items share category 0
    for _ in range(30):
        picks = thompson_picks(a, b, 4, rng, groups=groups)
        idx = [i for i, _ in picks]
        known = [int(groups[i]) for i in idx if groups[i] >= 0]
        assert len(known) == len(set(known))
        assert sum(groups[i] == 0 for i in idx) == 1
        assert all(0.0 < p <= 1.0 for _, p in picks)
    # Unknown categories are not grouped, and picks stop when nothing is left.
    assert len(thompson_picks(a, b, 10, rng, groups=groups)) == 5
