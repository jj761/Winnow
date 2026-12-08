"""Metric equivalence tests: hand-computed values, sklearn, and the official MIND formulas."""

from __future__ import annotations

import math

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st
from sklearn.metrics import roc_auc_score

from winnow_ml.eval.metrics import auc, mean_metrics, mrr, ndcg, per_impression


# --- Official MIND evaluation formulas, transcribed for comparison (distinct scores only).
def _official_dcg(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    order = np.argsort(y_score)[::-1]
    y = np.take(y_true, order[:k])
    return float(np.sum((2**y - 1) / np.log2(np.arange(len(y)) + 2)))


def _official_ndcg(y_true: np.ndarray, y_score: np.ndarray, k: int) -> float:
    return _official_dcg(y_true, y_score, k) / _official_dcg(y_true, y_true, k)


def _official_mrr(y_true: np.ndarray, y_score: np.ndarray) -> float:
    order = np.argsort(y_score)[::-1]
    y = np.take(y_true, order)
    return float(np.sum(y / (np.arange(len(y)) + 1)) / np.sum(y))


# --- hand-computed fixture: 5 candidates, clicks at true positions 1 and 3
LABELS = np.array([0, 1, 0, 1, 0])
SCORES = np.array([0.9, 0.8, 0.1, 0.5, 0.3])  # ranking: c0, c1, c3, c4, c2


def test_hand_computed() -> None:
    # clicked items at ranks 2 and 3
    assert mrr(LABELS, SCORES) == pytest.approx((1 / 2 + 1 / 3) / 2)
    dcg = 1 / math.log2(3) + 1 / math.log2(4)
    idcg = 1 / math.log2(2) + 1 / math.log2(3)
    assert ndcg(LABELS, SCORES, 5) == pytest.approx(dcg / idcg)
    assert ndcg(LABELS, SCORES, 10) == pytest.approx(dcg / idcg)
    # positive pairs ranked above negatives: c1>c2,c4 (not c0); c3>c2,c4 (not c0) -> 4/6
    assert auc(LABELS, SCORES) == pytest.approx(4 / 6)


def test_ndcg_cutoff() -> None:
    labels = np.array([0, 0, 0, 0, 0, 1])
    scores = np.array([6, 5, 4, 3, 2, 1], dtype=float)  # click at rank 6
    assert ndcg(labels, scores, 5) == 0.0
    assert ndcg(labels, scores, 10) == pytest.approx(1 / math.log2(7))


def test_undefined_cases() -> None:
    assert math.isnan(auc(np.array([1, 1]), np.array([0.2, 0.3])))
    assert math.isnan(mrr(np.array([0, 0]), np.array([0.2, 0.3])))
    agg = mean_metrics(per_impression([[1, 1], [1, 0]], [[0.2, 0.3], [0.9, 0.1]]))
    assert agg["auc"] == 1.0 and agg["n_auc_undefined"] == 1.0


@st.composite
def _impression(draw: st.DrawFn, distinct: bool) -> tuple[np.ndarray, np.ndarray]:
    n = draw(st.integers(2, 60))
    labels = np.array(draw(st.lists(st.integers(0, 1), min_size=n, max_size=n)))
    labels[draw(st.integers(0, n - 1))] = 1
    if labels.sum() == n:
        labels[0] = 0
        labels[-1] = 1
    if distinct:
        scores = np.array(draw(st.permutations(list(range(n)))), dtype=float)
    else:
        scores = np.array(draw(st.lists(st.integers(0, 4), min_size=n, max_size=n)), dtype=float)
    return labels, scores


@given(_impression(distinct=False))
@settings(max_examples=300)
def test_auc_matches_sklearn_with_ties(imp: tuple[np.ndarray, np.ndarray]) -> None:
    labels, scores = imp
    assert auc(labels, scores) == pytest.approx(roc_auc_score(labels, scores))


@given(_impression(distinct=True))
@settings(max_examples=300)
def test_matches_official_mind_formulas(imp: tuple[np.ndarray, np.ndarray]) -> None:
    labels, scores = imp
    assert mrr(labels, scores) == pytest.approx(_official_mrr(labels, scores))
    for k in (5, 10):
        assert ndcg(labels, scores, k) == pytest.approx(_official_ndcg(labels, scores, k))


def test_ties_are_deterministic() -> None:
    labels = np.array([1, 0, 0, 1])
    scores = np.zeros(4)
    assert mrr(labels, scores) == mrr(labels, scores)
    assert mrr(labels, scores) == pytest.approx((1 / 1 + 1 / 4) / 2)  # stable: input order


# --- vectorized implementation == scalar reference (ties included)
@given(st.lists(_impression(distinct=False), min_size=1, max_size=8))
@settings(max_examples=200)
def test_flat_metrics_match_scalar(imps: list[tuple[np.ndarray, np.ndarray]]) -> None:
    from winnow_ml.eval.metrics import flat_metrics, impression_metrics, to_flat

    y, offsets = to_flat([lab for lab, _ in imps])
    s, _ = to_flat([sc for _, sc in imps])
    flat = flat_metrics(y, s, offsets)
    for j, (lab, sc) in enumerate(imps):
        ref = impression_metrics(lab, sc)
        for name, value in ref.items():
            assert flat[name][j] == pytest.approx(value, abs=1e-12), name


def test_flat_metrics_undefined_and_empty() -> None:
    from winnow_ml.eval.metrics import flat_metrics

    y = np.array([1, 1, 0, 0, 1, 0], dtype=np.int8)
    s = np.array([0.3, 0.2, 0.5, 0.1, 0.9, 0.1])
    offsets = np.array([0, 2, 4, 4, 6])  # all-click, all-skip, empty, normal
    m = flat_metrics(y, s, offsets)
    assert math.isnan(m["auc"][0]) and m["mrr"][0] == pytest.approx(0.75)  # (1/1 + 1/2) / 2
    assert all(math.isnan(m[k][1]) for k in m)
    assert all(math.isnan(m[k][2]) for k in m)
    assert m["auc"][3] == 1.0 and m["ndcg@10"][3] == 1.0
    with pytest.raises(ValueError):
        flat_metrics(np.array([2, 0]), np.array([0.1, 0.2]), np.array([0, 2]))
