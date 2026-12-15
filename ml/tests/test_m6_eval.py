"""Unit tests for the M6 evaluation helpers (no MIND data needed)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from winnow_core.rerank import RerankConfig
from winnow_ml.eval.cold_start import onboarding_history, subset
from winnow_ml.eval.data import SplitData
from winnow_ml.eval.e2e import retrieved_split
from winnow_ml.eval.rerank_eval import choose_lambda, rerank_scores
from winnow_ml.model_card import model_card


def toy_split() -> SplitData:
    # 3 impressions: candidates [1,2,3], [4,5], [6,7,8,9]
    offsets = np.array([0, 3, 5, 9], dtype=np.int64)
    return SplitData(
        processed=Path("."),
        split="val",
        imp_id=np.array([10, 11, 12], dtype=np.int64),
        user_idx=np.array([0, 1, 0], dtype=np.int32),
        time=np.zeros(3, dtype="datetime64[us]"),
        offsets=offsets,
        cand=np.arange(1, 10, dtype=np.int32),
        label=np.array([0, 1, 0, 1, 1, 0, 0, 0, 1], dtype=np.int8),
    )


def test_retrieved_split_marks_clicks_found_in_retrieval() -> None:
    sd = toy_split()
    retrieved = np.array([[2, 7, 1], [9, 9, 9], [8, 9, 3]], dtype=np.int32)
    r = retrieved_split(sd, retrieved)
    assert r.offsets.tolist() == [0, 3, 6, 9]
    # imp 0 clicked 2 (pos 0); imp 1 clicked 4 and 5 (none retrieved); imp 2 clicked 9 (pos 1)
    assert r.label.tolist() == [1, 0, 0, 0, 0, 0, 0, 1, 0]


def test_subset_keeps_rows_and_offsets() -> None:
    sd = toy_split()
    sub, rows = subset(sd, np.array([0, 2]))
    assert rows.tolist() == [0, 1, 2, 5, 6, 7, 8]
    assert sub.offsets.tolist() == [0, 3, 7]
    assert sub.cand.tolist() == [1, 2, 3, 6, 7, 8, 9]
    assert sub.imp_id.tolist() == [10, 12]


def test_onboarding_history_uses_top_categories() -> None:
    category = np.array([-1, 0, 0, 1, 2, 2, 2, 3], dtype=np.int64)
    full = np.array([4, 5, 6, 1, 2, 3, 7])  # category counts: 2 -> 3, 0 -> 2, 1 -> 1, 3 -> 1
    top = {0: [10, 11, 12], 1: [20], 2: [30, 31], 3: [40]}
    assert onboarding_history(full, category, top) == [30, 31, 10, 11, 20]
    assert onboarding_history(np.zeros(0, dtype=np.int64), category, top) == []


def test_rerank_scores_lambda_one_without_cap_keeps_ranker_order() -> None:
    rng = np.random.default_rng(0)
    offsets = np.array([0, 5, 12], dtype=np.int64)
    cand = np.arange(1, 13, dtype=np.int32)
    probs = rng.random(12)
    emb = rng.normal(size=(13, 8))  # random directions: no near-duplicates
    cats = np.zeros(13, dtype=np.int64)
    s = rerank_scores(offsets, cand, probs, emb, cats, RerankConfig(lam=1.0, cap=10**6))
    for lo, hi in ((0, 5), (5, 12)):
        assert np.argsort(-s[lo:hi]).tolist() == np.argsort(-probs[lo:hi]).tolist()


def test_rerank_scores_puts_dropped_duplicates_last() -> None:
    offsets = np.array([0, 3], dtype=np.int64)
    cand = np.array([1, 2, 3], dtype=np.int32)
    emb = np.array([[0, 0], [1, 0], [1, 0.001], [0, 1]], dtype=np.float64)
    s = rerank_scores(offsets, cand, np.array([0.9, 0.8, 0.7]), emb, np.full(4, -1), RerankConfig())
    assert np.argsort(-s).tolist() == [0, 2, 1]  # item 2 duplicates item 1


def test_top_limits_the_reranked_head() -> None:
    offsets = np.array([0, 6], dtype=np.int64)
    cand = np.arange(1, 7, dtype=np.int32)
    probs = np.array([0.6, 0.5, 0.4, 0.3, 0.2, 0.1])
    emb = np.random.default_rng(1).normal(size=(7, 8))
    s = rerank_scores(offsets, cand, probs, emb, np.zeros(7, dtype=np.int64), RerankConfig(), top=3)
    assert set(np.argsort(-s)[:3].tolist()) == {0, 1, 2}
    assert np.argsort(-s)[3:].tolist() == [3, 4, 5]


def test_choose_lambda_rule() -> None:
    rows = {
        "1": {"ndcg@10": 0.400, "ild@10": 0.90},
        "0.8": {"ndcg@10": 0.398, "ild@10": 0.92},
        "0.6": {"ndcg@10": 0.3961, "ild@10": 0.94},
        "0.5": {"ndcg@10": 0.390, "ild@10": 0.96},  # loses 2.5%
    }
    assert choose_lambda(rows) == 0.6
    assert choose_lambda({"1": {"ndcg@10": 0.4, "ild@10": 0.9}}) == 1.0


def test_model_card_renders_without_results() -> None:
    manifest = {
        "ranker": "O",
        "setting": "O",
        "two_tower": "no_logq",
        "dim": 128,
        "max_hist": 50,
        "files": ["ranker.onnx"],
    }
    text = model_card({"dataset": "mind-large", "split": "test"}, manifest, {"name": "m"})
    assert text.startswith("# Winnow model card")
    assert "Limitations" in text
