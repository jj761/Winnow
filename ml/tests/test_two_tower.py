"""Two-tower model: loss maths, data assembly, and model sanity checks on mini-MIND."""

from __future__ import annotations

import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from winnow_ml.eval.data import Histories
from winnow_ml.models import category_clf
from winnow_ml.models.towers import TowerConfig, TwoTower
from winnow_ml.train import two_tower as tt
from winnow_ml.train.losses import retrieval_loss


@pytest.fixture(autouse=True)
def one_thread() -> object:
    """Tiny batches: thread start-up costs more than the maths (~6x slower with 10 threads)."""
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


# ---------------------------------------------------------------- loss
def test_loss_matches_a_hand_computed_softmax() -> None:
    u = F.normalize(torch.tensor([[1.0, 0.0], [0.0, 1.0]]), dim=-1)
    v = F.normalize(torch.tensor([[1.0, 1.0], [0.0, 1.0]]), dim=-1)
    log_q = torch.log(torch.tensor([0.75, 0.25]))
    tau = 0.5
    got = retrieval_loss(u, v, torch.tensor([1, 2]), log_q, tau)
    s = (u @ v.T) / tau - log_q[None, :]
    want = -0.5 * ((s[0, 0] - torch.logsumexp(s[0], 0)) + (s[1, 1] - torch.logsumexp(s[1], 0)))
    assert torch.allclose(got, want)


def test_click_log_q_is_the_log_click_share() -> None:
    lq = tt.click_log_q(np.array([1, 1, 1, 2], dtype=np.int64), 4)
    assert lq[1] == pytest.approx(math.log(0.75))
    assert lq[2] == pytest.approx(math.log(0.25))
    assert lq[0] == 0 and lq[3] == 0


def test_same_article_in_batch_is_not_a_negative() -> None:
    u = F.normalize(torch.randn(3, 4), dim=-1)
    v = F.normalize(torch.randn(3, 4), dim=-1)
    v_dup = v.clone()
    v_dup[1] = v[0]
    with_dup = retrieval_loss(u, v_dup, torch.tensor([7, 7, 9]), None, 0.1)
    # Row 0 must ignore column 1 (same article): its loss equals the softmax over {0, 2}.
    s = (u @ v_dup.T) / 0.1
    row0 = -(s[0, 0] - torch.logsumexp(s[0, [0, 2]], 0))
    row1 = -(s[1, 1] - torch.logsumexp(s[1, [1, 2]], 0))
    row2 = -(s[2, 2] - torch.logsumexp(s[2], 0))
    assert torch.allclose(with_dup, (row0 + row1 + row2) / 3)


def test_hard_negatives_enter_the_softmax_and_masked_ones_do_not() -> None:
    u = F.normalize(torch.randn(2, 4), dim=-1)
    v = F.normalize(torch.randn(2, 4), dim=-1)
    hard = F.normalize(torch.randn(2, 3, 4), dim=-1)
    mask = torch.tensor([[True, True, False], [False, False, False]])
    got = retrieval_loss(u, v, torch.tensor([1, 2]), None, 0.2, hard, mask)
    s = (u @ v.T) / 0.2
    h = torch.einsum("bd,bkd->bk", u, hard) / 0.2
    row0 = -(s[0, 0] - torch.logsumexp(torch.cat([s[0], h[0, :2]]), 0))
    row1 = -(s[1, 1] - torch.logsumexp(s[1], 0))
    assert torch.allclose(got, (row0 + row1) / 2)


# ---------------------------------------------------------------- data assembly
def test_history_matrix_is_newest_first_and_truncated() -> None:
    hist = Histories(
        row=np.array([-1, 0, 1], dtype=np.int64),
        offsets=np.array([0, 3, 4], dtype=np.int64),
        items=np.array([5, 6, 7, 9], dtype=np.int32),  # user 1: oldest 5 ... newest 7
    )
    m = tt.history_matrix(hist, 3, 2)
    assert m.tolist() == [[0, 0], [7, 6], [9, 0]]


def test_hard_negatives_come_from_the_same_impression() -> None:
    clicks = tt.Clicks(
        user=np.array([0, 1, 2]),
        item=np.array([10, 20, 30]),
        imp=np.array([0, 1, 2]),
        skip_off=np.array([0, 2, 2, 5]),  # imp 0: {11, 12}; imp 1: none; imp 2: {31, 32, 33}
        skips=np.array([11, 12, 31, 32, 33]),
    )
    ids, mask = tt.sample_hard(clicks, np.array([0, 1, 2]), 6, np.random.default_rng(0))
    assert set(ids[0].tolist()) <= {11, 12} and mask[0].all()
    assert not mask[1].any() and (ids[1] == 0).all()
    assert set(ids[2].tolist()) <= {31, 32, 33} and mask[2].all()


def test_other_clicks_of_the_same_user_are_not_negatives() -> None:
    u = F.normalize(torch.randn(3, 4), dim=-1)
    v = F.normalize(torch.randn(3, 4), dim=-1)
    got = retrieval_loss(
        u, v, torch.tensor([1, 2, 3]), None, 0.1, users_of_rows=torch.tensor([5, 5, 6])
    )
    s = (u @ v.T) / 0.1
    row0 = -(s[0, 0] - torch.logsumexp(s[0, [0, 2]], 0))
    row1 = -(s[1, 1] - torch.logsumexp(s[1, [1, 2]], 0))
    row2 = -(s[2, 2] - torch.logsumexp(s[2], 0))
    assert torch.allclose(got, (row0 + row1 + row2) / 3)


def test_epoch_batches_cover_every_click_once_grouped_by_user() -> None:
    rng = np.random.default_rng(0)
    user = rng.integers(0, 50, 1000)
    clicks = tt.Clicks(
        user=user,
        item=np.arange(1000),
        imp=np.zeros(1000, dtype=np.int64),
        skip_off=np.array([0, 0]),
        skips=np.zeros(0, dtype=np.int64),
    )
    hist_len = rng.integers(0, 51, 50)
    batches = tt.epoch_batches(clicks, hist_len, 64, rng)
    rows = np.concatenate(batches)
    assert sorted(rows.tolist()) == list(range(1000))
    assert all(len(b) == 64 for b in batches[:-1] if len(b) != 1000 % 64)
    # inside a batch, history lengths span a narrow range (users are sorted by length)
    spans = [np.ptp(hist_len[user[b]]) for b in batches]
    assert np.median(spans) <= 10
    # a user's clicks stay together: at most two batches (when a chunk boundary splits them)
    where = np.zeros(1000, dtype=np.int64)
    for i, b in enumerate(batches):
        where[b] = i
    assert max(len(np.unique(where[user == u])) for u in np.unique(user)) <= 2


def test_trimmed_histories_drop_padding_columns() -> None:
    m = np.array([[3, 2, 0, 0], [5, 0, 0, 0], [0, 0, 0, 0]])
    assert tt.trimmed_histories(m, np.array([0, 1])).tolist() == [[3, 2], [5, 0]]
    assert tt.trimmed_histories(m, np.array([2])).tolist() == [[0]]


# ---------------------------------------------------------------- model sanity
def _tiny_table(n: int = 40, d: int = 8) -> tt.ArticleTable:
    g = torch.Generator().manual_seed(0)
    return tt.ArticleTable(
        text=F.normalize(torch.randn(n, d, generator=g), dim=-1).half(),
        cat=torch.randint(1, 4, (n,), generator=g),
        sub=torch.randint(1, 6, (n,), generator=g),
        id_row=torch.arange(n),
        n_cat=3,
        n_sub=5,
        n_id_rows=n,
    )


@pytest.mark.parametrize("pooling", ["transformer", "mean"])
def test_overfits_a_single_batch(pooling: str) -> None:
    torch.manual_seed(0)
    table = _tiny_table()
    model = TwoTower(
        TowerConfig(text_dim=8, n_cat=3, n_sub=5, max_hist=5, pooling=pooling, dropout=0.0)
    )
    pos = torch.arange(1, 17)
    hist = torch.randint(1, 40, (16, 5))
    hist[3, 2:] = 0  # some padding
    hist[5] = 0  # one cold user
    hard = torch.randint(17, 40, (16, 2))
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    losses: list[float] = []
    for _ in range(200):
        u, p, h = tt.batch_vectors(model, table, pos, hard, hist)
        loss = retrieval_loss(u, p, pos, None, 0.1, h, torch.ones_like(hard, dtype=torch.bool))
        losses.append(float(loss.item()))
        opt.zero_grad()
        loss.backward()  # pyright: ignore[reportUnknownMemberType]
        opt.step()
    assert losses[-1] < 0.2 * losses[0]


def test_cold_users_get_the_cold_vector() -> None:
    model = TwoTower(TowerConfig(text_dim=8, n_cat=3, n_sub=5, max_hist=4)).eval()
    v = model.user(torch.randn(2, 4, 128), torch.zeros(2, 4, dtype=torch.bool))
    assert torch.allclose(v[0], F.normalize(model.user.cold, dim=-1))
    assert torch.allclose(v[0], v[1])


QUICK = tt.TrainConfig(batch=128, epochs=3, patience=3, seed=0, threads=1)


@pytest.fixture(scope="module")
def clf_ready(
    processed: Path, topic_emb: np.ndarray, tmp_path_factory: pytest.TempPathFactory
) -> Path:
    category_clf.train_category_clf(processed, topic_emb, tmp_path_factory.mktemp("clf"), log=False)
    return processed


def test_beats_random_on_mini_mind_quickly(clf_ready: Path, topic_emb: np.ndarray) -> None:
    t0 = time.perf_counter()
    res = tt.train_two_tower(clf_ready, topic_emb, QUICK, log=False)
    assert time.perf_counter() - t0 < 60
    assert res.val["ranking"]["auc"] > 0.6  # random is 0.5
    assert res.val["retrieval"]["pool/recall@100"] > 0
    nov = res.val["pool_by_novelty"]
    assert 0 <= nov["new_click_share"] <= 1 and 0 <= nov["clicks/recall@100"] <= 1
    for g in ("new", "seen"):
        n = nov[f"{g}_within/n_clicks"]
        assert n == 0 or 0 <= nov[f"{g}_within/recall@100"] <= 1
    assert nov["new_within/n_clicks"] + nov["seen_within/n_clicks"] > 0
    assert res.item_vecs.shape[1] == 128
    norms = np.linalg.norm(res.item_vecs[1:], axis=1)
    assert np.allclose(norms, 1, atol=1e-5)


def test_training_is_deterministic_for_a_seed(clf_ready: Path, topic_emb: np.ndarray) -> None:
    cfg = replace(QUICK, epochs=1)
    a = tt.train_two_tower(clf_ready, topic_emb, cfg, full_eval=False, log=False, max_steps=5)
    b = tt.train_two_tower(clf_ready, topic_emb, cfg, full_eval=False, log=False, max_steps=5)
    assert np.array_equal(a.item_vecs, b.item_vecs)
    c = tt.train_two_tower(
        clf_ready, topic_emb, replace(cfg, seed=1), full_eval=False, log=False, max_steps=5
    )
    assert not np.array_equal(a.item_vecs, c.item_vecs)


@pytest.mark.parametrize(
    "overrides",
    [
        {"log_q": True},
        {"hard_negatives": 0},
        {"pooling": "mean"},
        {"id_only": True},
        {"max_hist": 10},
        {"item_tower": "linear"},
        {"text_dropout": 0.2},
    ],
)
def test_ablations_run(
    clf_ready: Path, topic_emb: np.ndarray, overrides: dict[str, object]
) -> None:
    cfg = replace(QUICK, epochs=1, **overrides)  # type: ignore[arg-type]
    res = tt.train_two_tower(clf_ready, topic_emb, cfg, full_eval=False, log=False, max_steps=3)
    assert np.isfinite(res.history[0]["loss"])


def test_parse_overrides() -> None:
    got = tt.parse_overrides(["tau=0.1", "log_q=false", "max_hist=25", "pooling=mean"])
    assert got == {"tau": 0.1, "log_q": False, "max_hist": 25, "pooling": "mean"}
    with pytest.raises(ValueError, match="unknown"):
        tt.parse_overrides(["nope=1"])
