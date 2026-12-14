"""`bpr-mf` baseline: BPR matrix factorization on user x article clicks (PyTorch, CPU).

Positives are (user, article) clicks the model may know about in setting S: clicks in the
training-period impressions plus every History field of the files read so far (the train
file's for val; both files' for test). Each positive is paired with one negative article:

* ``negatives="uniform"``: drawn uniformly from the *known* articles (those seen in training,
  the same definition as the seen / new slices), the textbook BPR sampler;
* ``negatives="impression"``: for a click from an impression, a non-clicked candidate of the
  same impression (what the user saw and skipped); for a History click, which has no
  impression, a uniform known article.

The model is trained so that

    x_ui = <p_u, q_i> + b_i   beats   x_uj  (loss: -log sigmoid(x_ui - x_uj) + L2).

An article bias ``b_i`` is included: it lets the factors focus on taste instead of
popularity. Embeddings are sparse and trained with SparseAdam.

Cold start, the point of this baseline: an article unseen in training has no learned vector.
It falls back to popularity, which is 0 for an unseen article, so it ranks below every known
article. A user with no positives falls back to popularity-S for all articles.

Epochs: early stopping on val nDCG@10 (patience 2) when the evaluated split is val; for
test, the epoch count chosen on val must be given.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import polars as pl
from numpy.typing import NDArray

from winnow_ml.eval.metrics import flat_metrics
from winnow_ml.models.baselines.base import BaselineRun, EvalContext
from winnow_ml.models.baselines.popularity import train_click_counts

UNKNOWN_ITEM_OFFSET = -1e6
SCORE_CHUNK = 2_000_000


@dataclass(frozen=True)
class BPRConfig:
    dim: int = 64
    lr: float = 0.005
    reg: float = 0.1
    batch: int = 8192
    max_epochs: int = 30
    patience: int = 2
    epochs: int | None = None  # fixed epoch count (required when not early stopping)
    negatives: str = "impression"  # "uniform" | "impression"


@dataclass
class TrainingData:
    """Positives (one row per pair) and, for impression clicks, that impression's skipped
    candidates: ``skips[skip_off[k]:skip_off[k + 1]]`` for ``k = imp_row[pair]`` (-1 for
    History pairs)."""

    users: NDArray[np.int64]
    items: NDArray[np.int64]
    imp_row: NDArray[np.int64]
    skip_off: NDArray[np.int64]
    skips: NDArray[np.int64]


def training_data(ctx: EvalContext) -> TrainingData:
    imps = (
        pl.scan_parquet(ctx.processed / "impressions.parquet")
        .filter(pl.col("split").is_in(list(ctx.past)))
        .select("user_idx", "cand_idx", "label")
        .collect()
        .with_row_index("imp_row")
    )
    flat = imps.explode("cand_idx", "label")
    clicks = flat.filter(pl.col("label") == 1)
    skipped = flat.filter(pl.col("label") == 0)
    n_skip = np.bincount(skipped["imp_row"].to_numpy(), minlength=imps.height)
    skip_off = np.zeros(imps.height + 1, dtype=np.int64)
    skip_off[1:] = np.cumsum(n_skip)
    srcs = ["train", "test"] if ctx.split_name == "test" else ["train"]
    hist = (
        pl.scan_parquet(ctx.processed / "history.parquet")
        .filter(pl.col("src").is_in(srcs))
        .select("user_idx", pl.col("hist_idx").alias("item"))
        .explode("item")
        .drop_nulls()
        .unique()
        .collect()
        .with_columns(pl.col("item").cast(clicks["cand_idx"].dtype))
        .join(  # a History pair that is also an impression click is kept once, as the click
            clicks.select("user_idx", pl.col("cand_idx").alias("item")).unique(),
            on=["user_idx", "item"],
            how="anti",
        )
        .sort("user_idx", "item")
    )
    return TrainingData(
        users=np.concatenate([clicks["user_idx"].to_numpy(), hist["user_idx"].to_numpy()]).astype(
            np.int64
        ),
        items=np.concatenate([clicks["cand_idx"].to_numpy(), hist["item"].to_numpy()]).astype(
            np.int64
        ),
        imp_row=np.concatenate([clicks["imp_row"].to_numpy(), np.full(hist.height, -1)]).astype(
            np.int64
        ),
        skip_off=skip_off,
        skips=skipped["cand_idx"].to_numpy().astype(np.int64),
    )


def sample_negatives(
    td: TrainingData, mode: str, known_ids: NDArray[np.int64], rng: np.random.Generator
) -> NDArray[np.int64]:
    neg = known_ids[rng.integers(0, len(known_ids), len(td.items))]
    if mode == "uniform":
        return neg
    if mode != "impression":
        raise ValueError(f"unknown negatives mode {mode!r}")
    r = td.imp_row
    has = r >= 0
    lo = td.skip_off[r[has]]
    n = td.skip_off[r[has] + 1] - lo
    ok = n > 0
    pick = lo[ok] + (rng.random(int(ok.sum())) * n[ok]).astype(np.int64)
    idx = np.flatnonzero(has)[ok]
    neg[idx] = td.skips[pick]
    return neg


class BPRModel:
    def __init__(
        self,
        user_f: NDArray[np.float32],
        item_f: NDArray[np.float32],
        item_b: NDArray[np.float32],
        known_user: NDArray[np.bool_],
        known_item: NDArray[np.bool_],
        popularity: NDArray[np.float64],
    ) -> None:
        self.user_f, self.item_f, self.item_b = user_f, item_f, item_b
        self.known_user, self.known_item, self.popularity = known_user, known_item, popularity

    def score_pairs(
        self, users: NDArray[np.int32], items: NDArray[np.int32]
    ) -> NDArray[np.float64]:
        out = np.empty(len(users), dtype=np.float64)
        for s in range(0, len(users), SCORE_CHUNK):
            u, i = users[s : s + SCORE_CHUNK], items[s : s + SCORE_CHUNK]
            x = np.einsum("ij,ij->i", self.user_f[u], self.item_f[i]) + self.item_b[i]
            fallback_item = UNKNOWN_ITEM_OFFSET + self.popularity[i]
            x = np.where(self.known_item[i], x, fallback_item)
            out[s : s + SCORE_CHUNK] = np.where(self.known_user[u], x, self.popularity[i])
        return out


class BPRItemScorer:
    personalized = True

    def __init__(self, model: BPRModel) -> None:
        self.m = model

    def score(self, users: NDArray[np.int32], items: NDArray[np.int32]) -> NDArray[np.float32]:
        m = self.m
        x = m.user_f[users] @ m.item_f[items].T + m.item_b[items][None, :]
        x = np.where(
            m.known_item[items][None, :], x, UNKNOWN_ITEM_OFFSET + m.popularity[items][None, :]
        )
        pop = np.broadcast_to(m.popularity[items][None, :], x.shape)
        return np.where(m.known_user[users][:, None], x, pop).astype(np.float32)


def fit(
    ctx: EvalContext, cfg: BPRConfig, seed: int, log: bool = True
) -> tuple[BPRModel, dict[str, Any]]:
    import torch
    from torch import nn

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    td = training_data(ctx)
    pu, pi = td.users, td.items
    n_users = int(max(pu.max(initial=0), ctx.split.user_idx.max(initial=0))) + 1
    n_items = len(ctx.meta.category)
    known_item = ctx.seen.copy()
    known_item[pi] = True
    known_item[td.skips] = True
    known_ids = np.flatnonzero(known_item)
    known_user = np.zeros(n_users, dtype=np.bool_)
    known_user[pu] = True
    popularity, _ = train_click_counts(ctx)

    users = nn.Embedding(n_users, cfg.dim, sparse=True)
    items = nn.Embedding(n_items, cfg.dim, sparse=True)
    bias = nn.Embedding(n_items, 1, sparse=True)
    nn.init.normal_(users.weight, std=0.1)
    nn.init.normal_(items.weight, std=0.1)
    nn.init.zeros_(bias.weight)
    opt = torch.optim.SparseAdam(
        [*users.parameters(), *items.parameters(), *bias.parameters()], lr=cfg.lr
    )

    def snapshot() -> BPRModel:
        return BPRModel(
            users.weight.detach().numpy().copy(),
            items.weight.detach().numpy().copy(),
            bias.weight.detach().numpy()[:, 0].copy(),
            known_user,
            known_item,
            popularity,
        )

    early_stop = ctx.split_name == "val" and cfg.epochs is None
    if not early_stop and cfg.epochs is None:
        raise ValueError(
            "bpr-mf on test needs the epoch count chosen on val "
            "(chosen.<dataset>.bpr_epochs in config/baselines.yaml)"
        )
    n_epochs = cfg.max_epochs if early_stop else int(cfg.epochs or 0)
    history: list[dict[str, float]] = []
    best: tuple[float, int, BPRModel | None] = (-1.0, 0, None)
    for epoch in range(1, n_epochs + 1):
        perm = rng.permutation(len(pu))
        neg = sample_negatives(td, cfg.negatives, known_ids, rng)
        total = 0.0
        for s in range(0, len(perm), cfg.batch):
            b = perm[s : s + cfg.batch]
            u = torch.from_numpy(pu[b])
            i = torch.from_numpy(pi[b])
            j = torch.from_numpy(neg[b])
            eu, ei, ej = users(u), items(i), items(j)
            x = (eu * (ei - ej)).sum(1) + bias(i)[:, 0] - bias(j)[:, 0]
            reg = (eu.pow(2).sum(1) + ei.pow(2).sum(1) + ej.pow(2).sum(1)).mean()
            loss = -torch.nn.functional.logsigmoid(x).mean() + cfg.reg * reg
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += float(loss.detach()) * len(b)
        row: dict[str, float] = {"epoch": float(epoch), "loss": total / len(pu)}
        model = snapshot()
        if early_stop:
            scores = model.score_pairs(ctx.split.user_of_cand, ctx.split.cand)
            ndcg = float(
                np.nanmean(flat_metrics(ctx.split.label, scores, ctx.split.offsets)["ndcg@10"])
            )
            row["val_ndcg@10"] = ndcg
            if ndcg > best[0]:
                best = (ndcg, epoch, model)
        else:
            best = (float("nan"), epoch, model)
        history.append(row)
        if log:
            print(
                f"    [bpr-mf seed {seed}] " + ", ".join(f"{k}={v:.4f}" for k, v in row.items()),
                flush=True,
            )
        if early_stop and epoch - best[1] >= cfg.patience:
            break
    assert best[2] is not None
    info: dict[str, Any] = {
        "config": asdict(cfg),
        "seed": seed,
        "n_pairs": len(pu),
        "n_impression_pairs": int((td.imp_row >= 0).sum()),
        "n_known_users": int(known_user.sum()),
        "n_known_items": len(known_ids),
        "best_epoch": best[1],
        "epochs": history,
        "train_seconds": round(time.perf_counter() - t0, 1),
    }
    return best[2], info


def run(ctx: EvalContext, seed: int, cfg: BPRConfig | None = None) -> BaselineRun:
    model, info = fit(ctx, cfg or BPRConfig(), seed)
    return BaselineRun(
        scores=model.score_pairs(ctx.split.user_of_cand, ctx.split.cand),
        item_scorer=BPRItemScorer(model),
        info=info,
    )
