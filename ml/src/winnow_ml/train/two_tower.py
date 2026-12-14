"""Two-tower training (`winnow train two-tower`, PLAN §8.3).

Examples are the clicks of the training-period impressions. In setting S the user's history is
the History field of the train file (as for every other setting-S model), so a user's tower
input is the same for all of their training clicks and for their val clicks.

Each step takes ``batch`` clicks. Every article in the step (positives, each click's ``K`` hard
negatives from the same impression's skipped candidates, and the users' history items) goes
through the item tower once (``torch.unique``), which is what makes 50-item histories cheap on a
CPU. Loss: `winnow_ml.train.losses.retrieval_loss`.

After each epoch the model is scored on val Recall@100 against the day pool; the best epoch is
kept and training stops when an epoch does not improve it (or after ``epochs``). The best model
is then evaluated on val in full: Recall@K against the day pool and the corpus, and the ranking
metrics on val's candidates (the two-tower score used as a ranker, with seen / new slices).

Outputs: ``models/two_tower/<dataset>/<tag>/model.pt`` (weights + configs),
``item_vectors.npy`` (float32, one row per ``news_idx``) and
``results/metrics/two_tower_<dataset>_<tag>.json``.
"""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray

from winnow_ml.eval.data import Histories, load_histories, n_news_rows, n_users, seen_mask
from winnow_ml.eval.ranking import evaluate_ranking
from winnow_ml.eval.retrieval import ItemScorer, evaluate_retrieval
from winnow_ml.models.baselines.base import EvalContext
from winnow_ml.models.category_clf import load_pred_codes
from winnow_ml.models.towers import TowerConfig, TwoTower
from winnow_ml.train.losses import retrieval_loss

EVAL_CHUNK = 4096
EARLY_STOP_K = 100


@dataclass(frozen=True)
class TrainConfig:
    tau: float = 0.05
    batch: int = 1024
    lr: float = 1e-3
    weight_decay: float = 1e-5
    epochs: int = 5
    patience: int = 1
    hard_negatives: int = 4
    log_q: bool = False
    seed: int = 0
    threads: int = 0  # 0 = torch default
    max_hist: int = 50
    pooling: str = "transformer"
    id_only: bool = False
    item_tower: str = "mlp"
    text_dropout: float = 0.0


def parse_overrides(pairs: list[str], cls: type = TrainConfig) -> dict[str, Any]:
    """``key=value`` strings -> typed fields of the dataclass ``cls`` (default TrainConfig)."""
    types = {f.name: f.type for f in fields(cls)}
    out: dict[str, Any] = {}
    for pair in pairs:
        key, _, raw = pair.partition("=")
        if key not in types:
            raise ValueError(f"unknown setting {key!r}; expected one of {sorted(types)}")
        t = types[key]
        if t in ("bool", bool):
            out[key] = raw.lower() in ("1", "true", "yes")
        elif t in ("int", int):
            out[key] = int(raw)
        elif t in ("float", float):
            out[key] = float(raw)
        else:
            out[key] = raw
    return out


# ---------------------------------------------------------------------- data
@dataclass
class ArticleTable:
    """Item-tower inputs per ``news_idx`` (row 0 is padding)."""

    text: torch.Tensor  # (n, 384) float16
    cat: torch.Tensor  # (n,) int64, 0 = unknown
    sub: torch.Tensor
    id_row: torch.Tensor  # (n,) int64 rows of the ID table; 0 = [UNK] (unseen in train)
    n_cat: int
    n_sub: int
    n_id_rows: int


def article_table(processed: Path, emb: NDArray[np.floating]) -> ArticleTable:
    cat, sub, vocab = load_pred_codes(processed)
    n = n_news_rows(processed)
    if len(emb) < n:
        raise ValueError("text embeddings do not cover every article")
    cat_full = np.zeros(n, dtype=np.int64)
    sub_full = np.zeros(n, dtype=np.int64)
    cat_full[: len(cat)] = cat.astype(np.int64) + 1  # -1 (padding / unknown) -> 0
    sub_full[: len(sub)] = sub.astype(np.int64) + 1
    seen = seen_mask(processed, ("train",))
    seen[0] = False
    id_row = np.zeros(n, dtype=np.int64)
    id_row[seen] = np.arange(1, int(seen.sum()) + 1)
    return ArticleTable(
        text=torch.from_numpy(np.array(emb[:n], dtype=np.float16)),  # a writable copy
        cat=torch.from_numpy(cat_full),
        sub=torch.from_numpy(sub_full),
        id_row=torch.from_numpy(id_row),
        n_cat=len(vocab["category"]),
        n_sub=len(vocab["subcategory"]),
        n_id_rows=int(seen.sum()) + 1,
    )


def history_matrix(hist: Histories, n_user_rows: int, max_hist: int) -> NDArray[np.int64]:
    """(n_users, max_hist) news_idx, newest first, 0-padded."""
    out = np.zeros((n_user_rows, max_hist), dtype=np.int64)
    users = np.flatnonzero(hist.row >= 0)
    r = hist.row[users]
    lo, hi = hist.offsets[r], hist.offsets[r + 1]
    lens = np.minimum(hi - lo, max_hist)
    for k in range(max_hist):  # position k = k-th newest
        has = lens > k
        out[users[has], k] = hist.items[hi[has] - 1 - k]
    return out


@dataclass
class Clicks:
    """Training clicks and, per impression, its skipped candidates
    ``skips[skip_off[i]:skip_off[i + 1]]``."""

    user: NDArray[np.int64]
    item: NDArray[np.int64]
    imp: NDArray[np.int64]
    skip_off: NDArray[np.int64]
    skips: NDArray[np.int64]


def train_clicks(processed: Path, splits: tuple[str, ...] = ("train",)) -> Clicks:
    imps = (
        pl.scan_parquet(processed / "impressions.parquet")
        .filter(pl.col("split").is_in(list(splits)))
        .select("imp_id", "user_idx", "cand_idx", "label")
        .sort("imp_id")
        .collect()
        .with_row_index("imp_row")
    )
    flat = imps.select("imp_row", "user_idx", "cand_idx", "label").explode("cand_idx", "label")
    clicks = flat.filter(pl.col("label") == 1)
    skips = flat.filter(pl.col("label") == 0).sort("imp_row", maintain_order=True)
    counts = np.bincount(skips["imp_row"].to_numpy(), minlength=imps.height)
    return Clicks(
        user=clicks["user_idx"].to_numpy().astype(np.int64),
        item=clicks["cand_idx"].to_numpy().astype(np.int64),
        imp=clicks["imp_row"].to_numpy().astype(np.int64),
        skip_off=np.concatenate([[0], np.cumsum(counts)]).astype(np.int64),
        skips=skips["cand_idx"].to_numpy().astype(np.int64),
    )


def click_log_q(item: NDArray[np.int64], n_rows: int) -> NDArray[np.float32]:
    """log of each article's share of training clicks (its in-batch sampling probability);
    0 for articles that never appear as a positive (never used)."""
    counts = np.bincount(item, minlength=n_rows).astype(np.float64)
    q = counts / counts.sum()
    out = np.zeros(n_rows, dtype=np.float32)
    out[counts > 0] = np.log(q[counts > 0])
    return out


def sample_hard(
    clicks: Clicks, rows: NDArray[np.int64], k: int, rng: np.random.Generator
) -> tuple[NDArray[np.int64], NDArray[np.bool_]]:
    """``k`` skipped candidates of each click's impression, drawn with replacement; a click
    whose impression has no skip gets an all-masked row."""
    imp = clicks.imp[rows]
    lo, n = clicks.skip_off[imp], clicks.skip_off[imp + 1] - clicks.skip_off[imp]
    pick = lo[:, None] + np.floor(rng.random((len(rows), k)) * np.maximum(n, 1)[:, None]).astype(
        np.int64
    )
    mask = np.broadcast_to((n > 0)[:, None], pick.shape).copy()
    ids = np.where(mask, clicks.skips[np.minimum(pick, len(clicks.skips) - 1)], 0)
    return ids, mask


def epoch_batches(
    clicks: Clicks, hist_len: NDArray[np.int64], batch: int, rng: np.random.Generator
) -> list[NDArray[np.int64]]:
    """One epoch of click rows in batches of ``batch``.

    Users are ordered by history length (random order within a length) and each user's clicks
    stay together; the batches are then shuffled. So a batch holds ~``batch / 4`` users of
    similar history length: the user tower runs once per user, on histories trimmed to the
    batch's longest. This costs ~10x less than random batches padded to 50 (MIND-large users
    average 4 clicks and 16 history items). Other clicks of the same user are masked out of a
    row's negatives in the loss."""
    by_user = np.argsort(clicks.user, kind="stable")
    us = clicks.user[by_user]
    starts = np.flatnonzero(np.r_[True, us[1:] != us[:-1]])
    counts = np.diff(np.r_[starts, len(us)])
    uids = us[starts]
    order = np.lexsort((rng.random(len(uids)), hist_len[uids]))
    cnt = counts[order]
    first = np.repeat(starts[order] - np.r_[0, np.cumsum(cnt)[:-1]], cnt)
    rows = by_user[first + np.arange(int(cnt.sum()))]
    chunks = [rows[i : i + batch] for i in range(0, len(rows), batch)]
    return [chunks[i] for i in rng.permutation(len(chunks))]


def trimmed_histories(hist_mat: NDArray[np.int64], users: NDArray[np.int64]) -> NDArray[np.int64]:
    """Histories of ``users`` cut to their longest (at least one column)."""
    h = hist_mat[users]
    width = max(1, int((h > 0).sum(1).max())) if len(h) else 1
    return h[:, :width]


# ---------------------------------------------------------------------- model glue
def item_vectors_for(model: TwoTower, table: ArticleTable, ids: torch.Tensor) -> torch.Tensor:
    return model.item(table.text[ids].float(), table.cat[ids], table.sub[ids], table.id_row[ids])


def batch_vectors(
    model: TwoTower,
    table: ArticleTable,
    pos: torch.Tensor,
    hard: torch.Tensor,
    hist: torch.Tensor,
    user_of_row: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """User vectors (B, d), positive vectors (B, d), hard-negative vectors (B, K, d). ``hist``
    holds one row per distinct user and ``user_of_row`` maps each click to its row (None: one
    history row per click). Every article runs through the item tower once."""
    all_ids = torch.cat([pos, hard.reshape(-1), hist.reshape(-1)])
    uniq, inv = torch.unique(all_ids, return_inverse=True)
    vecs = item_vectors_for(model, table, uniq)
    b, k = hard.shape
    p = vecs[inv[:b]]
    h = vecs[inv[b : b + b * k]].reshape(b, k, vecs.shape[1])
    hv = vecs[inv[b + b * k :]].reshape(hist.shape[0], hist.shape[1], vecs.shape[1])
    u = model.user(hv, hist > 0)
    if user_of_row is not None:
        u = u[user_of_row]
    return u, p, h


@torch.no_grad()
def all_item_vectors(model: TwoTower, table: ArticleTable) -> NDArray[np.float32]:
    model.eval()
    n = len(table.cat)
    out = np.zeros((n, model.cfg.dim), dtype=np.float32)
    for start in range(1, n, EVAL_CHUNK * 4):
        ids = torch.arange(start, min(n, start + EVAL_CHUNK * 4))
        out[start : start + len(ids)] = item_vectors_for(model, table, ids).numpy()
    return out


@torch.no_grad()
def user_vectors(
    model: TwoTower, item_vecs: NDArray[np.float32], hist_mat: NDArray[np.int64], users: NDArray
) -> NDArray[np.float32]:
    model.eval()
    iv = torch.from_numpy(item_vecs)
    out = np.empty((len(users), model.cfg.dim), dtype=np.float32)
    by_len = np.argsort((hist_mat[users] > 0).sum(1), kind="stable")  # trim padding per chunk
    for start in range(0, len(users), EVAL_CHUNK):
        sel = by_len[start : start + EVAL_CHUNK]
        h = torch.from_numpy(trimmed_histories(hist_mat, users[sel]))
        out[sel] = model.user(iv[h], h > 0).numpy()
    return out


class TowerScorer:
    """`ItemScorer` over precomputed user and item vectors."""

    personalized = True

    def __init__(
        self, users: NDArray, user_vecs: NDArray[np.float32], item_vecs: NDArray[np.float32]
    ) -> None:
        self.row = np.full(int(users.max()) + 1, -1, dtype=np.int64)
        self.row[users] = np.arange(len(users))
        self.u = user_vecs
        self.i = item_vecs

    def score(self, users: NDArray[np.int32], items: NDArray[np.int32]) -> NDArray[np.float32]:
        return self.u[self.row[users]] @ self.i[items].T


def pool_recall_by_novelty(
    ctx: EvalContext, scorer: TowerScorer, k: int = EARLY_STOP_K
) -> dict[str, float]:
    """Click-level day-pool Recall@k, overall and split by whether the clicked article was seen
    in training. New articles are what the live app serves, and on MIND-large they are only ~7%
    of val clicks, so the overall number can hide a model that ignores them."""
    from winnow_ml.eval.data import load_pools
    from winnow_ml.eval.retrieval import click_ranks, tiebreak_order

    sd = ctx.split
    pools = load_pools(sd.processed, sd.split)
    tb = tiebreak_order(len(ctx.meta.category))
    clicked = sd.label == 1
    day_of = sd.date[sd.imp_of_cand]
    hits, seen = [], []
    for day, pool in pools.items():
        on = clicked & (day_of == day)
        items = sd.cand[on]
        r = click_ranks(scorer, sd.user_of_cand[on], items, pool, tb)
        hits.append(r < k)
        seen.append(ctx.seen[items])
    h, s = np.concatenate(hits), np.concatenate(seen)
    return {
        f"clicks/recall@{k}": float(h.mean()),
        f"new/recall@{k}": float(h[~s].mean()) if (~s).any() else float("nan"),
        f"seen/recall@{k}": float(h[s].mean()) if s.any() else float("nan"),
        "new_click_share": float((~s).mean()),
    }


def recall_within_novelty(
    ctx: EvalContext, scorer: ItemScorer, k: int = EARLY_STOP_K
) -> dict[str, float]:
    """Recall@k with the day pool split in two: clicks on new articles ranked among the pool's new
    articles only, and clicks on seen articles among its seen articles only. This separates how
    well a model orders each group from any offset it puts between the groups."""
    from winnow_ml.eval.data import load_pools
    from winnow_ml.eval.retrieval import click_ranks, tiebreak_order

    sd = ctx.split
    tb = tiebreak_order(len(ctx.meta.category))
    clicked = sd.label == 1
    day_of = sd.date[sd.imp_of_cand]
    hits: dict[str, list[NDArray[np.bool_]]] = {"new": [], "seen": []}
    sizes: dict[str, list[int]] = {"new": [], "seen": []}
    for day, pool in load_pools(sd.processed, sd.split).items():
        on = clicked & (day_of == day)
        users, items = sd.user_of_cand[on], sd.cand[on]
        for name, want in (("new", False), ("seen", True)):
            sub = pool[ctx.seen[pool] == want]
            pick = ctx.seen[items] == want
            if len(sub) and pick.any():
                hits[name].append(click_ranks(scorer, users[pick], items[pick], sub, tb) < k)
                sizes[name].append(len(sub))
    out: dict[str, float] = {}
    for name in ("new", "seen"):
        h = np.concatenate(hits[name]) if hits[name] else np.zeros(0, dtype=bool)
        out[f"{name}_within/recall@{k}"] = float(h.mean()) if len(h) else float("nan")
        out[f"{name}_within/n_clicks"] = float(len(h))
        out[f"{name}_within/mean_pool_size"] = float(np.mean(sizes[name])) if sizes[name] else 0.0
    return out


def candidate_scores(scorer: TowerScorer, users: NDArray, items: NDArray) -> NDArray[np.float64]:
    out = np.empty(len(items), dtype=np.float64)
    step = 1_000_000
    for s in range(0, len(items), step):
        u = scorer.u[scorer.row[users[s : s + step]]]
        out[s : s + step] = np.einsum("ij,ij->i", u, scorer.i[items[s : s + step]])
    return out


# ---------------------------------------------------------------------- training
@dataclass
class TrainResult:
    model: TwoTower
    item_vecs: NDArray[np.float32]
    history: list[dict[str, float]]
    best_epoch: int
    val: dict[str, Any]
    tower: TowerConfig
    train: TrainConfig
    n_examples: int


def train_two_tower(
    processed: Path,
    emb: NDArray[np.floating],
    cfg: TrainConfig,
    eval_split: str = "val",
    full_eval: bool = True,
    log: bool = True,
    max_steps: int | None = None,
) -> TrainResult:
    """Train with early stopping on ``eval_split`` pool Recall@100. ``max_steps`` caps steps per
    epoch (tests only)."""
    say = print if log else (lambda *_a, **_k: None)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)

    t0 = time.perf_counter()
    table = article_table(processed, emb)
    clicks = train_clicks(processed)
    hist_mat = history_matrix(load_histories(processed, "train"), n_users(processed), cfg.max_hist)
    log_q = torch.from_numpy(click_log_q(clicks.item, len(table.cat)))
    tower = TowerConfig(
        text_dim=int(table.text.shape[1]),
        n_cat=table.n_cat,
        n_sub=table.n_sub,
        max_hist=cfg.max_hist,
        pooling=cfg.pooling,
        id_only=cfg.id_only,
        item_tower=cfg.item_tower,
        text_dropout=cfg.text_dropout,
        n_items=table.n_id_rows,
    )
    model = TwoTower(tower)
    ctx = EvalContext(processed, eval_split, emb=emb)
    eval_users = np.unique(ctx.split.user_idx).astype(np.int64)
    eval_hist = (
        hist_mat
        if eval_split != "test"
        else history_matrix(load_histories(processed, "test"), n_users(processed), cfg.max_hist)
    )
    hist_len = (hist_mat > 0).sum(1).astype(np.int64)
    n = len(clicks.item)
    steps_per_epoch = math.ceil(n / cfg.batch)
    if max_steps is not None:
        steps_per_epoch = min(steps_per_epoch, max_steps)
    total = steps_per_epoch * cfg.epochs
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + math.cos(math.pi * min(s, total) / total))
    )
    say(
        f"[two-tower] {n:,} clicks, {steps_per_epoch} steps/epoch, {len(eval_users):,} "
        f"{eval_split} users; loaded in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )

    history: list[dict[str, float]] = []
    best, best_epoch, best_state, bad = -1.0, -1, None, 0
    for epoch in range(cfg.epochs):
        model.train()
        batches = epoch_batches(clicks, hist_len, cfg.batch, rng)
        t_ep, loss_sum = time.perf_counter(), 0.0
        for step in range(steps_per_epoch):
            rows = batches[step]
            pos = torch.from_numpy(clicks.item[rows])
            uniq_users, user_inv = np.unique(clicks.user[rows], return_inverse=True)
            hist = torch.from_numpy(trimmed_histories(hist_mat, uniq_users))
            row_user = torch.from_numpy(user_inv.astype(np.int64))
            if cfg.hard_negatives:
                hids, hmask = sample_hard(clicks, rows, cfg.hard_negatives, rng)
                hard, hard_mask = torch.from_numpy(hids), torch.from_numpy(hmask)
            else:
                hard = torch.zeros((len(rows), 0), dtype=torch.int64)
                hard_mask = torch.zeros((len(rows), 0), dtype=torch.bool)
            u, p, h = batch_vectors(model, table, pos, hard, hist, row_user)
            loss = retrieval_loss(
                u,
                p,
                pos,
                log_q[pos] if cfg.log_q else None,
                cfg.tau,
                h if cfg.hard_negatives else None,
                hard_mask if cfg.hard_negatives else None,
                row_user,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()  # pyright: ignore[reportUnknownMemberType]
            opt.step()
            sched.step()
            loss_sum += loss.item()
            if log and step and step % 500 == 0:
                rate = step * cfg.batch / (time.perf_counter() - t_ep)
                say(
                    f"  epoch {epoch + 1} step {step}/{steps_per_epoch} loss {loss_sum / (step + 1):.4f} ({rate:,.0f} clicks/s)",
                    flush=True,
                )
        t_train = time.perf_counter() - t_ep
        item_vecs = all_item_vectors(model, table)
        uv = user_vectors(model, item_vecs, eval_hist, eval_users)
        scorer = TowerScorer(eval_users, uv, item_vecs)
        rec = evaluate_retrieval(ctx.split, scorer, ctx.meta, ks=(EARLY_STOP_K,), sets=("pool",))
        r100 = rec[f"pool/recall@{EARLY_STOP_K}"]
        nov = pool_recall_by_novelty(ctx, scorer)
        row = {
            "epoch": epoch + 1,
            "loss": loss_sum / steps_per_epoch,
            f"{eval_split}_pool_recall@{EARLY_STOP_K}": r100,
            f"{eval_split}_pool_new_recall@{EARLY_STOP_K}": nov[f"new/recall@{EARLY_STOP_K}"],
            f"{eval_split}_pool_seen_recall@{EARLY_STOP_K}": nov[f"seen/recall@{EARLY_STOP_K}"],
            "train_seconds": round(t_train, 1),
            "eval_seconds": round(time.perf_counter() - t_ep - t_train, 1),
            "clicks_per_second": round(steps_per_epoch * cfg.batch / t_train, 1),
        }
        history.append(row)
        say(
            f"  epoch {epoch + 1}: loss {row['loss']:.4f}, {eval_split} pool recall@100 {r100:.4f} "
            f"(new {nov['new/recall@100']:.4f}, seen {nov['seen/recall@100']:.4f}; "
            f"{t_train:.0f}s train, {row['eval_seconds']:.0f}s eval)",
            flush=True,
        )
        if r100 > best:
            best, best_epoch, bad = r100, epoch + 1, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad > cfg.patience - 1:
                break

    assert best_state is not None
    model.load_state_dict(best_state)
    item_vecs = all_item_vectors(model, table)
    val: dict[str, Any] = {}
    if full_eval:
        t1 = time.perf_counter()
        uv = user_vectors(model, item_vecs, eval_hist, eval_users)
        scorer = TowerScorer(eval_users, uv, item_vecs)
        sd = ctx.split
        scores = candidate_scores(
            scorer, sd.user_of_cand.astype(np.int64), sd.cand.astype(np.int64)
        )
        val["ranking"] = evaluate_ranking(sd, scores, ctx.seen, ctx.meta).flat()
        val["retrieval"] = evaluate_retrieval(sd, scorer, ctx.meta)
        val["pool_by_novelty"] = pool_recall_by_novelty(ctx, scorer)
        val["pool_by_novelty"].update(recall_within_novelty(ctx, scorer))
        val["seconds"] = round(time.perf_counter() - t1, 1)
        say(
            f"[two-tower] best epoch {best_epoch}: "
            + ", ".join(
                f"{k}={val['retrieval'][k]:.4f}" for k in ("pool/recall@100", "corpus/recall@100")
            )
            + f", nDCG@10={val['ranking']['ndcg@10']:.4f}",
            flush=True,
        )
    return TrainResult(model, item_vecs, history, best_epoch, val, tower, cfg, n)


def save_result(res: TrainResult, model_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": res.model.state_dict(),
            "tower": res.tower.to_dict(),
            "train": asdict(res.train),
            "best_epoch": res.best_epoch,
        },
        model_dir / "model.pt",
    )
    np.save(model_dir / "item_vectors.npy", res.item_vecs)


def load_model(model_dir: Path) -> tuple[TwoTower, NDArray[np.float32]]:
    """The saved model (eval mode) and its item vectors."""
    ckpt = torch.load(model_dir / "model.pt", weights_only=True)
    model = TwoTower(TowerConfig(**ckpt["tower"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, np.load(model_dir / "item_vectors.npy")


def split_user_vectors(
    processed: Path,
    model: TwoTower,
    item_vecs: NDArray[np.float32],
    split: str,
    n: int | None = None,
    seed: int = 0,
) -> tuple[NDArray[np.int64], NDArray[np.float32]]:
    """User vectors of ``split``'s users (a seeded sample of ``n`` if given), from the History
    field that split reads."""
    from winnow_ml.eval.data import history_src, load_split

    users = np.unique(load_split(processed, split).user_idx).astype(np.int64)
    if n is not None and n < len(users):
        users = np.sort(np.random.default_rng(seed).choice(users, n, replace=False))
    hist = load_histories(processed, history_src(split))
    hm = history_matrix(hist, n_users(processed), model.cfg.max_hist)
    return users, user_vectors(model, item_vecs, hm, users)


def result_json(res: TrainResult, dataset: str, tag: str, seconds: float) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "tag": tag,
        "train_config": asdict(res.train),
        "tower_config": res.tower.to_dict(),
        "n_train_clicks": res.n_examples,
        "n_parameters": sum(p.numel() for p in res.model.parameters()),
        "best_epoch": res.best_epoch,
        "epochs": res.history,
        "val": res.val,
        "seconds": round(seconds, 1),
    }


def with_overrides(cfg: TrainConfig, overrides: dict[str, Any]) -> TrainConfig:
    return replace(cfg, **overrides)
