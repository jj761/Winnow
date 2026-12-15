"""Ranker training (`winnow train ranker`, PLAN §8.5).

Data:

* **groups:** every training click with the impression it came from becomes one group, the click
  in column 0 plus up to K non-clicks of the same impression (fresh each epoch; distinct when
  the impression has at least K, padded and masked otherwise). Impressions without a non-click
  give no group.
* **dense features:** the M3 feature table of the setting (train's table is shared by S and O),
  aligned to the split's candidate rows, transformed and standardized with train statistics.
  A missing value takes the feature's default and sets that feature's missing indicator.
* **histories:** the History field of the split (setting S), newest first, at most the towers'
  ``max_hist``.

The towers start from a trained two-tower model and are fine-tuned at ``tower_lr_mult`` times
the learning rate (or frozen). Batches are sorted by history length like the two-tower's, and
each distinct user in a batch runs through the user tower once.

After each epoch the whole eval split is scored and early stopping reads nDCG@10. On the best
epoch the val logits are calibrated (temperature or Platt, whichever has the lower log loss);
ECE is reported uncalibrated, calibrated in-sample, and 2-fold cross-fitted over users.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from numpy.typing import NDArray

from winnow_core.features.spec import STATE_FEATURE_NAMES
from winnow_ml.eval.calibration import ece
from winnow_ml.eval.data import (
    SplitData,
    history_src,
    load_histories,
    load_split,
    n_users,
    seen_mask,
)
from winnow_ml.eval.ranking import evaluate_ranking
from winnow_ml.features.build import _transform, features_dir, split_dir
from winnow_ml.models.calibration import Calibrator, fit_best, fit_platt, fit_temperature
from winnow_ml.models.ranker import (
    Ranker,
    RankerConfig,
    ranker_from_two_tower,
    set_towers_trainable,
)
from winnow_ml.models.towers import TowerConfig
from winnow_ml.train.losses import ranker_loss
from winnow_ml.train.two_tower import (
    ArticleTable,
    article_table,
    history_matrix,
    item_vectors_for,
    load_model,
    trimmed_histories,
)

EVAL_BUDGET = 60_000  # candidates x history positions per scoring chunk (memory bound)


@dataclass(frozen=True)
class RankerTrainConfig:
    setting: str = "S"
    negatives: int = 4
    batch: int = 512
    lr: float = 1e-3
    tower_lr_mult: float = 0.1
    weight_decay: float = 1e-5
    epochs: int = 4
    patience: int = 1
    bce_weight: float = 0.5
    seed: int = 0
    threads: int = 0
    freeze_towers: bool = False
    attention: bool = True
    dcn: bool = True
    dense: bool = True


# ---------------------------------------------------------------------- dense features
def candidate_rows(
    sd: SplitData, imp_id: NDArray[np.int64], pos: NDArray[np.integer]
) -> NDArray[np.int64]:
    """Row in ``sd``'s flat candidate arrays of each (impression id, position) pair."""
    order = np.argsort(sd.imp_id, kind="stable")
    k = np.searchsorted(sd.imp_id[order], imp_id)
    if (k >= len(order)).any() or (sd.imp_id[order[np.minimum(k, len(order) - 1)]] != imp_id).any():
        raise ValueError("feature table holds impressions the split does not")
    imp = order[k]
    n = np.diff(sd.offsets)[imp]
    if (pos < 0).any() or (pos >= n).any():
        raise ValueError("feature table positions out of range")
    return sd.offsets[imp] + pos.astype(np.int64)


def dense_names(processed: Path) -> list[str]:
    """Dense input columns: every feature, then a missing indicator for each feature that is
    ever missing in train (the others would be constant zero)."""
    norm = json.loads((features_dir(processed) / "norm.json").read_text(encoding="utf-8"))
    missing = [f"{n}_missing" for n in STATE_FEATURE_NAMES if float(norm[n]["nan_rate"]) > 0]
    return [*STATE_FEATURE_NAMES, *missing]


def dense_block(
    raw: NDArray[np.float64], norm: dict[str, Any], names: list[str]
) -> NDArray[np.float32]:
    """Model inputs from raw state features (columns in ``STATE_FEATURE_NAMES`` order, NaN =
    missing): standardized values (missing -> the feature's default), then the indicators."""
    col = {n: j for j, n in enumerate(names)}
    block = np.zeros((len(raw), len(names)), dtype=np.float32)
    for k, name in enumerate(STATE_FEATURE_NAMES):
        st = norm[name]
        x = raw[:, k]
        miss = np.isnan(x)
        x = np.where(miss, float(st["default"]), x)
        block[:, col[name]] = (_transform(x, str(st["transform"])) - float(st["mean"])) / float(
            st["std"]
        )
        if f"{name}_missing" in col:
            block[:, col[f"{name}_missing"]] = miss
    return block


def _cache_key(processed: Path, d: Path) -> str:
    h = hashlib.sha256((features_dir(processed) / "norm.json").read_bytes())
    for part in sorted(d.glob("part-*.parquet")):
        st = part.stat()
        h.update(f"{part.name}:{st.st_size}:{st.st_mtime_ns}".encode())
    return h.hexdigest()


def dense_matrix(
    processed: Path, setting: str, split: str, sd: SplitData, cache: bool = True
) -> NDArray[np.float16]:
    """(n_candidates, len(dense_names)) float16 in ``sd``'s candidate order: standardized
    features (a missing value takes the feature's default), then the missing indicators.

    With ``cache`` the matrix is written once to ``<processed>/ranker_cache/`` and memory-mapped
    (MIND-large train is ~2.6 GB); the cache is rebuilt when norm.json or the table changes."""
    d = split_dir(processed, setting, split)
    if not (d / "_SUCCESS").exists():
        raise FileNotFoundError(f"no complete feature table at {d}; run `winnow features build`")
    norm = json.loads((features_dir(processed) / "norm.json").read_text(encoding="utf-8"))
    names = dense_names(processed)
    shape = (len(sd.cand), len(names))
    key = _cache_key(processed, d)
    stem = "train" if split == "train" else f"{setting}_{split}"
    path = processed / "ranker_cache" / f"dense_{stem}.npy"
    meta = path.with_suffix(".json")
    if cache and path.exists() and meta.exists():
        m = json.loads(meta.read_text(encoding="utf-8"))
        if m.get("key") == key and tuple(m.get("shape", ())) == shape:
            return np.load(path, mmap_mode="r")
    if cache:
        path.parent.mkdir(parents=True, exist_ok=True)
        out: NDArray[np.float16] = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.float16, shape=shape
        )
    else:
        out = np.zeros(shape, dtype=np.float16)
    filled = np.zeros(len(sd.cand), dtype=bool)
    for part in sorted(d.glob("part-*.parquet")):
        df = pl.read_parquet(part, columns=["imp_id", "pos", *STATE_FEATURE_NAMES])
        rows = candidate_rows(sd, df["imp_id"].to_numpy(), df["pos"].to_numpy())
        order = np.argsort(rows)  # write rows in increasing order (memmap friendly)
        rows = rows[order]
        raw = np.column_stack(
            [df[name].to_numpy().astype(np.float64)[order] for name in STATE_FEATURE_NAMES]
        )
        out[rows] = dense_block(raw, norm, names).astype(np.float16)
        filled[rows] = True
    if not filled.all():
        raise ValueError(f"feature table {d} misses {int((~filled).sum())} candidates")
    if cache:
        assert isinstance(out, np.memmap)
        out.flush()
        del out
        meta.write_text(
            json.dumps({"key": key, "shape": list(shape), "names": names}), encoding="utf-8"
        )
        return np.load(path, mmap_mode="r")
    return out


# ---------------------------------------------------------------------- groups
@dataclass
class GroupIndex:
    """Training clicks that can form a group, and the non-click rows of their impressions."""

    click_row: NDArray[np.int64]  # flat candidate row of each click
    click_imp: NDArray[np.int64]  # impression of each click
    neg_rows: NDArray[np.int64]  # non-click rows, grouped by impression
    neg_off: NDArray[np.int64]  # (n_imp + 1) offsets into neg_rows


def group_index(sd: SplitData) -> GroupIndex:
    imp = sd.imp_of_cand
    click = sd.label == 1
    neg_rows = np.flatnonzero(~click).astype(np.int64)
    neg_off = np.zeros(sd.n_imp + 1, dtype=np.int64)
    np.cumsum(np.bincount(imp[~click], minlength=sd.n_imp), out=neg_off[1:])
    click_row = np.flatnonzero(click).astype(np.int64)
    click_imp = imp[click_row]
    keep = np.diff(neg_off)[click_imp] > 0
    return GroupIndex(click_row[keep], click_imp[keep], neg_rows, neg_off)


def sample_groups(gi: GroupIndex, k: int, rng: np.random.Generator) -> NDArray[np.int64]:
    """(n_clicks, 1 + k) candidate rows: the click, then k non-clicks of its impression, -1 for
    padding. Non-clicks are shuffled within each impression and each click reads k consecutive
    ones from a random start, so they are distinct whenever the impression has k or more."""
    n_imp = len(gi.neg_off) - 1
    counts = np.diff(gi.neg_off)
    imp_of_neg = np.repeat(np.arange(n_imp), counts)
    shuffled = gi.neg_rows[np.lexsort((rng.random(len(gi.neg_rows)), imp_of_neg))]
    n = counts[gi.click_imp]
    start = rng.integers(0, np.iinfo(np.int64).max, len(n)) % n
    j = np.arange(k)[None, :]
    idx = gi.neg_off[gi.click_imp][:, None] + (start[:, None] + j) % n[:, None]
    neg = np.where(j < n[:, None], shuffled[idx], -1)
    return np.concatenate([gi.click_row[:, None], neg], axis=1)


def epoch_order(
    user_of_group: NDArray[np.int64],
    hist_len: NDArray[np.int64],
    batch: int,
    rng: np.random.Generator,
) -> list[NDArray[np.int64]]:
    """Group indices in batches of ``batch``: sorted by the user's history length (random within
    a length, a user's groups together), batches shuffled."""
    key = rng.random(int(user_of_group.max()) + 1)[user_of_group]
    order = np.lexsort((key, hist_len[user_of_group]))
    batches = [order[s : s + batch] for s in range(0, len(order), batch)]
    rng.shuffle(batches)  # type: ignore[arg-type]
    return batches


# ---------------------------------------------------------------------- forward helpers
@dataclass
class SplitInputs:
    sd: SplitData
    dense: NDArray[np.float16]
    hist: NDArray[np.int64]  # (n_users, max_hist) news_idx, newest first


def split_inputs(processed: Path, setting: str, split: str, max_hist: int) -> SplitInputs:
    sd = load_split(processed, split)
    dense = dense_matrix(processed, setting, split, sd)
    hm = history_matrix(load_histories(processed, history_src(split)), n_users(processed), max_hist)
    return SplitInputs(sd, dense, hm)


def forward_rows(
    model: Ranker,
    table: ArticleTable,
    data: SplitInputs,
    users: NDArray[np.int64],
    rows: NDArray[np.int64],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Logits (b, g), attention (b, g, L) and the validity mask (b, g) for ``rows`` (b, g)
    candidate rows (-1 = padding) of users ``users`` (b,)."""
    valid_np = rows >= 0
    safe = np.where(valid_np, rows, 0)
    cand_ids = torch.from_numpy(data.sd.cand[safe].astype(np.int64))
    uniq_users, uinv = np.unique(users, return_inverse=True)
    hist = torch.from_numpy(trimmed_histories(data.hist, uniq_users))
    all_ids = torch.cat([cand_ids.reshape(-1), hist.reshape(-1)])
    uniq, inv = torch.unique(all_ids, return_inverse=True)
    vecs = item_vectors_for(model.towers, table, uniq)
    vecs = torch.cat([torch.zeros(1, vecs.shape[1]), vecs])  # row 0: padding stays zero
    inv = torch.where(all_ids > 0, inv + 1, 0)
    n_c = cand_ids.numel()
    cand = vecs[inv[:n_c]].reshape(*cand_ids.shape, -1)
    hist_vecs = vecs[inv[n_c:]].reshape(*hist.shape, -1)
    mask = hist > 0
    u = model.towers.user(hist_vecs, mask)
    ui = torch.from_numpy(uinv)
    dense = torch.from_numpy(np.asarray(data.dense[safe], dtype=np.float32))
    logits, att = model(
        u[ui], hist_vecs[ui], mask[ui], cand, dense, table.cat[cand_ids], table.sub[cand_ids]
    )
    return logits, att, torch.from_numpy(valid_np)


@torch.no_grad()
def score_split(model: Ranker, table: ArticleTable, data: SplitInputs) -> NDArray[np.float32]:
    """Logit of every candidate of the split, impressions grouped by candidate count."""
    model.eval()
    sd = data.sd
    n_c = np.diff(sd.offsets)
    hist_len = (data.hist[sd.user_idx] > 0).sum(1)
    order = np.lexsort((hist_len, n_c))
    out = np.empty(len(sd.cand), dtype=np.float32)
    s = 0
    while s < len(order):
        g, length = int(n_c[order[s]]), max(int(hist_len[order[s]]), 1)
        e = s + 1
        while e < len(order):  # grow while (count x max candidates x max history) fits
            g2 = max(g, int(n_c[order[e]]))
            l2 = max(length, int(hist_len[order[e]]), 1)
            if (e + 1 - s) * g2 * l2 > EVAL_BUDGET:
                break
            g, length, e = g2, l2, e + 1
        imps = order[s:e]
        j = np.arange(g)[None, :]
        rows = np.where(j < n_c[imps][:, None], sd.offsets[imps][:, None] + j, -1)
        logits, _, valid = forward_rows(
            model, table, data, sd.user_idx[imps].astype(np.int64), rows
        )
        out[rows[valid.numpy()]] = logits[valid].numpy()
        s = e
    return out


# ---------------------------------------------------------------------- calibration report
def calibration_report(
    logits: NDArray[np.floating],
    labels: NDArray[np.integer],
    users: NDArray[np.integer],
    seed: int = 0,
) -> tuple[Calibrator, dict[str, Any]]:
    """The calibrator fitted on all of ``logits`` and its ECE: in-sample, and 2-fold cross-fitted
    over users (each half calibrated by the other half's fit)."""
    cal = fit_best(logits, labels)
    raw = 1.0 / (1.0 + np.exp(-np.asarray(logits, dtype=np.float64)))
    rng = np.random.default_rng(seed)
    fold = rng.integers(0, 2, int(users.max()) + 1)[users]
    cross = np.empty(len(logits), dtype=np.float64)
    for f in (0, 1):
        fit = fold != f
        c = (
            fit_platt(logits[fit], labels[fit])
            if cal.kind == "platt"
            else fit_temperature(logits[fit], labels[fit])
        )
        cross[fold == f] = c(logits[fold == f])
    report = {
        "calibrator": cal.to_dict(),
        "click_rate": float(np.mean(labels)),
        "ece_uncalibrated": ece(raw, labels),
        "ece_temperature": ece(fit_temperature(logits, labels)(logits), labels),
        "ece_platt": ece(fit_platt(logits, labels)(logits), labels),
        "ece_calibrated": ece(cal(logits), labels),
        "ece_cross_fitted": ece(cross, labels),
    }
    return cal, report


# ---------------------------------------------------------------------- training
@dataclass
class RankerResult:
    model: Ranker
    calibrator: Calibrator
    history: list[dict[str, float]]
    best_epoch: int
    val: dict[str, Any]
    cfg: RankerTrainConfig
    rcfg: RankerConfig
    n_groups: int
    val_logits: NDArray[np.float32]
    dense_names: list[str]


def train_ranker(
    processed: Path,
    emb: NDArray[np.floating],
    two_tower_dir: Path,
    cfg: RankerTrainConfig,
    eval_split: str = "val",
    log: bool = True,
    max_steps: int | None = None,
) -> RankerResult:
    say = print if log else (lambda *_a, **_k: None)
    if cfg.threads:
        torch.set_num_threads(cfg.threads)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    t0 = time.perf_counter()

    two_tower, _ = load_model(two_tower_dir)
    table = article_table(processed, emb)
    max_hist = two_tower.cfg.max_hist
    train = split_inputs(processed, cfg.setting, "train", max_hist)
    val = split_inputs(processed, cfg.setting, eval_split, max_hist)
    rcfg = RankerConfig(
        n_dense=train.dense.shape[1],
        n_cat=table.n_cat,
        n_sub=table.n_sub,
        attention=cfg.attention,
        dcn=cfg.dcn,
        dense=cfg.dense,
    )
    model = ranker_from_two_tower(rcfg, two_tower)
    set_towers_trainable(model, not cfg.freeze_towers)
    groups = [{"params": model.head_parameters(), "lr": cfg.lr}]
    if not cfg.freeze_towers:
        groups.append({"params": model.tower_parameters(), "lr": cfg.lr * cfg.tower_lr_mult})
    opt = torch.optim.AdamW(groups, weight_decay=cfg.weight_decay)

    gi = group_index(train.sd)
    user_of_group = train.sd.user_of_cand[gi.click_row].astype(np.int64)
    hist_len = (train.hist > 0).sum(1)
    steps_per_epoch = -(-len(gi.click_row) // cfg.batch)
    total = cfg.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(s, total) / total))
    )
    say(
        f"[ranker] {len(gi.click_row):,} groups, {steps_per_epoch} steps/epoch, "
        f"{val.sd.n_imp:,} {eval_split} impressions; loaded in {time.perf_counter() - t0:.0f}s",
        flush=True,
    )

    history: list[dict[str, float]] = []
    best, best_epoch, bad, best_state = -1.0, 0, 0, copy.deepcopy(model.state_dict())
    step = 0
    for epoch in range(cfg.epochs):
        model.train()
        rows_all = sample_groups(gi, cfg.negatives, rng)
        t_ep, losses = time.perf_counter(), []
        for b in epoch_order(user_of_group, hist_len, cfg.batch, rng):
            logits, _, valid = forward_rows(model, table, train, user_of_group[b], rows_all[b])
            loss, lw, bce = ranker_loss(logits, valid, cfg.bce_weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            losses.append((loss.item(), lw.item(), bce.item()))
            step += 1
            if max_steps is not None and step >= max_steps:
                break
        t_train = time.perf_counter() - t_ep
        scores = score_split(model, table, val)
        ndcg = evaluate_ranking(val.sd, scores).overall["ndcg@10"]
        arr = np.array(losses)
        row = {
            "epoch": epoch + 1,
            "loss": float(arr[:, 0].mean()),
            "listwise": float(arr[:, 1].mean()),
            "bce": float(arr[:, 2].mean()),
            f"{eval_split}_ndcg@10": ndcg,
            "train_seconds": round(t_train, 1),
            "eval_seconds": round(time.perf_counter() - t_ep - t_train, 1),
        }
        history.append(row)
        say(
            f"  epoch {epoch + 1}: loss {row['loss']:.4f} (listwise {row['listwise']:.4f}, "
            f"bce {row['bce']:.4f}), {eval_split} nDCG@10 {ndcg:.4f} "
            f"({t_train:.0f}s train, {row['eval_seconds']:.0f}s eval)",
            flush=True,
        )
        if ndcg > best:
            best, best_epoch, bad = ndcg, epoch + 1, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            bad += 1
            if bad >= cfg.patience:
                break
        if max_steps is not None and step >= max_steps:
            break

    model.load_state_dict(best_state)
    logits = score_split(model, table, val)
    rank = evaluate_ranking(val.sd, logits, seen=seen_mask(processed))
    labels = val.sd.label.astype(np.int64)
    cal, cal_report = calibration_report(
        logits, labels, val.sd.user_of_cand.astype(np.int64), cfg.seed
    )
    say(
        f"[ranker] best epoch {best_epoch}: nDCG@10 {rank.overall['ndcg@10']:.4f}, "
        f"AUC {rank.overall['auc']:.4f}, ECE {cal_report['ece_uncalibrated']:.4f} -> "
        f"{cal_report['ece_calibrated']:.4f} ({cal.kind}; cross-fitted "
        f"{cal_report['ece_cross_fitted']:.4f})",
        flush=True,
    )
    return RankerResult(
        model=model,
        calibrator=cal,
        history=history,
        best_epoch=best_epoch,
        val={"ranking": rank.flat(), "calibration": cal_report},
        cfg=cfg,
        rcfg=rcfg,
        n_groups=len(gi.click_row),
        val_logits=logits,
        dense_names=dense_names(processed),
    )


def save_ranker(res: RankerResult, model_dir: Path, two_tower_dir: Path) -> None:
    model_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": res.model.state_dict(),
            "ranker": res.rcfg.to_dict(),
            "tower": res.model.towers.cfg.to_dict(),
            "train": asdict(res.cfg),
            "calibrator": res.calibrator.to_dict(),
            "dense_names": res.dense_names,
            "two_tower": two_tower_dir.name,
            "best_epoch": res.best_epoch,
        },
        model_dir / "model.pt",
    )


def load_ranker(model_dir: Path) -> tuple[Ranker, Calibrator, dict[str, Any]]:
    """The saved ranker (eval mode), its calibrator and the raw checkpoint metadata."""
    ckpt = torch.load(model_dir / "model.pt", weights_only=True)
    rc = dict(ckpt["ranker"])
    rc["mlp"] = tuple(rc["mlp"])
    model = Ranker(RankerConfig(**rc), TowerConfig(**ckpt["tower"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, Calibrator(**ckpt["calibrator"]), ckpt


def result_json(
    res: RankerResult, dataset: str, tag: str, two_tower_tag: str, seconds: float
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "tag": tag,
        "setting": res.cfg.setting,
        "two_tower": two_tower_tag,
        "train_config": asdict(res.cfg),
        "ranker_config": res.rcfg.to_dict(),
        "dense_names": res.dense_names,
        "n_groups": res.n_groups,
        "n_parameters": sum(p.numel() for p in res.model.parameters()),
        "best_epoch": res.best_epoch,
        "epochs": res.history,
        "val": res.val,
        "seconds": round(seconds, 1),
    }


def with_overrides(cfg: RankerTrainConfig, overrides: dict[str, Any]) -> RankerTrainConfig:
    return replace(cfg, **overrides)
