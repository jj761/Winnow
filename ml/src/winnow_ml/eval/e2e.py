"""`winnow eval e2e`: the whole offline pipeline, retrieval -> ranker -> re-ranker.

For every impression of the split, the two-tower model retrieves the top ``K`` articles of that
day's pool for the user (exact inner-product search; the ANN index returns ~96% of the same top
500). The ranker then scores all ``K`` with as-of features computed for exactly those articles
at the impression's time, by the same replay that built the feature tables (``feature_cands``
hook), and the re-ranker reorders the top ``TOP`` by calibrated probability. Metrics over the
impressions with at least one click, against that impression's clicked articles:

* ``retrieval/recall@K``: share of clicks among the ``K`` retrieved;
* ``recall@10`` and ``hit@10`` (at least one click in the top 10) for the retrieval order, the
  ranker order and the re-ranked order.

``recall@10`` of the retrieval order equals the two-tower's day-pool Recall@10 from the
retrieval evaluation, so the stages are comparable with every baseline's day-pool numbers.

Row-level intermediates (retrieved ids, the dense features of every retrieved article, logits)
live under ``data/processed/<dataset>/e2e/<split>/`` and are never committed.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from winnow_core.rerank import RerankConfig
from winnow_ml.data.datasets import get_dataset
from winnow_ml.data.embed import load_embeddings
from winnow_ml.eval.data import SplitData, load_pools, load_split
from winnow_ml.eval.guard import require_unlocked
from winnow_ml.paths import models_dir, repo_root
from winnow_ml.util import write_json

K = 500
TOP = 50
USER_BLOCK = 2048
CHUNK = 20_000


def chosen_lambda(dataset: str, ranker_tag: str) -> float:
    """The re-ranker lambda chosen on val for this ranker, as recorded in config/rerank.yaml."""
    import yaml

    cfg = yaml.safe_load((repo_root() / "config" / "rerank.yaml").read_text(encoding="utf-8"))
    try:
        return float(cfg["lambda"][dataset][ranker_tag])
    except KeyError:
        raise KeyError(
            f"no lambda for {dataset}/{ranker_tag} in config/rerank.yaml: run "
            "`winnow eval rerank` on val and record the chosen value"
        ) from None


def e2e_dir(processed: Path, split: str) -> Path:
    return processed / "e2e" / split


def retrieve(
    processed: Path, two_tower: str, dataset: str, split: str, k: int = K
) -> NDArray[np.int32]:
    """(n_impressions, k) news_idx, best first, from the impression day's pool."""
    from winnow_ml.train.two_tower import load_model, split_user_vectors

    path = e2e_dir(processed, split) / f"retrieved_{two_tower}_{k}.npy"
    if path.exists():
        return np.load(path, mmap_mode="r")
    path.parent.mkdir(parents=True, exist_ok=True)
    sd = load_split(processed, split)
    model, iv = load_model(models_dir() / "two_tower" / dataset / two_tower)
    users, uv = split_user_vectors(processed, model, iv, split)
    row_of = {int(u): i for i, u in enumerate(users.tolist())}
    pools = load_pools(processed, split)
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.int32, shape=(sd.n_imp, k))
    days = sd.date
    for day, pool in pools.items():
        imps = np.flatnonzero(days == day)
        if len(imps) == 0:
            continue
        if len(pool) < k:
            raise ValueError(f"day pool of {day} has {len(pool)} articles, fewer than k={k}")
        pv = iv[pool]
        u_of_imp = sd.user_idx[imps]
        uniq, inv = np.unique(u_of_imp, return_inverse=True)
        rows = np.array([row_of[int(u)] for u in uniq.tolist()])
        top_of_user = np.empty((len(uniq), k), dtype=np.int32)
        for s in range(0, len(uniq), USER_BLOCK):
            sc = uv[rows[s : s + USER_BLOCK]] @ pv.T
            part = np.argpartition(-sc, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(sc, part, axis=1), axis=1, kind="stable")
            top_of_user[s : s + USER_BLOCK] = pool[np.take_along_axis(part, order, axis=1)]
        out[imps] = top_of_user[inv]
    out.flush()
    del out
    return np.load(path, mmap_mode="r")


def retrieved_split(sd: SplitData, retrieved: NDArray[np.int32]) -> SplitData:
    """A SplitData whose candidates are the retrieved articles (label 1 = clicked in the
    impression)."""
    n, k = retrieved.shape
    cand = np.ascontiguousarray(retrieved).reshape(-1)
    label = np.zeros(n * k, dtype=np.int8)
    clicked = sd.label == 1
    imp = sd.imp_of_cand[clicked]
    items = sd.cand[clicked]
    for s in range(0, len(imp), CHUNK):
        ii, it = imp[s : s + CHUNK], items[s : s + CHUNK]
        eq = np.asarray(retrieved[ii]) == it[:, None]
        found = eq.any(axis=1)
        pos = eq.argmax(axis=1)
        label[ii[found].astype(np.int64) * k + pos[found]] = 1
    return SplitData(
        processed=sd.processed,
        split=sd.split,
        imp_id=sd.imp_id,
        user_idx=sd.user_idx,
        time=sd.time,
        offsets=np.arange(n + 1, dtype=np.int64) * k,
        cand=cand.astype(np.int32),
        label=label,
    )


def retrieved_dense(
    processed: Path, setting: str, split: str, retrieved: NDArray[np.int32], tag: str
) -> NDArray[np.float16]:
    """Dense ranker inputs of every retrieved article at its impression's time (cached)."""
    from winnow_ml.features.build import features_dir, load_world, replay
    from winnow_ml.train.ranker import dense_block, dense_names

    n, k = retrieved.shape
    names = dense_names(processed)
    path = e2e_dir(processed, split) / f"dense_{setting}_{tag}.npy"
    done = path.with_suffix(".done")
    if path.exists() and done.exists():
        return np.load(path, mmap_mode="r")
    norm = json.loads((features_dir(processed) / "norm.json").read_text(encoding="utf-8"))
    out = np.lib.format.open_memmap(path, mode="w+", dtype=np.float16, shape=(n * k, len(names)))
    written = np.zeros(n, dtype=bool)

    def cands(s: str, j: int) -> NDArray[np.int64] | None:
        return retrieved[j].astype(np.int64) if s == split else None

    def sink(s: str, j: int, feats: NDArray[np.float64]) -> None:
        out[j * k : (j + 1) * k] = dense_block(feats, norm, names).astype(np.float16)
        written[j] = True

    world = load_world(processed)
    emb = np.asarray(load_embeddings(processed), dtype=np.float32)
    replay(
        world,
        setting,
        emb,
        sink,
        train=False,
        log=lambda m: print(m, flush=True),
        feature_cands=cands,
    )
    if not written.all():
        raise ValueError(f"{int((~written).sum())} impressions got no features")
    out.flush()
    done.write_text("", encoding="utf-8")
    return np.load(path, mmap_mode="r")


def _hits10(order10: NDArray[np.integer], y: NDArray[np.int8]) -> NDArray[np.float64]:
    """Clicks in the first 10 columns of ``order10`` (indices into each row of ``y``)."""
    return np.take_along_axis(y, order10, axis=1).sum(1).astype(np.float64)


def evaluate_e2e(
    dataset: str,
    split: str,
    ranker_tag: str,
    lam: float | None = None,
    k: int = K,
    workers: int = 4,
) -> dict[str, Any]:
    from winnow_ml.eval.data import history_src, n_users
    from winnow_ml.eval.ranker_eval import ranker_dir
    from winnow_ml.eval.rerank_eval import rerank_all
    from winnow_ml.train.ranker import SplitInputs, load_ranker, score_split
    from winnow_ml.train.two_tower import article_table, history_matrix, load_histories

    require_unlocked(split)
    t0 = time.perf_counter()
    processed = get_dataset(dataset).processed_dir
    model, cal, ckpt = load_ranker(ranker_dir(dataset, ranker_tag))
    two_tower = str(ckpt["two_tower"])
    setting = str(ckpt["train"]["setting"])
    sd = load_split(processed, split)
    retrieved = retrieve(processed, two_tower, dataset, split, k)
    rsd = retrieved_split(sd, retrieved)
    n = sd.n_imp
    n_clicks = np.bincount(sd.imp_of_cand, weights=(sd.label == 1), minlength=n)
    has = n_clicks > 0
    print(f"[e2e] retrieved {k} per impression in {time.perf_counter() - t0:.0f}s", flush=True)

    dense = retrieved_dense(processed, setting, split, retrieved, two_tower)
    print(f"[e2e] features ready ({time.perf_counter() - t0:.0f}s)", flush=True)
    logit_path = e2e_dir(processed, split) / f"logits_{ranker_tag}.npy"
    if logit_path.exists():
        logits = np.load(logit_path)
    else:
        hm = history_matrix(
            load_histories(processed, history_src(split)),
            n_users(processed),
            model.towers.cfg.max_hist,
        )
        table = article_table(processed, load_embeddings(processed))
        logits = score_split(model, table, SplitInputs(rsd, dense, hm))
        np.save(logit_path, logits)
    print(f"[e2e] scored ({time.perf_counter() - t0:.0f}s)", flush=True)
    y = rsd.label.reshape(n, k)
    lg = logits.reshape(n, k)
    top = min(TOP, k)
    head = np.empty((n, top), dtype=np.int64)  # ranker's top TOP per impression, best first
    for a in range(0, n, CHUNK):
        part = np.argpartition(-lg[a : a + CHUNK], top - 1, axis=1)[:, :top]
        o = np.argsort(-np.take_along_axis(lg[a : a + CHUNK], part, axis=1), axis=1, kind="stable")
        head[a : a + CHUNK] = np.take_along_axis(part, o, axis=1)
    lam = lam if lam is not None else chosen_lambda(dataset, ranker_tag)
    head_cand = np.take_along_axis(retrieved, head, axis=1).astype(np.int32).reshape(-1)
    head_probs = cal(np.take_along_axis(lg, head, axis=1)).reshape(-1)
    configs = {
        "dedupe_only": RerankConfig(lam=1.0, cap=10**6),
        "cap_only": RerankConfig(lam=1.0, dedupe=False),
        "reranked_lambda1": RerankConfig(lam=1.0),
        "reranked": RerankConfig(lam=lam),
    }
    hits = {
        "retrieval": _hits10(np.tile(np.arange(10), (n, 1)), y),
        "ranker": _hits10(head[:, :10], y),
    }
    for name, cfg in configs.items():
        order = rerank_all(
            processed,
            np.arange(n + 1, dtype=np.int64) * top,
            head_cand,
            head_probs,
            cfg,
            workers=workers,
        ).reshape(n, top)
        rr_cols = np.argsort(-order, axis=1, kind="stable")[:, :10]  # positions within head
        hits[name] = _hits10(np.take_along_axis(head, rr_cols, axis=1), y)
        print(f"[e2e] re-ranked: {name} ({time.perf_counter() - t0:.0f}s)", flush=True)
    stages = {
        st: {"recall@10": h / np.maximum(n_clicks, 1), "hit@10": (h > 0).astype(np.float64)}
        for st, h in hits.items()
    }
    found = rsd.label.reshape(n, k).sum(1)
    out: dict[str, Any] = {
        "dataset": dataset,
        "split": split,
        "ranker": ranker_tag,
        "two_tower": two_tower,
        "setting": setting,
        "k": k,
        "lambda": lam,
        "n_impressions": int(has.sum()),
        f"retrieval/recall@{k}": float((found[has] / n_clicks[has]).mean()),
        "stages": {
            st: {m: float(v[has].mean()) for m, v in res.items()} for st, res in stages.items()
        },
        "seconds": round(time.perf_counter() - t0, 1),
    }
    np.savez_compressed(
        e2e_dir(processed, split) / f"per_imp_{ranker_tag}.npz",
        imp_id=sd.imp_id,
        user_idx=sd.user_idx,
        **{f"{st}|{m}": v for st, res in stages.items() for m, v in res.items()},
    )
    path = repo_root() / "results" / "metrics" / f"e2e_{dataset}_{split}_{ranker_tag}.json"
    write_json(path, out)
    print(f"[e2e] {out['stages']} -> {path}", flush=True)
    return out
