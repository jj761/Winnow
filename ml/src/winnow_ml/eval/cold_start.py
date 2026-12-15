"""`winnow eval cold-start`: ranking quality against the length of a user's history.

Population: users of the evaluated split with no impression in an earlier split. Their state
comes only from the History field they are seeded with, so truncating that field changes
everything the models know about them and nothing else (users with earlier impressions also
carry earlier clicks in their state, which a truncated History would not remove).

Each user's history is truncated to its newest 0, 1, 3, 5, 10 clicks, and all. Models:

* ``popularity-s``: training-period clicks (does not read the history);
* ``content-cosine``: cosine with the mean text embedding of the (truncated) history;
* ``winnow``: the setting-S ranker, with its history inputs truncated and its as-of features
  recomputed from the truncated history (one replay; every truncation is a virtual copy of the
  user seeded at the same moment, see ``replay(variants=...)``).

Simulated onboarding (for the empty history only): a pseudo-history of the 2 most clicked
training-period articles from each of the user's 3 most frequent categories in their true
history, a stand-in for the topics the user would pick when signing up.

Metrics are means over the population's impressions with at least one click and one non-click.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from winnow_ml.data.datasets import get_dataset
from winnow_ml.data.embed import load_embeddings
from winnow_ml.eval.data import (
    SplitData,
    history_src,
    load_histories,
    load_split,
    n_users,
    news_meta,
    past_splits,
)
from winnow_ml.eval.guard import require_unlocked
from winnow_ml.eval.ranking import evaluate_ranking
from winnow_ml.paths import repo_root
from winnow_ml.util import write_json

LEVELS: tuple[int | None, ...] = (0, 1, 3, 5, 10, None)  # None = the whole history
ONBOARD = "onboarding"
ONBOARD_CATS = 3
ONBOARD_PER_CAT = 2


def level_name(h: int | None) -> str:
    return "all" if h is None else str(h)


def cold_population(processed: Path, sd: SplitData) -> NDArray[np.bool_]:
    """Impressions whose user has no impression in an earlier split."""
    earlier: list[NDArray[np.int32]] = [
        np.unique(load_split(processed, s).user_idx) for s in past_splits(sd.split)
    ]
    prior = np.unique(np.concatenate(earlier)) if earlier else np.zeros(0, dtype=np.int32)
    return ~np.isin(sd.user_idx, prior)


def subset(sd: SplitData, imps: NDArray[np.int64]) -> tuple[SplitData, NDArray[np.int64]]:
    """The impressions ``imps`` as their own SplitData, and their rows in ``sd``."""
    lens = np.diff(sd.offsets)[imps]
    new_off = np.concatenate([[0], np.cumsum(lens)]).astype(np.int64)
    rows = np.repeat(sd.offsets[imps] - new_off[:-1], lens) + np.arange(int(new_off[-1]))
    sub = SplitData(
        processed=sd.processed,
        split=sd.split,
        imp_id=sd.imp_id[imps],
        user_idx=sd.user_idx[imps],
        time=sd.time[imps],
        offsets=new_off,
        cand=sd.cand[rows],
        label=sd.label[rows],
    )
    return sub, rows


def onboarding_history(
    full: NDArray[np.integer], category: NDArray[np.integer], top_by_cat: dict[int, list[int]]
) -> list[int]:
    """Pseudo-history from the user's top categories (by count in ``full``)."""
    cats = category[full]
    cats = cats[cats >= 0]
    if len(cats) == 0:
        return []
    vals, counts = np.unique(cats, return_counts=True)
    order = np.lexsort((vals, -counts))[:ONBOARD_CATS]  # most frequent, ties by code
    out: list[int] = []
    for c in vals[order].tolist():
        out.extend(top_by_cat.get(int(c), [])[:ONBOARD_PER_CAT])
    return out


def content_cosine(
    sub: SplitData,
    hm: NDArray[np.int64],
    users: NDArray[np.int64],
    emb: NDArray[np.float32],
    block: int = 4096,
) -> NDArray[np.float64]:
    """Cosine of each candidate with its user's mean history embedding (0 without history)."""
    vec = np.zeros((int(users.max()) + 1, emb.shape[1]), dtype=np.float32)
    for a in range(0, len(users), block):
        uu = users[a : a + block]
        h = hm[uu]
        v = (emb[h] * (h > 0)[..., None]).sum(1)
        n = np.linalg.norm(v, axis=1, keepdims=True)
        vec[uu] = np.where(n > 0, v / np.maximum(n, 1e-12), 0.0)
    imp_of = np.repeat(np.arange(sub.n_imp), np.diff(sub.offsets))
    out = np.empty(len(sub.cand), dtype=np.float64)
    step = 200_000
    for a in range(0, len(sub.cand), step):
        c = sub.cand[a : a + step]
        out[a : a + step] = (emb[c] * vec[sub.user_idx[imp_of[a : a + step]]]).sum(1)
    return out


def evaluate_cold_start(dataset: str, split: str, ranker_tag: str = "main") -> dict[str, Any]:
    from winnow_ml.eval.ranker_eval import ranker_dir
    from winnow_ml.features.build import features_dir, load_world, replay
    from winnow_ml.train.ranker import (
        SplitInputs,
        dense_block,
        dense_names,
        load_ranker,
        score_split,
    )
    from winnow_ml.train.two_tower import article_table, history_matrix

    require_unlocked(split)
    t0 = time.perf_counter()
    processed = get_dataset(dataset).processed_dir
    model, _, ckpt = load_ranker(ranker_dir(dataset, ranker_tag))
    if ckpt["train"]["setting"] != "S":
        raise ValueError("cold-start curves use a setting-S ranker")
    sd = load_split(processed, split)
    pop_mask = cold_population(processed, sd)
    imps = np.flatnonzero(pop_mask).astype(np.int64)
    sub, rows = subset(sd, imps)
    users = np.unique(sub.user_idx).astype(np.int64)
    print(f"[cold] {len(users):,} users, {len(imps):,} impressions", flush=True)

    meta = news_meta(processed)
    emb = load_embeddings(processed)
    max_hist = model.towers.cfg.max_hist
    hists = load_histories(processed, history_src(split))
    full_hm = history_matrix(hists, n_users(processed), max_hist)  # newest first

    train = load_split(processed, "train")
    clicks = np.bincount(train.cand[train.label == 1], minlength=len(meta.category))
    top_by_cat: dict[int, list[int]] = {}
    for c in range(len(meta.category_names)):
        idx = np.flatnonzero(meta.category == c)
        idx = idx[clicks[idx] > 0]
        top_by_cat[c] = idx[np.argsort(-clicks[idx], kind="stable")][:ONBOARD_PER_CAT].tolist()

    # Variant histories (oldest first, as the replay seeds them), keyed by variant index.
    names = [level_name(h) for h in LEVELS] + [ONBOARD]
    n_u = n_users(processed)
    world = load_world(processed)
    variant_items: dict[int, list[list[int]]] = {}
    for u in users.tolist():
        newest_first = full_hm[u][full_hm[u] > 0].tolist()
        items: list[list[int]] = []
        for h in LEVELS:
            kept = newest_first if h is None else newest_first[:h]
            items.append(kept[::-1])
        items.append(
            onboarding_history(
                np.asarray(newest_first[::-1], dtype=np.int64), meta.category, top_by_cat
            )
        )
        variant_items[u] = items

    def variants(u: int) -> list[tuple[int, list[int], int]]:
        v = variant_items.get(u)
        if v is None:
            return []
        out: list[tuple[int, list[int], int]] = []
        for i, items in enumerate(v):
            # "all" keeps the user's real History length; truncations report what they keep.
            length = int(world.hist_len.get(u, len(items))) if names[i] == "all" else len(items)
            out.append(((i + 1) * n_u + u, items, length))
        return out

    import json

    norm = json.loads((features_dir(processed) / "norm.json").read_text(encoding="utf-8"))
    dnames = dense_names(processed)
    pos_of_imp = {int(j): k for k, j in enumerate(imps.tolist())}
    dense = {n: np.zeros((len(sub.cand), len(dnames)), dtype=np.float16) for n in names}
    filled = {n: np.zeros(len(imps), dtype=bool) for n in names}

    def variant_sink(s: str, j: int, vid: int, feats: NDArray[np.float64]) -> None:
        if s != split:
            return
        k = pos_of_imp[j]
        name = names[vid // n_u - 1]
        lo, hi = int(sub.offsets[k]), int(sub.offsets[k + 1])
        dense[name][lo:hi] = dense_block(feats, norm, dnames).astype(np.float16)
        filled[name][k] = True

    replay(
        world,
        "S",
        np.asarray(emb, dtype=np.float32),
        lambda *_: None,
        train=False,
        log=lambda m: print(m, flush=True),
        feature_cands=lambda s, j: None,
        variants=variants,
        variant_sink=variant_sink,
    )
    for n in names:
        if not filled[n].all():
            raise ValueError(f"cold-start variant {n}: {int((~filled[n]).sum())} impressions unset")
    print(f"[cold] features ready ({time.perf_counter() - t0:.0f}s)", flush=True)

    table = article_table(processed, emb)
    emb32 = np.asarray(emb, dtype=np.float32)
    pop_scores = clicks[sub.cand].astype(np.float64)
    results: dict[str, dict[str, Any]] = {"popularity-s": {}, "content-cosine": {}, "winnow": {}}
    for i, name in enumerate(names):
        hm = np.zeros_like(full_hm)
        for u in users.tolist():
            newest_first = variant_items[u][i][::-1][:max_hist]
            hm[u, : len(newest_first)] = newest_first
        logits = score_split(model, table, SplitInputs(sub, dense[name], hm))
        results["winnow"][name] = evaluate_ranking(sub, logits).overall
        # content-cosine with the same history
        results["content-cosine"][name] = evaluate_ranking(
            sub, content_cosine(sub, hm, users, emb32)
        ).overall
        results["popularity-s"][name] = evaluate_ranking(sub, pop_scores).overall
        print(
            f"[cold] {name}: winnow {results['winnow'][name]['ndcg@10']:.4f}, "
            f"content-cosine {results['content-cosine'][name]['ndcg@10']:.4f}, "
            f"popularity {results['popularity-s'][name]['ndcg@10']:.4f}",
            flush=True,
        )
    hist_lens = (full_hm[users] > 0).sum(1)
    out = {
        "dataset": dataset,
        "split": split,
        "ranker": ranker_tag,
        "population": {
            "users": len(users),
            "impressions": len(imps),
            "median_history": float(np.median(hist_lens)),
            "share_empty_history": float((hist_lens == 0).mean()),
            "rows": len(rows),
        },
        "levels": names,
        "results": results,
        "seconds": round(time.perf_counter() - t0, 1),
    }
    write_json(repo_root() / "results" / "metrics" / f"cold_start_{dataset}_{split}.json", out)
    plot_cold_start(out, repo_root() / "results" / "figures" / f"cold_start_{dataset}_{split}.png")
    return out


def plot_cold_start(res: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    levels = [n for n in res["levels"] if n != ONBOARD]
    x = np.arange(len(levels))
    fig, ax = plt.subplots(figsize=(6, 4.2))
    colors = {"winnow": "#3366aa", "content-cosine": "#55aa55", "popularity-s": "#999999"}
    for model, by_level in res["results"].items():
        y = [by_level[n]["ndcg@10"] for n in levels]
        ax.plot(x, y, marker="o", lw=1.5, color=colors.get(model), label=model)
        if ONBOARD in by_level and model != "popularity-s":
            ax.scatter(
                [0],
                [by_level[ONBOARD]["ndcg@10"]],
                marker="*",
                s=140,
                color=colors.get(model),
                edgecolors="black",
                zorder=3,
                label=f"{model}, simulated onboarding",
            )
    ax.set_xticks(x, [{"1": "1 click", "all": "all"}.get(n, f"{n} clicks") for n in levels])
    ax.set_xlabel("history kept (newest clicks)")
    ax.set_ylabel("nDCG@10")
    p = res["population"]
    ax.set_title(
        f"Cold start, {res['dataset']} {res['split']} "
        f"({p['users']:,} users first seen in this split)",
        fontsize=9,
    )
    ax.legend(fontsize=7)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
