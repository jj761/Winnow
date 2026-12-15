"""`winnow eval rerank`: the re-ranker's accuracy / diversity trade-off on a split.

For each impression, the ranker's top ``TOP`` candidates (by calibrated probability) go through
:func:`winnow_core.rerank.rerank` (near-duplicate removal, then MMR with the category cap) with
the categories the live service would see (the classifier's predictions). The re-ranked items
take the top positions; dropped duplicates and the candidates below ``TOP`` follow in ranker
order. Ranking metrics and top-10 diversity (with MIND's own categories, as for every other
model) are computed on that final order, for each ``lambda`` in the sweep.

The default ``lambda`` is the one with the highest ILD@10 among those losing at most 1% of the
nDCG@10 of ``lambda = 1`` (relative). ``lambda = 1`` is the re-ranker without MMR (duplicate
removal and category cap only), so the rule sets MMR's strength; what the other two steps cost
is reported separately (``components``: each alone at ``lambda = 1``).
"""

from __future__ import annotations

import time
from concurrent.futures import ProcessPoolExecutor
from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from winnow_core.rerank import RerankConfig, rerank
from winnow_ml.data.datasets import get_dataset
from winnow_ml.data.embed import load_embeddings
from winnow_ml.eval.diversity import topk_diversity
from winnow_ml.eval.guard import require_unlocked
from winnow_ml.eval.ranking import evaluate_ranking
from winnow_ml.models.baselines.base import EvalContext
from winnow_ml.paths import repo_root
from winnow_ml.util import write_json

TOP = 50
LAMBDAS = (1.0, 0.9, 0.8, 0.7, 0.6, 0.5)
MAX_REL_LOSS = 0.01
N_CHUNKS = 48


def rerank_scores(
    offsets: NDArray[np.int64],
    cand: NDArray[np.integer],
    probs: NDArray[np.floating],
    emb: NDArray[np.floating],
    pred_cat: NDArray[np.integer],
    cfg: RerankConfig,
    top: int = TOP,
) -> NDArray[np.float64]:
    """Scores whose descending order is the re-ranked order of every impression."""
    out = np.empty(len(cand), dtype=np.float64)
    for j in range(len(offsets) - 1):
        lo, hi = int(offsets[j]), int(offsets[j + 1])
        m = hi - lo
        p = np.asarray(probs[lo:hi], dtype=np.float64)
        by_prob = np.argsort(-p, kind="stable")
        head = by_prob[: min(top, m)]
        items = np.asarray(cand[lo:hi])[head]
        e = np.asarray(emb[items], dtype=np.float64)
        e /= np.maximum(np.linalg.norm(e, axis=1, keepdims=True), 1e-12)
        order = head[rerank(p[head], e, np.asarray(pred_cat)[items], cfg)]
        rest = by_prob[~np.isin(by_prob, order)]
        final = np.concatenate([order, rest])
        out[lo + final] = m - np.arange(m, dtype=np.float64)
    return out


def _chunk(
    args: tuple[Path, NDArray[np.int64], NDArray[np.int32], NDArray[np.float64], RerankConfig],
) -> NDArray[np.float64]:
    processed, offsets, cand, probs, cfg = args
    from winnow_ml.models.category_clf import load_pred_codes

    emb = load_embeddings(processed)
    cat = load_pred_codes(processed)[0].astype(np.int64)
    pred = np.full(len(emb), -1, dtype=np.int64)
    pred[: len(cat)] = cat
    return rerank_scores(offsets, cand, probs, emb, pred, cfg)


def rerank_all(
    processed: Path,
    offsets: NDArray[np.int64],
    cand: NDArray[np.int32],
    probs: NDArray[np.float64],
    cfg: RerankConfig,
    workers: int,
) -> NDArray[np.float64]:
    n_imp = len(offsets) - 1
    bounds = np.linspace(0, n_imp, min(N_CHUNKS, max(n_imp, 1)) + 1).astype(np.int64)
    jobs = []
    for a, b in pairwise(bounds.tolist()):
        lo, hi = int(offsets[a]), int(offsets[b])
        jobs.append((processed, offsets[a : b + 1] - lo, cand[lo:hi], probs[lo:hi], cfg))
    if workers <= 1:
        parts = [_chunk(j) for j in jobs]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            parts = list(ex.map(_chunk, jobs))
    return np.concatenate(parts) if parts else np.zeros(0)


def choose_lambda(rows: dict[str, dict[str, float]]) -> float:
    base_ndcg = rows["1"]["ndcg@10"]
    ok = [
        (v["ild@10"], float(k))
        for k, v in rows.items()
        if v["ndcg@10"] >= (1.0 - MAX_REL_LOSS) * base_ndcg
    ]
    return max(ok)[1] if ok else 1.0


def rerank_sweep(
    dataset: str,
    split: str,
    tag: str,
    lambdas: tuple[float, ...] = LAMBDAS,
    workers: int = 4,
    processed: Path | None = None,
) -> dict[str, Any]:
    from winnow_ml.eval.ranker_eval import ranker_dir, score_ranker
    from winnow_ml.train.ranker import load_ranker

    require_unlocked(split)
    processed = processed or get_dataset(dataset).processed_dir
    ctx = EvalContext(processed, split)
    sd = ctx.split
    _, cal, _ = load_ranker(ranker_dir(dataset, tag))
    logits = score_ranker(dataset, tag, split, processed)
    probs = cal(logits)

    def metrics(scores: NDArray[np.floating]) -> dict[str, float]:
        r = evaluate_ranking(sd, scores, ctx.seen).flat()
        d = topk_diversity(sd.cand, scores, sd.offsets, ctx.emb, ctx.meta.category)
        return {
            **{k: r[k] for k in ("ndcg@10", "ndcg@5", "mrr", "auc", "new/ndcg@10")},
            **d,
        }

    base = metrics(logits)
    print(f"  [rerank {tag}] ranker only: {base}", flush=True)
    components: dict[str, dict[str, float]] = {}
    for name, cfg in (
        ("dedupe_only", RerankConfig(lam=1.0, cap=10**6)),
        ("cap_only", RerankConfig(lam=1.0, dedupe=False)),
    ):
        scores = rerank_all(processed, sd.offsets, sd.cand, probs, cfg, workers=workers)
        components[name] = metrics(scores)
        print(f"  [rerank {tag}] {name}: {components[name]}", flush=True)
    if 1.0 not in lambdas:
        lambdas = (1.0, *lambdas)
    rows: dict[str, dict[str, float]] = {}
    for lam in lambdas:
        t0 = time.perf_counter()
        scores = rerank_all(
            processed, sd.offsets, sd.cand, probs, RerankConfig(lam=lam), workers=workers
        )
        rows[f"{lam:g}"] = {**metrics(scores), "seconds": round(time.perf_counter() - t0, 1)}
        print(f"  [rerank {tag}] lambda {lam:g}: {rows[f'{lam:g}']}", flush=True)
    if split == "val":
        chosen = choose_lambda(rows)
    else:  # never choose on test: report the value chosen on val (config/rerank.yaml)
        from winnow_ml.eval.e2e import chosen_lambda

        chosen = chosen_lambda(dataset, tag)
        if f"{chosen:g}" not in rows:
            raise ValueError(f"lambda {chosen:g} chosen on val is not in the sweep")
    out = {
        "dataset": dataset,
        "split": split,
        "tag": tag,
        "top": TOP,
        "config": {k: v for k, v in RerankConfig().__dict__.items() if k != "lam"},
        "max_relative_ndcg_loss": MAX_REL_LOSS,
        "ranker_only": base,
        "components": components,
        "lambdas": rows,
        "chosen_lambda": chosen,
        "chosen_on": "val",
    }
    write_json(repo_root() / "results" / "metrics" / f"rerank_{dataset}_{split}_{tag}.json", out)
    plot_pareto(out, repo_root() / "results" / "figures" / f"rerank_{dataset}_{split}_{tag}.png")
    return out


def plot_pareto(res: dict[str, Any], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = res["lambdas"]
    lams = sorted(rows, key=float, reverse=True)
    x = [rows[k]["ild@10"] for k in lams]
    y = [rows[k]["ndcg@10"] for k in lams]
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    ax.plot(x, y, marker="o", lw=1.5, color="#3366aa", label="re-ranked")
    for k, xi, yi in zip(lams, x, y, strict=True):
        ax.annotate(f"λ={k}", (xi, yi), textcoords="offset points", xytext=(5, 4), fontsize=8)
    b = res["ranker_only"]
    ax.scatter([b["ild@10"]], [b["ndcg@10"]], color="#aa3333", zorder=3, label="ranker only")
    c = rows[f"{res['chosen_lambda']:g}"]
    ax.scatter(
        [c["ild@10"]],
        [c["ndcg@10"]],
        s=120,
        facecolors="none",
        edgecolors="black",
        label=f"chosen λ={res['chosen_lambda']:g}",
    )
    ax.set_xlabel("ILD@10 (higher = more diverse)")
    ax.set_ylabel("nDCG@10")
    ax.set_title(f"Re-ranker trade-off, {res['dataset']} {res['split']} ({res['tag']})")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130)
    plt.close(fig)
