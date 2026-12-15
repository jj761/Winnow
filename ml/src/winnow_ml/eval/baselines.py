"""`winnow eval baselines`: every baseline on one split, with intervals.

For each baseline and seed: ranking metrics (overall, seen / new, by category), retrieval
Recall@K (day pool and corpus, where the baseline can score item sets), top-10 diversity, and
ECE for scores that are click probabilities.

Statistics: seeded baselines are summarized as mean and std over seeds. Bootstrap intervals
(cluster bootstrap over users, 2,000 resamples) use the per-impression metric averaged over
seeds. Setting-S baselines are also compared with the strongest setting-S baseline (highest
mean nDCG@10) through paired per-impression differences. Setting O is never compared with
setting S.

Outputs: ``results/metrics/baselines_<dataset>_<split>.json`` (aggregates only),
``results/figures/calibration_<dataset>_<split>_popularity-o.png``, and per-impression
metric arrays under ``data/processed/<dataset>/eval/<split>/`` (row-level, never committed)
for later paired comparisons.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import yaml
from numpy.typing import NDArray

from winnow_ml.data.datasets import get_dataset
from winnow_ml.eval.calibration import ece, plot_reliability
from winnow_ml.eval.diversity import topk_diversity
from winnow_ml.eval.guard import require_unlocked
from winnow_ml.eval.metrics import METRIC_NAMES, FloatArray, flat_metrics
from winnow_ml.eval.ranking import evaluate_ranking
from winnow_ml.eval.retrieval import evaluate_retrieval
from winnow_ml.eval.stats import cluster_bootstrap, seed_summary
from winnow_ml.models.baselines import bpr_mf, content_cosine, popularity, random_scores
from winnow_ml.models.baselines.base import BaselineRun, EvalContext
from winnow_ml.paths import repo_root
from winnow_ml.util import write_json

MODELS = ("random", "popularity-s", "popularity-o", "content-cosine", "bpr-mf")
SETTING = {
    "random": "S",
    "popularity-s": "S",
    "popularity-o": "O",
    "content-cosine": "S",
    "bpr-mf": "S",
}
SEEDED = {"random", "bpr-mf"}


def load_config() -> dict[str, Any]:
    return yaml.safe_load((repo_root() / "config" / "baselines.yaml").read_text(encoding="utf-8"))


def model_config(cfg: dict[str, Any], dataset: str, split: str) -> dict[str, Any]:
    """Per-model settings for one run. Outside val, fill in the values chosen on val for this
    dataset (``chosen:`` in the config); val runs choose them again and ignore that block."""
    pop = dict(cfg["popularity_o"])
    bpr = dict(cfg["bpr_mf"])
    if split != "val":
        chosen = (cfg.get("chosen") or {}).get(dataset, {})
        pop["kappa"] = chosen.get("kappa")
        bpr["epochs"] = chosen.get("bpr_epochs")
    return {"popularity_o": pop, "bpr_mf": bpr}


def _popularity_o(ctx: EvalContext, cfg: dict[str, Any]) -> BaselineRun:
    _, prior = popularity.train_click_counts(ctx)
    clicks, shows = popularity.windowed_counts(ctx)
    sd = ctx.split
    if ctx.split_name == "val":
        grid: dict[str, float] = {}
        for kappa in cfg["kappa_grid"]:
            p = popularity.smoothed_ctr(clicks, shows, prior, float(kappa))
            grid[str(kappa)] = float(np.nanmean(flat_metrics(sd.label, p, sd.offsets)["ndcg@10"]))
        kappa = float(max(grid, key=lambda k: grid[k]))
        print(f"    [popularity-o] val nDCG@10 by kappa: {grid} -> kappa={kappa:g}", flush=True)
    else:
        if cfg.get("kappa") is None:
            raise ValueError("set chosen.<dataset>.kappa (chosen on val) in config/baselines.yaml")
        kappa, grid = float(cfg["kappa"]), {}
    p = popularity.smoothed_ctr(clicks, shows, prior, kappa)
    share_with_history = float((shows > 0).mean())
    return BaselineRun(
        scores=p,
        probs=p,
        info={
            "kappa": kappa,
            "kappa_grid_val_ndcg@10": grid,
            "prior_ctr": prior,
            "window_hours": 24,
            "share_candidates_shown_in_window": share_with_history,
        },
    )


def _run_model(ctx: EvalContext, model: str, seed: int, cfg: dict[str, Any]) -> BaselineRun:
    if model == "random":
        return random_scores.run(ctx, seed)
    if model == "popularity-s":
        return popularity.run_s(ctx)
    if model == "popularity-o":
        return _popularity_o(ctx, cfg["popularity_o"])
    if model == "content-cosine":
        return content_cosine.run(ctx)
    if model == "bpr-mf":
        return bpr_mf.run(ctx, seed, bpr_mf.BPRConfig(**cfg["bpr_mf"]))
    raise ValueError(f"unknown baseline {model!r}; expected one of {MODELS}")


def run_baselines(
    dataset: str,
    split: str,
    models: Sequence[str] = MODELS,
    seeds: Sequence[int] | None = None,
    retrieval: bool = True,
    n_boot: int = 2000,
    processed: Path | None = None,
    emb: NDArray[np.floating] | None = None,
    results_dir: Path | None = None,
) -> dict[str, Any]:
    """``processed``, ``emb`` and ``results_dir`` override the dataset's locations (tests)."""
    require_unlocked(split)
    cfg = load_config()
    run_cfg = model_config(cfg, dataset, split)
    seeds = list(seeds if seeds is not None else cfg["seeds"])
    processed = processed or get_dataset(dataset).processed_dir
    results_dir = results_dir or repo_root() / "results"
    ctx = EvalContext(processed, split, emb=emb)
    sd = ctx.split
    print(
        f"[eval] {dataset}/{split}: {sd.n_imp:,} impressions, {len(sd.cand):,} candidates",
        flush=True,
    )
    arrays_dir = processed / "eval" / split
    arrays_dir.mkdir(parents=True, exist_ok=True)

    results: dict[str, Any] = {}
    per_imp: dict[str, dict[str, FloatArray]] = {}
    for model in models:
        runs: dict[str, Any] = {}
        model_seeds = seeds if model in SEEDED else [0]
        seed_arrays: list[dict[str, FloatArray]] = []
        for seed in model_seeds:
            t0 = time.perf_counter()
            print(f"  [{model}] seed {seed}", flush=True)
            run = _run_model(ctx, model, seed, run_cfg)
            t_fit = time.perf_counter() - t0
            rank = evaluate_ranking(sd, run.scores, ctx.seen, ctx.meta)
            entry: dict[str, Any] = {
                "ranking": rank.flat(),
                "by_category": rank.by_category,
                "diversity": topk_diversity(
                    sd.cand, run.scores, sd.offsets, ctx.emb, ctx.meta.category
                ),
            }
            if run.probs is not None:
                entry["calibration"] = {"ece": ece(run.probs, sd.label)}
                plot_reliability(
                    run.probs,
                    sd.label,
                    f"{model}, {dataset} {split}",
                    results_dir / "figures" / f"calibration_{dataset}_{split}_{model}.png",
                )
            if retrieval and run.item_scorer is not None:
                t1 = time.perf_counter()
                entry["retrieval"] = evaluate_retrieval(sd, run.item_scorer, ctx.meta)
                entry["retrieval"]["seconds"] = round(time.perf_counter() - t1, 1)
            entry["info"] = run.info
            entry["seconds"] = {
                "fit_and_score": round(t_fit, 1),
                "total": round(time.perf_counter() - t0, 1),
            }
            print(
                f"  [{model}] seed {seed}: "
                + ", ".join(f"{k}={entry['ranking'][k]:.4f}" for k in METRIC_NAMES)
                + f" ({entry['seconds']['total']:.0f}s)",
                flush=True,
            )
            runs[str(seed)] = entry
            seed_arrays.append(rank.per_impression)
        per_imp[model] = {m: np.mean([a[m] for a in seed_arrays], axis=0) for m in METRIC_NAMES}
        saved: dict[str, Any] = {"user_idx": sd.user_idx, "imp_id": sd.imp_id, **per_imp[model]}
        np.savez_compressed(arrays_dir / f"{model}.npz", **saved)
        results[model] = {"setting": SETTING[model], "seeds": runs, "summary": _summarize(runs)}

    best = None
    if split != "val":  # the strongest baseline is chosen on val, never on test
        val_path = results_dir / "metrics" / f"baselines_{dataset}_val.json"
        if val_path.exists():
            val_models = json.loads(val_path.read_text(encoding="utf-8"))["models"]
            best = next((m for m, v in val_models.items() if v.get("is_best_setting_s")), None)
    _add_intervals(results, per_imp, sd.user_idx, n_boot, best)
    out = {
        "dataset": dataset,
        "split": split,
        "n_impressions": sd.n_imp,
        "n_candidates": len(sd.cand),
        "n_users": len(np.unique(sd.user_idx)),
        "encoder": "default (config/text_encoder.yaml)",
        "config": cfg,
        "models": results,
    }
    path = results_dir / "metrics" / f"baselines_{dataset}_{split}.json"
    write_json(path, out)
    print(f"[eval] wrote {path}", flush=True)
    return out


def _summarize(runs: dict[str, Any]) -> dict[str, dict[str, float]]:
    """Mean / std over seeds of every scalar in ranking, diversity, retrieval, calibration."""
    out: dict[str, dict[str, float]] = {}
    for section in ("ranking", "diversity", "retrieval", "calibration"):
        keys = [k for k in next(iter(runs.values())).get(section, {}) if k != "seconds"]
        for k in keys:
            out[f"{section}/{k}"] = seed_summary([r[section][k] for r in runs.values()])
    return out


def _add_intervals(
    results: dict[str, Any],
    per_imp: dict[str, dict[str, FloatArray]],
    users: np.ndarray,
    n_boot: int,
    best: str | None = None,
) -> None:
    """Intervals and paired differences against ``best`` (default: the highest nDCG@10 here)."""
    s_models = [m for m in per_imp if SETTING[m] == "S"]
    if best is None or best not in s_models:
        best = (
            max(s_models, key=lambda m: float(np.nanmean(per_imp[m]["ndcg@10"])))
            if s_models
            else None
        )
    arrays: dict[str, FloatArray] = {}
    for m, a in per_imp.items():
        for metric in METRIC_NAMES:
            arrays[f"{m}|{metric}"] = a[metric]
            if best is not None and m in s_models and m != best:
                arrays[f"{m}-{best}|{metric}"] = a[metric] - per_imp[best][metric]
    ci = cluster_bootstrap(arrays, users, n_boot=n_boot, seed=0)
    for m in per_imp:
        results[m]["ci95"] = {metric: ci[f"{m}|{metric}"].as_dict() for metric in METRIC_NAMES}
        if best is not None and m in s_models and m != best:
            results[m]["diff_vs_best"] = {
                "best": best,
                **{metric: ci[f"{m}-{best}|{metric}"].as_dict() for metric in METRIC_NAMES},
            }
        results[m]["is_best_setting_s"] = m == best
