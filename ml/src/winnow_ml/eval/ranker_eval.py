"""`winnow eval rankers`: saved rankers scored on a split, summarized over seeds with intervals.

Each setting has one ranker per seed (``SEED_TAGS``). For every run present: ranking metrics
(overall, seen / new, by category), top-10 diversity and ECE of the calibrated probabilities.
The calibrator was fitted on val, so on val its ECE is in-sample (the training run also reports
a cross-fitted value) and on test it is out of sample.

Statistics, as for the baselines: mean and std over seeds; cluster bootstrap over users on the
per-impression metric averaged over seeds; paired differences against the strongest setting-S
baseline (setting S ranker) and against the setting-O baseline (setting O ranker), read from the
baselines' per-impression arrays of the same split.

Logits are cached per run under ``data/processed/<dataset>/eval/<split>/ranker-<tag>.logits.npy``
(row-level, never committed) and reused while the model file is unchanged.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from winnow_ml.data.datasets import get_dataset
from winnow_ml.data.embed import load_embeddings
from winnow_ml.eval.calibration import ece, plot_reliability
from winnow_ml.eval.diversity import topk_diversity
from winnow_ml.eval.guard import require_unlocked
from winnow_ml.eval.metrics import METRIC_NAMES, FloatArray
from winnow_ml.eval.ranking import evaluate_ranking
from winnow_ml.eval.stats import cluster_bootstrap, seed_summary
from winnow_ml.models.baselines.base import EvalContext
from winnow_ml.paths import models_dir, repo_root
from winnow_ml.util import write_json

SEED_TAGS: dict[str, tuple[str, ...]] = {
    "S": ("main", "main_s1", "main_s2"),
    "O": ("O", "O_s1", "O_s2"),
}
O_BASELINE = "popularity-o"


def ranker_dir(dataset: str, tag: str) -> Path:
    return models_dir() / "ranker" / dataset / tag


def logits_path(processed: Path, split: str, tag: str) -> Path:
    return processed / "eval" / split / f"ranker-{tag}.logits.npy"


def score_ranker(
    dataset: str, tag: str, split: str, processed: Path | None = None, force: bool = False
) -> NDArray[np.float32]:
    """Logit of every candidate of ``split`` under run ``tag`` (cached)."""
    from winnow_ml.train.ranker import dense_names, load_ranker, score_split, split_inputs
    from winnow_ml.train.two_tower import article_table

    require_unlocked(split)
    processed = processed or get_dataset(dataset).processed_dir
    mdir = ranker_dir(dataset, tag)
    path = logits_path(processed, split, tag)
    stamp = path.with_suffix(".json")
    key = str((mdir / "model.pt").stat().st_mtime_ns)
    fresh = (
        not force
        and path.exists()
        and stamp.exists()
        and json.loads(stamp.read_text(encoding="utf-8")).get("model_mtime") == key
    )
    if fresh:
        return np.load(path)
    model, _, ckpt = load_ranker(mdir)
    if list(ckpt["dense_names"]) != dense_names(processed):
        raise ValueError(f"{tag}: dense inputs changed since training; retrain the ranker")
    table = article_table(processed, load_embeddings(processed))
    data = split_inputs(processed, str(ckpt["train"]["setting"]), split, model.towers.cfg.max_hist)
    t0 = time.perf_counter()
    logits = score_split(model, table, data)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, logits)
    stamp.write_text(
        json.dumps({"model_mtime": key, "seconds": round(time.perf_counter() - t0, 1)}),
        encoding="utf-8",
    )
    return logits


def _baseline_arrays(processed: Path, split: str, name: str, imp_id: NDArray[np.int64]) -> Any:
    path = processed / "eval" / split / f"{name}.npz"
    if not path.exists():
        return None
    z = np.load(path)
    if not np.array_equal(z["imp_id"], imp_id):
        raise ValueError(f"{path} is not aligned with the split's impressions")
    return {m: z[m] for m in METRIC_NAMES}


def _best_s_baseline(dataset: str, split: str) -> str | None:
    p = repo_root() / "results" / "metrics" / f"baselines_{dataset}_{split}.json"
    if not p.exists():
        return None
    models = json.loads(p.read_text(encoding="utf-8"))["models"]
    best = [m for m, v in models.items() if v.get("is_best_setting_s")]
    return best[0] if best else None


def evaluate_rankers(
    dataset: str,
    split: str,
    seed_tags: dict[str, tuple[str, ...]] | None = None,
    n_boot: int = 2000,
    figures: bool = True,
) -> dict[str, Any]:
    require_unlocked(split)
    seed_tags = seed_tags or SEED_TAGS
    processed = get_dataset(dataset).processed_dir
    ctx = EvalContext(processed, split)
    sd = ctx.split
    users = sd.user_idx
    best_s = _best_s_baseline(dataset, split)
    out: dict[str, Any] = {
        "dataset": dataset,
        "split": split,
        "n_impressions": sd.n_imp,
        "best_setting_s_baseline": best_s,
        "settings": {},
    }
    for setting, tags in seed_tags.items():
        present = [t for t in tags if (ranker_dir(dataset, t) / "model.pt").exists()]
        if not present:
            continue
        runs: dict[str, Any] = {}
        arrays: list[dict[str, FloatArray]] = []
        for tag in present:
            t0 = time.perf_counter()
            from winnow_ml.train.ranker import load_ranker

            _, cal, ckpt = load_ranker(ranker_dir(dataset, tag))
            logits = score_ranker(dataset, tag, split, processed)
            probs = cal(logits)
            rank = evaluate_ranking(sd, logits, ctx.seen, ctx.meta)
            runs[tag] = {
                "seed": int(ckpt["train"]["seed"]),
                "ranking": rank.flat(),
                "by_category": rank.by_category,
                "diversity": topk_diversity(
                    sd.cand, logits, sd.offsets, ctx.emb, ctx.meta.category
                ),
                "calibration": {"ece": ece(probs, sd.label), "calibrator": cal.to_dict()},
                "seconds": round(time.perf_counter() - t0, 1),
            }
            arrays.append(rank.per_impression)
            if figures:
                plot_reliability(
                    probs,
                    sd.label,
                    f"ranker {tag}, {dataset} {split}",
                    repo_root()
                    / "results"
                    / "figures"
                    / f"calibration_{dataset}_{split}_ranker-{tag}.png",
                )
            print(
                f"  [ranker {tag}] nDCG@10 {runs[tag]['ranking']['ndcg@10']:.4f}, "
                f"AUC {runs[tag]['ranking']['auc']:.4f}, ECE {runs[tag]['calibration']['ece']:.4f}",
                flush=True,
            )
        mean_arr = {m: np.mean([a[m] for a in arrays], axis=0) for m in METRIC_NAMES}
        boot: dict[str, FloatArray] = {f"ranker|{m}": mean_arr[m] for m in METRIC_NAMES}
        refs = [best_s] if setting == "S" else [O_BASELINE, best_s]
        compared: list[str] = []
        for ref in refs:
            base = _baseline_arrays(processed, split, ref, sd.imp_id) if ref else None
            if base is None or ref is None:
                continue
            compared.append(ref)
            for m in METRIC_NAMES:
                boot[f"ranker-{ref}|{m}"] = mean_arr[m] - base[m]
        ci = cluster_bootstrap(boot, users, n_boot=n_boot, seed=0)
        summary: dict[str, dict[str, float]] = {}
        for section in ("ranking", "diversity", "calibration"):
            first = runs[present[0]][section]
            for k, v in first.items():
                if isinstance(v, float | int):
                    summary[f"{section}/{k}"] = seed_summary([runs[t][section][k] for t in present])
        out["settings"][setting] = {
            "tags": present,
            "runs": runs,
            "summary": summary,
            "ci95": {m: ci[f"ranker|{m}"].as_dict() for m in METRIC_NAMES},
            "diff_vs": {
                ref: {m: ci[f"ranker-{ref}|{m}"].as_dict() for m in METRIC_NAMES}
                for ref in compared
            },
        }
    path = repo_root() / "results" / "metrics" / f"winnow_{dataset}_{split}.json"
    write_json(path, out)
    print(f"[eval] wrote {path}", flush=True)
    return out
