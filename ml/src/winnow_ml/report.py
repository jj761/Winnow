"""`winnow report`: regenerate docs/RESULTS.md from the result files in results/.

Reads ``results/metrics/baselines_<dataset>_<split>.json`` (real datasets only),
``results/metrics/encoder_bakeoff_<dataset>.json`` and
``results/reference/mind_paper_table3.yaml``. Everything in RESULTS.md comes from those
files, so the document can always be rebuilt and never drifts from the numbers.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import yaml

from winnow_ml.eval.retrieval import KS
from winnow_ml.paths import repo_root

DATASETS = ("mind-large", "mind-small")
MODEL_LABEL = {
    "random": "random",
    "popularity-s": "popularity-S",
    "popularity-o": "popularity-O",
    "content-cosine": "content-cosine",
    "bpr-mf": "BPR-MF",
}
METRICS = ("auc", "mrr", "ndcg@5", "ndcg@10")
HEAD = {"auc": "AUC", "mrr": "MRR", "ndcg@5": "nDCG@5", "ndcg@10": "nDCG@10"}


def _f(x: float, nd: int = 4) -> str:
    return "n/a" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{nd}f}"


def _ms(s: dict[str, float], nd: int = 4) -> str:
    """mean, plus +- std when there is more than one seed."""
    if s["n_seeds"] > 1:
        return f"{_f(s['mean'], nd)} ± {_f(s['std'], nd)}"
    return _f(s["mean"], nd)


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return out


def _baselines_section(res: dict[str, Any]) -> list[str]:
    ds, split = res["dataset"], res["split"]
    models: dict[str, Any] = res["models"]
    lines = [
        f"### {ds}, {split}",
        "",
        f"{res['n_impressions']:,} impressions, {res['n_users']:,} users, "
        f"{res['n_candidates']:,} candidates. Mean ± std over seeds where a model has seeds "
        f"({', '.join(str(s) for s in res['config']['seeds'])}); 95% intervals are cluster "
        "bootstrap over users (2,000 resamples).",
        "",
        "**Setting S** (History field and training period only):",
        "",
    ]
    s_models = [m for m, v in models.items() if v["setting"] == "S"]
    o_models = [m for m, v in models.items() if v["setting"] == "O"]
    best = next((m for m in s_models if models[m]["is_best_setting_s"]), None)
    header = [
        "Model",
        *[HEAD[m] for m in METRICS],
        "nDCG@10 95% CI",
        f"Δ nDCG@10 vs {MODEL_LABEL.get(best or '', best)} [95% CI]",
    ]
    rows = []
    for m in sorted(s_models, key=lambda k: models[k]["summary"]["ranking/ndcg@10"]["mean"]):
        v = models[m]
        ci = v["ci95"]["ndcg@10"]
        d = v.get("diff_vs_best", {}).get("ndcg@10")
        diff = f"{d['mean']:+.4f} [{d['lo']:+.4f}, {d['hi']:+.4f}]" if d else "best"
        rows.append(
            [MODEL_LABEL.get(m, m)]
            + [_ms(v["summary"][f"ranking/{k}"]) for k in METRICS]
            + [f"[{_f(ci['lo'])}, {_f(ci['hi'])}]", diff]
        )
    lines += _table(header, rows)
    if o_models:
        lines += [
            "",
            "**Setting O** (also as-of events of the evaluated period strictly before each impression; not comparable with setting S or published numbers):",
            "",
        ]
        rows = []
        for m in o_models:
            v = models[m]
            info = v["seeds"]["0"]["info"]
            ci = v["ci95"]["ndcg@10"]
            rows.append(
                [
                    f"{MODEL_LABEL.get(m, m)} (κ = {info.get('kappa', 'n/a'):g})"
                    if "kappa" in info
                    else MODEL_LABEL.get(m, m)
                ]
                + [_ms(v["summary"][f"ranking/{k}"]) for k in METRICS]
                + [f"[{_f(ci['lo'])}, {_f(ci['hi'])}]"]
            )
        lines += _table(["Model", *[HEAD[m] for m in METRICS], "nDCG@10 95% CI"], rows)

    first = next(iter(models.values()))["seeds"]["0"]["ranking"]
    lines += [
        "",
        f"**Seen vs new candidates** (seen: {int(first['seen/n_impressions']):,} impressions; "
        f"new: {int(first['new/n_impressions']):,}; compare models within a column group, not seen with new):",
        "",
    ]
    rows = []
    for m, v in models.items():
        s = v["summary"]
        rows.append(
            [MODEL_LABEL.get(m, m), v["setting"]]
            + [_ms(s[f"ranking/{sl}/{k}"]) for sl in ("seen", "new") for k in ("auc", "ndcg@10")]
        )
    lines += _table(
        ["Model", "Setting", "seen AUC", "seen nDCG@10", "new AUC", "new nDCG@10"], rows
    )

    retr = {m: v for m, v in models.items() if "retrieval/pool/size" in v["summary"]}
    if retr:
        r0 = next(iter(retr.values()))["summary"]
        lines += [
            "",
            f"**Retrieval Recall@K** of clicked articles: against the day pool "
            f"({int(r0['retrieval/pool/size']['mean']):,} articles) and the corpus known by that day "
            f"({int(r0['retrieval/corpus/size']['mean']):,} articles). popularity-O changes within the day and is not evaluated here.",
            "",
        ]
        header = ["Model", *[f"pool R@{k}" for k in KS], "corpus R@100", "corpus R@500"]
        rows = []
        for m, v in retr.items():
            s = v["summary"]
            rows.append(
                [MODEL_LABEL.get(m, m)]
                + [_ms(s[f"retrieval/pool/recall@{k}"]) for k in KS]
                + [_ms(s[f"retrieval/corpus/recall@{k}"]) for k in (100, 500)]
            )
        lines += _table(header, rows)

    lines += [
        "",
        "**Top-10 diversity and calibration** (ECE only for scores that are click probabilities):",
        "",
    ]
    rows = []
    for m, v in models.items():
        s = v["summary"]
        cal = s.get("calibration/ece")
        rows.append(
            [
                MODEL_LABEL.get(m, m),
                _ms(s["diversity/ild@10"]),
                _ms(s["diversity/cat_coverage@10"], 2),
                _ms(cal) if cal else "n/a",
            ]
        )
    lines += _table(["Model", "ILD@10", "categories in top 10", "ECE (15 bins)"], rows)
    for m in models:
        fig = f"results/figures/calibration_{ds}_{split}_{m}.png"
        if (repo_root() / fig).exists():
            lines += ["", f"Reliability diagram ({MODEL_LABEL.get(m, m)}): `{fig}`"]

    cats = sorted({c for v in models.values() for c in v["seeds"]["0"]["by_category"]})
    if cats:
        lines += ["", "<details><summary>nDCG@10 by candidate category (seed 0)</summary>", ""]
        header = ["Category", "impressions", *[MODEL_LABEL.get(m, m) for m in models]]
        rows = []
        for c in cats:
            n = max(
                v["seeds"]["0"]["by_category"].get(c, {}).get("n_impressions", 0)
                for v in models.values()
            )
            rows.append(
                [c, f"{int(n):,}"]
                + [
                    _f(v["seeds"]["0"]["by_category"].get(c, {}).get("ndcg@10", float("nan")))
                    for v in models.values()
                ]
            )
        lines += [*_table(header, rows), "", "</details>"]

    bpr = models.get("bpr-mf")
    if bpr:
        infos = [r["info"] for r in bpr["seeds"].values()]
        cfg = infos[0]["config"]
        lines += [
            "",
            f"BPR-MF: {infos[0]['n_pairs']:,} training pairs ({infos[0]['n_impression_pairs']:,} from impressions), "
            f"{infos[0]['n_known_items']:,} known articles, dim {cfg['dim']}, lr {cfg['lr']}, L2 {cfg['reg']}, "
            f"{cfg['negatives']} negatives; best epoch by seed: "
            + ", ".join(f"{i['seed']}: {i['best_epoch']}" for i in infos)
            + ".",
        ]
    popo = models.get("popularity-o")
    if popo:
        info = popo["seeds"]["0"]["info"]
        grid = ", ".join(
            f"{float(k):g}: {v:.4f}" for k, v in info.get("kappa_grid_val_ndcg@10", {}).items()
        )
        if grid:
            lines += ["", f"popularity-O prior strength κ chosen on val by nDCG@10 ({grid})."]
    return lines


def _bakeoff_section(root: Path) -> list[str]:
    lines: list[str] = []
    for ds in DATASETS:
        p = root / "results" / "metrics" / f"encoder_bakeoff_{ds}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        rows = [
            [enc, _f(m["auc"]), _f(m["ndcg@10"]), _f(m["seen/ndcg@10"]), _f(m["new/ndcg@10"])]
            for enc, m in r["results"].items()
        ]
        lines += [
            f"{ds} (val, chosen: **{r['best']}**):",
            "",
            *_table(["Encoder", "AUC", "nDCG@10", "seen nDCG@10", "new nDCG@10"], rows),
            "",
        ]
    return lines


def _classifier_section(root: Path) -> list[str]:
    lines: list[str] = []
    for ds in DATASETS:
        p = root / "results" / "metrics" / f"category_clf_{ds}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        rows = [
            [
                task,
                f"{len(r[task]['classes'])}",
                f"{r[task]['C']:g}",
                _f(r[task]["holdout"]["accuracy"]),
                _f(r[task]["holdout"]["macro_f1"]),
                _f(r[task]["cross_fitted"]["accuracy"]),
                _f(r[task]["cross_fitted"]["macro_f1"]),
            ]
            for task in ("category", "subcategory")
        ]
        lines += [
            f"{ds} ({r['n_articles']:,} articles, encoder {r.get('encoder', 'n/a')}):",
            "",
            *_table(
                [
                    "Task",
                    "classes",
                    "C",
                    "holdout accuracy",
                    "holdout macro-F1",
                    "cross-fitted accuracy",
                    "cross-fitted macro-F1",
                ],
                rows,
            ),
            "",
        ]
    return lines


TWO_TOWER_DEFAULTS = {
    "tau": 0.05,
    "hard_negatives": 4,
    "log_q": False,
    "max_hist": 50,
    "pooling": "transformer",
    "id_only": False,
    "item_tower": "mlp",
    "text_dropout": 0.0,
}


def _tt_change(cfg: dict[str, Any]) -> str:
    diff = [f"{k}={cfg[k]}" for k, v in TWO_TOWER_DEFAULTS.items() if k in cfg and cfg[k] != v]
    if cfg.get("seed", 0) != 0:
        diff.append(f"seed={cfg['seed']}")
    return ", ".join(diff) or "default"


def _cosine_val(root: Path, ds: str) -> dict[str, float] | None:
    p = root / "results" / "metrics" / f"baselines_{ds}_val.json"
    if not p.exists():
        return None
    r = json.loads(p.read_text(encoding="utf-8"))
    cc = r.get("models", {}).get("content-cosine", {}).get("seeds", {}).get("0")
    if not cc or "retrieval" not in cc:
        return None
    return {**cc["retrieval"], **cc["ranking"]}


def _two_tower_section(root: Path) -> list[str]:
    lines: list[str] = []
    for ds in DATASETS:
        runs = sorted((root / "results" / "metrics").glob(f"two_tower_{ds}_*.json"))
        if not runs:
            continue
        rows = []
        cc = _cosine_val(root, ds)
        if cc:
            rows.append(
                [
                    "content-cosine (baseline)",
                    "",
                    "",
                    _f(cc["pool/recall@100"]),
                    _f(cc["pool/recall@500"]),
                    _f(cc["corpus/recall@100"]),
                    _f(cc["auc"]),
                    _f(cc["ndcg@10"]),
                ]
            )
        for f in runs:
            r = json.loads(f.read_text(encoding="utf-8"))
            v = r["val"]
            rows.append(
                [
                    r["tag"],
                    _tt_change(r["train_config"]),
                    str(r["best_epoch"]),
                    _f(v["retrieval"]["pool/recall@100"]),
                    _f(v["retrieval"]["pool/recall@500"]),
                    _f(v["retrieval"]["corpus/recall@100"]),
                    _f(v["ranking"]["auc"]),
                    _f(v["ranking"]["ndcg@10"]),
                ]
            )
        lines += [
            f"{ds}, val:",
            "",
            *_table(
                [
                    "Run",
                    "Change from default",
                    "best epoch",
                    "pool R@100",
                    "pool R@500",
                    "corpus R@100",
                    "AUC",
                    "nDCG@10",
                ],
                rows,
            ),
            "",
        ]
    return lines


def _novelty_section(root: Path) -> list[str]:
    lines: list[str] = []
    for ds in DATASETS:
        p = root / "results" / "metrics" / f"novelty_{ds}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        any_m = next(iter(r["models"].values()))
        rows = [
            [
                name,
                _f(m["clicks/recall@100"]),
                _f(m["new/recall@100"]),
                _f(m["seen/recall@100"]),
                _f(m["new_within/recall@100"]),
                _f(m["seen_within/recall@100"]),
            ]
            for name, m in r["models"].items()
        ]
        lines += [
            f"{ds}, val ({any_m['new_click_share']:.1%} of clicks are on new articles; "
            f"day pool {any_m['new_within/mean_pool_size']:,.0f} new + "
            f"{any_m['seen_within/mean_pool_size']:,.0f} seen articles):",
            "",
            *_table(
                [
                    "Model",
                    "all clicks",
                    "new clicks",
                    "seen clicks",
                    "new, among new only",
                    "seen, among seen only",
                ],
                rows,
            ),
            "",
        ]
    return lines


def _ann_section(root: Path) -> list[str]:
    lines: list[str] = []
    for ds in DATASETS:
        p = root / "results" / "metrics" / f"ann_{ds}.json"
        if not p.exists():
            continue
        r = json.loads(p.read_text(encoding="utf-8"))
        ef = r["chosen_ef_search"]
        rows = []
        for name, pool in r["pools"].items():
            k = pool["k"]
            pick = next((x for x in pool["hnsw"]["sweep"] if x["ef_search"] == ef), None)
            rows.append(
                [
                    name,
                    f"{pool['size']:,}",
                    _f(pick[f"recall@{k}"]) if pick else "n/a",
                    _f(pick[f"eps_recall@{k}"]) if pick and f"eps_recall@{k}" in pick else "n/a",
                    _f(pool["exact"].get("score_span", float("nan")), 3),
                    f"{pick['p50_ms']:.2f} / {pick['p99_ms']:.2f}" if pick else "n/a",
                    f"{pool['exact']['p50_ms']:.2f} / {pool['exact']['p99_ms']:.2f}",
                    f"{pool['hnsw']['build_seconds']:.1f}",
                    f"{pool['hnsw']['megabytes']:.1f} / {pool['exact']['megabytes']:.1f}",
                ]
            )
        lines += [
            f"{ds}, two-tower `{r['tag']}` vectors, {r['queries']:,} val users as queries, "
            f"k = 500, efSearch {ef} (smallest with recall >= {r['target_recall']} on all "
            f"articles). Latency is one query at a time on one thread. ε-recall counts a returned "
            "article as found when its score is within ε of the exact 500th score; the score span "
            "is the mean gap between a user's exact 1st and 500th scores.",
            "",
            *_table(
                [
                    "Pool",
                    "vectors",
                    "HNSW recall@500",
                    f"ε-recall (ε={r.get('eps', 0.01)})",
                    "exact score span",
                    "HNSW p50 / p99 ms",
                    "exact p50 / p99 ms",
                    "HNSW build s",
                    "MB HNSW / exact",
                ],
                rows,
            ),
            "",
            f"![ANN recall vs latency](../results/figures/ann_{ds}.png)",
            "",
        ]
    return lines


RANKER_DEFAULTS = {
    "setting": "S",
    "freeze_towers": False,
    "attention": True,
    "dcn": True,
    "dense": True,
}


def _ranker_section(root: Path) -> list[str]:
    lines: list[str] = []
    for ds in DATASETS:
        runs = sorted((root / "results" / "metrics").glob(f"ranker_{ds}_*.json"))
        if not runs:
            continue
        rows: list[list[str]] = []
        bp = root / "results" / "metrics" / f"baselines_{ds}_val.json"
        if bp.exists():
            base = json.loads(bp.read_text(encoding="utf-8"))["models"]
            for name, m in base.items():
                sm = m["summary"]
                rows.append(
                    [
                        f"{MODEL_LABEL.get(name, name)} (baseline, {m['setting']})",
                        "",
                        "",
                        _ms(sm["ranking/auc"]),
                        _ms(sm["ranking/mrr"]),
                        _ms(sm["ranking/ndcg@10"]),
                        _ms(sm["ranking/seen/ndcg@10"]),
                        _ms(sm["ranking/new/ndcg@10"]),
                        "",
                    ]
                )
        for f in runs:
            r = json.loads(f.read_text(encoding="utf-8"))
            rk, cal = r["val"]["ranking"], r["val"]["calibration"]
            cfg = r["train_config"]
            diff = [f"{k}={cfg[k]}" for k, v in RANKER_DEFAULTS.items() if cfg.get(k, v) != v]
            if cfg.get("seed", 0) != 0:
                diff.append(f"seed={cfg['seed']}")
            rows.append(
                [
                    f"**ranker `{r['tag']}`** ({r['setting']})",
                    ", ".join(diff) or "default",
                    str(r["best_epoch"]),
                    _f(rk["auc"]),
                    _f(rk["mrr"]),
                    f"**{_f(rk['ndcg@10'])}**",
                    _f(rk.get("seen/ndcg@10", float("nan"))),
                    _f(rk.get("new/ndcg@10", float("nan"))),
                    f"{_f(cal['ece_uncalibrated'])} → {_f(cal['ece_cross_fitted'])} "
                    f"({cal['calibrator']['kind']})",
                ]
            )
        lines += [
            f"{ds}, val:",
            "",
            *_table(
                [
                    "Model",
                    "Change from default",
                    "best epoch",
                    "AUC",
                    "MRR",
                    "nDCG@10",
                    "seen nDCG@10",
                    "new nDCG@10",
                    "ECE raw → calibrated",
                ],
                rows,
            ),
            "",
        ]
    return lines


def _ci_str(d: dict[str, float]) -> str:
    return f"{_f(d['mean'])} [{_f(d['lo'])}, {_f(d['hi'])}]"


def _winnow_section(root: Path) -> list[str]:
    lines: list[str] = []
    for ds in DATASETS:
        for split in ("val", "test"):
            p = root / "results" / "metrics" / f"winnow_{ds}_{split}.json"
            if not p.exists():
                continue
            res = json.loads(p.read_text(encoding="utf-8"))
            rows: list[list[str]] = []
            for setting, v in res["settings"].items():
                sm = v["summary"]
                diffs = "; ".join(
                    f"vs {MODEL_LABEL.get(ref, ref)}: {_ci_str(d['ndcg@10'])}"
                    for ref, d in v["diff_vs"].items()
                )
                rows.append(
                    [
                        f"ranker ({setting})",
                        str(len(v["tags"])),
                        _ms(sm["ranking/ndcg@10"]),
                        _ci_str(v["ci95"]["ndcg@10"]),
                        _ms(sm["ranking/auc"]),
                        _ms(sm["ranking/mrr"]),
                        _ms(sm["ranking/new/ndcg@10"]),
                        _ms(sm["calibration/ece"]),
                        diffs,
                    ]
                )
            lines += [
                f"### {ds}, {split}",
                "",
                *_table(
                    [
                        "Model",
                        "seeds",
                        "nDCG@10 (mean ± std)",
                        "nDCG@10 95% CI",
                        "AUC",
                        "MRR",
                        "new nDCG@10",
                        "ECE",
                        "paired difference in nDCG@10 (95% CI)",
                    ],
                    rows,
                ),
                "",
            ]
    return lines


def _rerank_section(root: Path) -> list[str]:
    lines: list[str] = []
    for p in sorted((root / "results" / "metrics").glob("rerank_*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        base = r["ranker_only"]
        rows = [
            [
                "ranker only",
                _f(base["ndcg@10"]),
                _f(base["ild@10"]),
                _f(base["cat_coverage@10"], 2),
                "",
            ]
        ]
        for name, label in (
            ("dedupe_only", "duplicate removal only"),
            ("cap_only", "category cap only"),
        ):
            c = r.get("components", {}).get(name)
            if c:
                rows.append(
                    [label, _f(c["ndcg@10"]), _f(c["ild@10"]), _f(c["cat_coverage@10"], 2), ""]
                )
        ref = r["lambdas"]["1"]["ndcg@10"]
        for lam, v in sorted(r["lambdas"].items(), key=lambda kv: -float(kv[0])):
            mark = " **(chosen)**" if float(lam) == float(r["chosen_lambda"]) else ""
            rows.append(
                [
                    f"re-ranked, λ = {lam}{mark}",
                    _f(v["ndcg@10"]),
                    _f(v["ild@10"]),
                    _f(v["cat_coverage@10"], 2),
                    f"{(v['ndcg@10'] / ref - 1) * 100:+.2f}%",
                ]
            )
        lines += [
            f"### {r['dataset']}, {r['split']}, ranker `{r['tag']}`",
            "",
            *_table(
                ["Order", "nDCG@10", "ILD@10", "categories in top 10", "nDCG@10 vs λ = 1"], rows
            ),
            "",
            f"Pareto figure: `results/figures/{p.stem}.png`.",
            "",
        ]
    return lines


def _e2e_section(root: Path) -> list[str]:
    stage_label = {
        "retrieval": "retrieval order",
        "ranker": "ranked",
        "dedupe_only": "ranked, duplicates removed",
        "cap_only": "ranked, category cap",
        "reranked_lambda1": "both, λ = 1 (no MMR)",
        "reranked": "re-ranked (chosen λ)",
    }
    lines: list[str] = []
    for p in sorted((root / "results" / "metrics").glob("e2e_*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        st = r["stages"]
        rows = [
            [stage_label.get(name, name), _f(v["recall@10"]), _f(v["hit@10"])]
            for name, v in st.items()
        ]
        lines += [
            f"### {r['dataset']}, {r['split']}, ranker `{r['ranker']}` (setting {r['setting']}), "
            f"λ = {r['lambda']:g}",
            "",
            f"Retrieval keeps {r['retrieval/recall@' + str(r['k'])]:.1%} of clicks in its top "
            f"{r['k']} ({r['n_impressions']:,} impressions with a click).",
            "",
            *_table(["Top 10 taken from", "Recall@10", "Hit@10"], rows),
            "",
        ]
    return lines


def _cold_section(root: Path) -> list[str]:
    lines: list[str] = []
    for p in sorted((root / "results" / "metrics").glob("cold_start_*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        levels = r["levels"]
        rows = [
            [MODEL_LABEL.get(m, m), *[_f(by[n]["ndcg@10"]) if n in by else "" for n in levels]]
            for m, by in r["results"].items()
        ]
        pop = r["population"]
        lines += [
            f"### {r['dataset']}, {r['split']}: {pop['users']:,} users first seen in this split "
            f"({pop['impressions']:,} impressions)",
            "",
            *_table(["Model", *[f"{n}" for n in levels]], rows),
            "",
            f"Figure: `results/figures/{p.stem}.png`.",
            "",
        ]
    return lines


def _reference_section(root: Path) -> list[str]:
    p = root / "results" / "reference" / "mind_paper_table3.yaml"
    if not p.exists():
        return []
    ref = yaml.safe_load(p.read_text(encoding="utf-8"))
    rows = [[name, *[f"{x:.2f}" for x in vals]] for name, vals in ref["overall"].items()]
    return [
        "## Published reference numbers (context only)",
        "",
        f"From {ref['source'].strip()}, {ref['table']} Values in {ref['units']}; {ref['runs']}.",
        "",
        f"**Not comparable** with the numbers above. They are on the {ref['split']}. Winnow "
        "tunes on its val split (the last day of MIND's train file) and will report MIND dev "
        "as its test split.",
        "",
        *_table(["Method", "AUC", "MRR", "nDCG@5", "nDCG@10"], rows),
        "",
    ]


def render(root: Path | None = None) -> str:
    root = root or repo_root()
    lines = [
        "# Results",
        "",
        "> Generated by `uv run winnow report` from `results/`. Do not edit by hand; change the "
        "code or rerun the evaluation instead.",
        "",
        "Status: **validation only.** The test split stays locked until the offline freeze "
        "(`offline-freeze-1`); see [EVAL_PROTOCOL.md](EVAL_PROTOCOL.md).",
        "",
        "## Baselines",
        "",
    ]
    found = False
    for ds in DATASETS:
        for split in ("val", "test"):
            p = root / "results" / "metrics" / f"baselines_{ds}_{split}.json"
            if p.exists():
                found = True
                lines += [*_baselines_section(json.loads(p.read_text(encoding="utf-8"))), ""]
    if not found:
        lines += ["No baseline results yet: run `uv run winnow eval baselines -d mind-small`.", ""]
    bake = _bakeoff_section(root)
    if bake:
        lines += [
            "## Text encoder bake-off",
            "",
            "content-cosine on val; details in [DATA.md](DATA.md).",
            "",
            *bake,
        ]
    clf = _classifier_section(root)
    if clf:
        lines += [
            "## Category classifier",
            "",
            "Logistic regression on text embeddings; features use the cross-fitted predictions "
            "(each article predicted by a model that never saw it). Holdout: a stratified 10% "
            "of articles never used for fitting.",
            "",
            *clf,
        ]
    rk = _ranker_section(root)
    if rk:
        lines += [
            "## Ranker",
            "",
            "Scores every candidate of each val impression. Baseline rows repeat the table above "
            "(mean ± std over seeds where a baseline has seeds). ECE: raw sigmoid of the logit, then "
            "calibrated and 2-fold cross-fitted over users (each half scored by the other half's "
            "fit); 15 bins.",
            "",
            *rk,
        ]
    win = _winnow_section(root)
    if win:
        lines += [
            "## Winnow ranker over seeds",
            "",
            "Mean ± std over seeds 0-2; 95% intervals from a cluster bootstrap over users "
            "(2,000 resamples) of the per-impression metric averaged over seeds; paired "
            "differences per impression against the strongest setting-S baseline (and, for "
            "setting O, against popularity-O).",
            "",
            *win,
        ]
    rr = _rerank_section(root)
    if rr:
        lines += [
            "## Re-ranker",
            "",
            "The ranker's top 50 per impression go through duplicate removal (text cosine > "
            "0.92), MMR and a cap of 3 per category in each block of 10. λ is chosen on val: "
            "the highest ILD@10 within 1% (relative) of the nDCG@10 at λ = 1, i.e. without MMR.",
            "",
            *rr,
        ]
    e2e = _e2e_section(root)
    if e2e:
        lines += [
            "## Whole pipeline",
            "",
            "Retrieval of the top 500 of the day pool by the two-tower model, the ranker over "
            "those 500 with features computed at each impression's time, then the re-ranker. "
            "Recall@10 in retrieval order equals the two-tower's day-pool Recall@10.",
            "",
            *e2e,
        ]
    cold = _cold_section(root)
    if cold:
        lines += [
            "## Cold start",
            "",
            "nDCG@10 with each user's history cut to its newest 0 / 1 / 3 / 5 / 10 clicks / all, "
            "for users with no impression before the split (their state comes only from that "
            "history). *onboarding*: an empty history replaced by the 2 most clicked training "
            "articles from each of the user's 3 most read categories.",
            "",
            *cold,
        ]
    tt = _two_tower_section(root)
    if tt:
        lines += [
            "## Two-tower retrieval",
            "",
            "Recall@K of the clicked article: `pool` ranks the day's candidate pool, `corpus` "
            "every article. AUC and nDCG@10 score the impression's own candidates with the "
            "same vectors. One seed unless the tag says otherwise.",
            "",
            *tt,
        ]
    nov = _novelty_section(root)
    if nov:
        lines += [
            "### New vs seen articles",
            "",
            "Day-pool Recall@100 split by whether the clicked article appeared in training. The "
            "last two columns rank each group only among the pool's articles of the same group.",
            "",
            *nov,
        ]
    ann = _ann_section(root)
    if ann:
        lines += ["## ANN index (HNSW)", "", *ann]
    lines += _reference_section(root)
    return "\n".join(lines).rstrip() + "\n"


def write_results(root: Path | None = None) -> Path:
    root = root or repo_root()
    out = root / "docs" / "RESULTS.md"
    out.write_text(render(root), encoding="utf-8", newline="\n")
    return out
