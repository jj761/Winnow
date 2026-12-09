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
    lines += _reference_section(root)
    return "\n".join(lines).rstrip() + "\n"


def write_results(root: Path | None = None) -> Path:
    root = root or repo_root()
    out = root / "docs" / "RESULTS.md"
    out.write_text(render(root), encoding="utf-8", newline="\n")
    return out
