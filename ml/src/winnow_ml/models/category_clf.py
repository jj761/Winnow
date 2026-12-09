"""Category and subcategory classifiers on text embeddings (`winnow train category-clf`).

Live articles arrive without MIND's categories, so every feature that uses a category is built
from *predicted* categories, offline as well as online. Training on MIND's true labels would give
the ranker a cleaner signal than it will ever see live.

* **Model:** standardized embeddings, then multinomial logistic regression, one for the
  category and one for the subcategory (the ``N_SUB`` most frequent subcategories, the rest
  mapped to ``other``). ``C`` is chosen by 3-fold cross-validation on the training part of the
  holdout split.
* **Holdout:** a stratified 10% of articles, never used for fitting, gives accuracy and macro-F1.
* **Cross-fitting:** articles are split into ``N_FOLDS`` folds; each article's prediction comes
  from the model trained on the other folds, so no article's category feature comes from a model
  that saw its label.
* **Final model:** trained on every labelled article; it classifies live articles.

Categories with fewer than ``MIN_CLASS`` articles cannot be learnt (MIND-large has three with one
or two articles). Their articles are left out of fitting and scoring and still get predictions.
Subcategories with fewer than ``MIN_CLASS`` articles go to ``other``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import polars as pl
from numpy.typing import NDArray
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import KFold, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from winnow_ml.util import write_json

N_FOLDS = 5
N_SUB = 60
MIN_CLASS = 20
OTHER = "other"
C_GRID = (0.01, 0.1, 1.0)
HOLDOUT = 0.1
MAX_ITER = 2000


@dataclass(frozen=True)
class Task:
    name: str  # "category" | "subcategory"
    labels: NDArray[np.str_]  # per article (rows of ``news``)
    trainable: NDArray[np.bool_]  # article may be used for fitting and scoring
    classes: tuple[str, ...]  # sorted vocabulary; a class's code is its index


def make_tasks(news: pl.DataFrame) -> tuple[Task, Task]:
    cat = news["category"].to_numpy().astype(str)
    names, counts = np.unique(cat, return_counts=True)
    keep = set(names[counts >= MIN_CLASS].tolist())
    trainable = np.array([c in keep for c in cat])
    cat_task = Task("category", cat, trainable, tuple(sorted(keep)))

    sub = news["subcategory"].to_numpy().astype(str)
    s_names, s_counts = np.unique(sub[trainable], return_counts=True)
    order = np.lexsort((s_names, -s_counts))  # most frequent first, ties by name
    order = order[s_counts[order] >= MIN_CLASS]
    top = set(s_names[order[:N_SUB]].tolist())
    sub_lab = np.where(np.isin(sub, list(top)), sub, OTHER)
    sub_task = Task("subcategory", sub_lab, trainable, tuple(sorted({*top, OTHER})))
    return cat_task, sub_task


def _fit(x: NDArray[np.float32], y: NDArray[np.str_], c: float) -> Pipeline:
    """Standardize, then multinomial logistic regression (lbfgs). Unit-length embeddings have
    tiny per-dimension scales; standardizing them makes lbfgs converge in far fewer steps."""
    return make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=MAX_ITER)).fit(x, y)


def _scores(y: NDArray[np.str_], pred: NDArray[np.str_]) -> dict[str, float]:
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro")),
        "n": len(y),
    }


def choose_c(
    x: NDArray[np.float32], y: NDArray[np.str_], grid: tuple[float, ...], seed: int
) -> tuple[float, dict[str, float]]:
    """``C`` with the best mean macro-F1 over 3 stratified folds."""
    folds = list(StratifiedKFold(3, shuffle=True, random_state=seed).split(x, y))
    cv: dict[str, float] = {}
    for c in grid:
        f1s = [
            f1_score(y[te], _fit(x[tr], y[tr], c).predict(x[te]), average="macro")
            for tr, te in folds
        ]
        cv[f"{c:g}"] = float(np.mean(f1s))
    best = max(grid, key=lambda c: cv[f"{c:g}"])
    return best, cv


def fold_ids(n: int, seed: int) -> NDArray[np.int8]:
    """Cross-fitting fold of every article."""
    fold = np.empty(n, dtype=np.int8)
    for k, (_, te) in enumerate(
        KFold(N_FOLDS, shuffle=True, random_state=seed).split(np.arange(n))
    ):
        fold[te] = k
    return fold


def cross_fit(
    x: NDArray[np.float32], task: Task, fold: NDArray[np.int8], c: float
) -> tuple[NDArray[np.int16], NDArray[np.float32], list[NDArray[np.int64]]]:
    """Out-of-fold predicted codes and confidences for every article, plus the rows each fold's
    model was trained on (for the leakage test)."""
    code = np.full(len(x), -1, dtype=np.int16)
    conf = np.zeros(len(x), dtype=np.float32)
    trained_on: list[NDArray[np.int64]] = []
    vocab = {c_: i for i, c_ in enumerate(task.classes)}
    for k in range(N_FOLDS):
        tr = np.flatnonzero((fold != k) & task.trainable)
        model = _fit(x[tr], task.labels[tr], c)
        te = np.flatnonzero(fold == k)
        proba = model.predict_proba(x[te])
        cols = np.array([vocab[c_] for c_ in model.classes_.tolist()], dtype=np.int16)
        code[te] = cols[proba.argmax(axis=1)]
        conf[te] = proba.max(axis=1)
        trained_on.append(tr)
    return code, conf, trained_on


def run_task(
    x: NDArray[np.float32], task: Task, fold: NDArray[np.int8], seed: int, log: bool = True
) -> tuple[dict[str, Any], NDArray[np.int16], NDArray[np.float32], Pipeline]:
    t0 = time.perf_counter()
    lab = np.flatnonzero(task.trainable)
    y = task.labels[lab]
    tr, te = train_test_split(lab, test_size=HOLDOUT, stratify=y, random_state=seed)
    c, cv = choose_c(x[tr], task.labels[tr], C_GRID, seed)
    if log:
        print(f"  [{task.name}] macro-F1 by C (3-fold CV): {cv} -> C={c:g}", flush=True)
    holdout_model = _fit(x[tr], task.labels[tr], c)
    holdout = _scores(task.labels[te], holdout_model.predict(x[te]))
    code, conf, _ = cross_fit(x, task, fold, c)
    pred = np.asarray(task.classes)[code]
    oof = _scores(task.labels[lab], pred[lab])
    final = _fit(x[lab], y, c)
    if log:
        print(
            f"  [{task.name}] holdout acc={holdout['accuracy']:.4f} macro-F1={holdout['macro_f1']:.4f}; "
            f"cross-fitted acc={oof['accuracy']:.4f} macro-F1={oof['macro_f1']:.4f}",
            flush=True,
        )
    metrics = {
        "classes": list(task.classes),
        "C": c,
        "cv_macro_f1_by_C": cv,
        "holdout": holdout,
        "cross_fitted": oof,
        "n_train_articles": len(lab),
        "n_untrainable_articles": int((~task.trainable).sum()),
        "seconds": round(time.perf_counter() - t0, 1),
    }
    return metrics, code, conf, final


def pred_path(processed: Path) -> Path:
    return processed / "news_pred_cat.parquet"


def vocab_path(processed: Path) -> Path:
    return processed / "news_pred_cat.vocab.json"


def train_category_clf(
    processed: Path,
    emb: NDArray[np.floating],
    model_dir: Path,
    seed: int = 0,
    log: bool = True,
) -> dict[str, Any]:
    """Fit both classifiers, write cross-fitted predictions for every article to
    ``news_pred_cat.parquet`` and the final models to ``model_dir``; return the metrics."""
    news = pl.read_parquet(
        processed / "news.parquet", columns=["news_idx", "category", "subcategory"]
    )
    idx = news["news_idx"].to_numpy()
    x = np.asarray(emb[idx], dtype=np.float32)
    fold = fold_ids(len(idx), seed)
    cat_task, sub_task = make_tasks(news)
    out: dict[str, Any] = {"n_articles": len(idx), "n_folds": N_FOLDS, "seed": seed}
    cols: dict[str, Any] = {"news_idx": idx, "fold": fold}
    model_dir.mkdir(parents=True, exist_ok=True)
    for task, short in ((cat_task, "cat"), (sub_task, "sub")):
        metrics, code, conf, final = run_task(x, task, fold, seed, log)
        out[task.name] = metrics
        cols[f"pred_{short}"] = np.asarray(task.classes)[code]
        cols[f"pred_{short}_code"] = code
        cols[f"pred_{short}_conf"] = conf
        joblib.dump({"model": final, "classes": task.classes}, model_dir / f"{task.name}.joblib")
    pl.DataFrame(cols).write_parquet(pred_path(processed))
    vocab = {"category": list(cat_task.classes), "subcategory": list(sub_task.classes)}
    write_json(vocab_path(processed), vocab)
    return out


def load_pred_codes(
    processed: Path,
) -> tuple[NDArray[np.int16], NDArray[np.int16], dict[str, list[str]]]:
    """Predicted category and subcategory code per ``news_idx`` (-1 for the padding row)."""
    p = pl.read_parquet(pred_path(processed))
    n_rows = int(p["news_idx"].max()) + 1  # type: ignore[arg-type]
    cat = np.full(n_rows, -1, dtype=np.int16)
    sub = np.full(n_rows, -1, dtype=np.int16)
    idx = p["news_idx"].to_numpy()
    cat[idx] = p["pred_cat_code"].to_numpy()
    sub[idx] = p["pred_sub_code"].to_numpy()
    vocab: dict[str, list[str]] = json.loads(vocab_path(processed).read_text(encoding="utf-8"))
    return cat, sub, vocab
