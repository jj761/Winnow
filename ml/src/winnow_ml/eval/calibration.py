"""Calibration of predicted click probabilities.

* **ECE** (expected calibration error): 15 equal-width bins on [0, 1];
  ``sum_b (n_b / n) * |mean prediction_b - click rate_b|``.
* **Reliability diagram:** click rate against mean prediction per bin.

Only scores that claim to be P(click) are evaluated (e.g. a smoothed CTR, or a calibrated
ranker), never raw ranking scores.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from numpy.typing import NDArray

N_BINS = 15


def reliability(
    probs: NDArray[np.floating], labels: NDArray[np.integer], n_bins: int = N_BINS
) -> dict[str, NDArray[np.float64]]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(labels, dtype=np.float64)
    if len(p) and (p.min() < 0 or p.max() > 1):
        raise ValueError("probabilities must lie in [0, 1]")
    b = np.minimum((p * n_bins).astype(np.int64), n_bins - 1)
    count = np.bincount(b, minlength=n_bins).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean_p = np.bincount(b, weights=p, minlength=n_bins) / count
        rate = np.bincount(b, weights=y, minlength=n_bins) / count
    return {"count": count, "mean_pred": mean_p, "click_rate": rate}


def ece(probs: NDArray[np.floating], labels: NDArray[np.integer], n_bins: int = N_BINS) -> float:
    r = reliability(probs, labels, n_bins)
    n = r["count"].sum()
    if n == 0:
        return float("nan")
    ok = r["count"] > 0
    return float((r["count"][ok] / n * np.abs(r["mean_pred"][ok] - r["click_rate"][ok])).sum())


def plot_reliability(
    probs: NDArray[np.floating], labels: NDArray[np.integer], title: str, out: Path
) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    r = reliability(probs, labels)
    ok = r["count"] > 0
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.plot([0, 1], [0, 1], color="0.6", lw=1, ls="--", label="perfect")
    ax.plot(r["mean_pred"][ok], r["click_rate"][ok], marker="o", lw=1.5, label="observed")
    hi = float(max(np.nanmax(r["mean_pred"][ok]), np.nanmax(r["click_rate"][ok]))) * 1.1
    ax.set_xlim(0, hi)
    ax.set_ylim(0, hi)
    ax.set_xlabel("mean predicted P(click)")
    ax.set_ylabel("observed click rate")
    ax.set_title(f"{title}\nECE = {ece(probs, labels):.4f}", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=120)
    plt.close(fig)
