"""Statistics for offline results.

* **Cluster bootstrap over users.** Impressions of one user are correlated, so resampling
  impressions independently would make intervals too narrow. Each resample draws users with
  replacement and keeps all of a drawn user's impressions. A metric's resampled value is the
  mean over the impressions included (users drawn twice count twice), matching how the point
  estimate averages over impressions. Percentile intervals.
* **Paired differences.** Pass ``a - b`` per impression (same impressions, same users) to
  get the interval of a difference; the same seed gives the same resamples for every metric.
* **Seeds.** Mean and sample standard deviation (ddof=1) over training seeds.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

N_BOOT = 2000


@dataclass(frozen=True)
class Interval:
    mean: float
    lo: float
    hi: float
    se: float  # bootstrap standard error

    def as_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "lo": self.lo, "hi": self.hi, "se": self.se}


def cluster_bootstrap(
    values: Mapping[str, NDArray[np.floating]],
    users: NDArray[np.integer],
    n_boot: int = N_BOOT,
    seed: int = 0,
    level: float = 0.95,
    batch: int = 50,
) -> dict[str, Interval]:
    """Percentile bootstrap interval of the impression-mean of each array in ``values``,
    resampling users. NaN entries (metric undefined for that impression) are ignored."""
    names = list(values)
    if not names:
        return {}
    _, u = np.unique(np.asarray(users), return_inverse=True)
    n_users = int(u.max()) + 1 if len(u) else 0
    sums = np.zeros((n_users, len(names)))
    counts = np.zeros((n_users, len(names)))
    point: list[float] = []
    for j, name in enumerate(names):
        v = np.asarray(values[name], dtype=np.float64)
        if len(v) != len(u):
            raise ValueError(f"{name}: one value per impression expected")
        ok = ~np.isnan(v)
        sums[:, j] = np.bincount(u[ok], weights=v[ok], minlength=n_users)
        counts[:, j] = np.bincount(u[ok], minlength=n_users)
        point.append(float(v[ok].mean()) if ok.any() else float("nan"))

    rng = np.random.default_rng(seed)
    draws = np.empty((n_boot, len(names)))
    for start in range(0, n_boot, batch):
        b = min(batch, n_boot - start)
        w = np.stack(
            [np.bincount(rng.integers(0, n_users, n_users), minlength=n_users) for _ in range(b)]
        ).astype(np.float64)
        with np.errstate(invalid="ignore", divide="ignore"):
            draws[start : start + b] = (w @ sums) / (w @ counts)
    alpha = (1.0 - level) / 2.0
    out: dict[str, Interval] = {}
    for j, name in enumerate(names):
        d = draws[:, j]
        d = d[~np.isnan(d)]
        if len(d) == 0:
            out[name] = Interval(point[j], float("nan"), float("nan"), float("nan"))
            continue
        lo, hi = np.quantile(d, [alpha, 1.0 - alpha])
        out[name] = Interval(point[j], float(lo), float(hi), float(d.std(ddof=1)))
    return out


def seed_summary(values: Sequence[float]) -> dict[str, float]:
    """Mean and sample std over seeds (std is 0 for a single seed)."""
    v = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(v.mean()),
        "std": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
        "n_seeds": float(len(v)),
    }
