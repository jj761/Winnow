"""Turning ranker logits into P(click).

The ranker trains on groups of 1 click + K non-clicks, so its raw logits imply a click rate near
1 / (K + 1), far above MIND's ~4%. Two post-hoc maps are fitted on val by minimizing the log
loss (L-BFGS):

* **temperature:** ``p = sigmoid(z / T)``; one parameter, cannot move the base rate;
* **Platt:** ``p = sigmoid(a * z + b)``; the intercept absorbs the sampling shift.

Both keep the order of candidates, so ranking metrics do not change. ``best`` picks the one with
the lower log loss on the data it was fitted on.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn.functional as F
from numpy.typing import NDArray


@dataclass(frozen=True)
class Calibrator:
    kind: str  # "temperature" | "platt" | "identity"
    a: float = 1.0  # temperature: a = 1 / T
    b: float = 0.0

    def __call__(self, logits: NDArray[np.floating]) -> NDArray[np.float64]:
        z = self.a * np.asarray(logits, dtype=np.float64) + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def to_dict(self) -> dict[str, float | str]:
        return asdict(self)


def _fit(logits: NDArray[np.floating], labels: NDArray[np.integer], intercept: bool) -> Calibrator:
    z = torch.as_tensor(np.asarray(logits, dtype=np.float64))
    y = torch.as_tensor(np.asarray(labels, dtype=np.float64))
    a = torch.ones((), dtype=torch.float64, requires_grad=True)
    b = torch.zeros((), dtype=torch.float64, requires_grad=intercept)
    params = [a, b] if intercept else [a]
    opt = torch.optim.LBFGS(params, lr=0.5, max_iter=200, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(a * z + b, y)
        loss.backward()
        return loss

    opt.step(closure)
    return Calibrator("platt" if intercept else "temperature", a.item(), b.item())


def fit_temperature(logits: NDArray[np.floating], labels: NDArray[np.integer]) -> Calibrator:
    return _fit(logits, labels, intercept=False)


def fit_platt(logits: NDArray[np.floating], labels: NDArray[np.integer]) -> Calibrator:
    return _fit(logits, labels, intercept=True)


def log_loss(probs: NDArray[np.floating], labels: NDArray[np.integer]) -> float:
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1 - 1e-7)
    y = np.asarray(labels, dtype=np.float64)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def fit_best(logits: NDArray[np.floating], labels: NDArray[np.integer]) -> Calibrator:
    cands = [fit_temperature(logits, labels), fit_platt(logits, labels)]
    return min(cands, key=lambda c: log_loss(c(logits), labels))
