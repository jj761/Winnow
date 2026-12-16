"""Turning raw state features into the ranker's dense inputs, and logits into probabilities.

Shared by training (``winnow_ml``) and serving (``recsvc``) so both standardize features the
same way. ``norm`` is the per-feature table exported as ``feature_spec.json["normalization"]``
(transform, mean, std and the default that replaces a missing value); ``names`` is the ranker's
dense input order (``feature_spec.json["dense_inputs"]``): every state feature, then a
``<name>_missing`` indicator for each feature that was ever missing in training.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray

from winnow_core.features.spec import STATE_FEATURE_NAMES


def transform(x: NDArray[np.float64], kind: str) -> NDArray[np.float64]:
    if kind == "log1p":
        return np.log1p(np.maximum(x, 0.0))
    if kind == "none":
        return x
    raise ValueError(f"unknown transform {kind!r}")


def dense_block(
    raw: NDArray[np.float64], norm: Mapping[str, Mapping[str, Any]], names: Sequence[str]
) -> NDArray[np.float32]:
    """Model inputs from raw state features (columns in ``STATE_FEATURE_NAMES`` order, NaN =
    missing): standardized values (missing -> the feature's default), then the indicators."""
    col = {n: j for j, n in enumerate(names)}
    block = np.zeros((len(raw), len(names)), dtype=np.float32)
    for k, name in enumerate(STATE_FEATURE_NAMES):
        st = norm[name]
        x = raw[:, k]
        miss = np.isnan(x)
        x = np.where(miss, float(st["default"]), x)
        block[:, col[name]] = (transform(x, str(st["transform"])) - float(st["mean"])) / float(
            st["std"]
        )
        if f"{name}_missing" in col:
            block[:, col[f"{name}_missing"]] = miss
    return block


def calibrate(logits: NDArray[np.floating], cal: Mapping[str, Any]) -> NDArray[np.float64]:
    """P(click) from logits with an exported calibrator ``{"kind", "a", "b"}``:
    ``sigmoid(a * logit + b)`` (temperature scaling is ``a = 1 / T``, ``b = 0``)."""
    z = float(cal.get("a", 1.0)) * np.asarray(logits, dtype=np.float64) + float(cal.get("b", 0.0))
    return 1.0 / (1.0 + np.exp(-z))
