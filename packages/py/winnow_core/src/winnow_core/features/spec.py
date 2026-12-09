"""Declarative list of Winnow's as-of features and the constants that define them.

Offline (MIND replay) and online (Redis) use these exact definitions; the order of
``FEATURES`` is the column order of every feature table and of ``feature_spec.json``.

Time is in float seconds since the epoch (UTC). Counters live in ``BUCKET_SECONDS`` buckets;
a window of ``n`` buckets ending at bucket ``b`` covers buckets ``b - n + 1 .. b``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

BUCKET_SECONDS = 300  # 5-minute buckets, the same in both backends
WINDOWS: dict[str, int] = {"1h": 12, "6h": 72, "24h": 288}  # in buckets
RETAIN_BUCKETS = 300  # 25 h: longer than any lookback (24 h + one bucket for the pool snapshot)
SESSION_SECONDS = 30 * 60
HALF_LIFE_SECONDS = 7 * 24 * 3600.0  # category affinity decay
HIST_MAX = 50  # recent history items kept per user

# Beta smoothing of click-through rates. An article's CTR over a window is
# (clicks + KAPPA_ARTICLE * m) / (views + KAPPA_ARTICLE), where m is its category's 24 h CTR,
# itself smoothed towards DEFAULT_CTR: (c + KAPPA_CATEGORY * DEFAULT_CTR) / (v + KAPPA_CATEGORY).
KAPPA_ARTICLE = 1.0
KAPPA_CATEGORY = 100.0
DEFAULT_CTR = 0.04

# History entry kinds.
KIND_CLICK = 0  # a click observed by the system
KIND_SEED = 1  # a click from before the logged period (MIND's History field)
KIND_PSEUDO = 2  # onboarding topic article (not a real click)

# Keys of the per-user affinity map: category code, SUB_OFFSET + subcategory code, TOTAL.
SUB_OFFSET = 10_000
TOTAL = -1

# Counter namespaces.
A_VIEW, A_CLICK = "a_view", "a_click"  # per article
C_VIEW, C_CLICK = "c_view", "c_click"  # per category
UC_VIEW, UC_CLICK, UC_NI = "uc_view", "uc_click", "uc_ni"  # per (user, category)
NAMESPACES = (A_VIEW, A_CLICK, C_VIEW, C_CLICK, UC_VIEW, UC_CLICK, UC_NI)


def bucket_of(ts: float) -> int:
    return math.floor(ts / BUCKET_SECONDS)


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str  # "user" | "article" | "pair"
    description: str
    default: float  # fill value when the feature is undefined (NaN in the tables)
    transform: str = "none"  # "none" | "log1p", applied before standardization
    source: str = "state"  # "state": built from event state; "model": computed by a model
    windows: tuple[str, ...] = ()
    dtype: str = "float32"


FEATURES: tuple[FeatureSpec, ...] = (
    FeatureSpec("user_hist_len", "user", "real clicks known for the user", 0.0, "log1p"),
    FeatureSpec("user_is_pseudo", "user", "history is onboarding pseudo-history (0/1)", 0.0),
    FeatureSpec("user_sess_clicks_30m", "user", "user's clicks in the last 30 min", 0.0, "log1p"),
    FeatureSpec(
        "user_aff_cat",
        "user",
        "decayed share of the user's clicks in the candidate's category (half-life 7 days)",
        0.0,
    ),
    FeatureSpec(
        "user_aff_subcat",
        "user",
        "decayed share of the user's clicks in the candidate's subcategory",
        0.0,
    ),
    FeatureSpec(
        "user_fatigue_cat_24h",
        "user",
        "views of the candidate's category in the last 24 h that were not clicked",
        0.0,
        "log1p",
        windows=("24h",),
    ),
    FeatureSpec("art_age_hours", "article", "hours since the article was first seen", 0.0, "log1p"),
    FeatureSpec(
        "art_ctr_1h", "article", "smoothed CTR over 1 h", DEFAULT_CTR, windows=("1h", "24h")
    ),
    FeatureSpec(
        "art_ctr_6h", "article", "smoothed CTR over 6 h", DEFAULT_CTR, windows=("6h", "24h")
    ),
    FeatureSpec("art_ctr_24h", "article", "smoothed CTR over 24 h", DEFAULT_CTR, windows=("24h",)),
    FeatureSpec(
        "art_pop_pct_24h",
        "article",
        "percentile of the article's 24 h clicks within the pool (articles viewed in the 24 h "
        "before the current 5-minute bucket)",
        0.5,
        windows=("24h",),
    ),
    FeatureSpec("art_title_len", "article", "words in the normalized title", 0.0),
    FeatureSpec(
        "pair_hist_cos_max",
        "pair",
        "max cosine between the candidate's text embedding and the user's recent items",
        0.0,
    ),
    FeatureSpec(
        "pair_hist_cos_mean",
        "pair",
        "mean cosine between the candidate's text embedding and the user's recent items",
        0.0,
    ),
    FeatureSpec(
        "pair_top_cat", "pair", "candidate's category is the user's top category (0/1)", 0.0
    ),
    FeatureSpec(
        "pair_two_tower_cos",
        "pair",
        "cosine of the two-tower user and item vectors (computed by the model, from M4)",
        0.0,
        source="model",
    ),
)

STATE_FEATURES: tuple[FeatureSpec, ...] = tuple(f for f in FEATURES if f.source == "state")
STATE_FEATURE_NAMES: tuple[str, ...] = tuple(f.name for f in STATE_FEATURES)


def feature_spec_json() -> dict[str, Any]:
    """The serializable spec (exported with every model version)."""
    return {
        "features": [asdict(f) for f in FEATURES],
        "constants": {
            "bucket_seconds": BUCKET_SECONDS,
            "windows_buckets": WINDOWS,
            "retain_buckets": RETAIN_BUCKETS,
            "session_seconds": SESSION_SECONDS,
            "half_life_seconds": HALF_LIFE_SECONDS,
            "hist_max": HIST_MAX,
            "kappa_article": KAPPA_ARTICLE,
            "kappa_category": KAPPA_CATEGORY,
            "default_ctr": DEFAULT_CTR,
        },
    }
