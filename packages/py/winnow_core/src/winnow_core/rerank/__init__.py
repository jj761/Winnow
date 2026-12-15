"""Re-ranking of the ranker's top candidates, shared by offline evaluation and live serving.

Steps, in order (live serving adds the seen filter and exploration around them):

1. :func:`dedupe`: near-duplicate removal (text-embedding cosine above a threshold counts as the
   same story; the higher-scored copy stays).
2. :func:`mmr_order`: maximal marginal relevance with the category cap applied while selecting
   (at most ``cap`` items of one category in each block of ``block`` positions).

:func:`rerank` runs both. Exploration (:mod:`winnow_core.rerank.explore`) is live only.
"""

from __future__ import annotations

from winnow_core.rerank.dedupe import dedupe
from winnow_core.rerank.mmr import RerankConfig, mmr_order, rerank

__all__ = ["RerankConfig", "dedupe", "mmr_order", "rerank"]
