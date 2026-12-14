"""Sampled-softmax retrieval loss with in-batch negatives, logQ correction and hard negatives.

For a batch of ``B`` (user, positive) pairs with unit vectors ``u_b`` and ``v_b``:

    logit[b, j] = cos(u_b, v_j) / tau - log q_j          for the B in-batch items
    logit[b, B + k] = cos(u_b, h_bk) / tau               for row b's own K hard negatives
    loss = mean_b  cross_entropy(logit[b], target = b)

``q_j`` is the probability that item ``j`` shows up in a batch as someone's positive, which is
its share of training clicks. Popular articles are in-batch negatives far more often than rare
ones; subtracting ``log q_j`` undoes that sampling bias, so the model estimates the full
softmax over all articles rather than one tilted against popular items (Yi et al., 2019).
The correction is applied to every in-batch column, the positive included, which is what
makes the estimate consistent. Hard negatives are not drawn by popularity, so they get none.

In-batch columns that hold the same article as row ``b``'s positive (another click on it), or
another click of the same user, are masked out: they are not negatives for that user. Padded
hard negatives (an impression with fewer than K skips) are masked too.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import Tensor


def retrieval_loss(
    users: Tensor,
    pos: Tensor,
    pos_ids: Tensor,
    log_q: Tensor | None,
    tau: float,
    hard: Tensor | None = None,
    hard_mask: Tensor | None = None,
    users_of_rows: Tensor | None = None,
) -> Tensor:
    """``users``, ``pos``: (B, d) unit vectors; ``pos_ids``: (B,) article ids; ``log_q``: (B,)
    log sampling probability of each positive (None = no correction); ``hard``: (B, K, d) unit
    vectors with ``hard_mask`` (B, K) True for real negatives; ``users_of_rows``: (B,) user id
    of each row (None = all rows are different users)."""
    logits = users @ pos.T / tau
    if log_q is not None:
        logits = logits - log_q[None, :]
    same = pos_ids[:, None] == pos_ids[None, :]
    if users_of_rows is not None:
        same |= users_of_rows[:, None] == users_of_rows[None, :]
    same.fill_diagonal_(False)
    logits = logits.masked_fill(same, float("-inf"))
    if hard is not None:
        h = torch.einsum("bd,bkd->bk", users, hard) / tau
        if hard_mask is not None:
            h = h.masked_fill(~hard_mask, float("-inf"))
        logits = torch.cat([logits, h], dim=1)
    target = torch.arange(len(users), device=users.device)
    return F.cross_entropy(logits, target)


def ranker_loss(
    logits: torch.Tensor, valid: torch.Tensor, bce_weight: float = 0.5
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Listwise softmax over each group (the click is column 0) plus ``bce_weight`` times
    pointwise BCE over the group's real candidates (click = 1, the rest = 0). ``valid`` (b, g)
    marks real candidates; padded columns count in neither term. Returns (total, listwise, bce)."""
    listwise = F.cross_entropy(
        logits.masked_fill(~valid, float("-inf")),
        torch.zeros(len(logits), dtype=torch.long, device=logits.device),
    )
    target = torch.zeros_like(logits)
    target[:, 0] = 1.0
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    bce = (bce * valid).sum() / valid.sum()
    return listwise + bce_weight * bce, listwise, bce
