"""Ranker: DIN-style target attention + DCN-v2 cross network in parallel with an MLP.

Scores the candidates of an impression for one user. Inputs per candidate:

* the user vector and the history item vectors (from the two-tower towers, fine-tuned);
* the candidate's item vector;
* the candidate's predicted category and subcategory (own embeddings);
* dense as-of features (standardized, plus a missing indicator per feature).

Target attention projects history and candidate vectors to ``att_dim`` and scores every history
item against the candidate with an MLP over ``[h, c, h - c, h * c]``; a masked softmax over the
history turns the scores into weights, and the weighted sum of projected history is the interest
vector. The weights are returned with the logits so the "Why this?" panel can show them.

The model works on groups: ``b`` rows (one user each) with ``g`` candidates per row. Training
uses 1 click + K non-clicks per group; evaluation puts an impression's candidates in one row.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import Tensor, nn

from winnow_ml.models.towers import TowerConfig, TwoTower


@dataclass(frozen=True)
class RankerConfig:
    n_dense: int = 0  # dense inputs (features + missing indicators)
    n_cat: int = 16
    n_sub: int = 61
    cat_dim: int = 16
    sub_dim: int = 32
    att_dim: int = 64
    att_hidden: int = 32
    cross_layers: int = 3
    mlp: tuple[int, ...] = (512, 256, 128)
    dropout: float = 0.1
    attention: bool = True  # False: mean of projected history (no target awareness)
    dcn: bool = True  # False: MLP only
    dense: bool = True  # False: dense features are not used

    def to_dict(self) -> dict[str, object]:
        d = asdict(self)
        d["mlp"] = list(self.mlp)
        return d


class TargetAttention(nn.Module):
    def __init__(self, dim: int, att_dim: int, hidden: int) -> None:
        super().__init__()
        self.proj_h = nn.Linear(dim, att_dim)
        self.proj_c = nn.Linear(dim, att_dim)
        self.mlp = nn.Sequential(nn.Linear(4 * att_dim, hidden), nn.GELU(), nn.Linear(hidden, 1))

    def forward(self, hist: Tensor, mask: Tensor, cand: Tensor) -> tuple[Tensor, Tensor]:
        """``hist`` (b, L, d), ``mask`` (b, L), ``cand`` (b, g, d) -> interest (b, g, a) and
        weights (b, g, L); rows without history get a zero interest vector and zero weights."""
        h = self.proj_h(hist)[:, None]  # (b, 1, L, a)
        c = self.proj_c(cand)[:, :, None]  # (b, g, 1, a)
        h, c = torch.broadcast_tensors(h, c)
        s = self.mlp(torch.cat([h, c, h - c, h * c], dim=-1)).squeeze(-1)  # (b, g, L)
        m = mask[:, None, :].expand_as(s)
        s = s.masked_fill(~m, float("-inf"))
        w = torch.softmax(s, dim=-1).nan_to_num(0.0)  # all-masked rows -> 0
        return (w[..., None] * h).sum(dim=2), w


class FactoredTargetAttention(nn.Module):
    """The same function as a trained :class:`TargetAttention`, rearranged for inference.

    The first attention layer sees ``[h, c, h - c, h * c]``; writing its weight as four blocks
    ``W1..W4`` gives ``(W1 + W3) h + (W2 - W3) c + W4 (h * c) + b``. The first two terms are
    computed once per history item and once per candidate instead of once per pair, and the
    last is a batched matrix product, so the (candidates x history x 4a) input is never built.
    Used only for export; results match the original up to float rounding.
    """

    def __init__(self, att: TargetAttention) -> None:
        super().__init__()
        first, gelu, last = att.mlp[0], att.mlp[1], att.mlp[2]
        assert isinstance(first, nn.Linear) and isinstance(last, nn.Linear)
        a = att.proj_h.out_features
        w = first.weight.detach()
        w1, w2, w3, w4 = w[:, :a], w[:, a : 2 * a], w[:, 2 * a : 3 * a], w[:, 3 * a :]
        self.proj_h, self.proj_c = att.proj_h, att.proj_c
        self.w_h = nn.Parameter((w1 + w3).clone(), requires_grad=False)  # (hidden, a)
        self.w_c = nn.Parameter((w2 - w3).clone(), requires_grad=False)
        self.w_p = nn.Parameter(w4.clone(), requires_grad=False)
        self.b = nn.Parameter(first.bias.detach().clone(), requires_grad=False)
        self.gelu, self.last = gelu, last

    def forward(self, hist: Tensor, mask: Tensor, cand: Tensor) -> tuple[Tensor, Tensor]:
        h = self.proj_h(hist)  # (b, L, a)
        c = self.proj_c(cand)  # (b, g, a)
        z_h = h @ self.w_h.T  # (b, L, k)
        z_c = c @ self.w_c.T + self.b  # (b, g, k)
        cw = c[:, :, None, :] * self.w_p[None, None]  # (b, g, k, a)
        z_p = h[:, None] @ cw.transpose(-1, -2)  # (b, g, L, k)
        z = z_p + z_h[:, None] + z_c[:, :, None]
        s = self.last(self.gelu(z)).squeeze(-1)  # (b, g, L)
        m = mask[:, None, :].expand_as(s)
        s = s.masked_fill(~m, float("-inf"))
        w = torch.softmax(s, dim=-1).nan_to_num(0.0)
        return w @ h, w


class MeanHistory(nn.Module):
    """Ablation: the same projection, but every history item weighs the same."""

    def __init__(self, dim: int, att_dim: int) -> None:
        super().__init__()
        self.proj_h = nn.Linear(dim, att_dim)

    def forward(self, hist: Tensor, mask: Tensor, cand: Tensor) -> tuple[Tensor, Tensor]:
        w = mask.to(hist.dtype)
        w = w / w.sum(1, keepdim=True).clamp(min=1.0)
        interest = (w[..., None] * self.proj_h(hist)).sum(1)  # (b, a)
        g = cand.shape[1]
        return interest[:, None].expand(-1, g, -1), w[:, None].expand(-1, g, -1)


class CrossNetwork(nn.Module):
    """DCN-v2 cross layers: ``x_{l+1} = x0 * (W x_l + b) + x_l`` (full-rank W)."""

    def __init__(self, dim: int, layers: int) -> None:
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(dim, dim) for _ in range(layers))

    def forward(self, x0: Tensor) -> Tensor:
        x = x0
        for layer in self.layers:
            x = x0 * layer(x) + x
        return x


class Ranker(nn.Module):
    def __init__(self, cfg: RankerConfig, tower_cfg: TowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.towers = TwoTower(tower_cfg)
        d = tower_cfg.dim
        self.cat = nn.Embedding(cfg.n_cat + 1, cfg.cat_dim)
        self.sub = nn.Embedding(cfg.n_sub + 1, cfg.sub_dim)
        self.att: nn.Module = (
            TargetAttention(d, cfg.att_dim, cfg.att_hidden)
            if cfg.attention
            else MeanHistory(d, cfg.att_dim)
        )
        n_dense = cfg.n_dense if cfg.dense else 0
        self.d_in = d + cfg.att_dim + d + 1 + n_dense + cfg.cat_dim + cfg.sub_dim
        self.cross = CrossNetwork(self.d_in, cfg.cross_layers) if cfg.dcn else None
        layers: list[nn.Module] = []
        prev = self.d_in
        for width in cfg.mlp:
            layers += [nn.Linear(prev, width), nn.GELU(), nn.Dropout(cfg.dropout)]
            prev = width
        self.mlp = nn.Sequential(*layers)
        self.head = nn.Linear(prev + (self.d_in if cfg.dcn else 0), 1)

    def tower_parameters(self) -> list[nn.Parameter]:
        return list(self.towers.parameters())

    def head_parameters(self) -> list[nn.Parameter]:
        ids = {id(p) for p in self.towers.parameters()}
        return [p for p in self.parameters() if id(p) not in ids]

    def forward(
        self,
        user: Tensor,
        hist: Tensor,
        mask: Tensor,
        cand: Tensor,
        dense: Tensor,
        cat: Tensor,
        sub: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """``user`` (b, d), ``hist`` (b, L, d) history item vectors, ``mask`` (b, L),
        ``cand`` (b, g, d), ``dense`` (b, g, n_dense), ``cat``/``sub`` (b, g) codes with
        0 = unknown. Returns logits (b, g) and attention weights (b, g, L)."""
        g = cand.shape[1]
        interest, weights = self.att(hist, mask, cand)
        u = user[:, None].expand(-1, g, -1)
        parts = [u, interest, cand, (u * cand).sum(-1, keepdim=True)]
        if self.cfg.dense:
            parts.append(dense)
        parts += [self.cat(cat), self.sub(sub)]
        x = torch.cat(parts, dim=-1)
        deep = self.mlp(x)
        if self.cross is not None:
            deep = torch.cat([self.cross(x), deep], dim=-1)
        return self.head(deep).squeeze(-1), weights


def ranker_from_two_tower(cfg: RankerConfig, two_tower: TwoTower) -> Ranker:
    """A ranker whose towers start from a trained two-tower model."""
    model = Ranker(cfg, two_tower.cfg)
    model.towers.load_state_dict(two_tower.state_dict())
    return model


def set_towers_trainable(model: Ranker, trainable: bool) -> None:
    for p in model.towers.parameters():
        p.requires_grad_(trainable)
