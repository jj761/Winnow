"""Two-tower retrieval model (PLAN §8.1-8.2).

* **Item tower** ``f(article) -> R^128``: frozen text embedding (384) + predicted category
  embedding (16) + predicted subcategory embedding (32) -> Linear 432->256 -> GELU -> Dropout
  -> Linear 256->128 -> L2 normalize. Category codes come from the cross-fitted classifier, so
  training sees the same noise serving does. Code 0 of each embedding is "unknown".
* **User tower** ``g(history) -> R^128``: the item-tower vectors of the newest <=50 history
  clicks plus a learned recency-position embedding (0 = newest) -> 2 Transformer encoder layers
  (4 heads, FFN 256) -> additive attention pooling -> Linear 128->128 -> L2 normalize. An empty
  history gets a learned ``[COLD]`` vector. The item tower is shared with the candidates.

Item-tower variants: ``item_tower="linear"`` (one Linear 432->128, which cannot memorize
individual training articles the way the MLP can) and ``text_dropout`` (dropout on the text
embedding before the tower).

Ablation switches: ``pooling="mean"`` (no Transformer, masked mean of the history vectors) and
``id_only`` (a learned per-article embedding instead of text and categories; articles not seen
in training share one ``[UNK]`` row).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
import torch.nn.functional as F
from torch import Tensor, nn


@dataclass(frozen=True)
class TowerConfig:
    text_dim: int = 384
    n_cat: int = 16  # number of category codes (index 0 = unknown is added on top)
    n_sub: int = 61
    cat_dim: int = 16
    sub_dim: int = 32
    hidden: int = 256
    dim: int = 128
    dropout: float = 0.1
    max_hist: int = 50
    layers: int = 2
    heads: int = 4
    ffn: int = 256
    pooling: str = "transformer"  # "transformer" | "mean"
    id_only: bool = False
    item_tower: str = "mlp"  # "mlp" | "linear"
    text_dropout: float = 0.0
    n_items: int = 0  # rows of the ID embedding (id_only); row 0 = [UNK]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


class ItemTower(nn.Module):
    def __init__(self, cfg: TowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        if cfg.id_only:
            if cfg.n_items <= 0:
                raise ValueError("id_only needs n_items")
            self.ids = nn.Embedding(cfg.n_items, cfg.dim)
            nn.init.normal_(self.ids.weight, std=0.1)
            return
        self.cat = nn.Embedding(cfg.n_cat + 1, cfg.cat_dim)
        self.sub = nn.Embedding(cfg.n_sub + 1, cfg.sub_dim)
        self.text_drop = nn.Dropout(cfg.text_dropout)
        d_in = cfg.text_dim + cfg.cat_dim + cfg.sub_dim
        if cfg.item_tower == "mlp":
            self.mlp: nn.Module = nn.Sequential(
                nn.Linear(d_in, cfg.hidden),
                nn.GELU(),
                nn.Dropout(cfg.dropout),
                nn.Linear(cfg.hidden, cfg.dim),
            )
        elif cfg.item_tower == "linear":
            self.mlp = nn.Linear(d_in, cfg.dim)
        else:
            raise ValueError(f"unknown item tower {cfg.item_tower!r}")

    def forward(self, text: Tensor, cat: Tensor, sub: Tensor, id_row: Tensor) -> Tensor:
        """``text`` (n, 384) float, ``cat``/``sub`` (n,) codes with 0 = unknown, ``id_row`` (n,)
        rows of the ID table (only read when ``id_only``). Returns (n, dim), unit length."""
        if self.cfg.id_only:
            return F.normalize(self.ids(id_row), dim=-1)
        x = torch.cat([self.text_drop(text), self.cat(cat), self.sub(sub)], dim=-1)
        return F.normalize(self.mlp(x), dim=-1)


class AdditivePooling(nn.Module):
    """NRMS-style attention pooling: ``a_k = softmax(q . tanh(W h_k + b))`` over unmasked k."""

    def __init__(self, dim: int, hidden: int = 128) -> None:
        super().__init__()
        self.proj = nn.Linear(dim, hidden)
        self.query = nn.Linear(hidden, 1, bias=False)

    def forward(self, h: Tensor, mask: Tensor) -> tuple[Tensor, Tensor]:
        """``h`` (b, L, d), ``mask`` (b, L) True for real items; every row has at least one."""
        logits = self.query(torch.tanh(self.proj(h))).squeeze(-1)
        logits = logits.masked_fill(~mask, float("-inf"))
        attn = torch.softmax(logits, dim=-1)
        return torch.einsum("bl,bld->bd", attn, h), attn


class UserTower(nn.Module):
    def __init__(self, cfg: TowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.pos = nn.Embedding(cfg.max_hist, cfg.dim)
        nn.init.normal_(self.pos.weight, std=0.02)
        self.cold = nn.Parameter(torch.randn(cfg.dim) * 0.1)
        if cfg.pooling == "transformer":
            layer = nn.TransformerEncoderLayer(
                d_model=cfg.dim,
                nhead=cfg.heads,
                dim_feedforward=cfg.ffn,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder: nn.TransformerEncoder | None = nn.TransformerEncoder(
                layer, num_layers=cfg.layers, enable_nested_tensor=False
            )
            self.pool: AdditivePooling | None = AdditivePooling(cfg.dim)
        elif cfg.pooling == "mean":
            self.encoder, self.pool = None, None
        else:
            raise ValueError(f"unknown pooling {cfg.pooling!r}")
        self.out = nn.Linear(cfg.dim, cfg.dim)

    def forward(self, hist_vecs: Tensor, mask: Tensor) -> Tensor:
        """``hist_vecs`` (b, L, d) item-tower vectors, newest item at position 0; ``mask``
        (b, L) True for real items. Rows with no item get the ``[COLD]`` vector."""
        b, length, _ = hist_vecs.shape
        has = mask.any(dim=1)
        out = self.cold.expand(b, -1).clone()
        if has.any():
            h, m = hist_vecs[has], mask[has]
            if self.encoder is not None and self.pool is not None:
                pos = torch.arange(length, device=h.device)
                x = self.encoder(h + self.pos(pos)[None], src_key_padding_mask=~m)
                pooled, _ = self.pool(x, m)
            else:
                w = m.to(h.dtype)
                pooled = (h * w[..., None]).sum(1) / w.sum(1, keepdim=True)
            out[has] = self.out(pooled)
        return F.normalize(out, dim=-1)


class TwoTower(nn.Module):
    def __init__(self, cfg: TowerConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.item = ItemTower(cfg)
        self.user = UserTower(cfg)
