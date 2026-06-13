"""Probabilistic Transformer for per-asset return forecasting.

The model consumes a window of per-asset features and predicts a **conditional
predictive distribution** over the next ``horizon`` returns. The distribution is
chosen by the head (default **Student-t** for fat tails); the encoder is
distribution-agnostic.

Why distributional, not point: daily return *direction* is near-unforecastable,
but its *conditional scale and tail shape* (volatility clustering, leptokurtosis)
are learnable and are exactly what downstream VaR/CVaR and portfolio aggregation
consume. The model is trained by maximum likelihood (minimising the head's NLL).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import torch
from torch import Tensor, nn

from .heads import build_head
from .layers import AttentionEncoderLayer, PositionalEncoding


@dataclass
class TransformerConfig:
    n_features: int = 8           # input features per timestep
    seq_len: int = 64             # lookback window length
    horizon: int = 1             # number of future steps to predict
    d_model: int = 128
    nhead: int = 8
    num_layers: int = 4
    dim_feedforward: int = 256
    dropout: float = 0.1
    activation: str = "gelu"
    pooling: str = "last"         # "last" | "mean" | "cls"
    distribution: str = "student_t"  # "student_t" | "gaussian"
    loc_mode: str = "constant"       # "constant" | "zero" | "free" (see heads.py)
    min_scale: float = 1e-4
    min_df: float = 2.1
    max_df: float = 100.0


class ProbabilisticTransformer(nn.Module):
    """Transformer encoder + pluggable distribution head.

    ``forward(x, return_attention=False)`` with ``x`` of shape
    ``(batch, seq_len, n_features)`` returns a dict:

    - ``params``    : dict of distribution parameters, each ``(batch, horizon)``
                      (e.g. ``loc``, ``scale``, ``df`` for Student-t)
    - ``mean``      : ``(batch, horizon)`` predictive mean
    - ``std``       : ``(batch, horizon)`` predictive standard deviation
    - ``attention`` : ``(batch, num_layers, nhead, S, S)`` when requested

    Use :meth:`nll` to score predictions against realised returns.
    """

    def __init__(self, config: TransformerConfig):
        super().__init__()
        if config.d_model % config.nhead != 0:
            raise ValueError("d_model must be divisible by nhead")
        self.config = config

        self.input_proj = nn.Linear(config.n_features, config.d_model)

        max_len = config.seq_len + (1 if config.pooling == "cls" else 0)
        self.pos_encoder = PositionalEncoding(config.d_model, max_len=max_len, dropout=config.dropout)

        if config.pooling == "cls":
            self.cls_token = nn.Parameter(torch.zeros(1, 1, config.d_model))

        self.layers = nn.ModuleList(
            AttentionEncoderLayer(
                d_model=config.d_model,
                nhead=config.nhead,
                dim_feedforward=config.dim_feedforward,
                dropout=config.dropout,
                activation=config.activation,
            )
            for _ in range(config.num_layers)
        )
        self.norm = nn.LayerNorm(config.d_model)

        self.head = build_head(
            config.distribution,
            in_features=config.d_model,
            horizon=config.horizon,
            min_scale=config.min_scale,
            min_df=config.min_df,
            max_df=config.max_df,
            loc_mode=config.loc_mode,
        )

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)
        if self.config.pooling == "cls":
            nn.init.normal_(self.cls_token, std=0.02)

    def encode(self, x: Tensor, return_attention: bool = False) -> Dict[str, Tensor]:
        """Run the encoder and return the pooled representation (and attention)."""
        if x.dim() != 3:
            raise ValueError(f"Expected (batch, seq_len, n_features), got {tuple(x.shape)}")

        h = self.input_proj(x)
        if self.config.pooling == "cls":
            cls = self.cls_token.expand(h.size(0), -1, -1)
            h = torch.cat([cls, h], dim=1)

        h = self.pos_encoder(h)
        for layer in self.layers:
            h = layer(h, need_weights=return_attention)
        h = self.norm(h)

        result: Dict[str, Tensor] = {"pooled": self._pool(h)}
        if return_attention:
            result["attention"] = torch.stack([l.attn_weights for l in self.layers], dim=1)
        return result

    def forward(self, x: Tensor, return_attention: bool = False) -> Dict[str, object]:
        enc = self.encode(x, return_attention=return_attention)
        params = self.head(enc["pooled"])
        out: Dict[str, object] = {
            "params": params,
            "mean": self.head.mean(params),
            "std": self.head.stddev(params),
        }
        if return_attention:
            out["attention"] = enc["attention"]
        return out

    def nll(self, params: Dict[str, Tensor], target: Tensor, reduction: str = "mean") -> Tensor:
        return self.head.nll(params, target, reduction)

    def _pool(self, h: Tensor) -> Tensor:
        pooling = self.config.pooling
        if pooling == "last":
            return h[:, -1]
        if pooling == "mean":
            return h.mean(dim=1)
        if pooling == "cls":
            return h[:, 0]
        raise ValueError(f"Unknown pooling: {pooling!r}")
