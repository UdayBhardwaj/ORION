"""Reusable building blocks for the forecasting Transformer.

The standard :class:`torch.nn.TransformerEncoderLayer` does not expose its
self-attention weights, which we need for explainability. ``AttentionEncoderLayer``
re-implements a (pre-norm) encoder layer and stashes the most recent per-head
attention matrix on ``self.attn_weights``.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn.functional as F
from torch import Tensor, nn


def get_activation(name: str) -> Callable[[Tensor], Tensor]:
    name = name.lower()
    if name == "relu":
        return F.relu
    if name == "gelu":
        return F.gelu
    if name in ("swish", "silu"):
        return F.silu
    raise ValueError(f"Unsupported activation: {name!r}")


class PositionalEncoding(nn.Module):
    """Fixed sinusoidal positional encoding (Vaswani et al., 2017).

    Attention is permutation-invariant; this injects absolute time-order
    information into the input embeddings.
    """

    def __init__(self, d_model: int, max_len: int = 512, dropout: float = 0.0):
        super().__init__()
        self.dropout = nn.Dropout(dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        # Handle odd d_model: cos columns may be one short of div_term.
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].size(1)])
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, d_model)

    def forward(self, x: Tensor) -> Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, : x.size(1)]
        return self.dropout(x)


class AttentionEncoderLayer(nn.Module):
    """Pre-norm Transformer encoder layer that records its attention weights.

    After a forward pass with ``need_weights=True``, ``self.attn_weights`` holds
    a tensor of shape ``(batch, nhead, seq, seq)``; otherwise it is ``None``.
    """

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()
        self.self_attn = nn.MultiheadAttention(
            d_model, nhead, dropout=dropout, batch_first=True
        )
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = get_activation(activation)
        self.attn_weights: Optional[Tensor] = None

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        need_weights: bool = True,
    ) -> Tensor:
        # --- Self-attention block (pre-norm) ---
        h = self.norm1(src)
        attn_out, attn_w = self.self_attn(
            h, h, h,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=need_weights,
            average_attn_weights=False,  # keep per-head weights for explainability
        )
        self.attn_weights = attn_w  # (batch, nhead, seq, seq) or None
        src = src + self.dropout1(attn_out)

        # --- Feed-forward block (pre-norm) ---
        h = self.norm2(src)
        h = self.linear2(self.dropout(self.activation(self.linear1(h))))
        src = src + self.dropout2(h)
        return src
