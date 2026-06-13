"""LSTM forecaster with the same distribution-head interface as the Transformer.

Kept as an interchangeable alternative model (same head, same trainer, same
loss), not as a comparison baseline — the architecture can be swapped via config
without changing any downstream risk/eval code.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict

import torch
from torch import Tensor, nn

from .heads import build_head


@dataclass
class LSTMConfig:
    n_features: int = 8
    horizon: int = 1
    hidden_size: int = 128
    num_layers: int = 2
    dropout: float = 0.1
    bidirectional: bool = False
    distribution: str = "student_t"
    loc_mode: str = "constant"
    min_scale: float = 1e-4
    min_df: float = 2.1
    max_df: float = 100.0


class ProbabilisticLSTM(nn.Module):
    """LSTM encoder + pluggable distribution head."""

    def __init__(self, config: LSTMConfig):
        super().__init__()
        self.config = config
        self.lstm = nn.LSTM(
            input_size=config.n_features,
            hidden_size=config.hidden_size,
            num_layers=config.num_layers,
            batch_first=True,
            dropout=config.dropout if config.num_layers > 1 else 0.0,
            bidirectional=config.bidirectional,
        )
        out_dim = config.hidden_size * (2 if config.bidirectional else 1)
        self.head = build_head(
            config.distribution,
            in_features=out_dim,
            horizon=config.horizon,
            min_scale=config.min_scale,
            min_df=config.min_df,
            max_df=config.max_df,
            loc_mode=config.loc_mode,
        )

    def forward(self, x: Tensor, return_attention: bool = False) -> Dict[str, object]:
        out, _ = self.lstm(x)
        params = self.head(out[:, -1])
        result: Dict[str, object] = {
            "params": params,
            "mean": self.head.mean(params),
            "std": self.head.stddev(params),
        }
        if return_attention:
            result["attention"] = None  # no attention in the LSTM
        return result

    def nll(self, params: Dict[str, Tensor], target: Tensor, reduction: str = "mean") -> Tensor:
        return self.head.nll(params, target, reduction)
