"""Sliding-window dataset for single-asset sequence forecasting."""
from __future__ import annotations

import numpy as np
import torch
from torch.utils.data import Dataset


class WindowedReturnsDataset(Dataset):
    """Turn aligned ``(features, target)`` arrays into windowed samples.

    Given features of shape ``(T, n_features)`` and a target vector of shape
    ``(T,)``, sample ``i`` is:

    - ``x``: features over ``[i, i + seq_len)``           -> ``(seq_len, n_features)``
    - ``y``: targets over ``[i + seq_len, i + seq_len + horizon)`` -> ``(horizon,)``

    The target array is assumed to already encode the forecast offset (e.g.
    ``loader.prepare_asset`` shifts it so row *t* holds the *t+1* return), so
    ``y`` aligns with the step(s) immediately following the input window.
    """

    def __init__(
        self,
        features: np.ndarray,
        targets: np.ndarray,
        seq_len: int,
        horizon: int = 1,
    ):
        features = np.asarray(features, dtype=np.float32)
        targets = np.asarray(targets, dtype=np.float32)
        if len(features) != len(targets):
            raise ValueError("features and targets must have equal length")

        self.features = features
        self.targets = targets
        self.seq_len = seq_len
        self.horizon = horizon

        self._n = len(features) - seq_len - horizon + 1
        if self._n <= 0:
            raise ValueError(
                f"Not enough timesteps ({len(features)}) for "
                f"seq_len={seq_len}, horizon={horizon}"
            )

    def __len__(self) -> int:
        return self._n

    def __getitem__(self, idx: int):
        s = idx + self.seq_len
        x = self.features[idx:s]
        y = self.targets[s:s + self.horizon]
        return torch.from_numpy(x), torch.from_numpy(y)


def make_segment_dataset(
    features: np.ndarray,
    targets: np.ndarray,
    seq_len: int,
    horizon: int,
    start: int,
    end: int,
) -> "WindowedReturnsDataset":
    """Build a dataset whose *targets* lie in ``[start, end)`` of the full series.

    Each window draws ``seq_len`` steps of causal history, which may extend
    *before* ``start`` (past data is always allowed) — only future data is off
    limits. This is how a fold's train/val/test segments get their lookback
    context without leaking across the fold boundary.
    """
    lo = max(0, start - seq_len)
    return WindowedReturnsDataset(features[lo:end], targets[lo:end], seq_len, horizon)
