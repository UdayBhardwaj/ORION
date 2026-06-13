"""Collect distribution-forecast outputs from a trained model as numpy arrays.

Bridges the torch model and the numpy-based evaluation/risk modules: runs the
model over a dataset (in eval mode) and returns the predicted distribution
parameters, mean, std, and realised targets, each shaped ``(N, horizon)``.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


@torch.no_grad()
def collect_predictions(
    model: torch.nn.Module,
    dataset: Dataset,
    device,
    batch_size: int = 256,
) -> Dict[str, object]:
    """Return ``{params, mean, std, target, distribution}`` as numpy arrays."""
    device = torch.device(device) if isinstance(device, str) else device
    model.eval()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    params_acc: Dict[str, list] = {}
    means, stds, targets = [], [], []
    for x, y in loader:
        out = model(x.to(device))
        # detach: the constant-mean head returns a view of a learnable parameter
        # that can retain requires_grad even here, which would break .numpy().
        for k, v in out["params"].items():
            params_acc.setdefault(k, []).append(v.detach().cpu().numpy())
        means.append(out["mean"].detach().cpu().numpy())
        stds.append(out["std"].detach().cpu().numpy())
        targets.append(y.numpy())

    params = {k: np.concatenate(v, axis=0) for k, v in params_acc.items()}
    return {
        "params": params,
        "mean": np.concatenate(means, axis=0),
        "std": np.concatenate(stds, axis=0),
        "target": np.concatenate(targets, axis=0),
        "distribution": model.head.name,
    }
