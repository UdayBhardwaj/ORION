"""Integrated Gradients (Sundararajan et al., 2017) for feature attribution.

Attention shows *where* the model looked across time; Integrated Gradients shows
*how much each input value moved a chosen output* — and, unlike raw gradients,
it satisfies a completeness axiom: the attributions sum to
``F(x) - F(baseline)``. Together they give a two-lens explanation of a forecast:
attention (temporal focus) + IG (feature/timestep contribution).

The attributed output is selectable: the predictive **std** (the model's main,
learnable signal) by default, or the **mean**.
"""
from __future__ import annotations

from typing import Optional

import torch
from torch import Tensor


def _select_output(out: dict, target: str, horizon_index: int) -> Tensor:
    if target in ("std", "scale", "vol", "volatility"):
        return out["std"][:, horizon_index]
    if target in ("mean", "loc"):
        return out["mean"][:, horizon_index]
    raise ValueError(f"Unknown IG target: {target!r}")


@torch.no_grad()
def _forward_scalar(model, x: Tensor, target: str, horizon_index: int) -> float:
    out = model(x.unsqueeze(0) if x.dim() == 2 else x)
    return float(_select_output(out, target, horizon_index).item())


def integrated_gradients(
    model: torch.nn.Module,
    x: Tensor,
    target: str = "std",
    baseline: Optional[Tensor] = None,
    steps: int = 64,
    horizon_index: int = 0,
) -> Tensor:
    """Attribute a scalar model output to each input value of one window.

    Parameters
    ----------
    x:
        A single input window, shape ``(seq_len, n_features)`` (or with a leading
        batch dim of 1).
    target:
        Which output to explain: ``"std"`` (default) or ``"mean"``.
    baseline:
        Reference input the attribution is measured against; defaults to zeros
        (an "average / no-information" window after standardization).
    steps:
        Riemann steps along the path; more = more accurate completeness.

    Returns
    -------
    attributions of shape ``(seq_len, n_features)``.
    """
    model.eval()
    device = next(model.parameters()).device
    x = (x if x.dim() == 3 else x.unsqueeze(0)).to(device)          # (1, L, F)
    baseline = torch.zeros_like(x) if baseline is None else baseline.to(device)
    if baseline.dim() == 2:
        baseline = baseline.unsqueeze(0)

    alphas = torch.linspace(0.0, 1.0, steps, device=device).view(-1, 1, 1, 1)
    path = baseline.unsqueeze(0) + alphas * (x - baseline).unsqueeze(0)   # (steps,1,L,F)
    interp = path.reshape(steps, x.size(1), x.size(2)).detach().clone()
    interp.requires_grad_(True)

    out = model(interp)
    scalar = _select_output(out, target, horizon_index)               # (steps,)
    grads = torch.autograd.grad(scalar.sum(), interp, allow_unused=True)[0]
    if grads is None:
        # Output does not depend on the input (e.g. a constant-mean head being
        # attributed for "mean"): every attribution is exactly zero, which still
        # satisfies completeness because F(x) == F(baseline).
        return torch.zeros_like(x.squeeze(0))
    avg_grad = grads.mean(dim=0)                                      # ≈ path integral

    attributions = (x.squeeze(0) - baseline.squeeze(0)) * avg_grad
    return attributions.detach()


def feature_importance(attributions: Tensor) -> Tensor:
    """Aggregate ``(seq_len, n_features)`` attributions to per-feature importance."""
    return attributions.abs().sum(dim=0)


def timestep_importance(attributions: Tensor) -> Tensor:
    """Aggregate ``(seq_len, n_features)`` attributions to per-timestep importance."""
    return attributions.abs().sum(dim=1)
