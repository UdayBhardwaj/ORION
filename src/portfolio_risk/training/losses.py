"""Probabilistic forecasting losses.

The model predicts a Gaussian per step, so we train by maximum likelihood:
minimise the negative log-likelihood of the observed return under the predicted
``N(mean, variance)``. (Equivalent to :class:`torch.nn.GaussianNLLLoss`; kept
explicit here for clarity and so the constant term can be toggled.)
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

_LOG_2PI = math.log(2.0 * math.pi)


def gaussian_nll(
    mean: Tensor,
    variance: Tensor,
    target: Tensor,
    reduction: str = "mean",
    eps: float = 1e-6,
    include_const: bool = True,
) -> Tensor:
    """Negative log-likelihood of ``target`` under ``N(mean, variance)``.

    Parameters
    ----------
    mean, variance, target:
        Broadcastable tensors of matching shape, e.g. ``(batch, horizon)``.
    reduction:
        ``"mean"`` | ``"sum"`` | ``"none"``.
    eps:
        Variance floor for numerical stability.
    include_const:
        Include the ``0.5 * log(2*pi)`` term. Does not affect gradients;
        include it for an interpretable likelihood value.
    """
    variance = variance.clamp_min(eps)
    nll = 0.5 * (torch.log(variance) + (target - mean) ** 2 / variance)
    if include_const:
        nll = nll + 0.5 * _LOG_2PI

    if reduction == "mean":
        return nll.mean()
    if reduction == "sum":
        return nll.sum()
    if reduction == "none":
        return nll
    raise ValueError(f"Unknown reduction: {reduction!r}")
