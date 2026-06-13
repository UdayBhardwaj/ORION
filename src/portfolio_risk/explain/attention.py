"""Aggregate raw attention into human-readable importance over input timesteps.

The Transformer returns attention of shape ``(batch, num_layers, nhead, S, S)``.
These helpers reduce that to per-timestep importance for the prediction position,
including **attention rollout** (Abnar & Zuidema, 2020), which composes attention
across layers while accounting for residual connections.
"""
from __future__ import annotations

import torch
from torch import Tensor


def aggregate_heads(attn: Tensor, reduce: str = "mean") -> Tensor:
    """Reduce the head dimension. ``attn``: (B, L, H, S, S) -> (B, L, S, S)."""
    if reduce == "mean":
        return attn.mean(dim=2)
    if reduce == "max":
        return attn.max(dim=2).values
    raise ValueError(f"Unknown reduce: {reduce!r}")


def attention_rollout(attn: Tensor, add_residual: bool = True) -> Tensor:
    """Attention rollout across layers. ``attn``: (B, L, H, S, S) -> (B, S, S).

    Heads are averaged; an identity (residual) term is optionally added and each
    row re-normalised before the per-layer matrices are multiplied together.
    """
    a = attn.mean(dim=2)                     # (B, L, S, S)
    b, num_layers, s, _ = a.shape
    if add_residual:
        eye = torch.eye(s, device=a.device, dtype=a.dtype).expand(b, num_layers, s, s)
        a = a + eye
        a = a / a.sum(dim=-1, keepdim=True)

    rollout = a[:, 0]
    for i in range(1, num_layers):
        rollout = a[:, i] @ rollout
    return rollout                            # (B, S, S)


def last_step_importance(attn: Tensor, add_residual: bool = True) -> Tensor:
    """Importance of each input timestep for the final (prediction) position.

    Returns ``(B, S)`` weights summing to ~1 across the sequence dimension.
    """
    rollout = attention_rollout(attn, add_residual=add_residual)
    return rollout[:, -1]
