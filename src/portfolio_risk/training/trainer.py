"""Training loop: GPU-aware, mixed-precision, early stopping.

Model-agnostic — works with any model exposing ``forward(x) -> {"params": ...}``
and ``nll(params, target)`` (both the Transformer and LSTM do). The loss is the
head's negative log-likelihood, so this code never assumes a distribution.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class TrainConfig:
    epochs: int = 100
    batch_size: int = 128
    lr: float = 1e-3
    weight_decay: float = 1e-5
    grad_clip: float = 1.0
    patience: int = 12              # early-stopping patience (epochs without val gain)
    device: str = "auto"            # "auto" | "cuda" | "cpu"
    amp: bool = True                # mixed precision (only active on CUDA)
    num_workers: int = 0
    verbose: bool = True
    checkpoint_path: Optional[str] = None  # if set, best weights are saved here


def resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> float:
    """Mean NLL over a loader (no autocast — eval is cheap and we want fp32 here)."""
    model.eval()
    total, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        out = model(x)
        loss = model.nll(out["params"], y)
        total += loss.item() * x.size(0)
        n += x.size(0)
    return total / max(n, 1)


def train_model(
    model: nn.Module,
    train_ds: Dataset,
    val_ds: Optional[Dataset],
    cfg: TrainConfig,
) -> Tuple[nn.Module, Dict[str, List[float]]]:
    """Fit ``model`` by minimising the head NLL; restore best-val weights.

    Returns ``(model, history)`` with ``history = {"train": [...], "val": [...]}``.
    """
    device = resolve_device(cfg.device)
    model.to(device)
    use_amp = cfg.amp and device.type == "cuda"

    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    pin = device.type == "cuda"
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True,
        num_workers=cfg.num_workers, pin_memory=pin,
    )
    val_loader = (
        DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False,
                   num_workers=cfg.num_workers, pin_memory=pin)
        if val_ds is not None else None
    )

    history: Dict[str, List[float]] = {"train": [], "val": []}
    best_val = float("inf")
    best_state = None
    bad_epochs = 0

    for epoch in range(cfg.epochs):
        model.train()
        running, n = 0.0, 0
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=pin), y.to(device, non_blocking=pin)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=use_amp):
                out = model(x)
                loss = model.nll(out["params"], y)
            scaler.scale(loss).backward()
            if cfg.grad_clip:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * x.size(0)
            n += x.size(0)
        train_loss = running / max(n, 1)
        history["train"].append(train_loss)

        if val_loader is not None:
            val_loss = evaluate(model, val_loader, device)
            history["val"].append(val_loss)
            improved = val_loss < best_val - 1e-6
            if improved:
                best_val = val_loss
                best_state = copy.deepcopy(model.state_dict())
                bad_epochs = 0
            else:
                bad_epochs += 1
            if cfg.verbose:
                print(f"epoch {epoch:3d} | train {train_loss:.5f} | val {val_loss:.5f}"
                      f"{'  *' if improved else ''}")
            if bad_epochs >= cfg.patience:
                if cfg.verbose:
                    print(f"early stop at epoch {epoch} (best val {best_val:.5f})")
                break
        elif cfg.verbose:
            print(f"epoch {epoch:3d} | train {train_loss:.5f}")

    if best_state is not None:
        model.load_state_dict(best_state)
        if cfg.checkpoint_path:
            torch.save(best_state, cfg.checkpoint_path)
    return model, history
