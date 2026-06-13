"""End-to-end training on a single asset (Transformer or LSTM baseline).

Example
-------
    python scripts/train.py --ticker AAPL --model transformer --seq-len 64

If ``yfinance`` data is unavailable, pass ``--synthetic`` to train on a toy
AR(1)+GARCH-like series so the pipeline can be exercised offline.
"""
from __future__ import annotations

import argparse

import numpy as np

from portfolio_risk.data.dataset import WindowedReturnsDataset
from portfolio_risk.models.lstm import LSTMConfig, ProbabilisticLSTM
from portfolio_risk.models.transformer import ProbabilisticTransformer, TransformerConfig
from portfolio_risk.training.trainer import TrainConfig, train_model
from portfolio_risk.utils.seed import set_seed


def _synthetic_series(n: int = 2000, seed: int = 0):
    """Toy returns with volatility clustering, for offline smoke runs."""
    rng = np.random.default_rng(seed)
    r = np.zeros(n, dtype=np.float32)
    vol = np.full(n, 0.01, dtype=np.float32)
    for t in range(1, n):
        vol[t] = np.sqrt(1e-6 + 0.1 * r[t - 1] ** 2 + 0.85 * vol[t - 1] ** 2)
        r[t] = 0.05 * r[t - 1] + vol[t] * rng.standard_normal()
    # 8 simple lagged features; target = next return
    feats = np.column_stack([
        r,
        np.r_[0, r[:-1]],
        vol,
        np.convolve(r, np.ones(5) / 5, mode="same"),
        np.convolve(r, np.ones(21) / 21, mode="same"),
        np.abs(r),
        np.r_[0, np.diff(r)],
        np.cumsum(r) / (np.arange(n) + 1),
    ]).astype(np.float32)
    target = np.r_[r[1:], 0.0].astype(np.float32)
    return feats[:-1], target[:-1]


def get_data(args):
    if args.synthetic:
        return _synthetic_series(seed=args.seed)
    from portfolio_risk.data.loader import download_prices, prepare_asset

    prices = download_prices(args.ticker, start=args.start, end=args.end)[args.ticker]
    X, y, _ = prepare_asset(prices, standardize=True)
    return X, y


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--model", choices=["transformer", "lstm"], default="transformer")
    ap.add_argument("--seq-len", type=int, default=64)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--synthetic", action="store_true", help="use toy offline data")
    args = ap.parse_args()

    set_seed(args.seed)
    X, y = get_data(args)
    n_features = X.shape[1]

    # chronological 70/15/15 split
    n = len(X)
    i_tr, i_va = int(n * 0.70), int(n * 0.85)
    def ds(a, b):
        return WindowedReturnsDataset(X[a:b], y[a:b], args.seq_len, args.horizon)
    train_ds, val_ds, test_ds = ds(0, i_tr), ds(i_tr, i_va), ds(i_va, n)

    if args.model == "transformer":
        model = ProbabilisticTransformer(
            TransformerConfig(n_features=n_features, seq_len=args.seq_len, horizon=args.horizon)
        )
    else:
        model = ProbabilisticLSTM(
            LSTMConfig(n_features=n_features, horizon=args.horizon)
        )

    cfg = TrainConfig(epochs=args.epochs, device=args.device)
    model, history = train_model(model, train_ds, val_ds, cfg)

    from portfolio_risk.training.trainer import evaluate
    from torch.utils.data import DataLoader
    import torch

    test_nll = evaluate(model, DataLoader(test_ds, batch_size=cfg.batch_size), torch.device(cfg.device))
    print(f"\n{args.model} | test NLL = {test_nll:.5f} | best val = {min(history['val']):.5f}")


if __name__ == "__main__":
    main()
