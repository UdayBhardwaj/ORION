"""Walk-forward backtest for one asset (leakage-free, GARCH-hybrid).

Examples
--------
    python scripts/backtest.py --synthetic --epochs 10
    python scripts/backtest.py --ticker AAPL --distribution student_t
"""
from __future__ import annotations

import argparse

from portfolio_risk.models.lstm import LSTMConfig, ProbabilisticLSTM
from portfolio_risk.models.transformer import ProbabilisticTransformer, TransformerConfig
from portfolio_risk.training.runner import WalkForwardConfig, run_walk_forward
from portfolio_risk.training.trainer import TrainConfig
from portfolio_risk.utils.seed import set_seed


def get_data(args):
    if args.synthetic:
        from portfolio_risk.data.synthetic import make_synthetic_asset
        X, target, returns, _ = make_synthetic_asset(n=args.n, seed=args.seed)
        return X, target, returns
    from portfolio_risk.data.loader import download_prices, prepare_asset
    prices = download_prices(args.ticker, start=args.start, end=args.end)[args.ticker]
    X, target, _ = prepare_asset(prices, standardize=False)  # runner scales per-fold
    returns = X[:, 0]  # 'ret' feature
    return X, target, returns


def make_factory(args):
    def factory(n_features: int):
        if args.model == "transformer":
            return ProbabilisticTransformer(TransformerConfig(
                n_features=n_features, seq_len=args.seq_len, horizon=args.horizon,
                distribution=args.distribution,
                d_model=64, nhead=4, num_layers=2, dim_feedforward=128,
            ))
        return ProbabilisticLSTM(LSTMConfig(
            n_features=n_features, horizon=args.horizon, distribution=args.distribution, hidden_size=64,
        ))
    return factory


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ticker", default="AAPL")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--n", type=int, default=2500, help="synthetic series length")
    ap.add_argument("--model", choices=["transformer", "lstm"], default="transformer")
    ap.add_argument("--distribution", choices=["student_t", "gaussian"], default="student_t")
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--horizon", type=int, default=1)
    ap.add_argument("--train-size", type=int, default=600)
    ap.add_argument("--val-size", type=int, default=150)
    ap.add_argument("--test-size", type=int, default=150)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--no-garch", action="store_true")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    X, target, returns = get_data(args)

    wf = WalkForwardConfig(
        train_size=args.train_size, val_size=args.val_size, test_size=args.test_size,
        seq_len=args.seq_len, horizon=args.horizon, alpha=args.alpha,
        use_garch_feature=not args.no_garch,
    )
    train_cfg = TrainConfig(epochs=args.epochs, device=args.device, patience=6, batch_size=128)

    print(f"data: {len(X)} steps, {X.shape[1]} features | model={args.model} "
          f"dist={args.distribution} garch_feature={not args.no_garch}\n")
    run_walk_forward(make_factory(args), X, target, wf, train_cfg, returns_for_garch=returns)


if __name__ == "__main__":
    main()
