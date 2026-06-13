"""Multi-ticker calibration sweep.

Runs the leakage-free walk-forward backtest across a basket of tickers and
reports per-ticker and average out-of-sample scores — the check that the
forecaster's calibration generalises beyond a single name.

Example:
    python scripts/sweep.py --tickers AAPL,MSFT,SPY,NVDA,JPM --epochs 12
"""
from __future__ import annotations

import argparse

import numpy as np

from portfolio_risk import service as S
from portfolio_risk.utils.seed import set_seed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tickers", default="AAPL,MSFT,SPY,NVDA,JPM")
    ap.add_argument("--start", default="2014-01-01")
    ap.add_argument("--end", default=None)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    tickers = [t.strip().upper() for t in args.tickers.split(",") if t.strip()]

    header = f"{'ticker':<8}{'n':>6}{'NLL':>9}{'CRPS':>9}{'calib':>8}{'Kupiec p':>10}{'hit%':>8}"
    print(header)
    print("-" * len(header))

    rows = []
    for tk in tickers:
        try:
            d = S.load_asset(tk, start=args.start, end=args.end)
            res = S.backtest_asset(d, seq_len=args.seq_len, alpha=args.alpha,
                                   epochs=args.epochs, device=args.device)
        except Exception as e:
            print(f"{tk:<8} ERROR: {e}")
            continue
        agg = res["aggregate"]
        bt = agg["var_backtest"]["kupiec_pof"]
        rows.append((agg["nll"], agg["crps"], agg["calibration_error"], bt["pvalue"],
                     agg["var_backtest"]["hit_rate"]))
        print(f"{tk:<8}{agg['n']:>6}{agg['nll']:>9.3f}{agg['crps']:>9.4f}"
              f"{agg['calibration_error']:>8.3f}{bt['pvalue']:>10.3f}"
              f"{agg['var_backtest']['hit_rate']*100:>7.2f}%")

    if rows:
        a = np.array(rows)
        print("-" * len(header))
        print(f"{'MEAN':<8}{'':>6}{a[:,0].mean():>9.3f}{a[:,1].mean():>9.4f}"
              f"{a[:,2].mean():>8.3f}{a[:,3].mean():>10.3f}{a[:,4].mean()*100:>7.2f}%")
        passed = int((a[:, 3] > 0.05).sum())
        print(f"\nKupiec pass (p>0.05): {passed}/{len(rows)} tickers   "
              f"(target VaR hit-rate {args.alpha*100:.0f}%)")


if __name__ == "__main__":
    main()
