"""Price loading and per-asset feature engineering.

``download_prices`` pulls adjusted close prices via ``yfinance`` (optional import
so the rest of the package works offline). ``build_features`` turns a single
asset's price series into a feature matrix the forecasting models consume, and
``make_target`` produces the next-step log return to predict.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Union

import numpy as np
import pandas as pd


def download_prices(
    tickers: Union[str, Sequence[str]],
    start: Optional[str] = None,
    end: Optional[str] = None,
    interval: str = "1d",
) -> pd.DataFrame:
    """Download adjusted close prices. Returns a DataFrame indexed by date,
    one column per ticker."""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("download_prices requires yfinance: pip install yfinance") from exc

    tickers = [tickers] if isinstance(tickers, str) else list(tickers)
    data = yf.download(
        tickers, start=start, end=end, interval=interval,
        auto_adjust=True, progress=False,
    )
    close = data["Close"]
    if isinstance(close, pd.Series):
        close = close.to_frame(tickers[0])
    return close.dropna(how="all")


def log_returns(prices: pd.Series) -> pd.Series:
    """Daily log returns of a price series."""
    return np.log(prices / prices.shift(1))


def build_features(prices: pd.Series) -> pd.DataFrame:
    """Construct a per-asset feature matrix from a single price series.

    Features are intentionally simple and causal (no look-ahead): all rolling
    statistics use only past/current data. Rows with NaNs (from warm-up windows)
    are dropped by the caller via :func:`prepare_asset`.
    """
    r = log_returns(prices)
    feats = pd.DataFrame(index=prices.index)
    feats["ret"] = r
    feats["ret_5"] = r.rolling(5).mean()
    feats["ret_21"] = r.rolling(21).mean()
    feats["vol_5"] = r.rolling(5).std()
    feats["vol_21"] = r.rolling(21).std()
    feats["mom_10"] = prices.pct_change(10)
    # z-scored price vs its 21d mean (mean-reversion signal)
    ma = prices.rolling(21).mean()
    sd = prices.rolling(21).std()
    feats["zscore_21"] = (prices - ma) / sd
    feats["range_proxy"] = r.abs().rolling(5).mean()
    return feats


def prepare_asset(prices: pd.Series, standardize: bool = True):
    """Return ``(features, target, feature_names)`` aligned and NaN-free.

    The target is the **next-step** log return (shifted -1 so row *t* predicts
    the return realised at *t+1*). When ``standardize`` is True, features are
    z-scored using their own (in-sample) statistics.

    NOTE: for walk-forward validation you should fit the standardization on the
    training fold only. Here we expose a single-shot helper for quick experiments;
    ``scripts/train.py`` shows the per-fold pattern.
    """
    feats = build_features(prices)
    target = log_returns(prices).shift(-1).rename("target")
    df = feats.join(target).dropna()

    X = df[feats.columns].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.float32)

    if standardize and len(X) > 1:
        mu = X.mean(axis=0, keepdims=True)
        sigma = X.std(axis=0, keepdims=True) + 1e-8
        X = (X - mu) / sigma

    return X, y, list(feats.columns)


def prepare_asset_dated(prices: pd.Series):
    """Like :func:`prepare_asset` but also returns realised returns and the date index.

    Returns ``(X, target, returns, feature_names, dates)`` — all aligned and
    NaN-free. ``returns`` is the realised (current-step) log return for each row
    (used for the GARCH feature); ``dates`` is the aligned DatetimeIndex for
    plotting. Features are left unscaled (callers scale per-fold).
    """
    feats = build_features(prices)
    target = log_returns(prices).shift(-1).rename("target")
    df = feats.join(target).dropna()
    X = df[feats.columns].to_numpy(dtype=np.float32)
    y = df["target"].to_numpy(dtype=np.float32)
    returns = df["ret"].to_numpy(dtype=np.float32)
    return X, y, returns, list(feats.columns), df.index
