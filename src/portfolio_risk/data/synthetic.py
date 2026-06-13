"""Synthetic single-asset data with realistic stylized facts.

Generates an AR(1) mean with GARCH(1,1) volatility clustering and **fat-tailed
(Student-t) innovations** — so the data has the properties (heteroscedasticity,
leptokurtosis) that make a Student-t forecaster meaningfully better than a
Gaussian one. Used for offline tests/demos that need no network.
"""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import pandas as pd


def make_synthetic_asset(n: int = 2500, seed: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """Return ``(features, target, returns, feature_names)``.

    - ``features`` : ``(n-1, F)`` causal features (no look-ahead), unscaled.
    - ``target``   : ``(n-1,)`` next-step return to predict.
    - ``returns``  : ``(n-1,)`` realised returns (for the GARCH feature).
    """
    rng = np.random.default_rng(seed)
    r = np.zeros(n)
    vol = np.full(n, 0.01)
    for t in range(1, n):
        vol[t] = np.sqrt(1e-6 + 0.08 * r[t - 1] ** 2 + 0.90 * vol[t - 1] ** 2)
        r[t] = 0.03 * r[t - 1] + vol[t] * rng.standard_t(6)  # fat-tailed shock

    s = pd.Series(r)
    feats = pd.DataFrame({
        "ret": r,
        "ret_5": s.rolling(5).mean(),
        "ret_21": s.rolling(21).mean(),
        "vol_5": s.rolling(5).std(),
        "vol_21": s.rolling(21).std(),
        "absret": np.abs(r),
        "ewma_vol": np.sqrt(pd.Series(r ** 2).ewm(alpha=0.06).mean()),
        "mom_10": s.rolling(10).sum(),
    }).fillna(0.0)

    X = feats.to_numpy(np.float32)
    target = np.r_[r[1:], 0.0].astype(np.float32)  # next-step return
    return X[:-1], target[:-1], r[:-1].astype(np.float32), list(feats.columns)
