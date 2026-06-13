"""VaR backtesting: Kupiec and Christoffersen exceedance tests.

A VaR forecast at level ``alpha`` claims the loss will exceed it only ``alpha``
of the time. Backtesting checks that claim out-of-sample:

- **Exceedance (hit)**: realised return ``r_t`` falls below ``-VaR_t``
  (loss exceeds VaR).
- **Kupiec POF** (unconditional coverage): is the *frequency* of hits ≈ alpha?
- **Christoffersen independence**: are hits *independent* (not clustered in
  volatile stretches)? Clustering is the dangerous failure mode VaR-by-frequency
  alone misses.
- **Conditional coverage**: both at once (``LR_cc = LR_uc + LR_ind``).

Each test returns a likelihood-ratio statistic, its chi-square p-value, and the
counts behind it. ``xlogy`` is used so empty cells (``0 * log 0``) are handled as 0.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats
from scipy.special import xlogy


def var_exceedances(returns, var) -> np.ndarray:
    """Boolean hit sequence: ``True`` where the realised loss exceeds VaR.

    ``var`` is a positive loss magnitude (per-step VaR forecast) aligned with
    ``returns``. A hit is ``returns < -var``.
    """
    returns = np.asarray(returns, float)
    var = np.asarray(var, float)
    return returns < -var


def kupiec_pof(hits, alpha: float) -> Dict[str, float]:
    """Kupiec proportion-of-failures (unconditional coverage) test."""
    hits = np.asarray(hits).astype(int)
    n = hits.size
    x = int(hits.sum())
    pi = x / n if n else 0.0
    ll_null = xlogy(n - x, 1 - alpha) + xlogy(x, alpha)
    ll_alt = xlogy(n - x, 1 - pi) + xlogy(x, pi)
    lr = -2.0 * (ll_null - ll_alt)
    pvalue = float(stats.chi2.sf(lr, 1))
    return {
        "n": n, "exceedances": x,
        "expected": alpha * n, "observed_rate": pi, "alpha": alpha,
        "lr": float(lr), "pvalue": pvalue,
    }


def christoffersen_independence(hits) -> Dict[str, float]:
    """Christoffersen test that hits are serially independent (no clustering)."""
    h = np.asarray(hits).astype(int)
    prev, cur = h[:-1], h[1:]
    n00 = int(np.sum((prev == 0) & (cur == 0)))
    n01 = int(np.sum((prev == 0) & (cur == 1)))
    n10 = int(np.sum((prev == 1) & (cur == 0)))
    n11 = int(np.sum((prev == 1) & (cur == 1)))

    pi01 = n01 / (n00 + n01) if (n00 + n01) else 0.0
    pi11 = n11 / (n10 + n11) if (n10 + n11) else 0.0
    pi = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)

    ll_null = xlogy(n00 + n10, 1 - pi) + xlogy(n01 + n11, pi)
    ll_alt = (xlogy(n00, 1 - pi01) + xlogy(n01, pi01)
              + xlogy(n10, 1 - pi11) + xlogy(n11, pi11))
    lr = -2.0 * (ll_null - ll_alt)
    pvalue = float(stats.chi2.sf(lr, 1))
    return {"n00": n00, "n01": n01, "n10": n10, "n11": n11,
            "lr": float(lr), "pvalue": pvalue}


def christoffersen_cc(hits, alpha: float) -> Dict[str, float]:
    """Conditional coverage: ``LR_cc = LR_uc + LR_ind`` ~ chi-square(2)."""
    uc = kupiec_pof(hits, alpha)
    ind = christoffersen_independence(hits)
    lr = uc["lr"] + ind["lr"]
    return {"lr": float(lr), "pvalue": float(stats.chi2.sf(lr, 2))}


def var_backtest(returns, var, alpha: float) -> Dict[str, object]:
    """Run the full exceedance backtest and return a combined report."""
    hits = var_exceedances(returns, var)
    return {
        "kupiec_pof": kupiec_pof(hits, alpha),
        "christoffersen_independence": christoffersen_independence(hits),
        "christoffersen_cc": christoffersen_cc(hits, alpha),
        "hit_rate": float(np.mean(hits)),
    }
