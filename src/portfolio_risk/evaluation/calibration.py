"""Calibration diagnostics via the Probability Integral Transform (PIT).

If a forecast distribution is correct, then ``u = F(y)`` — the forecast CDF
evaluated at the realised return — is **Uniform(0, 1)**. Deviations reveal
specific failures: a U-shaped PIT histogram means the forecast is over-confident
(intervals too narrow), a hump means under-confident, and a slope means biased.

This module computes PIT values, their histogram, a KS distance from uniform,
and a coverage curve (empirical vs nominal central-interval coverage). All of it
is distribution-agnostic once you have the PIT values, so the same code serves
Gaussian and Student-t forecasts.
"""
from __future__ import annotations

from typing import Dict

import numpy as np
from scipy import stats


def pit_gaussian(mu, sigma, y) -> np.ndarray:
    return stats.norm.cdf(np.asarray(y, float), loc=np.asarray(mu, float), scale=np.asarray(sigma, float))


def pit_student_t(loc, scale, df, y) -> np.ndarray:
    return stats.t.cdf(np.asarray(y, float), np.asarray(df, float),
                       loc=np.asarray(loc, float), scale=np.asarray(scale, float))


def pit_histogram(pit, bins: int = 10):
    """Return ``(counts, edges)``; counts are densities (sum to 1 ⇒ flat ≈ 1)."""
    pit = np.asarray(pit, float)
    counts, edges = np.histogram(pit, bins=bins, range=(0.0, 1.0), density=True)
    return counts, edges


def pit_ks_uniform(pit) -> Dict[str, float]:
    """Kolmogorov-Smirnov distance of PIT values from Uniform(0,1).

    A large p-value is consistent with calibration; a small one rejects it.
    """
    pit = np.asarray(pit, float)
    res = stats.kstest(pit, "uniform")
    return {"ks_stat": float(res.statistic), "pvalue": float(res.pvalue)}


def coverage_curve(pit, levels=None):
    """Empirical coverage of central prediction intervals vs nominal ``levels``.

    For nominal central coverage ``c``, the realised return is inside the
    interval iff its PIT lies in ``[(1-c)/2, (1+c)/2]``. Returns
    ``(levels, empirical)`` arrays for plotting against the diagonal.
    """
    pit = np.asarray(pit, float)
    if levels is None:
        levels = np.linspace(0.1, 0.99, 19)
    levels = np.asarray(levels, float)
    lo = (1 - levels) / 2
    hi = (1 + levels) / 2
    empirical = np.array([np.mean((pit >= a) & (pit <= b)) for a, b in zip(lo, hi)])
    return levels, empirical


def calibration_error(pit, levels=None) -> float:
    """Mean absolute deviation between empirical and nominal coverage (lower = better)."""
    levels, empirical = coverage_curve(pit, levels)
    return float(np.mean(np.abs(empirical - levels)))


def interval_coverage(lower, upper, y) -> float:
    """Fraction of realised ``y`` falling within ``[lower, upper]`` (elementwise)."""
    lower, upper, y = (np.asarray(a, float) for a in (lower, upper, y))
    return float(np.mean((y >= lower) & (y <= upper)))
