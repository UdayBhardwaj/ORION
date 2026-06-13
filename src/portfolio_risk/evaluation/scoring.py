"""Proper scoring rules and point-error metrics for distributional forecasts.

A *proper* scoring rule is minimised (in expectation) by the true distribution,
so it rewards both calibration and sharpness:

- **NLL** (logarithmic score) — what we train on.
- **CRPS** (Continuous Ranked Probability Score) — robust, in the units of the
  target, and defined even when the density is awkward. Closed forms are
  provided for Gaussian and Student-t and cross-checked against a sample-based
  estimator in the tests.

Point metrics (RMSE/MAE on the predictive mean) are reported too, but note: for
daily returns these are dominated by noise and are *not* the headline number —
the distributional scores are.
"""
from __future__ import annotations

import numpy as np
from scipy import stats
from scipy.special import beta as _beta


def _arr(*xs):
    return tuple(np.asarray(x, dtype=float) for x in xs)


# --------------------------------------------------------------------------- #
# Point-error metrics
# --------------------------------------------------------------------------- #
def rmse(mean, y) -> float:
    mean, y = _arr(mean, y)
    return float(np.sqrt(np.mean((mean - y) ** 2)))


def mae(mean, y) -> float:
    mean, y = _arr(mean, y)
    return float(np.mean(np.abs(mean - y)))


# --------------------------------------------------------------------------- #
# Negative log-likelihood (logarithmic score), per-observation or mean
# --------------------------------------------------------------------------- #
def nll_gaussian(mu, sigma, y, reduce: bool = True):
    mu, sigma, y = _arr(mu, sigma, y)
    nll = -stats.norm.logpdf(y, loc=mu, scale=sigma)
    return float(nll.mean()) if reduce else nll


def nll_student_t(loc, scale, df, y, reduce: bool = True):
    loc, scale, df, y = _arr(loc, scale, df, y)
    nll = -stats.t.logpdf(y, df, loc=loc, scale=scale)
    return float(nll.mean()) if reduce else nll


# --------------------------------------------------------------------------- #
# CRPS
# --------------------------------------------------------------------------- #
def crps_gaussian(mu, sigma, y, reduce: bool = True):
    """Closed-form CRPS for ``N(mu, sigma^2)`` (Gneiting & Raftery, 2007)."""
    mu, sigma, y = _arr(mu, sigma, y)
    z = (y - mu) / sigma
    crps = sigma * (z * (2 * stats.norm.cdf(z) - 1) + 2 * stats.norm.pdf(z) - 1.0 / np.sqrt(np.pi))
    return float(crps.mean()) if reduce else crps


def crps_student_t(loc, scale, df, y, reduce: bool = True):
    """Closed-form CRPS for a location-scale Student-t (Jordan et al., 2019).

    Requires ``df > 1``; the forecast head enforces ``df > 2``.
    """
    loc, scale, df, y = _arr(loc, scale, df, y)
    w = (y - loc) / scale
    cdf = stats.t.cdf(w, df)
    pdf = stats.t.pdf(w, df)
    term1 = w * (2 * cdf - 1)
    term2 = 2 * pdf * (df + w ** 2) / (df - 1)
    const = (2 * np.sqrt(df) / (df - 1)) * _beta(0.5, df - 0.5) / _beta(0.5, df / 2) ** 2
    crps = scale * (term1 + term2 - const)
    return float(crps.mean()) if reduce else crps


def crps_sample(samples, y) -> float:
    """Distribution-free CRPS estimate from Monte-Carlo ``samples`` vs scalar ``y``.

    Uses the energy-form, unbiased over distinct pairs, in O(m log m) via a
    sorted closed form for the mean absolute pairwise difference.
    """
    x = np.sort(np.asarray(samples, dtype=float).ravel())
    m = x.size
    if m < 2:
        raise ValueError("crps_sample needs at least 2 samples")
    e_obs = np.abs(x - y).mean()
    idx = np.arange(1, m + 1)
    # sum over all ordered pairs |x_i - x_j| = 2 * sum_i (2i - m - 1) x_(i)
    e_pair = 2.0 * np.sum((2 * idx - m - 1) * x) / (m * (m - 1))
    return float(e_obs - 0.5 * e_pair)
