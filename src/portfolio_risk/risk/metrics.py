"""Value-at-Risk (VaR) and Conditional VaR / Expected Shortfall (CVaR).

Conventions
-----------
- ``alpha`` is the tail probability (e.g. ``0.05`` for the 5% worst cases).
- All functions return VaR/CVaR as **positive loss magnitudes**. With returns
  ``R``, VaR at level ``alpha`` is ``-quantile(R, alpha)`` and CVaR is the
  (negative) mean of returns at or below that quantile.

Two estimators are provided:
- *historical*: non-parametric, from a sample of returns.
- *gaussian*  : parametric, from a predicted ``N(mean, std)`` — this is what the
  Transformer/LSTM feed in via their per-step ``mean``/``std`` outputs.
"""
from __future__ import annotations

import numpy as np
from scipy import stats


def historical_var(returns: np.ndarray, alpha: float = 0.05) -> float:
    returns = np.asarray(returns, dtype=float)
    return float(-np.quantile(returns, alpha))


def historical_cvar(returns: np.ndarray, alpha: float = 0.05) -> float:
    returns = np.asarray(returns, dtype=float)
    threshold = np.quantile(returns, alpha)
    tail = returns[returns <= threshold]
    return float(-tail.mean()) if tail.size else float(-threshold)


def gaussian_var(mean: float, std: float, alpha: float = 0.05) -> float:
    """Parametric VaR for ``R ~ N(mean, std^2)``."""
    z = stats.norm.ppf(alpha)
    return float(-(mean + std * z))


def gaussian_cvar(mean: float, std: float, alpha: float = 0.05) -> float:
    """Parametric Expected Shortfall for ``R ~ N(mean, std^2)``.

    ``ES = mean - std * phi(z_alpha) / alpha`` (return space); returned as a
    positive loss.
    """
    z = stats.norm.ppf(alpha)
    es = mean - std * stats.norm.pdf(z) / alpha
    return float(-es)


def student_t_var(loc, scale, df, alpha: float = 0.05):
    """Parametric VaR for a location-scale Student-t return ``R``.

    ``loc``/``scale``/``df`` are the head's parameters (``scale`` is the t scale
    parameter, *not* the standard deviation). Returns positive loss; accepts
    scalars or numpy arrays (broadcast elementwise).
    """
    q = stats.t.ppf(alpha, df, loc=loc, scale=scale)
    return -np.asarray(q, dtype=float) if np.ndim(q) else float(-q)


def student_t_cvar(loc, scale, df, alpha: float = 0.05):
    """Parametric Expected Shortfall (CVaR) for a location-scale Student-t.

    Closed form (McNeil, Frey & Embrechts). For the *standard* t with ``df``
    degrees of freedom and lower-tail quantile ``t_a = t_df^{-1}(alpha)``::

        E[T | T <= t_a] = -((df + t_a^2) / (df - 1)) * pdf_t(t_a; df) / alpha

    Then for ``R = loc + scale * T``, ``ES = loc + scale * E[T | T <= t_a]`` and
    CVaR (positive loss) is ``-ES``. Valid for ``df > 1``; the head enforces
    ``df > 2``. Accepts scalars or numpy arrays.
    """
    df = np.asarray(df, dtype=float)
    loc = np.asarray(loc, dtype=float)
    scale = np.asarray(scale, dtype=float)
    t_a = stats.t.ppf(alpha, df)
    pdf = stats.t.pdf(t_a, df)
    cond_mean_std_t = -((df + t_a**2) / (df - 1.0)) * pdf / alpha
    es = loc + scale * cond_mean_std_t
    cvar = -es
    return cvar if cvar.ndim else float(cvar)


def filtered_historical_var_cvar(
    standardized_residuals: np.ndarray,
    mean: float,
    sigma: float,
    alpha: float = 0.05,
):
    """Filtered Historical Simulation (FHS) VaR & CVaR.

    Best-practice semi-parametric estimator: take past *standardized* residuals
    ``z = (r - mu) / sigma`` (which are closer to i.i.d. than raw returns), then
    rebuild the forecast return distribution as ``mean + sigma * z``. This uses
    the volatility forecast (from the model or GARCH) while staying
    distribution-free about the shape of the standardized innovations.

    Returns ``(var, cvar)`` as positive losses.
    """
    z = np.asarray(standardized_residuals, dtype=float)
    z = z[np.isfinite(z)]
    scenarios = mean + sigma * z
    return historical_var(scenarios, alpha), historical_cvar(scenarios, alpha)


def empirical_var_cvar(samples: np.ndarray, alpha: float = 0.05):
    """VaR & CVaR from a sample of returns (e.g. Monte-Carlo draws).

    Returns ``(var, cvar)`` as positive losses.
    """
    return historical_var(samples, alpha), historical_cvar(samples, alpha)
