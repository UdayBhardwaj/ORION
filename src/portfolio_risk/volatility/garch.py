"""GARCH-family volatility via the ``arch`` package.

GARCH gives a well-understood, econometric volatility forecast that we compare
against (and can blend with) the Transformer's learned variance head. ``arch``
is an optional import.

Note: ``arch`` is numerically happier on percentage returns, so returns are
scaled by 100 internally and forecasts are rescaled back.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class GarchFit:
    result: object   # arch ARCHModelResult
    scale: float     # factor applied to returns before fitting


def fit_garch(
    returns: np.ndarray,
    p: int = 1,
    q: int = 1,
    dist: str = "normal",
    mean: str = "Constant",
) -> GarchFit:
    """Fit a GARCH(p, q) model to a 1-D returns array."""
    try:
        from arch import arch_model
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("fit_garch requires the 'arch' package: pip install arch") from exc

    r = np.asarray(returns, dtype=float)
    r = r[np.isfinite(r)]
    scale = 100.0
    # rescale=False: we control the ×100 scaling, so arch must not auto-rescale
    # (which would put params on a different scale and break our recursion).
    model = arch_model(r * scale, vol="GARCH", p=p, q=q, dist=dist, mean=mean, rescale=False)
    res = model.fit(disp="off")
    return GarchFit(result=res, scale=scale)


def forecast_volatility(fit: GarchFit, horizon: int = 1) -> np.ndarray:
    """Forecast conditional volatility (std dev) for the next ``horizon`` steps.

    Returns an array of length ``horizon`` in the original return units.
    """
    fc = fit.result.forecast(horizon=horizon, reindex=False)
    variance = fc.variance.values[-1]            # (horizon,) in scaled units
    sigma = np.sqrt(variance) / fit.scale         # back to original units
    return np.asarray(sigma, dtype=float)


def filtered_volatility(
    returns: np.ndarray,
    train_end: int | None = None,
    p: int = 1,
    q: int = 1,
    dist: str = "normal",
) -> np.ndarray:
    """Causal GARCH(1,1) conditional volatility for use as a model **feature**.

    GARCH is hard to beat on volatility, so the "best version" cooperates with it
    rather than ignoring it: this returns a conditional-volatility series the
    Transformer can consume alongside its other features.

    Leakage control: parameters are estimated on ``returns[:train_end]`` only,
    then the GARCH variance recursion
    ``sigma2_t = omega + alpha * eps_{t-1}^2 + beta * sigma2_{t-1}`` is rolled
    forward over the *full* series using realised (past) returns. So value at
    time ``t`` depends only on information available at ``t`` and on parameters
    fit strictly in-sample.

    Returns sigma (std dev) in the original return units, length ``len(returns)``.
    """
    try:
        from arch import arch_model
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("filtered_volatility requires the 'arch' package: pip install arch") from exc

    r = np.asarray(returns, dtype=float)
    n = r.size
    te = n if train_end is None else int(train_end)
    scale = 100.0

    res = arch_model(r[:te] * scale, vol="GARCH", p=p, q=q, dist=dist,
                     mean="Constant", rescale=False).fit(disp="off")
    par = res.params
    mu = float(par.get("mu", 0.0))
    omega = float(par["omega"])
    alpha = float(par["alpha[1]"])
    beta = float(par["beta[1]"])

    eps = r * scale - mu
    sig2 = np.empty(n)
    # In-sample: use arch's own filtered conditional variance (exact, and robust
    # even at the near-IGARCH boundary where alpha+beta -> 1). Out-of-sample: roll
    # the recursion forward with frozen, train-only parameters and realised
    # (past) returns -- causal, no leakage.
    sig2[:te] = np.asarray(res.conditional_volatility) ** 2
    for t in range(te, n):
        sig2[t] = omega + alpha * eps[t - 1] ** 2 + beta * sig2[t - 1]
    return (np.sqrt(sig2) / scale).astype(np.float32)
