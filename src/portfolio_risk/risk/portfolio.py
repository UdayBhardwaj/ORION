"""Covariance-based portfolio aggregation.

Per-asset forecasts (means and variances from the Transformer/GARCH) are
combined into a portfolio mean and variance using a covariance matrix. The
covariance can be assembled from per-asset volatility forecasts plus a
correlation matrix (e.g. an EWMA/empirical correlation of historical returns).
"""
from __future__ import annotations

import numpy as np


def covariance_from_vols_corr(vols: np.ndarray, corr: np.ndarray) -> np.ndarray:
    """Build ``Sigma = D @ corr @ D`` where ``D = diag(vols)``.

    Lets you plug per-asset (forecast) volatilities into a correlation structure
    estimated separately.
    """
    vols = np.asarray(vols, dtype=float).reshape(-1)
    corr = np.asarray(corr, dtype=float)
    D = np.diag(vols)
    return D @ corr @ D


def portfolio_mean_variance(
    weights: np.ndarray,
    asset_means: np.ndarray,
    cov: np.ndarray,
):
    """Return ``(portfolio_mean, portfolio_variance)`` for given weights.

    ``portfolio_mean = w·mu``, ``portfolio_variance = wᵀ Σ w``.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    mu = np.asarray(asset_means, dtype=float).reshape(-1)
    Sigma = np.asarray(cov, dtype=float)
    port_mean = float(w @ mu)
    port_var = float(w @ Sigma @ w)
    return port_mean, port_var


def empirical_correlation(returns: np.ndarray) -> np.ndarray:
    """Pearson correlation matrix from a ``(T, n_assets)`` returns array."""
    returns = np.asarray(returns, dtype=float)
    return np.corrcoef(returns, rowvar=False)


def correlation_from_covariance(cov: np.ndarray) -> np.ndarray:
    """Convert a covariance matrix to a correlation matrix."""
    cov = np.asarray(cov, dtype=float)
    d = np.sqrt(np.clip(np.diag(cov), 1e-300, None))
    corr = cov / np.outer(d, d)
    np.fill_diagonal(corr, 1.0)
    return corr


def ledoit_wolf_covariance(returns: np.ndarray):
    """Ledoit-Wolf shrinkage covariance from a ``(T, n_assets)`` returns array.

    The sample covariance is noisy and often ill-conditioned (especially when
    assets ≳ observations); shrinking it toward a structured target stabilises
    portfolio risk estimates. Returns ``(covariance, shrinkage_intensity)``.
    """
    from sklearn.covariance import LedoitWolf

    lw = LedoitWolf().fit(np.asarray(returns, dtype=float))
    return lw.covariance_, float(lw.shrinkage_)


def _chol_psd(mat: np.ndarray, jitter: float = 1e-12) -> np.ndarray:
    """Cholesky factor of a (possibly only PSD) matrix, with jitter / eigen-clip."""
    mat = np.asarray(mat, dtype=float)
    n = mat.shape[0]
    for k in range(8):
        try:
            add = 0.0 if k == 0 else jitter * 10.0 ** k
            return np.linalg.cholesky(mat + add * np.eye(n))
        except np.linalg.LinAlgError:
            continue
    # Last resort: clip negative eigenvalues to make it PD.
    w, V = np.linalg.eigh(mat)
    psd = (V * np.clip(w, 1e-12, None)) @ V.T
    return np.linalg.cholesky(psd + 1e-12 * np.eye(n))


def simulate_asset_returns(
    means: np.ndarray,
    vols: np.ndarray,
    corr: np.ndarray,
    n_sims: int = 100_000,
    dist: str = "t",
    df: float = 6.0,
    seed: int = 0,
) -> np.ndarray:
    """Simulate joint one-step asset returns of shape ``(n_sims, n_assets)``.

    Marginals are ``mean + vol * shock`` with unit-variance shocks. Dependence:

    - ``dist="gaussian"`` : multivariate normal (linear correlation only).
    - ``dist="t"``        : multivariate Student-t with ``df`` — a common chi-square
      mixing factor across assets gives heavy tails **and tail dependence**
      (assets crash together more than a Gaussian copula implies). Shocks are
      rescaled by ``sqrt((df-2)/df)`` so ``vols`` remain the true std devs.
    """
    rng = np.random.default_rng(seed)
    means = np.asarray(means, dtype=float).reshape(-1)
    vols = np.asarray(vols, dtype=float).reshape(-1)
    d = means.size

    L = _chol_psd(np.asarray(corr, dtype=float))
    z = rng.standard_normal((n_sims, d)) @ L.T          # correlated unit-var normals
    if dist == "t":
        g = rng.chisquare(df, size=n_sims) / df
        shocks = (z / np.sqrt(g)[:, None]) * np.sqrt((df - 2.0) / df)
    elif dist == "gaussian":
        shocks = z
    else:
        raise ValueError(f"Unknown dist: {dist!r}")
    return means[None, :] + vols[None, :] * shocks


def monte_carlo_portfolio_risk(
    weights: np.ndarray,
    means: np.ndarray,
    vols: np.ndarray,
    corr: np.ndarray,
    alpha: float = 0.05,
    dist: str = "t",
    df: float = 6.0,
    n_sims: int = 100_000,
    seed: int = 0,
):
    """Monte-Carlo portfolio VaR & CVaR by simulating the joint asset distribution.

    The only way to get a portfolio CVaR that respects fat tails *and* tail
    dependence (no closed form for the t-copula sum). Returns a dict with
    ``var``, ``cvar`` (positive losses), portfolio ``mean``/``std``, and the
    simulated portfolio-return ``samples``.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    sims = simulate_asset_returns(means, vols, corr, n_sims, dist, df, seed)
    port = sims @ w
    q = np.quantile(port, alpha)
    return {
        "var": float(-q),
        "cvar": float(-port[port <= q].mean()),
        "mean": float(port.mean()),
        "std": float(port.std()),
        "samples": port,
    }


def parametric_portfolio_var_cvar(weights, means, cov, alpha: float = 0.05):
    """Gaussian closed-form portfolio VaR/CVaR from portfolio mean & variance."""
    from .metrics import gaussian_cvar, gaussian_var

    pm, pv = portfolio_mean_variance(weights, means, cov)
    sd = float(np.sqrt(pv))
    return {"var": gaussian_var(pm, sd, alpha), "cvar": gaussian_cvar(pm, sd, alpha),
            "mean": pm, "std": sd}


def filtered_historical_portfolio_risk(weights, means, vols, std_residuals, alpha: float = 0.05):
    """Portfolio Filtered Historical Simulation.

    ``std_residuals`` is a ``(T, n_assets)`` history of *standardized* residuals.
    Reusing each historical row across all assets preserves the empirical
    cross-asset dependence (including joint tail moves) while rescaling to the
    current forecast ``means``/``vols``. Distribution-free in shape.
    """
    w = np.asarray(weights, dtype=float).reshape(-1)
    means = np.asarray(means, dtype=float).reshape(-1)
    vols = np.asarray(vols, dtype=float).reshape(-1)
    Z = np.asarray(std_residuals, dtype=float)
    scenarios = means[None, :] + vols[None, :] * Z      # (T, n_assets)
    port = scenarios @ w
    q = np.quantile(port, alpha)
    return {"var": float(-q), "cvar": float(-port[port <= q].mean()), "samples": port}
