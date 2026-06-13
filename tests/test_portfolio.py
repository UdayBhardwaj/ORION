"""Portfolio risk-engine tests (numpy/scipy/sklearn — no torch)."""
import numpy as np
import pytest

pytest.importorskip("scipy")

from portfolio_risk.risk import portfolio as pf


def test_mc_gaussian_matches_parametric():
    # Monte-Carlo Gaussian portfolio VaR should match the closed-form Gaussian VaR.
    means = np.array([0.0003, 0.0005])
    vols = np.array([0.012, 0.018])
    corr = np.array([[1.0, 0.4], [0.4, 1.0]])
    weights = np.array([0.6, 0.4])

    cov = pf.covariance_from_vols_corr(vols, corr)
    para = pf.parametric_portfolio_var_cvar(weights, means, cov, alpha=0.05)
    mc = pf.monte_carlo_portfolio_risk(weights, means, vols, corr, alpha=0.05,
                                       dist="gaussian", n_sims=400_000, seed=1)
    assert mc["var"] == pytest.approx(para["var"], rel=2e-2)
    assert mc["cvar"] == pytest.approx(para["cvar"], rel=2e-2)
    assert mc["std"] == pytest.approx(para["std"], rel=2e-2)


def test_t_copula_has_fatter_tail_than_gaussian():
    # Same vols/corr: the multivariate-t (tail dependence) must give a larger CVaR.
    means = np.zeros(3)
    vols = np.array([0.015, 0.02, 0.01])
    corr = np.array([[1.0, 0.6, 0.5], [0.6, 1.0, 0.55], [0.5, 0.55, 1.0]])
    weights = np.array([1 / 3, 1 / 3, 1 / 3])

    g = pf.monte_carlo_portfolio_risk(weights, means, vols, corr, dist="gaussian", n_sims=400_000, seed=2)
    t = pf.monte_carlo_portfolio_risk(weights, means, vols, corr, dist="t", df=4.0, n_sims=400_000, seed=2)
    # Comparable centre (std) but heavier tail.
    assert t["std"] == pytest.approx(g["std"], rel=5e-2)
    assert t["cvar"] > g["cvar"]


def test_ledoit_wolf_is_psd_and_shrinks():
    rng = np.random.default_rng(0)
    returns = rng.standard_normal((250, 8)) * 0.01
    cov, shrink = pf.ledoit_wolf_covariance(returns)
    assert cov.shape == (8, 8)
    assert 0.0 <= shrink <= 1.0
    assert np.all(np.linalg.eigvalsh(cov) > 0)  # positive definite


def test_chol_handles_rank_deficient_correlation():
    corr = np.array([[1.0, 1.0], [1.0, 1.0]])  # singular (perfect correlation)
    L = pf._chol_psd(corr)
    assert np.all(np.isfinite(L))


def test_portfolio_fhs_preserves_dependence():
    rng = np.random.default_rng(3)
    Z = rng.standard_normal((1000, 2))
    out = pf.filtered_historical_portfolio_risk(
        weights=np.array([0.5, 0.5]),
        means=np.zeros(2), vols=np.array([0.01, 0.02]),
        std_residuals=Z, alpha=0.05,
    )
    assert out["cvar"] >= out["var"] > 0
