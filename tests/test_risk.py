"""Risk-metric tests (numpy/scipy only — run without torch).

These validate the analytic VaR/CVaR against Monte-Carlo simulation, which is
the property that actually makes the risk engine trustworthy.
"""
import numpy as np
import pytest

stats = pytest.importorskip("scipy.stats")

from portfolio_risk.risk import metrics


def _mc_var_cvar(samples, alpha):
    q = np.quantile(samples, alpha)
    return float(-q), float(-samples[samples <= q].mean())


@pytest.mark.parametrize("loc,scale,df,alpha", [
    (0.0, 0.01, 3.0, 0.05),
    (0.0005, 0.012, 5.0, 0.01),
    (-0.001, 0.02, 2.5, 0.05),
    (0.0, 0.008, 30.0, 0.05),
])
def test_student_t_var_cvar_match_monte_carlo(loc, scale, df, alpha):
    s = stats.t.rvs(df, loc=loc, scale=scale, size=2_000_000, random_state=42)
    mc_var, mc_cvar = _mc_var_cvar(s, alpha)
    assert metrics.student_t_var(loc, scale, df, alpha) == pytest.approx(mc_var, rel=2e-2)
    assert metrics.student_t_cvar(loc, scale, df, alpha) == pytest.approx(mc_cvar, rel=2e-2)


def test_gaussian_var_cvar_match_monte_carlo():
    mean, std, alpha = 0.0004, 0.011, 0.05
    s = np.random.default_rng(0).normal(mean, std, 2_000_000)
    mc_var, mc_cvar = _mc_var_cvar(s, alpha)
    assert metrics.gaussian_var(mean, std, alpha) == pytest.approx(mc_var, rel=2e-2)
    assert metrics.gaussian_cvar(mean, std, alpha) == pytest.approx(mc_cvar, rel=2e-2)


def test_cvar_dominates_var():
    # CVaR (mean of the tail) is always >= VaR (the tail boundary).
    assert metrics.student_t_cvar(0.0, 0.01, 4.0, 0.05) >= metrics.student_t_var(0.0, 0.01, 4.0, 0.05)


def test_student_t_array_inputs_broadcast():
    loc = np.zeros(3)
    scale = np.array([0.01, 0.02, 0.03])
    df = np.array([3.0, 5.0, 10.0])
    var = metrics.student_t_var(loc, scale, df, 0.05)
    assert var.shape == (3,) and np.all(var > 0)


def test_filtered_historical_simulation():
    z = np.random.default_rng(1).standard_t(5, size=10_000)  # standardized residuals
    var, cvar = metrics.filtered_historical_var_cvar(z, mean=0.0, sigma=0.01, alpha=0.05)
    assert cvar >= var > 0
