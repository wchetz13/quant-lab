"""Tests for factors.py: closed forms, statistical size/power, and known failure modes."""

import numpy as np
import pytest
from scipy import stats

from factors import (
    ar1_noise, estimate_betas, fama_macbeth, grs_test, newey_west_cov, ols,
    simulate_factor_market,
)


def test_ols_matches_normal_equations():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(200, 2))
    y = 0.3 + X @ [1.5, -0.7] + rng.normal(size=200)
    r = ols(y, X)
    Z = np.column_stack([np.ones(200), X])
    np.testing.assert_allclose(r.coef, np.linalg.solve(Z.T @ Z, Z.T @ y), atol=1e-10)
    assert 0 < r.r2 < 1


def test_classical_se_matches_scipy_linregress():
    rng = np.random.default_rng(1)
    x = rng.normal(size=300)
    y = 1 + 2 * x + rng.normal(size=300)
    r = ols(y, x)
    ref = stats.linregress(x, y)
    assert r.se_classical[1] == pytest.approx(ref.stderr, rel=1e-10)
    assert r.coef[1] == pytest.approx(ref.slope, rel=1e-10)


def test_newey_west_zero_lags_is_white_hc0():
    rng = np.random.default_rng(2)
    Z = np.column_stack([np.ones(150), rng.normal(size=150)])
    u = rng.normal(size=150) * (1 + np.abs(Z[:, 1]))
    xu = Z * u[:, None]
    bread = np.linalg.inv(Z.T @ Z)
    expected = bread @ (xu.T @ xu) @ bread
    np.testing.assert_allclose(newey_west_cov(Z, u, lags=0), expected, atol=1e-12)


def test_newey_west_psd():
    rng = np.random.default_rng(3)
    Z = np.column_stack([np.ones(120), rng.normal(size=120)])
    u = ar1_noise(120, 0.6, 0.3, rng)
    assert np.linalg.eigvalsh(newey_west_cov(Z, u, lags=8)).min() > -1e-12


def test_hac_coverage_beats_classical_under_autocorrelation():
    """With AR(1) regressor and errors, classical SEs undercover; Newey-West is much closer to 95%."""
    rng = np.random.default_rng(4)
    cover_c = cover_h = 0
    n = 400
    for _ in range(n):
        x = ar1_noise(250, 0.7, 0.0, rng)
        u = ar1_noise(250, 0.7, 0.0, rng)
        r = ols(1.0 + 0.5 * x + u, x, lags=8)
        cover_c += abs(r.coef[1] - 0.5) < 1.96 * r.se_classical[1]
        cover_h += abs(r.coef[1] - 0.5) < 1.96 * r.se_hac[1]
    assert cover_c / n < 0.90
    assert cover_h / n > cover_c / n + 0.03


def test_grs_matches_manual_single_asset():
    """N=K=1: GRS F equals the squared t-stat of the intercept (MLE scaling) adjusted for Sharpe."""
    m = simulate_factor_market(240, 1, [0.005], [0.04], alphas=np.array([0.004]), seed=5)
    g = grs_test(m.returns, m.factors)
    f = m.factors[:, 0]
    r = m.returns[:, 0]
    fit = ols(r, f)
    T = len(r)
    s2 = fit.resid @ fit.resid / T
    sr2 = f.mean() ** 2 / f.var()
    expected = (T - 2) * fit.coef[0] ** 2 / s2 / (1 + sr2)
    assert g.statistic == pytest.approx(expected, rel=1e-9)
    assert g.df == (1, T - 2)


def test_grs_size_close_to_nominal():
    rej = 0
    n = 400
    for s in range(n):
        m = simulate_factor_market(120, 10, [0.006], [0.045], seed=100 + s)
        rej += grs_test(m.returns, m.factors).pvalue < 0.05
    assert 0.02 < rej / n < 0.09


def test_grs_has_power_against_alphas():
    rej = 0
    n = 100
    for s in range(n):
        m = simulate_factor_market(120, 10, [0.006], [0.045], alphas=np.full(10, 0.004), seed=900 + s)
        rej += grs_test(m.returns, m.factors).pvalue < 0.05
    assert rej / n > 0.8


def test_grs_requires_enough_observations():
    with pytest.raises(ValueError):
        grs_test(np.zeros((10, 10)), np.zeros((10, 1)))


def test_estimate_betas_recovers_truth():
    m = simulate_factor_market(5000, 20, [0.005, 0.003], [0.04, 0.03], idio_vol=0.01, seed=6)
    assert np.abs(estimate_betas(m.returns, m.factors) - m.betas).max() < 0.05


def test_fama_macbeth_recovers_premia_with_true_betas():
    m = simulate_factor_market(1500, 60, [0.006], [0.04], idio_vol=0.01, seed=7)
    fm = fama_macbeth(m.returns, m.betas)
    assert fm.gamma[1] == pytest.approx(0.006, abs=4 * fm.se[1])
    assert abs(fm.gamma[0]) < 4 * fm.se[0]


def test_fama_macbeth_se_is_time_series_sd():
    rng = np.random.default_rng(8)
    R = rng.normal(size=(200, 30))
    B = rng.normal(size=(30, 2))
    fm = fama_macbeth(R, B, lags=0)
    np.testing.assert_allclose(fm.se, fm.gamma_t.std(axis=0, ddof=1) / np.sqrt(200))
    np.testing.assert_allclose(fm.se_nw, fm.gamma_t.std(axis=0, ddof=0) / np.sqrt(200), rtol=1e-10)


def test_omitted_factor_shifts_alphas_and_grs_rejects():
    """If a priced factor is left out and betas are correlated with it, the one-factor model fails GRS."""
    rng = np.random.default_rng(9)
    T, N = 400, 12
    f = rng.normal([0.005, 0.010], [0.04, 0.02], size=(T, 2))
    b = np.column_stack([rng.normal(1, 0.3, N), rng.normal(0, 1.0, N)])
    R = f @ b.T + rng.normal(0, 0.005, (T, N))
    assert grs_test(R, f[:, :1]).pvalue < 0.01
    assert grs_test(R, f).pvalue > 0.01
