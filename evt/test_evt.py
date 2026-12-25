"""Tests for the EVT module: fits against known tails, closed forms and test size."""

import numpy as np
import pytest
from scipy import stats

import evt


def test_pwm_and_mle_recover_gpd_parameters():
    y = stats.genpareto.rvs(0.3, scale=2.0, size=20000, random_state=1)
    for xi, beta in (evt.fit_gpd_pwm(y), evt.fit_gpd(y)):
        assert xi == pytest.approx(0.3, abs=0.03)
        assert beta == pytest.approx(2.0, abs=0.1)


def test_mle_matches_scipy():
    y = stats.genpareto.rvs(0.2, scale=1.5, size=3000, random_state=2)
    xi, beta = evt.fit_gpd(y)
    c, _, scale = stats.genpareto.fit(y, floc=0.0)
    assert xi == pytest.approx(c, abs=2e-3)
    assert beta == pytest.approx(scale, rel=5e-3)


def test_negative_loglik_matches_scipy_and_exponential_limit():
    y = stats.genpareto.rvs(0.25, scale=1.0, size=200, random_state=3)
    assert evt.gpd_neg_loglik(np.array([0.25, 1.0]), y) == pytest.approx(-stats.genpareto.logpdf(y, 0.25, scale=1.0).sum())
    near = evt.gpd_neg_loglik(np.array([1e-10, 1.0]), y)
    assert near == pytest.approx(evt.gpd_neg_loglik(np.array([0.0, 1.0]), y), rel=1e-6)


def test_gpd_var_es_recover_pareto_tail_exactly():
    # Exact Pareto losses: P(L > x) = x^-a, xi = 1/a. Closed forms for VaR and ES.
    a, alpha = 3.0, 0.001
    fit = evt.GPDFit(xi=1 / a, beta=1.0 * (1 / a), threshold=1.0, n_total=1000, n_exceed=1000)
    var_true = alpha ** (-1 / a)
    assert evt.gpd_var(fit, alpha) == pytest.approx(var_true)
    assert evt.gpd_es(fit, alpha) == pytest.approx(var_true * a / (a - 1))


def test_exponential_limit_var():
    fit = evt.GPDFit(xi=0.0, beta=2.0, threshold=1.0, n_total=100, n_exceed=10)
    assert evt.gpd_var(fit, 0.01) == pytest.approx(1.0 + 2.0 * np.log(10.0))


def test_es_exceeds_var_and_infinite_when_xi_ge_one():
    fit = evt.GPDFit(xi=0.3, beta=1.0, threshold=2.0, n_total=1000, n_exceed=50)
    assert evt.gpd_es(fit, 0.005) > evt.gpd_var(fit, 0.005)
    assert evt.gpd_es(evt.GPDFit(1.2, 1.0, 2.0, 1000, 50), 0.005) == float("inf")


def test_alpha_above_threshold_probability_rejected():
    fit = evt.GPDFit(0.2, 1.0, 2.0, 1000, 50)
    with pytest.raises(ValueError):
        evt.gpd_var(fit, 0.06)


def test_student_t_tail_index_is_inverse_dof():
    x = stats.t.rvs(4, size=200000, random_state=4)
    assert evt.hill_estimator(x, 2000) == pytest.approx(0.25, abs=0.06)
    # GPD on a t tail converges slowly (second-order bias), so the tolerance is wider
    assert evt.fit_pot(x, 0.98).xi == pytest.approx(0.25, abs=0.08)


def test_hill_matches_pareto_and_validates_k():
    x = stats.pareto.rvs(2.0, size=50000, random_state=5)
    assert evt.hill_estimator(x, 1000) == pytest.approx(0.5, abs=0.06)
    with pytest.raises(ValueError):
        evt.hill_estimator(x, 0)


def test_mean_excess_linear_for_gpd():
    y = stats.genpareto.rvs(0.25, scale=1.0, size=200000, random_state=6)
    u = np.array([0.5, 1.0, 2.0])
    # e(u) = (beta + xi u) / (1 - xi)
    assert evt.mean_excess(y, u) == pytest.approx((1.0 + 0.25 * u) / 0.75, rel=0.05)


def test_student_t_reference_var_es_against_numerical_integration():
    var, es = evt.student_t_var_es(0.01, 4.0)
    assert var == pytest.approx(stats.t.ppf(0.99, 4))
    num = stats.t.expect(lambda x: x, args=(4,), lb=var, ub=np.inf) / 0.01
    assert es == pytest.approx(num, rel=1e-6)


def test_pot_var_close_to_truth_for_t_data():
    # a single 5000-point sample is noisy at the 99.9% level; the median over seeds is not
    est = [evt.gpd_var(evt.fit_pot(stats.t.rvs(3, size=5000, random_state=s), 0.95), 0.001) for s in range(15)]
    assert np.median(est) == pytest.approx(evt.student_t_var_es(0.001, 3.0)[0], rel=0.15)


def test_gaussian_and_historical_helpers():
    x = np.random.default_rng(8).normal(size=200000)
    v, e = evt.gaussian_var_es(x, 0.01)
    assert v == pytest.approx(2.3263, abs=0.03) and e == pytest.approx(2.665, abs=0.04)
    hv, he = evt.historical_var_es(x, 0.01)
    assert hv == pytest.approx(2.3263, abs=0.05) and he > hv


def test_ewma_vol_uses_only_past_returns():
    r = np.random.default_rng(9).normal(size=100) * 0.01
    s1 = evt.ewma_vol(r)
    r2 = r.copy()
    r2[60] = 0.5
    s2 = evt.ewma_vol(r2)
    assert np.allclose(s1[:61], s2[:61]) and not np.isclose(s1[61], s2[61])


def test_kupiec_known_values_and_size():
    assert evt.kupiec_pvalue(10, 1000, 0.01) == pytest.approx(1.0)
    assert evt.kupiec_pvalue(20, 1000, 0.01) < 0.01
    assert evt.kupiec_pvalue(0, 500, 0.01) < 0.05
    rng = np.random.default_rng(10)
    p = [evt.kupiec_pvalue(int(rng.binomial(1000, 0.01)), 1000, 0.01) for _ in range(2000)]
    assert np.mean(np.array(p) < 0.05) < 0.08


def test_rolling_forecasts_are_causal():
    r = evt.simulate_garch_t(900, seed=11)
    a = evt.rolling_forecasts(r, 500, 0.01)["Cond. EVT"]
    r2 = r.copy()
    r2[-2] = -0.3  # a shock on day T-2 cannot change forecasts made for days before T-1
    b = evt.rolling_forecasts(r2, 500, 0.01)["Cond. EVT"]
    assert np.allclose(a[:-1], b[:-1]) and not np.isclose(a[-1], b[-1])
