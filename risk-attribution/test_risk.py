"""Tests: additivity, closed-form limits, finite-difference marginals, tail heaviness."""
import numpy as np
import pytest

from risk import (
    cornish_fisher_var,
    diversification_ratio,
    gaussian_attribution,
    historical_es_attribution,
    historical_var_attribution,
    simulate_student_t,
    volatility_attribution,
)

VOL = np.array([0.010, 0.015, 0.008, 0.020])
CORR = np.array(
    [[1, 0.5, 0.2, 0.3], [0.5, 1, 0.1, 0.6], [0.2, 0.1, 1, 0.0], [0.3, 0.6, 0.0, 1]]
)
COV = np.outer(VOL, VOL) * CORR
MU = np.array([0.0004, 0.0005, 0.0002, 0.0006])
W = np.array([0.4, 0.2, 0.3, 0.1])


def test_volatility_components_sum_to_total():
    a = volatility_attribution(W, COV)
    assert a.component.sum() == pytest.approx(a.total, rel=1e-12)
    assert a.total == pytest.approx(np.sqrt(W @ COV @ W))


def test_single_asset_takes_all_risk():
    a = volatility_attribution(np.array([1.0, 0, 0, 0]), COV)
    assert a.share[0] == pytest.approx(1.0)


@pytest.mark.parametrize("kind", ["var", "es"])
def test_gaussian_components_match_finite_difference_euler(kind):
    a = gaussian_attribution(W, MU, COV, 0.01, kind)
    eps = 1e-7
    for i in range(4):
        up, dn = W.copy(), W.copy()
        up[i] += eps
        dn[i] -= eps
        grad = (gaussian_attribution(up, MU, COV, 0.01, kind).total
                - gaussian_attribution(dn, MU, COV, 0.01, kind).total) / (2 * eps)
        assert W[i] * grad == pytest.approx(a.component[i], rel=1e-5)
    assert a.component.sum() == pytest.approx(a.total)


def test_gaussian_es_exceeds_var():
    assert gaussian_attribution(W, MU, COV, 0.01, "es").total > gaussian_attribution(W, MU, COV, 0.01, "var").total


def test_gaussian_attribution_rejects_bad_kind():
    with pytest.raises(ValueError):
        gaussian_attribution(W, MU, COV, 0.01, "cvar")


def test_historical_es_is_exactly_additive():
    r = simulate_student_t(MU, COV, 5, 50_000, seed=1)
    a = historical_es_attribution(W, r, 0.025)
    assert a.component.sum() == pytest.approx(a.total, rel=1e-12)


def test_historical_var_is_additive_and_close_to_quantile():
    r = simulate_student_t(MU, COV, 5, 200_000, seed=2)
    a = historical_var_attribution(W, r, 0.01)
    assert a.component.sum() == pytest.approx(a.total, rel=1e-12)
    assert a.total == pytest.approx(np.quantile(-r @ W, 0.99), rel=0.03)


def test_gaussian_data_reproduces_closed_form_es():
    rng = np.random.default_rng(3)
    r = rng.multivariate_normal(MU, COV, size=400_000)
    emp = historical_es_attribution(W, r, 0.05)
    cf = gaussian_attribution(W, MU, COV, 0.05, "es")
    assert emp.total == pytest.approx(cf.total, rel=0.02)
    np.testing.assert_allclose(emp.share, cf.share, atol=0.02)


def test_student_t_has_requested_moments_and_fat_tails():
    r = simulate_student_t(MU, COV, 6, 400_000, seed=4)
    np.testing.assert_allclose(r.mean(axis=0), MU, atol=1e-4)
    np.testing.assert_allclose(np.cov(r.T), COV, rtol=0.15, atol=2e-6)
    g = gaussian_attribution(W, MU, COV, 0.005, "es").total
    assert historical_es_attribution(W, r, 0.005).total > g  # Gaussian understates t tails


def test_cornish_fisher_close_to_gaussian_for_normal_data():
    rng = np.random.default_rng(5)
    r = rng.multivariate_normal(MU, COV, size=300_000)
    assert cornish_fisher_var(W, r, 0.01) == pytest.approx(
        gaussian_attribution(W, MU, COV, 0.01, "var").total, rel=0.03)


def test_diversification_ratio_bounds():
    assert diversification_ratio(W, COV) > 1
    assert diversification_ratio(np.array([1.0, 0, 0, 0]), COV) == pytest.approx(1.0)
