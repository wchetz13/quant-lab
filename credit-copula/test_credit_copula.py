"""Tests for the one-factor copula credit model: closed forms, quadrature, MC, tranches."""

import numpy as np
import pytest
from scipy import integrate, stats

import credit_copula as cc

P, RHO = 0.03, 0.25
TRANCHES = [cc.Tranche(0, 0.03), cc.Tranche(0.03, 0.07), cc.Tranche(0.07, 0.10),
            cc.Tranche(0.10, 0.15), cc.Tranche(0.15, 0.30)]


def test_lhp_quantile_inverts_cdf():
    for q in (0.5, 0.9, 0.999):
        x = cc.lhp_quantile(q, P, RHO)
        assert float(cc.lhp_cdf(x, P, RHO)) == pytest.approx(q, abs=1e-10)


def test_lhp_mean_equals_pd():
    mean, _ = integrate.quad(lambda x: 1 - float(cc.lhp_cdf(x, P, RHO)), 0, 1, limit=400)
    assert mean == pytest.approx(P, rel=1e-4)


def test_lhp_zero_correlation_is_degenerate():
    assert float(cc.lhp_cdf(P - 1e-6, P, 0.0)) == 0.0
    assert float(cc.lhp_cdf(P + 1e-6, P, 0.0)) == 1.0


def test_credit_var_increases_with_correlation():
    q = [cc.lhp_quantile(0.999, P, r) for r in (0.05, 0.15, 0.30, 0.50)]
    assert all(a < b for a, b in zip(q, q[1:]))


def test_pmf_normalised_with_correct_mean_and_variance():
    n = 60
    pmf = cc.finite_pool_pmf(n, P, RHO)
    k = np.arange(n + 1)
    mean, var = cc.default_count_moments(n, P, RHO)
    assert pmf.sum() == pytest.approx(1.0, abs=1e-8)
    assert (pmf @ k) == pytest.approx(mean, rel=1e-6)
    assert (pmf @ k**2 - (pmf @ k) ** 2) == pytest.approx(var, rel=1e-4)


def test_pmf_zero_correlation_is_binomial():
    pmf = cc.finite_pool_pmf(40, P, 0.0, n_nodes=20)
    np.testing.assert_allclose(pmf, stats.binom.pmf(np.arange(41), 40, P), atol=1e-12)


def test_pmf_converges_to_lhp_cdf():
    n = 4000
    pmf = cc.finite_pool_pmf(n, P, RHO, n_nodes=300)
    cdf = np.cumsum(pmf)
    for x in (0.02, 0.05, 0.10):
        assert cdf[int(x * n)] == pytest.approx(float(cc.lhp_cdf(x, P, RHO)), abs=0.01)


def test_monte_carlo_matches_exact_pmf():
    n = 25
    sims = cc.simulate_default_fractions(n, 0.05, 0.3, 200_000, seed=3)
    emp = np.bincount(np.round(sims * n).astype(int), minlength=n + 1) / sims.size
    exact = cc.finite_pool_pmf(n, 0.05, 0.3)
    assert np.abs(emp - exact).max() < 3e-3


def test_t_copula_large_nu_approaches_gaussian():
    g = cc.simulate_lhp_losses(P, RHO, 300_000, "gaussian", seed=1)
    t = cc.simulate_lhp_losses(P, RHO, 300_000, "t", nu=2000, seed=2)
    assert np.quantile(t, 0.99) == pytest.approx(np.quantile(g, 0.99), rel=0.05)


def test_t_copula_has_fatter_loss_tail_at_same_pd():
    g = cc.simulate_lhp_losses(P, RHO, 300_000, "gaussian", seed=1)
    t = cc.simulate_lhp_losses(P, RHO, 300_000, "t", nu=4, seed=2)
    assert np.quantile(t, 0.999) > np.quantile(g, 0.999)
    assert t.mean() == pytest.approx(P, rel=0.05)  # marginal PD preserved


def test_tail_dependence_t_formula():
    assert cc.tail_dependence_t(0.0, 1e6) < 1e-6
    assert cc.tail_dependence_t(0.5, 4) > cc.tail_dependence_t(0.5, 10) > 0
    assert cc.tail_dependence_t(0.9, 4) > cc.tail_dependence_t(0.1, 4)


def test_capped_loss_matches_simulation():
    lgd = 0.6
    losses = cc.simulate_lhp_losses(P, RHO, 400_000, seed=5) * lgd
    ana = cc.lhp_expected_capped_loss(0.05, P, RHO, lgd)
    assert ana == pytest.approx(np.minimum(losses, 0.05).mean(), rel=5e-3)


def test_tranche_els_sum_to_portfolio_expected_loss():
    lgd = 0.6
    all_tr = TRANCHES + [cc.Tranche(0.30, lgd)]
    total = sum(cc.tranche_expected_loss_lhp(t, P, RHO, lgd) * t.width for t in all_tr)
    assert total == pytest.approx(lgd * P, rel=1e-4)


def test_tranche_el_ordering_and_correlation_direction():
    els = [cc.tranche_expected_loss_lhp(t, P, RHO, 0.6) for t in TRANCHES]
    assert all(a > b for a, b in zip(els, els[1:]))
    lo = [cc.tranche_expected_loss_lhp(t, P, 0.05, 0.6) for t in TRANCHES]
    hi = [cc.tranche_expected_loss_lhp(t, P, 0.60, 0.6) for t in TRANCHES]
    assert hi[0] < lo[0]  # equity prefers high correlation (lower EL)
    assert hi[-1] > lo[-1]  # senior is hurt by high correlation


def test_base_correlations_round_trip_flat_smile():
    lgd, rho = 0.6, 0.35
    els = [cc.tranche_expected_loss_lhp(t, P, rho, lgd) for t in TRANCHES]
    np.testing.assert_allclose(cc.base_correlations(els, TRANCHES, P, lgd), rho, atol=1e-6)


def test_base_correlations_unattainable_raises():
    with pytest.raises(ValueError):
        cc.base_correlations([0.99], [cc.Tranche(0, 0.03)], P, 0.6)


def test_input_validation():
    with pytest.raises(ValueError):
        cc.lhp_cdf(0.1, 0.0, 0.3)
    with pytest.raises(ValueError):
        cc.lhp_cdf(0.1, 0.1, 1.0)
    with pytest.raises(ValueError):
        cc.Tranche(0.1, 0.05)
