"""Tests: analytic limits, Monte Carlo cross-checks, parity and estimator recovery."""

import numpy as np
import pytest

from short_rate import CIR, Vasicek, fit_cir, fit_vasicek, mc_bond_price

V = Vasicek(0.5, 0.05, 0.02)
C = CIR(0.5, 0.05, 0.1)


@pytest.mark.parametrize("model", [V, C])
def test_bond_price_at_zero_maturity_is_one(model):
    assert model.bond_price(0.03, 1e-9) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("model", [V, C])
def test_bond_prices_are_decreasing_in_maturity_and_rate(model):
    taus = np.array([0.5, 1, 2, 5, 10, 30])
    assert np.all(np.diff(model.bond_price(0.03, taus)) < 0)
    assert model.bond_price(0.06, 5) < model.bond_price(0.02, 5)


def test_vasicek_zero_vol_limit_is_deterministic_discounting():
    m = Vasicek(0.5, 0.05, 1e-8)
    r0, tau = 0.03, 4.0
    integral = 0.05 * tau + (r0 - 0.05) * (1 - np.exp(-0.5 * tau)) / 0.5
    assert m.bond_price(r0, tau) == pytest.approx(np.exp(-integral), rel=1e-6)


def test_cir_zero_vol_limit_is_deterministic_discounting():
    m = CIR(0.5, 0.05, 1e-4)
    r0, tau = 0.03, 4.0
    integral = 0.05 * tau + (r0 - 0.05) * (1 - np.exp(-0.5 * tau)) / 0.5
    assert m.bond_price(r0, tau) == pytest.approx(np.exp(-integral), rel=1e-6)


@pytest.mark.parametrize("model", [V, C])
def test_long_yield_converges_to_a_constant(model):
    y = model.yield_(0.03, np.array([50.0, 100.0, 200.0]))
    assert abs(y[2] - y[1]) < abs(y[1] - y[0])
    assert abs(y[2] - y[1]) < 2e-3


@pytest.mark.parametrize("model", [V, C])
def test_monte_carlo_bond_price_matches_closed_form(model):
    paths = model.simulate(0.03, 5.0, 250, 40000, seed=3)
    price, se = mc_bond_price(paths, 5.0)
    assert abs(price - model.bond_price(0.03, 5.0)) < 4 * se + 1e-4


def test_vasicek_simulation_moments():
    paths = V.simulate(0.02, 3.0, 36, 100000, seed=5)
    mean = 0.05 + (0.02 - 0.05) * np.exp(-0.5 * 3)
    var = 0.02**2 * (1 - np.exp(-2 * 0.5 * 3)) / (2 * 0.5)
    assert paths[:, -1].mean() == pytest.approx(mean, abs=1e-4)
    assert paths[:, -1].var() == pytest.approx(var, rel=0.02)


def test_cir_exact_simulation_moments_and_positivity():
    m = CIR(0.5, 0.05, 0.1)
    paths = m.simulate(0.02, 3.0, 12, 100000, seed=6)
    e = np.exp(-1.5)
    mean = 0.05 + (0.02 - 0.05) * e
    var = 0.02 * 0.01 / 0.5 * (e - e**2) + 0.05 * 0.01 / (2 * 0.5) * (1 - e) ** 2
    assert paths.min() >= 0
    assert paths[:, -1].mean() == pytest.approx(mean, abs=1e-4)
    assert paths[:, -1].var() == pytest.approx(var, rel=0.03)


@pytest.mark.parametrize("model", [V, C])
def test_bond_option_put_call_parity(model):
    T, S, K = 1.0, 5.0, 0.85
    call = model.bond_option(0.03, T, S, K, "call")
    put = model.bond_option(0.03, T, S, K, "put")
    assert call - put == pytest.approx(model.bond_price(0.03, S) - K * model.bond_price(0.03, T), abs=1e-12)


@pytest.mark.parametrize("model", [V, C])
def test_bond_option_limits(model):
    p_s, p_t = model.bond_price(0.03, 5), model.bond_price(0.03, 1)
    assert model.bond_option(0.03, 1, 5, 1e-6) == pytest.approx(p_s, rel=1e-4)
    assert model.bond_option(0.03, 1, 5, 100.0) == pytest.approx(0.0, abs=1e-12)
    assert model.bond_option(0.03, 1, 5, 0.5 * p_s / p_t) >= max(p_s - 0.5 * p_s, 0.0) - 1e-12


@pytest.mark.parametrize("model", [V, C])
def test_bond_option_matches_monte_carlo(model):
    T, S, K = 1.0, 3.0, 0.90
    n_steps, n_paths = 200, 60000
    paths = model.simulate(0.03, T, n_steps, n_paths, seed=8)
    disc = np.exp(-(T / n_steps) * (paths.sum(axis=1) - 0.5 * (paths[:, 0] + paths[:, -1])))
    payoff = disc * np.maximum(model.bond_price(paths[:, -1], S - T) - K, 0.0)
    se = payoff.std(ddof=1) / np.sqrt(n_paths)
    assert abs(payoff.mean() - model.bond_option(0.03, T, S, K)) < 4 * se


def test_euler_full_truncation_converges_to_exact_for_cir():
    exact, _ = mc_bond_price(C.simulate(0.03, 5.0, 100, 60000, seed=2), 5.0)
    fine, _ = mc_bond_price(C.simulate(0.03, 5.0, 1000, 60000, seed=2, scheme="euler"), 5.0)
    assert fine == pytest.approx(exact, abs=1.5e-3)


def test_feller_ratio_and_validation():
    assert CIR(0.5, 0.05, 0.1).feller == pytest.approx(5.0)
    assert CIR(0.5, 0.01, 0.3).feller < 1
    with pytest.raises(ValueError):
        CIR(-1, 0.05, 0.1)
    with pytest.raises(ValueError):
        V.bond_option(0.03, 5, 1, 0.9)


def test_fit_vasicek_recovers_parameters():
    dt = 1 / 12
    path = Vasicek(0.8, 0.04, 0.015).simulate(0.04, 4000 * dt, 4000, 1, seed=10)[0]
    est = fit_vasicek(path, dt)
    assert est.theta == pytest.approx(0.04, abs=0.004)
    assert est.sigma == pytest.approx(0.015, rel=0.03)
    assert est.kappa == pytest.approx(0.8, rel=0.25)


def test_fit_vasicek_rejects_explosive_series():
    t = np.arange(200)
    walk = 0.01 * 1.02**t + 1e-4 * np.random.default_rng(0).standard_normal(200)
    with pytest.raises(ValueError):
        fit_vasicek(walk, 1 / 12)


def test_fit_cir_recovers_parameters():
    dt = 1 / 12
    path = CIR(0.8, 0.04, 0.08).simulate(0.04, 3000 * dt, 3000, 1, seed=11)[0]
    est = fit_cir(path, dt)
    assert est.theta == pytest.approx(0.04, abs=0.005)
    assert est.sigma == pytest.approx(0.08, rel=0.08)
    assert est.kappa == pytest.approx(0.8, rel=0.35)
