"""Tests for the Almgren-Chriss execution module."""

from __future__ import annotations

import numpy as np
import pytest

import execution as ex


@pytest.fixture
def m() -> ex.Market:
    return ex.Market()


@pytest.fixture
def small() -> ex.Market:
    return ex.Market(shares=1e5, horizon=2.0, n_steps=10, sigma=0.8, gamma=1e-6, eta=1e-5, eps=0.02)


def test_boundary_conditions_and_monotone(m: ex.Market) -> None:
    x = ex.optimal_holdings(m, 1e-5)
    assert x[0] == pytest.approx(m.shares) and abs(x[-1]) < 1e-6
    assert np.all(np.diff(x) < 0)
    assert ex.trades(x).sum() == pytest.approx(m.shares)


def test_zero_risk_aversion_is_twap(m: ex.Market) -> None:
    np.testing.assert_allclose(ex.optimal_holdings(m, 0.0), ex.twap_holdings(m))
    assert ex.half_life(m, 0.0) == float("inf")


def test_more_risk_aversion_front_loads(m: ex.Market) -> None:
    first = [ex.trades(ex.optimal_holdings(m, lam))[0] for lam in (1e-7, 1e-6, 1e-5, 1e-4)]
    assert all(a < b for a, b in zip(first, first[1:]))


def test_closed_form_matches_numeric_minimiser(small: ex.Market) -> None:
    lam = 5e-6
    x_cf = ex.optimal_holdings(small, lam)
    x_num = ex.solve_numeric(small, lam)
    assert np.max(np.abs(x_cf - x_num)) / small.shares < 1e-3
    assert ex.objective(small, x_num, lam) >= ex.objective(small, x_cf, lam) - 1e-6 * abs(
        ex.objective(small, x_cf, lam)
    )


def test_closed_form_beats_random_perturbations(small: ex.Market) -> None:
    lam = 5e-6
    x = ex.optimal_holdings(small, lam)
    base = ex.objective(small, x, lam)
    rng = np.random.default_rng(1)
    for _ in range(50):
        y = x.copy()
        y[1:-1] += rng.normal(scale=0.02 * small.shares, size=len(y) - 2)
        assert ex.objective(small, y, lam) > base


def test_twap_minimises_expected_cost(small: ex.Market) -> None:
    twap = ex.twap_holdings(small)
    for lam in (1e-6, 1e-5):
        assert ex.expected_cost(small, twap) < ex.expected_cost(small, ex.optimal_holdings(small, lam))
        assert ex.cost_variance(small, twap) > ex.cost_variance(small, ex.optimal_holdings(small, lam))


def test_frontier_is_convex_and_monotone(m: ex.Market) -> None:
    f = ex.frontier(m, np.logspace(-8, -4, 40))
    e, sd = f[:, 1], f[:, 2]
    assert np.all(np.diff(e) > 0) and np.all(np.diff(sd) < 0)
    e, sd = e[::-1], sd[::-1]  # ascending risk
    slope = np.diff(e) / np.diff(sd)  # E(sd) is convex: slope increases with risk
    assert np.all(np.diff(slope) > 0)


def test_single_interval_dumps_everything() -> None:
    mk = ex.Market(n_steps=1)
    x = ex.optimal_holdings(mk, 1e-6)
    np.testing.assert_allclose(x, [mk.shares, 0.0], atol=1e-6)


def test_monte_carlo_matches_formulas(small: ex.Market) -> None:
    for x in (ex.twap_holdings(small), ex.optimal_holdings(small, 1e-5)):
        s = ex.simulate_shortfall(small, x, n_paths=200_000, seed=7)
        se = s.std() / np.sqrt(len(s))
        assert abs(s.mean() - ex.expected_cost(small, x)) < 4 * se
        assert s.var() == pytest.approx(ex.cost_variance(small, x), rel=0.02)


def test_power_law_impact_changes_schedule_shape(small: ex.Market) -> None:
    # a temporary cost less convex than linear (power < 1 in the exponent 1+p) makes big slices cheap
    x_lin = ex.solve_numeric(small, 5e-6, temp_power=1.0)
    x_sq = ex.solve_numeric(small, 5e-6, temp_power=0.5)
    assert np.all(np.diff(x_sq) <= 1e-6)
    assert ex.trades(x_sq)[0] > ex.trades(x_lin)[0]
    x_hi = ex.solve_numeric(small, 5e-6, temp_power=2.0)  # more convex: smoother than linear
    assert ex.trades(x_hi)[0] < ex.trades(x_lin)[0]


def test_validation() -> None:
    with pytest.raises(ValueError):
        ex.Market(eta=1e-9, gamma=1e-3)
    with pytest.raises(ValueError):
        ex.kappa(ex.Market(), -1.0)
    with pytest.raises(ValueError):
        ex.solve_numeric(ex.Market(n_steps=5), 1e-6, temp_power=0)
