"""Tests for the Avellaneda-Stoikov market-making module."""

import numpy as np
import pytest

from avellaneda_stoikov import MarketParams, optimal_spread, quotes, reservation_price, simulate


def test_reservation_price_equals_mid_when_flat():
    assert reservation_price(100.0, 0.0, 0.7, 0.3, 2.0) == 100.0


def test_reservation_price_skews_against_inventory():
    long_r = reservation_price(100.0, 5, 1.0, 0.1, 2.0)
    short_r = reservation_price(100.0, -5, 1.0, 0.1, 2.0)
    assert long_r < 100.0 < short_r
    assert long_r == pytest.approx(100.0 - 5 * 0.1 * 4.0)


def test_spread_risk_neutral_limit():
    k = 1.5
    assert optimal_spread(1.0, 1e-8, 2.0, k) == pytest.approx(2.0 / k, rel=1e-5)
    assert optimal_spread(1.0, 0.0, 2.0, k) == pytest.approx(2.0 / k)


def test_spread_shrinks_to_terminal_value_and_increases_with_gamma():
    s_far = optimal_spread(1.0, 0.1, 2.0, 1.5)
    s_near = optimal_spread(0.0, 0.1, 2.0, 1.5)
    assert s_near < s_far
    assert s_near == pytest.approx((2 / 0.1) * np.log1p(0.1 / 1.5))
    assert optimal_spread(0.5, 0.5, 2.0, 1.5) > optimal_spread(0.5, 0.05, 2.0, 1.5)


def test_quotes_straddle_reservation_price():
    bid, ask = quotes(100.0, 3, 0.5, 0.2, 2.0, 1.5)
    r = reservation_price(100.0, 3, 0.5, 0.2, 2.0)
    assert (bid + ask) / 2 == pytest.approx(r)
    assert ask - bid == pytest.approx(optimal_spread(0.5, 0.2, 2.0, 1.5))


def test_simulation_is_reproducible():
    p = MarketParams()
    a = simulate("as", p, n_paths=200, n_steps=100, seed=3)
    b = simulate("as", p, n_paths=200, n_steps=100, seed=3)
    np.testing.assert_array_equal(a.wealth, b.wealth)


def test_wealth_accounting_identity_with_flat_price():
    # With sigma = 0 the mid never moves: wealth = realised spread capture >= 0.
    p = MarketParams(sigma=1e-12)
    res = simulate("symmetric", p, fixed_spread=1.0, n_paths=500, n_steps=200, seed=1)
    # each round trip earns the spread; leftover inventory marks at mid, earning half a spread.
    expected = 0.5 * res.n_fills * 1.0
    np.testing.assert_allclose(res.wealth, expected, atol=1e-6)


def test_inventory_penalty_reduces_inventory_risk():
    p = MarketParams()
    res_as = simulate("as", p, gamma=0.5, n_paths=3000, n_steps=400, seed=5)
    sym = simulate("symmetric", p, fixed_spread=res_as.avg_spread, n_paths=3000, n_steps=400,
                   seed=5)
    assert res_as.inventory.std() < 0.7 * sym.inventory.std()
    assert res_as.wealth.std() < sym.wealth.std()


def test_invalid_strategy_raises():
    with pytest.raises(ValueError):
        simulate("foo", MarketParams())
    with pytest.raises(ValueError):
        simulate("symmetric", MarketParams())
