import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "heston"))
import cos  # noqa: E402
from heston import HestonParams  # noqa: E402

from varswap import (  # noqa: E402
    MertonJumps,
    bs_otm_price,
    cboe_fair_variance,
    forward,
    heston_fair_variance,
    realised_variance,
    replicate_fair_variance,
    strike_grid,
    variance_swap_pnl,
)

S, T, R, Q = 100.0, 0.5, 0.03, 0.01
F = forward(S, R, Q, T)


def test_flat_vol_recovers_sigma_squared():
    K = np.linspace(5.0, 600.0, 6000)
    est = replicate_fair_variance(K, bs_otm_price(F, K, T, R, 0.25), F, T, R)
    assert est == pytest.approx(0.25**2, rel=1e-4)


def test_cboe_estimator_matches_continuous_with_forward_correction():
    K = np.arange(20.0, 400.0, 0.5)
    est = cboe_fair_variance(K, bs_otm_price(F, K, T, R, 0.2), F, T, R)
    assert est == pytest.approx(0.2**2, abs=2e-5)


def test_coarse_grid_biases_estimator_down_and_truncation_too():
    sigma = 0.3
    fine = np.arange(10.0, 500.0, 0.25)
    coarse = np.arange(10.0, 500.0, 10.0)
    narrow = strike_grid(F, T, sigma, 1.0, 0.25)
    est = lambda K: replicate_fair_variance(K, bs_otm_price(F, K, T, R, sigma), F, T, R)  # noqa: E731
    assert abs(est(fine) - sigma**2) < abs(est(coarse) - sigma**2)
    assert est(narrow) < est(fine) - 0.01  # a one-sigma strip misses a large share of the wings


def test_heston_replication_matches_analytic_fair_variance():
    p = HestonParams(v0=0.04, kappa=1.5, theta=0.06, xi=0.6, rho=-0.7)
    K = np.linspace(8.0, 700.0, 4000)
    puts = cos.put_price(S, K, T, R, Q, p, N=1024, L=20.0)
    calls = cos.call_price(S, K, T, R, Q, p, N=1024, L=20.0)
    otm = np.maximum(np.where(K < F, puts, calls), 0.0)
    est = replicate_fair_variance(K, otm, F, T, R)
    assert est == pytest.approx(heston_fair_variance(0.04, 1.5, 0.06, T), rel=2e-3)


def test_heston_fair_variance_limits():
    assert heston_fair_variance(0.04, 2.0, 0.09, 1e-8) == pytest.approx(0.04)
    assert heston_fair_variance(0.04, 2.0, 0.09, 1e4) == pytest.approx(0.09, abs=1e-4)
    assert heston_fair_variance(0.05, 1.0, 0.05, 3.0) == pytest.approx(0.05)


def test_merton_log_contract_matches_monte_carlo():
    m = MertonJumps(sigma=0.15, lam=1.5, mu_j=-0.08, delta=0.1)
    ret = m.simulate_log_returns(T=1.0, n_steps=252, n_paths=60_000, seed=7)
    log_contract = -2.0 * ret.sum(axis=1)  # r = q = 0, so F = S and T = 1
    se = log_contract.std(ddof=1) / np.sqrt(len(log_contract))
    assert abs(log_contract.mean() - m.replicated_variance) < 4 * se
    rv = (ret**2).sum(axis=1)
    assert abs(rv.mean() - m.realised_variance) < 4 * rv.std(ddof=1) / np.sqrt(len(rv))


def test_jump_gap_sign_and_no_jump_limit():
    assert MertonJumps(0.2, 0.0, -0.1, 0.1).realised_variance == pytest.approx(0.04)
    assert MertonJumps(0.2, 0.0, -0.1, 0.1).replicated_variance == pytest.approx(0.04)
    # The gap is lam E[2(e^J - 1 - J) - J^2] ~ lam E[J^3] / 3: negative for crash-like jumps.
    crash, rally = MertonJumps(0.15, 1.0, -0.1, 0.05), MertonJumps(0.15, 1.0, 0.1, 0.05)
    assert crash.replicated_variance < crash.realised_variance
    assert rally.replicated_variance > rally.realised_variance


def test_realised_variance_of_constant_growth_is_exact():
    prices = 100 * np.exp(0.01 * np.arange(11))
    assert realised_variance(prices, periods_per_year=252) == pytest.approx(252 * 0.01**2)


def test_variance_swap_pnl_is_vega_notional_at_vol_one_point_move():
    # Realised 21^2 vs strike 20^2 (vol points), vega notional 100k: ~ 100k * 1.0 / 1 * (approx).
    pnl = variance_swap_pnl(0.21**2, 0.20**2, 100_000.0)
    assert pnl == pytest.approx(100_000 * (0.21**2 - 0.2**2) / (2 * 0.2))
    assert variance_swap_pnl(0.04, 0.04, 1e5) == 0.0


@pytest.mark.parametrize("bad", [([1.0], [1.0]), ([3.0, 2.0, 4.0], [1.0, 1.0, 1.0]), ([1.0, 2.0], [1.0])])
def test_input_validation(bad):
    with pytest.raises(ValueError):
        replicate_fair_variance(bad[0], bad[1], 100.0, 1.0, 0.0)
