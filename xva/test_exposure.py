"""Tests: exact simulation vs. curve, swaption/EE vs. Jamshidian, netting, collateral, CVA limits."""

import numpy as np
import pytest

from exposure import (
    Swap, analytic_dee, collateralised_exposure, cva, exposure_profile, par_rate, swap_values,
)
from hull_white import HullWhite

M = HullWhite(a=0.1, sigma=0.01, r0=0.03)
TIMES = np.arange(0, 5 + 1e-9, 1 / 12)


@pytest.fixture(scope="module")
def sim():
    return M.simulate(40000, TIMES, seed=3)


def test_discount_factor_reprices_curve(sim):
    _, df = sim
    se = df.std(axis=0) / np.sqrt(df.shape[0])
    err = np.abs(df.mean(axis=0) - M.p0(TIMES))
    assert np.all(err[1:] < 4 * se[1:] + 1e-12)


def test_future_bond_is_martingale_under_numeraire(sim):
    x, df = sim
    j = 24
    val = df[:, j] * M.bond(TIMES[j], 5.0, x[:, j])
    assert abs(val.mean() - M.p0(5.0)) < 4 * val.std() / np.sqrt(len(val))


def test_state_variance_matches_theory(sim):
    x, _ = sim
    j = 36
    var = M.sigma**2 * (1 - np.exp(-2 * M.a * TIMES[j])) / (2 * M.a)
    assert x[:, j].var() == pytest.approx(var, rel=0.03)


def test_swaption_put_call_parity():
    pay = np.arange(1, 17) / 4 + 1.0
    k = 0.035
    fwd = M.p0(1.0) - M.p0(pay[-1]) - k * 0.25 * M.p0(pay).sum()
    assert M.swaption(1.0, pay, k, True) - M.swaption(1.0, pay, k, False) == pytest.approx(fwd, abs=1e-10)


def test_par_swap_has_zero_value_at_t0(sim):
    x, _ = sim
    sw = Swap(par_rate(M, 5.0), 5.0)
    v = swap_values(M, sw, TIMES, x)
    assert np.abs(v[:, 0]).max() < 1e-12


def test_swap_value_mean_is_forward_value(sim):
    """E[D V] must equal the time-0 value of the swap: zero at the par rate."""
    x, df = sim
    sw = Swap(par_rate(M, 5.0), 5.0)
    v = swap_values(M, sw, TIMES, x)
    # payments are excluded once made, so check a date just after a payment against a fresh curve value
    j = 12  # t = 1y, a reset date
    val = df[:, j] * v[:, j]
    pay = sw.pay_times
    rem = pay[pay > 1.0 + 1e-9]
    expected = M.p0(1.0) - M.p0(pay[-1]) - sw.rate * sw.tau * M.p0(rem).sum()
    assert val.mean() == pytest.approx(expected, abs=4 * val.std() / np.sqrt(len(val)))


@pytest.mark.parametrize("payer", [True, False])
def test_mc_ee_matches_jamshidian(sim, payer):
    x, df = sim
    sw = Swap(0.035, 5.0, payer=payer)  # off-market so both sides have option value
    v = swap_values(M, sw, TIMES, x)
    dee = exposure_profile(v, df)["dee"]
    ref = analytic_dee(M, sw, TIMES)
    idx = [j for j in range(1, len(TIMES)) if np.isfinite(ref[j]) and j % 3 == 0]
    for j in idx:
        se = (df[:, j] * np.maximum(v[:, j], 0)).std() / np.sqrt(df.shape[0])
        assert abs(dee[j] - ref[j]) < 4 * se + 1e-6, (TIMES[j], dee[j], ref[j])


def test_netting_never_increases_exposure(sim):
    x, df = sim
    s1, s2 = Swap(0.03, 5.0, payer=True), Swap(0.025, 3.0, payer=False)
    v1, v2 = swap_values(M, s1, TIMES, x), swap_values(M, s2, TIMES, x)
    net = exposure_profile(v1 + v2, df)["dee"]
    gross = exposure_profile(v1, df)["dee"] + exposure_profile(v2, df)["dee"]
    assert np.all(net <= gross + 1e-12)
    assert net.sum() < gross.sum()


def test_collateral_reduces_exposure_and_threshold_orders_it(sim):
    """Time-averaged EE falls with collateral and rises with the threshold.

    Not asserted date by date: with a lagged call, a payment date or a sign flip within the MPOR can
    leave more exposure than the uncollateralised case (over-posted collateral), which is real.
    """
    x, _ = sim
    v = swap_values(M, Swap(0.03, 5.0), TIMES, x)
    unc = np.maximum(v, 0).mean()
    e0 = collateralised_exposure(v, 0.0, 1).mean()
    e1 = collateralised_exposure(v, 0.005, 1).mean()
    e2 = collateralised_exposure(v, 0.02, 1).mean()
    assert e0 < e1 < e2 < unc


def test_longer_mpor_leaves_more_exposure(sim):
    x, _ = sim
    v = swap_values(M, Swap(0.03, 5.0), TIMES, x)
    e = [collateralised_exposure(v, 0.0, k).mean() for k in (1, 2, 4)]
    assert e[0] < e[1] < e[2]


def test_infinite_threshold_means_no_collateral(sim):
    x, _ = sim
    v = swap_values(M, Swap(0.03, 5.0), TIMES, x)
    assert np.allclose(collateralised_exposure(v, 1e9, 1), np.maximum(v, 0))


def test_cva_limits():
    t = np.linspace(0, 5, 21)
    dee = np.full_like(t, 0.01)
    assert cva(dee, t, 0.0) == 0.0
    assert cva(dee, t, 0.02, recovery=1.0) == 0.0
    # constant exposure: CVA = (1-R) * EE * (1 - exp(-lambda T))
    assert cva(dee, t, 0.02, 0.4) == pytest.approx(0.6 * 0.01 * (1 - np.exp(-0.1)), rel=1e-12)


def test_off_grid_reset_rejected():
    x = np.zeros((2, 5))
    with pytest.raises(ValueError):
        swap_values(M, Swap(0.03, 1.0, freq=4), np.arange(5) * 0.3, x)
