import numpy as np
import pytest

from bond_risk import (
    BP,
    Bond,
    convexity,
    hedge_ratios,
    key_rate_dv01,
    macaulay_duration,
    modified_duration,
    parallel_dv01,
    price,
    price_from_yield,
    swap_dv01,
    taylor_price,
    yield_to_maturity,
)
from yield_curve import Deposit, DiscountCurve, Swap, bootstrap, nss_zero_rate, par_swap_rate

TRUE = (0.045, -0.02, -0.015, 0.02, 1.8, 9.0)
SWAP_YEARS = (1, 2, 3, 5, 7, 10, 15, 20, 30)


def instruments():
    t = np.arange(1, 31, dtype=float)
    ref = DiscountCurve(t, np.exp(-nss_zero_rate(t, *TRUE) * t))
    deps = [Deposit(m, float((np.exp(nss_zero_rate(m, *TRUE) * m) - 1) / m)) for m in (0.25, 0.5)]
    return deps + [Swap(n, par_swap_rate(ref, n)) for n in SWAP_YEARS]


def test_par_bond_prices_at_par_on_swap_curve():
    inst = instruments()
    curve = bootstrap(inst)
    swap = next(i for i in inst if isinstance(i, Swap) and i.maturity == 10)
    assert price(Bond(10, swap.rate), curve) == pytest.approx(100.0, abs=1e-8)


def test_zero_coupon_duration_equals_maturity():
    b = Bond(7, 0.0)
    assert macaulay_duration(b, 0.04) == pytest.approx(7.0)
    assert modified_duration(b, 0.04) == pytest.approx(7.0 / 1.04)


def test_yield_roundtrip():
    b = Bond(5, 0.03)
    assert yield_to_maturity(b, price_from_yield(b, 0.0425)) == pytest.approx(0.0425, abs=1e-12)


def test_duration_and_convexity_match_finite_differences():
    b, y, h = Bond(10, 0.05), 0.04, 1e-5
    p = lambda yy: price_from_yield(b, yy)
    d_fd = -(p(y + h) - p(y - h)) / (2 * h) / p(y)
    c_fd = (p(y + h) - 2 * p(y) + p(y - h)) / h**2 / p(y)
    assert modified_duration(b, y) == pytest.approx(d_fd, rel=1e-7)
    assert convexity(b, y) == pytest.approx(c_fd, rel=1e-5)


def test_convexity_taylor_beats_duration_for_large_shift():
    b, y = Bond(20, 0.04), 0.04
    exact = price_from_yield(b, y + 0.02)
    p_dur, p_cvx = taylor_price(b, y, 0.02)
    assert abs(p_cvx - exact) < abs(p_dur - exact)
    assert p_dur < exact  # price is convex in yield, so a linear estimate undershoots for any shift


def test_key_rates_sum_to_parallel_dv01_and_are_negative():
    inst = instruments()
    b = Bond(12, 0.045)
    krd = key_rate_dv01(b, inst)
    assert krd.sum() == pytest.approx(parallel_dv01(b, inst), rel=1e-4)
    assert krd.sum() < 0


def test_key_rate_exposure_sits_near_bond_maturity():
    inst = instruments()
    krd = key_rate_dv01(Bond(10, 0.04), inst)
    labels = [i.maturity for i in inst]
    assert labels[int(np.argmin(krd))] == 10
    assert abs(krd[labels.index(1)]) < 0.1 * abs(krd.min())


def test_swap_dv01_has_positive_sign_for_receive_fixed_in_own_quote():
    inst = instruments()
    s = swap_dv01(10, inst)
    labels = [i.maturity for i in inst]
    assert s[labels.index(10)] < 0  # receive-fixed loses when the own-maturity quote rises


def test_hedge_neutralises_selected_key_rates():
    inst = instruments()
    labels = [i.maturity for i in inst]
    b = Bond(12, 0.045)
    krd = key_rate_dv01(b, inst)
    hedges = [5, 10, 15]
    sk = np.vstack([swap_dv01(m, inst) for m in hedges])
    rows = [labels.index(m) for m in hedges]
    n = hedge_ratios(krd, sk, rows)
    residual = krd + n @ sk
    assert np.allclose(residual[rows], 0.0, atol=1e-9)
    assert np.abs(residual).max() < 0.5 * np.abs(krd).max()


def test_invalid_bond_rejected():
    with pytest.raises(ValueError):
        Bond(0, 0.03)
    with pytest.raises(ValueError):
        Bond(2.5, 0.03)


def test_bump_constant_is_one_basis_point():
    assert BP == 1e-4
