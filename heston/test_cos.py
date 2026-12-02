import numpy as np
import pytest

import cos
from heston import HestonParams, bs_call, call_price, characteristic_function

S, R, Q = 100.0, 0.03, 0.01
SKEWED = HestonParams(v0=0.04, kappa=1.5, theta=0.06, xi=0.6, rho=-0.7)
STRIKES = np.array([60.0, 80.0, 100.0, 120.0, 150.0])


@pytest.mark.parametrize("T", [0.1, 1.0, 10.0])
def test_matches_gil_pelaez(T):
    ref = np.array([call_price(S, K, T, R, Q, SKEWED) for K in STRIKES])
    assert np.allclose(cos.call_price(S, STRIKES, T, R, Q, SKEWED), ref, atol=1e-6)


def test_error_falls_with_more_terms_until_truncation_floor():
    ref = np.array([call_price(S, K, 1.0, R, Q, SKEWED) for K in STRIKES])
    errs = [np.abs(cos.call_price(S, STRIKES, 1.0, R, Q, SKEWED, N=N) - ref).max() for N in (32, 64, 128, 256)]
    assert all(e2 < e1 / 5 for e1, e2 in zip(errs, errs[1:]))


def test_wider_interval_removes_truncation_floor():
    ref = np.array([call_price(S, K, 1.0, R, Q, SKEWED) for K in STRIKES])
    narrow = np.abs(cos.call_price(S, STRIKES, 1.0, R, Q, SKEWED, N=2048, L=8.0) - ref).max()
    wide = np.abs(cos.call_price(S, STRIKES, 1.0, R, Q, SKEWED, N=2048, L=16.0) - ref).max()
    assert narrow > 1e-4 and wide < 1e-6


def test_cumulants_match_closed_form_mean():
    T = 2.0
    c1, c2 = cos.cumulants(T, R, Q, SKEWED)
    k, th, v0 = SKEWED.kappa, SKEWED.theta, SKEWED.v0
    integrated = th * T + (v0 - th) * (1 - np.exp(-k * T)) / k
    assert c1 == pytest.approx((R - Q) * T - 0.5 * integrated, abs=1e-6)
    assert c2 > 0


def test_black_scholes_limit():
    p = HestonParams(v0=0.04, kappa=2.0, theta=0.04, xi=1e-4, rho=0.0)
    expected = [bs_call(S, K, 1.0, R, Q, 0.2) for K in STRIKES]
    assert np.allclose(cos.call_price(S, STRIKES, 1.0, R, Q, p), expected, atol=1e-6)


def test_put_call_parity_and_positivity():
    calls = cos.call_price(S, STRIKES, 1.0, R, Q, SKEWED)
    puts = cos.put_price(S, STRIKES, 1.0, R, Q, SKEWED)
    assert np.allclose(calls - puts, S * np.exp(-Q) - STRIKES * np.exp(-R))
    assert (calls > 0).all() and (puts > 0).all()


def test_scalar_strike_and_order_invariance():
    one = cos.call_price(S, 100.0, 1.0, R, Q, SKEWED)
    assert one.shape == (1,)
    shuffled = STRIKES[::-1]
    assert np.allclose(cos.call_price(S, shuffled, 1.0, R, Q, SKEWED)[::-1], cos.call_price(S, STRIKES, 1.0, R, Q, SKEWED))
    assert characteristic_function(0.0, 1.0, 1.0, R, Q, SKEWED) == pytest.approx(1.0)
