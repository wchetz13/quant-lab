"""Tests: analytic identities, unbiasedness on simulated GBM, noise and jump robustness."""
import numpy as np
import pytest

import realized_vol as rv


def test_close_to_close_and_parkinson_known_values():
    o, h, l, c = np.array([0.0]), np.array([0.03]), np.array([-0.01]), np.array([0.02])
    assert rv.close_to_close(o, c)[0] == pytest.approx(0.02**2)
    assert rv.parkinson(h, l)[0] == pytest.approx(0.04**2 / (4 * np.log(2)))


def test_estimators_agree_on_flat_bar():
    z = np.zeros(3)
    for est in (rv.parkinson(z, z), rv.garman_klass(z, z, z, z), rv.rogers_satchell(z, z, z, z)):
        assert np.all(est == 0)


def test_rogers_satchell_nonnegative():
    paths = rv.simulate_intraday_paths(500, 100, 0.02, seed=1)
    o, h, l, c = rv.ohlc_from_paths(paths)
    assert np.all(rv.rogers_satchell(o, h, l, c) >= -1e-15)  # H>=O,C>=L pointwise product terms >= 0


@pytest.mark.parametrize("name", ["cc", "park", "gk", "rs"])
def test_range_estimators_unbiased_driftless(name):
    sigma = 0.02
    paths = rv.simulate_intraday_paths(20000, 2000, sigma, seed=2)
    o, h, l, c = rv.ohlc_from_paths(paths)
    est = {"cc": rv.close_to_close(o, c), "park": rv.parkinson(h, l),
           "gk": rv.garman_klass(o, h, l, c), "rs": rv.rogers_satchell(o, h, l, c)}[name]
    se = est.std(ddof=1) / np.sqrt(len(est))
    # discrete monitoring biases range estimators down slightly (~ 0.5826 sigma sqrt(dt) on the range)
    tol = 4 * se + (0.0 if name == "cc" else 0.03 * sigma**2)
    assert abs(est.mean() - sigma**2) < tol


def test_range_estimators_beat_close_to_close_efficiency():
    sigma = 0.02
    paths = rv.simulate_intraday_paths(20000, 1000, sigma, seed=3)
    o, h, l, c = rv.ohlc_from_paths(paths)
    v_cc = rv.close_to_close(o, c).var()
    assert v_cc / rv.parkinson(h, l).var() > 4.0   # theory 5.2
    assert v_cc / rv.garman_klass(o, h, l, c).var() > 5.5  # theory 7.4
    assert v_cc / rv.rogers_satchell(o, h, l, c).var() > 6.0  # theory ~8


def test_rogers_satchell_robust_to_drift_parkinson_not():
    sigma, mu = 0.01, 0.02  # drift of 2 daily sigmas exposes the effect
    paths = rv.simulate_intraday_paths(10000, 3000, sigma, mu=mu, seed=4)
    o, h, l, c = rv.ohlc_from_paths(paths)
    err_rs = abs(rv.rogers_satchell(o, h, l, c).mean() / sigma**2 - 1)
    err_pk = abs(rv.parkinson(h, l).mean() / sigma**2 - 1)
    assert err_rs < 0.10 and err_pk > 1.0  # RS keeps a few % discrete-monitoring bias


def test_yang_zhang_recovers_variance_with_overnight_gaps():
    rng = np.random.default_rng(5)
    n, sig_day, sig_night = 4000, 0.015, 0.01
    paths = rv.simulate_intraday_paths(n, 500, sig_day, seed=6)
    gaps = sig_night * rng.standard_normal(n)
    level = np.cumsum(gaps + paths[:, -1]) - paths[:, -1]  # level at open of each day
    o, h, l, c = (x + level for x in (paths[:, 0], paths.max(1), paths.min(1), paths[:, -1]))
    yz = rv.yang_zhang(o, h, l, c)[0]
    assert yz == pytest.approx(sig_day**2 + sig_night**2, rel=0.08)


def test_yang_zhang_rolling_shape_and_window_validation():
    paths = rv.simulate_intraday_paths(120, 50, 0.01, seed=7)
    o, h, l, c = rv.ohlc_from_paths(paths)
    out = rv.yang_zhang(o, h, l, c, window=20)
    assert out.shape == (120,) and np.isnan(out[:20]).all() and np.isfinite(out[20:]).all()
    with pytest.raises(ValueError):
        rv.yang_zhang(o, h, l, c, window=1)


def test_rv_converges_to_integrated_variance_without_noise():
    sigma = np.array([0.01, 0.02, 0.03])
    paths = rv.simulate_intraday_paths(3, 200000, sigma, seed=8)
    assert rv.realized_variance(paths) == pytest.approx(sigma**2, rel=0.03)


def test_noise_inflates_rv_and_tsrv_removes_it():
    sigma, omega, n = 0.01, 0.0005, 23400
    paths = rv.simulate_intraday_paths(200, n, sigma, noise_sd=omega, seed=9)
    rv_all = rv.realized_variance(paths).mean()
    assert rv_all == pytest.approx(sigma**2 + 2 * n * omega**2, rel=0.05)  # bias ~ 2 n omega^2
    assert rv_all > 5 * sigma**2
    tsrv = rv.two_scale_rv(paths, scale=300).mean()
    assert tsrv == pytest.approx(sigma**2, rel=0.15)


def test_two_scale_rv_scale_validation():
    p = rv.simulate_intraday_paths(2, 50, 0.01, seed=1)
    with pytest.raises(ValueError):
        rv.two_scale_rv(p, scale=0)
    with pytest.raises(ValueError):
        rv.two_scale_rv(p, scale=50)


def test_bipower_robust_to_jump_rv_is_not():
    sigma, n = 0.01, 20000
    paths = rv.simulate_intraday_paths(300, n, sigma, seed=10)
    clean_bv = rv.bipower_variation(paths).mean()
    assert clean_bv == pytest.approx(sigma**2, rel=0.03)
    jumped = paths.copy()
    jumped[:, n // 2 :] += 0.05  # a single 5% jump per day
    assert rv.realized_variance(jumped).mean() > 20 * sigma**2
    assert rv.bipower_variation(jumped).mean() == pytest.approx(sigma**2, rel=0.15)  # jump leaks into 2 cross terms
    assert rv.jump_share(jumped).mean() > 0.9
    assert rv.jump_share(paths).mean() < 0.05
