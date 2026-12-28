"""Tests for the Kalman time-varying beta module."""

import numpy as np
import pytest

from kalman import (fit_noise_variances, kalman_filter, rolling_ols_beta, rts_smoother,
                    simulate_beta)


def test_q_zero_matches_ols():
    """With no state noise and a diffuse prior the filter converges to the OLS slope."""
    x, y, _ = simulate_beta(500, q=0.0, r=0.5, beta0=1.3, seed=1)
    res = kalman_filter(y, x, q=0.0, r=0.5)
    assert res.beta_filt[-1] == pytest.approx(np.dot(x, y) / np.dot(x, x), abs=1e-6)


def test_filter_variance_shrinks_without_state_noise():
    x, y, _ = simulate_beta(300, q=0.0, r=0.5, seed=2)
    res = kalman_filter(y, x, 0.0, 0.5)
    assert np.all(np.diff(res.var_filt) <= 1e-12)


def test_innovations_standardised_are_white():
    x, y, _ = simulate_beta(3000, q=0.01, r=0.5, seed=3)
    res = kalman_filter(y, x, 0.01, 0.5, p0=1.0, beta0=1.0)
    z = res.innov / np.sqrt(res.innov_var)
    assert abs(z.mean()) < 0.06 and z.std() == pytest.approx(1.0, abs=0.06)
    assert abs(np.corrcoef(z[1:], z[:-1])[0, 1]) < 0.06


def test_smoother_beats_filter_and_matches_endpoint():
    x, y, beta = simulate_beta(1000, q=0.01, r=0.5, seed=4)
    res = kalman_filter(y, x, 0.01, 0.5, p0=1.0, beta0=1.0)
    bs, vs = rts_smoother(res, 0.01)
    assert bs[-1] == res.beta_filt[-1] and vs[-1] == res.var_filt[-1]
    assert np.mean((bs - beta) ** 2) < np.mean((res.beta_filt - beta) ** 2)
    assert np.all(vs <= res.var_filt + 1e-12)


def test_mle_recovers_variances():
    x, y, _ = simulate_beta(3000, q=0.01, r=0.5, seed=5)
    q, r, ll = fit_noise_variances(y, x)
    assert q == pytest.approx(0.01, rel=0.5)
    assert r == pytest.approx(0.5, rel=0.15)
    assert ll > kalman_filter(y, x, 1e-6, 0.5, beta0=1.0, p0=1.0).loglik


def test_kalman_beats_rolling_ols_on_tracking():
    x, y, beta = simulate_beta(2000, q=0.005, r=0.5, seed=6)
    q, r, _ = fit_noise_variances(y, x)
    kf = kalman_filter(y, x, q, r, beta0=1.0, p0=1.0).beta_filt
    best_ols = min(np.nanmean((rolling_ols_beta(y, x, w) - beta)[250:] ** 2) for w in (20, 60, 120, 250))
    assert np.mean((kf - beta)[250:] ** 2) < best_ols


def test_rolling_ols_nan_prefix():
    b = rolling_ols_beta(np.arange(10.0), np.ones(10), 4)
    assert np.isnan(b[:3]).all() and b[3] == pytest.approx(1.5)
