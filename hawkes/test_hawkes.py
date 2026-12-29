"""Tests for the Hawkes module."""

from __future__ import annotations

import numpy as np
import pytest

from hawkes import (
    HawkesParams, count_series, expected_counts, fit_hawkes, intensity_at_events,
    log_likelihood, poisson_log_likelihood, rescaled_intervals, simulate_hawkes,
    time_rescaling_test,
)

P = HawkesParams(mu=0.5, alpha=0.8, beta=1.6)  # branching ratio 0.5


def brute_loglik(times, horizon, p):
    ll = 0.0
    for i, t in enumerate(times):
        ll += np.log(p.mu + p.alpha * np.sum(np.exp(-p.beta * (t - times[:i]))))
    comp = p.mu * horizon + p.alpha / p.beta * np.sum(1 - np.exp(-p.beta * (horizon - times)))
    return ll - comp


def test_branching_and_mean_rate():
    assert P.branching_ratio == pytest.approx(0.5)
    assert P.mean_rate == pytest.approx(1.0)
    assert HawkesParams(1.0, 2.0, 1.0).mean_rate == float("inf")


def test_recursive_loglik_matches_bruteforce():
    t = simulate_hawkes(P, 60.0, seed=1)
    assert log_likelihood(t, 60.0, P) == pytest.approx(brute_loglik(t, 60.0, P), rel=1e-10)


def test_intensity_matches_bruteforce():
    t = simulate_hawkes(P, 30.0, seed=2)
    lam = intensity_at_events(t, P)
    for i in (0, 5, len(t) - 1):
        expect = P.mu + P.alpha * np.sum(np.exp(-P.beta * (t[i] - t[:i])))
        assert lam[i] == pytest.approx(expect)


def test_simulation_sorted_and_in_horizon():
    t = simulate_hawkes(P, 100.0, seed=3)
    assert np.all(np.diff(t) > 0) and t[0] > 0 and t[-1] <= 100.0


def test_simulated_mean_rate():
    t = simulate_hawkes(P, 20000.0, seed=4)
    assert len(t) / 20000.0 == pytest.approx(P.mean_rate, rel=0.03)


def test_reduces_to_poisson_when_alpha_small():
    p = HawkesParams(1.0, 1e-9, 1.0)
    t = simulate_hawkes(p, 200.0, seed=5)
    assert log_likelihood(t, 200.0, p) == pytest.approx(poisson_log_likelihood(t, 200.0),
                                                        abs=len(t) * 0.02 + 5)


def test_mle_recovers_parameters():
    t = simulate_hawkes(P, 4000.0, seed=6)
    fit = fit_hawkes(t, 4000.0)
    assert fit.params.mu == pytest.approx(P.mu, rel=0.15)
    assert fit.params.branching_ratio == pytest.approx(0.5, abs=0.06)
    assert fit.params.beta == pytest.approx(P.beta, rel=0.2)


def test_fit_beats_poisson_on_clustered_data():
    t = simulate_hawkes(P, 1000.0, seed=7)
    fit = fit_hawkes(t, 1000.0)
    assert fit.loglik > poisson_log_likelihood(t, 1000.0) + 20


def test_time_rescaling_accepts_truth_rejects_poisson_like():
    t = simulate_hawkes(P, 2000.0, seed=8)
    assert time_rescaling_test(t, P) > 0.01
    flat = HawkesParams(len(t) / 2000.0, 1e-9, 1.0)
    assert time_rescaling_test(t, flat) < 1e-6
    assert np.mean(rescaled_intervals(t, P)) == pytest.approx(1.0, abs=0.06)


def test_fano_factor_overdispersion():
    t = simulate_hawkes(P, 40000.0, seed=9)
    c = count_series(t, 40000.0, 20.0)
    mean, var = expected_counts(P, 40000.0, 20.0)
    assert c.mean() == pytest.approx(mean, rel=0.03)
    assert c.var() / c.mean() > 1.5
    assert var / mean == pytest.approx(c.var() / c.mean(), rel=0.15)


def test_fit_requires_events():
    with pytest.raises(ValueError):
        fit_hawkes(np.array([0.1, 0.2]), 1.0)
