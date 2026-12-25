"""Tests for the Gaussian HMM: exact recursions, recovery, decoding, look-ahead."""

import itertools

import numpy as np
import pytest

from regime import (
    HMMParams,
    expected_durations,
    fit_hmm,
    forward_filter,
    log_likelihood,
    one_step_variance_path,
    simulate_hmm,
    smooth,
    stationary_distribution,
    variance_forecast,
    viterbi,
)

TRUE = HMMParams(
    pi=np.array([0.5, 0.5]),
    P=np.array([[0.98, 0.02], [0.05, 0.95]]),
    mu=np.array([0.05, -0.10]),
    sigma=np.array([0.6, 1.8]),
)


def brute_force(r: np.ndarray, p: HMMParams):
    """Enumerate every state path: exact likelihood, smoothed marginals, best path."""
    n, k = len(r), p.k
    dens = np.exp(-0.5 * ((r[:, None] - p.mu) / p.sigma) ** 2) / (p.sigma * np.sqrt(2 * np.pi))
    total = 0.0
    marg = np.zeros((n, k))
    best, best_path = -1.0, None
    for path in itertools.product(range(k), repeat=n):
        w = p.pi[path[0]] * dens[0, path[0]]
        for t in range(1, n):
            w *= p.P[path[t - 1], path[t]] * dens[t, path[t]]
        total += w
        for t, s in enumerate(path):
            marg[t, s] += w
        if w > best:
            best, best_path = w, np.array(path)
    return total, marg / total, best_path


def test_recursions_match_brute_force():
    r, _ = simulate_hmm(8, TRUE, seed=3)
    total, marg, path = brute_force(r, TRUE)
    gamma, xi, ll = smooth(r, TRUE)
    assert ll == pytest.approx(np.log(total), rel=1e-12)
    assert log_likelihood(r, TRUE) == pytest.approx(np.log(total), rel=1e-12)
    np.testing.assert_allclose(gamma, marg, atol=1e-12)
    np.testing.assert_array_equal(viterbi(r, TRUE), path)
    np.testing.assert_allclose(xi.sum(axis=2), gamma[:-1], atol=1e-12)


def test_probabilities_are_normalised():
    r, _ = simulate_hmm(500, TRUE, seed=1)
    alpha, _ = forward_filter(r, TRUE)
    gamma, xi, _ = smooth(r, TRUE)
    np.testing.assert_allclose(alpha.sum(axis=1), 1.0)
    np.testing.assert_allclose(gamma.sum(axis=1), 1.0)
    np.testing.assert_allclose(xi.sum(axis=(1, 2)), 1.0)


def test_filter_has_no_lookahead():
    r, _ = simulate_hmm(300, TRUE, seed=2)
    a_full, _ = forward_filter(r, TRUE)
    r2 = r.copy()
    r2[200:] = 50.0  # corrupt the future
    a_cut, _ = forward_filter(r2, TRUE)
    np.testing.assert_allclose(a_full[:200], a_cut[:200])


def test_em_increases_likelihood_and_recovers_parameters():
    r, _ = simulate_hmm(6000, TRUE, seed=4)
    fit = fit_hmm(r, k=2, seed=0)
    p = fit.params
    assert fit.converged
    assert fit.loglik >= log_likelihood(r, TRUE) - 1e-6  # MLE at least as good as truth
    np.testing.assert_allclose(p.sigma, TRUE.sigma, rtol=0.1)
    np.testing.assert_allclose(np.diag(p.P), np.diag(TRUE.P), atol=0.03)
    assert p.mu[0] == pytest.approx(TRUE.mu[0], abs=0.08)


def test_states_sorted_and_rows_stochastic():
    r, _ = simulate_hmm(3000, TRUE, seed=5)
    p = fit_hmm(r, k=2).params
    assert np.all(np.diff(p.sigma) > 0)
    np.testing.assert_allclose(p.P.sum(axis=1), 1.0)
    assert np.all(p.P >= 0)


def test_decoding_beats_chance_and_smoothing_beats_filtering():
    r, s = simulate_hmm(6000, TRUE, seed=6)
    alpha, _ = forward_filter(r, TRUE)
    gamma, _, _ = smooth(r, TRUE)
    acc_f = np.mean(alpha.argmax(axis=1) == s)
    acc_s = np.mean(gamma.argmax(axis=1) == s)
    acc_v = np.mean(viterbi(r, TRUE) == s)
    base = max(np.mean(s == 0), np.mean(s == 1))
    assert acc_s > acc_f > base
    assert acc_v > base


def test_bic_prefers_two_states_on_two_state_data_and_one_on_gaussian():
    r, _ = simulate_hmm(4000, TRUE, seed=7)
    bic = {k: fit_hmm(r, k=k, n_starts=3).bic for k in (1, 2, 3)}
    assert min(bic, key=bic.get) == 2
    g = np.random.default_rng(8).standard_normal(4000)
    bic_g = {k: fit_hmm(g, k=k, n_starts=3).bic for k in (1, 2)}
    assert min(bic_g, key=bic_g.get) == 1


def test_stationary_distribution_and_durations():
    pi = stationary_distribution(TRUE.P)
    np.testing.assert_allclose(pi @ TRUE.P, pi, atol=1e-12)
    np.testing.assert_allclose(pi, [5 / 7, 2 / 7])
    np.testing.assert_allclose(expected_durations(TRUE.P), [50.0, 20.0])
    r, s = simulate_hmm(200_000, TRUE, seed=9)
    assert np.mean(s == 0) == pytest.approx(5 / 7, abs=0.02)


def test_variance_forecast_limits():
    # h = 0 in a known state returns that state's variance; large h tends to the stationary mix
    p0 = np.array([1.0, 0.0])
    assert variance_forecast(p0, TRUE, 0) == pytest.approx(TRUE.sigma[0] ** 2)
    pi = stationary_distribution(TRUE.P)
    m = pi @ TRUE.mu
    expect = pi @ (TRUE.sigma**2 + TRUE.mu**2) - m**2
    assert variance_forecast(p0, TRUE, 2000) == pytest.approx(expect, rel=1e-9)


def test_one_step_variance_uses_only_past():
    r, _ = simulate_hmm(300, TRUE, seed=10)
    v = one_step_variance_path(r, TRUE)
    r2 = r.copy()
    r2[150:] = 99.0
    v2 = one_step_variance_path(r2, TRUE)
    np.testing.assert_allclose(v[:151], v2[:151])


def test_fit_rejects_tiny_samples():
    with pytest.raises(ValueError):
        fit_hmm(np.zeros(5), k=2)
