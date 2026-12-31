import numpy as np
import pytest
from scipy import stats

from backtest_stats import (
    deflated_sharpe_ratio, expected_max_sharpe, min_track_record_length, pbo_cscv,
    probabilistic_sharpe_ratio, sharpe_ratio, sharpe_std_error, simulate_trials,
)


def test_sharpe_basic():
    x = np.array([0.01, 0.03, -0.01, 0.02])
    assert sharpe_ratio(x) == pytest.approx(x.mean() / x.std(ddof=1))
    with pytest.raises(ValueError):
        sharpe_ratio(np.ones(5))


def test_gaussian_se_matches_lo_formula():
    assert sharpe_std_error(0.1, 251) == pytest.approx(np.sqrt((1 + 0.005) / 250))


def test_se_grows_with_negative_skew_and_fat_tails():
    base = sharpe_std_error(0.1, 250)
    assert sharpe_std_error(0.1, 250, skew=-1.0) > base
    assert sharpe_std_error(0.1, 250, kurt=8.0) > base


def test_se_matches_monte_carlo():
    rng = np.random.default_rng(0)
    srs = [sharpe_ratio(rng.standard_normal(250) + 0.2) for _ in range(20000)]
    assert np.std(srs) == pytest.approx(sharpe_std_error(0.2, 250), rel=0.03)


def test_psr_half_at_benchmark_and_monotone():
    x = np.random.default_rng(1).standard_normal(500) + 0.05
    sr = sharpe_ratio(x)
    assert probabilistic_sharpe_ratio(x, sr) == pytest.approx(0.5)
    assert probabilistic_sharpe_ratio(x, sr - 0.05) > probabilistic_sharpe_ratio(x, sr + 0.05)


def test_psr_null_is_uniform():
    rng = np.random.default_rng(2)
    p = np.array([probabilistic_sharpe_ratio(rng.standard_normal(300)) for _ in range(3000)])
    assert stats.kstest(p, "uniform").pvalue > 0.01


def test_min_track_record_reaches_confidence():
    sr = 0.1
    n = min_track_record_length(sr, 0.0, confidence=0.95)
    z = (sr - 0.0) / sharpe_std_error(sr, int(round(n)))
    assert stats.norm.cdf(z) == pytest.approx(0.95, abs=0.005)
    assert min_track_record_length(0.0) == float("inf")


def test_expected_max_sharpe_matches_simulation():
    n, t = 100, 250
    # unit-vol trials: SR std ~ 1/sqrt(t)
    rng = np.random.default_rng(4)
    maxes = [np.max(rng.standard_normal(n) / np.sqrt(t)) for _ in range(5000)]
    assert expected_max_sharpe(n, 1 / t) == pytest.approx(np.mean(maxes), rel=0.05)
    assert expected_max_sharpe(1, 1.0) == 0.0
    assert expected_max_sharpe(1000, 1.0) > expected_max_sharpe(10, 1.0)


def test_dsr_lower_than_psr_for_many_trials():
    x = simulate_trials(500, 200, seed=5)
    srs = np.array([sharpe_ratio(x[:, j]) for j in range(200)])
    best = x[:, int(np.argmax(srs))]
    assert deflated_sharpe_ratio(best, srs) < probabilistic_sharpe_ratio(best, 0.0)


def test_dsr_detects_real_skill():
    x = simulate_trials(1000, 50, seed=6, skill_idx=7, skill_sr=0.2)
    srs = np.array([sharpe_ratio(x[:, j]) for j in range(50)])
    assert int(np.argmax(srs)) == 7
    assert deflated_sharpe_ratio(x[:, 7], srs) > 0.95


def test_pbo_high_for_noise_low_for_skill():
    noise = pbo_cscv(simulate_trials(400, 40, seed=7), n_slices=10)["pbo"]
    skill = pbo_cscv(simulate_trials(400, 40, seed=7, skill_idx=3, skill_sr=0.4), n_slices=10)["pbo"]
    assert 0.3 < noise < 0.7
    assert skill < 0.1


def test_pbo_validation_and_shapes():
    with pytest.raises(ValueError):
        pbo_cscv(np.zeros((100, 5)), n_slices=7)
    out = pbo_cscv(simulate_trials(120, 6, seed=8), n_slices=6)
    assert len(out["logits"]) == 20  # C(6,3)
