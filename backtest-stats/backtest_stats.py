"""Statistics for judging backtests: Sharpe inference, Deflated Sharpe Ratio and PBO.

Implements, following Bailey & Lopez de Prado:

* the Probabilistic Sharpe Ratio (PSR), which corrects the Sharpe standard error for
  skewness and kurtosis (Mertens, 2002),
* the minimum track record length,
* the expected maximum Sharpe ratio of ``N`` unskilled trials and the Deflated Sharpe Ratio (DSR),
* the Probability of Backtest Overfitting (PBO) via combinatorially symmetric cross-validation.

All Sharpe ratios here are *per-period* (not annualised) unless a function says otherwise.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
from scipy import stats

EULER_GAMMA = 0.5772156649015329


def sharpe_ratio(returns: np.ndarray, rf: float = 0.0) -> float:
    """Per-period Sharpe ratio (sample std with ddof=1)."""
    x = np.asarray(returns, dtype=float) - rf
    sd = x.std(ddof=1)
    if sd == 0:
        raise ValueError("returns have zero variance")
    return float(x.mean() / sd)


def sharpe_std_error(sr: float, n: int, skew: float = 0.0, kurt: float = 3.0) -> float:
    """Standard error of an estimated Sharpe ratio under non-normal returns.

    ``Var(SR_hat) = (1 - skew*SR + (kurt-1)/4 * SR^2) / (n-1)`` with ``kurt`` the raw
    (non-excess) kurtosis; Gaussian returns give ``(1 + SR^2/2)/(n-1)``.
    """
    if n < 2:
        raise ValueError("need at least 2 observations")
    v = (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2) / (n - 1)
    return float(np.sqrt(v))


def probabilistic_sharpe_ratio(returns: np.ndarray, benchmark_sr: float = 0.0) -> float:
    """P(true SR > ``benchmark_sr``) given the observed track record (per-period units)."""
    x = np.asarray(returns, dtype=float)
    sr = sharpe_ratio(x)
    se = sharpe_std_error(sr, len(x), float(stats.skew(x)), float(stats.kurtosis(x, fisher=False)))
    return float(stats.norm.cdf((sr - benchmark_sr) / se))


def min_track_record_length(
    sr: float, benchmark_sr: float = 0.0, skew: float = 0.0, kurt: float = 3.0, confidence: float = 0.95
) -> float:
    """Observations needed for the PSR against ``benchmark_sr`` to reach ``confidence``."""
    if sr <= benchmark_sr:
        return float("inf")
    z = stats.norm.ppf(confidence)
    return float(1.0 + (1.0 - skew * sr + (kurt - 1.0) / 4.0 * sr**2) * (z / (sr - benchmark_sr)) ** 2)


def expected_max_sharpe(n_trials: int, var_sr: float) -> float:
    """Expected maximum of ``n_trials`` independent SR estimates with true SR 0.

    ``var_sr`` is the cross-sectional variance of the trial Sharpe ratios.
    """
    if n_trials < 1:
        raise ValueError("n_trials must be >= 1")
    if n_trials == 1:
        return 0.0
    g = EULER_GAMMA
    q = stats.norm.ppf
    return float(np.sqrt(var_sr) * ((1 - g) * q(1 - 1 / n_trials) + g * q(1 - 1 / (n_trials * np.e))))


def deflated_sharpe_ratio(best_returns: np.ndarray, trial_sharpes: np.ndarray) -> float:
    """Probability the best trial's SR is genuine after selecting it from many trials.

    ``trial_sharpes`` are the per-period Sharpe ratios of *all* trials tried (including the best).
    The benchmark is the expected maximum SR under the null of no skill.
    """
    trial_sharpes = np.asarray(trial_sharpes, dtype=float)
    bench = expected_max_sharpe(len(trial_sharpes), float(trial_sharpes.var(ddof=1)))
    return probabilistic_sharpe_ratio(best_returns, bench)


def pbo_cscv(returns: np.ndarray, n_slices: int = 16, metric=sharpe_ratio) -> dict:
    """Probability of Backtest Overfitting by combinatorially symmetric cross-validation.

    ``returns`` is a ``(T, N)`` matrix of per-period returns for ``N`` strategy variants. Time is
    cut into ``n_slices`` blocks; for every choice of half the blocks as in-sample, the best
    in-sample strategy is selected and its out-of-sample rank is recorded. PBO is the share of
    splits where that strategy lands at or below the out-of-sample median (logit <= 0).
    """
    r = np.asarray(returns, dtype=float)
    t, n = r.shape
    if n_slices % 2 or n_slices < 4:
        raise ValueError("n_slices must be even and >= 4")
    if t < n_slices:
        raise ValueError("fewer observations than slices")
    blocks = np.array_split(np.arange(t), n_slices)
    logits, in_sample_best, oos_of_best = [], [], []
    for comb in combinations(range(n_slices), n_slices // 2):
        train_idx = np.concatenate([blocks[i] for i in comb])
        test_idx = np.concatenate([blocks[i] for i in range(n_slices) if i not in comb])
        is_perf = np.array([metric(r[train_idx, j]) for j in range(n)])
        oos_perf = np.array([metric(r[test_idx, j]) for j in range(n)])
        best = int(np.argmax(is_perf))
        rank = stats.rankdata(oos_perf)[best]
        w = rank / (n + 1.0)  # relative OOS rank in (0, 1)
        logits.append(np.log(w / (1.0 - w)))
        in_sample_best.append(is_perf[best])
        oos_of_best.append(oos_perf[best])
    logits_a = np.array(logits)
    return {
        "pbo": float(np.mean(logits_a <= 0)),
        "logits": logits_a,
        "is_best": np.array(in_sample_best),
        "oos_of_best": np.array(oos_of_best),
    }


def simulate_trials(
    t: int, n: int, true_sr: float = 0.0, seed: int = 0, skill_idx: int | None = None, skill_sr: float = 0.0
) -> np.ndarray:
    """``(t, n)`` Gaussian per-period returns with unit vol; optionally one skilled strategy."""
    rng = np.random.default_rng(seed)
    x = rng.standard_normal((t, n)) + true_sr
    if skill_idx is not None:
        x[:, skill_idx] += skill_sr - true_sr
    return x
