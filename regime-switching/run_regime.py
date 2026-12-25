"""Reproduce the regime-switching study: tables printed to stdout, figure saved next to this file."""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from regime import (
    HMMParams,
    expected_durations,
    fit_hmm,
    forward_filter,
    one_step_variance_path,
    simulate_hmm,
    smooth,
    viterbi,
)

TRUE = HMMParams(
    pi=np.array([5 / 7, 2 / 7]),
    P=np.array([[0.98, 0.02], [0.05, 0.95]]),
    mu=np.array([0.05, -0.10]),
    sigma=np.array([0.6, 1.8]),
)


def qlike(proxy: np.ndarray, f: np.ndarray) -> float:
    return float(np.mean(proxy / f - np.log(proxy / f) - 1.0))


def ewma(r: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """One-step-ahead EWMA variance (forecast for t uses data up to t-1)."""
    out = np.empty(len(r))
    out[0] = r[:50].var()
    for t in range(1, len(r)):
        out[t] = lam * out[t - 1] + (1 - lam) * r[t - 1] ** 2
    return out


def rolling(r: np.ndarray, w: int = 63) -> np.ndarray:
    out = np.empty(len(r))
    for t in range(len(r)):
        out[t] = np.mean(r[max(0, t - w) : t] ** 2) if t >= 20 else r[:50].var()
    return out


def recovery(reps: int = 100, n: int = 2500) -> None:
    rows = []
    for i in range(reps):
        r, _ = simulate_hmm(n, TRUE, seed=1000 + i)
        p = fit_hmm(r, 2, n_starts=2, seed=i).params
        rows.append([p.mu[0], p.mu[1], p.sigma[0], p.sigma[1], p.P[0, 0], p.P[1, 1]])
    a = np.array(rows)
    truth = [TRUE.mu[0], TRUE.mu[1], TRUE.sigma[0], TRUE.sigma[1], TRUE.P[0, 0], TRUE.P[1, 1]]
    names = ["mu_calm", "mu_stress", "sigma_calm", "sigma_stress", "P_calm,calm", "P_stress,stress"]
    print(f"\n## Parameter recovery ({reps} simulations of {n} days)")
    print("| Parameter | Truth | Mean estimate | Std dev | RMSE |\n|---|---|---|---|---|")
    for j, nm in enumerate(names):
        rmse = np.sqrt(np.mean((a[:, j] - truth[j]) ** 2))
        print(f"| {nm} | {truth[j]:.3f} | {a[:, j].mean():.3f} | {a[:, j].std():.3f} | {rmse:.3f} |")


def selection(reps: int = 40, n: int = 2500) -> None:
    counts = {k: {1: 0, 2: 0, 3: 0} for k in ("two-state data", "Gaussian iid data")}
    for i in range(reps):
        for label, gen in (
            ("two-state data", lambda s: simulate_hmm(n, TRUE, seed=s)[0]),
            ("Gaussian iid data", lambda s: np.random.default_rng(s).standard_normal(n)),
        ):
            r = gen(2000 + i)
            bic = {k: fit_hmm(r, k, n_starts=2, seed=i).bic for k in (1, 2, 3)}
            counts[label][min(bic, key=bic.get)] += 1
    print(f"\n## BIC order selection ({reps} simulations each)")
    print("| Data | K=1 | K=2 | K=3 |\n|---|---|---|---|")
    for label, c in counts.items():
        print(f"| {label} | {c[1]} | {c[2]} | {c[3]} |")


def decoding(reps: int = 30, n: int = 3000) -> None:
    acc = np.zeros((reps, 3))
    for i in range(reps):
        r, s = simulate_hmm(n, TRUE, seed=3000 + i)
        alpha, _ = forward_filter(r, TRUE)
        gamma, _, _ = smooth(r, TRUE)
        acc[i] = [np.mean(alpha.argmax(1) == s), np.mean(gamma.argmax(1) == s), np.mean(viterbi(r, TRUE) == s)]
    base = np.mean([max(np.mean(simulate_hmm(n, TRUE, seed=3000 + i)[1] == 0), 1 - np.mean(simulate_hmm(n, TRUE, seed=3000 + i)[1] == 0)) for i in range(reps)])
    print(f"\n## Regime classification accuracy (true parameters, {reps} simulations of {n} days)")
    print("| Method | Uses future data | Accuracy |\n|---|---|---|")
    print(f"| always predict the commoner state | no | {base:.3f} |")
    print(f"| filtered argmax | no | {acc[:, 0].mean():.3f} |")
    print(f"| smoothed argmax | yes | {acc[:, 1].mean():.3f} |")
    print(f"| Viterbi path | yes | {acc[:, 2].mean():.3f} |")


def forecasting(reps: int = 30, n_train: int = 2000, n_test: int = 2000) -> None:
    res = {k: [] for k in ("HMM (estimated)", "HMM (true params)", "EWMA 0.94", "rolling 63d", "constant")}
    for i in range(reps):
        r, _ = simulate_hmm(n_train + n_test, TRUE, seed=4000 + i)
        fit = fit_hmm(r[:n_train], 2, n_starts=2, seed=i).params
        proxy = r[n_train:] ** 2
        sl = slice(n_train, None)
        # Parameters are fixed from the training window; the filter runs over the whole sample
        # but each forecast at t only conditions on returns before t.
        res["HMM (estimated)"].append(qlike(proxy, one_step_variance_path(r, fit)[sl]))
        res["HMM (true params)"].append(qlike(proxy, one_step_variance_path(r, TRUE)[sl]))
        res["EWMA 0.94"].append(qlike(proxy, ewma(r)[sl]))
        res["rolling 63d"].append(qlike(proxy, rolling(r)[sl]))
        res["constant"].append(qlike(proxy, np.full(n_test, r[:n_train].var())))
    print(f"\n## Out-of-sample one-step variance forecasts ({reps} simulations, {n_test} test days each)")
    print("QLIKE is against squared returns (lower is better); the mean is over simulations.\n")
    print("| Forecaster | Mean QLIKE | Std dev |\n|---|---|---|")
    for k, v in res.items():
        print(f"| {k} | {np.mean(v):.4f} | {np.std(v):.4f} |")


def figure(path: Path) -> None:
    n = 1500
    r, s = simulate_hmm(n, TRUE, seed=11)
    fit = fit_hmm(r, 2, seed=0)
    alpha, _ = forward_filter(r, fit.params)
    gamma, _, _ = smooth(r, fit.params)
    print(f"\n## Figure fit (seed 11, {n} days): sigma = {np.round(fit.params.sigma, 3)}, "
          f"durations = {np.round(expected_durations(fit.params.P), 1)}, iterations = {fit.n_iter}")
    fig, ax = plt.subplots(2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [1.2, 1]})
    t = np.arange(n)
    ax[0].plot(t, r, lw=0.6, color="#333333")
    ax[0].fill_between(t, r.min(), r.max(), where=s == 1, color="#d62728", alpha=0.15, label="true stress regime")
    ax[0].set_ylabel("daily return (%)")
    ax[0].legend(loc="upper right")
    ax[0].set_title("Two-state Gaussian HMM: simulated returns and inferred stress probability")
    ax[1].plot(t, alpha[:, 1], lw=0.9, color="#1f77b4", label="filtered (no look-ahead)")
    ax[1].plot(t, gamma[:, 1], lw=0.9, color="#ff7f0e", label="smoothed (uses full sample)")
    ax[1].fill_between(t, 0, 1, where=s == 1, color="#d62728", alpha=0.12)
    ax[1].set_ylabel("P(stress)")
    ax[1].set_xlabel("day")
    ax[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=150)


if __name__ == "__main__":
    t0 = time.time()
    figure(Path(__file__).with_name("regime_probabilities.png"))
    recovery()
    selection()
    decoding()
    forecasting()
    print(f"\n(runtime {time.time() - t0:.0f}s)")
