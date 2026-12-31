"""Backtest-overfitting study: best-of-N selection on pure noise vs. one real edge.

Reproduces every number and the figure in the README: ``python run_study.py``.
All data are synthetic Gaussian returns, so the truth is known.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from backtest_stats import (
    deflated_sharpe_ratio, expected_max_sharpe, min_track_record_length, pbo_cscv,
    probabilistic_sharpe_ratio, sharpe_ratio, simulate_trials,
)

T, ANN = 1000, np.sqrt(252)  # four years of daily data


def best_of(x: np.ndarray):
    srs = np.array([sharpe_ratio(x[:, j]) for j in range(x.shape[1])])
    return int(np.argmax(srs)), srs


def main() -> None:
    print("## Best of N noise strategies (T=1000 daily obs, unit-vol, true SR = 0), 200 repeats")
    print("| N | mean best ann. SR | mean PSR(0) | mean DSR | share DSR>0.95 | share PSR>0.95 |")
    print("|---|---|---|---|---|---|")
    curves = {}
    for n in (1, 10, 100, 1000):
        sr, psr, dsr = [], [], []
        for rep in range(200):
            x = simulate_trials(T, n, seed=1000 * n + rep)
            i, srs = best_of(x)
            sr.append(srs[i] * ANN)
            psr.append(probabilistic_sharpe_ratio(x[:, i], 0.0))
            dsr.append(deflated_sharpe_ratio(x[:, i], srs) if n > 1 else psr[-1])
        psr, dsr = np.array(psr), np.array(dsr)
        curves[n] = (np.mean(sr), np.mean(psr), np.mean(dsr))
        print(f"| {n} | {np.mean(sr):.2f} | {psr.mean():.3f} | {dsr.mean():.3f} | "
              f"{(dsr > .95).mean():.3f} | {(psr > .95).mean():.3f} |")

    print("\n## One true edge (ann. SR 1.0, i.e. 0.063/day) hidden among N-1 noise strategies")
    print("| N | selected the true edge | DSR of selection (median) | PBO (mean of 20 datasets) |")
    print("|---|---|---|---|")
    edge = 1.0 / ANN
    for n in (10, 100):
        hit, dsrs = 0, []
        for rep in range(100):
            x = simulate_trials(T, n, seed=77 + rep, skill_idx=0, skill_sr=edge)
            i, srs = best_of(x)
            hit += i == 0
            dsrs.append(deflated_sharpe_ratio(x[:, i], srs))
        pbo = np.mean([pbo_cscv(simulate_trials(T, n, seed=5 + k, skill_idx=0, skill_sr=edge), 10)["pbo"]
                       for k in range(20)])
        print(f"| {n} | {hit}% | {np.median(dsrs):.3f} | {pbo:.3f} |")

    print("\n## PBO: all noise, N strategies (T=1000, 10 slices), mean over 20 datasets")
    print("| N | PBO |")
    print("|---|---|")
    for n in (5, 20, 100):
        v = [pbo_cscv(simulate_trials(T, n, seed=9 + k), 10)["pbo"] for k in range(20)]
        print(f"| {n} | {np.mean(v):.3f} (range {min(v):.2f}-{max(v):.2f}) |")

    print("\n## Minimum track record (Gaussian, 95% confidence, vs SR 0)")
    print("| ann. SR | years of daily data |")
    print("|---|---|")
    for a in (0.5, 1.0, 2.0):
        print(f"| {a} | {min_track_record_length(a / ANN) / 252:.1f} |")

    runs = [pbo_cscv(simulate_trials(T, 100, seed=9 + k), 10) for k in range(20)]
    res = {k: np.concatenate([r[k] for r in runs]) for k in ("logits", "is_best", "oos_of_best")}
    res["pbo"] = float(np.mean(res["logits"] <= 0))
    ns = np.array([1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 5000])
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    ax[0].plot(ns, [expected_max_sharpe(n, 1 / T) * ANN for n in ns], "o-")
    ax[0].set_xscale("log")
    ax[0].set(xlabel="number of trials N", ylabel="annualised SR",
              title="Expected best SR of N noise strategies")
    ax[1].hist(res["logits"], bins=25, color="#4c72b0")
    ax[1].axvline(0, color="k", ls="--")
    ax[1].set(xlabel="logit of OOS rank of IS-best", title=f"CSCV logits (N=100 noise, 20 datasets, PBO={res['pbo']:.2f})")
    ax[2].scatter(res["is_best"] * ANN, res["oos_of_best"] * ANN, s=4, alpha=0.2)
    ax[2].axhline(0, color="k", lw=0.8)
    ax[2].set(xlabel="in-sample SR of best (ann.)", ylabel="out-of-sample SR (ann.)",
              title="Selection on noise: IS edge does not persist")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("overfitting.png"), dpi=130)


if __name__ == "__main__":
    main()
