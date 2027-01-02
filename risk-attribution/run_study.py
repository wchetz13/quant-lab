"""Study: does a Gaussian model mis-attribute tail risk when returns are fat-tailed?

Four assets with Student-t(4) returns (same mean/covariance as the Gaussian model).
Compares volatility share, Gaussian ES share and true (large-sample) ES share, then
measures the sampling error of historical component ES against sample size.
"""
from __future__ import annotations

import numpy as np

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from risk import (
    gaussian_attribution,
    historical_es_attribution,
    simulate_student_t,
    volatility_attribution,
)

NAMES = ["Equity", "HY credit", "Treasuries", "Commodity"]
VOL = np.array([0.010, 0.015, 0.008, 0.020])
CORR = np.array([[1, .5, .2, .3], [.5, 1, .1, .6], [.2, .1, 1, 0], [.3, .6, 0, 1]])
COV = np.outer(VOL, VOL) * CORR
MU = np.array([0.0004, 0.0005, 0.0002, 0.0006])
W = np.array([0.4, 0.2, 0.3, 0.1])
ALPHA, DF = 0.01, 4.0


def main() -> None:
    truth = historical_es_attribution(W, simulate_student_t(MU, COV, DF, 4_000_000, 7), ALPHA)
    gauss = gaussian_attribution(W, MU, COV, ALPHA, "es")
    vol = volatility_attribution(W, COV)

    print(f"99% ES  Gaussian model: {gauss.total:.4%}   t(4) truth (4M scenarios): {truth.total:.4%}")
    print(f"{'asset':<11}{'weight':>8}{'vol share':>11}{'Gauss ES':>10}{'true ES':>9}")
    for i, n in enumerate(NAMES):
        print(f"{n:<11}{W[i]:>8.0%}{vol.share[i]:>11.1%}{gauss.share[i]:>10.1%}{truth.share[i]:>9.1%}")

    sizes = [1_000, 2_500, 5_000, 10_000, 25_000, 100_000]
    reps = 200
    sd = np.zeros((len(sizes), len(NAMES)))
    print("\nstd. dev. of estimated ES share across 200 samples")
    for j, n in enumerate(sizes):
        shares = np.array([
            historical_es_attribution(W, simulate_student_t(MU, COV, DF, n, 100 + r), ALPHA).share
            for r in range(reps)
        ])
        sd[j] = shares.std(axis=0)
        print(f"n={n:>7,}  " + "  ".join(f"{s:.3f}" for s in sd[j]))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x, wd = np.arange(len(NAMES)), 0.27
    ax[0].bar(x - wd, vol.share, wd, label="Volatility")
    ax[0].bar(x, gauss.share, wd, label="Gaussian ES")
    ax[0].bar(x + wd, truth.share, wd, label="True ES (t, df=4)")
    ax[0].set_xticks(x, NAMES)
    ax[0].set_ylabel("share of portfolio risk")
    ax[0].set_title("Risk attribution by model")
    ax[0].legend()
    for i, n in enumerate(NAMES):
        ax[1].loglog(sizes, sd[:, i], marker="o", label=n)
    ax[1].set_xlabel("scenarios")
    ax[1].set_ylabel("std. dev. of ES share")
    ax[1].set_title("Sampling error of historical component ES (1% tail)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig("attribution.png", dpi=130)


if __name__ == "__main__":
    main()
