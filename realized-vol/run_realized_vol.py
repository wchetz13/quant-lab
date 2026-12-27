"""Reproduce every table and the figure in README.md (about 1 minute)."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import realized_vol as rv

SIGMA = 0.02  # daily volatility (about 32% annualised)


def efficiency_study() -> None:
    print("## Study 1: range estimators on GBM (sigma=0.02/day, 20000 days)")
    print("| Steps/day | Close-close | Parkinson | Garman-Klass | Rogers-Satchell |")
    print("|---|---|---|---|---|")
    for m in (20, 100, 500, 2000):
        o, h, l, c = rv.ohlc_from_paths(rv.simulate_intraday_paths(20000, m, SIGMA, seed=1))
        ests = [rv.close_to_close(o, c), rv.parkinson(h, l), rv.garman_klass(o, h, l, c), rv.rogers_satchell(o, h, l, c)]
        v0 = ests[0].var()
        print(f"| {m} | " + " | ".join(f"bias {e.mean() / SIGMA**2 - 1:+.1%}, eff {v0 / e.var():.1f}" for e in ests) + " |")
    print()


def drift_study() -> None:
    print("## Study 2: bias under drift (sigma=0.01/day, 3000 steps)")
    print("| Daily drift (in sigma units) | Parkinson | Garman-Klass | Rogers-Satchell |")
    print("|---|---|---|---|")
    s = 0.01
    for k in (0.0, 1.0, 2.0):
        o, h, l, c = rv.ohlc_from_paths(rv.simulate_intraday_paths(10000, 3000, s, mu=k * s, seed=4))
        row = [rv.parkinson(h, l), rv.garman_klass(o, h, l, c), rv.rogers_satchell(o, h, l, c)]
        print(f"| {k:.0f} | " + " | ".join(f"{e.mean() / s**2 - 1:+.1%}" for e in row) + " |")
    print()


def noise_study(ax) -> None:
    print("## Study 3: microstructure noise (sigma=0.01/day, 23400 obs/day, noise sd 0.05%)")
    sigma, omega, n = 0.01, 0.0005, 23400
    paths = rv.simulate_intraday_paths(100, n, sigma, noise_sd=omega, seed=9)
    steps = np.array([1, 2, 5, 10, 30, 60, 120, 300, 600, 1200])
    rvs = np.array([rv.realized_variance(paths, int(k)).mean() for k in steps])
    tsrv = rv.two_scale_rv(paths, scale=300).mean()
    print("| Sampling interval (s) | RV / true variance |")
    print("|---|---|")
    for k, v in zip(steps, rvs):
        print(f"| {k} | {v / sigma**2:.2f} |")
    print(f"| TSRV (K=300, all ticks) | {tsrv / sigma**2:.2f} |")
    print()
    ax.semilogx(steps, rvs / sigma**2, "o-", label="RV at sampling interval")
    ax.axhline(1, color="k", lw=1, ls="--", label="true variance")
    ax.axhline(tsrv / sigma**2, color="C3", lw=1.5, label="TSRV (K=300)")
    ax.set_xlabel("sampling interval (seconds)"); ax.set_ylabel("estimate / true variance")
    ax.set_title("Signature plot: noise bias vs sampling"); ax.legend()


def jump_study(ax) -> None:
    print("## Study 4: jump robustness (sigma=0.01/day, one 3% jump on half the days)")
    sigma, n, days = 0.01, 5000, 400
    paths = rv.simulate_intraday_paths(days, n, sigma, seed=10)
    jumped = paths.copy()
    has = np.arange(days) % 2 == 0
    jumped[has, n // 2 :] += 0.03
    r_, b_ = rv.realized_variance(jumped), rv.bipower_variation(jumped)
    share = rv.jump_share(jumped)
    print(f"RV / sigma^2 on jump days: {r_[has].mean() / sigma**2:.2f}; on clean days: {r_[~has].mean() / sigma**2:.2f}")
    print(f"BV / sigma^2 on jump days: {b_[has].mean() / sigma**2:.2f}; on clean days: {b_[~has].mean() / sigma**2:.2f}")
    print(f"mean jump share, jump days {share[has].mean():.2f}, clean days {share[~has].mean():.2f}")
    print()
    ax.hist(share[has], bins=30, alpha=0.7, label="jump days")
    ax.hist(share[~has], bins=30, alpha=0.7, label="clean days")
    ax.set_xlabel("(RV - BV)+ / RV"); ax.set_title("Jump share from RV vs bipower variation"); ax.legend()


def main() -> None:
    efficiency_study()
    drift_study()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    noise_study(axes[0])
    jump_study(axes[1])
    fig.tight_layout()
    fig.savefig("realized_vol.png", dpi=130)


if __name__ == "__main__":
    main()
