"""Simulation study for the Hawkes module. Reproduces the README tables and figure.

``python run_hawkes.py`` (about a minute). All data are simulated from known parameters.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hawkes import (
    HawkesParams, count_series, expected_counts, fit_hawkes, intensity_at_events,
    poisson_log_likelihood, simulate_hawkes, time_rescaling_test,
)

TRUE = HawkesParams(mu=0.5, alpha=0.8, beta=1.6)
OUT = Path(__file__).with_name("hawkes_study.png")


def recovery_table(horizons=(250, 1000, 4000), reps=40):
    print("\nParameter recovery (true mu=0.5, alpha=0.8, beta=1.6, n=0.5), mean [std] over", reps, "fits")
    print("| horizon | events | mu | alpha | beta | branching n |")
    print("|---|---|---|---|---|---|")
    for h in horizons:
        est, cnt = [], []
        for s in range(reps):
            t = simulate_hawkes(TRUE, h, seed=1000 * h + s)
            f = fit_hawkes(t, h)
            est.append([f.params.mu, f.params.alpha, f.params.beta, f.params.branching_ratio])
            cnt.append(len(t))
        m, sd = np.mean(est, 0), np.std(est, 0)
        print(f"| {h} | {np.mean(cnt):.0f} | " + " | ".join(f"{a:.3f} [{b:.3f}]" for a, b in zip(m, sd)) + " |")


def near_critical(reps=40, h=2000):
    print("\nBranching-ratio estimation as n -> 1 (beta=1.6, mean rate fixed at 1, horizon", h, ")")
    print("| true n | mean n-hat | std | KS rejects at 5% |")
    print("|---|---|---|---|")
    for n in (0.3, 0.5, 0.7, 0.9):
        p = HawkesParams(mu=1 - n, alpha=n * 1.6, beta=1.6)
        est, rej = [], 0
        for s in range(reps):
            t = simulate_hawkes(p, h, seed=77 + s)
            f = fit_hawkes(t, h)
            est.append(f.params.branching_ratio)
            rej += time_rescaling_test(t, f.params) < 0.05
        print(f"| {n} | {np.mean(est):.3f} | {np.std(est):.3f} | {rej / reps:.0%} |")


def poisson_comparison(h=2000):
    t = simulate_hawkes(TRUE, h, seed=5)
    f = fit_hawkes(t, h)
    pois = HawkesParams(len(t) / h, 1e-9, 1.0)
    ll0 = poisson_log_likelihood(t, h)
    print("\nHawkes vs Poisson on one simulated sample, horizon", h, f"({len(t)} events)")
    print("| model | loglik | BIC | KS p (time rescaling) |")
    print("|---|---|---|---|")
    print(f"| Poisson | {ll0:.1f} | {-2 * ll0 + np.log(len(t)):.1f} | {time_rescaling_test(t, pois):.2e} |")
    print(f"| Hawkes | {f.loglik:.1f} | {f.bic:.1f} | {time_rescaling_test(t, f.params):.3f} |")
    print(f"fitted: mu={f.params.mu:.3f} alpha={f.params.alpha:.3f} beta={f.params.beta:.3f} "
          f"n={f.params.branching_ratio:.3f}")
    return t, f


def figure(t, f):
    h = 2000.0
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    lo, hi = 100.0, 140.0
    grid = np.linspace(lo, hi, 4000)
    p = f.params
    lam = np.array([p.mu + p.alpha * np.sum(np.exp(-p.beta * (g - t[t < g]))) for g in grid])
    ax[0].plot(grid, lam, lw=1)
    ev = t[(t >= lo) & (t <= hi)]
    ax[0].plot(ev, np.zeros_like(ev), "|", color="k", ms=10)
    ax[0].axhline(p.mean_rate, color="grey", ls="--", label="stationary mean")
    ax[0].set(title="Fitted intensity and events", xlabel="time", ylabel=r"$\lambda(t)$")
    ax[0].legend()
    w = 5.0
    c = count_series(t, h, w)
    ax[1].hist(c, bins=np.arange(c.max() + 2) - 0.5, density=True, alpha=0.7, label="Hawkes counts")
    from scipy import stats
    ax[1].plot(np.arange(c.max() + 1), stats.poisson.pmf(np.arange(c.max() + 1), c.mean()), "ko-",
               ms=3, label="Poisson, same mean")
    m, v = expected_counts(TRUE, h, w)
    ax[1].set(title=f"Counts per {w:g}: Fano {c.var() / c.mean():.2f} (theory {v / m:.2f})",
              xlabel="events per window")
    ax[1].legend()
    wins = [0.5, 1, 2, 5, 10, 20, 50]
    emp = [count_series(t, h, x).var() / count_series(t, h, x).mean() for x in wins]
    th = [expected_counts(TRUE, h, x)[1] / expected_counts(TRUE, h, x)[0] for x in wins]
    ax[2].semilogx(wins, emp, "o-", label="empirical")
    ax[2].semilogx(wins, th, "k--", label="theory")
    ax[2].axhline(1, color="grey", lw=0.8)
    ax[2].set(title="Fano factor vs window", xlabel="window length", ylabel="Var/Mean")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT, dpi=130)


def main() -> None:
    recovery_table()
    near_critical()
    t, f = poisson_comparison()
    figure(t, f)
    print("saved", OUT)


if __name__ == "__main__":
    main()
