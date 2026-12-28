"""Time-varying beta study on simulated data: ``python run_kalman.py`` reproduces the README."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from kalman import (fit_noise_variances, kalman_filter, rolling_ols_beta, rts_smoother,
                    simulate_beta)

Q_TRUE, R_TRUE, N, BURN = 0.004, 0.6, 1500, 250
WINDOWS = (20, 60, 120, 250)


def mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a[BURN:] - b[BURN:]) ** 2))


def main() -> None:
    # One path for the figure
    x, y, beta = simulate_beta(N, Q_TRUE, R_TRUE, seed=7)
    q, r, ll = fit_noise_variances(y, x)
    b0 = float(np.dot(x[:60], y[:60]) / np.dot(x[:60], x[:60]))
    res = kalman_filter(y, x, q, r, beta0=b0, p0=1.0)
    smooth, svar = rts_smoother(res, q)
    print(f"seed 7 MLE: q={q:.5f} (true {Q_TRUE}), r={r:.3f} (true {R_TRUE}), loglik={ll:.1f}")

    # Monte Carlo over 200 paths: tracking MSE of each estimator
    names = ["Kalman filter (MLE q, r)", "Kalman smoother (MLE q, r)"] + [f"Rolling OLS {w}d" for w in WINDOWS]
    errs = {n: [] for n in names}
    cover, qs = [], []
    for seed in range(200):
        xs, ys, bt = simulate_beta(N, Q_TRUE, R_TRUE, seed=100 + seed)
        qh, rh, _ = fit_noise_variances(ys, xs)
        qs.append(qh)
        b0s = float(np.dot(xs[:60], ys[:60]) / np.dot(xs[:60], xs[:60]))
        rs = kalman_filter(ys, xs, qh, rh, beta0=b0s, p0=1.0)
        sm, sv = rts_smoother(rs, qh)
        errs[names[0]].append(mse(rs.beta_filt, bt))
        errs[names[1]].append(mse(sm, bt))
        for w in WINDOWS:
            errs[f"Rolling OLS {w}d"].append(mse(rolling_ols_beta(ys, xs, w), bt))
        cover.append(np.mean(np.abs(rs.beta_filt - bt)[BURN:] < 1.96 * np.sqrt(rs.var_filt[BURN:])))
    print(f"\n## Tracking MSE of beta over 200 simulated paths (n={N}, burn-in {BURN})")
    print("| Estimator | mean MSE | median MSE |")
    print("|---|---|---|")
    for n in names:
        print(f"| {n} | {np.mean(errs[n]):.4f} | {np.median(errs[n]):.4f} |")
    print(f"\nMLE q: mean {np.mean(qs):.5f}, median {np.median(qs):.5f} (true {Q_TRUE})")
    print(f"95% filter-band coverage of true beta: {100*np.mean(cover):.1f}%")

    fig, ax = plt.subplots(figsize=(9, 4.5))
    t = np.arange(N)
    ax.plot(t, beta, "k", lw=1.6, label="true beta")
    ax.plot(t, rolling_ols_beta(y, x, 60), color="tab:orange", lw=0.9, label="rolling OLS 60d")
    ax.plot(t, res.beta_filt, color="tab:blue", lw=1.1, label="Kalman filter")
    ax.fill_between(t, res.beta_filt - 1.96 * np.sqrt(res.var_filt),
                    res.beta_filt + 1.96 * np.sqrt(res.var_filt), color="tab:blue", alpha=0.15)
    ax.plot(t, smooth, color="tab:green", lw=1.0, ls="--", label="Kalman smoother")
    ax.set_xlabel("day"); ax.set_ylabel("beta"); ax.legend(frameon=False, ncol=2)
    ax.set_title("Tracking a drifting beta (synthetic, seed 7)")
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("kalman_beta.png"), dpi=140)


if __name__ == "__main__":
    main()
