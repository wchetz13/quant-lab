"""Replication error, skew effect and jump gap for variance swaps. Writes variance_swap_study.png."""

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "heston"))
import cos
from heston import HestonParams, implied_vol

from varswap import (
    MertonJumps,
    cboe_fair_variance,
    forward,
    heston_fair_variance,
    replicate_fair_variance,
    strike_grid,
)

S, R, Q, T = 100.0, 0.03, 0.01, 0.25
P = HestonParams(v0=0.04, kappa=1.5, theta=0.06, xi=0.6, rho=-0.7)
F = forward(S, R, Q, T)
TRUE = heston_fair_variance(P.v0, P.kappa, P.theta, T)


def heston_otm(K: np.ndarray) -> np.ndarray:
    puts = cos.put_price(S, K, T, R, Q, P, N=1024, L=20.0)
    calls = cos.call_price(S, K, T, R, Q, P, N=1024, L=20.0)
    return np.maximum(np.where(K < F, puts, calls), 0.0)


def truncation_discretisation() -> tuple[np.ndarray, dict[float, list[float]]]:
    n_stds = np.array([0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
    errors: dict[float, list[float]] = {}
    print(f"Heston fair variance (T={T}): {TRUE:.6f}  (fair vol {np.sqrt(TRUE):.4%})\n")
    print("Replication error in variance points (x1e-4), trapezoid | CBOE estimator")
    print("| strike span (+-n sd) | dK=0.1 | dK=1 | dK=5 | dK=10 |")
    print("|---|---|---|---|---|")
    for n in n_stds:
        row, cells = [], []
        for dk in (0.1, 1.0, 5.0, 10.0):
            K = strike_grid(F, T, np.sqrt(TRUE), n, dk)
            K = K[K > 0]
            Q_ = heston_otm(K)
            a = replicate_fair_variance(K, Q_, F, T, R) - TRUE
            b = cboe_fair_variance(K, Q_, F, T, R) - TRUE if K[0] < F < K[-1] and len(K) > 2 else float("nan")
            row.append(a)
            cells.append(f"{a * 1e4:+.2f} / {b * 1e4:+.2f}")
            errors.setdefault(dk, []).append(a)
        print(f"| {n:g} | " + " | ".join(cells) + " |")
    return n_stds, errors


def skew_effect() -> None:
    K = np.linspace(40.0, 250.0, 4000)
    est = replicate_fair_variance(K, heston_otm(K), F, T, R)
    call = cos.call_price(S, np.array([F]), T, R, Q, P)[0]
    atm_iv = implied_vol(call, S, F, T, R, Q)
    print(f"\nFair vol from strip {np.sqrt(est):.4%}, analytic {np.sqrt(TRUE):.4%}, ATM-forward implied vol {atm_iv:.4%}")
    print(f"Skew premium (fair vol - ATM vol): {100 * (np.sqrt(TRUE) - atm_iv):.2f} vol points")


def jump_gap() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mus = np.linspace(-0.2, 0.2, 41)
    rep = np.array([MertonJumps(0.15, 1.0, m, 0.05).replicated_variance for m in mus])
    rv = np.array([MertonJumps(0.15, 1.0, m, 0.05).realised_variance for m in mus])
    print("\nMerton (sigma=15%, lam=1, delta=5%): replicated vs realised variance, 1y")
    print("| mu_j | replicated (log contract) | realised (QV) | gap (vol pts) |")
    print("|---|---|---|---|")
    for m in (-0.2, -0.1, 0.0, 0.1, 0.2):
        j = MertonJumps(0.15, 1.0, m, 0.05)
        print(f"| {m:+.2f} | {np.sqrt(j.replicated_variance):.4%} | {np.sqrt(j.realised_variance):.4%} | "
              f"{100 * (np.sqrt(j.replicated_variance) - np.sqrt(j.realised_variance)):+.2f} |")
    return mus, rep, rv


def heston_monte_carlo(n_paths: int = 20_000, n_steps: int = 63, seed: int = 11) -> None:
    """Euler full-truncation paths: E[realised variance] against the analytic fair strike."""
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    v = np.full(n_paths, P.v0)
    qv = np.zeros(n_paths)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = P.rho * z1 + np.sqrt(1 - P.rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        dx = (R - Q - 0.5 * vp) * dt + np.sqrt(vp * dt) * z1
        qv += dx**2
        v = v + P.kappa * (P.theta - vp) * dt + P.xi * np.sqrt(vp * dt) * z2
    rv = qv / T
    se = rv.std(ddof=1) / np.sqrt(n_paths)
    print(f"\nHeston MC ({n_paths} paths, {n_steps} daily-ish steps): E[RV] = {rv.mean():.6f} +- {se:.6f}, analytic {TRUE:.6f}")


def main() -> None:
    n_stds, errors = truncation_discretisation()
    skew_effect()
    mus, rep, rv = jump_gap()
    heston_monte_carlo()

    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for dk, e in errors.items():
        ax[0].plot(n_stds, np.array(e) * 1e4, marker="o", label=f"dK = {dk:g}")
    ax[0].axhline(0, color="k", lw=0.8)
    ax[0].set(xlabel="strike span (± n standard deviations)", ylabel="error in variance (x1e-4)",
              title="Heston: replication error (truncation + discretisation)")
    ax[0].legend()
    ax[1].plot(mus, np.sqrt(rep) * 100, label="replicated strike (log contract)")
    ax[1].plot(mus, np.sqrt(rv) * 100, "--", label="realised (expected QV)")
    ax[1].set(xlabel="mean log-jump size mu_j", ylabel="volatility (%)", title="Merton jumps: replication gap")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(HERE / "variance_swap_study.png", dpi=130)


if __name__ == "__main__":
    main()
