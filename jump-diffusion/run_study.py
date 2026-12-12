"""Smile and accuracy study for the Merton and Kou jump-diffusion models.

Run from this folder: ``python run_study.py``. Writes ``smiles.png`` and prints the README tables.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from jump_diffusion import KouParams, MertonParams, cos_price, implied_smile, merton_series, monte_carlo

S, R, Q = 100.0, 0.03, 0.01
MERTON = MertonParams(sigma=0.15, lam=0.8, mu_j=-0.10, delta_j=0.15)
KOU = KouParams(sigma=0.15, lam=1.0, p=0.35, eta1=12.0, eta2=6.0)
MATURITIES = (0.1, 0.25, 0.5, 1.0, 2.0)


def accuracy_table() -> None:
    K = np.array([80.0, 100.0, 120.0])
    print("\nCOS vs Merton series, T=1, max abs error by number of terms N")
    ref = merton_series(S, K, 1.0, R, Q, MERTON)
    for N in (16, 32, 64, 128, 256):
        err = np.abs(cos_price(S, K, 1.0, R, Q, MERTON, N=N) - ref).max()
        print(f"  N={N:4d}  {err:.2e}")
    print("\nMonte Carlo (400k paths, antithetic) vs COS, T=1")
    for name, m in (("Merton", MERTON), ("Kou", KOU)):
        mc, se = monte_carlo(S, K, 1.0, R, Q, m, seed=7)
        ref = cos_price(S, K, 1.0, R, Q, m, N=1024)
        for k, a, b, e in zip(K, mc, ref, se):
            print(f"  {name:6s} K={k:5.0f}  COS {b:8.4f}  MC {a:8.4f}  s.e. {e:.4f}  z={(a - b) / e:+.2f}")


def smile_study() -> None:
    ks = np.linspace(75, 125, 41)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    print("\nImplied vol (%) at K=90 / 100 / 110 and 90-110 skew (vol points)")
    for ax, (name, m) in zip(axes, (("Merton", MERTON), ("Kou", KOU))):
        for T in MATURITIES:
            F = S * np.exp((R - Q) * T)
            vols = implied_smile(S, ks, T, R, Q, m)
            ax.plot(np.log(ks / F), 100 * vols, label=f"T = {T:g}")
            v = implied_smile(S, np.array([90.0, 100.0, 110.0]), T, R, Q, m)
            print(f"  {name:6s} T={T:5.2f}  {100 * v[0]:6.2f} {100 * v[1]:6.2f} {100 * v[2]:6.2f}  skew {100 * (v[0] - v[2]):5.2f}")
        ax.set_title(f"{name} implied volatility smile")
        ax.set_xlabel("log-moneyness ln(K/F)")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("implied vol (%)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("smiles.png", dpi=150)


if __name__ == "__main__":
    accuracy_table()
    smile_study()
