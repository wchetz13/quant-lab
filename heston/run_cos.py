"""Convergence and speed of the COS pricer against Gil-Pelaez inversion."""

import time

import numpy as np

import cos
from heston import HestonParams, call_price

S, R, Q = 100.0, 0.03, 0.01
STRIKES = np.array([60.0, 80.0, 100.0, 120.0, 150.0])
CASES = {
    "base (Feller violated)": HestonParams(v0=0.04, kappa=1.5, theta=0.06, xi=0.6, rho=-0.7),
    "stress (xi=1, rho=-0.9, kappa=0.5)": HestonParams(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9),
}


def convergence():
    print("Max abs call price error over strikes 60-150, by number of cosine terms N\n")
    for name, p in CASES.items():
        print(f"{name}")
        print("| T | L | N=64 | N=128 | N=256 | N=512 | N=2048 |")
        print("|---|---|---|---|---|---|---|")
        for T in (0.1, 1.0, 10.0):
            ref = np.array([call_price(S, K, T, R, Q, p) for K in STRIKES])
            for L in (12.0, 16.0, 32.0):
                errs = [np.abs(cos.call_price(S, STRIKES, T, R, Q, p, N=N, L=L) - ref).max() for N in (64, 128, 256, 512, 2048)]
                print(f"| {T:g} | {L:g} | " + " | ".join(f"{e:.1e}" for e in errs) + " |")
        print()


def speed(n_strikes=100, repeats=20):
    p = CASES["base (Feller violated)"]
    K = np.linspace(60.0, 140.0, n_strikes)
    t0 = time.perf_counter()
    ref = np.array([call_price(S, k, 1.0, R, Q, p) for k in K])
    t_gp = time.perf_counter() - t0
    t0 = time.perf_counter()
    for _ in range(repeats):
        fast = cos.call_price(S, K, 1.0, R, Q, p)
    t_cos = (time.perf_counter() - t0) / repeats
    print(f"{n_strikes} strikes, T=1: Gil-Pelaez {1e3 * t_gp:.1f} ms, COS (N=512) {1e3 * t_cos:.2f} ms, "
          f"speed-up {t_gp / t_cos:.0f}x, max abs difference {np.abs(fast - ref).max():.1e}")


if __name__ == "__main__":
    convergence()
    speed()
