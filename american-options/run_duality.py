"""Lower and upper bounds for the Longstaff–Schwartz puts, Bermudan with 10 exercise dates a year."""

import numpy as np

from duality import price_interval
from lsm import binomial_price

K, R = 40.0, 0.06
CASES = [(36.0, 0.2, 1), (36.0, 0.4, 1), (40.0, 0.2, 2), (44.0, 0.2, 1)]


def bounds_table():
    print("| $S_0$ | $\\sigma$ | $T$ | Bermudan tree | LSM lower (± s.e.) | Dual upper (± s.e.) | Gap | 95% interval |")
    print("|---|---|---|---|---|---|---|---|")
    for S, sigma, T in CASES:
        n = 10 * T
        tree = binomial_price(S, K, T, R, 0.0, sigma, n_steps=200 * n, exercise_dates=n)
        b = price_interval(S, K, T, R, 0.0, sigma, n_dates=n, seed=1)
        lo, hi = b["ci"]
        print(f"| {S:g} | {sigma:.0%} | {T} | {tree:.4f} | {b['lower']:.4f} ± {b['se_lower']:.4f} | "
              f"{b['upper']:.4f} ± {b['se_upper']:.4f} | {b['upper'] - b['lower']:.4f} | [{lo:.3f}, {hi:.3f}] |")


def inner_and_basis_study():
    S, sigma, T = 40.0, 0.2, 2
    tree = binomial_price(S, K, T, R, 0.0, sigma, n_steps=4000, exercise_dates=20)
    print(f"\nS=40, sigma=20%, T=2, 20 dates (tree {tree:.4f}): duality gap by inner paths and basis size")
    print("| Laguerre terms | inner 100 | inner 500 | inner 2,000 |")
    print("|---|---|---|---|")
    for degree in (1, 3, 5):
        gaps = []
        for n_inner in (100, 500, 2000):
            b = price_interval(S, K, T, R, 0.0, sigma, n_dates=20, degree=degree, n_outer=1000, n_inner=n_inner, seed=2)
            gaps.append(b["upper"] - b["lower"])
        print(f"| {degree + 1} | " + " | ".join(f"{g:.4f}" for g in gaps) + " |")


if __name__ == "__main__":
    bounds_table()
    inner_and_basis_study()
