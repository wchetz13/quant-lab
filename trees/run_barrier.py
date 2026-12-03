"""Barrier-option convergence study on lattices. Writes ``barrier_convergence.png``; prints tables."""

from __future__ import annotations

import numpy as np

from barrier import barrier_price, barrier_tree_price

CASE = dict(S=100.0, K=100.0, T=1.0, r=0.05, q=0.02, sigma=0.25)
SCHEMES = ("naive", "bgk", "ritchken")
NS = (25, 50, 100, 200, 400, 800, 1600)


def errors(kind: str, direction: str, H: float, ns=NS) -> dict[str, np.ndarray]:
    exact = barrier_price(H=H, kind=kind, direction=direction, style="out", **CASE)
    return {s: np.array([barrier_tree_price(H=H, kind=kind, direction=direction, n=n, scheme=s, **CASE) - exact
                         for n in ns]) for s in SCHEMES}


def main() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cases = [("call", "down", 90.0), ("call", "up", 125.0)]
    fig, axes = plt.subplots(1, len(cases), figsize=(11, 4), sharey=True)
    for ax, (kind, direction, H) in zip(axes, cases):
        exact = barrier_price(H=H, kind=kind, direction=direction, style="out", **CASE)
        print(f"\n{direction}-and-out {kind}, H={H}, closed form {exact:.6f}  (signed error = tree - exact)")
        print("n      " + "  ".join(f"{s:>10}" for s in SCHEMES))
        err = errors(kind, direction, H)
        for i, n in enumerate(NS):
            print(f"{n:<6} " + "  ".join(f"{err[s][i]:+10.5f}" for s in SCHEMES))
        for s in SCHEMES:
            ax.loglog(NS, np.abs(err[s]), "o-", label=s)
        ax.set_title(f"{direction}-and-out {kind}, H={H:g}")
        ax.set_xlabel("steps n")
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylabel("|tree - closed form|")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig("barrier_convergence.png", dpi=150)


if __name__ == "__main__":
    main()
