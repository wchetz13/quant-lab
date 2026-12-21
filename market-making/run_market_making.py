"""Reproduces the tables and figure in the README: ``python run_market_making.py``.

Compares the Avellaneda-Stoikov strategy with a symmetric quoter that uses the same average
spread, across risk aversion ``gamma``. All data are simulated.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from avellaneda_stoikov import MarketParams, simulate

P = MarketParams()
N_PATHS, N_STEPS, SEED = 8000, 1000, 42
GAMMAS = [0.01, 0.1, 0.5, 1.0, 2.0]


def main() -> None:
    rows = []
    print("| gamma | strategy | avg spread | mean PnL | std PnL | std inventory | mean max abs inv | fills |")
    print("|---|---|---|---|---|---|---|---|")
    for g in GAMMAS:
        a = simulate("as", P, gamma=g, n_paths=N_PATHS, n_steps=N_STEPS, seed=SEED)
        s = simulate("symmetric", P, n_paths=N_PATHS, n_steps=N_STEPS, seed=SEED,
                     fixed_spread=a.avg_spread)
        for name, r in (("A-S", a), ("symmetric", s)):
            print(f"| {g} | {name} | {r.avg_spread:.3f} | {r.wealth.mean():.2f} | {r.wealth.std():.2f} "
                  f"| {r.inventory.std():.2f} | {r.max_abs_inv.mean():.1f} | {r.n_fills.mean():.0f} |")
        rows.append((g, a, s))

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    g, a, s = rows[2]
    bins = range(-40, 41, 2)
    ax[0].hist(s.inventory, bins=bins, alpha=0.6, label="symmetric")
    ax[0].hist(a.inventory, bins=bins, alpha=0.6, label="Avellaneda-Stoikov")
    ax[0].set(title=f"Terminal inventory (gamma={g})", xlabel="inventory", ylabel="paths")
    ax[0].legend()
    for sel, name in ((1, "A-S"), (2, "symmetric")):
        ax[1].plot([r[2 if sel == 2 else 1].wealth.std() for r in rows],
                   [r[2 if sel == 2 else 1].wealth.mean() for r in rows], "o-", label=name)
    ax[1].set(title="Mean vs std of terminal PnL (points: gamma sweep)", xlabel="std PnL",
              ylabel="mean PnL")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("market_making.png"), dpi=130)


if __name__ == "__main__":
    main()
