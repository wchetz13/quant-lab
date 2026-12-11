"""Reproduce the README tables and figure: python run_execution.py"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import execution as ex

LAMS = {"TWAP (0)": 0.0, "2e-7": 2e-7, "2e-6": 2e-6, "2e-5": 2e-5}


def main() -> None:
    m = ex.Market()
    print(f"X={m.shares:,.0f} shares, T={m.horizon} days, N={m.n_steps}, sigma={m.sigma}, "
          f"gamma={m.gamma}, eta={m.eta}, eps={m.eps}\n")

    print("| lambda | half-life (days) | first-slice share | E ($) | sd ($) | E + lam V ($) | sim mean ($) | sim sd ($) | 95% cost-at-risk ($) |")
    print("|---|---|---|---|---|---|---|---|---|")
    paths = {}
    for name, lam in LAMS.items():
        x = ex.optimal_holdings(m, lam)
        paths[name] = x
        s = ex.simulate_shortfall(m, x, n_paths=200_000, seed=11)
        hl = ex.half_life(m, lam)
        print(
            f"| {name} | {hl:.2f} | {ex.trades(x)[0] / m.shares:.1%} | {ex.expected_cost(m, x):,.0f} | "
            f"{np.sqrt(ex.cost_variance(m, x)):,.0f} | {ex.objective(m, x, 2e-6):,.0f} | "
            f"{s.mean():,.0f} | {s.std():,.0f} | {ex.var_of_shortfall(s):,.0f} |"
        )

    # nonlinear impact comparison at lambda = 2e-6
    lam = 2e-6
    m_small = ex.Market(n_steps=25)
    lin = ex.solve_numeric(m_small, lam, 1.0)
    sq = ex.solve_numeric(m_small, lam, 0.5)
    hi = ex.solve_numeric(m_small, lam, 2.0)
    print("\nFirst-slice share at lambda=2e-6, N=25: "
          f"linear {ex.trades(lin)[0] / m.shares:.1%}, p=0.5 {ex.trades(sq)[0] / m.shares:.1%}, p=2 {ex.trades(hi)[0] / m.shares:.1%}, "
          f"closed form {ex.trades(ex.optimal_holdings(m_small, lam))[0] / m.shares:.1%}")
    print("max |closed form - numeric| / X (N=25, linear):",
          f"{np.max(np.abs(lin - ex.optimal_holdings(m_small, lam))) / m.shares:.2e}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    t = np.arange(m.n_steps + 1) * m.tau
    for name, x in paths.items():
        ax[0].plot(t, x / m.shares, label=f"$\\lambda$ = {name}")
    ax[0].set(xlabel="day", ylabel="shares remaining / X", title="Optimal holdings")
    ax[0].legend()

    f = ex.frontier(m, np.logspace(-9, -4, 120))
    ax[1].plot(f[:, 2] / 1e3, f[:, 1] / 1e3, color="C0")
    for name, x in paths.items():
        ax[1].scatter(np.sqrt(ex.cost_variance(m, x)) / 1e3, ex.expected_cost(m, x) / 1e3, zorder=3)
        ax[1].annotate(name, (np.sqrt(ex.cost_variance(m, x)) / 1e3, ex.expected_cost(m, x) / 1e3),
                       textcoords="offset points", xytext=(6, 4), fontsize=8)
    ax[1].set(xlabel="sd of shortfall ($k)", ylabel="expected shortfall ($k)", title="Efficient frontier")

    for name in ("TWAP (0)", "2e-5"):
        s = ex.simulate_shortfall(m, paths[name], n_paths=100_000, seed=5)
        ax[2].hist(s / 1e3, bins=120, alpha=0.55, density=True, label=f"$\\lambda$ = {name}")
    ax[2].set(xlabel="realised shortfall ($k)", title="Shortfall distribution")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig("execution.png", dpi=130)


if __name__ == "__main__":
    main()
