"""Reproduce the tables and figure in the README."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from short_rate import CIR, Vasicek, fit_cir, fit_vasicek, mc_bond_price

R0 = 0.03
VAS = Vasicek(0.5, 0.05, 0.02)
CIR_OK = CIR(0.5, 0.05, 0.10)


def table_bonds() -> None:
    print("\n== 5y bond price: closed form vs exact-simulation Monte Carlo (200k paths, 250 steps)")
    for name, m in [("Vasicek", VAS), ("CIR", CIR_OK)]:
        mc, se = mc_bond_price(m.simulate(R0, 5.0, 250, 200_000, seed=1), 5.0)
        print(f"{name:8s} closed={m.bond_price(R0, 5.0):.5f}  MC={mc:.5f} (s.e. {se:.5f})")


def table_euler() -> tuple[list[int], list[float]]:
    bad = CIR(0.3, 0.04, 0.60)  # Feller ratio 0.067: the origin is reached
    ref = bad.bond_price(R0, 5.0)
    print(f"\n== Euler full truncation vs exact, CIR kappa=.3 theta=.04 sigma=.6 (Feller {bad.feller:.3f})")
    print(f"closed-form 5y price {ref:.5f}")
    print("steps/yr | Euler price | bias (bp of price) | share of grid points with r<=0")
    steps, bias = [], []
    for n_per_year in (2, 4, 12, 52, 250):
        n = 5 * n_per_year
        p = bad.simulate(R0, 5.0, n, 400_000, seed=3, scheme="euler")
        price, se = mc_bond_price(p, 5.0)
        frac = float((p <= 0).mean())
        steps.append(n_per_year)
        bias.append((price - ref) * 1e4)
        print(f"{n_per_year:8d} | {price:.5f} | {(price - ref) * 1e4:+7.1f} (s.e. {se * 1e4:.1f}) | {frac:.3f}")
    ex, se = mc_bond_price(bad.simulate(R0, 5.0, 20, 400_000, seed=3), 5.0)
    print(f"exact scheme with only 4 steps/yr: {ex:.5f} ({(ex - ref) * 1e4:+.1f} bp, s.e. {se * 1e4:.1f})")
    return steps, bias


def table_options() -> None:
    print("\n== 1y option on 5y zero, strike 0.85")
    for name, m in [("Vasicek", VAS), ("CIR", CIR_OK)]:
        print(f"{name:8s} call={m.bond_option(R0, 1, 5, 0.85):.5f}  put={m.bond_option(R0, 1, 5, 0.85, 'put'):.5f}")


def table_estimation() -> None:
    dt, n_obs, n_rep = 1 / 12, 600, 200
    truth_v, truth_c = Vasicek(0.5, 0.05, 0.02), CIR(0.5, 0.05, 0.10)
    print(f"\n== MLE on {n_obs} monthly observations (50 years), {n_rep} replications")
    for name, truth, fit in [("Vasicek", truth_v, fit_vasicek), ("CIR", truth_c, fit_cir)]:
        ests = []
        for i in range(n_rep):
            path = truth.simulate(truth.theta, n_obs * dt, n_obs, 1, seed=100 + i)[0]
            e = fit(path, dt)
            ests.append([e.kappa, e.theta, e.sigma])
        a = np.array(ests)
        print(f"{name:8s} truth  kappa={truth.kappa:.3f} theta={truth.theta:.3f} sigma={truth.sigma:.3f}")
        print(f"{'':8s} mean   kappa={a[:, 0].mean():.3f} theta={a[:, 1].mean():.3f} sigma={a[:, 2].mean():.3f}")
        print(f"{'':8s} s.d.   kappa={a[:, 0].std():.3f} theta={a[:, 1].std():.4f} sigma={a[:, 2].std():.4f}")


def make_figure(steps: list[int], bias: list[float]) -> None:
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    tau = np.linspace(0.1, 30, 200)
    for r0, ls in [(0.01, "--"), (0.03, "-"), (0.08, ":")]:
        ax[0].plot(tau, 100 * VAS.yield_(r0, tau), "C0", ls=ls, label=f"Vasicek, r0={r0:.0%}")
        ax[0].plot(tau, 100 * CIR_OK.yield_(r0, tau), "C1", ls=ls, label=f"CIR, r0={r0:.0%}")
    ax[0].set(xlabel="maturity (years)", ylabel="zero yield (%)", title="Yield curves")
    ax[0].legend(fontsize=7)
    p = VAS.simulate(R0, 10, 120, 8, seed=4)
    q = CIR_OK.simulate(R0, 10, 120, 8, seed=4)
    t = np.linspace(0, 10, 121)
    ax[1].plot(t, 100 * p.T, "C0", lw=0.8, alpha=0.7)
    ax[1].plot(t, 100 * q.T, "C1", lw=0.8, alpha=0.7)
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set(xlabel="years", ylabel="short rate (%)", title="Sample paths (blue Vasicek, orange CIR)")
    ax[2].semilogx(steps, bias, "o-")
    ax[2].axhline(0, color="k", lw=0.5)
    ax[2].set(xlabel="Euler steps per year", ylabel="bias in 5y bond price (bp)",
              title="CIR Euler bias, Feller ratio 0.07")
    fig.tight_layout()
    fig.savefig("short_rate.png", dpi=130)


if __name__ == "__main__":
    table_bonds()
    table_options()
    s, b = table_euler()
    table_estimation()
    make_figure(s, b)
