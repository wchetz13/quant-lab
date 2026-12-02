"""Bond risk study on the synthetic swap curve: Taylor accuracy, key-rate durations, and a swap hedge.

All market data are synthetic (same NSS curve as run_yield_curve.py).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from bond_risk import (
    Bond,
    bump_instruments,
    hedge_ratios,
    key_rate_dv01,
    modified_duration,
    parallel_dv01,
    price,
    price_from_yield,
    swap_dv01,
    swap_value,
    taylor_price,
    yield_to_maturity,
)
from run_yield_curve import NOISE_BP, SWAP_YEARS, TRUE, true_curve  # noqa: F401
from yield_curve import Deposit, Swap, bootstrap, nss_zero_rate, par_swap_rate

HEDGES = (5, 10, 15)
SWAP_NOTIONAL = 100.0


def market():
    ref = true_curve()
    t_dep = np.array([0.25, 0.5])
    z = nss_zero_rate(t_dep, *TRUE)
    deposits = [Deposit(float(m), float((np.exp(zz * m) - 1) / m)) for m, zz in zip(t_dep, z)]
    return deposits + [Swap(n, par_swap_rate(ref, n)) for n in SWAP_YEARS]


def main() -> None:
    inst = market()
    labels = [f"{i.maturity:g}y" for i in inst]
    mats = [i.maturity for i in inst]
    curve = bootstrap(inst)

    bond = Bond(12, 0.045)
    p0 = price(bond, curve)
    y0 = yield_to_maturity(bond, p0)
    print(f"12y 4.5% bond: price {p0:.4f}, ytm {y0 * 100:.4f}%, modified duration {modified_duration(bond, y0):.3f}")
    print(f"curve parallel DV01 (per bp): {parallel_dv01(bond, inst):.5f}  vs  -P*D*1bp = {-p0 * modified_duration(bond, y0) * 1e-4:.5f}")

    print("\nTaylor approximation error after a yield shift (price units, bond priced at its ytm)")
    print("shift (bp) | exact | duration err | dur+convexity err")
    shifts = np.array([-200, -100, -50, 50, 100, 200]) * 1e-4
    for dy in shifts:
        exact = price_from_yield(bond, y0 + dy)
        d, c = taylor_price(bond, y0, dy)
        print(f"{dy * 1e4:8.0f} | {exact:8.3f} | {d - exact:9.4f} | {c - exact:9.4f}")

    krd = key_rate_dv01(bond, inst)
    print("\nKey-rate DV01 (price change per +1bp in each quote)")
    for lab, k in zip(labels, krd):
        print(f"  {lab:>5}: {k:9.5f}")
    print(f"  sum  : {krd.sum():9.5f}")

    sk = np.vstack([swap_dv01(m, inst) for m in HEDGES])
    rows = [mats.index(m) for m in HEDGES]
    n = hedge_ratios(krd, sk, rows)
    resid = krd + n @ sk
    print(f"\nHedge with receive-fixed par swaps {HEDGES}: notional / {SWAP_NOTIONAL:g} = {np.round(n, 4)}")
    print(f"  max |residual KRD| before {np.abs(krd).max():.5f}, after {np.abs(resid).max():.5f}")
    n_par = -parallel_dv01(bond, inst) / sk[HEDGES.index(10)].sum()
    print(f"  parallel-only hedge with a single 10y swap: {n_par:.4f} x notional {SWAP_NOTIONAL:g}")

    base = bootstrap(inst)
    strikes = {m: par_swap_rate(base, m) for m in HEDGES}

    def hedged_pnl(shifts_bp):
        new = bootstrap(bump_instruments(inst, shifts_bp * 1e-4))
        dp = price(bond, new) - price(bond, base)
        dv = {m: swap_value(new, m, strikes[m]) - swap_value(base, m, strikes[m]) for m in HEDGES}
        return dp, dp + n_par * dv[10], dp + sum(w * dv[m] for m, w in zip(HEDGES, n))

    swap_pos = np.array(mats, float)
    scen = {
        "parallel +50bp": np.full(len(inst), 50.0),
        "steepener (-25bp at 0y .. +25bp at 30y)": -25 + 50 * swap_pos / swap_pos.max(),
        "hump +40bp at 10y": 40 * np.exp(-0.5 * ((swap_pos - 10) / 4) ** 2),
    }
    print("\nScenario P&L per 100 face (unhedged | 10y swap parallel hedge | 3-swap KRD hedge)")
    rows_out = []
    for name, s in scen.items():
        a, h1, h3 = hedged_pnl(s)
        rows_out.append((name, a, h1, h3))
        print(f"  {name:42} {a:9.4f} | {h1:9.4f} | {h3:9.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    x = np.arange(len(inst))
    ax[0].bar(x - 0.2, krd, 0.4, label="bond")
    ax[0].bar(x + 0.2, resid, 0.4, label="bond + 3 swaps")
    ax[0].set_xticks(x, labels, fontsize=8)
    ax[0].set(xlabel="market quote bumped", ylabel="price change per +1bp", title="Key-rate DV01")
    ax[0].legend()
    grid = np.linspace(-300, 300, 61)
    ex = np.array([price_from_yield(bond, y0 + g * 1e-4) - p0 for g in grid])
    t1 = np.array([taylor_price(bond, y0, g * 1e-4)[0] - p0 for g in grid])
    t2 = np.array([taylor_price(bond, y0, g * 1e-4)[1] - p0 for g in grid])
    ax[1].plot(grid, ex, "k-", label="exact repricing")
    ax[1].plot(grid, t1, "--", label="duration")
    ax[1].plot(grid, t2, ":", label="duration + convexity")
    ax[1].set(xlabel="yield shift (bp)", ylabel="price change", title="Taylor approximation")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig("bond_risk.png", dpi=130)


if __name__ == "__main__":
    main()
