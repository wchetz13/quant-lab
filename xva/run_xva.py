"""Exposure and CVA study on a 5y interest-rate swap under Hull-White.

Reproduces every table and the figure in the README: ``python run_xva.py``.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from exposure import (
    Swap, analytic_dee, collateralised_exposure, cva, exposure_profile, par_rate, swap_values,
)
from hull_white import HullWhite

MODEL = HullWhite(a=0.10, sigma=0.01, r0=0.03)
TIMES = np.arange(0, 5 + 1e-9, 1 / 12)
N_PATHS, HAZARD, RECOVERY = 100_000, 0.02, 0.4


def main() -> None:
    x, df = MODEL.simulate(N_PATHS, TIMES, seed=7)
    k5 = par_rate(MODEL, 5.0)
    print(f"par 5y quarterly swap rate: {k5:.4%}\n")
    payer = Swap(k5, 5.0, payer=True)
    receiver = Swap(k5, 5.0, payer=False)
    hedge = Swap(0.028, 3.0, payer=False)  # off-market 3y receiver in the same netting set
    v_p, v_r, v_h = (swap_values(MODEL, s, TIMES, x) for s in (payer, receiver, hedge))

    prof = exposure_profile(v_p, df)
    ref = analytic_dee(MODEL, payer, TIMES)
    idx = [j for j in range(3, len(TIMES), 3)]
    print("## Discounted EE of the par payer swap: Monte Carlo vs Jamshidian swaption (reset dates)")
    print("| t (y) | MC DEE (bp) | Jamshidian (bp) | MC s.e. (bp) |")
    print("|---|---|---|---|")
    for j in idx[::4]:
        se = (df[:, j] * np.maximum(v_p[:, j], 0)).std() / np.sqrt(len(df))
        print(f"| {TIMES[j]:.2f} | {prof['dee'][j]*1e4:.2f} | {ref[j]*1e4:.2f} | {se*1e4:.2f} |")
    worst = max(abs(prof["dee"][j] - ref[j]) for j in idx)
    print(f"\nmax |MC - analytic| over all reset dates: {worst*1e4:.3f} bp of notional")
    peak = int(np.argmax(prof["ee"]))
    print(f"peak EE {prof['ee'][peak]*1e4:.1f} bp at t={TIMES[peak]:.2f}y; "
          f"peak 97.5% PFE {prof['pfe'].max()*1e4:.1f} bp\n")

    sets = {
        "payer 5y (par), uncollateralised": np.maximum(v_p, 0),
        "receiver 5y (par), uncollateralised": np.maximum(v_r, 0),
        "payer 5y + receiver 3y, no netting (sum)": np.maximum(v_p, 0) + np.maximum(v_h, 0),
        "payer 5y + receiver 3y, netted": np.maximum(v_p + v_h, 0),
        "netted, CSA H=0, MPoR 1m": collateralised_exposure(v_p + v_h, 0.0, 1),
        "netted, CSA H=0, MPoR 3m": collateralised_exposure(v_p + v_h, 0.0, 3),
        "netted, CSA H=50bp, MPoR 1m": collateralised_exposure(v_p + v_h, 0.005, 1),
    }
    print(f"## CVA (unilateral, hazard {HAZARD:.0%}, recovery {RECOVERY:.0%}), bp of notional")
    print("| Netting set / CSA | avg EE (bp) | peak EE (bp) | CVA (bp) |")
    print("|---|---|---|---|")
    curves = {}
    for name, e in sets.items():
        dee = (df * e).mean(axis=0)
        curves[name] = e.mean(axis=0)
        print(f"| {name} | {e.mean()*1e4:.1f} | {e.mean(axis=0).max()*1e4:.1f} | "
              f"{cva(dee, TIMES, HAZARD, RECOVERY)*1e4:.2f} |")

    print("\n## Payer vs receiver at the par rate (CVA as a function of hazard rate)")
    print("| hazard | payer CVA (bp) | receiver CVA (bp) |")
    print("|---|---|---|")
    dee_r = exposure_profile(v_r, df)["dee"]
    for h in (0.005, 0.02, 0.05):
        print(f"| {h:.1%} | {cva(prof['dee'], TIMES, h, RECOVERY)*1e4:.2f} | "
              f"{cva(dee_r, TIMES, h, RECOVERY)*1e4:.2f} |")

    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot(TIMES, prof["ee"] * 1e4, label="EE (undiscounted)")
    ax[0].plot(TIMES, prof["pfe"] * 1e4, label="97.5% PFE")
    ax[0].plot(TIMES, prof["ene"] * 1e4, label="ENE", ls=":")
    ax[0].plot(TIMES, prof["dee"] * 1e4, label="discounted EE (MC)")
    ax[0].plot(TIMES[idx], ref[idx] * 1e4, "k.", label="Jamshidian (reset dates)")
    ax[0].set(title="Par 5y payer swap exposure", xlabel="years", ylabel="bp of notional")
    ax[0].legend()
    for name in ("payer 5y + receiver 3y, no netting (sum)", "payer 5y + receiver 3y, netted",
                 "netted, CSA H=0, MPoR 1m", "netted, CSA H=0, MPoR 3m"):
        ax[1].plot(TIMES, curves[name] * 1e4, label=name.replace("payer 5y + receiver 3y, ", ""))
    ax[1].set(title="Netting and collateral: EE", xlabel="years", ylabel="bp of notional")
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Path(__file__).with_name("exposure_profiles.png"), dpi=130)


if __name__ == "__main__":
    main()
