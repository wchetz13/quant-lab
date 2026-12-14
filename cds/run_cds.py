"""Reproduce the README tables and figure: python run_cds.py"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import cds

TENORS = np.array([1.0, 3.0, 5.0, 7.0, 10.0])
SPREADS_BP = np.array([60.0, 90.0, 120.0, 140.0, 160.0])
R, REC = 0.03, 0.40


def main() -> None:
    spreads = SPREADS_BP / 1e4
    curve = cds.bootstrap(TENORS, spreads, R, REC)

    print("| Tenor | Par spread (bp) | Forward hazard | Credit triangle | Q(T) | Repriced (bp) |")
    print("|---|---|---|---|---|---|")
    for T, s, lam in zip(TENORS, spreads, curve.hazards):
        rep = cds.par_spread(curve, R, T, REC) * 1e4
        print(
            f"| {T:g}y | {s * 1e4:.1f} | {lam:.4%} | {cds.credit_triangle(s, REC):.4%} | "
            f"{float(curve.survival(T)):.4f} | {rep:.4f} |"
        )

    print("\n5y contract at standard coupons (buyer pays, % of notional):")
    for c in (0.01, 0.05):
        print(f"  {c * 1e4:.0f} bp coupon: upfront {cds.upfront(curve, R, 5.0, REC, c):+.4%}")
    print(f"  5y risky annuity {cds.risky_annuity(curve, R, 5.0):.4f} vs riskless {sum(0.25 * np.exp(-R * np.arange(1, 21) / 4)):.4f}")
    print(f"  5y CS01 on a 100 bp coupon, per 1 bp parallel move: {cds.cs01(TENORS, spreads, R, REC, 5.0, 0.01):.6f} of notional")

    print("\nRecovery sensitivity (same quotes):")
    print("| Recovery | 1y hazard | 5y fwd hazard | 10y fwd hazard | Q(10y) |")
    print("|---|---|---|---|---|")
    for rec in (0.2, 0.4, 0.6):
        c = cds.bootstrap(TENORS, spreads, R, rec)
        print(f"| {rec:.0%} | {c.hazards[0]:.3%} | {c.hazards[2]:.3%} | {c.hazards[4]:.3%} | {float(c.survival(10.0)):.4f} |")

    t = np.linspace(0, 10, 400)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].step(np.concatenate(([0], TENORS)), np.concatenate((curve.hazards[:1], curve.hazards)) * 1e4, where="pre", lw=1.8)
    axes[0].plot(TENORS, spreads / (1 - REC) * 1e4, "o--", color="0.5", label="credit triangle (par spread / (1-R))")
    axes[0].set_xlabel("maturity (years)")
    axes[0].set_ylabel("hazard rate (bp)")
    axes[0].set_title("Bootstrapped forward hazard rates")
    axes[0].legend(fontsize=8)
    for rec in (0.2, 0.4, 0.6):
        c = cds.bootstrap(TENORS, spreads, R, rec)
        axes[1].plot(t, c.survival(t), label=f"R = {rec:.0%}")
    axes[1].set_xlabel("maturity (years)")
    axes[1].set_ylabel("survival probability Q(t)")
    axes[1].set_title("Survival curves, same spread quotes")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig("cds_curve.png", dpi=130)


if __name__ == "__main__":
    main()
