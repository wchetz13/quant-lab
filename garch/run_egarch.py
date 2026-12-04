"""EGARCH vs GJR-GARCH: in-sample fit and multi-horizon out-of-sample variance forecasts.

Reproduces the tables and figure in the README section "EGARCH and multi-horizon evaluation":
``python run_egarch.py``. Two synthetic data-generating processes (GJR-t and EGARCH-t) so that
each model is evaluated once correctly specified and once misspecified.
"""

from __future__ import annotations

import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from egarch import fit_egarch, simulate_egarch
from garch import diebold_mariano, ewma_forecasts, fit_garch, qlike_loss, rolling_variance_forecasts, simulate_gjr
from multihorizon import flat_multihorizon, realised_cumulative, rolling_multihorizon

N, START = 4000, 2000
HORIZONS = [1, 5, 10, 22]
DGPS = {
    "GJR-t DGP": lambda: simulate_gjr(N, seed=21, omega=0.02, alpha=0.03, gamma=0.10, beta=0.88, nu=7.0)[0],
    "EGARCH-t DGP": lambda: simulate_egarch(N, seed=21)[0],
}


def evaluate(r: np.ndarray) -> dict[str, dict[int, np.ndarray]]:
    """Cumulative h-day forecasts for every forecaster."""
    out: dict[str, dict[int, np.ndarray]] = {}
    out["Rolling 250d"] = flat_multihorizon(rolling_variance_forecasts(r, 250), HORIZONS)
    out["EWMA 0.94"] = flat_multihorizon(ewma_forecasts(r), HORIZONS)
    out["GJR-t"] = rolling_multihorizon(r, START, HORIZONS, "gjr", dist="t")
    out["EGARCH-t"] = rolling_multihorizon(r, START, HORIZONS, "egarch", dist="t")
    return out


def main() -> None:
    t0 = time.time()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=False)
    for ax, (dgp, make) in zip(axes, DGPS.items()):
        r = make()
        print(f"\n## {dgp}")
        print("In-sample fit (first 2000 obs):")
        print("| Model | loglik | BIC | persistence / beta | leverage term |")
        print("|---|---|---|---|---|")
        g = fit_garch(r[:START], leverage=True, dist="t")
        e = fit_egarch(r[:START], dist="t")
        print(f"| GJR-t | {g.loglik:.1f} | {g.bic:.1f} | {g.persistence:.3f} | gamma = {g.gamma:.3f} |")
        print(f"| EGARCH-t | {e.loglik:.1f} | {e.bic:.1f} | {e.beta:.3f} | gamma = {e.gamma:.3f} |")

        fc = evaluate(r)
        print("\nMean QLIKE of the cumulative h-day variance forecast (lower is better); "
              "DM p-value vs GJR-t in brackets:")
        print("| Forecaster | " + " | ".join(f"h={h}" for h in HORIZONS) + " |")
        print("|---|" + "---|" * len(HORIZONS))
        real = {h: realised_cumulative(r, h) for h in HORIZONS}
        losses: dict[str, dict[int, np.ndarray]] = {}
        for name, d in fc.items():
            losses[name] = {}
            for h in HORIZONS:
                ok = np.arange(START, N - h + 1)
                losses[name][h] = qlike_loss(d[h][ok], real[h][ok])
        for name in fc:
            cells = []
            for h in HORIZONS:
                m = losses[name][h].mean()
                if name == "GJR-t":
                    cells.append(f"{m:.4f}")
                else:
                    p = diebold_mariano(losses[name][h], losses["GJR-t"][h], lags=max(5, 2 * h))[1]
                    cells.append(f"{m:.4f} ({p:.2f})")
            print(f"| {name} | " + " | ".join(cells) + " |")
        print("\nBias: mean realised / mean forecast (1 = unbiased):")
        for name in fc:
            ratios = []
            for h in HORIZONS:
                ok = np.arange(START, N - h + 1)
                ratios.append(f"{real[h][ok].mean() / fc[name][h][ok].mean():.3f}")
            print(f"  {name}: " + ", ".join(ratios))

        for name, style in [("Rolling 250d", ":"), ("EWMA 0.94", "--"), ("GJR-t", "-"), ("EGARCH-t", "-")]:
            rel = [losses[name][h].mean() / losses["GJR-t"][h].mean() for h in HORIZONS]
            ax.plot(HORIZONS, rel, style, marker="o", label=name)
        ax.axhline(1.0, color="0.6", lw=0.8)
        ax.set_title(dgp)
        ax.set_xlabel("horizon h (days)")
        ax.set_ylabel("QLIKE relative to GJR-t")
        ax.grid(alpha=0.3)
    axes[0].legend(frameon=False)
    fig.tight_layout()
    out = Path(__file__).with_name("egarch_horizons.png")
    fig.savefig(out, dpi=130)
    print(f"\nwrote {out.name}; {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
