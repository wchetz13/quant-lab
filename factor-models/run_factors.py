"""Simulation studies for the factor-models README: ``python run_factors.py``.

All data are synthetic with known parameters, so each table shows how an estimator behaves
against the truth rather than any claim about a real market.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy import stats

from factors import (
    ar1_noise, estimate_betas, fama_macbeth, grs_test, newey_west_cov, ols,
    simulate_factor_market,
)

HERE = Path(__file__).parent


def se_coverage(n_sim: int = 1000, T: int = 250) -> dict[str, dict[str, float]]:
    """95% CI coverage of a slope when regressor and error are AR(1) with ARCH noise."""
    out: dict[str, dict[str, float]] = {}
    for rho in (0.0, 0.5, 0.8):
        rng = np.random.default_rng(int(rho * 10) + 1)
        hit = {"classical": 0, "White": 0, "Newey-West": 0}
        for _ in range(n_sim):
            x = ar1_noise(T, rho, 0.0, rng)
            u = ar1_noise(T, rho, 0.4, rng)
            r = ols(1.0 + 0.5 * x + u, x)
            Z = np.column_stack([np.ones(T), x])
            se_w = np.sqrt(newey_west_cov(Z, r.resid, 0)[1, 1])
            b = r.coef[1] - 0.5
            hit["classical"] += abs(b) < 1.96 * r.se_classical[1]
            hit["White"] += abs(b) < 1.96 * se_w
            hit["Newey-West"] += abs(b) < 1.96 * r.se_hac[1]
        out[f"{rho}"] = {k: v / n_sim for k, v in hit.items()}
    return out


def grs_size_power(n_sim: int = 600, T: int = 120) -> list[tuple]:
    """Rejection rates at 5% of the exact GRS F test and the asymptotic chi-square Wald test."""
    rows = []
    for N in (5, 10, 25, 50, 90):
        rej = {"F": [0, 0], "chi2": [0, 0]}
        for s in range(n_sim):
            for j, alpha in enumerate((0.0, 0.002)):
                m = simulate_factor_market(T, N, [0.006], [0.045], alphas=np.full(N, alpha),
                                           seed=10_000 * N + 2 * s + j)
                g = grs_test(m.returns, m.factors)
                wald = g.statistic * N * T / (T - N - 1)
                rej["F"][j] += g.pvalue < 0.05
                rej["chi2"][j] += stats.chi2.sf(wald, N) < 0.05
        rows.append((N, *(rej[k][j] / n_sim for k in ("F", "chi2") for j in (0, 1))))
    return rows


def errors_in_variables(n_sim: int = 300, N: int = 50, T2: int = 600) -> list[tuple]:
    """Fama-MacBeth premium when betas are estimated with T1 months of first-pass data."""
    rows = []
    true_premium = 0.006
    for T1 in (24, 60, 120, 600):
        g = np.empty(n_sim)
        for s in range(n_sim):
            m = simulate_factor_market(T1 + T2, N, [true_premium], [0.045], idio_vol=0.04, seed=77 * T1 + s)
            b_hat = estimate_betas(m.returns[:T1], m.factors[:T1])
            g[s] = fama_macbeth(m.returns[T1:], b_hat).gamma[1]
        rows.append((T1, g.mean(), g.std(ddof=1)))
    return rows


def main() -> None:
    print("## 95% CI coverage of a regression slope (AR(1) regressor and AR(1)-ARCH error, T=250)")
    cov = se_coverage()
    print("| rho | classical | White | Newey-West |\n|---|---|---|---|")
    for rho, d in cov.items():
        print(f"| {rho} | {d['classical']:.3f} | {d['White']:.3f} | {d['Newey-West']:.3f} |")

    print("\n## GRS test, T=120 months, one factor: rejection rate at 5%")
    print("| N assets | F size | F power (alpha=0.2%/mo) | chi2 size | chi2 power |\n|---|---|---|---|---|")
    grs_rows = grs_size_power()
    for N, fs, fp, cs, cp in grs_rows:
        print(f"| {N} | {fs:.3f} | {fp:.3f} | {cs:.3f} | {cp:.3f} |")

    print("\n## Fama-MacBeth premium (true 0.600%/mo) vs first-pass sample length")
    print("| first-pass T1 | mean estimate | sd across sims |\n|---|---|---|")
    eiv = errors_in_variables()
    for T1, m, sd in eiv:
        print(f"| {T1} | {100*m:.3f}% | {100*sd:.3f}% |")

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    rhos = list(cov)
    xs = np.arange(len(rhos))
    for i, k in enumerate(("classical", "White", "Newey-West")):
        ax[0].bar(xs + (i - 1) * 0.27, [cov[r][k] for r in rhos], 0.27, label=k)
    ax[0].axhline(0.95, color="k", lw=0.8, ls="--")
    ax[0].set_ylim(0.6, 1.0); ax[0].set_xticks(xs, [f"rho={r}" for r in rhos])
    ax[0].set_title("Slope CI coverage (nominal 95%)"); ax[0].legend(fontsize=8)
    Ns = [r[0] for r in grs_rows]
    ax[1].plot(Ns, [r[1] for r in grs_rows], "o-", label="exact F")
    ax[1].plot(Ns, [r[3] for r in grs_rows], "s-", label="asymptotic chi2")
    ax[1].axhline(0.05, color="k", lw=0.8, ls="--")
    ax[1].set_xlabel("N test assets (T=120)"); ax[1].set_title("GRS size at 5%"); ax[1].legend(fontsize=8)
    ax[2].plot([r[0] for r in eiv], [100 * r[1] for r in eiv], "o-")
    ax[2].axhline(0.6, color="k", lw=0.8, ls="--", label="true premium")
    ax[2].set_xscale("log"); ax[2].set_xlabel("first-pass months T1")
    ax[2].set_ylabel("estimated premium (%/mo)"); ax[2].set_title("Fama-MacBeth attenuation"); ax[2].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "factor_study.png", dpi=130)


if __name__ == "__main__":
    main()
