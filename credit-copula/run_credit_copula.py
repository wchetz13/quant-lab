"""Reproduce every table and the figure in the README."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import credit_copula as cc

P, RHO, LGD, NU = 0.05, 0.30, 0.6, 4.0
TRANCHES = [cc.Tranche(0, 0.03), cc.Tranche(0.03, 0.07), cc.Tranche(0.07, 0.10),
            cc.Tranche(0.10, 0.15), cc.Tranche(0.15, 0.30)]
N_SIMS = 2_000_000


def main() -> None:
    # 1. finite pool vs LHP
    print("## Finite pool vs large-pool limit (rho=0.30, p=5%): 99.9% default fraction")
    print("| n | exact finite pool | LHP |\n|---|---|---|")
    lhp999 = cc.lhp_quantile(0.999, P, RHO)
    for n in (25, 100, 500, 2000):
        cdf = np.cumsum(cc.finite_pool_pmf(n, P, RHO, n_nodes=300))
        print(f"| {n} | {np.searchsorted(cdf, 0.999) / n:.4f} | {lhp999:.4f} |")

    # 2. Gaussian vs t tails at identical marginal PD and latent correlation
    g = cc.simulate_lhp_losses(P, RHO, N_SIMS, "gaussian", seed=1)
    t = cc.simulate_lhp_losses(P, RHO, N_SIMS, "t", nu=NU, seed=2)
    print(f"\n## Loss-fraction quantiles (LHP, p={P}, rho={RHO}, t nu={NU:g}, {N_SIMS:,} draws)")
    print("| q | Gaussian | t copula |\n|---|---|---|")
    for q in (0.5, 0.9, 0.99, 0.999):
        print(f"| {q} | {np.quantile(g, q):.4f} | {np.quantile(t, q):.4f} |")
    print(f"| mean | {g.mean():.4f} | {t.mean():.4f} |")
    print(f"\nlower tail dependence of the t copula: {cc.tail_dependence_t(RHO, NU):.4f}")

    # 3. tranche expected losses and base correlation smile
    el_g = [cc.tranche_expected_loss_mc(g * LGD, tr) for tr in TRANCHES]
    el_t = [cc.tranche_expected_loss_mc(t * LGD, tr) for tr in TRANCHES]
    el_a = [cc.tranche_expected_loss_lhp(tr, P, RHO, LGD) for tr in TRANCHES]
    bc_t = cc.base_correlations(el_t, TRANCHES, P, LGD)
    print(f"\n## Tranche expected loss (% of tranche notional), LGD={LGD}")
    print("| Tranche | Gaussian (quadrature) | Gaussian (MC) | t copula (MC) | t-implied Gaussian base corr |")
    print("|---|---|---|---|---|")
    for tr, a, b, c, bc in zip(TRANCHES, el_a, el_g, el_t, bc_t):
        print(f"| {tr.attach:.0%}-{tr.detach:.0%} | {a:.2%} | {b:.2%} | {c:.2%} | {bc:.3f} |")

    # figure
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.2))
    x = np.linspace(0.0005, 0.6, 600)
    ax[0].plot(x, cc.lhp_cdf(x, P, RHO), label="Gaussian LHP (closed form)")
    ax[0].plot(np.sort(t)[:: N_SIMS // 2000], np.linspace(0, 1, 2000, endpoint=False), "--", label=f"t copula, nu={NU:g} (MC)")
    ax[0].set(xlim=(0, 0.6), xlabel="portfolio default fraction", ylabel="CDF", title="Loss distribution, same p and rho")
    ax[0].legend()
    for r in (0.05, 0.30, 0.60):
        ax[1].plot(x, [float(cc.lhp_cdf(v, P, r)) for v in x], label=f"rho={r}")
    ax[1].set(xlim=(0, 0.5), xlabel="portfolio default fraction", title="Correlation fattens the tail")
    ax[1].legend()
    ax[2].plot([tr.detach for tr in TRANCHES], bc_t, "o-", label="implied by t-copula prices")
    ax[2].axhline(RHO, color="grey", ls=":", label="latent rho of the t model")
    ax[2].set(xlabel="detachment point", ylabel="Gaussian base correlation", title="Base correlation skew")
    ax[2].legend()
    fig.tight_layout()
    fig.savefig("credit_copula.png", dpi=130)


if __name__ == "__main__":
    main()
