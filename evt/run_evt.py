"""Reproduce the README tables and figure: python run_evt.py"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import evt

NU, N, REPS, SEED = 3.0, 1000, 500, 0
ALPHAS = (0.01, 0.001)


def tail_study() -> dict[float, dict[str, np.ndarray]]:
    """Estimate VaR/ES of an i.i.d. t_3 loss from N draws, REPS times; return log(est/true)."""
    rng = np.random.default_rng(SEED)
    out: dict[float, dict[str, np.ndarray]] = {a: {} for a in ALPHAS}
    est = {a: {k: [] for k in ("Hist VaR", "Gauss VaR", "EVT VaR", "Hist ES", "Gauss ES", "EVT ES")} for a in ALPHAS}
    for _ in range(REPS):
        x = rng.standard_t(NU, N)
        fit = evt.fit_pot(x, 0.95)
        for a in ALPHAS:
            hv, he = evt.historical_var_es(x, a)
            gv, ge = evt.gaussian_var_es(x, a)
            e = est[a]
            e["Hist VaR"].append(hv); e["Hist ES"].append(he)
            e["Gauss VaR"].append(gv); e["Gauss ES"].append(ge)
            e["EVT VaR"].append(evt.gpd_var(fit, a)); e["EVT ES"].append(evt.gpd_es(fit, a))
    for a in ALPHAS:
        tv, te = evt.student_t_var_es(a, NU)
        for k, v in est[a].items():
            out[a][k] = np.log(np.array(v) / (tv if "VaR" in k else te))
    return out


def main() -> None:
    study = tail_study()
    print(f"Study 1: t_{NU:.0f} losses, n={N}, {REPS} replications; true xi = {1/NU:.3f}")
    for a in ALPHAS:
        tv, te = evt.student_t_var_es(a, NU)
        print(f"\nalpha={a}: true VaR {tv:.2f}, true ES {te:.2f}")
        print("| Estimator | VaR median ratio | VaR RMSE(log) | ES median ratio | ES RMSE(log) |")
        print("|---|---|---|---|---|")
        for name, key in (("Historical", "Hist"), ("Gaussian", "Gauss"), ("GPD (POT, q=95%)", "EVT")):
            v, e = study[a][f"{key} VaR"], study[a][f"{key} ES"]
            print(
                f"| {name} | {np.exp(np.median(v)):.2f} | {np.sqrt(np.mean(v**2)):.2f} | "
                f"{np.exp(np.median(e)):.2f} | {np.sqrt(np.mean(e**2)):.2f} |"
            )

    # Study 2: rolling out-of-sample backtest on GARCH-t data
    n, window = 4500, 1000
    r = evt.simulate_garch_t(n, nu=4.0, seed=3)
    realised = r[window:]
    print(f"\nStudy 2: GARCH(1,1)-t4, {len(realised)} out-of-sample days, window {window}")
    print("| alpha | Model | Violations | Expected | Rate | Kupiec p |")
    print("|---|---|---|---|---|---|")
    fc_store = {}
    for a in (0.01, 0.005):
        fc = evt.rolling_forecasts(r, window, a)
        fc_store[a] = fc
        for name, var in fc.items():
            x = int(np.sum(realised < -var))
            print(f"| {a:.1%} | {name} | {x} | {a*len(realised):.0f} | {x/len(realised):.2%} | {evt.kupiec_pvalue(x, len(realised), a):.3f} |")

    # Figure
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    a = 0.001
    labels = ["Hist VaR", "Gauss VaR", "EVT VaR"]
    axes[0].boxplot([study[a][k] for k in labels], tick_labels=["Historical", "Gaussian", "GPD"], showfliers=False)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_ylabel("log(estimated / true 99.9% VaR)")
    axes[0].set_title(f"99.9% VaR error, t$_{{{NU:.0f}}}$ losses, n={N}")

    x = np.random.default_rng(1).standard_t(NU, 20000)
    k = np.arange(50, 2000, 10)
    axes[1].plot(k, [evt.hill_estimator(x, int(j)) for j in k], color="C0", label="Hill")
    axes[1].axhline(1 / NU, color="C3", ls="--", label=r"true $\xi = 1/3$")
    axes[1].set_xlabel("k (number of upper order statistics)")
    axes[1].set_ylabel(r"$\hat\xi$")
    axes[1].set_title("Hill plot, 20,000 t$_3$ draws")
    axes[1].legend()

    t = np.arange(len(realised))
    fc = fc_store[0.005]
    axes[2].plot(t, -realised, lw=0.4, color="0.6", label="loss")
    axes[2].plot(t, fc["Gaussian"], color="C1", lw=1, label="Gaussian VaR")
    axes[2].plot(t, fc["Cond. EVT"], color="C3", lw=1, label="Cond. EVT VaR")
    axes[2].set_title("99.5% VaR forecasts")
    axes[2].set_xlabel("out-of-sample day")
    axes[2].set_xlim(0, 1500)
    axes[2].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig("evt.png", dpi=130)


if __name__ == "__main__":
    main()
