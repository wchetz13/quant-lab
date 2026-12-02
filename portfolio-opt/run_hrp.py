"""Hierarchical risk parity vs covariance-inverting allocators on a 12-asset block-correlated universe.

All data are synthetic. Each trial draws `obs` returns from a known covariance, estimates the covariance,
builds weights, and scores them with the TRUE covariance (true portfolio volatility, true risk concentration).
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hrp import hrp_weights, inverse_variance_weights
from portfolio_opt import ledoit_wolf_identity, min_variance, risk_contributions, risk_parity

N_PER_BLOCK, N_BLOCKS = 4, 3
N = N_PER_BLOCK * N_BLOCKS
BLOCK_VOL = [0.18, 0.10, 0.05]  # equity-like, credit-like, rates-like
RHO_IN, RHO_OUT = 0.75, 0.15


def true_cov(seed: int = 5) -> np.ndarray:
    """Block-correlated covariance with idiosyncratic heterogeneity in vols and correlations."""
    rng = np.random.default_rng(seed)
    vol = np.concatenate([v * rng.uniform(0.7, 1.3, N_PER_BLOCK) for v in BLOCK_VOL])
    corr = np.full((N, N), RHO_OUT)
    for b in range(N_BLOCKS):
        s = slice(b * N_PER_BLOCK, (b + 1) * N_PER_BLOCK)
        corr[s, s] = RHO_IN
    noise = rng.uniform(-0.08, 0.08, (N, N))
    corr = np.clip(corr + (noise + noise.T) / 2, -0.95, 0.95)
    np.fill_diagonal(corr, 1.0)
    w, v = np.linalg.eigh(corr)  # guarantee positive definiteness
    corr = v @ np.diag(np.maximum(w, 0.05)) @ v.T
    d = np.sqrt(np.diag(corr))
    corr = corr / np.outer(d, d)
    return corr * np.outer(vol, vol)


def strategies(sample: np.ndarray) -> dict[str, np.ndarray]:
    lw, _ = ledoit_wolf_identity(sample)
    return {
        "Min variance (sample)": min_variance(np.cov(sample.T) * 12),
        "Min variance (Ledoit-Wolf)": min_variance(lw * 12),
        "Min variance (long-only)": min_variance(np.cov(sample.T) * 12, long_only=True),
        "Risk parity": risk_parity(np.cov(sample.T) * 12, tol=1e-8, max_iter=500),
        "Inverse variance": inverse_variance_weights(np.cov(sample.T) * 12),
        "HRP": hrp_weights(np.cov(sample.T) * 12),
        "Equal weight": np.full(N, 1.0 / N),
    }


def study(cov: np.ndarray, obs: int, n_trials: int = 1000, seed: int = 21) -> dict[str, dict[str, np.ndarray]]:
    rng = np.random.default_rng(seed)
    out: dict[str, dict[str, list[float]]] = {}
    for _ in range(n_trials):
        x = rng.multivariate_normal(np.zeros(N), cov / 12, size=obs)
        for name, w in strategies(x).items():
            rec = out.setdefault(name, {"vol": [], "maxw": [], "short": [], "erc": []})
            rec["vol"].append(float(np.sqrt(w @ cov @ w)))
            rec["maxw"].append(float(np.abs(w).max()))
            rec["short"].append(float(np.minimum(w, 0).sum()))
            rc = risk_contributions(w, cov)
            rec["erc"].append(float(np.abs(rc - 1.0 / N).sum()))  # L1 distance from equal risk contribution
    return {k: {m: np.array(v) for m, v in d.items()} for k, d in out.items()}


def report(res: dict, obs: int) -> None:
    print(f"\n{obs} monthly observations, {N} assets (observations/assets = {obs / N:.1f})")
    print("strategy | mean true vol % | 95th pct vol % | mean max |w| % | mean short % | mean L1 risk-contrib gap")
    for k, d in res.items():
        print(
            f"{k} | {100 * d['vol'].mean():.2f} | {100 * np.percentile(d['vol'], 95):.2f} | "
            f"{100 * d['maxw'].mean():.1f} | {100 * abs(d['short'].mean()):.1f} | {d['erc'].mean():.3f}"
        )


def figure(cov: np.ndarray, results: dict[int, dict]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    names = list(next(iter(results.values())).keys())
    colors = plt.cm.tab10(np.arange(len(names)))
    ax = axes[0]
    im = ax.imshow(cov / np.sqrt(np.outer(np.diag(cov), np.diag(cov))), cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_title("True correlation (3 blocks of 4)")
    fig.colorbar(im, ax=ax, fraction=0.046)
    for ax, (obs, res) in zip(axes[1:], results.items()):
        y = np.arange(len(names))
        mean = np.array([res[n]["vol"].mean() * 100 for n in names])
        lo = np.array([np.percentile(res[n]["vol"], 5) * 100 for n in names])
        hi = np.array([np.percentile(res[n]["vol"], 95) * 100 for n in names])
        ax.barh(y, mean, color=colors, alpha=0.75, xerr=[np.maximum(mean - lo, 0), np.maximum(hi - mean, 0)], capsize=3)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=8)
        ax.invert_yaxis()
        ax.set_xlabel("true volatility, mean and 5th-95th pct (%)")
        ax.set_title(f"{obs} monthly observations, {N} assets")
    fig.tight_layout()
    fig.savefig("hrp.png", dpi=130)


def main() -> None:
    cov = true_cov()
    w_true = min_variance(cov)
    print(f"True-covariance min-variance vol = {100 * np.sqrt(w_true @ cov @ w_true):.2f}%")
    print(f"True-covariance HRP vol = {100 * np.sqrt(hrp_weights(cov) @ cov @ hrp_weights(cov)):.2f}%")
    results = {}
    for obs in (24, 120):
        results[obs] = study(cov, obs)
        report(results[obs], obs)
    figure(cov, results)


if __name__ == "__main__":
    main()
