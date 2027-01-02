"""Euler risk attribution for portfolio volatility, VaR and Expected Shortfall.

Volatility, VaR and ES are all positively homogeneous of degree one in the weights,
so Euler's theorem splits each one exactly into per-asset contributions:

    R(w) = sum_i w_i * dR/dw_i .

Conventions: ``returns`` are simple period returns, ``w`` are portfolio weights,
the loss is ``L = -w @ r`` and ``alpha`` is the tail probability (0.01 = 99% VaR).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats


@dataclass(frozen=True)
class Attribution:
    """Total risk and its additive per-asset components."""

    total: float
    component: np.ndarray

    @property
    def share(self) -> np.ndarray:
        """Fraction of total risk contributed by each asset."""
        return self.component / self.total


def _check(w: np.ndarray, cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.asarray(w, dtype=float)
    cov = np.asarray(cov, dtype=float)
    if cov.shape != (w.size, w.size):
        raise ValueError("cov must be (n, n) matching w")
    return w, cov


def volatility_attribution(w: np.ndarray, cov: np.ndarray) -> Attribution:
    """Component volatilities ``w_i (Sigma w)_i / sigma_p``; they sum to ``sigma_p``."""
    w, cov = _check(w, cov)
    sigma = float(np.sqrt(w @ cov @ w))
    return Attribution(sigma, w * (cov @ w) / sigma)


def gaussian_attribution(
    w: np.ndarray, mu: np.ndarray, cov: np.ndarray, alpha: float = 0.01, kind: str = "es"
) -> Attribution:
    """Closed-form Gaussian VaR or ES with Euler components.

    With ``z = Phi^{-1}(1 - alpha)``: ``VaR = -w.mu + z sigma_p`` and
    ``ES = -w.mu + sigma_p * phi(z) / alpha``. The marginal effect of asset ``i`` is
    ``-mu_i + k (Sigma w)_i / sigma_p`` with ``k`` the matching multiplier.
    """
    w, cov = _check(w, cov)
    mu = np.asarray(mu, dtype=float)
    z = stats.norm.ppf(1 - alpha)
    k = z if kind == "var" else stats.norm.pdf(z) / alpha
    if kind not in ("var", "es"):
        raise ValueError("kind must be 'var' or 'es'")
    sigma = float(np.sqrt(w @ cov @ w))
    comp = -w * mu + k * w * (cov @ w) / sigma
    return Attribution(float(comp.sum()), comp)


def historical_es_attribution(w: np.ndarray, returns: np.ndarray, alpha: float = 0.01) -> Attribution:
    """Scenario ES and its exact Euler components ``E[-w_i r_i | L >= VaR]``.

    The average is over the ``ceil(alpha * n)`` worst scenarios, so the components
    sum to the empirical ES to machine precision.
    """
    w = np.asarray(w, dtype=float)
    returns = np.asarray(returns, dtype=float)
    loss = -returns @ w
    m = max(int(np.ceil(alpha * loss.size)), 1)
    tail = np.argsort(loss)[-m:]
    comp = -(returns[tail] * w).mean(axis=0)
    return Attribution(float(loss[tail].mean()), comp)


def historical_var_attribution(
    w: np.ndarray, returns: np.ndarray, alpha: float = 0.01, bandwidth: float = 0.25
) -> Attribution:
    """Scenario VaR with kernel-smoothed Euler components ``E[-w_i r_i | L = VaR]``.

    Conditioning on a single scenario is pure noise, so the conditional mean uses the
    scenarios whose loss rank lies within ``bandwidth * alpha`` of the VaR rank
    (a boxcar kernel). The components then sum to the window-average loss, which is
    within a small error of the VaR; the total reported is the window-average loss so
    the decomposition is exactly additive.
    """
    w = np.asarray(w, dtype=float)
    returns = np.asarray(returns, dtype=float)
    loss = -returns @ w
    n = loss.size
    order = np.argsort(loss)
    centre = int(np.ceil((1 - alpha) * n))
    half = max(int(bandwidth * alpha * n), 1)
    window = order[max(centre - half, 0) : min(centre + half, n)]
    comp = -(returns[window] * w).mean(axis=0)
    return Attribution(float(loss[window].mean()), comp)


def cornish_fisher_var(w: np.ndarray, returns: np.ndarray, alpha: float = 0.01) -> float:
    """Cornish-Fisher VaR using the sample skewness and excess kurtosis of the P&L."""
    pnl = np.asarray(returns, dtype=float) @ np.asarray(w, dtype=float)
    z = stats.norm.ppf(alpha)
    s, k = stats.skew(pnl), stats.kurtosis(pnl)
    zcf = z + (z**2 - 1) * s / 6 + (z**3 - 3 * z) * k / 24 - (2 * z**3 - 5 * z) * s**2 / 36
    return float(-(pnl.mean() + zcf * pnl.std(ddof=1)))


def diversification_ratio(w: np.ndarray, cov: np.ndarray) -> float:
    """Weighted average asset volatility over portfolio volatility (>= 1)."""
    w, cov = _check(w, cov)
    return float(w @ np.sqrt(np.diag(cov)) / np.sqrt(w @ cov @ w))


def simulate_student_t(
    mu: np.ndarray, cov: np.ndarray, df: float, n: int, seed: int = 0
) -> np.ndarray:
    """Multivariate Student-t returns with mean ``mu`` and covariance ``cov`` (df > 2)."""
    rng = np.random.default_rng(seed)
    chol = np.linalg.cholesky(np.asarray(cov, dtype=float) * (df - 2) / df)
    z = rng.standard_normal((n, chol.shape[0])) @ chol.T
    g = rng.chisquare(df, size=(n, 1)) / df
    return np.asarray(mu) + z / np.sqrt(g)
