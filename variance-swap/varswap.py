"""Variance swaps and model-free variance replication.

A variance swap pays ``N_var * (RV - K_var)`` at expiry, where ``RV`` is the annualised realised
variance of log returns. Its fair strike is model-free: because

    ln(S_T / F) = (S_T - F) / F - int_0^F (K - S_T)^+ / K^2 dK - int_F^inf (S_T - K)^+ / K^2 dK,

a static strip of out-of-the-money options with weights 1 / K^2 replicates the log contract, and

    K_var = -(2 / T) E^Q[ln(S_T / F)] = (2 / T) e^{rT} int OTM(K) / K^2 dK.

This module implements the continuous replication integral, the discrete CBOE VIX-style
estimator, the exact fair variance under Heston, and the jump gap between replicated and
realised variance under a Merton model.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.stats import norm

FloatArray = NDArray[np.float64]


def forward(spot: float, r: float, q: float, T: float) -> float:
    """Forward price ``S e^{(r - q) T}``."""
    return spot * np.exp((r - q) * T)


def bs_otm_price(F: float, K: ArrayLike, T: float, r: float, sigma: ArrayLike) -> FloatArray:
    """Undiscounted-forward Black price of the out-of-the-money option at each strike.

    Puts for ``K < F`` and calls for ``K >= F``, discounted at ``r``. ``sigma`` may be a scalar
    or an array of implied volatilities, one per strike.
    """
    K = np.atleast_1d(np.asarray(K, dtype=float))
    sigma = np.broadcast_to(np.asarray(sigma, dtype=float), K.shape)
    sd = sigma * np.sqrt(T)
    d1 = (np.log(F / K) + 0.5 * sd**2) / sd
    d2 = d1 - sd
    call = F * norm.cdf(d1) - K * norm.cdf(d2)
    put = K * norm.cdf(-d2) - F * norm.cdf(-d1)
    return np.exp(-r * T) * np.where(K >= F, call, put)


def replicate_fair_variance(strikes: ArrayLike, otm_prices: ArrayLike, F: float, T: float, r: float) -> float:
    """Fair variance from a strip of OTM option prices, integrating 1/K^2 weights by trapezoid.

    ``strikes`` need not be uniform. The strip is treated as the whole of the integral, so any
    mass beyond the first and last strike is dropped (the truncation error).
    """
    K = np.asarray(strikes, dtype=float)
    Q = np.asarray(otm_prices, dtype=float)
    if K.ndim != 1 or K.shape != Q.shape or len(K) < 2 or np.any(np.diff(K) <= 0):
        raise ValueError("strikes must be strictly increasing, with one OTM price per strike")
    return float(2.0 / T * np.exp(r * T) * np.trapezoid(Q / K**2, K))


def cboe_fair_variance(strikes: ArrayLike, otm_prices: ArrayLike, F: float, T: float, r: float) -> float:
    """Discrete VIX-style estimator (CBOE white paper).

    Uses the midpoint strike spacing ``dK_i = (K_{i+1} - K_{i-1}) / 2`` (one-sided at the ends)
    and a first-order correction for ``K0``, the largest strike at or below the forward:

        sigma^2 = (2 / T) sum_i dK_i / K_i^2 e^{rT} Q(K_i) - (1 / T) (F / K0 - 1)^2.

    ``otm_prices`` holds puts below ``K0`` and calls above; the two quotes at ``K0`` are
    averaged by passing the mean of the put and call there.
    """
    K = np.asarray(strikes, dtype=float)
    Q = np.asarray(otm_prices, dtype=float)
    if K.ndim != 1 or K.shape != Q.shape or len(K) < 3 or np.any(np.diff(K) <= 0):
        raise ValueError("need >= 3 strictly increasing strikes with one OTM price each")
    if not K[0] < F:
        raise ValueError("strip must start below the forward")
    dK = np.empty_like(K)
    dK[1:-1] = (K[2:] - K[:-2]) / 2
    dK[0], dK[-1] = K[1] - K[0], K[-1] - K[-2]
    K0 = K[K <= F].max()
    total = 2.0 / T * np.exp(r * T) * np.sum(dK / K**2 * Q)
    return float(total - (F / K0 - 1.0) ** 2 / T)


def heston_fair_variance(v0: float, kappa: float, theta: float, T: float) -> float:
    """Exact ``(1/T) E[int_0^T v_t dt]`` under Heston, the fair variance without jumps."""
    return float(theta + (v0 - theta) * (1 - np.exp(-kappa * T)) / (kappa * T))


def strike_grid(F: float, T: float, vol: float, n_std: float, spacing: float) -> FloatArray:
    """Strikes covering ``F exp(+- n_std * vol * sqrt(T))``, spaced ``spacing`` apart in level."""
    half = n_std * vol * np.sqrt(T)
    lo, hi = F * np.exp(-half), F * np.exp(half)
    return np.arange(np.floor(lo / spacing) * spacing, hi + spacing, spacing).clip(min=spacing)


def variance_swap_pnl(realised_var: float, strike_var: float, vega_notional: float) -> float:
    """Payoff of a long variance swap, using the market convention ``N_var = vega / (2 sqrt(K))``."""
    n_var = vega_notional / (2.0 * np.sqrt(strike_var))
    return float(n_var * (realised_var - strike_var))


def realised_variance(prices: ArrayLike, periods_per_year: float = 252.0) -> float | FloatArray:
    """Annualised realised variance ``(ppy / n) sum ln(S_i / S_{i-1})^2`` (zero-mean convention)."""
    ret = np.diff(np.log(np.asarray(prices, dtype=float)), axis=-1)
    return periods_per_year * np.mean(ret**2, axis=-1)


@dataclass(frozen=True)
class MertonJumps:
    """Merton jump-diffusion: volatility ``sigma``, jump intensity ``lam``, log-jump ~ N(mu_j, delta^2)."""

    sigma: float
    lam: float
    mu_j: float
    delta: float

    @property
    def kappa(self) -> float:
        """Mean relative jump size ``E[e^J] - 1``."""
        return float(np.exp(self.mu_j + 0.5 * self.delta**2) - 1.0)

    @property
    def realised_variance(self) -> float:
        """Annualised expected quadratic variation of ``ln S``: ``sigma^2 + lam E[J^2]``."""
        return self.sigma**2 + self.lam * (self.mu_j**2 + self.delta**2)

    @property
    def replicated_variance(self) -> float:
        """Fair strike from log-contract replication: ``sigma^2 + 2 lam (kappa - mu_j)``."""
        return self.sigma**2 + 2.0 * self.lam * (self.kappa - self.mu_j)

    def simulate_log_returns(self, T: float, n_steps: int, n_paths: int, seed: int | None = None) -> FloatArray:
        """Log-return increments, drift-compensated so ``S`` is a martingale (``r = q = 0``)."""
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        drift = (-0.5 * self.sigma**2 - self.lam * self.kappa) * dt
        diffusion = self.sigma * np.sqrt(dt) * rng.standard_normal((n_paths, n_steps))
        counts = rng.poisson(self.lam * dt, size=(n_paths, n_steps))
        # Sum of n iid N(mu, delta^2) jumps is N(n mu, n delta^2).
        jumps = counts * self.mu_j + self.delta * np.sqrt(counts) * rng.standard_normal((n_paths, n_steps))
        return drift + diffusion + jumps
