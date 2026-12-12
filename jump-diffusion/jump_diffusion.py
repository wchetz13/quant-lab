"""Merton and Kou jump-diffusion models for European options.

Under the risk-neutral measure the log price is a Levy process,

    ln(S_T / S_0) = (r - q - sigma^2/2 - lam * kappa) T + sigma W_T + sum_{i<=N_T} Y_i,

with N a Poisson process of rate ``lam`` and ``kappa = E[e^Y - 1]`` the compensator that keeps the
discounted price a martingale. The two models differ in the jump size law:

* Merton (1976): ``Y ~ Normal(mu_j, delta_j^2)``.
* Kou (2002): double exponential, ``Y = +Exp(eta1)`` w.p. ``p`` and ``-Exp(eta2)`` w.p. ``1 - p``
  (requires ``eta1 > 1`` so that ``E[e^Y]`` is finite).

Three independent pricers are provided so that they can be checked against each other: Merton's
Poisson-weighted Black-Scholes series, a COS Fourier pricer built on the characteristic function
(works for both models), and exact Monte Carlo.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import exp, lgamma, log

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


# --------------------------------------------------------------------------- Black-Scholes


def bs_price(S: float, K, T: float, r: float, q: float, sigma, is_call: bool = True):
    """Black-Scholes-Merton price; ``K`` and ``sigma`` may be arrays."""
    K = np.asarray(K, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    vol = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q) * T + 0.5 * vol**2) / vol
    d2 = d1 - vol
    df_r, df_q = np.exp(-r * T), np.exp(-q * T)
    if is_call:
        return S * df_q * norm.cdf(d1) - K * df_r * norm.cdf(d2)
    return K * df_r * norm.cdf(-d2) - S * df_q * norm.cdf(-d1)


def implied_vol(price: float, S: float, K: float, T: float, r: float, q: float, is_call: bool = True) -> float:
    """Black-Scholes implied volatility by Brent's method on [1e-6, 5]."""
    f = lambda s: float(bs_price(S, K, T, r, q, s, is_call)) - price  # noqa: E731
    return brentq(f, 1e-6, 5.0, xtol=1e-12)


# --------------------------------------------------------------------------- models


@dataclass(frozen=True)
class MertonParams:
    """Merton model: diffusion vol ``sigma``, jump intensity ``lam``, log-jump ~ N(mu_j, delta_j^2)."""

    sigma: float
    lam: float
    mu_j: float
    delta_j: float

    @property
    def kappa(self) -> float:
        """Mean relative jump size E[e^Y - 1]."""
        return exp(self.mu_j + 0.5 * self.delta_j**2) - 1.0

    def jump_cf(self, u: np.ndarray) -> np.ndarray:
        """Characteristic function E[e^{iuY}] of one jump."""
        return np.exp(1j * u * self.mu_j - 0.5 * self.delta_j**2 * u**2)

    def sample_jumps(self, rng: np.random.Generator, n: np.ndarray) -> np.ndarray:
        """Sum of ``n[k]`` iid jumps for each k (exact: a sum of normals is normal)."""
        return self.mu_j * n + self.delta_j * np.sqrt(n) * rng.standard_normal(n.shape)


@dataclass(frozen=True)
class KouParams:
    """Kou model: up-jump prob ``p``, up/down exponential rates ``eta1 > 1`` and ``eta2 > 0``."""

    sigma: float
    lam: float
    p: float
    eta1: float
    eta2: float

    def __post_init__(self) -> None:
        if self.eta1 <= 1.0 or self.eta2 <= 0.0 or not 0.0 <= self.p <= 1.0:
            raise ValueError("Kou requires eta1 > 1, eta2 > 0 and 0 <= p <= 1")

    @property
    def kappa(self) -> float:
        return self.p * self.eta1 / (self.eta1 - 1.0) + (1.0 - self.p) * self.eta2 / (self.eta2 + 1.0) - 1.0

    def jump_cf(self, u: np.ndarray) -> np.ndarray:
        return self.p * self.eta1 / (self.eta1 - 1j * u) + (1.0 - self.p) * self.eta2 / (self.eta2 + 1j * u)

    def sample_jumps(self, rng: np.random.Generator, n: np.ndarray) -> np.ndarray:
        """Sum of ``n[k]`` iid double-exponential jumps, drawn jump by jump."""
        total = int(n.sum())
        up = rng.random(total) < self.p
        y = np.where(up, rng.exponential(1.0 / self.eta1, total), -rng.exponential(1.0 / self.eta2, total))
        # np.add.reduceat mishandles empty groups, so accumulate with bincount instead.
        idx = np.repeat(np.arange(n.size), n)
        return np.bincount(idx, weights=y, minlength=n.size)


Model = MertonParams | KouParams


def log_cf(u, T: float, r: float, q: float, m: Model) -> np.ndarray:
    """Characteristic function of ln(S_T / S_0) under the risk-neutral measure."""
    u = np.asarray(u, dtype=complex)
    drift = r - q - 0.5 * m.sigma**2 - m.lam * m.kappa
    exponent = 1j * u * drift - 0.5 * m.sigma**2 * u**2 + m.lam * (m.jump_cf(u) - 1.0)
    return np.exp(T * exponent)


# --------------------------------------------------------------------------- pricers


def merton_series(S: float, K, T: float, r: float, q: float, p: MertonParams, is_call: bool = True,
                  n_terms: int = 80):
    """Merton's (1976) series: a Poisson mixture of Black-Scholes prices.

    Conditional on ``n`` jumps the log price is normal with variance ``sigma^2 T + n delta^2`` and
    ``E[S_T | n] = S e^{(r-q-lam kappa)T} (1+kappa)^n``, so the price is
    ``sum_n Pois(n; lam T) BS(S_n, K, T, r, q, sigma_n)`` with ``S_n = S (1+kappa)^n e^{-lam kappa T}``.
    """
    K = np.asarray(K, dtype=float)
    lam_T = p.lam * T
    total = np.zeros_like(K)
    for n in range(n_terms):
        if lam_T > 0:
            w = exp(-lam_T + n * log(lam_T) - lgamma(n + 1))
        else:
            w = 1.0 if n == 0 else 0.0
        sigma_n = np.sqrt(p.sigma**2 + n * p.delta_j**2 / T)
        S_n = S * (1.0 + p.kappa) ** n * exp(-p.lam * p.kappa * T)
        total = total + w * bs_price(S_n, K, T, r, q, sigma_n, is_call)
    return total


def _chi(k, a, b, c, d):
    w = k * np.pi / (b - a)
    return (np.cos(w * (d - a)) * np.exp(d) - np.cos(w * (c - a)) * np.exp(c)
            + w * np.sin(w * (d - a)) * np.exp(d) - w * np.sin(w * (c - a)) * np.exp(c)) / (1 + w**2)


def _psi(k, a, b, c, d):
    w = k * np.pi / (b - a)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (np.sin(w * (d - a)) - np.sin(w * (c - a))) / w
    return np.where(k == 0, d - c, out)


def cos_price(S: float, K, T: float, r: float, q: float, m: Model, is_call: bool = True,
              N: int = 512, L: float = 10.0):
    """COS-method (Fang-Oosterlee) European price for any model with a characteristic function.

    Puts are priced first (bounded payoff) and calls follow from put-call parity. The density of
    ``y = ln(S_T / S_0)`` is truncated to ``[c1 - L w, c1 + L w]`` with ``w = sqrt(c2 + sqrt(c4))``
    built from the exact cumulants of ``y`` (see :func:`cumulants`); ``N`` cosine terms are used.
    The fourth cumulant matters: with only the variance, ``L = 12`` leaves a visible left-tail
    truncation error at short maturities, where the jump component dominates.
    """
    K = np.atleast_1d(np.asarray(K, dtype=float))
    c1, c2, c4 = cumulants(T, r, q, m)
    w = L * np.sqrt(c2 + np.sqrt(c4))
    a, b = c1 - w, c1 + w
    k = np.arange(N)
    u = k * np.pi / (b - a)
    phi = log_cf(u, T, r, q, m)
    out = np.empty_like(K)
    for i, Ki in enumerate(K):
        # (K - S e^y)^+ = K - S e^y on y < ln(K/S), zero above
        hi = min(max(np.log(Ki / S), a), b)
        lo = a
        vk = 2.0 / (b - a) * (Ki * _psi(k, a, b, lo, hi) - S * _chi(k, a, b, lo, hi))
        terms = np.real(phi * np.exp(-1j * u * a)) * vk
        terms[0] *= 0.5
        put = exp(-r * T) * terms.sum()
        out[i] = put
    if is_call:
        out = out + S * exp(-q * T) - K * exp(-r * T)
    return out


def _jump_moments(m: Model) -> tuple[float, float, float]:
    """Raw moments E[Y], E[Y^2], E[Y^4] of one log-jump."""
    if isinstance(m, MertonParams):
        mu, d2 = m.mu_j, m.delta_j**2
        return mu, mu**2 + d2, mu**4 + 6 * mu**2 * d2 + 3 * d2**2
    return (m.p / m.eta1 - (1 - m.p) / m.eta2,
            2 * m.p / m.eta1**2 + 2 * (1 - m.p) / m.eta2**2,
            24 * m.p / m.eta1**4 + 24 * (1 - m.p) / m.eta2**4)


def cumulants(T: float, r: float, q: float, m: Model) -> tuple[float, float, float]:
    """Exact first, second and fourth cumulants of ``ln(S_T / S_0)``.

    The diffusion contributes to the first two only. For the compound Poisson part the n-th
    cumulant is ``lam T E[Y^n]`` (a raw moment) for every n.
    """
    m1, m2, m4 = _jump_moments(m)
    c1 = (r - q - 0.5 * m.sigma**2 - m.lam * m.kappa) * T + m.lam * T * m1
    c2 = m.sigma**2 * T + m.lam * T * m2
    c4 = m.lam * T * m4
    return c1, c2, c4


def monte_carlo(S: float, K, T: float, r: float, q: float, m: Model, n_paths: int = 400_000,
                seed: int = 0, is_call: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Exact simulation of S_T (no time discretisation) with antithetic diffusion draws.

    Returns ``(prices, standard_errors)`` for the strike array ``K``.
    """
    rng = np.random.default_rng(seed)
    K = np.atleast_1d(np.asarray(K, dtype=float))
    half = n_paths // 2
    z = rng.standard_normal(half)
    z = np.concatenate([z, -z])
    n = rng.poisson(m.lam * T, 2 * half)
    drift = r - q - 0.5 * m.sigma**2 - m.lam * m.kappa
    ST = S * np.exp(drift * T + m.sigma * np.sqrt(T) * z + m.sample_jumps(rng, n))
    pay = np.maximum(ST[:, None] - K, 0.0) if is_call else np.maximum(K - ST[:, None], 0.0)
    pay *= exp(-r * T)
    # pair antithetic halves before computing the standard error
    pair = 0.5 * (pay[:half] + pay[half:])
    return pair.mean(axis=0), pair.std(axis=0, ddof=1) / np.sqrt(half)


def implied_smile(S: float, K, T: float, r: float, q: float, m: Model, N: int = 1024) -> np.ndarray:
    """Black-Scholes implied vols of COS prices; OTM options are used for numerical stability."""
    K = np.atleast_1d(np.asarray(K, dtype=float))
    F = S * exp((r - q) * T)
    vols = np.empty_like(K)
    for i, Ki in enumerate(K):
        call = Ki >= F
        price = float(cos_price(S, Ki, T, r, q, m, is_call=call, N=N)[0])
        vols[i] = implied_vol(price, S, Ki, T, r, q, call)
    return vols
