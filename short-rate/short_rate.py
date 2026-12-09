"""Affine short-rate models: Vasicek and Cox-Ingersoll-Ross (CIR).

Both models have closed-form zero-coupon bond prices ``P(t, T) = A(tau) exp(-B(tau) r_t)``,
exact transition densities (Gaussian for Vasicek, scaled non-central chi-square for CIR) and
closed-form European options on zero-coupon bonds. This module provides those formulas, exact
and Euler path simulation, and conditional maximum-likelihood estimation from a rate series.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats

FloatArray = np.ndarray


@dataclass(frozen=True)
class Vasicek:
    """Vasicek model ``dr = kappa (theta - r) dt + sigma dW``."""

    kappa: float
    theta: float
    sigma: float

    def __post_init__(self) -> None:
        if self.kappa <= 0 or self.sigma <= 0:
            raise ValueError("kappa and sigma must be positive")

    def B(self, tau: FloatArray | float) -> FloatArray | float:
        """Duration-like factor ``(1 - exp(-kappa tau)) / kappa``."""
        return -np.expm1(-self.kappa * np.asarray(tau)) / self.kappa

    def A(self, tau: FloatArray | float) -> FloatArray | float:
        """Deterministic factor in ``P = A exp(-B r)``."""
        k, th, s = self.kappa, self.theta, self.sigma
        b = self.B(tau)
        return np.exp((th - s**2 / (2 * k**2)) * (b - tau) - s**2 * b**2 / (4 * k))

    def bond_price(self, r: float, tau: FloatArray | float) -> FloatArray | float:
        """Zero-coupon bond price for time to maturity ``tau`` when the short rate is ``r``."""
        return self.A(tau) * np.exp(-self.B(tau) * r)

    def yield_(self, r: float, tau: FloatArray | float) -> FloatArray | float:
        """Continuously compounded zero yield."""
        tau = np.asarray(tau, dtype=float)
        return -np.log(self.bond_price(r, tau)) / tau

    def bond_option(self, r: float, T: float, S: float, K: float, kind: str = "call") -> float:
        """European option (expiry ``T``) on a bond maturing at ``S > T`` (Jamshidian 1989)."""
        _check_option(T, S, K, kind)
        p_s, p_t = self.bond_price(r, S), self.bond_price(r, T)
        sig_p = self.sigma * np.sqrt(-np.expm1(-2 * self.kappa * T) / (2 * self.kappa)) * self.B(S - T)
        h = np.log(p_s / (p_t * K)) / sig_p + 0.5 * sig_p
        call = p_s * stats.norm.cdf(h) - K * p_t * stats.norm.cdf(h - sig_p)
        return float(call if kind == "call" else call - p_s + K * p_t)

    def simulate(self, r0: float, T: float, n_steps: int, n_paths: int, seed: int = 0) -> FloatArray:
        """Exact simulation of the Gaussian transition; shape ``(n_paths, n_steps + 1)``."""
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        e = np.exp(-self.kappa * dt)
        sd = self.sigma * np.sqrt((1 - e**2) / (2 * self.kappa))
        r = np.empty((n_paths, n_steps + 1))
        r[:, 0] = r0
        z = rng.standard_normal((n_paths, n_steps))
        for i in range(n_steps):
            r[:, i + 1] = self.theta + (r[:, i] - self.theta) * e + sd * z[:, i]
        return r


@dataclass(frozen=True)
class CIR:
    """Cox-Ingersoll-Ross model ``dr = kappa (theta - r) dt + sigma sqrt(r) dW``."""

    kappa: float
    theta: float
    sigma: float

    def __post_init__(self) -> None:
        if self.kappa <= 0 or self.theta <= 0 or self.sigma <= 0:
            raise ValueError("kappa, theta and sigma must be positive")

    @property
    def feller(self) -> float:
        """Feller ratio ``2 kappa theta / sigma^2``; the origin is unattainable iff it is >= 1."""
        return 2 * self.kappa * self.theta / self.sigma**2

    @property
    def gamma(self) -> float:
        return float(np.sqrt(self.kappa**2 + 2 * self.sigma**2))

    def _denominator(self, tau: FloatArray | float) -> FloatArray | float:
        g = self.gamma
        return (g + self.kappa) * np.expm1(g * np.asarray(tau)) + 2 * g

    def B(self, tau: FloatArray | float) -> FloatArray | float:
        return 2 * np.expm1(self.gamma * np.asarray(tau)) / self._denominator(tau)

    def A(self, tau: FloatArray | float) -> FloatArray | float:
        g = self.gamma
        base = 2 * g * np.exp((self.kappa + g) * np.asarray(tau) / 2) / self._denominator(tau)
        return base ** self.feller

    def bond_price(self, r: float, tau: FloatArray | float) -> FloatArray | float:
        return self.A(tau) * np.exp(-self.B(tau) * r)

    def yield_(self, r: float, tau: FloatArray | float) -> FloatArray | float:
        tau = np.asarray(tau, dtype=float)
        return -np.log(self.bond_price(r, tau)) / tau

    def bond_option(self, r: float, T: float, S: float, K: float, kind: str = "call") -> float:
        """European option on a zero-coupon bond via non-central chi-square (CIR 1985)."""
        _check_option(T, S, K, kind)
        g, k = self.gamma, self.kappa
        tau = S - T
        r_star = np.log(self.A(tau) / K) / self.B(tau)
        rho = 2 * g / (self.sigma**2 * np.expm1(g * T))
        psi = (k + g) / self.sigma**2
        df = 4 * k * self.theta / self.sigma**2
        b = self.B(tau)

        def chi2(extra: float) -> float:
            nc = 2 * rho**2 * r * np.exp(g * T) / (rho + psi + extra)
            return float(stats.ncx2.cdf(2 * r_star * (rho + psi + extra), df, nc))

        p_s, p_t = self.bond_price(r, S), self.bond_price(r, T)
        call = p_s * chi2(b) - K * p_t * chi2(0.0)
        return float(call if kind == "call" else call - p_s + K * p_t)

    def simulate(self, r0: float, T: float, n_steps: int, n_paths: int, seed: int = 0,
                 scheme: str = "exact") -> FloatArray:
        """Simulate paths; ``scheme`` is ``"exact"`` (non-central chi-square) or ``"euler"``.

        The Euler scheme is full truncation (Lord, Koekkoek and van Dijk 2010): the rate is
        floored at zero inside the drift and diffusion only.
        """
        rng = np.random.default_rng(seed)
        dt = T / n_steps
        r = np.empty((n_paths, n_steps + 1))
        r[:, 0] = r0
        if scheme == "exact":
            e = np.exp(-self.kappa * dt)
            c = self.sigma**2 * (1 - e) / (4 * self.kappa)
            df = 4 * self.kappa * self.theta / self.sigma**2
            for i in range(n_steps):
                r[:, i + 1] = c * rng.noncentral_chisquare(df, r[:, i] * e / c)
        elif scheme == "euler":
            z = rng.standard_normal((n_paths, n_steps))
            for i in range(n_steps):
                rp = np.maximum(r[:, i], 0.0)
                r[:, i + 1] = r[:, i] + self.kappa * (self.theta - rp) * dt + self.sigma * np.sqrt(rp * dt) * z[:, i]
        else:
            raise ValueError("scheme must be 'exact' or 'euler'")
        return r


def _check_option(T: float, S: float, K: float, kind: str) -> None:
    if not 0 < T < S:
        raise ValueError("need 0 < T < S")
    if K <= 0:
        raise ValueError("strike must be positive")
    if kind not in ("call", "put"):
        raise ValueError("kind must be 'call' or 'put'")


def mc_bond_price(paths: FloatArray, T: float) -> tuple[float, float]:
    """Monte Carlo ``E[exp(-int r dt)]`` (trapezoid rule) and its standard error."""
    dt = T / (paths.shape[1] - 1)
    integral = dt * (paths.sum(axis=1) - 0.5 * (paths[:, 0] + paths[:, -1]))
    disc = np.exp(-integral)
    return float(disc.mean()), float(disc.std(ddof=1) / np.sqrt(len(disc)))


def fit_vasicek(r: FloatArray, dt: float) -> Vasicek:
    """Exact conditional MLE: OLS on the AR(1) ``r_{t+1} = a + b r_t + eps``."""
    x, y = r[:-1], r[1:]
    b, a = np.polyfit(x, y, 1)
    if not 0 < b < 1:
        raise ValueError("series is not mean-reverting (AR coefficient outside (0, 1))")
    resid = y - (a + b * x)
    kappa = -np.log(b) / dt
    theta = a / (1 - b)
    sigma = float(np.sqrt(resid.var() * 2 * kappa / (1 - b**2)))
    return Vasicek(kappa, theta, sigma)


def cir_neg_loglik(params: FloatArray, r: FloatArray, dt: float) -> float:
    """Negative exact conditional log-likelihood of a CIR series."""
    kappa, theta, sigma = params
    if kappa <= 0 or theta <= 0 or sigma <= 0:
        return 1e10
    e = np.exp(-kappa * dt)
    c = sigma**2 * (1 - e) / (4 * kappa)
    df = 4 * kappa * theta / sigma**2
    x = r[1:] / c
    nc = r[:-1] * e / c
    ll = stats.ncx2.logpdf(x, df, nc) - np.log(c)
    return float(-ll.sum()) if np.all(np.isfinite(ll)) else 1e10


def fit_cir(r: FloatArray, dt: float) -> CIR:
    """Exact conditional MLE for CIR, started from an AR(1) moment fit."""
    b, a = np.polyfit(r[:-1], r[1:], 1)
    b = float(np.clip(b, 0.05, 0.999))
    k0 = -np.log(b) / dt
    th0 = max(float(r.mean()), 1e-4)
    s0 = float(np.sqrt(np.var(r[1:] - (a + b * r[:-1])) / max(th0, 1e-4) * 2 * k0 / (1 - b**2)))
    res = optimize.minimize(cir_neg_loglik, [k0, th0, max(s0, 1e-3)], args=(r, dt), method="Nelder-Mead",
                            options=dict(xatol=1e-8, fatol=1e-8, maxiter=2000))
    return CIR(*res.x)
