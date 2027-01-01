"""One-factor Hull-White model on a flat initial curve: exact simulation and analytic pricing.

Short rate ``r_t = x_t + alpha(t)`` with ``dx = -a x dt + sigma dW`` (x_0 = 0) and ``alpha`` chosen so
the model reprices the initial discount curve ``P(0, t) = exp(-r0 t)``. Everything needed for
exposure simulation is exact: the joint law of ``(x_t, int x)`` is Gaussian, so there is no
time-discretisation error in the state or in the stochastic discount factor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


@dataclass(frozen=True)
class HullWhite:
    """Hull-White (extended Vasicek) with mean reversion ``a``, volatility ``sigma``, flat curve ``r0``."""

    a: float
    sigma: float
    r0: float

    # -- curve and affine bond-price ingredients ---------------------------------------------
    def p0(self, t: np.ndarray | float) -> np.ndarray | float:
        """Initial discount factor ``P(0, t)``."""
        return np.exp(-self.r0 * np.asarray(t, dtype=float))

    def B(self, t: float, T: np.ndarray | float) -> np.ndarray | float:
        """``B(t, T) = (1 - exp(-a (T - t))) / a``."""
        return (1.0 - np.exp(-self.a * (np.asarray(T, dtype=float) - t))) / self.a

    def _shift(self, t: float) -> float:
        """``alpha(t) - f(0, t) = sigma^2/(2a^2) (1 - e^{-a t})^2``."""
        return self.sigma**2 / (2 * self.a**2) * (1 - np.exp(-self.a * t)) ** 2

    def _v(self, t: float) -> float:
        """``Var(x_t) / 2 = sigma^2 (1 - e^{-2 a t}) / (4 a)``."""
        return self.sigma**2 * (1 - np.exp(-2 * self.a * t)) / (4 * self.a)

    def bond(self, t: float, T: float, x: np.ndarray | float) -> np.ndarray | float:
        """Zero-coupon bond price ``P(t, T)`` given the state ``x_t`` (vectorised in ``x``)."""
        b = self.B(t, T)
        return self.p0(T) / self.p0(t) * np.exp(-b * x - b * self._shift(t) - b * b * self._v(t))

    def int_alpha(self, t: np.ndarray | float) -> np.ndarray | float:
        """Deterministic part of the integrated short rate, ``int_0^t alpha(s) ds``."""
        t = np.asarray(t, dtype=float)
        a, s = self.a, self.sigma
        corr = s**2 / (2 * a**2) * (t - 2 * (1 - np.exp(-a * t)) / a + (1 - np.exp(-2 * a * t)) / (2 * a))
        return self.r0 * t + corr

    # -- exact simulation ----------------------------------------------------------------------
    def simulate(self, n_paths: int, times: np.ndarray, seed: int = 0, antithetic: bool = True):
        """Exact paths of ``x`` and the stochastic discount factor on the grid ``times`` (``times[0] = 0``).

        Returns ``(x, df)`` of shape ``(n_paths, len(times))`` where ``df[:, j] = exp(-int_0^{t_j} r ds)``.
        """
        times = np.asarray(times, dtype=float)
        if times[0] != 0.0 or np.any(np.diff(times) <= 0):
            raise ValueError("times must start at 0 and be strictly increasing")
        rng = np.random.default_rng(seed)
        a, s = self.a, self.sigma
        m = len(times)
        half = n_paths // 2 if antithetic else n_paths
        z = rng.standard_normal((half, m - 1, 2))
        if antithetic:
            z = np.concatenate([z, -z], axis=0)
        x = np.zeros((z.shape[0], m))
        integral = np.zeros_like(x)
        for j in range(1, m):
            d = times[j] - times[j - 1]
            e = np.exp(-a * d)
            s1 = s * np.sqrt((1 - e**2) / (2 * a))
            var2 = s**2 / a**2 * (d - 2 * (1 - e) / a + (1 - e**2) / (2 * a))
            cov = s**2 / (2 * a**2) * (1 - e) ** 2
            e1 = s1 * z[:, j - 1, 0]
            e2 = cov / s1 * z[:, j - 1, 0] + np.sqrt(max(var2 - cov**2 / s1**2, 0.0)) * z[:, j - 1, 1]
            integral[:, j] = integral[:, j - 1] + (1 - e) / a * x[:, j - 1] + e2
            x[:, j] = e * x[:, j - 1] + e1
        df = np.exp(-self.int_alpha(times)[None, :] - integral)
        return x, df

    # -- analytic option prices on zero-coupon bonds and coupon bonds --------------------------
    def _sigma_p(self, t: float, T: float) -> float:
        return self.sigma * np.sqrt((1 - np.exp(-2 * self.a * t)) / (2 * self.a)) * float(self.B(t, T))

    def zcb_put(self, t: float, T: float, K: float) -> float:
        """Time-0 price of a put expiring at ``t`` on ``P(t, T)`` with strike ``K``."""
        sp = self._sigma_p(t, T)
        h = np.log(self.p0(T) / (self.p0(t) * K)) / sp + sp / 2
        return float(K * self.p0(t) * norm.cdf(-h + sp) - self.p0(T) * norm.cdf(-h))

    def zcb_call(self, t: float, T: float, K: float) -> float:
        """Time-0 price of a call expiring at ``t`` on ``P(t, T)`` with strike ``K``."""
        sp = self._sigma_p(t, T)
        h = np.log(self.p0(T) / (self.p0(t) * K)) / sp + sp / 2
        return float(self.p0(T) * norm.cdf(h) - K * self.p0(t) * norm.cdf(h - sp))

    def swaption(self, expiry: float, pay_times: np.ndarray, rate: float, payer: bool = True) -> float:
        """Jamshidian price of a European swaption on a unit-notional swap paid at ``pay_times``.

        The underlying is the swap whose first period starts at ``expiry`` (so the floating leg
        is worth ``1 - P(expiry, T_n)``); payments are ``rate * tau_i`` plus the final notional.
        A payer swaption is a put on the coupon bond with strike 1: decomposed into bond puts,
        each struck at the bond price at the critical state ``x*`` where the coupon bond equals 1.
        """
        pay_times = np.asarray(pay_times, dtype=float)
        prev = np.concatenate([[expiry], pay_times[:-1]])
        c = rate * (pay_times - prev)
        c[-1] += 1.0

        def coupon_bond(x: float) -> float:
            return float(sum(ci * self.bond(expiry, Ti, x) for ci, Ti in zip(c, pay_times)))

        xs = brentq(lambda x: coupon_bond(x) - 1.0, -1.0, 1.0)
        price_fn = self.zcb_put if payer else self.zcb_call
        return float(sum(ci * price_fn(expiry, Ti, float(self.bond(expiry, Ti, xs))) for ci, Ti in zip(c, pay_times)))
