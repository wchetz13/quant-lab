"""EGARCH(1,1) (Nelson, 1991) with exact multi-step variance forecasts.

Model (returns r_t in percent, mean zero after demeaning):

    r_t = sigma_t z_t,  z_t iid, mean 0, variance 1 (Gaussian or standardised Student-t)
    ln sigma_{t+1}^2 = omega + beta ln sigma_t^2 + alpha (|z_t| - E|z|) + gamma z_t

The variance is positive by construction (no parameter constraints besides |beta| < 1) and
``gamma < 0`` produces the leverage effect. The log-variance is linear in past shocks, so the
h-step *variance* forecast is a product of moment-generating functions of the shock
g(z) = alpha (|z| - E|z|) + gamma z (derived in ``EgarchFit.forecast``). For Gaussian ``z`` that
moment has a closed form; for Student-t it is infinite, so the forecast instead uses the
empirical distribution of the fitted standardised residuals (a finite, semi-parametric analogue).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, special, stats


def abs_moment(nu: float | None) -> float:
    """E|z| for a unit-variance Gaussian (``nu=None``) or standardised Student-t innovation."""
    if nu is None:
        return float(np.sqrt(2 / np.pi))
    return float(
        2 * np.sqrt(nu - 2) * np.exp(special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2))
        / ((nu - 1) * np.sqrt(np.pi))
    )


# --------------------------------------------------------------------------- simulation


def simulate_egarch(
    n: int,
    omega: float = -0.05,
    alpha: float = 0.12,
    gamma: float = -0.08,
    beta: float = 0.98,
    nu: float | None = 7.0,
    seed: int = 0,
    burn: int = 500,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate EGARCH(1,1) returns and the true conditional variances sigma_t^2."""
    if abs(beta) >= 1:
        raise ValueError("|beta| must be below 1")
    if nu is not None and nu <= 2:
        raise ValueError("nu must exceed 2")
    rng = np.random.default_rng(seed)
    m = n + burn
    z = rng.standard_normal(m) if nu is None else rng.standard_t(nu, m) * np.sqrt((nu - 2) / nu)
    c = abs_moment(nu)
    r = np.empty(m)
    x = np.empty(m)
    cur = omega / (1 - beta)
    for t in range(m):
        x[t] = cur
        r[t] = np.exp(0.5 * cur) * z[t]
        cur = omega + beta * cur + alpha * (abs(z[t]) - c) + gamma * z[t]
    return r[burn:], np.exp(x[burn:])


# --------------------------------------------------------------------------- filter + likelihood


def egarch_filter(
    r: np.ndarray, omega: float, alpha: float, gamma: float, beta: float, c: float, x0: float
) -> np.ndarray:
    """Log conditional variances x_t = ln sigma_t^2 for t = 0..len(r); the last is the forecast."""
    n = len(r)
    x = np.empty(n + 1)
    x[0] = x0
    for t in range(n):
        z = r[t] * np.exp(-0.5 * min(max(x[t], -50.0), 50.0))  # clamp: keeps trial points finite
        x[t + 1] = omega + beta * x[t] + alpha * (abs(z) - c) + gamma * z
    return x


def _neg_loglik(theta: np.ndarray, r: np.ndarray, dist: str, x0: float) -> float:
    omega, alpha, gamma, beta = theta[:4]
    nu = theta[4] if dist == "t" else None
    if abs(beta) >= 0.9999 or (nu is not None and nu <= 2.05):
        return 1e10
    x = egarch_filter(r, omega, alpha, gamma, beta, abs_moment(nu), x0)[:-1]
    if not np.all(np.isfinite(x)) or np.max(np.abs(x)) > 50:
        return 1e10
    z2 = r**2 * np.exp(-x)
    if dist == "normal":
        ll = -0.5 * (np.log(2 * np.pi) + x + z2)
    else:
        c = (
            special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2)
            - 0.5 * np.log(np.pi * (nu - 2))
        )
        ll = c - 0.5 * x - (nu + 1) / 2 * np.log1p(z2 / (nu - 2))
    return float(-np.sum(ll))


@dataclass(frozen=True)
class EgarchFit:
    """Fitted EGARCH(1,1) in the units of the input returns."""

    omega: float
    alpha: float
    gamma: float
    beta: float
    nu: float | None
    loglik: float
    n_obs: int
    x_next: float  # ln sigma_{T+1}^2 given the sample
    residuals: np.ndarray  # fitted standardised residuals z_t

    @property
    def n_params(self) -> int:
        return 4 + int(self.nu is not None)

    @property
    def bic(self) -> float:
        return self.n_params * np.log(self.n_obs) - 2 * self.loglik

    @property
    def aic(self) -> float:
        return 2 * self.n_params - 2 * self.loglik

    @property
    def abs_mean(self) -> float:
        return abs_moment(self.nu)

    def shock_mgf(self, c: np.ndarray, innovations: np.ndarray | None = None) -> np.ndarray:
        """M(c) = E exp(c g(z)), g(z) = alpha(|z| - E|z|) + gamma z.

        With ``innovations=None`` and Gaussian z this is the closed form
        ``exp(-c alpha E|z|) [exp((a+b)^2/2) Phi(a+b) + exp((a-b)^2/2) Phi(a-b)]`` with
        ``a = c alpha`` and ``b = c gamma``. Otherwise the expectation is taken over the supplied
        innovations (default: the fitted standardised residuals).
        """
        c = np.atleast_1d(np.asarray(c, dtype=float))
        if innovations is None and self.nu is None:
            a, b = c * self.alpha, c * self.gamma
            return np.exp(-a * self.abs_mean) * (
                np.exp((a + b) ** 2 / 2) * stats.norm.cdf(a + b)
                + np.exp((a - b) ** 2 / 2) * stats.norm.cdf(a - b)
            )
        z = self.residuals if innovations is None else np.asarray(innovations, dtype=float)
        g = self.alpha * (np.abs(z) - self.abs_mean) + self.gamma * z
        return np.array([np.mean(np.exp(ci * g)) for ci in c])

    def forecast(
        self, horizon: int, x_next: float | None = None, innovations: np.ndarray | None = None
    ) -> np.ndarray:
        """Variance forecasts E[sigma_{T+h}^2] for h = 1..horizon.

        Iterating the recursion, ln sigma_{T+h}^2 = beta^{h-1} x + omega S_{h-1} +
        sum_{k=1}^{h-1} beta^{h-1-k} g(z_{T+k}) with x = ln sigma_{T+1}^2 and
        S_m = sum_{j<m} beta^j. Independence of the shocks gives
        E sigma_{T+h}^2 = exp(beta^{h-1} x + omega S_{h-1}) prod_{j=0}^{h-2} M(beta^j).
        The result exceeds exp(E ln sigma^2) (Jensen), so exponentiating the mean log-variance
        under-forecasts.
        """
        if horizon < 1:
            raise ValueError("horizon must be >= 1")
        x = self.x_next if x_next is None else x_next
        out = np.empty(horizon)
        s, log_prod = 0.0, 0.0
        for h in range(1, horizon + 1):
            out[h - 1] = np.exp(self.beta ** (h - 1) * x + self.omega * s + log_prod)
            m = float(self.shock_mgf(np.array([self.beta ** (h - 1)]), innovations)[0])
            log_prod += np.log(m)
            s += self.beta ** (h - 1)
        return out


def fit_egarch(returns: np.ndarray, dist: str = "normal") -> EgarchFit:
    """Maximum likelihood fit of EGARCH(1,1) with Gaussian (QMLE) or Student-t innovations.

    The series is rescaled to unit variance internally and the intercept mapped back, so the
    optimiser is well conditioned whatever the units.
    """
    if dist not in ("normal", "t"):
        raise ValueError("dist must be 'normal' or 't'")
    r = np.asarray(returns, dtype=float)
    if r.ndim != 1 or len(r) < 250:
        raise ValueError("need a one-dimensional series of at least 250 observations")
    scale = float(np.std(r))
    u = r / scale
    x0 = 0.0
    start = [-0.02, 0.10, -0.03, 0.97]
    bounds = [(-1.0, 1.0), (0.0, 1.0), (-1.0, 1.0), (-0.9999, 0.9999)]
    if dist == "t":
        start.append(8.0)
        bounds.append((2.1, 100.0))
    res = optimize.minimize(_neg_loglik, start, args=(u, dist, x0), bounds=bounds, method="L-BFGS-B")
    res2 = optimize.minimize(
        _neg_loglik, res.x, args=(u, dist, x0), method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-9, "maxiter": 3000},
    )
    theta = res2.x if res2.fun <= res.fun else res.x
    omega, alpha, gamma, beta = (float(v) for v in theta[:4])
    nu = float(theta[4]) if dist == "t" else None
    c = abs_moment(nu)
    x = egarch_filter(u, omega, alpha, gamma, beta, c, x0)
    z = u * np.exp(-0.5 * x[:-1])
    shift = np.log(scale**2)  # ln sigma^2 (original units) = ln sigma^2 (scaled) + shift
    return EgarchFit(
        omega=omega + (1 - beta) * shift, alpha=alpha, gamma=gamma, beta=beta, nu=nu,
        loglik=-_neg_loglik(theta, u, dist, x0) - len(r) * np.log(scale),
        n_obs=len(r), x_next=float(x[-1] + shift), residuals=z,
    )
