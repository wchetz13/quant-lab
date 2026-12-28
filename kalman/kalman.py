"""Kalman filter for a time-varying regression beta (random-walk state).

Model (observation / state)::

    y_t     = alpha + beta_t * x_t + e_t,   e_t ~ N(0, R)
    beta_t  = beta_{t-1} + w_t,             w_t ~ N(0, Q)

The filter, RTS smoother and Gaussian maximum likelihood for (R, Q) are implemented from scratch
with numpy; rolling OLS is provided as the standard baseline.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize


@dataclass(frozen=True)
class KalmanResult:
    """Output of :func:`kalman_filter`."""

    beta_pred: np.ndarray   # E[beta_t | y_{1:t-1}]
    var_pred: np.ndarray    # Var[beta_t | y_{1:t-1}]
    beta_filt: np.ndarray   # E[beta_t | y_{1:t}]
    var_filt: np.ndarray    # Var[beta_t | y_{1:t}]
    innov: np.ndarray       # one-step prediction errors
    innov_var: np.ndarray   # their variances
    loglik: float


def simulate_beta(n: int, q: float, r: float, beta0: float = 1.0, alpha: float = 0.0,
                  x_vol: float = 1.0, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Simulate ``(x, y, beta)`` from the random-walk-beta model."""
    rng = np.random.default_rng(seed)
    x = rng.normal(0.0, x_vol, n)
    beta = beta0 + np.cumsum(rng.normal(0.0, np.sqrt(q), n))
    y = alpha + beta * x + rng.normal(0.0, np.sqrt(r), n)
    return x, y, beta


def kalman_filter(y: np.ndarray, x: np.ndarray, q: float, r: float, alpha: float = 0.0,
                  beta0: float = 0.0, p0: float = 1e4) -> KalmanResult:
    """Run the filter with a (near-)diffuse prior ``N(beta0, p0)`` on the initial state."""
    n = len(y)
    bp, vp, bf, vf = (np.empty(n) for _ in range(4))
    innov, s = np.empty(n), np.empty(n)
    b, p, ll = beta0, p0, 0.0
    for t in range(n):
        p_pred = p + q if t > 0 else p
        bp[t], vp[t] = b, p_pred
        v = y[t] - alpha - x[t] * b
        f = x[t] ** 2 * p_pred + r
        k = p_pred * x[t] / f
        b = b + k * v
        p = p_pred - k * x[t] * p_pred
        bf[t], vf[t], innov[t], s[t] = b, p, v, f
        ll += -0.5 * (np.log(2 * np.pi * f) + v * v / f)
    return KalmanResult(bp, vp, bf, vf, innov, s, ll)


def rts_smoother(res: KalmanResult, q: float) -> tuple[np.ndarray, np.ndarray]:
    """Rauch-Tung-Striebel smoother: ``E, Var`` of ``beta_t`` given the full sample."""
    n = len(res.beta_filt)
    bs, vs = res.beta_filt.copy(), res.var_filt.copy()
    for t in range(n - 2, -1, -1):
        p_next = res.var_filt[t] + q
        j = res.var_filt[t] / p_next
        bs[t] = res.beta_filt[t] + j * (bs[t + 1] - res.beta_filt[t])
        vs[t] = res.var_filt[t] + j * j * (vs[t + 1] - p_next)
    return bs, vs


def fit_noise_variances(y: np.ndarray, x: np.ndarray, alpha: float = 0.0,
                        start: tuple[float, float] | None = None) -> tuple[float, float, float]:
    """Gaussian MLE of ``(q, r)``; returns ``(q, r, loglik)``. Optimises over log-variances."""
    beta0 = float(np.sum(x * y) / np.sum(x * x))
    s0 = start or (1e-3 * np.var(y), 0.5 * np.var(y))

    def nll(theta: np.ndarray) -> float:
        q, r = np.exp(theta)
        return -kalman_filter(y, x, q, r, alpha, beta0, p0=1.0).loglik

    out = minimize(nll, np.log(s0), method="Nelder-Mead",
                   options={"xatol": 1e-4, "fatol": 1e-6, "maxiter": 400})
    q, r = np.exp(out.x)
    return float(q), float(r), float(-out.fun)


def rolling_ols_beta(y: np.ndarray, x: np.ndarray, window: int) -> np.ndarray:
    """Trailing-window OLS slope through the origin (NaN until ``window`` points exist)."""
    n = len(y)
    out = np.full(n, np.nan)
    for t in range(window - 1, n):
        xs, ys = x[t - window + 1:t + 1], y[t - window + 1:t + 1]
        out[t] = np.dot(xs, ys) / np.dot(xs, xs)
    return out
