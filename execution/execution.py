"""Almgren-Chriss optimal execution.

A trader must sell ``X`` shares by time ``T`` in ``N`` equal intervals of length ``tau = T/N``.
Selling moves the price in two ways: a *permanent* impact ``gamma * n`` that shifts all later
prices, and a *temporary* impact ``eps * sgn(n) + eta * n / tau`` paid only on the interval's own
fills. The shortfall relative to the arrival price ``S_0`` has mean ``E`` and variance ``V``;
the optimal schedule minimises the mean-variance objective ``E + lam * V``.

Conventions: ``x_k`` is the number of shares still held after interval ``k`` (``x_0 = X``,
``x_N = 0``) and ``n_k = x_{k-1} - x_k`` is the number sold in interval ``k``. Prices follow
``S_k = S_{k-1} + sigma * sqrt(tau) * xi_k - gamma * n_k`` and interval ``k`` executes at
``S_{k-1} - eps * sgn(n_k) - eta * n_k / tau``.

Reference: Almgren and Chriss, "Optimal execution of portfolio transactions", J. Risk 3 (2001).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize


@dataclass(frozen=True)
class Market:
    """Market and order parameters.

    Attributes:
        shares: Order size ``X`` (shares to liquidate).
        horizon: Time ``T`` allowed for liquidation, in days.
        n_steps: Number of trading intervals ``N``.
        sigma: Arithmetic price volatility per sqrt(day), in price units.
        gamma: Permanent impact per share sold (price units per share).
        eta: Temporary impact slope (price units per share/day).
        eps: Fixed cost per share (half the spread plus fees).
        s0: Arrival price.
    """

    shares: float = 1_000_000.0
    horizon: float = 5.0
    n_steps: int = 50
    sigma: float = 0.95
    gamma: float = 2.5e-7
    eta: float = 2.5e-6
    eps: float = 0.0625
    s0: float = 50.0

    def __post_init__(self) -> None:
        if self.shares <= 0 or self.horizon <= 0 or self.n_steps < 1 or self.sigma <= 0:
            raise ValueError("shares, horizon, sigma must be positive and n_steps >= 1")
        if self.gamma < 0 or self.eps < 0 or self.eta <= 0:
            raise ValueError("need gamma >= 0, eps >= 0, eta > 0")
        if self.eta - 0.5 * self.gamma * self.tau <= 0:
            raise ValueError("eta - gamma*tau/2 must be positive for a convex problem")

    @property
    def tau(self) -> float:
        """Interval length."""
        return self.horizon / self.n_steps

    @property
    def eta_tilde(self) -> float:
        """Effective temporary impact ``eta - gamma * tau / 2``."""
        return self.eta - 0.5 * self.gamma * self.tau


# --------------------------------------------------------------------------- schedules


def kappa(m: Market, lam: float) -> float:
    """Exact discrete urgency ``kappa`` solving ``cosh(kappa tau) = 1 + lam sigma^2 tau^2 / (2 eta_tilde)``."""
    if lam < 0:
        raise ValueError("risk aversion must be non-negative")
    arg = 1.0 + 0.5 * lam * m.sigma**2 * m.tau**2 / m.eta_tilde
    return float(np.arccosh(arg) / m.tau)


def optimal_holdings(m: Market, lam: float) -> np.ndarray:
    """Closed-form optimal holdings ``x_0..x_N`` for risk aversion ``lam``.

    ``x_j = X sinh(kappa (T - t_j)) / sinh(kappa T)``. As ``lam -> 0`` this becomes the straight
    line (TWAP), and as ``lam`` grows the schedule front-loads sales.
    """
    t = np.arange(m.n_steps + 1) * m.tau
    k = kappa(m, lam)
    if k * m.horizon < 1e-8:
        return m.shares * (1.0 - t / m.horizon)
    return m.shares * np.sinh(k * (m.horizon - t)) / np.sinh(k * m.horizon)


def twap_holdings(m: Market) -> np.ndarray:
    """Equal-sized trades: the risk-neutral optimum."""
    return m.shares * (1.0 - np.arange(m.n_steps + 1) / m.n_steps)


def trades(x: np.ndarray) -> np.ndarray:
    """Shares sold in each interval, ``n_k = x_{k-1} - x_k``."""
    return -np.diff(x)


def half_life(m: Market, lam: float) -> float:
    """Half-life ``ln 2 / kappa`` of the holdings decay, in days (``inf`` for TWAP)."""
    k = kappa(m, lam)
    return float("inf") if k == 0 else float(np.log(2.0) / k)


# --------------------------------------------------------------------------- moments


def expected_cost(m: Market, x: np.ndarray) -> float:
    """Expected implementation shortfall of holdings path ``x``.

    ``E = gamma X^2 / 2 + eps sum|n_k| + eta_tilde / tau sum n_k^2``.
    """
    n = trades(x)
    return float(
        0.5 * m.gamma * m.shares**2 + m.eps * np.abs(n).sum() + m.eta_tilde / m.tau * (n**2).sum()
    )


def cost_variance(m: Market, x: np.ndarray) -> float:
    """Variance of the shortfall, ``V = sigma^2 tau sum_{k=1}^N x_k^2``."""
    return float(m.sigma**2 * m.tau * (x[1:] ** 2).sum())


def objective(m: Market, x: np.ndarray, lam: float) -> float:
    """Mean-variance objective ``E + lam V``."""
    return expected_cost(m, x) + lam * cost_variance(m, x)


def frontier(m: Market, lams: np.ndarray) -> np.ndarray:
    """Efficient frontier: rows of ``(lam, E, sqrt(V))`` for the optimal schedule at each ``lam``."""
    rows = []
    for lam in lams:
        x = optimal_holdings(m, float(lam))
        rows.append((lam, expected_cost(m, x), np.sqrt(cost_variance(m, x))))
    return np.array(rows)


# --------------------------------------------------------------------------- numerics


def solve_numeric(m: Market, lam: float, temp_power: float = 1.0) -> np.ndarray:
    """Minimise ``E + lam V`` numerically with a temporary impact of power ``temp_power``.

    The temporary cost is ``eta_tilde * tau * sum |n_k / tau|^(1 + p)`` (``p = 1`` is the linear
    model above; ``p = 0.5`` is a square-root-style law). With ``p = 1`` this reproduces
    :func:`optimal_holdings`, which is the check on the closed form. Free variables are the
    interior holdings ``x_1..x_{N-1}``.
    """
    if temp_power <= 0:
        raise ValueError("temp_power must be positive")
    N, tau, X = m.n_steps, m.tau, m.shares
    scale = X / N  # work in units of one TWAP slice for conditioning

    def full(y: np.ndarray) -> np.ndarray:
        return np.concatenate(([X], y * scale, [0.0]))

    def f(y: np.ndarray) -> float:
        x = full(y)
        n = trades(x)
        temp = m.eta_tilde * tau * np.sum(np.abs(n / tau) ** (1.0 + temp_power))
        return float(
            0.5 * m.gamma * X**2 + m.eps * np.abs(n).sum() + temp + lam * cost_variance(m, x)
        ) / (m.eta_tilde / tau * scale**2)

    y0 = (twap_holdings(m)[1:-1]) / scale
    res = optimize.minimize(
        f, y0, method="SLSQP", bounds=[(0.0, X / scale)] * (N - 1), options={"maxiter": 500, "ftol": 1e-14}
    )
    return full(res.x)


# --------------------------------------------------------------------------- simulation


def simulate_shortfall(
    m: Market, x: np.ndarray, n_paths: int = 100_000, seed: int = 0
) -> np.ndarray:
    """Monte Carlo realised implementation shortfall ``X S_0 - sum n_k S~_k`` for path ``x``."""
    rng = np.random.default_rng(seed)
    n = trades(x)
    xi = rng.standard_normal((n_paths, m.n_steps))
    # price at the start of interval k: S_{k-1}; permanent impact accumulates from earlier sales
    increments = m.sigma * np.sqrt(m.tau) * xi - m.gamma * n
    s = m.s0 + np.concatenate(
        (np.zeros((n_paths, 1)), np.cumsum(increments, axis=1)[:, :-1]), axis=1
    )
    exec_price = s - m.eps * np.sign(n) - m.eta * n / m.tau
    return m.shares * m.s0 - (n * exec_price).sum(axis=1)


def var_of_shortfall(samples: np.ndarray, alpha: float = 0.95) -> float:
    """Empirical ``alpha``-quantile of the shortfall (cost-at-risk)."""
    return float(np.quantile(samples, alpha))
