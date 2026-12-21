"""Avellaneda-Stoikov (2008) optimal market making with inventory risk.

A dealer quotes a bid and an ask around a mid price ``S`` that follows arithmetic Brownian motion
``dS = sigma dW``. Market orders hit the quotes as Poisson processes with intensity
``lambda(delta) = A exp(-k delta)`` where ``delta`` is the quote distance from the mid. The dealer
maximises CARA utility of terminal wealth ``W + q S`` (``q`` is inventory) with risk aversion
``gamma``. The closed-form (asymptotic in inventory) solution is

    reservation price  r(s, q, t) = s - q gamma sigma^2 (T - t)
    total optimal spread  delta_a + delta_b = gamma sigma^2 (T - t) + (2 / gamma) ln(1 + gamma / k)

with quotes placed symmetrically around the reservation price ``r``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class MarketParams:
    """Market and order-flow parameters (per unit of time)."""

    sigma: float = 2.0     # mid-price volatility (price units per sqrt(time))
    A: float = 140.0       # baseline order arrival intensity
    k: float = 1.5         # decay of intensity with quote distance
    T: float = 1.0         # horizon
    s0: float = 100.0      # initial mid price


def reservation_price(s: np.ndarray | float, q: np.ndarray | float, tau: float,
                      gamma: float, sigma: float) -> np.ndarray | float:
    """Inventory-adjusted indifference price ``s - q gamma sigma^2 tau``."""
    return s - q * gamma * sigma**2 * tau


def optimal_spread(tau: float, gamma: float, sigma: float, k: float) -> float:
    """Total bid-ask spread ``gamma sigma^2 tau + (2/gamma) ln(1 + gamma/k)``.

    The ``gamma -> 0`` limit is the risk-neutral spread ``2/k``.
    """
    if gamma <= 0:
        return 2.0 / k
    return gamma * sigma**2 * tau + (2.0 / gamma) * np.log1p(gamma / k)


def quotes(s: np.ndarray | float, q: np.ndarray | float, tau: float, gamma: float,
           sigma: float, k: float) -> tuple[np.ndarray | float, np.ndarray | float]:
    """Return ``(bid, ask)`` centred on the reservation price."""
    r = reservation_price(s, q, tau, gamma, sigma)
    half = 0.5 * optimal_spread(tau, gamma, sigma, k)
    return r - half, r + half


@dataclass
class SimResult:
    """Terminal outcomes across simulated paths."""

    wealth: np.ndarray      # terminal mark-to-market wealth (cash + q * S_T)
    inventory: np.ndarray   # terminal inventory
    max_abs_inv: np.ndarray  # path-wise max |inventory|
    n_fills: np.ndarray     # total executions per path
    avg_spread: float       # time/path-averaged quoted spread


def simulate(strategy: str, params: MarketParams, gamma: float = 0.1, n_paths: int = 5000,
             n_steps: int = 1000, fixed_spread: float | None = None, seed: int = 0) -> SimResult:
    """Simulate the dealer's P&L under ``strategy`` in {"as", "symmetric"}.

    ``"as"`` quotes around the reservation price with the optimal (time-decaying) spread.
    ``"symmetric"`` quotes around the mid with a constant ``fixed_spread``, ignoring inventory.
    Fills in each step are Bernoulli with probability ``1 - exp(-lambda dt)`` (at most one per
    side), which keeps the discretisation honest when ``lambda dt`` is not tiny.
    """
    if strategy not in ("as", "symmetric"):
        raise ValueError("strategy must be 'as' or 'symmetric'")
    if strategy == "symmetric" and fixed_spread is None:
        raise ValueError("fixed_spread required for the symmetric strategy")
    p = params
    rng = np.random.default_rng(seed)
    dt = p.T / n_steps
    s = np.full(n_paths, p.s0)
    q = np.zeros(n_paths)
    cash = np.zeros(n_paths)
    max_inv = np.zeros(n_paths)
    fills = np.zeros(n_paths)
    spread_sum = 0.0
    for i in range(n_steps):
        tau = p.T - i * dt
        if strategy == "as":
            bid, ask = quotes(s, q, tau, gamma, p.sigma, p.k)
            spread_sum += optimal_spread(tau, gamma, p.sigma, p.k)
        else:
            half = 0.5 * fixed_spread
            bid, ask = s - half, s + half
            spread_sum += fixed_spread
        d_bid = np.maximum(s - bid, 0.0)
        d_ask = np.maximum(ask - s, 0.0)
        hit_bid = rng.random(n_paths) < -np.expm1(-p.A * np.exp(-p.k * d_bid) * dt)
        hit_ask = rng.random(n_paths) < -np.expm1(-p.A * np.exp(-p.k * d_ask) * dt)
        q += hit_bid.astype(float) - hit_ask.astype(float)   # we buy at the bid, sell at the ask
        cash += np.where(hit_ask, ask, 0.0) - np.where(hit_bid, bid, 0.0)
        fills += hit_bid.astype(float) + hit_ask.astype(float)
        max_inv = np.maximum(max_inv, np.abs(q))
        s = s + p.sigma * np.sqrt(dt) * rng.standard_normal(n_paths)
    return SimResult(cash + q * s, q, max_inv, fills, spread_sum / n_steps)
