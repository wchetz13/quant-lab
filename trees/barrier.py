"""Continuous-barrier options: closed form and lattice pricers.

A knock-out option pays the vanilla payoff only if the underlying never touches the barrier ``H``
before expiry; a knock-in pays only if it does. With zero rebate, in + out = vanilla.

Lattices monitor the barrier only at time steps, so they price a *discretely* monitored option and
converge slowly (O(1/sqrt(n))) to the continuous one: the tree misses excursions between nodes.
Three remedies are implemented and compared against the Reiner–Rubinstein closed form:

* ``naive``: kill nodes beyond ``H`` in a CRR tree (the textbook approach).
* ``bgk``: Broadie–Glasserman–Kou continuity correction, moving the barrier *toward* the spot by
  ``exp(+-beta sigma sqrt(dt))`` (a discretely monitored barrier is touched less often, so the
  tree barrier must be tighter to mimic continuous monitoring) with ``beta = -zeta(1/2)/sqrt(2 pi) ~ 0.5826``.
* ``ritchken``: trinomial tree with stretch ``lambda >= 1`` chosen so the barrier lies exactly on a
  node layer.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import norm

from trees import binomial_params, black_scholes

BETA = 0.5825971579390106  # -zeta(1/2) / sqrt(2 pi)
DIRECTIONS = ("down", "up")
STYLES = ("out", "in")


def _check(kind: str, direction: str, style: str) -> None:
    if kind not in ("call", "put"):
        raise ValueError(f"kind must be 'call' or 'put', got {kind!r}")
    if direction not in DIRECTIONS:
        raise ValueError(f"direction must be one of {DIRECTIONS}, got {direction!r}")
    if style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}, got {style!r}")


def _check_barrier(S: float, H: float, direction: str) -> None:
    if direction == "down" and not H < S:
        raise ValueError("a down barrier must lie below the spot")
    if direction == "up" and not H > S:
        raise ValueError("an up barrier must lie above the spot")


def barrier_price(S: float, K: float, H: float, T: float, r: float, q: float, sigma: float,
                  kind: str = "call", direction: str = "down", style: str = "out") -> float:
    """Reiner–Rubinstein closed form for a continuously monitored barrier option, zero rebate."""
    _check(kind, direction, style)
    _check_barrier(S, H, direction)
    b = r - q
    phi = 1.0 if kind == "call" else -1.0
    eta = 1.0 if direction == "down" else -1.0
    sq = sigma * np.sqrt(T)
    mu = (b - 0.5 * sigma**2) / sigma**2
    carry = np.exp((b - r) * T)
    disc = np.exp(-r * T)

    def terms(x: float, y: float) -> tuple[float, float]:
        a = phi * S * carry * norm.cdf(phi * x) - phi * K * disc * norm.cdf(phi * x - phi * sq)
        c = (phi * S * carry * (H / S) ** (2 * (mu + 1)) * norm.cdf(eta * y)
             - phi * K * disc * (H / S) ** (2 * mu) * norm.cdf(eta * y - eta * sq))
        return a, c

    x1 = np.log(S / K) / sq + (1 + mu) * sq
    x2 = np.log(S / H) / sq + (1 + mu) * sq
    y1 = np.log(H**2 / (S * K)) / sq + (1 + mu) * sq
    y2 = np.log(H / S) / sq + (1 + mu) * sq
    A, C = terms(x1, y1)
    B, D = terms(x2, y2)

    k_above = K > H
    table = {
        ("call", "down", "in"): C if k_above else A - B + D,
        ("call", "up", "in"): A if k_above else B - C + D,
        ("put", "down", "in"): B - C + D if k_above else A,
        ("put", "up", "in"): A - B + D if k_above else C,
        ("call", "down", "out"): A - C if k_above else B - D,
        ("call", "up", "out"): 0.0 if k_above else A - B + C - D,
        ("put", "down", "out"): A - B + C - D if k_above else 0.0,
        ("put", "up", "out"): B - D if k_above else A - C,
    }
    return float(table[(kind, direction, style)])


def _knocked(nodes: np.ndarray, H: float, direction: str) -> np.ndarray:
    return nodes <= H if direction == "down" else nodes >= H


def _payoff(nodes: np.ndarray, K: float, kind: str) -> np.ndarray:
    return np.maximum(nodes - K, 0.0) if kind == "call" else np.maximum(K - nodes, 0.0)


def _knock_out_crr(S, K, H, T, r, q, sigma, n, kind, direction) -> float:
    params = binomial_params("crr", S, K, T, r, q, sigma, n)
    u, d, p = params.u, params.d, params.p
    disc = np.exp(-r * T / n)
    j = np.arange(n + 1)
    nodes = S * u**j * d ** (n - j)
    values = np.where(_knocked(nodes, H, direction), 0.0, _payoff(nodes, K, kind))
    for step in range(n - 1, -1, -1):
        values = disc * (p * values[1:] + (1.0 - p) * values[:-1])
        nodes = S * u ** np.arange(step + 1) * d ** (step - np.arange(step + 1))
        values = np.where(_knocked(nodes, H, direction), 0.0, values)
    return float(values[0])


def _knock_out_ritchken(S, K, H, T, r, q, sigma, n, kind, direction) -> float:
    dt = T / n
    gap = abs(np.log(S / H))
    layers = int(np.floor(gap / (sigma * np.sqrt(dt))))
    if layers < 1:
        raise ValueError("barrier is closer than one tree step to the spot: increase n")
    lam = gap / (layers * sigma * np.sqrt(dt))  # >= 1
    dx = lam * sigma * np.sqrt(dt)
    nu = r - q - 0.5 * sigma**2
    drift = nu * np.sqrt(dt) / (2.0 * lam * sigma)
    pu, pd = 0.5 / lam**2 + drift, 0.5 / lam**2 - drift
    pm = 1.0 - 1.0 / lam**2
    if min(pu, pd, pm) < 0:
        raise ValueError("negative trinomial probability: increase n")
    disc = np.exp(-r * dt)
    k = np.arange(-n, n + 1)
    nodes = S * np.exp(k * dx)
    values = np.where(_knocked(nodes, H * (1 + 1e-12 * (1 if direction == "down" else -1)), direction),
                      0.0, _payoff(nodes, K, kind))
    for step in range(n - 1, -1, -1):
        values = disc * (pd * values[:-2] + pm * values[1:-1] + pu * values[2:])
        nodes = S * np.exp(np.arange(-step, step + 1) * dx)
        values = np.where(_knocked(nodes, H * (1 + 1e-12 * (1 if direction == "down" else -1)), direction),
                          0.0, values)
    return float(values[0])


def barrier_tree_price(S: float, K: float, H: float, T: float, r: float, q: float, sigma: float,
                       n: int = 500, kind: str = "call", direction: str = "down", style: str = "out",
                       scheme: str = "bgk") -> float:
    """Price a barrier option on a lattice; ``scheme`` in ``{"naive", "bgk", "ritchken"}``.

    Knock-in options are priced as vanilla minus knock-out (valid with zero rebate). The lattice
    treats the barrier as monitored at node times; ``bgk`` and ``ritchken`` correct that towards
    continuous monitoring.
    """
    _check(kind, direction, style)
    _check_barrier(S, H, direction)
    if scheme == "naive":
        out = _knock_out_crr(S, K, H, T, r, q, sigma, n, kind, direction)
    elif scheme == "bgk":
        shift = np.exp(BETA * sigma * np.sqrt(T / n))
        H_adj = H * shift if direction == "down" else H / shift
        out = _knock_out_crr(S, K, H_adj, T, r, q, sigma, n, kind, direction)
    elif scheme == "ritchken":
        out = _knock_out_ritchken(S, K, H, T, r, q, sigma, n, kind, direction)
    else:
        raise ValueError(f"unknown scheme {scheme!r}; choose 'naive', 'bgk' or 'ritchken'")
    if style == "out":
        return out
    return black_scholes(S, K, T, r, q, sigma, kind) - out
