"""COS method (Fang and Oosterlee, 2008) for European options under Heston.

The density of y = ln(S_T / K) is truncated to an interval [a, b] and expanded in a cosine series.
Its coefficients come straight from the characteristic function, and the payoff's coefficients
are closed form, so a price is a single sum of N terms with no numerical integration. For smooth
densities the error falls exponentially in N, and one evaluation of the characteristic function
prices every strike at once.
"""

from __future__ import annotations

import numpy as np

from heston import HestonParams, characteristic_function


def cumulants(T, r, q, p: HestonParams, h=1e-3):
    """First two cumulants of ln(S_T / S_0), by central differences of the log characteristic function."""
    lp = np.log(characteristic_function(h, 1.0, T, r, q, p))
    lm = np.log(characteristic_function(-h, 1.0, T, r, q, p))
    c1 = (lp - lm).imag / (2 * h)
    c2 = -(lp + lm).real / h**2
    return float(c1), float(c2)


def _chi(k, a, b, c, d):
    """Cosine coefficients of e^y on [c, d]."""
    w = k * np.pi / (b - a)
    return (
        np.cos(w * (d - a)) * np.exp(d)
        - np.cos(w * (c - a)) * np.exp(c)
        + w * np.sin(w * (d - a)) * np.exp(d)
        - w * np.sin(w * (c - a)) * np.exp(c)
    ) / (1 + w**2)


def _psi(k, a, b, c, d):
    """Cosine coefficients of 1 on [c, d]."""
    w = k * np.pi / (b - a)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = (np.sin(w * (d - a)) - np.sin(w * (c - a))) / w
    return np.where(k == 0, d - c, out)


def put_price(S, K, T, r, q, p: HestonParams, N=512, L=16.0):
    """European puts for an array of strikes.

    Puts are priced first because their payoff is bounded: a call's coefficients grow like e^b
    and amplify truncation error. Calls follow from put–call parity.
    """
    K = np.atleast_1d(np.asarray(K, dtype=float))
    c1, c2 = cumulants(T, r, q, p)
    x = np.log(S / K)[:, None]
    # One interval covers every strike, so the characteristic function is evaluated only N times.
    a = x.min() + c1 - L * np.sqrt(c2)
    b = x.max() + c1 + L * np.sqrt(c2)
    k = np.arange(N)
    u = k * np.pi / (b - a)
    phi = characteristic_function(u, 1.0, T, r, q, p)
    # Payoff coefficients of (1 - e^y)^+ on [a, 0].
    U = 2 / (b - a) * (_psi(k, a, b, a, 0.0) - _chi(k, a, b, a, 0.0))
    U[0] *= 0.5
    terms = (phi * U * np.exp(1j * u * (x - a))).real
    return K * np.exp(-r * T) * terms.sum(axis=1)


def call_price(S, K, T, r, q, p: HestonParams, N=512, L=16.0):
    K = np.atleast_1d(np.asarray(K, dtype=float))
    return put_price(S, K, T, r, q, p, N, L) + S * np.exp(-q * T) - K * np.exp(-r * T)
