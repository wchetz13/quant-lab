"""Volatility estimators from OHLC bars and from intraday returns.

Part 1 (daily OHLC, range based): close-to-close, Parkinson, Garman-Klass,
Rogers-Satchell and Yang-Zhang variance estimators.

Part 2 (high frequency): realized variance, two-scale realized variance (TSRV,
Zhang-Mykland-Ait-Sahalia 2005) that removes microstructure-noise bias, and
bipower variation (Barndorff-Nielsen-Shephard 2004) that is robust to jumps.

All estimators return *variances* (not volatilities) per bar unless stated.
"""
from __future__ import annotations

import numpy as np

FloatArray = np.ndarray
LN2 = np.log(2.0)


# --------------------------------------------------------------------------- simulation
def simulate_intraday_paths(
    n_days: int,
    n_steps: int,
    sigma: float | FloatArray,
    mu: float = 0.0,
    noise_sd: float = 0.0,
    seed: int | None = None,
) -> FloatArray:
    """Simulate log-price paths ``(n_days, n_steps + 1)`` of a driftless-by-default GBM.

    ``sigma`` and ``mu`` are per-day (a day has unit length); ``sigma`` may be an
    array of length ``n_days`` for time-varying volatility.  Each day starts at
    log-price 0.  Optional i.i.d. Gaussian microstructure noise with standard
    deviation ``noise_sd`` is added to every observation.
    """
    rng = np.random.default_rng(seed)
    sig = np.broadcast_to(np.asarray(sigma, dtype=float), (n_days,))
    dt = 1.0 / n_steps
    inc = mu * dt + sig[:, None] * np.sqrt(dt) * rng.standard_normal((n_days, n_steps))
    path = np.concatenate([np.zeros((n_days, 1)), np.cumsum(inc, axis=1)], axis=1)
    if noise_sd > 0:
        path = path + noise_sd * rng.standard_normal(path.shape)
    return path


def ohlc_from_paths(paths: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
    """Return (open, high, low, close) *log-price offsets* relative to the open."""
    o = paths[:, 0]
    return o, paths.max(axis=1), paths.min(axis=1), paths[:, -1]


# --------------------------------------------------------------------------- range-based
def close_to_close(open_: FloatArray, close: FloatArray, prev_close: FloatArray | None = None) -> FloatArray:
    """Squared close-to-close log return (open-to-close if ``prev_close`` is None)."""
    ref = open_ if prev_close is None else prev_close
    return (close - ref) ** 2


def parkinson(high: FloatArray, low: FloatArray) -> FloatArray:
    """Parkinson (1980): ``(ln H/L)^2 / (4 ln 2)``.  Unbiased for driftless GBM, no jumps."""
    return (high - low) ** 2 / (4.0 * LN2)


def garman_klass(open_: FloatArray, high: FloatArray, low: FloatArray, close: FloatArray) -> FloatArray:
    """Garman-Klass (1980): ``0.5 (ln H/L)^2 - (2 ln 2 - 1)(ln C/O)^2``."""
    return 0.5 * (high - low) ** 2 - (2.0 * LN2 - 1.0) * (close - open_) ** 2


def rogers_satchell(open_: FloatArray, high: FloatArray, low: FloatArray, close: FloatArray) -> FloatArray:
    """Rogers-Satchell (1991): ``ln(H/C) ln(H/O) + ln(L/C) ln(L/O)``; unbiased under drift."""
    return (high - close) * (high - open_) + (low - close) * (low - open_)


def yang_zhang(
    open_: FloatArray, high: FloatArray, low: FloatArray, close: FloatArray, window: int | None = None
) -> FloatArray:
    """Yang-Zhang (2000) variance per day, handling overnight gaps and drift.

    Inputs are log prices per bar *day*, in chronological order (the open of day t
    may differ from the close of day t-1).  The estimator over a window of ``n`` days is

        sigma^2 = s_o^2 + k s_c^2 + (1 - k) mean(RS),   k = 0.34 / (1.34 + (n+1)/(n-1)),

    where ``s_o^2`` / ``s_c^2`` are sample variances of overnight (open - prev close)
    and open-to-close returns.  Returns an array of rolling estimates (NaN until the
    window is full); ``window=None`` uses the whole sample and returns a length-1 array.
    """
    n_all = len(open_)
    overnight = open_[1:] - close[:-1]
    oc = close - open_
    rs = rogers_satchell(open_, high, low, close)
    # align: day t (t >= 1) uses overnight[t-1]
    if window is None:
        window = n_all - 1
        out = np.full(1, np.nan)
        out[0] = _yz_block(overnight, oc[1:], rs[1:], window)
        return out
    if window < 2:
        raise ValueError("window must be >= 2")
    out = np.full(n_all, np.nan)
    for t in range(window, n_all):
        sl = slice(t - window + 1, t + 1)
        out[t] = _yz_block(overnight[sl.start - 1 : sl.stop - 1], oc[sl], rs[sl], window)
    return out


def _yz_block(overnight: FloatArray, oc: FloatArray, rs: FloatArray, n: int) -> float:
    k = 0.34 / (1.34 + (n + 1) / (n - 1))
    return float(np.var(overnight, ddof=1) + k * np.var(oc, ddof=1) + (1.0 - k) * np.mean(rs))


# --------------------------------------------------------------------------- high frequency
def realized_variance(log_prices: FloatArray, step: int = 1, offset: int = 0) -> FloatArray:
    """Sum of squared returns sampled every ``step`` observations, per row.

    ``offset`` selects the sub-grid start (used by the two-scale estimator).
    """
    p = np.atleast_2d(log_prices)[:, offset::step]
    return np.sum(np.diff(p, axis=1) ** 2, axis=1)


def two_scale_rv(log_prices: FloatArray, scale: int) -> FloatArray:
    """Two-scale realized variance (ZMA 2005) with ``scale`` sub-grids.

    ``TSRV = RV_avg - (n_bar / n) RV_all`` where ``RV_avg`` averages the RV of the
    ``scale`` sparse sub-grids and ``RV_all`` is the all-tick RV.  The second term
    estimates (and removes) the noise bias ``2 n omega^2``.  Small-sample adjusted.
    """
    p = np.atleast_2d(log_prices)
    n = p.shape[1] - 1
    if not 1 <= scale < n:
        raise ValueError("scale must satisfy 1 <= scale < number of returns")
    rv_all = realized_variance(p, 1)
    rv_avg = np.mean([realized_variance(p, scale, k) for k in range(scale)], axis=0)
    n_bar = (n - scale + 1) / scale
    tsrv = rv_avg - (n_bar / n) * rv_all
    return tsrv / (1.0 - n_bar / n)


def bipower_variation(log_prices: FloatArray, step: int = 1) -> FloatArray:
    """Bipower variation ``(pi/2) sum |r_i||r_{i-1}|``; consistent for integrated variance under jumps."""
    r = np.diff(np.atleast_2d(log_prices)[:, ::step], axis=1)
    return (np.pi / 2.0) * np.sum(np.abs(r[:, 1:]) * np.abs(r[:, :-1]), axis=1)


def jump_share(log_prices: FloatArray, step: int = 1) -> FloatArray:
    """Relative jump contribution ``max(RV - BV, 0) / RV`` per row."""
    rv = realized_variance(log_prices, step)
    bv = bipower_variation(log_prices, step)
    return np.maximum(rv - bv, 0.0) / rv
