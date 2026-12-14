"""Credit default swap pricing and hazard-rate curve bootstrapping.

Model: deterministic interest rates (flat continuously compounded rate ``r``) and a
piecewise-constant default intensity ``lambda(t)``.  The survival probability is
``Q(t) = exp(-int_0^t lambda(s) ds)``.

A CDS with maturity ``T`` pays a running coupon ``c`` on the outstanding notional at the
payment dates ``t_1 < ... < t_n = T`` and pays ``(1 - R)`` if the reference entity defaults
first.  With ``D(t) = exp(-r t)``::

    protection  = (1 - R) * int_0^T D(s) (-dQ(s))                       (exact, per interval)
    risky annuity RPV01 = sum_i dt_i D(t_i) Q(t_i)                       (coupons if no default)
                        + sum_i dt_i/2 * D(t_i) (Q(t_{i-1}) - Q(t_i))   (accrual on default)
    par spread  = protection / RPV01

Both legs are per unit notional.  The accrual-on-default term assumes a default occurs in the
middle of the coupon period on average, the standard approximation.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "HazardCurve",
    "payment_times",
    "risky_annuity",
    "protection_leg",
    "par_spread",
    "cds_value",
    "upfront",
    "bootstrap",
    "cs01",
    "credit_triangle",
]


@dataclass(frozen=True)
class HazardCurve:
    """Piecewise-constant hazard rates.

    ``knots[i]`` is the right end of the i-th interval, so ``hazards[i]`` applies on
    ``(knots[i-1], knots[i]]`` with ``knots[-1]`` extended to infinity beyond the last knot.
    """

    knots: np.ndarray
    hazards: np.ndarray

    def __post_init__(self) -> None:
        k = np.asarray(self.knots, dtype=float)
        h = np.asarray(self.hazards, dtype=float)
        if k.ndim != 1 or k.shape != h.shape or k.size == 0:
            raise ValueError("knots and hazards must be non-empty 1-D arrays of equal length")
        if k[0] <= 0 or np.any(np.diff(k) <= 0):
            raise ValueError("knots must be positive and strictly increasing")
        if np.any(h < 0):
            raise ValueError("hazard rates must be non-negative")
        object.__setattr__(self, "knots", k)
        object.__setattr__(self, "hazards", h)

    def cumulative_hazard(self, t: float | np.ndarray) -> np.ndarray:
        """Integrated hazard ``Lambda(t) = int_0^t lambda(s) ds``."""
        t = np.asarray(t, dtype=float)
        starts = np.concatenate(([0.0], self.knots[:-1]))
        ends = self.knots.copy()
        ends[-1] = np.inf
        time_in = np.clip(t[..., None], starts, ends) - starts
        return time_in @ self.hazards

    def survival(self, t: float | np.ndarray) -> np.ndarray:
        """Survival probability ``Q(t)``."""
        return np.exp(-self.cumulative_hazard(t))


def payment_times(maturity: float, freq: int = 4) -> np.ndarray:
    """Coupon dates ``dt, 2 dt, ..., maturity`` with ``dt = 1/freq`` (maturity on the grid)."""
    n = int(round(maturity * freq))
    if n < 1 or abs(n / freq - maturity) > 1e-9:
        raise ValueError("maturity must be a positive multiple of the coupon period")
    return np.arange(1, n + 1) / freq


def risky_annuity(curve: HazardCurve, r: float, maturity: float, freq: int = 4) -> float:
    """Risky PV01: PV of 1 per year of coupon, including accrual on default."""
    t = payment_times(maturity, freq)
    dt = 1.0 / freq
    q = curve.survival(np.concatenate(([0.0], t)))
    disc = np.exp(-r * t)
    return float(np.sum(dt * disc * q[1:]) + np.sum(0.5 * dt * disc * (q[:-1] - q[1:])))


def protection_leg(curve: HazardCurve, r: float, maturity: float, recovery: float) -> float:
    """PV of the contingent leg ``(1-R) int_0^T e^{-rs} lambda(s) Q(s) ds``, exact per interval."""
    edges = np.concatenate(([0.0], curve.knots[curve.knots < maturity], [maturity]))
    total = 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        lam = float(curve.hazards[np.searchsorted(curve.knots, a, side="right")])
        k = r + lam
        qa = float(curve.survival(a))
        # int_a^b lam * e^{-r s} * Q(a) e^{-lam (s-a)} ds
        seg = lam * qa * np.exp(-r * a) * (-np.expm1(-k * (b - a))) / k if k > 0 else lam * qa * (b - a)
        total += seg
    return (1.0 - recovery) * total


def par_spread(curve: HazardCurve, r: float, maturity: float, recovery: float, freq: int = 4) -> float:
    """Running coupon that makes the CDS worth zero at inception."""
    return protection_leg(curve, r, maturity, recovery) / risky_annuity(curve, r, maturity, freq)


def cds_value(
    curve: HazardCurve,
    r: float,
    maturity: float,
    recovery: float,
    coupon: float,
    freq: int = 4,
) -> float:
    """Value to the protection *buyer* per unit notional: protection minus coupons paid."""
    return protection_leg(curve, r, maturity, recovery) - coupon * risky_annuity(curve, r, maturity, freq)


def upfront(
    curve: HazardCurve, r: float, maturity: float, recovery: float, coupon: float = 0.01, freq: int = 4
) -> float:
    """Upfront paid by the protection buyer for a standard-coupon contract (e.g. 100 or 500 bp)."""
    return cds_value(curve, r, maturity, recovery, coupon, freq)


def bootstrap(
    tenors: np.ndarray,
    spreads: np.ndarray,
    r: float,
    recovery: float,
    freq: int = 4,
) -> HazardCurve:
    """Bootstrap piecewise-constant hazards so each quoted par spread is repriced exactly.

    Parameters
    ----------
    tenors: increasing CDS maturities in years (multiples of ``1/freq``).
    spreads: par spreads as decimals (0.01 = 100 bp).
    """
    tenors = np.asarray(tenors, dtype=float)
    spreads = np.asarray(spreads, dtype=float)
    if tenors.shape != spreads.shape or tenors.ndim != 1:
        raise ValueError("tenors and spreads must be 1-D arrays of equal length")
    if not 0.0 <= recovery < 1.0:
        raise ValueError("recovery must be in [0, 1)")
    hazards: list[float] = []
    for i, (T, s) in enumerate(zip(tenors, spreads)):

        def objective(lam: float, i: int = i, T: float = T, s: float = s) -> float:
            c = HazardCurve(tenors[: i + 1], np.array(hazards + [lam]))
            return par_spread(c, r, T, recovery, freq) - s

        # Par spread is increasing in the last hazard rate; widen the bracket until it straddles.
        hi = max(1.0, 5.0 * s / (1.0 - recovery))
        while objective(hi) < 0:
            hi *= 2.0
            if hi > 1e4:
                raise ValueError(f"no non-negative hazard rate reprices the {T}y spread")
        if objective(0.0) > 0:
            raise ValueError(
                f"{T}y spread is inconsistent with the shorter tenors (would need a negative hazard)"
            )
        hazards.append(brentq(objective, 0.0, hi, xtol=1e-14, rtol=1e-13))
    return HazardCurve(tenors, np.array(hazards))


def cs01(
    tenors: np.ndarray,
    spreads: np.ndarray,
    r: float,
    recovery: float,
    maturity: float,
    coupon: float,
    bump: float = 1e-4,
    freq: int = 4,
) -> float:
    """Parallel CS01: change in buyer value for a 1 bp rise in all quoted spreads (re-bootstrapped)."""
    base = bootstrap(tenors, spreads, r, recovery, freq)
    up = bootstrap(tenors, np.asarray(spreads) + bump, r, recovery, freq)
    v0 = cds_value(base, r, maturity, recovery, coupon, freq)
    v1 = cds_value(up, r, maturity, recovery, coupon, freq)
    return (v1 - v0) / (bump / 1e-4)


def credit_triangle(spread: float, recovery: float) -> float:
    """Rule-of-thumb hazard rate ``s / (1 - R)`` (exact for a flat curve in continuous time)."""
    return spread / (1.0 - recovery)
