"""Fixed-rate bond pricing and interest-rate risk on a bootstrapped discount curve.

Prices come from discounting on a `DiscountCurve`. Risk is measured two ways:

* **Yield-based** measures (Macaulay/modified duration, convexity) under a flat yield.
* **Curve-based** key-rate durations: each market quote (deposit or par swap) is bumped by one basis
  point, the curve is re-bootstrapped and the bond is repriced. Because the bumped objects are the
  hedging instruments themselves, the resulting sensitivities can be used to build a hedge directly.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import brentq

from yield_curve import Deposit, DiscountCurve, Swap, bootstrap, par_swap_rate

BP = 1e-4


@dataclass(frozen=True)
class Bond:
    """Fixed-rate bond with annual coupons at 1, 2, ..., maturity and a bullet redemption of `face`."""

    maturity: int
    coupon: float
    face: float = 100.0

    def __post_init__(self) -> None:
        if self.maturity < 1 or int(self.maturity) != self.maturity:
            raise ValueError("bond maturity must be a whole number of years >= 1")

    def cashflows(self) -> tuple[np.ndarray, np.ndarray]:
        """Payment times and amounts."""
        t = np.arange(1, int(self.maturity) + 1, dtype=float)
        cf = np.full(t.shape, self.coupon * self.face)
        cf[-1] += self.face
        return t, cf


def price(bond: Bond, curve: DiscountCurve) -> float:
    """Present value of the bond's cash flows on the curve."""
    t, cf = bond.cashflows()
    return float(np.dot(cf, curve.df(t)))


def price_from_yield(bond: Bond, y: float) -> float:
    """Price under an annually compounded flat yield `y`."""
    t, cf = bond.cashflows()
    return float(np.dot(cf, (1.0 + y) ** -t))


def yield_to_maturity(bond: Bond, market_price: float) -> float:
    """Annually compounded yield that reproduces `market_price`."""
    return float(brentq(lambda y: price_from_yield(bond, y) - market_price, -0.5, 1.0, xtol=1e-14))


def macaulay_duration(bond: Bond, y: float) -> float:
    """Present-value-weighted average payment time."""
    t, cf = bond.cashflows()
    pv = cf * (1.0 + y) ** -t
    return float(np.dot(t, pv) / pv.sum())


def modified_duration(bond: Bond, y: float) -> float:
    """-(1/P) dP/dy for an annually compounded yield."""
    return macaulay_duration(bond, y) / (1.0 + y)


def convexity(bond: Bond, y: float) -> float:
    """(1/P) d2P/dy2 for an annually compounded yield."""
    t, cf = bond.cashflows()
    pv = cf * (1.0 + y) ** -t
    return float(np.dot(t * (t + 1.0), pv) / (pv.sum() * (1.0 + y) ** 2))


def taylor_price(bond: Bond, y0: float, dy: float) -> tuple[float, float]:
    """Duration-only and duration-plus-convexity price estimates after a yield shift `dy`."""
    p0 = price_from_yield(bond, y0)
    d, c = modified_duration(bond, y0), convexity(bond, y0)
    return p0 * (1.0 - d * dy), p0 * (1.0 - d * dy + 0.5 * c * dy**2)


def bump_instruments(instruments: list[Deposit | Swap], shifts: np.ndarray) -> list[Deposit | Swap]:
    """Add `shifts[i]` to the quote of instrument i."""
    return [replace(inst, rate=inst.rate + s) for inst, s in zip(instruments, shifts)]


def key_rate_dv01(bond: Bond, instruments: list[Deposit | Swap], bump: float = BP) -> np.ndarray:
    """Price change per +1bp in each market quote, with the curve re-bootstrapped (central difference).

    Entry i is the (negative) dollar sensitivity of the bond to instrument i, in price units per bp.
    """
    out = np.empty(len(instruments))
    for i in range(len(instruments)):
        up = np.zeros(len(instruments))
        up[i] = bump
        p_up = price(bond, bootstrap(bump_instruments(instruments, up)))
        p_dn = price(bond, bootstrap(bump_instruments(instruments, -up)))
        out[i] = (p_up - p_dn) / (2.0 * bump / BP)
    return out


def parallel_dv01(bond: Bond, instruments: list[Deposit | Swap], bump: float = BP) -> float:
    """Price change per +1bp parallel move of every market quote."""
    shifts = np.full(len(instruments), bump)
    p_up = price(bond, bootstrap(bump_instruments(instruments, shifts)))
    p_dn = price(bond, bootstrap(bump_instruments(instruments, -shifts)))
    return (p_up - p_dn) / (2.0 * bump / BP)


def swap_value(curve: DiscountCurve, maturity: int, strike: float, notional: float = 100.0) -> float:
    """Value to the receiver of a fixed-rate annual swap: notional * (strike * annuity - (1 - D(T)))."""
    pay = np.arange(1, int(maturity) + 1, dtype=float)
    return float(notional * (strike * curve.df(pay).sum() - (1.0 - curve.df(maturity))))


def swap_dv01(maturity: int, instruments: list[Deposit | Swap], bump: float = BP, notional: float = 100.0) -> np.ndarray:
    """Sensitivity of a receive-fixed swap's value to each market quote, per bp.

    The swap is struck at today's par rate, which is held fixed across bumps.
    """
    base = bootstrap(instruments)
    strike = par_swap_rate(base, maturity)
    out = np.empty(len(instruments))
    for i in range(len(instruments)):
        up = np.zeros(len(instruments))
        up[i] = bump
        v_up = swap_value(bootstrap(bump_instruments(instruments, up)), maturity, strike, notional)
        v_dn = swap_value(bootstrap(bump_instruments(instruments, -up)), maturity, strike, notional)
        out[i] = (v_up - v_dn) / (2.0 * bump / BP)
    return out


def hedge_ratios(bond_krd: np.ndarray, swap_krds: np.ndarray, rows: list[int]) -> np.ndarray:
    """Multiples of the reference notional of each hedge swap that cancel the bond's sensitivities on `rows`.

    `swap_krds` has shape (n_hedges, n_instruments), computed for the reference notional. Solves
    bond_krd[rows] + n @ swap_krds[:, rows] = 0 (least squares if the system is not square).
    """
    a = swap_krds[:, rows].T
    return np.linalg.solve(a, -bond_krd[rows]) if a.shape[0] == a.shape[1] else np.linalg.lstsq(a, -bond_krd[rows], rcond=None)[0]
