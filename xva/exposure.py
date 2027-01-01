"""Interest-rate swap exposure profiles, netting, collateral and unilateral CVA."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from hull_white import HullWhite


@dataclass(frozen=True)
class Swap:
    """Unit-notional vanilla swap starting at 0 with ``freq`` payments per year. Payer pays fixed."""

    rate: float
    maturity: float
    freq: int = 4
    payer: bool = True
    notional: float = 1.0

    @property
    def tau(self) -> float:
        return 1.0 / self.freq

    @property
    def pay_times(self) -> np.ndarray:
        n = int(round(self.maturity * self.freq))
        return np.arange(1, n + 1) * self.tau


def par_rate(model: HullWhite, maturity: float, freq: int = 4) -> float:
    """Par swap rate on the model's initial curve."""
    sw = Swap(0.0, maturity, freq)
    p = model.p0(sw.pay_times)
    return float((1 - p[-1]) / (sw.tau * p.sum()))


def swap_values(model: HullWhite, swap: Swap, times: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Mark-to-market of ``swap`` on every path and grid date, shape ``(n_paths, len(times))``.

    Cash flows paid on or before ``t`` are excluded (exposure just after payment). The current
    floating period's rate was fixed at the last reset, so the floating leg is
    ``P(t, T_next) / P(T_prev, T_next) - P(t, T_n)``; resets must lie on the grid.
    """
    times = np.asarray(times, dtype=float)
    dt = times[1] - times[0]
    pay = swap.pay_times
    tol = 1e-9
    out = np.zeros_like(x)
    for j, t in enumerate(times):
        remaining = pay[pay > t + tol]
        if remaining.size == 0:
            continue
        t_next = remaining[0]
        t_prev = t_next - swap.tau
        k = int(round(t_prev / dt))
        if abs(times[k] - t_prev) > 1e-8:
            raise ValueError("swap reset dates must lie on the simulation grid")
        p_reset = model.bond(t_prev, t_next, x[:, k])
        floating = model.bond(t, t_next, x[:, j]) / p_reset - model.bond(t, pay[-1], x[:, j])
        fixed = swap.rate * swap.tau * sum(model.bond(t, T, x[:, j]) for T in remaining)
        v = floating - fixed
        out[:, j] = (v if swap.payer else -v) * swap.notional
    return out


def collateralised_exposure(
    v: np.ndarray, threshold: float = 0.0, mpor_steps: int = 1, min_transfer: float = 0.0
) -> np.ndarray:
    """Positive exposure after variation margin with a margin period of risk of ``mpor_steps`` grid steps.

    Collateral held at ``t`` is the symmetric-CSA call on the portfolio value observed one MPOR
    earlier: ``C = (V' - H)^+ - (-V' - H)^+`` with ``V' = V(t - MPOR)``. Margin calls below
    ``min_transfer`` are ignored (held collateral is then the last valid call; approximated here
    by rounding the call down to the nearest multiple of ``min_transfer``).
    """
    lagged = np.zeros_like(v)
    lagged[:, mpor_steps:] = v[:, :-mpor_steps]
    lagged[:, :mpor_steps] = v[:, :1]
    call = np.maximum(lagged - threshold, 0.0) - np.maximum(-lagged - threshold, 0.0)
    if min_transfer > 0:
        call = np.sign(call) * np.floor(np.abs(call) / min_transfer) * min_transfer
    return np.maximum(v - call, 0.0)


def exposure_profile(v: np.ndarray, df: np.ndarray, quantile: float = 0.975) -> dict[str, np.ndarray]:
    """EE, discounted EE, PFE and ENE from simulated portfolio values ``v``."""
    pos = np.maximum(v, 0.0)
    return {
        "ee": pos.mean(axis=0),
        "dee": (df * pos).mean(axis=0),
        "pfe": np.quantile(pos, quantile, axis=0),
        "ene": np.maximum(-v, 0.0).mean(axis=0),
        "dene": (df * np.maximum(-v, 0.0)).mean(axis=0),
    }


def cva(dee: np.ndarray, times: np.ndarray, hazard: float, recovery: float = 0.4) -> float:
    """Unilateral CVA ``(1-R) * sum 0.5 (DEE_{i-1}+DEE_i) (Q_{i-1} - Q_i)`` with flat hazard ``hazard``."""
    q = np.exp(-hazard * np.asarray(times))
    return float((1 - recovery) * np.sum(0.5 * (dee[1:] + dee[:-1]) * (q[:-1] - q[1:])))


def analytic_dee(model: HullWhite, swap: Swap, times: np.ndarray) -> np.ndarray:
    """Exact discounted EE of a single swap at its reset dates (NaN elsewhere).

    ``E[D(0,t) V(t)^+]`` is the price of the European swaption expiring at ``t`` into the
    remaining swap, which Jamshidian's decomposition prices in closed form.
    """
    out = np.full(len(times), np.nan)
    pay = swap.pay_times
    for j, t in enumerate(times):
        if t <= 0:
            out[j] = max(0.0, 0.0)
            continue
        on_reset = np.any(np.abs(t - (pay - swap.tau)) < 1e-9)
        if not on_reset:
            continue
        remaining = pay[pay > t + 1e-9]
        out[j] = swap.notional * model.swaption(t, remaining, swap.rate, swap.payer)
    return out
