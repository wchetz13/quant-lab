"""Multi-horizon (h-day cumulative variance) rolling forecasts for GJR-GARCH and EGARCH.

Origin ``t`` uses only ``r[:t]`` and forecasts the realised cumulative variance
``sum(r[t:t+h]**2)``. Parameters are re-estimated every ``refit_every`` origins on an expanding
window; between refits only the variance state is updated, so no future return leaks in.
"""

from __future__ import annotations

import numpy as np

from egarch import EgarchFit, egarch_filter, fit_egarch
from garch import GarchFit, fit_garch, variance_filter


def realised_cumulative(r: np.ndarray, horizon: int) -> np.ndarray:
    """Element t is sum(r[t:t+horizon]**2); NaN where the window runs past the sample."""
    sq = np.cumsum(np.insert(np.asarray(r, dtype=float) ** 2, 0, 0.0))
    out = np.full(len(r), np.nan)
    n = len(r) - horizon + 1
    out[:n] = sq[horizon : horizon + n] - sq[:n]
    return out


def _gjr_path_forecast(fit: GarchFit, s2_next: np.ndarray, horizons: list[int]) -> dict[int, np.ndarray]:
    """Cumulative h-day variance forecasts from one-step variances ``s2_next`` (vectorised)."""
    v, p = fit.long_run_variance, fit.persistence
    out = {}
    for h in horizons:
        geo = (1 - p**h) / (1 - p) if p < 1 else float(h)
        out[h] = h * v + (s2_next - v) * geo
    return out


def rolling_multihorizon(
    r: np.ndarray, start: int, horizons: list[int], model: str, refit_every: int = 63,
    dist: str = "t",
) -> dict[int, np.ndarray]:
    """Cumulative variance forecasts for h in ``horizons`` at every origin t >= start.

    ``model`` is ``'gjr'`` or ``'egarch'``. Entries before ``start`` are NaN.
    """
    if model not in ("gjr", "egarch"):
        raise ValueError("model must be 'gjr' or 'egarch'")
    r = np.asarray(r, dtype=float)
    out = {h: np.full(len(r), np.nan) for h in horizons}
    for t0 in range(start, len(r), refit_every):
        t1 = min(t0 + refit_every, len(r))
        hist = r[:t0]
        v0 = float(np.var(hist))
        if model == "gjr":
            gfit = fit_garch(hist, leverage=True, dist=dist)
            s2 = variance_filter(r[: t1 - 1], gfit.omega, gfit.alpha, gfit.gamma, gfit.beta, v0)
            # variance_filter(r[:k]) yields sigma^2 for obs 0..k; s2[t] is sigma^2 of r_t.
            block = _gjr_path_forecast(gfit, s2[t0:t1], horizons)
        else:
            efit: EgarchFit = fit_egarch(hist, dist=dist)
            scale = float(np.std(hist))
            u = r[: t1 - 1] / scale
            shift = np.log(scale**2)
            x = egarch_filter(u, efit.omega - (1 - efit.beta) * shift, efit.alpha, efit.gamma,
                              efit.beta, efit.abs_mean, 0.0) + shift
            block = {h: np.empty(t1 - t0) for h in horizons}
            hmax = max(horizons)
            for i, t in enumerate(range(t0, t1)):
                path = np.cumsum(efit.forecast(hmax, x_next=float(x[t])))
                for h in horizons:
                    block[h][i] = path[h - 1]
        for h in horizons:
            out[h][t0:t1] = block[h]
    return out


def flat_multihorizon(one_step: np.ndarray, horizons: list[int]) -> dict[int, np.ndarray]:
    """Constant-variance extrapolation (EWMA, rolling window): h times the one-step forecast."""
    return {h: h * np.asarray(one_step, dtype=float) for h in horizons}
