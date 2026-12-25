"""Extreme value theory for tail risk: peaks over threshold with the generalised Pareto law.

By the Pickands-Balkema-de Haan theorem, losses above a high threshold ``u`` have excesses that
are approximately generalised Pareto (GPD) with shape ``xi`` and scale ``beta``:

    P(L - u > y | L > u) = 1 - (1 + xi * y / beta) ** (-1 / xi).

Fitting that tail and inverting it gives VaR and Expected Shortfall at probabilities far
beyond what the empirical quantile can reach. Conventions: ``losses`` are positive for losses
(``L = -r``), ``alpha`` is the tail probability (0.001 means 99.9% VaR), and VaR/ES are returned
as positive loss numbers.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


# --------------------------------------------------------------------------- GPD fitting


@dataclass(frozen=True)
class GPDFit:
    """Generalised Pareto fit to excesses over a threshold."""

    xi: float
    beta: float
    threshold: float
    n_total: int
    n_exceed: int

    @property
    def se_xi(self) -> float:
        """Asymptotic standard error of ``xi`` (valid for ``xi > -1/2``)."""
        return float((1.0 + self.xi) / np.sqrt(self.n_exceed))

    @property
    def se_beta(self) -> float:
        """Asymptotic standard error of ``beta`` (valid for ``xi > -1/2``)."""
        return float(self.beta * np.sqrt(2.0 * (1.0 + self.xi) / self.n_exceed))


def gpd_neg_loglik(params: np.ndarray, y: np.ndarray) -> float:
    """Negative GPD log-likelihood of excesses ``y`` at ``params = (xi, beta)``."""
    xi, beta = params
    if beta <= 0.0:
        return np.inf
    z = y / beta
    if abs(xi) < 1e-8:  # exponential limit
        return float(y.size * np.log(beta) + z.sum())
    t = 1.0 + xi * z
    if np.any(t <= 0.0):
        return np.inf
    return float(y.size * np.log(beta) + (1.0 + 1.0 / xi) * np.log(t).sum())


def fit_gpd_pwm(y: np.ndarray) -> tuple[float, float]:
    """Hosking-Wallis probability-weighted-moment estimates ``(xi, beta)``.

    Closed form and robust, so it is used as the starting point for maximum likelihood.
    Requires ``xi < 1/2``.
    """
    y = np.sort(np.asarray(y, dtype=float))
    n = y.size
    a0 = y.mean()
    a1 = np.mean(y * (n - np.arange(1, n + 1)) / (n - 1))  # E[Y (1 - F)]
    xi = 2.0 - a0 / (a0 - 2.0 * a1)
    beta = 2.0 * a0 * a1 / (a0 - 2.0 * a1)
    return float(xi), float(beta)


def fit_gpd(y: np.ndarray) -> tuple[float, float]:
    """Maximum likelihood ``(xi, beta)`` for excesses ``y`` (all positive).

    Nelder-Mead on the exact likelihood, started from the PWM estimate. The likelihood is
    unbounded for ``xi < -1``; the search is kept in the usual regular region ``xi > -1/2``.
    """
    y = np.asarray(y, dtype=float)
    if y.size < 10:
        raise ValueError("need at least 10 excesses to fit a GPD")
    xi0, b0 = fit_gpd_pwm(y)
    xi0 = float(np.clip(xi0, -0.4, 0.9))
    b0 = b0 if b0 > 0 else float(y.mean())

    def objective(p: np.ndarray) -> float:
        return np.inf if p[0] <= -0.5 else gpd_neg_loglik(p, y)

    res = optimize.minimize(
        objective, [xi0, b0], method="Nelder-Mead", options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 2000}
    )
    return float(res.x[0]), float(res.x[1])


def fit_pot(losses: np.ndarray, threshold_quantile: float = 0.95) -> GPDFit:
    """Fit a GPD to the excesses of ``losses`` above their empirical ``threshold_quantile``."""
    losses = np.asarray(losses, dtype=float)
    u = float(np.quantile(losses, threshold_quantile))
    y = losses[losses > u] - u
    xi, beta = fit_gpd(y)
    return GPDFit(xi=xi, beta=beta, threshold=u, n_total=losses.size, n_exceed=y.size)


# --------------------------------------------------------------------------- tail risk


def gpd_var(fit: GPDFit, alpha: float) -> float:
    """Tail VaR at probability ``alpha``: ``u + beta/xi * ((alpha n / N_u)^-xi - 1)``."""
    p_exceed = fit.n_exceed / fit.n_total
    if alpha >= p_exceed:
        raise ValueError("alpha must be below the threshold exceedance probability")
    ratio = alpha / p_exceed
    if abs(fit.xi) < 1e-8:
        return fit.threshold - fit.beta * np.log(ratio)
    return fit.threshold + fit.beta / fit.xi * (ratio ** (-fit.xi) - 1.0)


def gpd_es(fit: GPDFit, alpha: float) -> float:
    """Tail ES: ``VaR / (1 - xi) + (beta - xi u) / (1 - xi)``; infinite when ``xi >= 1``."""
    if fit.xi >= 1.0:
        return float("inf")
    var = gpd_var(fit, alpha)
    return var / (1.0 - fit.xi) + (fit.beta - fit.xi * fit.threshold) / (1.0 - fit.xi)


def hill_estimator(losses: np.ndarray, k: int) -> float:
    """Hill estimate of the tail index ``xi`` from the ``k`` largest losses (positive tail)."""
    x = np.sort(np.asarray(losses, dtype=float))[::-1]
    if not 1 <= k < x.size:
        raise ValueError("k must satisfy 1 <= k < n")
    if x[k] <= 0:
        raise ValueError("Hill estimator needs positive order statistics")
    return float(np.mean(np.log(x[:k]) - np.log(x[k])))


def mean_excess(losses: np.ndarray, thresholds: np.ndarray) -> np.ndarray:
    """Empirical mean excess ``e(u) = E[L - u | L > u]``; linear in ``u`` for a GPD tail."""
    losses = np.asarray(losses, dtype=float)
    return np.array([np.mean(losses[losses > u] - u) if np.any(losses > u) else np.nan for u in thresholds])


# --------------------------------------------------------------------------- reference tails


def student_t_var_es(alpha: float, nu: float, scale: float = 1.0) -> tuple[float, float]:
    """Exact VaR and ES of a zero-mean Student-t loss with ``nu > 1`` degrees of freedom."""
    q = stats.t.ppf(1.0 - alpha, nu)
    es = stats.t.pdf(q, nu) * (nu + q**2) / ((nu - 1.0) * alpha)
    return float(scale * q), float(scale * es)


def historical_var_es(losses: np.ndarray, alpha: float) -> tuple[float, float]:
    """Empirical VaR (order-statistic quantile) and ES (mean of losses at or beyond it)."""
    losses = np.asarray(losses, dtype=float)
    var = float(np.quantile(losses, 1.0 - alpha))
    return var, float(losses[losses >= var].mean())


def gaussian_var_es(losses: np.ndarray, alpha: float) -> tuple[float, float]:
    """Normal-model VaR and ES with the sample mean and standard deviation."""
    mu, sd = float(np.mean(losses)), float(np.std(losses, ddof=1))
    z = stats.norm.ppf(1.0 - alpha)
    return mu + sd * z, mu + sd * stats.norm.pdf(z) / alpha


# --------------------------------------------------------------------------- conditional EVT


def ewma_vol(returns: np.ndarray, lam: float = 0.94) -> np.ndarray:
    """RiskMetrics volatility ``sigma_t`` known at the close of ``t-1`` (uses returns < t only)."""
    r = np.asarray(returns, dtype=float)
    var = np.empty_like(r)
    var[0] = r[: min(30, r.size)].var()
    for t in range(1, r.size):
        var[t] = lam * var[t - 1] + (1.0 - lam) * r[t - 1] ** 2
    return np.sqrt(var)


def rolling_forecasts(
    returns: np.ndarray, window: int, alpha: float, threshold_quantile: float = 0.90
) -> dict[str, np.ndarray]:
    """One-day-ahead VaR for each day ``t >= window`` from four estimators.

    ``Historical`` and ``Gaussian`` use the raw window. ``EVT`` fits a GPD to the raw window
    losses. ``Cond. EVT`` is McNeil-Frey: standardise window losses by EWMA volatility, fit the
    GPD tail of the standardised residuals, and rescale by today's volatility forecast.
    """
    r = np.asarray(returns, dtype=float)
    sigma = ewma_vol(r)
    out = {k: np.full(r.size - window, np.nan) for k in ("Historical", "Gaussian", "EVT", "Cond. EVT")}
    for i, t in enumerate(range(window, r.size)):
        losses = -r[t - window : t]
        out["Historical"][i] = historical_var_es(losses, alpha)[0]
        out["Gaussian"][i] = gaussian_var_es(losses, alpha)[0]
        out["EVT"][i] = gpd_var(fit_pot(losses, threshold_quantile), alpha)
        z = losses / sigma[t - window : t]
        out["Cond. EVT"][i] = sigma[t] * gpd_var(fit_pot(z, threshold_quantile), alpha)
    return out


def kupiec_pvalue(n_violations: int, n: int, alpha: float) -> float:
    """Kupiec proportion-of-failures test p-value (``chi^2_1``)."""
    x, pi = n_violations, n_violations / n
    ll0 = (n - x) * np.log(1.0 - alpha) + x * np.log(alpha)
    ll1 = (n - x) * np.log(1.0 - pi) if x < n else 0.0
    ll1 += x * np.log(pi) if x > 0 else 0.0
    return float(stats.chi2.sf(max(-2.0 * (ll0 - ll1), 0.0), 1))


def simulate_garch_t(
    n: int, omega: float = 2e-6, a: float = 0.09, b: float = 0.90, nu: float = 5.0, seed: int = 0, burn: int = 500
) -> np.ndarray:
    """GARCH(1,1) returns with unit-variance Student-t innovations."""
    rng = np.random.default_rng(seed)
    z = rng.standard_t(nu, n + burn) * np.sqrt((nu - 2.0) / nu)
    h = omega / (1.0 - a - b)
    r = np.empty(n + burn)
    for t in range(n + burn):
        r[t] = np.sqrt(h) * z[t]
        h = omega + a * r[t] ** 2 + b * h
    return r[burn:]
