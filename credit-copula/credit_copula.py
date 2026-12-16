"""One-factor copula models of portfolio credit loss and CDO tranche expected losses.

Obligor ``i`` defaults before the horizon when its latent variable falls below the threshold
that reproduces its marginal default probability ``p``:

    Gaussian:  A_i = sqrt(rho) M + sqrt(1 - rho) e_i,             default if A_i < Phi^{-1}(p)
    Student-t: A_i = sqrt(W) (sqrt(rho) M + sqrt(1 - rho) e_i),   default if A_i < t_nu^{-1}(p)

with ``M, e_i`` iid N(0, 1) and ``W = nu / chi2_nu``. Given the factor the defaults are
independent, which gives the exact finite-pool loss distribution by quadrature and Vasicek's
closed-form large-homogeneous-pool (LHP) limit. Tranche expected losses and Gaussian *base
correlations* follow from the loss distribution.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import integrate, optimize, special, stats

_NORM = stats.norm


# ------------------------------------------------------------------ conditional default prob


def conditional_pd(p: float, rho: float, m: np.ndarray | float) -> np.ndarray:
    """Gaussian copula default probability given the systematic factor ``m``."""
    _check(p, rho)
    return _NORM.cdf((_NORM.ppf(p) - np.sqrt(rho) * np.asarray(m)) / np.sqrt(1.0 - rho))


def _check(p: float, rho: float) -> None:
    if not 0.0 < p < 1.0:
        raise ValueError("default probability must be in (0, 1)")
    if not 0.0 <= rho < 1.0:
        raise ValueError("correlation must be in [0, 1)")


# ------------------------------------------------------------------ large homogeneous pool


def lhp_cdf(x: np.ndarray | float, p: float, rho: float) -> np.ndarray:
    """Vasicek's CDF of the portfolio default fraction ``L`` as the pool size goes to infinity.

    ``P(L <= x) = Phi((sqrt(1 - rho) Phi^{-1}(x) - Phi^{-1}(p)) / sqrt(rho))``.
    """
    _check(p, rho)
    if rho == 0.0:
        return np.where(np.asarray(x) >= p, 1.0, 0.0)
    x = np.clip(np.asarray(x, dtype=float), 0.0, 1.0)
    with np.errstate(divide="ignore", invalid="ignore"):
        z = (np.sqrt(1.0 - rho) * _NORM.ppf(x) - _NORM.ppf(p)) / np.sqrt(rho)
    return np.where(x <= 0.0, 0.0, np.where(x >= 1.0, 1.0, _NORM.cdf(z)))


def lhp_quantile(q: float, p: float, rho: float) -> float:
    """Quantile of the LHP default fraction: the Vasicek credit VaR at confidence ``q``."""
    _check(p, rho)
    return float(conditional_pd(p, rho, _NORM.ppf(1.0 - q)))


def lhp_expected_capped_loss(k: float, p: float, rho: float, lgd: float = 1.0) -> float:
    """``E[min(lgd * L, k)]`` under the Gaussian LHP model (an equity tranche's expected loss).

    Computed as ``integral_0^k (1 - F(x)) dx`` with the LHP CDF in loss units.
    """
    if k <= 0.0:
        return 0.0
    k = min(k, lgd)
    val, _ = integrate.quad(lambda x: 1.0 - float(lhp_cdf(x / lgd, p, rho)), 0.0, k, limit=200)
    return float(val)


# ------------------------------------------------------------------ finite pool, exact


def finite_pool_pmf(n: int, p: float, rho: float, n_nodes: int = 120) -> np.ndarray:
    """Exact pmf of the number of defaults in ``n`` homogeneous names (Gaussian copula).

    Integrates the conditional binomial over the factor with Gauss-Hermite quadrature.
    """
    _check(p, rho)
    nodes, weights = np.polynomial.hermite_e.hermegauss(n_nodes)
    weights = weights / weights.sum()
    q = conditional_pd(p, rho, nodes)  # (nodes,)
    k = np.arange(n + 1)
    log_pmf = stats.binom.logpmf(k[None, :], n, q[:, None])
    return np.clip(weights @ np.exp(log_pmf), 0.0, None)


def default_count_moments(n: int, p: float, rho: float) -> tuple[float, float]:
    """Mean and variance of the default count from the pairwise joint default probability."""
    _check(p, rho)
    c = _NORM.ppf(p)
    p2 = stats.multivariate_normal.cdf([c, c], mean=[0.0, 0.0], cov=[[1, rho], [rho, 1]])
    return n * p, n * p * (1 - p) + n * (n - 1) * (p2 - p * p)


# ------------------------------------------------------------------ Monte Carlo


def simulate_default_fractions(
    n: int,
    p: float,
    rho: float,
    n_sims: int,
    copula: str = "gaussian",
    nu: float = 5.0,
    seed: int = 0,
) -> np.ndarray:
    """Simulate the default fraction of an ``n``-name homogeneous pool.

    ``copula`` is ``"gaussian"`` or ``"t"`` (with ``nu`` degrees of freedom). The t copula has
    one shared mixing variable ``W``, so defaults cluster in the tails.
    """
    _check(p, rho)
    rng = np.random.default_rng(seed)
    m = rng.standard_normal(n_sims)
    e = rng.standard_normal((n_sims, n))
    a = np.sqrt(rho) * m[:, None] + np.sqrt(1.0 - rho) * e
    if copula == "gaussian":
        threshold = _NORM.ppf(p)
    elif copula == "t":
        w = nu / rng.chisquare(nu, n_sims)
        a = np.sqrt(w)[:, None] * a
        threshold = stats.t.ppf(p, nu)
    else:
        raise ValueError("copula must be 'gaussian' or 't'")
    return (a < threshold).mean(axis=1)


def simulate_lhp_losses(
    p: float, rho: float, n_sims: int, copula: str = "gaussian", nu: float = 5.0, seed: int = 0
) -> np.ndarray:
    """Draw the LHP default fraction (the conditional PD) for each simulated (M, W)."""
    _check(p, rho)
    rng = np.random.default_rng(seed)
    m = rng.standard_normal(n_sims)
    if copula == "gaussian":
        return conditional_pd(p, rho, m)
    if copula != "t":
        raise ValueError("copula must be 'gaussian' or 't'")
    w = nu / rng.chisquare(nu, n_sims)
    return _NORM.cdf((stats.t.ppf(p, nu) / np.sqrt(w) - np.sqrt(rho) * m) / np.sqrt(1.0 - rho))


# ------------------------------------------------------------------ tranches


@dataclass(frozen=True)
class Tranche:
    """A tranche absorbing portfolio losses between ``attach`` and ``detach`` (loss fractions)."""

    attach: float
    detach: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.attach < self.detach <= 1.0:
            raise ValueError("need 0 <= attach < detach <= 1")

    @property
    def width(self) -> float:
        return self.detach - self.attach


def tranche_loss(losses: np.ndarray, tr: Tranche) -> np.ndarray:
    """Loss to the tranche as a fraction of its own notional, for portfolio losses ``losses``."""
    return (np.clip(losses, tr.attach, tr.detach) - tr.attach) / tr.width


def tranche_expected_loss_mc(losses: np.ndarray, tr: Tranche) -> float:
    """Expected tranche loss (fraction of tranche notional) from simulated portfolio losses."""
    return float(tranche_loss(losses, tr).mean())


def tranche_expected_loss_lhp(tr: Tranche, p: float, rho: float, lgd: float) -> float:
    """Gaussian LHP expected tranche loss (fraction of tranche notional)."""
    hi = lhp_expected_capped_loss(tr.detach, p, rho, lgd)
    lo = lhp_expected_capped_loss(tr.attach, p, rho, lgd)
    return (hi - lo) / tr.width


def base_correlations(
    tranche_els: list[float],
    tranches: list[Tranche],
    p: float,
    lgd: float,
) -> list[float]:
    """Gaussian base correlations implied by tranche expected losses (adjacent tranches).

    The equity tranche ``[0, d1]`` is matched directly. A tranche ``[a, d]`` then solves
    ``E_{rho_d}[min(L, d)] = EL * (d - a) + E_{rho_a}[min(L, a)]`` for ``rho_d``, which is
    well posed because ``E[min(L, K)]`` is strictly decreasing in correlation.
    """
    out: list[float] = []
    for i, (tr, el) in enumerate(zip(tranches, tranche_els)):
        if i == 0 and tr.attach > 0:
            raise ValueError("first tranche must attach at 0")
        prev = 0.0 if i == 0 else lhp_expected_capped_loss(tr.attach, p, out[-1], lgd)
        target = el * tr.width + prev

        def f(r: float, k=tr.detach, t=target) -> float:
            return lhp_expected_capped_loss(k, p, r, lgd) - t

        lo, hi = 1e-4, 0.999
        if f(lo) < 0 or f(hi) > 0:
            raise ValueError(f"tranche {i} expected loss {el:.4f} not attainable by Gaussian base correlation")
        out.append(float(optimize.brentq(f, lo, hi, xtol=1e-10)))
    return out


def tail_dependence_t(rho_latent: float, nu: float) -> float:
    """Lower tail dependence coefficient of the bivariate t copula (zero for the Gaussian).

    ``lambda = 2 * t_{nu+1}(-sqrt((nu + 1)(1 - r) / (1 + r)))`` with ``r`` the latent correlation.
    """
    return float(2.0 * stats.t.cdf(-np.sqrt((nu + 1.0) * (1.0 - rho_latent) / (1.0 + rho_latent)), nu + 1.0))
