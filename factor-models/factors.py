"""Linear factor models: time-series regressions, robust inference, the GRS test and Fama-MacBeth.

Conventions: ``T`` observations, ``N`` test assets, ``K`` factors. Returns are *excess* returns.
All functions are pure NumPy/SciPy so the statistics can be checked against closed forms.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

FloatArray = np.ndarray


# --------------------------------------------------------------------------- simulation
@dataclass(frozen=True)
class FactorMarket:
    """Simulated panel from ``r_it = alpha_i + b_i' f_t + e_it``."""

    returns: FloatArray   # (T, N) excess returns
    factors: FloatArray   # (T, K)
    alphas: FloatArray    # (N,)
    betas: FloatArray     # (N, K)


def simulate_factor_market(
    T: int,
    N: int,
    premia: FloatArray | list[float],
    factor_vol: FloatArray | list[float],
    idio_vol: float = 0.02,
    alphas: FloatArray | None = None,
    factor_corr: float = 0.0,
    seed: int = 0,
) -> FactorMarket:
    """Simulate a K-factor market with i.i.d. Gaussian factors and idiosyncratic noise.

    Betas are drawn N(1, 0.5^2) for the first factor and N(0, 0.5^2) otherwise.
    ``factor_corr`` is the common pairwise correlation between factors.
    """
    rng = np.random.default_rng(seed)
    mu = np.asarray(premia, float)
    sd = np.asarray(factor_vol, float)
    K = mu.size
    corr = np.full((K, K), factor_corr)
    np.fill_diagonal(corr, 1.0)
    cov = corr * np.outer(sd, sd)
    f = rng.multivariate_normal(mu, cov, size=T)
    b = rng.normal(0.0, 0.5, size=(N, K))
    b[:, 0] += 1.0
    a = np.zeros(N) if alphas is None else np.asarray(alphas, float)
    e = rng.normal(0.0, idio_vol, size=(T, N))
    return FactorMarket(a + f @ b.T + e, f, a, b)


# --------------------------------------------------------------------------- OLS + covariance
def _design(X: FloatArray, add_const: bool) -> FloatArray:
    X = np.asarray(X, float)
    if X.ndim == 1:
        X = X[:, None]
    return np.column_stack([np.ones(len(X)), X]) if add_const else X


def newey_west_cov(X: FloatArray, resid: FloatArray, lags: int | None = None) -> FloatArray:
    """Newey-West (1987) HAC covariance of the OLS coefficients, Bartlett kernel.

    ``lags=0`` gives White's HC0 estimator. Default lag is ``floor(4 (T/100)^(2/9))``.
    """
    T = X.shape[0]
    if lags is None:
        lags = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    xu = X * resid[:, None]
    S = xu.T @ xu
    for ell in range(1, lags + 1):
        w = 1.0 - ell / (lags + 1.0)
        G = xu[ell:].T @ xu[:-ell]
        S += w * (G + G.T)
    bread = np.linalg.inv(X.T @ X)
    return bread @ S @ bread


@dataclass(frozen=True)
class OLSResult:
    coef: FloatArray
    resid: FloatArray
    se_classical: FloatArray
    se_hac: FloatArray
    r2: float

    @property
    def t_classical(self) -> FloatArray:
        return self.coef / self.se_classical

    @property
    def t_hac(self) -> FloatArray:
        return self.coef / self.se_hac


def ols(y: FloatArray, X: FloatArray, add_const: bool = True, lags: int | None = None) -> OLSResult:
    """OLS with classical and Newey-West standard errors (first coefficient is the intercept)."""
    y = np.asarray(y, float)
    Z = _design(X, add_const)
    T, p = Z.shape
    coef, *_ = np.linalg.lstsq(Z, y, rcond=None)
    resid = y - Z @ coef
    s2 = resid @ resid / (T - p)
    se_c = np.sqrt(np.diag(s2 * np.linalg.inv(Z.T @ Z)))
    se_h = np.sqrt(np.diag(newey_west_cov(Z, resid, lags)))
    tss = ((y - y.mean()) ** 2).sum()
    r2 = 1.0 - (resid @ resid) / tss if tss > 0 else float("nan")
    return OLSResult(coef, resid, se_c, se_h, r2)


# --------------------------------------------------------------------------- GRS
@dataclass(frozen=True)
class GRSResult:
    statistic: float
    pvalue: float
    df: tuple[int, int]
    alphas: FloatArray


def grs_test(returns: FloatArray, factors: FloatArray) -> GRSResult:
    """Gibbons-Ross-Shanken (1989) test that all N intercepts are jointly zero.

    ``F = (T-N-K)/N * a' S^{-1} a / (1 + mu' Omega^{-1} mu) ~ F(N, T-N-K)`` under i.i.d. normal
    errors, where S is the residual covariance (MLE), Omega the factor covariance (MLE).
    Requires ``T > N + K``.
    """
    R = np.asarray(returns, float)
    F = _design(factors, False)
    T, N = R.shape
    K = F.shape[1]
    if T <= N + K:
        raise ValueError("GRS needs T > N + K")
    Z = np.column_stack([np.ones(T), F])
    B, *_ = np.linalg.lstsq(Z, R, rcond=None)
    alpha = B[0]
    E = R - Z @ B
    S = E.T @ E / T
    mu = F.mean(axis=0)
    Om = np.cov(F, rowvar=False, bias=True).reshape(K, K)
    quad_a = alpha @ np.linalg.solve(S, alpha)
    quad_f = mu @ np.linalg.solve(Om, mu)
    stat = (T - N - K) / N * quad_a / (1.0 + quad_f)
    return GRSResult(float(stat), float(stats.f.sf(stat, N, T - N - K)), (N, T - N - K), alpha)


# --------------------------------------------------------------------------- Fama-MacBeth
@dataclass(frozen=True)
class FamaMacBethResult:
    gamma: FloatArray        # (K+1,) average prices of risk, first = intercept
    se: FloatArray           # time-series standard errors of the mean
    se_nw: FloatArray        # Newey-West standard errors of the mean
    gamma_t: FloatArray      # (T, K+1) cross-sectional estimates


def fama_macbeth(
    returns: FloatArray, betas: FloatArray, lags: int | None = None
) -> FamaMacBethResult:
    """Fama-MacBeth (1973) second pass: each period regress returns on betas, average the slopes.

    Standard errors come from the time series of the slopes, which handles cross-sectional
    correlation of residuals. This version takes ``betas`` as given (no errors-in-variables
    correction, no Shanken adjustment).
    """
    R = np.asarray(returns, float)
    B = _design(betas, True)
    T = R.shape[0]
    G = np.array([np.linalg.lstsq(B, R[t], rcond=None)[0] for t in range(T)])
    gbar = G.mean(axis=0)
    se = G.std(axis=0, ddof=1) / np.sqrt(T)
    if lags is None:
        lags = int(np.floor(4 * (T / 100.0) ** (2.0 / 9.0)))
    se_nw = np.empty_like(se)
    D = G - gbar
    for k in range(G.shape[1]):
        s = D[:, k] @ D[:, k]
        for ell in range(1, lags + 1):
            s += 2 * (1 - ell / (lags + 1.0)) * (D[ell:, k] @ D[:-ell, k])
        se_nw[k] = np.sqrt(s) / T
    return FamaMacBethResult(gbar, se, se_nw, G)


def estimate_betas(returns: FloatArray, factors: FloatArray) -> FloatArray:
    """First pass: time-series betas for every asset, shape (N, K)."""
    Z = _design(factors, True)
    B, *_ = np.linalg.lstsq(Z, np.asarray(returns, float), rcond=None)
    return B[1:].T


def ar1_noise(T: int, rho: float, vol_persistence: float, rng: np.random.Generator) -> FloatArray:
    """Unit-variance AR(1) noise with ARCH-style heteroskedasticity, for robust-SE studies."""
    z = rng.standard_normal(T)
    h = np.empty(T)
    h[0] = 1.0
    x = np.empty(T)
    x[0] = z[0]
    for t in range(1, T):
        h[t] = (1 - vol_persistence) + vol_persistence * x[t - 1] ** 2
        x[t] = rho * x[t - 1] + np.sqrt(h[t]) * z[t]
    return x / x.std()
