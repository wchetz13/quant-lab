"""Gaussian hidden Markov (regime-switching) model for returns: filtering, EM, decoding.

Model: a latent Markov chain ``s_t in {0..K-1}`` with transition matrix ``P`` (row-stochastic)
and initial law ``pi``; conditional on the state, returns are independent Gaussians

    r_t | s_t = k  ~  N(mu_k, sigma_k^2).

All recursions use the scaled forward-backward algorithm, so they are numerically stable for
long samples. States are always reported sorted by volatility (state 0 = calmest), which removes
the label-switching ambiguity of the likelihood.

References: Hamilton (1989); Rabiner (1989); Baum, Petrie, Soules and Weiss (1970).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

_EPS = 1e-300
_VAR_FLOOR = 1e-10


@dataclass(frozen=True)
class HMMParams:
    """Parameters of a K-state Gaussian HMM."""

    pi: np.ndarray  # (K,) initial state distribution
    P: np.ndarray  # (K, K) transition matrix, P[i, j] = Pr(s_t=j | s_{t-1}=i)
    mu: np.ndarray  # (K,) state means
    sigma: np.ndarray  # (K,) state standard deviations

    @property
    def k(self) -> int:
        return len(self.mu)

    def sorted_by_vol(self) -> "HMMParams":
        """Return an equivalent parameter set with states ordered by increasing sigma."""
        o = np.argsort(self.sigma)
        return HMMParams(self.pi[o], self.P[np.ix_(o, o)], self.mu[o], self.sigma[o])


@dataclass(frozen=True)
class HMMFit:
    """Result of :func:`fit_hmm`."""

    params: HMMParams
    loglik: float
    n_iter: int
    converged: bool
    n_obs: int

    @property
    def n_params(self) -> int:
        k = self.params.k
        return k * (k - 1) + (k - 1) + 2 * k  # P rows, pi, mu, sigma

    @property
    def bic(self) -> float:
        return -2.0 * self.loglik + self.n_params * np.log(self.n_obs)

    @property
    def aic(self) -> float:
        return -2.0 * self.loglik + 2.0 * self.n_params


# --------------------------------------------------------------------------- simulation


def simulate_hmm(
    n: int, params: HMMParams, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    """Simulate ``n`` returns and the hidden state path from the model."""
    rng = np.random.default_rng(seed)
    k = params.k
    states = np.empty(n, dtype=int)
    states[0] = rng.choice(k, p=params.pi)
    u = rng.random(n)
    cum = np.cumsum(params.P, axis=1)
    for t in range(1, n):
        states[t] = min(int(np.searchsorted(cum[states[t - 1]], u[t])), k - 1)
    r = params.mu[states] + params.sigma[states] * rng.standard_normal(n)
    return r, states


def stationary_distribution(P: np.ndarray) -> np.ndarray:
    """Stationary distribution: the left eigenvector of ``P`` for eigenvalue 1."""
    w, v = np.linalg.eig(P.T)
    pi = np.real(v[:, np.argmin(np.abs(w - 1.0))])
    pi = np.abs(pi)
    return pi / pi.sum()


def expected_durations(P: np.ndarray) -> np.ndarray:
    """Expected sojourn time in each state, ``1 / (1 - P_kk)`` (geometric durations)."""
    return 1.0 / (1.0 - np.diag(P))


# --------------------------------------------------------------------------- inference


def emission_density(r: np.ndarray, params: HMMParams) -> np.ndarray:
    """(T, K) matrix of state-conditional densities ``N(r_t; mu_k, sigma_k^2)``."""
    return stats.norm.pdf(r[:, None], params.mu[None, :], params.sigma[None, :])


def forward_filter(r: np.ndarray, params: HMMParams) -> tuple[np.ndarray, np.ndarray]:
    """Hamilton filter.

    Returns ``(alpha, c)``: ``alpha[t, k] = Pr(s_t=k | r_1..r_t)`` (filtered probabilities,
    which use no future data) and the scale factors ``c[t] = f(r_t | r_1..r_{t-1})`` whose
    log-sum is the log-likelihood.
    """
    b = emission_density(r, params)
    n, k = b.shape
    alpha = np.empty((n, k))
    c = np.empty(n)
    a = params.pi * b[0]
    c[0] = max(a.sum(), _EPS)
    alpha[0] = a / c[0]
    for t in range(1, n):
        a = (alpha[t - 1] @ params.P) * b[t]
        c[t] = max(a.sum(), _EPS)
        alpha[t] = a / c[t]
    return alpha, c


def log_likelihood(r: np.ndarray, params: HMMParams) -> float:
    """Exact log-likelihood ``sum_t log f(r_t | r_1..r_{t-1})``."""
    return float(np.log(forward_filter(r, params)[1]).sum())


def smooth(r: np.ndarray, params: HMMParams) -> tuple[np.ndarray, np.ndarray, float]:
    """Forward-backward smoother.

    Returns ``(gamma, xi, loglik)`` with ``gamma[t, k] = Pr(s_t=k | r_1..r_T)`` and
    ``xi[t, i, j] = Pr(s_t=i, s_{t+1}=j | r_1..r_T)`` for ``t = 0..T-2``.
    """
    b = emission_density(r, params)
    alpha, c = forward_filter(r, params)
    n, k = b.shape
    beta = np.ones((n, k))
    for t in range(n - 2, -1, -1):
        beta[t] = params.P @ (b[t + 1] * beta[t + 1]) / c[t + 1]
    gamma = alpha * beta
    gamma /= gamma.sum(axis=1, keepdims=True)
    xi = (
        alpha[:-1, :, None]
        * params.P[None, :, :]
        * (b[1:] * beta[1:])[:, None, :]
        / c[1:, None, None]
    )
    return gamma, xi, float(np.log(c).sum())


def viterbi(r: np.ndarray, params: HMMParams) -> np.ndarray:
    """Most likely state path (jointly, not marginally) by dynamic programming in logs."""
    with np.errstate(divide="ignore"):
        logb = np.log(np.maximum(emission_density(r, params), _EPS))
        logP = np.log(params.P)
        logpi = np.log(params.pi)
    n, k = logb.shape
    delta = np.empty((n, k))
    psi = np.zeros((n, k), dtype=int)
    delta[0] = logpi + logb[0]
    for t in range(1, n):
        cand = delta[t - 1][:, None] + logP
        psi[t] = np.argmax(cand, axis=0)
        delta[t] = cand[psi[t], np.arange(k)] + logb[t]
    path = np.empty(n, dtype=int)
    path[-1] = int(np.argmax(delta[-1]))
    for t in range(n - 2, -1, -1):
        path[t] = psi[t + 1, path[t + 1]]
    return path


# --------------------------------------------------------------------------- estimation


def _initial_params(r: np.ndarray, k: int, rng: np.random.Generator, jitter: bool) -> HMMParams:
    """Start from volatility quantile buckets of |r - mean|, optionally randomised."""
    dev = np.abs(r - r.mean())
    edges = np.quantile(dev, np.linspace(0, 1, k + 1))
    labels = np.clip(np.searchsorted(edges[1:-1], dev, side="right"), 0, k - 1)
    if jitter:
        flip = rng.random(len(r)) < 0.2
        labels = np.where(flip, rng.integers(0, k, len(r)), labels)
    mu = np.array([r[labels == j].mean() if np.any(labels == j) else r.mean() for j in range(k)])
    sd = np.array([r[labels == j].std() if np.sum(labels == j) > 2 else r.std() for j in range(k)])
    stay = 0.9 + 0.09 * rng.random(k) if jitter else np.full(k, 0.95)
    P = np.full((k, k), 0.0)
    for i in range(k):
        P[i] = (1 - stay[i]) / max(k - 1, 1)
        P[i, i] = stay[i]
    return HMMParams(np.full(k, 1.0 / k), P, mu, np.maximum(sd, 1e-6))


def _em(r: np.ndarray, p: HMMParams, max_iter: int, tol: float) -> tuple[HMMParams, float, int, bool]:
    """Baum-Welch iterations from ``p``; returns the final params, loglik, iterations, flag."""
    prev = -np.inf
    ll = prev
    for it in range(1, max_iter + 1):
        gamma, xi, ll = smooth(r, p)
        w = gamma.sum(axis=0)
        mu = gamma.T @ r / w
        var = (gamma * (r[:, None] - mu[None, :]) ** 2).sum(axis=0) / w
        P = xi.sum(axis=0)
        P /= P.sum(axis=1, keepdims=True)
        p = HMMParams(gamma[0], P, mu, np.sqrt(np.maximum(var, _VAR_FLOOR)))
        if ll - prev < tol * (1.0 + abs(ll)):
            return p, ll, it, True
        prev = ll
    return p, ll, max_iter, False


def fit_hmm(
    r: np.ndarray,
    k: int = 2,
    n_starts: int = 6,
    max_iter: int = 500,
    tol: float = 1e-9,
    seed: int = 0,
) -> HMMFit:
    """Maximum-likelihood fit of a K-state Gaussian HMM by EM with multiple starts.

    The likelihood is multimodal (and unbounded if a state collapses onto one point), so the
    variance is floored and the best of ``n_starts`` runs is kept. The first start is
    deterministic (volatility buckets); the rest are randomised.
    """
    r = np.asarray(r, dtype=float)
    if k < 1 or len(r) < 10 * k:
        raise ValueError("need k >= 1 and at least 10 observations per state")
    rng = np.random.default_rng(seed)
    best: tuple[HMMParams, float, int, bool] | None = None
    for s in range(n_starts):
        start = _initial_params(r, k, rng, jitter=s > 0)
        res = _em(r, start, max_iter, tol)
        if best is None or res[1] > best[1]:
            best = res
    params, ll, it, ok = best
    params = params.sorted_by_vol()
    return HMMFit(params, log_likelihood(r, params), it, ok, len(r))


# --------------------------------------------------------------------------- forecasting


def variance_forecast(state_probs: np.ndarray, params: HMMParams, h: int = 1) -> float:
    """``E[r_{T+h}^2 | info]`` given the current state distribution ``state_probs``.

    The mixture variance is ``sum_k p_k (sigma_k^2 + mu_k^2) - (sum_k p_k mu_k)^2`` where
    ``p = state_probs P^h``. Mean reversion toward the stationary mix is governed by the
    second eigenvalue of ``P``.
    """
    p = state_probs @ np.linalg.matrix_power(params.P, h)
    m1 = p @ params.mu
    m2 = p @ (params.sigma**2 + params.mu**2)
    return float(m2 - m1**2)


def one_step_variance_path(r: np.ndarray, params: HMMParams) -> np.ndarray:
    """Predicted variance of ``r_t`` given ``r_1..r_{t-1}`` (no look-ahead) for t=0..T-1."""
    alpha, _ = forward_filter(r, params)
    out = np.empty(len(r))
    out[0] = variance_forecast(params.pi, params, 0)
    for t in range(1, len(r)):
        out[t] = variance_forecast(alpha[t - 1], params, 1)
    return out
