"""Univariate Hawkes process with an exponential kernel: simulation, MLE, diagnostics.

Conditional intensity (events such as trades or jumps arriving in clusters):

    lambda(t) = mu + sum_{t_i < t} alpha * exp(-beta (t - t_i))

``mu`` is the background rate, ``alpha`` the jump in intensity caused by an event and ``beta``
the decay rate. The branching ratio ``n = alpha / beta`` is the expected number of direct
"children" per event; the process is stationary iff ``n < 1`` and then has mean rate
``mu / (1 - n)``. With the exponential kernel the log-likelihood is computed exactly in O(N)
through a one-step recursion, and goodness of fit is checked with the time-rescaling theorem.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


@dataclass(frozen=True)
class HawkesParams:
    """Parameters of an exponential-kernel Hawkes process."""

    mu: float
    alpha: float
    beta: float

    @property
    def branching_ratio(self) -> float:
        return self.alpha / self.beta

    @property
    def mean_rate(self) -> float:
        """Stationary event rate ``mu / (1 - n)`` (infinite if ``n >= 1``)."""
        n = self.branching_ratio
        return self.mu / (1.0 - n) if n < 1.0 else float("inf")


def simulate_hawkes(params: HawkesParams, horizon: float, seed: int = 0) -> np.ndarray:
    """Simulate event times on ``[0, horizon]`` by Ogata's thinning algorithm.

    Between events the intensity only decays, so its current value is a valid upper bound for
    the thinning step.
    """
    mu, alpha, beta = params.mu, params.alpha, params.beta
    rng = np.random.default_rng(seed)
    events: list[float] = []
    t, excess = 0.0, 0.0  # excess = lambda(t) - mu
    while True:
        bound = mu + excess
        w = rng.exponential(1.0 / bound)
        t_new = t + w
        if t_new > horizon:
            break
        excess *= np.exp(-beta * w)
        t = t_new
        if rng.uniform() * bound <= mu + excess:
            events.append(t)
            excess += alpha
    return np.asarray(events)


def _recursion(times: np.ndarray, beta: float) -> np.ndarray:
    """``A_i = sum_{j<i} exp(-beta (t_i - t_j))`` via ``A_{i+1} = exp(-beta dt)(1 + A_i)``."""
    a = np.zeros(len(times))
    decay = np.exp(-beta * np.diff(times))
    for i in range(1, len(times)):
        a[i] = decay[i - 1] * (1.0 + a[i - 1])
    return a


def intensity_at_events(times: np.ndarray, params: HawkesParams) -> np.ndarray:
    """Conditional intensity just before each event."""
    return params.mu + params.alpha * _recursion(times, params.beta)


def log_likelihood(times: np.ndarray, horizon: float, params: HawkesParams) -> float:
    """Exact log-likelihood ``sum ln lambda(t_i) - integral_0^T lambda(s) ds``."""
    mu, alpha, beta = params.mu, params.alpha, params.beta
    lam = mu + alpha * _recursion(times, beta)
    compensator = mu * horizon + (alpha / beta) * np.sum(1.0 - np.exp(-beta * (horizon - times)))
    return float(np.sum(np.log(lam)) - compensator)


def poisson_log_likelihood(times: np.ndarray, horizon: float) -> float:
    """Log-likelihood of the homogeneous Poisson model at its MLE ``N / T``."""
    n = len(times)
    return float(n * np.log(n / horizon) - n)


@dataclass(frozen=True)
class HawkesFit:
    params: HawkesParams
    loglik: float
    n_events: int
    horizon: float

    @property
    def bic(self) -> float:
        return -2.0 * self.loglik + 3 * np.log(self.n_events)


def fit_hawkes(times: np.ndarray, horizon: float) -> HawkesFit:
    """Maximum-likelihood fit; parameters are optimised on the log scale to stay positive."""
    times = np.asarray(times, dtype=float)
    if len(times) < 10:
        raise ValueError("need at least 10 events")
    rate = len(times) / horizon

    def nll(theta: np.ndarray) -> float:
        mu, alpha, beta = np.exp(np.clip(theta, -30, 30))
        return -log_likelihood(times, horizon, HawkesParams(mu, alpha, beta))

    best = None
    for n0, b0 in [(0.3, 2.0), (0.6, 10.0), (0.8, 1.0)]:
        beta0 = b0 * rate
        x0 = np.log([rate * (1 - n0), n0 * beta0, beta0])
        res = optimize.minimize(nll, x0, method="Nelder-Mead",
                                options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 4000})
        if best is None or res.fun < best.fun:
            best = res
    mu, alpha, beta = np.exp(best.x)
    return HawkesFit(HawkesParams(mu, alpha, beta), -best.fun, len(times), horizon)


def rescaled_intervals(times: np.ndarray, params: HawkesParams) -> np.ndarray:
    """Time-rescaled inter-event intervals; iid Exp(1) if the model is correct.

    ``tau_i = integral_{t_{i-1}}^{t_i} lambda(s) ds``  (Papangelou / time-rescaling theorem).
    """
    mu, alpha, beta = params.mu, params.alpha, params.beta
    a = _recursion(times, beta)
    dt = np.diff(times)
    return mu * dt + (alpha / beta) * (1.0 + a[:-1]) * (1.0 - np.exp(-beta * dt))


def time_rescaling_test(times: np.ndarray, params: HawkesParams) -> float:
    """KS p-value of the rescaled intervals against Exp(1) (small = model rejected)."""
    return float(stats.kstest(rescaled_intervals(times, params), "expon").pvalue)


def expected_counts(params: HawkesParams, horizon: float, window: float) -> tuple[float, float]:
    """Mean and variance of counts in a window of length ``window`` (stationary process).

    The Fano factor of an exponential Hawkes process tends to ``1/(1-n)^2`` for long windows.
    """
    n = params.branching_ratio
    lam = params.mean_rate
    mean = lam * window
    fano_inf = 1.0 / (1.0 - n) ** 2
    # exact for the exponential kernel
    b = params.beta * (1.0 - n)
    corr = (fano_inf - 1.0) * (1.0 - (1.0 - np.exp(-b * window)) / (b * window))
    return mean, mean * (1.0 + corr)


def count_series(times: np.ndarray, horizon: float, window: float) -> np.ndarray:
    """Event counts in consecutive non-overlapping windows."""
    edges = np.arange(0.0, horizon + 1e-12, window)
    return np.histogram(times, bins=edges)[0]
