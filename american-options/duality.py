"""Andersen–Broadie (2004) upper bound for Bermudan options priced by Longstaff–Schwartz.

LSM gives a lower bound: any exercise rule is at best optimal. Duality gives the matching upper
bound. For any martingale M with M_0 = 0 (Rogers 2002; Haugh and Kogan 2004),

    V_0 <= E[ max_k (Z_k - M_k) ],     Z_k = discounted payoff at exercise date k,

with equality when M is the martingale part of the true value process. Andersen and Broadie build
M from the LSM policy itself, estimating each one-step conditional expectation with a small
nested simulation. A good policy gives a nearly optimal martingale, so the gap between the two
bounds measures how far the policy is from optimal.
"""

from __future__ import annotations

import numpy as np

from lsm import _basis, apply_exercise_policy, fit_exercise_policy, gbm_paths, put_payoff


def _exercise_now(S, k, n_dates, K, payoff, coefs, degree):
    """The LSM rule at exercise date k (1-based): stop when in the money and payoff beats continuation."""
    h = payoff(S, K)
    if k == n_dates:
        return h > 0
    beta = coefs[k - 1]
    if beta is None:
        return np.zeros_like(h, dtype=bool)
    stop = h > 0
    flat = S[stop]
    cont = _basis(flat / K, degree) @ beta
    out = np.zeros_like(h, dtype=bool)
    out[stop] = h[stop] > cont
    return out


def _continuation(S_k, k, n_dates, K, r, q, sigma, dt, payoff, coefs, degree, n_inner, rng):
    """Estimate E_k[L_{k+1}] for each outer state S_k: the discounted value (to time 0) of following
    the policy from date k+1 on, averaged over n_inner fresh subpaths."""
    S = np.repeat(np.asarray(S_k, dtype=float)[:, None], n_inner, axis=1)
    value = np.zeros_like(S)
    alive = np.ones_like(S, dtype=bool)
    drift = (r - q - 0.5 * sigma**2) * dt
    for j in range(k + 1, n_dates + 1):
        S = S * np.exp(drift + sigma * np.sqrt(dt) * rng.standard_normal(S.shape))
        stop = alive & _exercise_now(S, j, n_dates, K, payoff, coefs, degree)
        value[stop] = np.exp(-r * dt * j) * payoff(S[stop], K)
        alive &= ~stop
        if not alive.any():
            break
    return value.mean(axis=1)


def policy_value(S0, K, T, r, q, sigma, payoff, n_dates, coefs, degree, n_paths, rng):
    """Value at time 0 of following the policy from date 1 on, with its standard error (antithetic pairs)."""
    value = apply_exercise_policy(gbm_paths(S0, T, r, q, sigma, n_dates, n_paths, rng), K, r, T / n_dates,
                                  payoff, coefs, degree)
    pairs = 0.5 * (value[: n_paths // 2] + value[n_paths // 2 :])
    return float(value.mean()), float(pairs.std(ddof=1) / np.sqrt(pairs.size))


def upper_bound(S0, K, T, r, q, sigma, payoff=put_payoff, n_dates=10, coefs=None, degree=3,
                n_fit=100_000, n_outer=2_000, n_inner=500, start=None, seed=None):
    """Duality upper bound with its standard error, using the LSM policy to build the martingale.

    Returns (upper, standard error). coefs can be passed in so the bound is computed for the same
    policy whose lower bound is reported.

    The first increment M_1 = L_1 - E_0[L_1] needs E_0[L_1], the policy's value seen from time 0.
    It is one number shared by every outer path, so its error shifts the whole bound rather than
    averaging out. It is therefore estimated on n_fit fresh paths (or passed in as start =
    (value, se)), and its standard error is added to the bound's.
    """
    rng = np.random.default_rng(seed)
    dt = T / n_dates
    if coefs is None:
        coefs = fit_exercise_policy(gbm_paths(S0, T, r, q, sigma, n_dates, n_fit, rng), K, r, dt, payoff, degree)

    if start is None:
        start = policy_value(S0, K, T, r, q, sigma, payoff, n_dates, coefs, degree, n_fit, rng)
    outer = gbm_paths(S0, T, r, q, sigma, n_dates, n_outer, rng)
    # Date 0: exercising immediately is allowed, and M_0 = 0.
    best = np.full(n_outer, float(payoff(np.array(S0), K)))
    M = np.zeros(n_outer)
    expected_next = np.full(n_outer, start[0])
    for k in range(1, n_dates + 1):
        S_k = outer[:, k - 1]
        Z_k = np.exp(-r * dt * k) * payoff(S_k, K)
        if k < n_dates:
            C_k = _continuation(S_k, k, n_dates, K, r, q, sigma, dt, payoff, coefs, degree, n_inner, rng)
            L_k = np.where(_exercise_now(S_k, k, n_dates, K, payoff, coefs, degree), Z_k, C_k)
        else:
            C_k, L_k = None, Z_k
        # Martingale increment: realised value of the policy minus its prediction one date earlier.
        M = M + L_k - expected_next
        best = np.maximum(best, Z_k - M)
        expected_next = C_k
    se = np.hypot(best.std(ddof=1) / np.sqrt(n_outer), start[1])
    return float(best.mean()), float(se)


def price_interval(S0, K, T, r, q, sigma, payoff=put_payoff, n_dates=10, degree=3, n_fit=100_000,
                   n_lower=100_000, n_outer=2_000, n_inner=500, seed=None):
    """Lower and upper bounds from one fitted policy, and Andersen and Broadie's 95% interval
    [lower - 1.96 se_lower, upper + 1.96 se_upper], which contains the true price."""
    rng = np.random.default_rng(seed)
    coefs = fit_exercise_policy(gbm_paths(S0, T, r, q, sigma, n_dates, n_fit, rng), K, r, T / n_dates, payoff, degree)
    start = policy_value(S0, K, T, r, q, sigma, payoff, n_dates, coefs, degree, n_lower, rng)
    lower = max(start[0], float(payoff(np.array(S0, dtype=float), K)))
    upper, se_upper = upper_bound(S0, K, T, r, q, sigma, payoff, n_dates, coefs, degree,
                                  n_outer=n_outer, n_inner=n_inner, start=start, seed=rng.integers(2**32))
    return {
        "lower": lower, "se_lower": start[1], "upper": upper, "se_upper": se_upper,
        "ci": (lower - 1.96 * start[1], upper + 1.96 * se_upper),
    }
