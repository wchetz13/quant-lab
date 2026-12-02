import numpy as np
import pytest

from duality import price_interval, upper_bound
from lsm import binomial_price, fit_exercise_policy, gbm_paths, put_payoff

K, R = 40.0, 0.06
FAST = dict(n_fit=40_000, n_lower=40_000, n_outer=600, n_inner=200)


@pytest.mark.parametrize("S, sigma", [(36.0, 0.2), (44.0, 0.2)])
def test_bounds_bracket_the_bermudan_price(S, sigma):
    tree = binomial_price(S, K, 1.0, R, 0.0, sigma, n_steps=2000, exercise_dates=10)
    b = price_interval(S, K, 1.0, R, 0.0, sigma, n_dates=10, seed=3, **FAST)
    lo, hi = b["ci"]
    assert lo <= tree <= hi
    assert b["upper"] - b["lower"] < 0.1


def test_gap_shrinks_with_more_inner_paths():
    uppers = [price_interval(36.0, K, 1.0, R, 0.0, 0.2, n_dates=10, seed=5, **{**FAST, "n_inner": n})["upper"]
              for n in (20, 400)]
    # Same seed, so the policy and lower bound are identical; only the inner noise changes.
    assert uppers[0] > uppers[1]


def test_never_exercising_early_still_gives_a_valid_but_looser_bound():
    T, n = 1.0, 10
    tree = binomial_price(36.0, K, T, R, 0.0, 0.2, n_steps=2000, exercise_dates=n)
    european_policy = [None] * (n - 1)
    up, se = upper_bound(36.0, K, T, R, 0.0, 0.2, n_dates=n, coefs=european_policy, n_fit=40_000,
                         n_outer=600, n_inner=200, seed=7)
    assert up > tree - 3 * se
    rng = np.random.default_rng(7)
    good = fit_exercise_policy(gbm_paths(36.0, T, R, 0.0, 0.2, n, 40_000, rng), K, R, T / n, put_payoff)
    up_good, _ = upper_bound(36.0, K, T, R, 0.0, 0.2, n_dates=n, coefs=good, n_fit=40_000,
                             n_outer=600, n_inner=200, seed=7)
    assert up > up_good + 0.1


def test_integer_spot_is_treated_as_a_float():
    a = upper_bound(36, K, 1.0, R, 0.0, 0.2, n_dates=5, n_fit=20_000, n_outer=200, n_inner=100, seed=11)
    b = upper_bound(36.0, K, 1.0, R, 0.0, 0.2, n_dates=5, n_fit=20_000, n_outer=200, n_inner=100, seed=11)
    assert a == pytest.approx(b)
