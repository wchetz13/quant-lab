import numpy as np
import pytest

from jump_diffusion import (cumulants, KouParams, MertonParams, bs_price, cos_price, implied_smile, implied_vol,
                            log_cf, merton_series, monte_carlo)

S, R, Q = 100.0, 0.03, 0.01
MERTON = MertonParams(sigma=0.15, lam=0.8, mu_j=-0.10, delta_j=0.15)
KOU = KouParams(sigma=0.15, lam=1.0, p=0.35, eta1=12.0, eta2=6.0)
STRIKES = np.array([70.0, 85.0, 100.0, 115.0, 130.0])


@pytest.mark.parametrize("model", [MERTON, KOU])
@pytest.mark.parametrize("T", [0.25, 2.0])
def test_discounted_price_is_a_martingale(model, T):
    """phi(-i) = E[S_T / S_0] must equal the forward factor."""
    assert log_cf(-1j, T, R, Q, model).real == pytest.approx(np.exp((R - Q) * T), rel=1e-12)


@pytest.mark.parametrize("model", [MERTON, KOU])
def test_no_jumps_reduces_to_black_scholes(model):
    flat = type(model)(**{**model.__dict__, "lam": 0.0})
    ref = bs_price(S, STRIKES, 1.0, R, Q, model.sigma)
    assert np.allclose(cos_price(S, STRIKES, 1.0, R, Q, flat), ref, atol=1e-8)


@pytest.mark.parametrize("T", [0.1, 1.0, 5.0])
def test_merton_series_matches_cos(T):
    series = merton_series(S, STRIKES, T, R, Q, MERTON)
    assert np.allclose(series, cos_price(S, STRIKES, T, R, Q, MERTON, N=1024), atol=1e-7)


def test_merton_series_put_matches_cos_put():
    assert np.allclose(merton_series(S, STRIKES, 1.0, R, Q, MERTON, is_call=False),
                       cos_price(S, STRIKES, 1.0, R, Q, MERTON, is_call=False, N=1024), atol=1e-7)


@pytest.mark.parametrize("model", [MERTON, KOU])
def test_put_call_parity(model):
    c = cos_price(S, STRIKES, 1.0, R, Q, model, N=1024)
    p = cos_price(S, STRIKES, 1.0, R, Q, model, is_call=False, N=1024)
    assert np.allclose(c - p, S * np.exp(-Q) - STRIKES * np.exp(-R), atol=1e-9)


@pytest.mark.parametrize("model", [MERTON, KOU])
def test_monte_carlo_agrees_with_cos_within_four_standard_errors(model):
    mc, se = monte_carlo(S, STRIKES, 1.0, R, Q, model, n_paths=400_000, seed=3)
    ref = cos_price(S, STRIKES, 1.0, R, Q, model, N=1024)
    assert np.all(np.abs(mc - ref) < 4 * se)


def test_kou_jump_sampler_has_the_right_moments():
    rng = np.random.default_rng(1)
    n = np.ones(400_000, dtype=int)
    y = KOU.sample_jumps(rng, n)
    mean = KOU.p / KOU.eta1 - (1 - KOU.p) / KOU.eta2
    assert y.mean() == pytest.approx(mean, abs=5e-4)
    assert np.mean(np.exp(y) - 1) == pytest.approx(KOU.kappa, abs=1e-3)


def test_sampler_handles_zero_jump_paths():
    rng = np.random.default_rng(0)
    out = KOU.sample_jumps(rng, np.array([0, 2, 0, 1]))
    assert out[0] == 0.0 and out[2] == 0.0 and out[1] != 0.0


def test_negative_mean_jump_produces_downward_skew():
    vols = implied_smile(S, np.array([80.0, 100.0, 120.0]), 0.5, R, Q, MERTON)
    assert vols[0] > vols[1] and vols[0] > vols[2]


def test_smile_flattens_with_maturity():
    ks = np.array([85.0, 115.0])
    short = np.ptp(implied_smile(S, ks, 0.1, R, Q, MERTON))
    long = np.ptp(implied_smile(S, ks, 2.0, R, Q, MERTON))
    assert short > 2 * long


def test_implied_vol_inverts_black_scholes():
    price = float(bs_price(S, 95.0, 0.7, R, Q, 0.27))
    assert implied_vol(price, S, 95.0, 0.7, R, Q) == pytest.approx(0.27, abs=1e-9)


def test_kou_rejects_infinite_mean_parameters():
    with pytest.raises(ValueError):
        KouParams(sigma=0.2, lam=1.0, p=0.5, eta1=1.0, eta2=5.0)


@pytest.mark.parametrize("model", [MERTON, KOU])
def test_cumulants_match_finite_differences_of_the_log_cf(model):
    T = 0.7
    c1, c2, c4 = cumulants(T, R, Q, model)
    f = lambda u: np.log(log_cf(u, T, R, Q, model))  # noqa: E731
    h = 0.01
    d1 = (f(h) - f(-h)).imag / (2 * h)
    h = 0.05
    d2 = -(f(h) - 2 * f(0.0) + f(-h)).real / h**2
    h = 0.2
    d4 = (f(2 * h) - 4 * f(h) + 6 * f(0.0) - 4 * f(-h) + f(-2 * h)).real / h**4
    assert d1 == pytest.approx(c1, abs=1e-5)
    assert d2 == pytest.approx(c2, rel=1e-3)
    assert d4 == pytest.approx(c4, rel=5e-2)
