import numpy as np
import pytest

from egarch import abs_moment, egarch_filter, fit_egarch, simulate_egarch
from garch import garch_rolling_forecasts, simulate_gjr
from multihorizon import flat_multihorizon, realised_cumulative, rolling_multihorizon


@pytest.fixture(scope="module")
def data():
    return simulate_egarch(5000, seed=1)


@pytest.fixture(scope="module")
def fit_t(data):
    return fit_egarch(data[0], dist="t")


def test_abs_moment_matches_monte_carlo():
    rng = np.random.default_rng(0)
    nu = 6.0
    z = rng.standard_t(nu, 2_000_000) * np.sqrt((nu - 2) / nu)
    assert np.mean(np.abs(z)) == pytest.approx(abs_moment(nu), rel=5e-3)
    assert abs_moment(None) == pytest.approx(np.sqrt(2 / np.pi))
    assert abs_moment(1e6) == pytest.approx(abs_moment(None), rel=1e-4)


def test_filter_matches_true_variance(data):
    r, s2 = data
    c = abs_moment(7.0)
    x = egarch_filter(r, -0.05, 0.12, -0.08, 0.98, c, np.log(s2[0]))
    np.testing.assert_allclose(np.exp(x[:-1]), s2, rtol=1e-8)


def test_recovers_parameters_and_leverage(fit_t):
    assert fit_t.gamma < 0
    assert fit_t.gamma == pytest.approx(-0.08, abs=0.04)
    assert fit_t.alpha == pytest.approx(0.12, abs=0.05)
    assert fit_t.beta == pytest.approx(0.98, abs=0.015)
    assert fit_t.nu == pytest.approx(7.0, abs=2.5)


def test_scale_invariance(data):
    """Rescaling returns by k shifts omega by (1-beta) ln k^2 and leaves the rest unchanged."""
    r, _ = data
    a, b = fit_egarch(r[:1500]), fit_egarch(10 * r[:1500])
    assert b.alpha == pytest.approx(a.alpha, abs=1e-6)
    assert b.beta == pytest.approx(a.beta, abs=1e-6)
    assert b.omega == pytest.approx(a.omega + (1 - a.beta) * np.log(100.0), abs=1e-6)
    assert b.x_next == pytest.approx(a.x_next + np.log(100.0), abs=1e-6)


def test_student_t_beats_normal_on_fat_tails(data):
    r, _ = data
    assert fit_egarch(r[:2500], "t").loglik > fit_egarch(r[:2500], "normal").loglik


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        fit_egarch(np.zeros(100))
    with pytest.raises(ValueError):
        fit_egarch(np.random.default_rng(0).standard_normal(500), dist="laplace")
    with pytest.raises(ValueError):
        simulate_egarch(100, beta=1.0)


def test_first_forecast_is_exp_of_state(fit_t):
    f = fit_t.forecast(3)
    assert f[0] == pytest.approx(np.exp(fit_t.x_next))


def test_gaussian_closed_form_mgf_matches_numerical_integration():
    r, _ = simulate_egarch(3000, seed=4, nu=None)
    fit = fit_egarch(r)
    z = np.random.default_rng(1).standard_normal(4_000_000)
    c = np.array([1.0, 0.9, 0.5])
    mc = fit.shock_mgf(c, innovations=z)
    np.testing.assert_allclose(fit.shock_mgf(c), mc, rtol=3e-3)


def test_multistep_forecast_matches_simulation():
    """Closed-form h-step mean equals the average of simulated variance paths."""
    r, _ = simulate_egarch(3000, seed=4, nu=None)
    fit = fit_egarch(r)
    rng = np.random.default_rng(2)
    paths, h = 200_000, 8
    x = np.full(paths, fit.x_next)
    sim = np.empty((h, paths))
    for k in range(h):
        sim[k] = np.exp(x)
        z = rng.standard_normal(paths)
        x = fit.omega + fit.beta * x + fit.alpha * (np.abs(z) - fit.abs_mean) + fit.gamma * z
    np.testing.assert_allclose(fit.forecast(h), sim.mean(axis=1), rtol=0.02)


def test_jensen_gap_and_long_run_level(fit_t):
    """E[sigma^2] exceeds exp(E ln sigma^2) and the forecast settles at a finite level."""
    f = fit_t.forecast(2000)
    h = np.arange(2000)
    log_mean = np.exp(
        fit_t.beta**h * fit_t.x_next + fit_t.omega * (1 - fit_t.beta**h) / (1 - fit_t.beta)
    )
    assert np.all(f[1:] > log_mean[1:])
    assert f[-1] == pytest.approx(f[-2], rel=1e-3)


def test_forecast_horizon_validation(fit_t):
    with pytest.raises(ValueError):
        fit_t.forecast(0)


# ------------------------------------------------------------------ multi-horizon


def test_realised_cumulative():
    r = np.array([1.0, 2.0, 3.0, 4.0])
    out = realised_cumulative(r, 2)
    np.testing.assert_allclose(out[:3], [5.0, 13.0, 25.0])
    assert np.isnan(out[3])
    np.testing.assert_allclose(realised_cumulative(r, 1), r**2)


def test_flat_multihorizon():
    out = flat_multihorizon(np.array([1.0, 2.0]), [1, 5])
    np.testing.assert_allclose(out[5], [5.0, 10.0])


def test_gjr_h1_matches_existing_rolling_forecaster():
    r, _ = simulate_gjr(1100, seed=3)
    new = rolling_multihorizon(r, 1000, [1], "gjr", refit_every=50)[1]
    old = garch_rolling_forecasts(r, 1000, refit_every=50, leverage=True, dist="t")
    np.testing.assert_allclose(new[1000:], old[1000:], rtol=1e-9)


@pytest.mark.parametrize("model", ["gjr", "egarch"])
def test_rolling_multihorizon_has_no_lookahead(model):
    r, _ = simulate_gjr(1150, seed=7)
    base = rolling_multihorizon(r[:1100], 1000, [1, 5], model, refit_every=50)
    r2 = r.copy()
    r2[1100:] *= 25.0  # change only future returns
    pert = rolling_multihorizon(r2, 1000, [1, 5], model, refit_every=50)
    for h in (1, 5):
        np.testing.assert_allclose(base[h][1000:1100], pert[h][1000:1100], rtol=1e-9)


def test_rolling_multihorizon_rejects_unknown_model():
    with pytest.raises(ValueError):
        rolling_multihorizon(np.zeros(10), 5, [1], "arch")
