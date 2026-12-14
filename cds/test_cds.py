import numpy as np
import pytest

import cds

TENORS = np.array([1.0, 3.0, 5.0, 7.0, 10.0])
SPREADS = np.array([60, 90, 120, 140, 160]) / 1e4
R, REC = 0.03, 0.4


def test_survival_is_monotone_and_matches_piecewise_integral():
    c = cds.HazardCurve(np.array([1.0, 2.0]), np.array([0.01, 0.03]))
    assert c.survival(0.0) == pytest.approx(1.0)
    assert c.survival(1.0) == pytest.approx(np.exp(-0.01))
    assert c.survival(1.5) == pytest.approx(np.exp(-0.01 - 0.5 * 0.03))
    # beyond the last knot the final hazard is extended
    assert c.survival(4.0) == pytest.approx(np.exp(-0.01 - 3 * 0.03))
    t = np.linspace(0, 5, 50)
    assert np.all(np.diff(c.survival(t)) <= 0)


def test_curve_validation():
    with pytest.raises(ValueError):
        cds.HazardCurve(np.array([2.0, 1.0]), np.array([0.01, 0.01]))
    with pytest.raises(ValueError):
        cds.HazardCurve(np.array([1.0]), np.array([-0.01]))


def test_bootstrap_reprices_every_quote():
    c = cds.bootstrap(TENORS, SPREADS, R, REC)
    for T, s in zip(TENORS, SPREADS):
        assert cds.par_spread(c, R, T, REC) == pytest.approx(s, abs=1e-12)
        assert cds.cds_value(c, R, T, REC, s) == pytest.approx(0.0, abs=1e-12)


def test_bootstrap_recovers_known_hazards():
    true = cds.HazardCurve(TENORS, np.array([0.01, 0.02, 0.03, 0.025, 0.04]))
    quotes = np.array([cds.par_spread(true, R, T, REC) for T in TENORS])
    est = cds.bootstrap(TENORS, quotes, R, REC)
    np.testing.assert_allclose(est.hazards, true.hazards, rtol=1e-9)


def test_flat_curve_obeys_credit_triangle():
    # Continuous-time identity s = (1-R) lambda; quarterly discretisation adds a small error.
    lam = 0.02
    c = cds.HazardCurve(np.array([5.0]), np.array([lam]))
    s = cds.par_spread(c, R, 5.0, REC)
    assert s == pytest.approx((1 - REC) * lam, rel=0.01)
    assert cds.credit_triangle(s, REC) == pytest.approx(lam, rel=0.01)


def test_protection_leg_matches_numerical_integral():
    c = cds.bootstrap(TENORS, SPREADS, R, REC)
    t = np.linspace(0, 7.0, 700_001)
    q = c.survival(t)
    integrand = np.exp(-R * t) * -np.gradient(q, t)
    numeric = (1 - REC) * np.sum(0.5 * (integrand[1:] + integrand[:-1]) * np.diff(t))
    assert cds.protection_leg(c, R, 7.0, REC) == pytest.approx(numeric, rel=1e-6)


def test_zero_hazard_gives_zero_protection_and_full_annuity():
    c = cds.HazardCurve(np.array([5.0]), np.array([0.0]))
    assert cds.protection_leg(c, 0.0, 5.0, REC) == 0.0
    assert cds.risky_annuity(c, 0.0, 5.0) == pytest.approx(5.0)


def test_higher_recovery_needs_higher_hazard_for_same_spread():
    lo = cds.bootstrap(TENORS, SPREADS, R, 0.2)
    hi = cds.bootstrap(TENORS, SPREADS, R, 0.6)
    assert np.all(hi.hazards > lo.hazards)


def test_inverted_curve_beyond_arbitrage_raises():
    # a much lower 3y spread than 1y forces a negative forward hazard
    with pytest.raises(ValueError):
        cds.bootstrap(np.array([1.0, 3.0]), np.array([0.05, 0.005]), R, REC)


def test_standard_coupon_upfront_sign_and_cs01_sign():
    c = cds.bootstrap(TENORS, SPREADS, R, REC)
    # quoted 120bp vs 100bp standard coupon: buyer pays upfront
    assert cds.upfront(c, R, 5.0, REC, coupon=0.01) > 0
    assert cds.upfront(c, R, 5.0, REC, coupon=0.05) < 0
    # buyer gains when spreads widen
    assert cds.cs01(TENORS, SPREADS, R, REC, 5.0, 0.01) > 0


def test_maturity_must_lie_on_coupon_grid():
    with pytest.raises(ValueError):
        cds.payment_times(1.1)
