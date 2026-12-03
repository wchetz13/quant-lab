"""Tests for barrier options: closed-form identities and lattice convergence."""

import numpy as np
import pytest

from barrier import barrier_price, barrier_tree_price
from trees import black_scholes

ARGS = dict(S=100.0, T=1.0, r=0.05, q=0.02, sigma=0.25)
CASES = [(kind, direction, H) for kind in ("call", "put") for direction, H in (("down", 85.0), ("up", 120.0))]


@pytest.mark.parametrize("K", [90.0, 100.0, 110.0])
@pytest.mark.parametrize("kind,direction,H", CASES)
def test_in_plus_out_equals_vanilla(kind, direction, H, K):
    out = barrier_price(K=K, H=H, kind=kind, direction=direction, style="out", **ARGS)
    inn = barrier_price(K=K, H=H, kind=kind, direction=direction, style="in", **ARGS)
    assert out + inn == pytest.approx(black_scholes(K=K, kind=kind, **ARGS), abs=1e-10)
    assert out >= -1e-12 and inn >= -1e-12


def test_far_barrier_recovers_vanilla():
    far = barrier_price(K=100.0, H=1.0, kind="call", direction="down", style="out", **ARGS)
    assert far == pytest.approx(black_scholes(K=100.0, kind="call", **ARGS), abs=1e-8)


def test_barrier_at_spot_knocks_out_everything():
    near = barrier_price(K=100.0, H=99.999999, kind="call", direction="down", style="out", **ARGS)
    assert near == pytest.approx(0.0, abs=1e-3)


def test_closed_form_matches_monte_carlo():
    """Finely monitored Monte Carlo with a Brownian-bridge hit probability agrees within 3 s.e."""
    rng = np.random.default_rng(7)
    n_paths, n_steps, H, K = 200_000, 100, 90.0, 100.0
    S, T, r, q, sig = ARGS["S"], ARGS["T"], ARGS["r"], ARGS["q"], ARGS["sigma"]
    dt = T / n_steps
    x = np.zeros(n_paths) + np.log(S)
    survive = np.ones(n_paths)
    for _ in range(n_steps):
        x_new = x + (r - q - 0.5 * sig**2) * dt + sig * np.sqrt(dt) * rng.standard_normal(n_paths)
        # Brownian-bridge probability of staying above H between the two nodes
        hit = np.exp(-2.0 * np.clip(x - np.log(H), 0, None) * np.clip(x_new - np.log(H), 0, None) / (sig**2 * dt))
        survive *= np.where(x_new > np.log(H), 1.0 - hit, 0.0)
        x = x_new
    pay = np.exp(-r * T) * survive * np.maximum(np.exp(x) - K, 0.0)
    exact = barrier_price(K=K, H=H, kind="call", direction="down", style="out", **ARGS)
    assert abs(pay.mean() - exact) < 3 * pay.std() / np.sqrt(n_paths)


@pytest.mark.parametrize("kind,direction,H", CASES)
def test_ritchken_converges_to_closed_form(kind, direction, H):
    exact = barrier_price(K=100.0, H=H, kind=kind, direction=direction, style="out", **ARGS)
    tree = barrier_tree_price(K=100.0, H=H, kind=kind, direction=direction, n=800, scheme="ritchken", **ARGS)
    assert tree == pytest.approx(exact, abs=0.01)


def test_ritchken_error_shrinks_with_steps():
    exact = barrier_price(K=100.0, H=90.0, kind="call", direction="down", style="out", **ARGS)
    errs = [abs(barrier_tree_price(K=100.0, H=90.0, kind="call", direction="down", n=n, scheme="ritchken", **ARGS) - exact)
            for n in (100, 400, 1600)]
    assert errs[2] < errs[1] < errs[0]


def test_naive_tree_overprices_knock_out():
    """Missing excursions between nodes means the lattice knocks out too rarely."""
    exact = barrier_price(K=100.0, H=90.0, kind="call", direction="down", style="out", **ARGS)
    naive = barrier_tree_price(K=100.0, H=90.0, kind="call", direction="down", n=400, scheme="naive", **ARGS)
    assert naive > exact


@pytest.mark.parametrize("scheme", ["naive", "bgk", "ritchken"])
def test_tree_in_out_parity(scheme):
    kw = dict(K=100.0, H=90.0, kind="call", direction="down", n=200, scheme=scheme, **ARGS)
    total = barrier_tree_price(style="out", **kw) + barrier_tree_price(style="in", **kw)
    assert total == pytest.approx(black_scholes(K=100.0, kind="call", **ARGS), abs=1e-9)


def test_input_validation():
    with pytest.raises(ValueError):
        barrier_price(K=100.0, H=110.0, kind="call", direction="down", **ARGS)
    with pytest.raises(ValueError):
        barrier_price(K=100.0, H=90.0, kind="call", direction="sideways", **ARGS)
    with pytest.raises(ValueError):
        barrier_tree_price(K=100.0, H=90.0, scheme="magic", **ARGS)
    with pytest.raises(ValueError):
        barrier_tree_price(K=100.0, H=99.9, n=10, scheme="ritchken", **ARGS)
