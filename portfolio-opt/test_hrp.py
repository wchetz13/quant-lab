import numpy as np
import pytest

from hrp import (
    cluster_variance,
    correlation_distance,
    correlation_from_cov,
    hrp_weights,
    inverse_variance_weights,
    quasi_diagonal_order,
)
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def block_cov(vols, blocks, rho_in=0.8, rho_out=0.1):
    n = len(vols)
    corr = np.full((n, n), rho_out)
    for b in blocks:
        for i in b:
            for j in b:
                corr[i, j] = rho_in
    np.fill_diagonal(corr, 1.0)
    return corr * np.outer(vols, vols)


def test_weights_are_long_only_and_sum_to_one():
    cov = block_cov([0.1, 0.2, 0.15, 0.3, 0.25, 0.12], [[0, 1, 2], [3, 4, 5]])
    w = hrp_weights(cov)
    assert w.sum() == pytest.approx(1.0)
    assert np.all(w > 0)


def test_uncorrelated_assets_give_inverse_variance():
    vols = np.array([0.1, 0.2, 0.4, 0.05])
    cov = np.diag(vols**2)
    # with zero correlation every bisection is a pure inverse-variance split
    w = hrp_weights(cov)
    np.testing.assert_allclose(w, inverse_variance_weights(cov), atol=1e-12)


def test_single_and_two_assets():
    assert hrp_weights(np.array([[0.04]])).tolist() == [1.0]
    cov = np.array([[0.04, 0.0], [0.0, 0.01]])
    np.testing.assert_allclose(hrp_weights(cov), [0.2, 0.8])


def test_permutation_invariance():
    # generic covariance (no tied distances, where linkage tie-breaking would depend on order)
    x = np.random.default_rng(3).normal(size=(200, 6)) @ np.random.default_rng(4).normal(size=(6, 6))
    cov = np.cov(x.T)
    perm = np.array([3, 0, 5, 1, 4, 2])
    w = hrp_weights(cov)
    w_perm = hrp_weights(cov[np.ix_(perm, perm)])
    np.testing.assert_allclose(w_perm, w[perm], atol=1e-12)


def test_quasi_diagonal_groups_blocks():
    cov = block_cov(np.full(6, 0.2), [[0, 2, 4], [1, 3, 5]], rho_in=0.9, rho_out=0.0)
    dist = correlation_distance(correlation_from_cov(cov))
    np.fill_diagonal(dist, 0.0)
    order = quasi_diagonal_order(linkage(squareform(dist), method="single"))
    assert sorted(order) == list(range(6))
    first = set(order[:3])
    assert first in ({0, 2, 4}, {1, 3, 5})


def test_handles_singular_covariance():
    # perfectly collinear assets make Sigma singular; HRP must still work
    x = np.random.default_rng(0).normal(size=(50, 3))
    x = np.column_stack([x, x[:, 0] * 2.0])
    cov = np.cov(x.T)
    assert np.linalg.matrix_rank(cov) == 3
    w = hrp_weights(cov)
    assert w.sum() == pytest.approx(1.0) and np.all(np.isfinite(w))


def test_cluster_variance_single_asset_is_its_variance():
    cov = np.diag([0.04, 0.09])
    assert cluster_variance(cov, [1]) == pytest.approx(0.09)


def test_distance_bounds_and_validation():
    d = correlation_distance(np.array([[1.0, -1.0], [-1.0, 1.0]]))
    assert d[0, 1] == pytest.approx(1.0) and d[0, 0] == 0.0
    with pytest.raises(ValueError):
        correlation_from_cov(np.diag([0.0, 1.0]))
