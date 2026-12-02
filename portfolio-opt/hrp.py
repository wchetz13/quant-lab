"""Hierarchical Risk Parity (Lopez de Prado, 2016).

HRP allocates by (1) clustering assets on a correlation distance, (2) reordering the
covariance matrix so similar assets are adjacent (quasi-diagonalisation), and (3) splitting
capital top-down through the cluster tree in inverse proportion to cluster variance.
It never inverts the covariance matrix, so it stays stable when Sigma is noisy or near singular.
"""

from __future__ import annotations

import numpy as np
from scipy.cluster.hierarchy import linkage
from scipy.spatial.distance import squareform


def correlation_from_cov(cov) -> np.ndarray:
    """Correlation matrix implied by a covariance matrix."""
    cov = np.asarray(cov, dtype=float)
    vol = np.sqrt(np.diag(cov))
    if np.any(vol <= 0):
        raise ValueError("covariance must have strictly positive variances")
    return cov / np.outer(vol, vol)


def correlation_distance(corr) -> np.ndarray:
    """Metric distance d_ij = sqrt((1 - rho_ij) / 2), in [0, 1]."""
    return np.sqrt(np.clip(0.5 * (1.0 - np.asarray(corr, dtype=float)), 0.0, 1.0))


def quasi_diagonal_order(link: np.ndarray) -> list[int]:
    """Leaf order of a scipy linkage matrix: clusters merged together stay adjacent."""
    n = link.shape[0] + 1
    order = [n * 2 - 2]  # root node id
    while any(i >= n for i in order):
        expanded: list[int] = []
        for node in order:
            if node < n:
                expanded.append(node)
            else:
                left, right = link[node - n, :2].astype(int)
                expanded.extend([left, right])
        order = expanded
    return order


def inverse_variance_weights(cov) -> np.ndarray:
    """Inverse-variance (diagonal-only) portfolio."""
    iv = 1.0 / np.diag(np.asarray(cov, dtype=float))
    return iv / iv.sum()


def cluster_variance(cov, idx: list[int]) -> float:
    """Variance of the inverse-variance portfolio restricted to the assets in `idx`."""
    sub = np.asarray(cov, dtype=float)[np.ix_(idx, idx)]
    w = inverse_variance_weights(sub)
    return float(w @ sub @ w)


def hrp_weights(cov, method: str = "single") -> np.ndarray:
    """Long-only fully-invested HRP weights from a covariance matrix.

    `method` is any scipy linkage method; Lopez de Prado uses single linkage.
    """
    cov = np.asarray(cov, dtype=float)
    n = cov.shape[0]
    if cov.shape != (n, n):
        raise ValueError("cov must be square")
    if n == 1:
        return np.ones(1)
    dist = correlation_distance(correlation_from_cov(cov))
    np.fill_diagonal(dist, 0.0)
    link = linkage(squareform(dist, checks=False), method=method)
    order = quasi_diagonal_order(link)

    w = np.ones(n)
    clusters = [order]
    while clusters:
        # bisect every cluster with more than one asset
        clusters = [c[i:j] for c in clusters if len(c) > 1 for i, j in ((0, len(c) // 2), (len(c) // 2, len(c)))]
        for k in range(0, len(clusters), 2):
            left, right = clusters[k], clusters[k + 1]
            v_l, v_r = cluster_variance(cov, left), cluster_variance(cov, right)
            alpha = 1.0 - v_l / (v_l + v_r)  # more capital to the lower-variance half
            w[left] *= alpha
            w[right] *= 1.0 - alpha
    return w
