"""Fuzzy simplicial set construction delegating core Numba routines to umap-learn."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import umap.umap_ as _umap_mod


def smooth_knn_dist(
    distances: np.ndarray,
    k: float,
    n_iter: int = 64,
    local_connectivity: float = 1.0,
    bandwidth: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute k-NN bandwidths (sigmas) and local connectivity offsets (rhos) via umap-learn.

    Parameters
    ----------
    distances
        Array of sorted neighbor distances of shape ``(n_samples, n_neighbors)``.
    k
        Effective target perplexity / number of neighbors.
    n_iter
        Maximum binary-search iterations per point.
    local_connectivity
        Number of nearest neighbors assumed to be connected at full strength.
    bandwidth
        Target bandwidth scaling factor.

    Returns
    -------
    sigmas
        Per-point normalization bandwidths of shape ``(n_samples,)``.
    rhos
        Distance to the nearest non-zero-distance neighbor per point.
    """
    return _umap_mod.smooth_knn_dist(
        np.asarray(distances, dtype=np.float32, order="C"),
        float(k),
        n_iter=n_iter,
        local_connectivity=float(local_connectivity),
        bandwidth=float(bandwidth),
    )


def fuzzy_simplicial_set_from_knn(
    knn_indices: np.ndarray,
    knn_dists: np.ndarray,
    n_neighbors: int,
    local_connectivity: float = 1.0,
    set_op_mix_ratio: float = 1.0,
    disconnection_distance: float | None = None,
) -> tuple[sp.coo_matrix, np.ndarray, np.ndarray]:
    """Construct a symmetrized fuzzy simplicial set graph from k-NN indices and distances.

    Parameters
    ----------
    knn_indices
        Neighbor indices of shape ``(n_samples, n_neighbors)``.
    knn_dists
        Neighbor distances of shape ``(n_samples, n_neighbors)``.
    n_neighbors
        Number of neighbors considered per point.
    local_connectivity
        Number of nearest neighbors assumed locally connected.
    set_op_mix_ratio
        Fuzzy union vs. fuzzy intersection blend weight in ``[0, 1]``.
    disconnection_distance
        Optional threshold above which neighbor edges are disconnected.

    Returns
    -------
    graph
        Symmetrized sparse fuzzy simplicial set graph in COO format.
    sigmas
        Computed bandwidth scaling array.
    rhos
        Computed local connectivity offset array.
    """
    indices = np.asarray(knn_indices, dtype=np.int32).copy()
    dists = np.asarray(knn_dists, dtype=np.float32).copy()
    if disconnection_distance is not None and np.isfinite(disconnection_distance):
        disconnected = dists >= disconnection_distance
        indices[disconnected] = -1
        dists[disconnected] = np.inf

    sigmas, rhos = smooth_knn_dist(
        dists,
        float(n_neighbors),
        local_connectivity=float(local_connectivity),
    )
    rows, cols, vals, _ = _umap_mod.compute_membership_strengths(
        indices, dists, sigmas, rhos, return_dists=False, bipartite=False
    )

    n_samples = indices.shape[0]
    directed = sp.coo_matrix((vals, (rows, cols)), shape=(n_samples, n_samples)).tocsr()
    directed.eliminate_zeros()

    transpose = directed.T
    prod_matrix = directed.multiply(transpose)
    result = set_op_mix_ratio * (directed + transpose - prod_matrix) + (1.0 - set_op_mix_ratio) * prod_matrix
    result.eliminate_zeros()
    return result.tocoo(), sigmas, rhos


def build_bipartite_fuzzy_graph(
    knn_indices: np.ndarray,
    knn_dists: np.ndarray,
    n_train: int,
    n_neighbors: int,
    local_connectivity: float = 1.0,
    disconnection_distance: float | None = None,
) -> sp.coo_matrix:
    """Construct a bipartite fuzzy simplicial set graph for out-of-sample ``transform``.

    Parameters
    ----------
    knn_indices
        Training neighbor indices of shape ``(n_query, n_neighbors)``.
    knn_dists
        Training neighbor distances of shape ``(n_query, n_neighbors)``.
    n_train
        Total number of fitted training vertices (column count of the graph).
    n_neighbors
        Number of nearest neighbors queried per point.
    local_connectivity
        Number of nearest neighbors assumed locally connected.
    disconnection_distance
        Optional threshold above which query-to-train edges are disconnected.

    Returns
    -------
    graph
        Bipartite sparse COO graph of shape ``(n_query, n_train)``.
    """
    indices = np.asarray(knn_indices, dtype=np.int32).copy()
    dists = np.asarray(knn_dists, dtype=np.float32).copy()
    if disconnection_distance is not None and np.isfinite(disconnection_distance):
        disconnected = dists >= disconnection_distance
        indices[disconnected] = -1
        dists[disconnected] = np.inf

    adjusted_lc = max(0.0, float(local_connectivity) - 1.0)
    sigmas, rhos = smooth_knn_dist(
        dists,
        float(n_neighbors),
        local_connectivity=adjusted_lc,
    )
    rows, cols, vals, _ = _umap_mod.compute_membership_strengths(
        indices, dists, sigmas, rhos, return_dists=False, bipartite=True
    )
    return sp.coo_matrix((vals, (rows, cols)), shape=(indices.shape[0], n_train))
