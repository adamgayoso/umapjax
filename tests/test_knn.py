"""Tests for accelerator exact k-NN search and vectorized fuzzy simplicial set construction."""

import numpy as np
import pytest
import umap.umap_
from sklearn.datasets import make_blobs
from sklearn.neighbors import NearestNeighbors

from _helpers import AVAILABLE_KNN_BACKENDS
from umapjax.knn import fuzzy_simplicial_set_from_knn, knn_search, smooth_knn_dist


@pytest.mark.parametrize("backend", AVAILABLE_KNN_BACKENDS)
@pytest.mark.parametrize("metric", ["euclidean", "cosine", "manhattan"])
def test_knn_search_matches_sklearn(backend: str, metric: str):
    """Exact accelerator k-NN should match sklearn NearestNeighbors distances and indices."""
    X, _ = make_blobs(n_samples=180, n_features=16, centers=4, random_state=42)
    X = X.astype(np.float32)
    k = 12

    sk_nn = NearestNeighbors(n_neighbors=k, metric=metric).fit(X)
    ref_dists, ref_idx = sk_nn.kneighbors(X)

    idx, dists = knn_search(X, n_neighbors=k, metric=metric, backend=backend, chunk_size=64)

    assert idx.shape == (180, k)
    assert dists.shape == (180, k)
    assert idx.dtype == np.int32
    assert dists.dtype == np.float32
    assert np.all(idx[:, 0] == np.arange(180))
    np.testing.assert_allclose(dists, ref_dists, atol=1e-4, rtol=1e-4)
    # Index order may only differ on float32 distance ties within 1e-5
    mismatches = idx != ref_idx
    if np.any(mismatches):
        assert np.all(np.abs(dists[mismatches] - ref_dists[mismatches]) < 1e-5)
        for row in np.flatnonzero(np.any(mismatches, axis=1)):
            assert set(idx[row]) == set(ref_idx[row])


@pytest.mark.parametrize("backend", AVAILABLE_KNN_BACKENDS)
def test_knn_search_query_matches_sklearn(backend: str):
    """Out-of-sample query k-NN should match sklearn NearestNeighbors."""
    rng = np.random.default_rng(123)
    X = rng.normal(size=(150, 10)).astype(np.float32)
    Q = rng.normal(size=(40, 10)).astype(np.float32)
    k = 10

    sk_nn = NearestNeighbors(n_neighbors=k, metric="euclidean").fit(X)
    ref_dists, ref_idx = sk_nn.kneighbors(Q)

    idx, dists = knn_search(X, n_neighbors=k, metric="euclidean", backend=backend, query=Q, chunk_size=16)

    np.testing.assert_allclose(dists, ref_dists, atol=1e-4, rtol=1e-4)
    np.testing.assert_array_equal(idx, ref_idx)


@pytest.mark.skipif(not AVAILABLE_KNN_BACKENDS, reason="No accelerator k-NN backend available")
def test_smooth_knn_dist_matches_umap_learn():
    """Vectorized smooth_knn_dist should numerically match umap-learn's numba implementation."""
    X, _ = make_blobs(n_samples=200, n_features=12, centers=4, random_state=7)
    X = X.astype(np.float32)
    k = 15

    idx, dists = knn_search(X, n_neighbors=k, metric="euclidean", backend=AVAILABLE_KNN_BACKENDS[0])

    sigmas_ref, rhos_ref = umap.umap_.smooth_knn_dist(dists, float(k), local_connectivity=1.0)
    sigmas, rhos = smooth_knn_dist(dists, float(k), local_connectivity=1.0)

    np.testing.assert_allclose(rhos, rhos_ref, atol=1e-5)
    np.testing.assert_allclose(sigmas, sigmas_ref, atol=1e-4, rtol=1e-4)

    graph, _, _ = fuzzy_simplicial_set_from_knn(idx, dists, n_neighbors=k)
    ref_graph, _, _ = umap.umap_.fuzzy_simplicial_set(
        X, k, np.random.RandomState(42), "euclidean", knn_indices=idx, knn_dists=dists
    )
    diff = np.abs((graph.tocsr() - ref_graph.tocsr()).toarray()).max()
    assert diff < 1e-4
