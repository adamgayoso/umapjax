"""Tests for recursive label-propagation initialization."""

import numpy as np
import pytest
import umap.umap_
from sklearn.datasets import load_digits, make_blobs
from sklearn.manifold import trustworthiness

import umapjax
from conftest import AVAILABLE_LAYOUT_BACKENDS, HAS_JAX
from umapjax._init import _build_pca_anchor, _procrustes_align, coarsen_graph_label_prop, recursive_init


def test_coarsen_graph_label_prop():
    """Label-propagation coarsening should reduce graph size and keep weights symmetric in (0, 1]."""
    X, _ = make_blobs(n_samples=400, n_features=10, centers=5, random_state=42)
    graph, _, _ = umap.umap_.fuzzy_simplicial_set(X.astype(np.float32), 15, np.random.RandomState(42), "euclidean")
    coarse, labels = coarsen_graph_label_prop(graph, coarsening_ratio=4, random_state=np.random.RandomState(42))

    assert labels.shape == (400,)
    assert labels.min() == 0
    assert coarse.shape[0] == coarse.shape[1]
    assert coarse.shape[0] <= 120
    assert coarse.diagonal().sum() == 0.0
    assert np.all((coarse.data > 0.0) & (coarse.data <= 1.0 + 1e-6))
    sym_diff = np.abs((coarse - coarse.T).toarray()).max()
    assert sym_diff < 1e-6


@pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
def test_recursive_init_produces_structured_embedding():
    """Recursive init should produce finite coordinates preserving neighborhood structure."""
    from umapjax.layouts.jax import optimize_layout_euclidean as jax_optimize
    from umapjax.spectral.jax import spectral_layout as jax_spectral

    X, _ = make_blobs(n_samples=600, n_features=12, centers=5, random_state=42)
    X = X.astype(np.float32)
    graph, _, _ = umap.umap_.fuzzy_simplicial_set(X, 15, np.random.RandomState(42), "euclidean")
    a, b = umap.umap_.find_ab_params(1.0, 0.1)

    init_coords = recursive_init(
        data=X,
        graph=graph,
        n_components=2,
        random_state=np.random.RandomState(42),
        optimize_layout_fn=jax_optimize,
        spectral_fn=jax_spectral,
        a=a,
        b=b,
        recursive_init_kwds={"base_init_threshold": 100},
    )

    assert init_coords.shape == (600, 2)
    assert init_coords.dtype == np.float32
    assert np.all(np.isfinite(init_coords))
    assert trustworthiness(X, init_coords, n_neighbors=15) > 0.85


@pytest.mark.parametrize("layout_backend", AVAILABLE_LAYOUT_BACKENDS)
def test_umapjax_recursive_init_digits(layout_backend: str):
    """End-to-end UmapJax with init='recursive' and optimizer='adam' on digits."""
    digits = load_digits()
    X = digits.data[:500].astype(np.float32)

    model = umapjax.UmapJax(
        n_neighbors=15,
        n_epochs=150,
        init="recursive",
        optimizer="adam",
        layout_backend=layout_backend,
        recursive_init_kwds={"base_init_threshold": 100},
        random_state=42,
    )
    emb = model.fit_transform(X)
    assert emb.shape == (500, 2)
    assert np.all(np.isfinite(emb))
    tw = trustworthiness(X, emb, n_neighbors=15)
    assert tw > 0.90, f"Digits trustworthiness {tw:.3f} too low for {layout_backend}"


def test_procrustes_align_and_pca_anchor():
    """Verify Procrustes recovers orthogonal rotation and PCA anchor handles dense/sparse data."""
    rng = np.random.default_rng(0)
    ref = rng.normal(size=(100, 2)).astype(np.float32)
    theta = 0.7
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]], dtype=np.float32)
    rotated = (ref - ref.mean(0)) @ rot.T
    recovered = _procrustes_align(ref, rotated)
    np.testing.assert_allclose(rotated @ recovered, ref - ref.mean(0), atol=1e-4)

    X, _ = make_blobs(n_samples=250, n_features=12, centers=4, random_state=42)
    anchor, mask = _build_pca_anchor(
        X.astype(np.float32), n_components=2, random_state=np.random.RandomState(42), sample_size=100
    )
    assert anchor.shape == (100, 2)
    assert mask.shape == (250,)
    assert int(mask.sum()) == 100
    assert np.all(np.isfinite(anchor))


@pytest.mark.skipif(not HAS_JAX, reason="JAX not available")
def test_recursive_init_global_structure_digits():
    """Verify multi-level recursive_init + symmetric Adam preserves both local and global structure on digits."""
    digits = load_digits()
    X = digits.data[:1000].astype(np.float32)

    emb = umapjax.UmapJax(
        n_neighbors=15,
        n_epochs=100,
        init="recursive",
        optimizer="adam",
        layout_backend="jax",
        nearest_neighbor_backend="jax",
        recursive_init_kwds={"base_init_threshold": 200},
        random_state=42,
    ).fit_transform(X)

    tw = trustworthiness(X, emb, n_neighbors=15)
    rng = np.random.default_rng(42)
    i = rng.integers(0, len(X), size=5000)
    j = rng.integers(0, len(X), size=5000)
    glob_corr = float(np.corrcoef(np.linalg.norm(X[i] - X[j], axis=1), np.linalg.norm(emb[i] - emb[j], axis=1))[0, 1])

    assert tw >= 0.96, f"Trustworthiness {tw:.4f} below 0.96"
    assert glob_corr >= 0.48, f"Global distance correlation {glob_corr:.4f} below 0.48"
