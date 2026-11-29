"""Tests for comparing layout optimization backends and optimizers."""

import importlib

import numpy as np
import pytest
from sklearn.datasets import make_blobs
from sklearn.neighbors import NearestNeighbors

from _helpers import HAS_JAX, HAS_MLX, HAS_TORCH, compute_overlap

# Typical UMAP parameters (a, b) computed from min_dist=0.1
UMAP_A = 1.576943
UMAP_B = 0.8950608

_BACKEND_MODULES = {
    "jax": "umapjax.layouts.jax",
    "mlx": "umapjax.layouts.mlx",
    "torch": "umapjax.layouts.torch",
}


def _available_backend_names():
    return [name for name, avail in (("jax", HAS_JAX), ("mlx", HAS_MLX), ("torch", HAS_TORCH)) if avail]


def _load_backend(name: str):
    return importlib.import_module(_BACKEND_MODULES[name])


def _create_structured_test_data(n_samples: int = 200, k: int = 15, seed: int = 42):
    """Create structured test data with k-NN graph for layout optimization."""
    X, _ = make_blobs(n_samples=n_samples, n_features=10, centers=4, random_state=seed)
    initial_embedding = np.random.default_rng(seed).standard_normal((n_samples, 2)).astype(np.float32)

    nn = NearestNeighbors(n_neighbors=k).fit(X)
    distances, indices = nn.kneighbors(X)

    head = np.repeat(np.arange(n_samples), k).astype(np.int32)
    tail = indices.flatten().astype(np.int32)
    weight = (1.0 / (1.0 + distances.flatten())).astype(np.float32)

    return initial_embedding, head, tail, weight


def _run_backend(
    backend_module,
    head_embedding,
    head,
    tail,
    weight,
    n_epochs,
    seed,
    optimizer="adam",
    negative_selection_range=200_000,
    tail_embedding=None,
    move_other=None,
):
    """Run a layout optimization backend."""
    rng_state = np.array([seed], dtype=np.int64)
    tail_emb = head_embedding.copy() if tail_embedding is None else tail_embedding.copy()
    return backend_module.optimize_layout_euclidean(
        head_embedding=head_embedding.copy(),
        tail_embedding=tail_emb,
        head=head.copy(),
        tail=tail.copy(),
        weight=weight.copy(),
        n_epochs=n_epochs,
        a=UMAP_A,
        b=UMAP_B,
        rng_state=rng_state,
        gamma=1.0,
        initial_alpha=1.0,
        negative_sample_rate=5,
        batch_size=128,
        optimizer=optimizer,
        negative_selection_range=negative_selection_range,
        move_other=move_other,
    )


@pytest.mark.parametrize("name", _available_backend_names())
@pytest.mark.parametrize("optimizer", ["adam", "momentum", "sgd"])
def test_backends_produce_valid_and_deterministic_output(name, optimizer):
    """Test each backend & optimizer produces finite, reproducible float32 output."""
    backend = _load_backend(name)
    head_embedding, head, tail, weight = _create_structured_test_data()
    res1 = _run_backend(backend, head_embedding, head, tail, weight, n_epochs=25, seed=42, optimizer=optimizer)
    res2 = _run_backend(backend, head_embedding, head, tail, weight, n_epochs=25, seed=42, optimizer=optimizer)

    assert res1.shape == head_embedding.shape
    assert res1.dtype == np.float32
    assert np.all(np.isfinite(res1))
    if name == "jax":
        np.testing.assert_allclose(res1, res2, atol=1e-5)
    elif optimizer in ("adam", "momentum"):
        # Metal / MPS atomic scatter-add can introduce ~1e-4 float32 rounding differences
        np.testing.assert_allclose(res1, res2, atol=1e-3, rtol=1e-3)
    else:
        # Mini-batch SGD on Metal/MPS GPUs has atomic scatter-add float ordering variance;
        # verify structural reproducibility via neighbor overlap.
        overlap = compute_overlap(res1, res2, k=15)
        assert overlap > 0.5, f"{name} sgd overlap {overlap:.3f} is too low"


@pytest.mark.parametrize("name", _available_backend_names())
@pytest.mark.parametrize("optimizer", ["adam", "momentum", "sgd"])
def test_hard_negative_slab_sampling(name, optimizer):
    """Test random-projection hard-negative sampling when negative_selection_range < n_samples."""
    backend = _load_backend(name)
    head_embedding, head, tail, weight = _create_structured_test_data(n_samples=200, k=15)
    res = _run_backend(
        backend,
        head_embedding,
        head,
        tail,
        weight,
        n_epochs=25,
        seed=42,
        optimizer=optimizer,
        negative_selection_range=50,
    )
    assert res.shape == head_embedding.shape
    assert np.all(np.isfinite(res))


@pytest.mark.parametrize("name", _available_backend_names())
@pytest.mark.parametrize("optimizer", ["adam", "momentum", "sgd"])
def test_move_other_false_transform_layout(name, optimizer):
    """Test asymmetric transform optimization (move_other=False) keeps tail fixed and moves head."""
    backend = _load_backend(name)
    rng = np.random.default_rng(7)
    n_train, n_query = 120, 30
    tail_emb = rng.normal(size=(n_train, 2)).astype(np.float32)
    head_emb = rng.normal(size=(n_query, 2)).astype(np.float32)

    head = np.repeat(np.arange(n_query), 5).astype(np.int32)
    tail = rng.integers(0, n_train, size=n_query * 5, dtype=np.int32)
    weight = np.ones(n_query * 5, dtype=np.float32)

    res = _run_backend(
        backend,
        head_emb,
        head,
        tail,
        weight,
        n_epochs=20,
        seed=42,
        optimizer=optimizer,
        negative_selection_range=40,
        tail_embedding=tail_emb,
        move_other=False,
    )
    assert res.shape == head_emb.shape
    assert np.all(np.isfinite(res))
    assert not np.allclose(res, head_emb)


@pytest.mark.skipif(not HAS_MLX, reason="MLX not available")
def test_mlx_duplicate_index_accumulation():
    """Verify MLX accumulates duplicate head forces rather than overwriting."""
    mlx_layout = _load_backend("mlx")
    head_embedding = np.array([[0.0, 0.0], [5.0, 0.0], [0.0, 5.0]], dtype=np.float32)
    head = np.array([0, 0], dtype=np.int32)
    tail = np.array([1, 2], dtype=np.int32)
    weight = np.array([1.0, 1.0], dtype=np.float32)

    res_mlx = mlx_layout.optimize_layout_euclidean(
        head_embedding=head_embedding.copy(),
        tail_embedding=head_embedding.copy(),
        head=head,
        tail=tail,
        weight=weight,
        n_epochs=5,
        a=UMAP_A,
        b=UMAP_B,
        rng_state=np.array([42], dtype=np.int64),
        negative_sample_rate=0,
        optimizer="adam",
        move_other=False,
    )
    # Point 0 should move symmetrically toward both [5, 0] and [0, 5] (positive x and positive y)
    assert res_mlx[0, 0] > 0.1
    assert res_mlx[0, 1] > 0.1


@pytest.mark.parametrize("optimizer", ["adam", "momentum", "sgd"])
def test_all_backends_neighbor_overlap(optimizer):
    """Test that JAX, MLX, and PyTorch backends produce consistent neighbor structure."""
    names = _available_backend_names()
    if len(names) < 2:
        pytest.skip("Need at least two backends for cross-backend comparison")
    head_embedding, head, tail, weight = _create_structured_test_data()
    k = 15
    results = {}
    for name in names:
        backend = _load_backend(name)
        results[name] = _run_backend(
            backend, head_embedding, head, tail, weight, n_epochs=100, seed=42, optimizer=optimizer
        )
        assert np.all(np.isfinite(results[name]))

    if "jax" in results and "mlx" in results:
        overlap = compute_overlap(results["jax"], results["mlx"], k)
        assert overlap > 0.5, f"JAX-MLX overlap ({optimizer}) {overlap:.3f} is too low"
    if "jax" in results and "torch" in results:
        overlap = compute_overlap(results["jax"], results["torch"], k)
        assert overlap > 0.5, f"JAX-Torch overlap ({optimizer}) {overlap:.3f} is too low"
    if "mlx" in results and "torch" in results:
        overlap = compute_overlap(results["mlx"], results["torch"], k)
        assert overlap > 0.5, f"MLX-Torch overlap ({optimizer}) {overlap:.3f} is too low"


@pytest.mark.parametrize("name", _available_backend_names())
@pytest.mark.parametrize("optimizer", ["adam", "momentum"])
def test_symmetric_self_embedding_move_other_false_and_adaptive_scale(name, optimizer):
    """Test self_embedding=True with move_other=False and adaptive negative scale."""
    backend = _load_backend(name)
    head_embedding, head, tail, weight = _create_structured_test_data(n_samples=200, k=15)
    # Symmetrize edges so move_other=False updates all vertices evenly
    sym_head = np.concatenate([head, tail])
    sym_tail = np.concatenate([tail, head])
    sym_weight = np.concatenate([weight, weight])

    res = backend.optimize_layout_euclidean(
        head_embedding=head_embedding.copy(),
        tail_embedding=head_embedding.copy(),
        head=sym_head,
        tail=sym_tail,
        weight=sym_weight,
        n_epochs=30,
        a=UMAP_A,
        b=UMAP_B,
        rng_state=np.array([42], dtype=np.int64),
        optimizer=optimizer,
        negative_selection_range=50,
        negative_sample_scale_adaptation_samples=32,
        self_embedding=True,
        move_other=False,
    )
    assert res.shape == head_embedding.shape
    assert np.all(np.isfinite(res))
    assert not np.allclose(res, head_embedding)


def test_move_other_true_with_mismatched_lengths_raises():
    """move_other=True with different head/tail sizes must raise ValueError instead of out-of-bounds indexing."""
    from umapjax.layouts._common import prepare_layout_context

    head_emb = np.zeros((10, 2), dtype=np.float32)
    tail_emb = np.zeros((30, 2), dtype=np.float32)
    head = np.arange(10, dtype=np.int32)
    tail = np.arange(10, dtype=np.int32)
    weight = np.ones(10, dtype=np.float32)

    with pytest.raises(ValueError, match="move_other=True requires self_embedding=True"):
        prepare_layout_context(
            head_embedding=head_emb,
            tail_embedding=tail_emb,
            head=head,
            tail=tail,
            weight=weight,
            n_epochs=10,
            rng_state=np.array([42], dtype=np.int64),
            initial_alpha=1.0,
            negative_sample_rate=5,
            optimizer="adam",
            negative_selection_range=200_000,
            negative_sample_scale=None,
            negative_sample_scale_adaptation_samples=128,
            self_embedding=False,
            move_other=True,
            good_initialization=False,
            verbose=False,
            tqdm_kwds=None,
        )
