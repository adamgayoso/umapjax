import numpy as np
import pytest
import umap
from sklearn.datasets import load_digits, make_blobs
from sklearn.exceptions import NotFittedError
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors

import umapjax
from _helpers import (
    AVAILABLE_KNN_BACKENDS,
    AVAILABLE_LAYOUT_BACKENDS,
    AVAILABLE_SPECTRAL_BACKENDS,
    compute_overlap,
)


def test_package_has_version():
    assert umapjax.__version__ is not None


def test_initialization():
    """Test flexible initialization and parameter preservation."""
    model = umapjax.UmapJax(
        n_neighbors=10,
        min_dist=0.5,
        n_epochs=200,
        optimizer="momentum",
        init="recursive",
        nearest_neighbor_backend="jax",
    )
    assert model.n_neighbors == 10
    assert model.min_dist == 0.5
    assert model.n_epochs == 200
    assert model.optimizer == "momentum"
    assert model.init == "recursive"
    assert model.nearest_neighbor_backend == "jax"


def test_init_errors():
    """Test expected errors during initialization."""
    with pytest.raises(NotImplementedError, match="Only euclidean output metric is implemented"):
        umapjax.UmapJax(output_metric="cosine")

    with pytest.raises(NotImplementedError, match="Densmap is not implemented"):
        umapjax.UmapJax(densmap=True)

    with pytest.raises(ValueError, match="Unknown layout_backend"):
        umapjax.UmapJax(layout_backend="invalid")

    with pytest.raises(ValueError, match="Unknown spectral_backend"):
        umapjax.UmapJax(spectral_backend="invalid")

    with pytest.raises(ValueError, match="Unknown nearest_neighbor_backend"):
        umapjax.UmapJax(nearest_neighbor_backend="invalid")

    with pytest.raises(ValueError, match="requires compatibility_layout=False"):
        umapjax.UmapJax(compatibility_layout=True, optimizer="adam")


def test_method_errors():
    """Test expected errors for unfitted transform and unimplemented methods."""
    model = umapjax.UmapJax()
    dummy_data = np.random.rand(10, 5)

    with pytest.raises(NotFittedError):
        model.transform(dummy_data)

    with pytest.raises(NotImplementedError):
        model.inverse_transform(dummy_data)

    with pytest.raises(NotImplementedError):
        model.update(dummy_data)


def test_fit_transform_shape_and_type():
    """Test basic output properties."""
    X = np.random.rand(100, 10).astype(np.float32)
    model = umapjax.UmapJax(n_neighbors=5, n_epochs=50)
    embedding = model.fit_transform(X)

    assert embedding.dtype == np.float32
    assert model.embedding_.dtype == np.float32
    assert embedding.shape == (100, 2)
    assert np.all(np.isfinite(embedding))


def test_batch_size_parameter():
    """Test that batch_size parameter is respected and runs without error."""
    X, _ = make_blobs(n_samples=150, n_features=10, centers=4, random_state=42)
    model_small = umapjax.UmapJax(n_neighbors=5, batch_size=32, random_state=42)
    embedding_small = model_small.fit_transform(X)
    assert embedding_small.shape == (150, 2)

    model_large = umapjax.UmapJax(n_neighbors=5, batch_size=150, random_state=42)
    embedding_large = model_large.fit_transform(X)
    assert embedding_large.shape == (150, 2)

    overlap = compute_overlap(embedding_small, embedding_large, k=5)
    assert overlap > 0.65, f"Overlap {overlap} is too low"


@pytest.mark.parametrize("init_mode", ["auto", "recursive", "spectral", "tswspectral", "pca", "random"])
def test_init_modes(init_mode: str):
    """Test all supported string initialization modes."""
    X, _ = make_blobs(n_samples=150, n_features=10, centers=3, random_state=0)
    X = X.astype(np.float32)
    model = umapjax.UmapJax(n_neighbors=10, n_epochs=60, init=init_mode, random_state=0)
    emb = model.fit_transform(X)
    assert emb.shape == (150, 2)
    assert emb.dtype == np.float32
    assert np.all(np.isfinite(emb))


def test_init_custom_array_and_invalid():
    """Test custom array init and invalid init error."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(80, 8)).astype(np.float32)
    init_arr = rng.normal(size=(80, 2)).astype(np.float32)

    emb = umapjax.UmapJax(n_neighbors=8, n_epochs=40, init=init_arr, random_state=0).fit_transform(X)
    assert emb.shape == (80, 2)
    assert np.all(np.isfinite(emb))

    with pytest.raises(ValueError):
        umapjax.UmapJax(n_neighbors=8, n_epochs=10, init="not_a_valid_init").fit_transform(X)


@pytest.mark.parametrize("optimizer", ["adam", "momentum", "sgd", "compatibility"])
def test_optimizer_modes(optimizer: str):
    """Test all optimizer choices produce valid high-trustworthiness embeddings."""
    X, _ = make_blobs(n_samples=200, n_features=12, centers=4, random_state=42)
    compat = optimizer in ("sgd", "compatibility")
    model = umapjax.UmapJax(
        n_neighbors=15,
        n_epochs=150,
        optimizer=optimizer,
        compatibility_layout=compat,
        random_state=42,
    )
    emb = model.fit_transform(X)
    assert emb.shape == (200, 2)
    assert np.all(np.isfinite(emb))
    tw = trustworthiness(X, emb, n_neighbors=15)
    assert tw > 0.90, f"Trustworthiness {tw:.3f} too low for optimizer={optimizer}"


@pytest.mark.parametrize("layout_backend", AVAILABLE_LAYOUT_BACKENDS)
@pytest.mark.parametrize("spectral_backend", AVAILABLE_SPECTRAL_BACKENDS)
@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
def test_comparison_with_umap_learn(metric: str, layout_backend: str, spectral_backend: str):
    """Compare UmapJax with umap-learn 0.6 pipeline by checking neighbor overlap and trustworthiness."""
    X, _ = make_blobs(n_samples=400, n_features=20, centers=5, random_state=42)
    k = 15

    ref_kwargs = {"compatibility_layout": False, "optimizer": "adam"} if hasattr(umap, "label_prop") else {}
    ref_model_1 = umap.UMAP(n_neighbors=k, n_epochs=200, metric=metric, random_state=42, **ref_kwargs)
    embedding_ref_1 = ref_model_1.fit_transform(X)

    ref_model_2 = umap.UMAP(n_neighbors=k, n_epochs=200, metric=metric, random_state=43, **ref_kwargs)
    embedding_ref_2 = ref_model_2.fit_transform(X)

    jax_model = umapjax.UmapJax(
        n_neighbors=k,
        n_epochs=200,
        metric=metric,
        random_state=42,
        init="spectral",
        optimizer="adam",
        layout_backend=layout_backend,
        spectral_backend=spectral_backend,
    )
    embedding_jax = jax_model.fit_transform(X)

    baseline_overlap = compute_overlap(embedding_ref_1, embedding_ref_2, k)
    jax_overlap = compute_overlap(embedding_ref_1, embedding_jax, k)
    assert abs(jax_overlap - baseline_overlap) <= 0.15 or jax_overlap >= baseline_overlap - 0.1

    tw_ref = trustworthiness(X, embedding_ref_1, n_neighbors=k)
    tw_jax = trustworthiness(X, embedding_jax, n_neighbors=k)
    assert tw_jax >= tw_ref - 0.05


@pytest.mark.parametrize("nn_backend", ["auto", *AVAILABLE_KNN_BACKENDS])
@pytest.mark.parametrize("layout_backend", AVAILABLE_LAYOUT_BACKENDS)
def test_transform_out_of_sample(nn_backend: str, layout_backend: str):
    """Test out-of-sample transform preserves cluster assignment across k-NN and layout backends."""
    digits = load_digits()
    X, y = digits.data.astype(np.float32), digits.target
    X_train, y_train = X[:800], y[:800]
    X_test, y_test = X[800:1000], y[800:1000]

    model = umapjax.UmapJax(
        n_neighbors=15,
        n_epochs=150,
        random_state=42,
        nearest_neighbor_backend=nn_backend,
        layout_backend=layout_backend,
    )
    emb_train = model.fit_transform(X_train)
    emb_test = model.transform(X_test)

    assert emb_test.shape == (len(X_test), 2)
    assert emb_test.dtype == np.float32
    assert np.all(np.isfinite(emb_test))

    # Nearest training neighbor in embedding space should largely match label
    nn = NearestNeighbors(n_neighbors=1).fit(emb_train)
    _, idx = nn.kneighbors(emb_test)
    acc = float(np.mean(y_train[idx.ravel()] == y_test))
    assert acc > 0.85, f"Out-of-sample 1-NN accuracy {acc:.3f} too low for nn={nn_backend}, layout={layout_backend}"


def test_default_auto_layout_backend_and_n_components_3():
    """Default layout_backend='auto' resolves to an installed backend and supports n_components=3."""
    from umapjax._core import _resolve_layout_backend

    resolved = _resolve_layout_backend("auto")
    assert resolved in AVAILABLE_LAYOUT_BACKENDS

    X, _ = make_blobs(n_samples=120, n_features=10, centers=3, random_state=42)
    X = X.astype(np.float32)
    model = umapjax.UmapJax(n_neighbors=10, n_components=3, n_epochs=40, random_state=42)
    assert model.layout_backend == "auto"
    emb = model.fit_transform(X)
    assert emb.shape == (120, 3)
    assert emb.dtype == np.float32
    assert np.all(np.isfinite(emb))


def test_empty_graph_simplicial_set_embedding():
    """simplicial_set_embedding handles an empty graph without raising on graph.data.max()."""
    import scipy.sparse as sp

    from umapjax._core import simplicial_set_embedding

    X = np.random.default_rng(0).normal(size=(20, 5)).astype(np.float32)
    empty_graph = sp.coo_matrix((20, 20), dtype=np.float32)
    emb, aux = simplicial_set_embedding(
        data=X,
        graph=empty_graph,
        n_components=2,
        initial_alpha=1.0,
        a=1.5,
        b=0.9,
        gamma=1.0,
        negative_sample_rate=5,
        n_epochs=50,
        init="random",
        random_state=np.random.RandomState(0),
        metric="euclidean",
        metric_kwds=None,
    )
    assert emb.shape == (20, 2)
    assert np.all(np.isfinite(emb))
    assert aux == {}


def test_transform_mode_graph_and_sparse_fallback_warning():
    """Test transform_mode='graph' and sparse X fallback warning for accelerator k-NN."""
    import scipy.sparse as sp

    X, _ = make_blobs(n_samples=120, n_features=8, centers=3, random_state=7)
    X_sparse = sp.csr_matrix(X.astype(np.float32))

    model = umapjax.UmapJax(
        n_neighbors=10,
        n_epochs=40,
        nearest_neighbor_backend="jax",
        transform_mode="graph",
        random_state=7,
    )
    with pytest.warns(UserWarning, match="does not support sparse matrices or unique=True"):
        model.fit(X_sparse[:100])

    out_graph = model.transform(X_sparse[100:])
    assert sp.issparse(out_graph)
    assert out_graph.shape == (20, 100)
