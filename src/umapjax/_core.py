"""
Umap implementation using JAX, PyTorch, and MLX, core implementation.

This code was adapted from umap-learn.
Copyright (c) 2017, Leland McInnes
Licensed under the BSD 3-Clause License.
https://github.com/lmcinnes/umap/blob/master/LICENSE.txt
"""

from __future__ import annotations

import inspect
import warnings
from collections.abc import Callable
from importlib import import_module
from importlib.util import find_spec
from typing import Any, Literal

import numpy as np
import scipy.sparse as sp
from jaxtyping import Float
from sklearn.utils import check_array, check_random_state
from sklearn.utils.validation import check_is_fitted
from umap import UMAP
from umap.spectral import spectral_layout as spectral_layout_scipy
from umap.umap_ import init_graph_transform

from umapjax._init import initialize_embedding, rescale_embedding
from umapjax.knn import build_bipartite_fuzzy_graph, knn_search
from umapjax.layouts._common import resolve_optimizer

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1

ArrayLike = np.ndarray | sp.spmatrix
RandomState = int | np.random.RandomState | None

_UMAP_INIT_PARAMS = frozenset(inspect.signature(UMAP.__init__).parameters)
_HAS_UMAP_06 = "compatibility_layout" in _UMAP_INIT_PARAMS

_LAYOUT_BACKENDS = {
    "jax": ("umapjax.layouts.jax", "optimize_layout_euclidean", "jax"),
    "mx": ("umapjax.layouts.mlx", "optimize_layout_euclidean", "mlx"),
    "torch": ("umapjax.layouts.torch", "optimize_layout_euclidean", "torch"),
}

_SPECTRAL_BACKENDS = {
    "jax": ("umapjax.spectral.jax", "spectral_layout", "jax"),
    "mx": ("umapjax.spectral.mlx", "spectral_layout", "mlx"),
    "torch": ("umapjax.spectral.torch", "spectral_layout", "torch"),
    "scipy": None,
}

_ACCEL_KNN_BACKENDS = frozenset({"jax", "mx", "torch"})
_ALL_KNN_BACKENDS = frozenset({"auto", "pynndescent", "rinnd", "jax", "mx", "torch"})


def _lazy_import(backend: str, backends: dict, backend_type: str) -> Callable:
    """Lazily import a backend function."""
    if backend not in backends:
        raise ValueError(f"Unknown {backend_type}: {backend}")

    config = backends[backend]
    if config is None:
        return spectral_layout_scipy

    module_path, func_name, extra = config
    try:
        module = import_module(module_path)
        return getattr(module, func_name)
    except ImportError as e:
        raise ImportError(
            f"{backend} backend requires installation. Install with: pip install 'umapjax[{extra}]'"
        ) from e


def _resolve_layout_backend(backend: str) -> str:
    """Resolve ``layout_backend="auto"`` to the first installed accelerator backend."""
    if backend == "auto":
        for name, pkg in (("jax", "jax"), ("mx", "mlx"), ("torch", "torch")):
            if find_spec(pkg) is not None:
                return name
        raise ImportError(
            "No layout backend installed. Install one with: "
            "pip install 'umapjax[jax]', 'umapjax[torch]', or 'umapjax[mlx]'"
        )
    if backend not in _LAYOUT_BACKENDS:
        raise ValueError(f"Unknown layout_backend: {backend!r}")
    return backend


def _get_layout_fn(backend: str) -> Callable:
    """Get the layout optimization function for the specified backend."""
    return _lazy_import(_resolve_layout_backend(backend), _LAYOUT_BACKENDS, "layout_backend")


def _get_spectral_fn(backend: str) -> Callable:
    """Get the spectral layout function for the specified backend."""
    return _lazy_import(backend, _SPECTRAL_BACKENDS, "spectral_backend")


def _resolve_compat_and_optimizer(
    compatibility_layout: bool | None,
    optimizer: str | None,
) -> tuple[bool, str]:
    """Resolve effective ``(compatibility_layout, optimizer)`` for umapjax."""
    if compatibility_layout is True:
        if optimizer is None:
            return True, "sgd"
        resolved_opt = resolve_optimizer(optimizer)
        if resolved_opt != "sgd":
            raise ValueError(
                f"optimizer={optimizer!r} requires compatibility_layout=False; "
                "compatibility_layout=True always uses the legacy sgd optimizer."
            )
        return True, "sgd"

    if optimizer is None:
        return False, "adam"

    resolved_opt = resolve_optimizer(optimizer)
    if compatibility_layout is None and resolved_opt == "sgd":
        return True, "sgd"
    return bool(compatibility_layout) if compatibility_layout is not None else False, resolved_opt


def simplicial_set_embedding(
    data: Float[np.ndarray, " n_samples n_features"] | sp.spmatrix,
    graph: sp.spmatrix,
    n_components: int,
    initial_alpha: float,
    a: float,
    b: float,
    gamma: float,
    negative_sample_rate: int,
    n_epochs: int | None,
    init: Literal["auto", "recursive", "spectral", "tswspectral", "pca", "random"]
    | Float[np.ndarray, " n_samples n_components"],
    random_state: RandomState,
    metric: str | Callable,
    metric_kwds: dict | None,
    verbose: bool = False,
    tqdm_kwds: dict | None = None,
    batch_size: int | None = None,
    spectral_backend: Literal["jax", "mx", "torch", "scipy"] = "scipy",
    layout_backend: Literal["auto", "jax", "mx", "torch"] = "auto",
    optimizer: Literal["adam", "momentum", "sgd", "compatibility"] | None = None,
    compatibility_layout: bool | None = None,
    negative_selection_range: int | None = 200_000,
    negative_sample_scale: float | None = None,
    negative_sample_scale_adaptation_samples: int = 128,
    recursive_coarsening_ratio: int = 4,
    recursive_init_kwds: dict[str, Any] | None = None,
    init_rescale: str = "isotropic",
    init_scale_factor: float = 1.0,
    device: str | None = None,
) -> tuple[Float[np.ndarray, " n_samples n_components"], dict]:
    """Perform a fuzzy simplicial set embedding.

    Initializes low-dimensional coordinates (via recursive label-propagation
    coarsening, spectral embedding, PCA, random, or a custom array) and
    minimizes fuzzy set cross entropy using the chosen accelerator backend.

    Parameters
    ----------
    data
        The source data to be embedded by UMAP.
    graph
        The 1-skeleton of the high-dimensional fuzzy simplicial set represented
        as a sparse weighted adjacency matrix.
    n_components
        The dimensionality of the Euclidean space into which to embed the data.
    initial_alpha
        Initial learning rate for the optimization loop.
    a
        Parameter of differentiable approximation of right adjoint functor.
    b
        Parameter of differentiable approximation of right adjoint functor.
    gamma
        Weight to apply to negative samples.
    negative_sample_rate
        The number of negative samples to select per positive sample in the
        optimization process.
    n_epochs
        The number of training epochs to use in optimizing the low-dimensional
        embedding. If ``None``, defaults to 500 for datasets up to 10,000 samples
        and 200 otherwise.
    init
        How to initialize the low-dimensional embedding: ``"auto"``,
        ``"recursive"``, ``"spectral"``, ``"tswspectral"``, ``"pca"``,
        ``"random"``, or an explicit array of coordinates.
    random_state
        A seed, ``numpy.random.RandomState`` instance, or ``None``.
    metric
        Metric used to measure distance in high-dimensional space; used when
        multiple connected components are laid out or recursive PCA anchors are built.
    metric_kwds
        Keyword arguments passed to ``metric``.
    verbose
        Whether to report progress during optimization.
    tqdm_kwds
        Keyword arguments passed to the ``tqdm`` progress bar.
    batch_size
        The edge/vertex chunk size to use for the optimization loop.
    spectral_backend
        Backend used for spectral layout initialization: ``"scipy"``,
        ``"jax"``, ``"torch"``, or ``"mx"``.
    layout_backend
        Accelerator backend used for layout optimization: ``"auto"`` (first
        installed among ``"jax"``, ``"mx"``, ``"torch"``), ``"jax"``,
        ``"torch"``, or ``"mx"``.
    optimizer
        Optimizer to use: ``"adam"``, ``"momentum"``, ``"sgd"``,
        ``"compatibility"``, or ``None``.
    compatibility_layout
        Whether to use legacy UMAP 0.5-style SGD layout behavior. When ``None``,
        inferred from ``optimizer``.
    negative_selection_range
        Window size along a random 1D projection used for hard-negative sampling
        when larger graphs exceed this threshold, or ``None`` for uniform sampling.
    negative_sample_scale
        Optional fixed scale applied to repulsive forces; when ``None``,
        adapted automatically when ``compatibility_layout`` is ``False``.
    negative_sample_scale_adaptation_samples
        Number of sampled vertices used when adapting the negative sample scale.
    recursive_coarsening_ratio
        Target graph coarsening factor per level during ``init="recursive"``.
    recursive_init_kwds
        Optional keyword arguments configuring recursive initialization
        (e.g., ``base_init_threshold``, ``n_embedding_epochs``, ``curve_schedule``).
    init_rescale
        Method used to rescale initialization coordinates before optimization.
    init_scale_factor
        Multiplicative scale factor applied during initialization rescaling.
    device
        Target compute device override (primarily used by the ``"torch"`` backend).

    Returns
    -------
    embedding
        The optimized ``(n_samples, n_components)`` float32 embedding array.
    aux_data
        Empty dictionary reserved for API compatibility with ``umap-learn``.
    """
    compat, resolved_opt = _resolve_compat_and_optimizer(compatibility_layout, optimizer)

    graph = graph.tocoo()
    graph.sum_duplicates()

    default_epochs = 500 if graph.shape[0] <= 10000 else 200
    if n_epochs is None:
        n_epochs = default_epochs

    if graph.nnz > 0:
        cutoff_epochs = float(n_epochs) if n_epochs > 10 else float(default_epochs)
        graph.data[graph.data < (graph.data.max() / cutoff_epochs)] = 0.0
        graph.eliminate_zeros()

    spectral_fn = _get_spectral_fn(spectral_backend)
    optimize_layout_fn = _get_layout_fn(layout_backend)

    def _spectral_with_device(s_data, s_graph, s_dim, s_rng, metric="euclidean", metric_kwds=None):
        if spectral_backend == "scipy":
            return spectral_fn(s_data, s_graph, s_dim, s_rng, metric=metric, metric_kwds=metric_kwds)
        return spectral_fn(s_data, s_graph, s_dim, s_rng, metric=metric, metric_kwds=metric_kwds, device=device)

    embedding = initialize_embedding(
        data=data,
        graph=graph,
        n_components=n_components,
        init=init,
        random_state=random_state,
        spectral_fn=_spectral_with_device,
        optimize_layout_fn=optimize_layout_fn,
        a=a,
        b=b,
        metric=metric,
        metric_kwds=metric_kwds,
        compatibility_layout=compat,
        recursive_coarsening_ratio=recursive_coarsening_ratio,
        recursive_init_kwds=recursive_init_kwds,
        optimizer=resolved_opt,
        negative_selection_range=negative_selection_range,
        batch_size=batch_size,
        device=device,
    )

    if compat:
        span = np.max(embedding, 0) - np.min(embedding, 0)
        span = np.where(span > 0.0, span, 1.0)
        embedding = (10.0 * (embedding - np.min(embedding, 0)) / span).astype(np.float32, order="C")
    else:
        embedding = rescale_embedding(
            embedding,
            n_vertices=embedding.shape[0],
            gamma=gamma,
            method=init_rescale,
            scale_factor=init_scale_factor,
            graph=graph,
        )

    head = graph.row
    tail = graph.col
    weight = graph.data
    rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)

    resolved_init_str = ("spectral" if compat else "recursive") if (isinstance(init, str) and init == "auto") else init
    base_threshold = int((recursive_init_kwds or {}).get("base_init_threshold", 1024))
    good_init = (
        isinstance(resolved_init_str, str) and resolved_init_str == "recursive" and graph.shape[0] > base_threshold
    )

    embedding = optimize_layout_fn(
        head_embedding=embedding,
        tail_embedding=embedding,
        head=head,
        tail=tail,
        weight=weight,
        n_epochs=n_epochs,
        a=a,
        b=b,
        rng_state=rng_state,
        gamma=gamma,
        initial_alpha=initial_alpha,
        negative_sample_rate=negative_sample_rate,
        verbose=verbose,
        tqdm_kwds=tqdm_kwds,
        batch_size=batch_size,
        optimizer=resolved_opt,
        negative_selection_range=negative_selection_range,
        negative_sample_scale=negative_sample_scale,
        negative_sample_scale_adaptation_samples=negative_sample_scale_adaptation_samples,
        self_embedding=True,
        move_other=(resolved_opt == "sgd"),
        good_initialization=good_init,
        device=device,
    )
    return embedding, {}


class UmapJax(UMAP):
    """Accelerated UMAP estimator with JAX, PyTorch, and MLX backends.

    Inherits the ``umap.UMAP`` scikit-learn API while accelerating layout
    optimization, initialization, spectral decomposition, and optional exact
    k-NN search across CPU, GPU, TPU, and Apple Silicon backends. Aligned with
    the ``umap-learn`` 0.6 pipeline (excluding ``densmap`` and non-Euclidean
    ``output_metric``).

    Parameters
    ----------
    n_neighbors
        The size of local neighborhood used for manifold approximation. Larger
        values capture more global structure, while smaller values preserve
        more local detail.
    n_components
        The dimension of the space to embed into.
    metric
        The metric to use to compute distances in high-dimensional space
        (a named metric string or callable).
    metric_kwds
        Arguments to pass on to ``metric`` (such as ``p`` for Minkowski).
    output_metric
        Output metric for embedding space. Only ``"euclidean"`` is supported.
    output_metric_kwds
        Arguments to pass on to ``output_metric``.
    n_epochs
        Number of training epochs to optimize the low-dimensional embedding.
        If ``None``, chosen automatically from dataset size (500 for ``<= 10000``
        samples, 200 otherwise).
    learning_rate
        Initial learning rate for the embedding optimization.
    init
        How to initialize the low-dimensional embedding. Supports ``"auto"``
        (resolves to ``"recursive"`` in modern mode or ``"spectral"`` under
        ``compatibility_layout=True``), ``"recursive"``, ``"spectral"``,
        ``"tswspectral"``, ``"pca"``, ``"random"``, or a custom coordinate array.
    spectral_backend
        Backend used for spectral layout computation: ``"scipy"`` (default),
        ``"jax"``, ``"torch"``, or ``"mx"``.
    min_dist
        Effective minimum distance between embedded points.
    spread
        Effective scale of embedded points, paired with ``min_dist``.
    low_memory
        For some datasets the nearest neighbor computation can consume large
        memory; enables lower-memory NN search in ``umap-learn``.
    n_jobs
        Number of parallel jobs for CPU operations in ``umap-learn``.
    set_op_mix_ratio
        Interpolation parameter between fuzzy union (``1.0``) and fuzzy
        intersection (``0.0``) when combining local fuzzy simplicial sets.
    local_connectivity
        Number of nearest neighbors assumed locally connected.
    repulsion_strength
        Weighting applied to negative samples in low-dimensional optimization.
    negative_sample_rate
        Number of negative samples to draw per positive edge per epoch.
    transform_queue_size
        Trade-off between speed and accuracy for out-of-sample ``transform``.
    a
        More specific parameter controlling the embedding. Derived from
        ``min_dist`` and ``spread`` if ``None``.
    b
        More specific parameter controlling the embedding. Derived from
        ``min_dist`` and ``spread`` if ``None``.
    random_state
        Seed, ``numpy.random.RandomState`` instance, or ``None``.
    angular_rp_forest
        Whether to use an angular random projection forest for initialization.
    target_n_neighbors
        Number of nearest neighbors used to construct the target simplicial set
        for supervised UMAP.
    target_metric
        Metric used to measure distance for target array ``y`` in supervised UMAP.
    target_metric_kwds
        Keyword arguments passed to ``target_metric``.
    target_weight
        Weighting factor between data topology (``0.0``) and target topology (``1.0``).
    transform_seed
        Random seed used for the stochastic stages of ``transform``.
    transform_mode
        Embedding transform mode (``"embedding"`` or ``"graph"``).
    force_approximation_algorithm
        Whether to force approximate nearest-neighbor search even on small data.
    verbose
        Controls verbosity of logging and progress bars.
    tqdm_kwds
        Keyword arguments forwarded to ``tqdm``.
    unique
        Whether to collapse duplicate rows before embedding.
    densmap
        Not supported yet in ``umapjax`` (raises ``NotImplementedError`` if ``True``).
    dens_lambda
        Regularization weight for densMAP (accepted for API compatibility).
    dens_frac
        Epoch fraction for densMAP (accepted for API compatibility).
    dens_var_shift
        Variance shift constant for densMAP (accepted for API compatibility).
    output_dens
        Local radii output flag (accepted for API compatibility).
    disconnection_distance
        Disconnect graph edges at or above this distance threshold.
    precomputed_knn
        Tuple ``(knn_indices, knn_dists, knn_search_index)`` of precomputed k-NN.
    compatibility_layout
        If ``True``, uses legacy UMAP 0.5-style SGD optimization. When ``None``,
        inferred from ``optimizer``.
    optimizer
        Optimization strategy for layout refinement: ``"adam"`` (default when
        not in compatibility mode), ``"momentum"``, ``"sgd"``, or ``"compatibility"``.
    negative_selection_range
        Neighborhood range along a 1D random projection for hard-negative
        sampling when ``N > negative_selection_range``, or ``None``.
    negative_sample_scale
        Optional fixed scaling factor for negative forces; adapted automatically
        when ``None`` in modern mode.
    negative_sample_scale_adaptation_samples
        Number of vertices sampled when estimating adaptive negative scaling.
    recursive_coarsening_ratio
        Target reduction factor per coarsening level for ``init="recursive"``.
    nearest_neighbor_backend
        Nearest-neighbor backend: ``"auto"``, ``"pynndescent"``, or ``"rinnd"``
        via ``umap-learn``, or exact tiled accelerator search via ``"jax"``,
        ``"torch"``, or ``"mx"``.
    init_rescale
        Rescaling method applied to initialization coordinates (e.g., ``"isotropic"``).
    init_scale_factor
        Multiplicative scale factor applied during initialization rescaling.
    recursive_init_kwds
        Additional keyword options for recursive label-propagation initialization.
    batch_size
        Chunk size used in the layout optimization loop. If ``None``, selected
        automatically from problem size and backend.
    layout_backend
        Accelerator backend for layout optimization: ``"auto"`` (default; selects
        the first installed backend among ``"jax"``, ``"mx"``, and ``"torch"``),
        ``"jax"``, ``"mx"``, or ``"torch"``.
    device
        Optional device string (e.g., ``"cuda"``, ``"mps"``, ``"cpu"`` for PyTorch).
    """

    def __init__(
        self,
        n_neighbors: float = 15,
        n_components: int = 2,
        metric: str | Callable = "euclidean",
        metric_kwds: dict | None = None,
        output_metric: str | Callable = "euclidean",
        output_metric_kwds: dict | None = None,
        n_epochs: int | None = None,
        learning_rate: float = 1.0,
        init: Literal["auto", "recursive", "spectral", "tswspectral", "pca", "random"]
        | Float[np.ndarray, " n_samples n_components"] = "auto",
        spectral_backend: Literal["jax", "mx", "torch", "scipy"] = "scipy",
        min_dist: float = 0.1,
        spread: float = 1.0,
        low_memory: bool = True,
        n_jobs: int = -1,
        set_op_mix_ratio: float = 1.0,
        local_connectivity: float = 1.0,
        repulsion_strength: float = 1.0,
        negative_sample_rate: int = 5,
        transform_queue_size: float = 4.0,
        a: float | None = None,
        b: float | None = None,
        random_state: RandomState = None,
        angular_rp_forest: bool = False,
        target_n_neighbors: int = -1,
        target_metric: str | Callable = "categorical",
        target_metric_kwds: dict | None = None,
        target_weight: float = 0.5,
        transform_seed: int = 42,
        transform_mode: str = "embedding",
        force_approximation_algorithm: bool = False,
        verbose: bool = False,
        tqdm_kwds: dict | None = None,
        unique: bool = False,
        densmap: bool = False,
        dens_lambda: float = 2.0,
        dens_frac: float = 0.3,
        dens_var_shift: float = 0.1,
        output_dens: bool = False,
        disconnection_distance: float | None = None,
        precomputed_knn: tuple[ArrayLike | None, ArrayLike | None, ArrayLike | None] = (None, None, None),
        compatibility_layout: bool | None = None,
        optimizer: Literal["adam", "momentum", "sgd", "compatibility"] | None = None,
        negative_selection_range: int | None = 200_000,
        negative_sample_scale: float | None = None,
        negative_sample_scale_adaptation_samples: int = 128,
        recursive_coarsening_ratio: int = 4,
        nearest_neighbor_backend: Literal["auto", "pynndescent", "rinnd", "jax", "mx", "torch"] = "auto",
        init_rescale: str = "isotropic",
        init_scale_factor: float = 1.0,
        recursive_init_kwds: dict[str, Any] | None = None,
        batch_size: int | None = None,
        layout_backend: Literal["auto", "jax", "mx", "torch"] = "auto",
        device: str | None = None,
    ):
        if output_metric != "euclidean":
            raise NotImplementedError("Only euclidean output metric is implemented.")
        if densmap:
            raise NotImplementedError("Densmap is not implemented.")
        if layout_backend != "auto" and layout_backend not in _LAYOUT_BACKENDS:
            raise ValueError(f"Unknown layout_backend: {layout_backend!r}")
        if spectral_backend not in _SPECTRAL_BACKENDS:
            raise ValueError(f"Unknown spectral_backend: {spectral_backend!r}")
        if nearest_neighbor_backend not in _ALL_KNN_BACKENDS:
            raise ValueError(
                f"Unknown nearest_neighbor_backend: {nearest_neighbor_backend!r}. "
                f"Must be one of {sorted(_ALL_KNN_BACKENDS)}"
            )
        _resolve_compat_and_optimizer(compatibility_layout, optimizer)

        base_kwargs: dict[str, Any] = {
            "n_neighbors": n_neighbors,
            "n_components": n_components,
            "metric": metric,
            "metric_kwds": metric_kwds,
            "output_metric": output_metric,
            "output_metric_kwds": output_metric_kwds,
            "n_epochs": n_epochs,
            "learning_rate": learning_rate,
            "init": init,
            "min_dist": min_dist,
            "spread": spread,
            "low_memory": low_memory,
            "n_jobs": n_jobs,
            "set_op_mix_ratio": set_op_mix_ratio,
            "local_connectivity": local_connectivity,
            "repulsion_strength": repulsion_strength,
            "negative_sample_rate": negative_sample_rate,
            "transform_queue_size": transform_queue_size,
            "a": a,
            "b": b,
            "random_state": random_state,
            "angular_rp_forest": angular_rp_forest,
            "target_n_neighbors": target_n_neighbors,
            "target_metric": target_metric,
            "target_metric_kwds": target_metric_kwds,
            "target_weight": target_weight,
            "transform_seed": transform_seed,
            "transform_mode": transform_mode,
            "force_approximation_algorithm": force_approximation_algorithm,
            "verbose": verbose,
            "tqdm_kwds": tqdm_kwds,
            "unique": unique,
            "densmap": densmap,
            "dens_lambda": dens_lambda,
            "dens_frac": dens_frac,
            "dens_var_shift": dens_var_shift,
            "output_dens": output_dens,
            "disconnection_distance": disconnection_distance,
            "precomputed_knn": precomputed_knn,
        }

        if _HAS_UMAP_06:
            base_kwargs.update(
                compatibility_layout=compatibility_layout,
                optimizer="compatibility" if optimizer == "sgd" else optimizer,
                negative_selection_range=negative_selection_range,
                negative_sample_scale=negative_sample_scale,
                negative_sample_scale_adaptation_samples=negative_sample_scale_adaptation_samples,
                recursive_coarsening_ratio=recursive_coarsening_ratio,
                nearest_neighbor_backend=(
                    "auto" if nearest_neighbor_backend in _ACCEL_KNN_BACKENDS else nearest_neighbor_backend
                ),
                init_rescale=init_rescale,
                init_scale_factor=init_scale_factor,
                recursive_init_kwds=recursive_init_kwds,
            )
        elif isinstance(init, str) and init in ("auto", "recursive"):
            base_kwargs["init"] = "spectral"

        filtered_kwargs = {k: v for k, v in base_kwargs.items() if k in _UMAP_INIT_PARAMS}
        super().__init__(**filtered_kwargs)

        # Store public parameters verbatim for sklearn estimator parity
        self.init = init
        self.spectral_backend = spectral_backend
        self.layout_backend = layout_backend
        self.batch_size = batch_size
        self.device = device
        self.compatibility_layout = compatibility_layout
        self.optimizer = optimizer
        self.negative_selection_range = negative_selection_range
        self.negative_sample_scale = negative_sample_scale
        self.negative_sample_scale_adaptation_samples = negative_sample_scale_adaptation_samples
        self.recursive_coarsening_ratio = recursive_coarsening_ratio
        self.nearest_neighbor_backend = nearest_neighbor_backend
        self.init_rescale = init_rescale
        self.init_scale_factor = init_scale_factor
        self.recursive_init_kwds = recursive_init_kwds

    def fit(self, X: ArrayLike, y: ArrayLike | None = None, ensure_all_finite: bool | str = True, **kwargs):
        """Fit ``X`` into an embedded space.

        Parameters
        ----------
        X
            Input data array or sparse matrix of shape ``(n_samples, n_features)``.
        y
            Optional target values for supervised dimension reduction.
        ensure_all_finite
            Whether to enforce finite/non-NaN validation on ``X`` (forwarded
            to ``sklearn.utils.check_array``).
        **kwargs
            Additional keyword arguments passed through to ``umap.UMAP.fit``.

        Returns
        -------
        self
            Fitted ``UmapJax`` estimator instance.
        """
        saved_attrs = {
            "init": self.init,
            "optimizer": self.optimizer,
            "compatibility_layout": self.compatibility_layout,
            "nearest_neighbor_backend": self.nearest_neighbor_backend,
            "precomputed_knn": self.precomputed_knn,
        }

        compat, resolved_opt = _resolve_compat_and_optimizer(self.compatibility_layout, self.optimizer)
        self._umapjax_init_override = self.init
        self._umapjax_compat_override = compat
        self._umapjax_opt_override = resolved_opt
        self._accel_knn_backend_ = None

        wants_accel_knn = (
            self.nearest_neighbor_backend in _ACCEL_KNN_BACKENDS
            and self.metric != "precomputed"
            and self.precomputed_knn[0] is None
        )
        if wants_accel_knn and (sp.issparse(X) or self.unique):
            warnings.warn(
                f"nearest_neighbor_backend={self.nearest_neighbor_backend!r} does not support "
                "sparse matrices or unique=True; falling back to umap-learn k-NN.",
                UserWarning,
                stacklevel=2,
            )
        use_accel_knn = wants_accel_knn and not sp.issparse(X) and not self.unique

        try:
            if use_accel_knn:
                if not isinstance(self.metric, str):
                    raise ValueError(
                        f"nearest_neighbor_backend={self.nearest_neighbor_backend!r} requires a named string "
                        "metric ('euclidean', 'sqeuclidean', 'cosine', 'manhattan'), not a callable."
                    )
                X_dense = check_array(
                    X, dtype=np.float32, accept_sparse=False, order="C", ensure_all_finite=ensure_all_finite
                )
                eff_k = min(int(self.n_neighbors), max(1, X_dense.shape[0] - 1))
                if X_dense.shape[0] > 1:
                    knn_idx, knn_dists = knn_search(
                        X_dense,
                        n_neighbors=eff_k,
                        metric=self.metric,
                        backend=self.nearest_neighbor_backend,
                        device=self.device,
                    )
                    self.precomputed_knn = (knn_idx, knn_dists, None)
                    self._accel_knn_backend_ = self.nearest_neighbor_backend

            if _HAS_UMAP_06:
                self.compatibility_layout = compat
                self.optimizer = "compatibility" if resolved_opt == "sgd" else resolved_opt
                self.nearest_neighbor_backend = (
                    "auto" if self.nearest_neighbor_backend in _ACCEL_KNN_BACKENDS else self.nearest_neighbor_backend
                )
            else:
                if isinstance(self.init, str) and self.init in ("auto", "recursive"):
                    self.init = "spectral"

            with warnings.catch_warnings():
                if use_accel_knn:
                    warnings.filterwarnings(
                        "ignore",
                        message=r"precomputed_knn\[2\] \(knn_search_index\).*",
                        category=UserWarning,
                    )
                super().fit(X, y=y, ensure_all_finite=ensure_all_finite, **kwargs)
        finally:
            for attr, val in saved_attrs.items():
                setattr(self, attr, val)
            self._umapjax_init_override = None

        return self

    def _fit_embed_data(
        self,
        X: ArrayLike,
        n_epochs: int | None,
        init: str | np.ndarray,
        random_state: RandomState,
        **kwargs,
    ):
        """A method wrapper for simplicial_set_embedding that can be replaced by subclasses."""
        del kwargs
        effective_init = getattr(self, "_umapjax_init_override", None)
        if effective_init is None:
            effective_init = init
        elif isinstance(effective_init, np.ndarray):
            effective_init = init

        compat = getattr(self, "_umapjax_compat_override", None)
        resolved_opt = getattr(self, "_umapjax_opt_override", None)

        return simplicial_set_embedding(
            data=X,
            graph=self.graph_,
            n_components=self.n_components,
            initial_alpha=self._initial_alpha,
            a=self._a,
            b=self._b,
            gamma=self.repulsion_strength,
            negative_sample_rate=self.negative_sample_rate,
            n_epochs=n_epochs,
            init=effective_init,
            random_state=random_state,
            metric=self._input_distance_func,
            metric_kwds=self._metric_kwds,
            verbose=self.verbose,
            tqdm_kwds=self.tqdm_kwds,
            batch_size=self.batch_size,
            spectral_backend=self.spectral_backend,
            layout_backend=self.layout_backend,
            optimizer=resolved_opt if resolved_opt is not None else self.optimizer,
            compatibility_layout=compat if compat is not None else self.compatibility_layout,
            negative_selection_range=self.negative_selection_range,
            negative_sample_scale=self.negative_sample_scale,
            negative_sample_scale_adaptation_samples=self.negative_sample_scale_adaptation_samples,
            recursive_coarsening_ratio=self.recursive_coarsening_ratio,
            recursive_init_kwds=self.recursive_init_kwds,
            init_rescale=self.init_rescale,
            init_scale_factor=self.init_scale_factor,
            device=self.device,
        )

    def transform(self, X: ArrayLike, ensure_all_finite: bool | str = True) -> np.ndarray | sp.spmatrix:
        """Transform ``X`` into the existing fitted embedded space.

        Parameters
        ----------
        X
            New sample data of shape ``(n_query, n_features)`` to embed relative
            to the fitted training data.
        ensure_all_finite
            Whether to enforce finite/non-NaN validation on ``X``.

        Returns
        -------
        embedding
            Projected coordinates of shape ``(n_query, n_components)`` as
            ``float32``, or a sparse graph when ``transform_mode="graph"``.
        """
        required_attrs = ["graph_", "_raw_data"] if self.transform_mode == "graph" else ["embedding_", "_raw_data"]
        check_is_fitted(self, attributes=required_attrs)
        if self._raw_data.shape[0] == 1:
            raise ValueError("Transform unavailable when model was fit with only a single data sample.")

        accel_backend = getattr(self, "_accel_knn_backend_", None)

        if accel_backend is not None and self.metric != "precomputed" and not sp.issparse(self._raw_data):
            X_ref = np.asarray(self._raw_data, dtype=np.float32)
            X_q = check_array(
                X,
                dtype=np.float32,
                accept_sparse=False,
                order="C",
                ensure_all_finite=ensure_all_finite,
            )
            indices, dists = knn_search(
                X_ref,
                n_neighbors=self._n_neighbors,
                metric=self.metric,
                backend=accel_backend,
                query=X_q,
                device=self.device,
            )
            graph = build_bipartite_fuzzy_graph(
                indices,
                dists,
                n_train=X_ref.shape[0],
                n_neighbors=self._n_neighbors,
                local_connectivity=self.local_connectivity,
                disconnection_distance=self._disconnection_distance,
            )
        else:
            saved_mode = self.transform_mode
            saved_compat = self.compatibility_layout
            saved_opt = self.optimizer
            saved_nn = self.nearest_neighbor_backend
            try:
                self.transform_mode = "graph"
                if _HAS_UMAP_06:
                    compat, resolved_opt = _resolve_compat_and_optimizer(self.compatibility_layout, self.optimizer)
                    self.compatibility_layout = compat
                    self.optimizer = "compatibility" if resolved_opt == "sgd" else resolved_opt
                    if self.nearest_neighbor_backend in _ACCEL_KNN_BACKENDS:
                        self.nearest_neighbor_backend = "auto"
                graph = super().transform(X, ensure_all_finite=ensure_all_finite)
            finally:
                self.transform_mode = saved_mode
                self.compatibility_layout = saved_compat
                self.optimizer = saved_opt
                self.nearest_neighbor_backend = saved_nn

        if self.transform_mode == "graph":
            return graph
        if graph is self.graph_:
            return self.embedding_.copy()

        csr_graph = graph.tocsr()
        csr_graph.eliminate_zeros()
        embedding = init_graph_transform(csr_graph, self.embedding_)

        if self.n_epochs is None:
            n_epochs = 100 if graph.shape[0] <= 10000 else 30
        else:
            n_epochs = max(1, int(np.max(self.n_epochs) // 3.0))

        graph = graph.tocoo()
        if graph.nnz > 0:
            graph.data[graph.data < (graph.data.max() / float(n_epochs))] = 0.0
            graph.eliminate_zeros()

        if graph.nnz == 0:
            return embedding.astype(np.float32, copy=False)

        random_state = check_random_state(self.transform_seed)
        rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)

        _, resolved_opt = _resolve_compat_and_optimizer(self.compatibility_layout, self.optimizer)
        optimize_layout_fn = _get_layout_fn(self.layout_backend)

        return optimize_layout_fn(
            head_embedding=embedding.astype(np.float32, copy=False),
            tail_embedding=self.embedding_.astype(np.float32, copy=True),
            head=graph.row,
            tail=graph.col,
            weight=graph.data,
            n_epochs=n_epochs,
            a=self._a,
            b=self._b,
            rng_state=rng_state,
            gamma=self.repulsion_strength,
            initial_alpha=self._initial_alpha / 4.0,
            negative_sample_rate=self.negative_sample_rate,
            verbose=self.verbose,
            tqdm_kwds=self.tqdm_kwds,
            batch_size=self.batch_size,
            optimizer=resolved_opt,
            negative_selection_range=self.negative_selection_range,
            negative_sample_scale=self.negative_sample_scale,
            negative_sample_scale_adaptation_samples=0,
            self_embedding=False,
            move_other=False,
            good_initialization=True,
            device=self.device,
        )

    def inverse_transform(self, X: ArrayLike):
        """Not implemented."""
        raise NotImplementedError

    def update(self, X: ArrayLike):
        """Not implemented."""
        raise NotImplementedError

    def __add__(self, other):
        """Not implemented."""
        del other
        raise NotImplementedError

    def __sub__(self, other):
        """Not implemented."""
        del other
        raise NotImplementedError

    def __mul__(self, other):
        """Not implemented."""
        del other
        raise NotImplementedError
