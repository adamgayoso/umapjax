"""Accelerator k-NN search and fuzzy simplicial set construction."""

from __future__ import annotations

from importlib import import_module
from typing import Literal

import numpy as np

from ._fuzzy import (
    build_bipartite_fuzzy_graph,
    fuzzy_simplicial_set_from_knn,
    smooth_knn_dist,
)

_KNN_BACKENDS = {
    "jax": ("umapjax.knn.jax", "knn_search", "jax"),
    "mx": ("umapjax.knn.mlx", "knn_search", "mlx"),
    "torch": ("umapjax.knn.torch", "knn_search", "torch"),
}


def get_knn_fn(backend: Literal["jax", "mx", "torch"]):
    """Lazily import ``knn_search`` for the specified accelerator backend.

    Parameters
    ----------
    backend
        Accelerator backend identifier: ``"jax"``, ``"mx"``, or ``"torch"``.

    Returns
    -------
    knn_fn
        Backend-specific ``knn_search`` callable.
    """
    if backend not in _KNN_BACKENDS:
        raise ValueError(f"Unknown k-NN backend: {backend!r}")
    module_path, func_name, extra = _KNN_BACKENDS[backend]
    try:
        module = import_module(module_path)
        return getattr(module, func_name)
    except ImportError as e:
        raise ImportError(
            f"{backend} k-NN backend requires installation. Install with: pip install 'umapjax[{extra}]'"
        ) from e


def knn_search(
    X: np.ndarray,
    n_neighbors: int,
    metric: str = "euclidean",
    backend: Literal["jax", "mx", "torch"] = "jax",
    query: np.ndarray | None = None,
    chunk_size: int = 2048,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Dispatch exact k-NN search to the requested accelerator backend.

    Parameters
    ----------
    X
        Reference data matrix of shape ``(n_samples, n_features)``.
    n_neighbors
        Number of nearest neighbors to retrieve for each query point.
    metric
        Distance metric (``"euclidean"``, ``"l2"``, ``"sqeuclidean"``,
        ``"cosine"``, ``"manhattan"``, ``"l1"``, or ``"cityblock"``).
    backend
        Accelerator backend identifier: ``"jax"``, ``"mx"``, or ``"torch"``.
    query
        Optional query matrix of shape ``(n_query, n_features)``. When
        ``None``, performs self-search over ``X``.
    chunk_size
        Query chunk size used to bound peak pairwise distance memory.
    device
        Target compute device override (primarily used by ``"torch"``).

    Returns
    -------
    indices
        Integer nearest-neighbor index array of shape ``(n_query, n_neighbors)``.
    distances
        Float32 nearest-neighbor distance array of shape ``(n_query, n_neighbors)``.
    """
    fn = get_knn_fn(backend)
    return fn(
        X=X,
        n_neighbors=n_neighbors,
        metric=metric,
        query=query,
        chunk_size=chunk_size,
        device=device,
    )


__all__ = [
    "build_bipartite_fuzzy_graph",
    "fuzzy_simplicial_set_from_knn",
    "get_knn_fn",
    "knn_search",
    "smooth_knn_dist",
]
