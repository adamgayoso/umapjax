"""
Spectral embedding of the graph using MLX.

This code was adapted from umap-learn.
Copyright (c) 2017, Leland McInnes
Licensed under the BSD 3-Clause License.
https://github.com/lmcinnes/umap/blob/master/LICENSE.txt
"""

from __future__ import annotations

import mlx.core as mx
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import scipy.sparse.linalg
from jaxtyping import Float

from umapjax.spectral._common import (
    SPECTRAL_DENSE_THRESHOLD as _DEFAULT_THRESHOLD,
)
from umapjax.spectral._common import (
    RandomState,
    init_lobpcg_vectors,
    multi_component_layout,
    normalized_laplacian,
)

SPECTRAL_DENSE_THRESHOLD = _DEFAULT_THRESHOLD


def spectral_layout(
    data: Float[np.ndarray, " n_samples n_features"] | scipy.sparse.spmatrix | None,
    graph: scipy.sparse.spmatrix,
    dim: int,
    random_state: RandomState,
    metric: str = "euclidean",
    metric_kwds: dict | None = None,
    tol: float = 0.0,
    maxiter: int = 0,
    device: str | None = None,
) -> Float[np.ndarray, " n_samples dim"]:
    """Compute spectral layout with MLX (dense ``eigh``) and SciPy LOBPCG fallback for large graphs.

    Parameters
    ----------
    data
        The source data array or sparse matrix used for multi-component layout.
    graph
        The weighted adjacency matrix of the fuzzy graph as a sparse matrix.
    dim
        The dimension of the space into which to embed.
    random_state
        A seed, ``numpy.random.RandomState`` instance, or ``None``.
    metric
        Metric used for positioning disconnected components.
    metric_kwds
        Keyword arguments passed to ``metric``.
    tol
        Stopping tolerance for the LOBPCG eigensolver on large graphs.
    maxiter
        Maximum iterations for the LOBPCG eigensolver on large graphs.
    device
        Unused for MLX; accepted for backend API symmetry.

    Returns
    -------
    embedding
        Spectral embedding of shape ``(n_samples, dim)``.
    """
    del device
    n_components, labels = scipy.sparse.csgraph.connected_components(graph)
    if n_components > 1:
        return multi_component_layout(
            data,
            graph,
            n_components,
            labels,
            dim,
            random_state,
            single_component_fn=spectral_layout,
            metric=metric,
            metric_kwds=metric_kwds,
            tol=tol,
            maxiter=maxiter,
        )

    L = normalized_laplacian(graph, np.float32)
    k = dim + 1

    if graph.shape[0] < SPECTRAL_DENSE_THRESHOLD:
        L_dense = L.toarray() if scipy.sparse.issparse(L) else L
        eigenvalues, eigenvectors = mx.linalg.eigh(mx.array(L_dense, dtype=mx.float32), stream=mx.cpu)
        mx.eval(eigenvalues, eigenvectors)
        order = np.argsort(np.array(eigenvalues))[1:k]
        return np.array(eigenvectors, dtype=np.float32)[:, order]

    X = init_lobpcg_vectors(L.shape[0], k, random_state, np.float64)
    eigenvalues, eigenvectors = scipy.sparse.linalg.lobpcg(
        L.astype(np.float64),
        X,
        largest=False,
        tol=tol or 1e-4,
        maxiter=maxiter or 5 * graph.shape[0],
    )
    order = np.argsort(eigenvalues)[1:k]
    return np.asarray(eigenvectors[:, order], dtype=np.float32)
