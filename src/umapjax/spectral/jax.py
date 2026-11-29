"""
Spectral embedding of the graph using JAX.

This code was adapted from umap-learn.
Copyright (c) 2017, Leland McInnes
Licensed under the BSD 3-Clause License.
https://github.com/lmcinnes/umap/blob/master/LICENSE.txt
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
from jax.experimental.sparse import bcoo, linalg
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
    """Compute spectral layout with JAX.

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
        Unused for JAX; accepted for backend API symmetry.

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

    dtype = np.float64 if jax.config.jax_enable_x64 else np.float32
    L = normalized_laplacian(graph, dtype)
    k = dim + 1

    if graph.shape[0] < SPECTRAL_DENSE_THRESHOLD:
        L_dense = L.toarray() if scipy.sparse.issparse(L) else L
        eigenvalues, eigenvectors = jnp.linalg.eigh(jnp.asarray(L_dense))
        order = np.argsort(np.array(eigenvalues))[1:k]
        return np.array(jax.device_get(eigenvectors))[:, order]

    X = init_lobpcg_vectors(L.shape[0], k, random_state, dtype)
    L_sparse = bcoo.BCOO.from_scipy_sparse(L)
    eigenvalues, eigenvectors, _ = linalg.lobpcg_standard(
        lambda v: -1 * L_sparse @ v,
        jnp.asarray(X),
        tol=tol or 1e-4,
        m=maxiter or 5 * graph.shape[0],
    )
    eigenvalues *= -1
    order = np.argsort(np.array(jax.device_get(eigenvalues)))[1:k]
    return np.array(jax.device_get(eigenvectors))[:, order]
