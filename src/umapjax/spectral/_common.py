"""Shared helpers for spectral layout backends."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import scipy.sparse
import umap
from jaxtyping import Float
from sklearn.metrics import pairwise_distances

RandomState = int | np.random.Generator | np.random.RandomState | None

SPECTRAL_DENSE_THRESHOLD = 1_000


def normalized_laplacian(graph: scipy.sparse.spmatrix, dtype: np.dtype | type) -> scipy.sparse.spmatrix | np.ndarray:
    """Build the symmetric normalized Laplacian ``I - D^{-1/2} A D^{-1/2}``."""
    sqrt_deg = np.sqrt(np.asarray(graph.sum(axis=0)).squeeze())
    inv_sqrt_deg = np.where(sqrt_deg > 0.0, 1.0 / sqrt_deg, 0.0)
    eye = scipy.sparse.identity(graph.shape[0], dtype=dtype)
    inv_d = scipy.sparse.spdiags(inv_sqrt_deg, 0, graph.shape[0], graph.shape[0])
    laplacian = eye - inv_d * graph * inv_d
    if not scipy.sparse.issparse(laplacian):
        return np.asarray(laplacian, dtype=dtype)
    return laplacian


def init_lobpcg_vectors(n_samples: int, k: int, random_state: RandomState, dtype: np.dtype | type) -> np.ndarray:
    """Draw deterministic initial guess vectors for LOBPCG."""
    gen = (
        random_state
        if isinstance(random_state, (np.random.Generator, np.random.RandomState))
        else np.random.default_rng(seed=random_state)
    )
    return gen.normal(size=(n_samples, k)).astype(dtype)


def multi_component_layout(
    data: Float[np.ndarray, " n_samples n_features"] | scipy.sparse.spmatrix | None,
    graph: scipy.sparse.spmatrix,
    n_components: int,
    component_labels: np.ndarray,
    dim: int,
    random_state: RandomState,
    single_component_fn: Callable,
    metric: str = "euclidean",
    metric_kwds: dict | None = None,
    tol: float = 0.0,
    maxiter: int = 0,
    device: str | None = None,
) -> Float[np.ndarray, " n_samples dim"]:
    """Lay out a disconnected graph via umap-learn component centroids and per-component spectral embedding."""
    if metric_kwds is None:
        metric_kwds = {}
    result = np.empty((graph.shape[0], dim), dtype=np.float32)

    if n_components > 2 * dim:
        meta_embedding = umap.spectral.component_layout(
            data,
            n_components,
            component_labels,
            dim,
            random_state,
            metric=metric,
            metric_kwds=metric_kwds,
        )
    else:
        k = int(np.ceil(n_components / 2.0))
        base = np.hstack([np.eye(k), np.zeros((k, dim - k))])
        meta_embedding = np.vstack([base, -base])[:n_components]

    for label in range(n_components):
        mask = component_labels == label
        component_graph = graph.tocsr()[mask, :].tocsc()[:, mask].tocoo()

        distances = pairwise_distances([meta_embedding[label]], meta_embedding)
        data_range = distances[distances > 0.0].min() / 2.0

        if component_graph.shape[0] < 2 * dim or component_graph.shape[0] <= dim + 1:
            result[mask] = (
                random_state.uniform(
                    low=-data_range,
                    high=data_range,
                    size=(component_graph.shape[0], dim),
                )
                + meta_embedding[label]
            )
        else:
            component_embedding = single_component_fn(
                data=None,
                graph=component_graph,
                dim=dim,
                random_state=random_state,
                metric=metric,
                metric_kwds=metric_kwds,
                tol=tol,
                maxiter=maxiter,
                device=device,
            )
            max_abs = float(np.max(np.abs(component_embedding)))
            expansion = data_range / max_abs if max_abs > 0.0 else 1.0
            result[mask] = component_embedding * expansion + meta_embedding[label]

    return result
