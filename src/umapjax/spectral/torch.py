"""
Spectral embedding of the graph using PyTorch.

This code was adapted from umap-learn.
Copyright (c) 2017, Leland McInnes
Licensed under the BSD 3-Clause License.
https://github.com/lmcinnes/umap/blob/master/LICENSE.txt
"""

from __future__ import annotations

import numpy as np
import scipy.sparse
import scipy.sparse.csgraph
import torch
from jaxtyping import Float

from umapjax.layouts.torch import TORCH_DEVICE as _DEFAULT_TORCH_DEVICE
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
TORCH_DEVICE = _DEFAULT_TORCH_DEVICE


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return TORCH_DEVICE
    return torch.device(device)


def spectral_layout(
    data: Float[np.ndarray, " n_samples n_features"] | scipy.sparse.spmatrix | None,
    graph: scipy.sparse.spmatrix,
    dim: int,
    random_state: RandomState,
    metric: str = "euclidean",
    metric_kwds: dict | None = None,
    tol: float = 0.0,
    maxiter: int = 0,
    device: str | torch.device | None = None,
) -> Float[np.ndarray, " n_samples dim"]:
    """Compute spectral layout with PyTorch.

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
        Target PyTorch device (e.g., ``"cuda"``, ``"mps"``, ``"cpu"``).

    Returns
    -------
    embedding
        Spectral embedding of shape ``(n_samples, dim)``.
    """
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
            device=device,
        )

    L = normalized_laplacian(graph, np.float32)
    k = dim + 1
    resolved_device = _resolve_device(device)
    # PyTorch MPS lacks sparse COO LOBPCG and some symmetric eigensolvers
    compute_device = torch.device("cpu") if resolved_device.type == "mps" else resolved_device

    if graph.shape[0] < SPECTRAL_DENSE_THRESHOLD:
        L_dense = L.toarray() if scipy.sparse.issparse(L) else L
        L_torch = torch.from_numpy(L_dense).to(compute_device)
        eigenvalues, eigenvectors = torch.linalg.eigh(L_torch)
        order = torch.argsort(eigenvalues)[1:k]
        return eigenvectors[:, order].cpu().numpy()

    X = init_lobpcg_vectors(L.shape[0], k, random_state, np.float32)
    L_coo = L.tocoo() if scipy.sparse.issparse(L) else scipy.sparse.coo_matrix(L)
    indices = torch.tensor(np.vstack([L_coo.row, L_coo.col]), dtype=torch.long, device=compute_device)
    values = torch.tensor(L_coo.data, dtype=torch.float32, device=compute_device)
    L_sparse = torch.sparse_coo_tensor(indices, values, L_coo.shape, device=compute_device).coalesce()

    eigenvalues, eigenvectors = torch.lobpcg(
        L_sparse,
        k=k,
        X=torch.from_numpy(X).to(compute_device),
        largest=False,
        tol=tol or 1e-4,
        niter=maxiter or 5 * graph.shape[0],
    )
    order = torch.argsort(eigenvalues)[1:k]
    return eigenvectors[:, order].cpu().numpy()
