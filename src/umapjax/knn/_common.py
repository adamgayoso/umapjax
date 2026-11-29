"""Shared validation and metric helpers for accelerator exact k-NN backends."""

from __future__ import annotations

import numpy as np

SUPPORTED_KNN_METRICS = frozenset({"euclidean", "l2", "sqeuclidean", "cosine", "manhattan", "l1", "taxicab"})


def normalize_knn_metric(metric: str, backend_name: str) -> str:
    """Normalize supported k-NN metric aliases or raise ``NotImplementedError``."""
    if not isinstance(metric, str) or metric not in SUPPORTED_KNN_METRICS:
        raise NotImplementedError(
            f"{backend_name} k-NN backend does not support metric={metric!r}; "
            f"supported metrics are {sorted(SUPPORTED_KNN_METRICS)}"
        )
    if metric in ("euclidean", "l2"):
        return "euclidean"
    if metric in ("manhattan", "l1", "taxicab"):
        return "manhattan"
    return metric


def validate_knn_inputs(
    X: np.ndarray,
    n_neighbors: int,
    query: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray, bool, int]:
    """Validate and cast k-NN inputs to float32 2D arrays."""
    X_arr = np.asarray(X, dtype=np.float32)
    self_search = query is None
    Q_arr = X_arr if self_search else np.asarray(query, dtype=np.float32)

    if X_arr.ndim != 2 or Q_arr.ndim != 2:
        raise ValueError("X and query must be 2D dense arrays")
    n_ref = X_arr.shape[0]
    k = int(n_neighbors)
    if k < 1 or k > n_ref:
        raise ValueError(f"n_neighbors={k} must be in [1, {n_ref}]")
    return X_arr, Q_arr, self_search, k
