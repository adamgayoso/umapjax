"""Tiled exact k-NN search using MLX."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

from umapjax.knn._common import normalize_knn_metric, validate_knn_inputs


def knn_search(
    X: np.ndarray,
    n_neighbors: int,
    metric: str = "euclidean",
    query: np.ndarray | None = None,
    chunk_size: int = 2048,
    device: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact ``n_neighbors`` nearest neighbors in ``X`` using MLX.

    Parameters
    ----------
    X
        Reference data matrix of shape ``(n_samples, n_features)``.
    n_neighbors
        Number of nearest neighbors to retrieve.
    metric
        Distance metric (``"euclidean"``, ``"l2"``, ``"sqeuclidean"``,
        ``"cosine"``, ``"manhattan"``, ``"l1"``, or ``"cityblock"``).
    query
        Optional query matrix of shape ``(n_query, n_features)``; defaults to ``X``.
    chunk_size
        Query chunk size used to limit intermediate memory allocation.
    device
        Unused for MLX; accepted for backend API symmetry.

    Returns
    -------
    indices
        Int32 nearest-neighbor indices of shape ``(n_query, n_neighbors)``.
    distances
        Float32 nearest-neighbor distances of shape ``(n_query, n_neighbors)``.
    """
    del device
    canonical = normalize_knn_metric(metric, "MLX")
    X_arr, Q_arr, self_search, k = validate_knn_inputs(X, n_neighbors, query)
    n_ref = X_arr.shape[0]
    n_query = Q_arr.shape[0]

    X_mx = mx.array(X_arr, dtype=mx.float32)
    Q_mx = X_mx if self_search else mx.array(Q_arr, dtype=mx.float32)

    if canonical in ("euclidean", "sqeuclidean"):
        x_norm2 = mx.sum(X_mx * X_mx, axis=1)
        x_zero = None
    elif canonical == "cosine":
        x_norms = mx.sqrt(mx.sum(X_mx * X_mx, axis=1, keepdims=True))
        X_mx = mx.where(x_norms > 0.0, X_mx / mx.maximum(x_norms, 1e-8), 0.0)
        x_zero = x_norms.reshape((-1,)) == 0.0
    else:
        x_zero = None

    indices_out = np.empty((n_query, k), dtype=np.int32)
    dists_out = np.empty((n_query, k), dtype=np.float32)

    for start in range(0, n_query, chunk_size):
        end = min(start + chunk_size, n_query)
        q_chunk = Q_mx[start:end]
        cur_q = end - start

        if canonical in ("euclidean", "sqeuclidean"):
            q_norm2 = mx.sum(q_chunk * q_chunk, axis=1)
            dmat = mx.maximum(q_norm2[:, None] + x_norm2[None, :] - 2.0 * (q_chunk @ X_mx.T), 0.0)
        elif canonical == "cosine":
            q_norms = mx.sqrt(mx.sum(q_chunk * q_chunk, axis=1, keepdims=True))
            q_normed = mx.where(q_norms > 0.0, q_chunk / mx.maximum(q_norms, 1e-8), 0.0)
            dmat = mx.clip(1.0 - (q_normed @ X_mx.T), 0.0, 2.0)
            both_zero = (q_norms.reshape((-1,)) == 0.0)[:, None] & x_zero[None, :]
            dmat = mx.where(both_zero, 0.0, dmat)
        else:
            l1_q_step = min(cur_q, 256)
            l1_x_step = 2048
            best_vals_np = np.empty((cur_q, k), dtype=np.float32)
            best_inds_np = np.empty((cur_q, k), dtype=np.int32)
            for qs in range(0, cur_q, l1_q_step):
                qe = min(qs + l1_q_step, cur_q)
                qb = q_chunk[qs:qe]
                row_vals = mx.full((qe - qs, k), 1e30, dtype=mx.float32)
                row_inds = mx.zeros((qe - qs, k), dtype=mx.int32)
                for xs in range(0, n_ref, l1_x_step):
                    xe = min(xs + l1_x_step, n_ref)
                    xb = X_mx[xs:xe]
                    sub_d = mx.sum(mx.abs(qb[:, None, :] - xb[None, :, :]), axis=-1)
                    if self_search:
                        g_rows = mx.arange(start + qs, start + qe)[:, None]
                        g_cols = mx.arange(xs, xe)[None, :]
                        sub_d = mx.where(g_rows == g_cols, -1.0, sub_d)
                    sub_k = min(k, xe - xs)
                    sub_pos = mx.argpartition(sub_d, kth=sub_k - 1, axis=1)[:, :sub_k]
                    sub_v = mx.take_along_axis(sub_d, sub_pos, axis=1)
                    cand_v = mx.concatenate([row_vals, sub_v], axis=1)
                    cand_i = mx.concatenate([row_inds, sub_pos.astype(mx.int32) + xs], axis=1)
                    pos = mx.argpartition(cand_v, kth=k - 1, axis=1)[:, :k]
                    row_vals = mx.take_along_axis(cand_v, pos, axis=1)
                    row_inds = mx.take_along_axis(cand_i, pos, axis=1)
                row_vals = mx.maximum(row_vals, 0.0)
                order = mx.argsort(row_vals, axis=1)
                row_vals = mx.take_along_axis(row_vals, order, axis=1)
                row_inds = mx.take_along_axis(row_inds, order, axis=1)
                mx.eval(row_vals, row_inds)
                best_vals_np[qs:qe] = np.array(row_vals, dtype=np.float32)
                best_inds_np[qs:qe] = np.array(row_inds, dtype=np.int32)

            indices_out[start:end] = best_inds_np
            dists_out[start:end] = best_vals_np
            continue

        if self_search:
            g_rows = mx.arange(start, end)[:, None]
            g_cols = mx.arange(0, n_ref)[None, :]
            dmat = mx.where(g_rows == g_cols, -1.0, dmat)

        if k < n_ref:
            part = mx.argpartition(dmat, kth=k - 1, axis=1)[:, :k]
        else:
            part = mx.broadcast_to(mx.arange(n_ref, dtype=mx.int32)[None, :], (cur_q, n_ref))
        vals = mx.take_along_axis(dmat, part, axis=1)
        vals = mx.maximum(vals, 0.0)
        order = mx.argsort(vals, axis=1)
        top_idx = mx.take_along_axis(part, order, axis=1)
        vals = mx.take_along_axis(vals, order, axis=1)

        if canonical == "euclidean":
            vals = mx.sqrt(vals)

        mx.eval(top_idx, vals)
        indices_out[start:end] = np.array(top_idx, dtype=np.int32)
        dists_out[start:end] = np.array(vals, dtype=np.float32)

    return indices_out, dists_out
