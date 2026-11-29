"""Tiled exact k-NN search using JAX."""

from __future__ import annotations

import jax
import jax.numpy as jnp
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
    """Compute exact ``n_neighbors`` nearest neighbors in ``X`` using JAX.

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
        Unused for JAX; accepted for backend API symmetry.

    Returns
    -------
    indices
        Int32 nearest-neighbor indices of shape ``(n_query, n_neighbors)``.
    distances
        Float32 nearest-neighbor distances of shape ``(n_query, n_neighbors)``.
    """
    del device
    canonical = normalize_knn_metric(metric, "JAX")
    X_arr, Q_arr, self_search, k = validate_knn_inputs(X, n_neighbors, query)
    n_ref = X_arr.shape[0]
    n_query = Q_arr.shape[0]

    X_jnp = jnp.asarray(X_arr)
    Q_jnp = X_jnp if self_search else jnp.asarray(Q_arr)

    if canonical in ("euclidean", "sqeuclidean"):
        x_norm2 = jnp.sum(X_jnp * X_jnp, axis=1)
        x_zero = None
    elif canonical == "cosine":
        x_norms = jnp.linalg.norm(X_jnp, axis=1, keepdims=True)
        X_jnp = jnp.where(x_norms > 0.0, X_jnp / jnp.maximum(x_norms, 1e-8), 0.0)
        x_zero = x_norms.ravel() == 0.0
    else:
        x_zero = None

    indices_out = np.empty((n_query, k), dtype=np.int32)
    dists_out = np.empty((n_query, k), dtype=np.float32)

    @jax.jit
    def _dmat_euclid(q_chunk, q_norm2):
        return jnp.maximum(q_norm2[:, None] + x_norm2[None, :] - 2.0 * (q_chunk @ X_jnp.T), 0.0)

    @jax.jit
    def _dmat_cosine(q_chunk):
        q_norms = jnp.linalg.norm(q_chunk, axis=1, keepdims=True)
        q_normed = jnp.where(q_norms > 0.0, q_chunk / jnp.maximum(q_norms, 1e-8), 0.0)
        d = jnp.clip(1.0 - (q_normed @ X_jnp.T), 0.0, 2.0)
        both_zero = (q_norms.ravel() == 0.0)[:, None] & x_zero[None, :]
        return jnp.where(both_zero, 0.0, d)

    pad_to_chunk = n_query > chunk_size

    for start in range(0, n_query, chunk_size):
        end = min(start + chunk_size, n_query)
        cur_q = end - start
        q_chunk = Q_jnp[start:end]

        if canonical in ("euclidean", "sqeuclidean", "cosine"):
            # Pad final partial chunk when multi-chunk so XLA compiles once
            if pad_to_chunk and cur_q < chunk_size:
                pad_rows = jnp.zeros((chunk_size - cur_q, q_chunk.shape[1]), dtype=q_chunk.dtype)
                q_eval = jnp.concatenate([q_chunk, pad_rows], axis=0)
            else:
                q_eval = q_chunk

            if canonical in ("euclidean", "sqeuclidean"):
                q_norm2 = jnp.sum(q_eval * q_eval, axis=1)
                dmat = _dmat_euclid(q_eval, q_norm2)
            else:
                dmat = _dmat_cosine(q_eval)

            if cur_q < dmat.shape[0]:
                dmat = dmat[:cur_q]

            if self_search:
                row_ids = jnp.arange(cur_q)
                col_ids = jnp.arange(start, end)
                dmat = dmat.at[row_ids, col_ids].set(-1.0)

            neg_vals, top_idx = jax.lax.top_k(-dmat, k)
            vals = jnp.maximum(-neg_vals, 0.0)
            order = jnp.argsort(vals, axis=1)
            top_idx = jnp.take_along_axis(top_idx, order, axis=1)
            vals = jnp.take_along_axis(vals, order, axis=1)
            if canonical == "euclidean":
                vals = jnp.sqrt(vals)

            indices_out[start:end] = np.array(jax.device_get(top_idx), dtype=np.int32)
            dists_out[start:end] = np.array(jax.device_get(vals), dtype=np.float32)
            continue

        # Sub-chunk along reference axis to bound peak memory for L1
        l1_q_step = min(cur_q, 256)
        l1_x_step = 2048
        best_vals = jnp.full((cur_q, k), jnp.inf, dtype=jnp.float32)
        best_inds = jnp.zeros((cur_q, k), dtype=jnp.int32)
        for qs in range(0, cur_q, l1_q_step):
            qe = min(qs + l1_q_step, cur_q)
            qb = q_chunk[qs:qe]
            row_vals = jnp.full((qe - qs, k), jnp.inf, dtype=jnp.float32)
            row_inds = jnp.zeros((qe - qs, k), dtype=jnp.int32)
            for xs in range(0, n_ref, l1_x_step):
                xe = min(xs + l1_x_step, n_ref)
                xb = X_jnp[xs:xe]
                sub_d = jnp.sum(jnp.abs(qb[:, None, :] - xb[None, :, :]), axis=-1)
                if self_search:
                    g_rows = jnp.arange(start + qs, start + qe)[:, None]
                    g_cols = jnp.arange(xs, xe)[None, :]
                    sub_d = jnp.where(g_rows == g_cols, -1.0, sub_d)
                sub_k = min(k, xe - xs)
                neg_v, sub_i = jax.lax.top_k(-sub_d, sub_k)
                cand_v = jnp.concatenate([row_vals, -neg_v], axis=1)
                cand_i = jnp.concatenate([row_inds, sub_i + xs], axis=1)
                merged_neg, pos = jax.lax.top_k(-cand_v, k)
                row_vals = -merged_neg
                row_inds = jnp.take_along_axis(cand_i, pos, axis=1)
            best_vals = best_vals.at[qs:qe].set(row_vals)
            best_inds = best_inds.at[qs:qe].set(row_inds)

        best_vals = jnp.maximum(best_vals, 0.0)
        order = jnp.argsort(best_vals, axis=1)
        indices_out[start:end] = np.array(jax.device_get(jnp.take_along_axis(best_inds, order, axis=1)))
        dists_out[start:end] = np.array(jax.device_get(jnp.take_along_axis(best_vals, order, axis=1)))

    return indices_out, dists_out
