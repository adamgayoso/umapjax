"""Tiled exact k-NN search using PyTorch."""

from __future__ import annotations

import numpy as np
import torch

from umapjax.knn._common import normalize_knn_metric, validate_knn_inputs
from umapjax.layouts.torch import _resolve_device


def knn_search(
    X: np.ndarray,
    n_neighbors: int,
    metric: str = "euclidean",
    query: np.ndarray | None = None,
    chunk_size: int = 2048,
    device: str | torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute exact ``n_neighbors`` nearest neighbors in ``X`` using PyTorch.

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
        Target PyTorch device (e.g., ``"cuda"``, ``"mps"``, ``"cpu"``).

    Returns
    -------
    indices
        Int32 nearest-neighbor indices of shape ``(n_query, n_neighbors)``.
    distances
        Float32 nearest-neighbor distances of shape ``(n_query, n_neighbors)``.
    """
    canonical = normalize_knn_metric(metric, "PyTorch")
    X_arr, Q_arr, self_search, k = validate_knn_inputs(X, n_neighbors, query)
    n_ref = X_arr.shape[0]
    n_query = Q_arr.shape[0]
    resolved_device = _resolve_device(device)

    with torch.no_grad():
        X_t = torch.tensor(X_arr, dtype=torch.float32, device=resolved_device)
        Q_t = X_t if self_search else torch.tensor(Q_arr, dtype=torch.float32, device=resolved_device)

        if canonical in ("euclidean", "sqeuclidean"):
            x_norm2 = torch.sum(X_t * X_t, dim=1)
            x_zero = None
        elif canonical == "cosine":
            x_norms = torch.linalg.norm(X_t, dim=1, keepdim=True)
            X_t = torch.where(x_norms > 0.0, X_t / torch.clamp(x_norms, min=1e-8), 0.0)
            x_zero = x_norms.squeeze(-1) == 0.0
        else:
            x_zero = None

        indices_out = np.empty((n_query, k), dtype=np.int32)
        dists_out = np.empty((n_query, k), dtype=np.float32)

        for start in range(0, n_query, chunk_size):
            end = min(start + chunk_size, n_query)
            q_chunk = Q_t[start:end]
            cur_q = end - start

            if canonical in ("euclidean", "sqeuclidean"):
                q_norm2 = torch.sum(q_chunk * q_chunk, dim=1)
                dmat = torch.clamp(q_norm2[:, None] + x_norm2[None, :] - 2.0 * (q_chunk @ X_t.T), min=0.0)
            elif canonical == "cosine":
                q_norms = torch.linalg.norm(q_chunk, dim=1, keepdim=True)
                q_normed = torch.where(q_norms > 0.0, q_chunk / torch.clamp(q_norms, min=1e-8), 0.0)
                dmat = torch.clamp(1.0 - (q_normed @ X_t.T), 0.0, 2.0)
                both_zero = (q_norms.squeeze(-1) == 0.0)[:, None] & x_zero[None, :]
                dmat = torch.where(both_zero, 0.0, dmat)
            else:
                l1_q_step = min(cur_q, 256)
                l1_x_step = 2048
                best_vals = torch.full((cur_q, k), float("inf"), dtype=torch.float32, device=resolved_device)
                best_inds = torch.zeros((cur_q, k), dtype=torch.long, device=resolved_device)
                for qs in range(0, cur_q, l1_q_step):
                    qe = min(qs + l1_q_step, cur_q)
                    qb = q_chunk[qs:qe]
                    row_vals = torch.full((qe - qs, k), float("inf"), dtype=torch.float32, device=resolved_device)
                    row_inds = torch.zeros((qe - qs, k), dtype=torch.long, device=resolved_device)
                    for xs in range(0, n_ref, l1_x_step):
                        xe = min(xs + l1_x_step, n_ref)
                        xb = X_t[xs:xe]
                        sub_d = torch.sum(torch.abs(qb[:, None, :] - xb[None, :, :]), dim=-1)
                        if self_search:
                            g_rows = torch.arange(start + qs, start + qe, device=resolved_device)[:, None]
                            g_cols = torch.arange(xs, xe, device=resolved_device)[None, :]
                            sub_d = torch.where(g_rows == g_cols, -1.0, sub_d)
                        sub_k = min(k, xe - xs)
                        sub_v, sub_i = torch.topk(sub_d, sub_k, dim=1, largest=False, sorted=True)
                        cand_v = torch.cat([row_vals, sub_v], dim=1)
                        cand_i = torch.cat([row_inds, sub_i + xs], dim=1)
                        row_vals, pos = torch.topk(cand_v, k, dim=1, largest=False, sorted=True)
                        row_inds = torch.gather(cand_i, 1, pos)
                    best_vals[qs:qe] = row_vals
                    best_inds[qs:qe] = row_inds

                best_vals = torch.clamp(best_vals, min=0.0)
                indices_out[start:end] = best_inds.cpu().numpy().astype(np.int32)
                dists_out[start:end] = best_vals.cpu().numpy().astype(np.float32)
                continue

            if self_search:
                row_ids = torch.arange(cur_q, device=resolved_device)
                col_ids = torch.arange(start, end, device=resolved_device)
                dmat[row_ids, col_ids] = -1.0

            vals, top_idx = torch.topk(dmat, k, dim=1, largest=False, sorted=True)
            vals = torch.clamp(vals, min=0.0)
            if canonical == "euclidean":
                vals = torch.sqrt(vals)

            indices_out[start:end] = top_idx.cpu().numpy().astype(np.int32)
            dists_out[start:end] = vals.cpu().numpy().astype(np.float32)

    return indices_out, dists_out
