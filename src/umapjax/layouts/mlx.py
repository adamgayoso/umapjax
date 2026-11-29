"""
Umap implementation using MLX, optimization algorithms.

This code was adapted from umap-learn.
Copyright (c) 2017, Leland McInnes
Licensed under the BSD 3-Clause License.
https://github.com/lmcinnes/umap/blob/master/LICENSE.txt
"""

from __future__ import annotations

import functools
from typing import Literal

import mlx.core as mx
import numpy as np
from tqdm.auto import tqdm

from umapjax.layouts._common import (
    ADAM_BETA1,
    ADAM_BETA2,
    ADAM_EPSILON,
    compute_negative_selection_params,
    compute_node_out_weight,
    compute_node_weight_sum,
    create_alpha_schedule,
    create_momentum_schedule,
    extract_seed,
    normalize_tqdm_kwds,
    prepare_edges,
    resolve_move_other,
    resolve_optimizer,
    resolve_self_embedding,
    sample_negative_force_ratio,
    update_adaptive_negative_scale,
)


def _compute_attr_forces(
    head_embedding: mx.array,
    tail_embedding: mx.array,
    head_indices: mx.array,
    tail_indices: mx.array,
    edge_weights: mx.array,
    a: float,
    b: float,
    move_other: bool,
) -> tuple[mx.array, mx.array]:
    """Compute weighted attractive forces for an edge chunk (mx.compile compatible)."""
    a_mx = mx.array(a, dtype=mx.float32)
    b_mx = mx.array(b, dtype=mx.float32)
    diff = head_embedding[head_indices] - tail_embedding[tail_indices]
    d2 = mx.sum(diff * diff, axis=-1, keepdims=True)
    d2_nz = mx.where(d2 > 0.0, d2, 1.0)
    attr_coeff = mx.where(
        d2 > 0.0,
        (-2.0 * a_mx * b_mx * mx.power(d2_nz, b_mx - 1.0)) / (a_mx * mx.power(d2_nz, b_mx) + 1.0),
        0.0,
    )
    f_head = (attr_coeff * diff) * edge_weights[:, None]
    f_tail = -f_head if move_other else mx.zeros_like(f_head)
    return f_head, f_tail


def _compute_vertex_repulsion(
    head_embedding: mx.array,
    tail_embedding: mx.array,
    vertex_ids: mx.array,
    rep_weights: mx.array,
    j_s: mx.array,
    neg_scale: mx.array,
    a: float,
    b: float,
    gamma: float,
    include_self_check: bool,
) -> mx.array:
    """Compute smooth-clipped repulsive forces for a chunk of vertices (mx.compile compatible)."""
    a_mx = mx.array(a, dtype=mx.float32)
    b_mx = mx.array(b, dtype=mx.float32)
    gamma_mx = mx.array(gamma, dtype=mx.float32)

    current = head_embedding[vertex_ids]
    neg = tail_embedding[j_s]
    diff_rep = current[:, None, :] - neg
    d2_rep = mx.sum(diff_rep * diff_rep, axis=-1)
    d2_rep_nz = mx.where(d2_rep > 0.0, d2_rep, 1.0)
    rep_coeff = (neg_scale * 2.0 * gamma_mx * b_mx) / ((0.001 + d2_rep_nz) * (a_mx * mx.power(d2_rep_nz, b_mx) + 1.0))
    rep_coeff = mx.where(d2_rep > 0.0, rep_coeff, 0.0)
    if include_self_check:
        rep_coeff = mx.where(j_s == vertex_ids[:, None], 0.0, rep_coeff)

    gamma_safe = max(float(gamma), 1e-8)
    grad_norm = mx.abs(rep_coeff) * mx.sqrt(d2_rep_nz)
    norm_safe = mx.where(grad_norm > 0.0, grad_norm, 1.0)
    clip_scale = mx.where(
        grad_norm > 0.0,
        (min(gamma_safe, 16.0) * mx.tanh(grad_norm / gamma_safe)) / norm_safe,
        1.0,
    )
    grad_rep = (rep_coeff * clip_scale)[:, :, None] * diff_rep
    return mx.sum(grad_rep, axis=1) * rep_weights[:, None]


@mx.compile
def _adam_step(
    head_emb: mx.array,
    forces: mx.array,
    m: mx.array,
    v: mx.array,
    alpha_t: mx.array,
    bc1: mx.array,
    bc2: mx.array,
) -> tuple[mx.array, mx.array, mx.array]:
    """Fused compiled Adam optimizer step."""
    active = forces != 0.0
    m_new = mx.where(active, ADAM_BETA1 * m + (1.0 - ADAM_BETA1) * forces, m)
    v_new = mx.where(active, ADAM_BETA2 * v + (1.0 - ADAM_BETA2) * (forces * forces), v)
    m_hat = m_new / bc1
    v_hat = v_new / bc2
    step = mx.where(active, alpha_t * m_hat / (mx.sqrt(v_hat) + ADAM_EPSILON), 0.0)
    return head_emb + step, m_new, v_new


@mx.compile
def _momentum_step(
    head_emb: mx.array,
    forces: mx.array,
    velocity: mx.array,
    node_weight_sum: mx.array,
    alpha_t: mx.array,
    mu_t: mx.array,
) -> tuple[mx.array, mx.array]:
    """Fused compiled Momentum optimizer step."""
    vel_new = mu_t * velocity + alpha_t * (forces / node_weight_sum)
    return head_emb + vel_new, vel_new


def _compute_chunk_forces(
    head_embedding: mx.array,
    tail_embedding: mx.array,
    head_indices: mx.array,
    tail_indices: mx.array,
    edge_weights: mx.array,
    j_s: mx.array,
    neg_scale: mx.array,
    a: float,
    b: float,
    gamma: float,
    move_other: bool,
    include_self_check: bool,
    use_negatives: bool,
) -> tuple[mx.array, mx.array]:
    """Compute weighted attractive and repulsive forces for a chunk of edges (SGD)."""
    a_mx = mx.array(a, dtype=mx.float32)
    b_mx = mx.array(b, dtype=mx.float32)
    gamma_mx = mx.array(gamma, dtype=mx.float32)

    current = head_embedding[head_indices]
    other = tail_embedding[tail_indices]
    diff_attr = current - other
    d2 = mx.sum(diff_attr * diff_attr, axis=-1, keepdims=True)
    d2_nz = mx.where(d2 > 0.0, d2, 1.0)
    attr_coeff = mx.where(
        d2 > 0.0,
        (-2.0 * a_mx * b_mx * mx.power(d2_nz, b_mx - 1.0)) / (a_mx * mx.power(d2_nz, b_mx) + 1.0),
        0.0,
    )
    grad_attr = mx.clip(attr_coeff * diff_attr, -4.0, 4.0)

    if use_negatives:
        neg = tail_embedding[j_s]
        diff_rep = current[:, None, :] - neg
        d2_rep = mx.sum(diff_rep * diff_rep, axis=-1)
        d2_rep_nz = mx.where(d2_rep > 0.0, d2_rep, 1.0)
        rep_coeff = (neg_scale * 2.0 * gamma_mx * b_mx) / (
            (0.001 + d2_rep_nz) * (a_mx * mx.power(d2_rep_nz, b_mx) + 1.0)
        )
        rep_coeff = mx.where(d2_rep > 0.0, rep_coeff, 0.0)
        if include_self_check:
            rep_coeff = mx.where(j_s == head_indices[:, None], 0.0, rep_coeff)
        grad_rep = mx.clip(rep_coeff[:, :, None] * diff_rep, -4.0, 4.0)
        grad_rep_sum = mx.sum(grad_rep, axis=1)
    else:
        grad_rep_sum = mx.zeros_like(grad_attr)

    w = edge_weights[:, None]
    f_head = (grad_attr + grad_rep_sum) * w
    f_tail = (-grad_attr * w) if move_other else mx.zeros_like(grad_attr)
    return f_head, f_tail


def _build_projection_order(
    head_embedding: mx.array,
    tail_embedding: mx.array,
    proj_key: mx.array,
    self_embedding: bool,
) -> tuple[mx.array, mx.array]:
    """Compute random-projection ordering of tail nodes and O(N) rank of each head node."""
    n_components = head_embedding.shape[1]
    n_tail = tail_embedding.shape[0]
    u = mx.random.normal(shape=(n_components,), dtype=mx.float32, key=proj_key)
    u = u / mx.maximum(mx.sqrt(mx.sum(u * u)), 1e-8)
    tail_proj = tail_embedding @ u
    sorted_nodes = mx.argsort(tail_proj)
    if self_embedding:
        rank = mx.zeros((n_tail,), dtype=mx.int32).at[sorted_nodes].add(mx.arange(n_tail, dtype=mx.int32))
    else:
        sorted_proj_np = np.array(tail_proj[sorted_nodes])
        head_proj_np = np.array(head_embedding @ u)
        rank_np = np.clip(np.searchsorted(sorted_proj_np, head_proj_np), 0, n_tail - 1).astype(np.int32)
        rank = mx.array(rank_np)
    return sorted_nodes, rank


def optimize_layout_euclidean(
    head_embedding: np.ndarray,
    tail_embedding: np.ndarray,
    head: np.ndarray,
    tail: np.ndarray,
    weight: np.ndarray,
    n_epochs: int,
    a: float,
    b: float,
    rng_state: np.ndarray,
    gamma: float = 1.0,
    initial_alpha: float = 1.0,
    negative_sample_rate: float = 5.0,
    verbose: bool = False,
    tqdm_kwds: dict | None = None,
    batch_size: int | None = None,
    optimizer: Literal["adam", "momentum", "sgd", "compatibility"] = "adam",
    negative_selection_range: int | None = 200_000,
    negative_sample_scale: float | None = None,
    negative_sample_scale_adaptation_samples: int = 128,
    self_embedding: bool | None = None,
    move_other: bool | None = None,
    good_initialization: bool = False,
    device: str | None = None,
) -> np.ndarray:
    """Optimize a low-dimensional Euclidean embedding using MLX.

    Supports force-accumulating per-epoch ``"adam"`` and ``"momentum"``
    optimizers (with two-pass attractive/vertex-decoupled repulsive forces)
    as well as legacy mini-batch ``"sgd"`` (``"compatibility"``).

    Parameters
    ----------
    head_embedding
        Initial coordinates of shape ``(n_samples, n_components)`` to optimize.
    tail_embedding
        Reference coordinates of shape ``(source_samples, n_components)``.
        Equal to ``head_embedding`` for self-embedding, or the fixed training
        embedding during out-of-sample ``transform``.
    head
        Source vertex indices for each directed 1-simplex edge.
    tail
        Target vertex indices for each directed 1-simplex edge.
    weight
        Membership strength weights of each 1-simplex edge.
    n_epochs
        Number of training epochs to execute.
    a
        Parameter of differentiable approximation of right adjoint functor.
    b
        Parameter of differentiable approximation of right adjoint functor.
    rng_state
        Random seed array used to initialize the MLX PRNG key.
    gamma
        Weight multiplier applied to repulsive negative-sample forces.
    initial_alpha
        Initial learning rate.
    negative_sample_rate
        Number of negative samples drawn per positive edge/vertex per epoch.
    verbose
        Whether to display a ``tqdm`` progress bar over epochs.
    tqdm_kwds
        Keyword arguments forwarded to ``tqdm``.
    batch_size
        Chunk size for attractive/repulsive accumulation. When ``None``, chosen
        automatically from edge/vertex counts.
    optimizer
        Optimization algorithm: ``"adam"``, ``"momentum"``, ``"sgd"``, or
        ``"compatibility"``.
    negative_selection_range
        Local window size along a random 1D projection for hard-negative
        sampling when ``n_tail > negative_selection_range``, or ``None``.
    negative_sample_scale
        Optional fixed scaling factor for repulsive forces; adapted
        automatically when ``None`` and ``self_embedding=True``.
    negative_sample_scale_adaptation_samples
        Number of sampled vertices used to estimate adaptive negative scaling.
    self_embedding
        Whether ``head_embedding`` and ``tail_embedding`` represent the same
        vertex set. Inferred if ``None``.
    move_other
        Whether to also update ``tail_embedding`` during mini-batch SGD.
        Inferred if ``None``.
    good_initialization
        Whether ``head_embedding`` comes from a structured init such as
        ``spectral`` or ``recursive`` (adjusts Adam learning-rate schedule).
    device
        Unused for MLX; accepted for backend API symmetry.

    Returns
    -------
    embedding
        Optimized ``(n_samples, n_components)`` float32 NumPy array.
    """
    del device
    n_epochs_int = int(n_epochs)
    if n_epochs_int <= 0 or weight.shape[0] == 0:
        return np.asarray(head_embedding, dtype=np.float32).copy()

    opt = resolve_optimizer(optimizer)
    self_emb_flag = resolve_self_embedding(head_embedding, tail_embedding, self_embedding)
    move_other_flag = resolve_move_other(head_embedding, tail_embedding, move_other, self_emb_flag)
    head_arr, tail_arr, weight_arr = prepare_edges(head, tail, weight, n_epochs_int, sort_by_head=(opt != "sgd"))
    seed = extract_seed(rng_state)
    neg_rate = max(0, int(negative_sample_rate))

    n_head = head_embedding.shape[0]
    n_tail = tail_embedding.shape[0]
    n_edges = weight_arr.shape[0]

    head_emb_mx = mx.array(head_embedding, dtype=mx.float32)
    tail_emb_fixed = None if self_emb_flag else mx.array(tail_embedding, dtype=mx.float32)
    head_mx = mx.array(head_arr, dtype=mx.int32)
    tail_mx = mx.array(tail_arr, dtype=mx.int32)
    weight_mx = mx.array(weight_arr, dtype=mx.float32)

    key = mx.random.key(seed)
    use_hard_neg, window_size, cur_neg_scale = compute_negative_selection_params(
        n_tail, negative_selection_range, negative_sample_scale
    )
    prior_neg_scale = cur_neg_scale
    anchor_neg_ratio = -1.0
    adapt_rng = np.random.RandomState(42)
    adapt_active = (
        use_hard_neg
        and self_emb_flag
        and int(negative_sample_scale_adaptation_samples) > 0
        and negative_sample_scale is None
        and opt != "sgd"
    )
    neg_scale_mx = mx.array(cur_neg_scale, dtype=mx.float32)

    alpha_schedule = create_alpha_schedule(opt, n_epochs_int, initial_alpha, good_initialization)
    progress_kwds = normalize_tqdm_kwds(verbose, tqdm_kwds)

    if opt == "sgd":
        chunk_fn = mx.compile(
            functools.partial(
                _compute_chunk_forces,
                a=float(a),
                b=float(b),
                gamma=float(gamma),
                move_other=move_other_flag,
                include_self_check=self_emb_flag,
                use_negatives=(neg_rate > 0),
            )
        )
        chunk_size = int(batch_size) if batch_size is not None else min(n_head, n_edges)
        chunk_size = max(1, chunk_size)
        n_batches = int(np.ceil(n_edges / chunk_size))
        padding_len = n_batches * chunk_size - n_edges
        pad_mx = mx.full((padding_len,), -1, dtype=mx.int32) if padding_len > 0 else None

        for epoch in tqdm(range(n_epochs_int), **progress_kwds):
            alpha_t = mx.array(alpha_schedule[epoch], dtype=mx.float32)
            curr_tail_emb = head_emb_mx if self_emb_flag else tail_emb_fixed

            if use_hard_neg:
                key, proj_key = mx.random.split(key)
                sorted_nodes, head_ranks = _build_projection_order(head_emb_mx, curr_tail_emb, proj_key, self_emb_flag)

            key, perm_key = mx.random.split(key)
            indices = mx.arange(n_edges, dtype=mx.int32)
            if pad_mx is not None:
                indices = mx.concatenate([indices, pad_mx])
            batched_indices = mx.random.permutation(indices, key=perm_key).reshape((n_batches, chunk_size))

            for batch_idx in range(n_batches):
                batch_indices = batched_indices[batch_idx]
                valid = batch_indices != -1
                safe_idx = mx.where(valid, batch_indices, 0)
                c_head = head_mx[safe_idx]
                c_tail = tail_mx[safe_idx]
                c_weight = mx.where(valid, weight_mx[safe_idx], 0.0)

                if neg_rate > 0:
                    key, subkey = mx.random.split(key)
                    if use_hard_neg:
                        offsets = mx.random.randint(
                            low=0,
                            high=window_size,
                            shape=(chunk_size, neg_rate),
                            key=subkey,
                        )
                        lo = mx.clip(head_ranks[c_head] - window_size // 2, 0, n_tail - window_size)
                        j_s = sorted_nodes[lo[:, None] + offsets]
                    else:
                        j_s = mx.random.randint(
                            low=0,
                            high=n_tail,
                            shape=(chunk_size, neg_rate),
                            key=subkey,
                        )
                else:
                    j_s = mx.zeros((chunk_size, 1), dtype=mx.int32)

                curr_tail_batch = head_emb_mx if self_emb_flag else tail_emb_fixed
                f_head, f_tail = chunk_fn(
                    head_embedding=head_emb_mx,
                    tail_embedding=curr_tail_batch,
                    head_indices=c_head,
                    tail_indices=c_tail,
                    edge_weights=c_weight,
                    j_s=j_s,
                    neg_scale=neg_scale_mx,
                )
                head_emb_mx = head_emb_mx.at[c_head].add(alpha_t * f_head)
                if move_other_flag:
                    head_emb_mx = head_emb_mx.at[c_tail].add(alpha_t * f_tail)

            mx.eval(head_emb_mx, key)

        return np.array(head_emb_mx, dtype=np.float32)

    # Vertex-decoupled Force-accumulating Adam or Momentum
    attr_fn = mx.compile(functools.partial(_compute_attr_forces, a=float(a), b=float(b), move_other=move_other_flag))
    rep_fn = mx.compile(
        functools.partial(
            _compute_vertex_repulsion,
            a=float(a),
            b=float(b),
            gamma=float(gamma),
            include_self_check=self_emb_flag,
        )
    )

    chunk_size = int(batch_size) if batch_size is not None else min(n_edges, 262_144)
    chunk_size = max(1, chunk_size)
    v_chunk = min(n_head, 65_536)

    k_rep = min(max(neg_rate * 2, 10), 20) if neg_rate > 0 else 0
    if k_rep > 0:
        node_out_weight = compute_node_out_weight(head_arr, weight_arr, n_head)
        rep_weights_mx = mx.array(node_out_weight * (float(neg_rate) / float(k_rep)), dtype=mx.float32)
        all_v_ids_mx = mx.arange(n_head, dtype=mx.int32)

    if opt == "adam":
        m = mx.zeros_like(head_emb_mx)
        v = mx.zeros_like(head_emb_mx)
    else:
        velocity = mx.zeros_like(head_emb_mx)
        node_weight_sum = mx.array(
            compute_node_weight_sum(head_arr, tail_arr, weight_arr, n_head, move_other_flag),
            dtype=mx.float32,
        )[:, None]
        momentum_schedule = create_momentum_schedule(n_epochs_int)

    for epoch in tqdm(range(n_epochs_int), **progress_kwds):
        alpha_t = mx.array(alpha_schedule[epoch], dtype=mx.float32)
        curr_tail_emb = head_emb_mx if self_emb_flag else tail_emb_fixed
        forces = mx.zeros_like(head_emb_mx)

        # Pass 1: Attractive edge pass
        for start in range(0, n_edges, chunk_size):
            end = min(start + chunk_size, n_edges)
            c_head = head_mx[start:end]
            c_tail = tail_mx[start:end]
            f_head, f_tail = attr_fn(
                head_embedding=head_emb_mx,
                tail_embedding=curr_tail_emb,
                head_indices=c_head,
                tail_indices=c_tail,
                edge_weights=weight_mx[start:end],
            )
            forces = forces.at[c_head].add(f_head)
            if move_other_flag:
                forces = forces.at[c_tail].add(f_tail)

        # Pass 2: Vertex-decoupled repulsion (zero scatter-add)
        if k_rep > 0:
            if use_hard_neg:
                key, proj_key = mx.random.split(key)
                sorted_nodes, head_ranks = _build_projection_order(head_emb_mx, curr_tail_emb, proj_key, self_emb_flag)
                if adapt_active and 10 <= epoch <= n_epochs_int // 2 and epoch % 10 == 0:
                    mx.eval(head_emb_mx, sorted_nodes)
                    ratio = sample_negative_force_ratio(
                        np.array(head_emb_mx, dtype=np.float32),
                        np.array(sorted_nodes, dtype=np.int32),
                        window_size,
                        float(a),
                        float(b),
                        float(gamma),
                        adapt_rng,
                        n_sources=int(negative_sample_scale_adaptation_samples),
                    )
                    cur_neg_scale, anchor_neg_ratio = update_adaptive_negative_scale(
                        cur_neg_scale, prior_neg_scale, anchor_neg_ratio, ratio
                    )
                    neg_scale_mx = mx.array(cur_neg_scale, dtype=mx.float32)

            rep_chunks = []
            for vs in range(0, n_head, v_chunk):
                ve = min(vs + v_chunk, n_head)
                cur_v = ve - vs
                v_ids = all_v_ids_mx[vs:ve]
                key, subkey = mx.random.split(key)
                if use_hard_neg:
                    offsets = mx.random.randint(low=0, high=window_size, shape=(cur_v, k_rep), key=subkey)
                    lo = mx.clip(head_ranks[v_ids] - window_size // 2, 0, n_tail - window_size)
                    j_s = sorted_nodes[lo[:, None] + offsets]
                else:
                    j_s = mx.random.randint(low=0, high=n_tail, shape=(cur_v, k_rep), key=subkey)
                rep_chunks.append(
                    rep_fn(
                        head_embedding=head_emb_mx,
                        tail_embedding=curr_tail_emb,
                        vertex_ids=v_ids,
                        rep_weights=rep_weights_mx[vs:ve],
                        j_s=j_s,
                        neg_scale=neg_scale_mx,
                    )
                )
            f_rep_all = rep_chunks[0] if len(rep_chunks) == 1 else mx.concatenate(rep_chunks, axis=0)
            forces = forces + f_rep_all

        if opt == "adam":
            bc1 = mx.array(1.0 - (ADAM_BETA1 ** (epoch + 1)), dtype=mx.float32)
            bc2 = mx.array(1.0 - (ADAM_BETA2 ** (epoch + 1)), dtype=mx.float32)
            head_emb_mx, m, v = _adam_step(head_emb_mx, forces, m, v, alpha_t, bc1, bc2)
            mx.eval(head_emb_mx, m, v, key)
        else:
            mu_t = mx.array(momentum_schedule[epoch], dtype=mx.float32)
            head_emb_mx, velocity = _momentum_step(head_emb_mx, forces, velocity, node_weight_sum, alpha_t, mu_t)
            mx.eval(head_emb_mx, velocity, key)

    return np.array(head_emb_mx, dtype=np.float32)
