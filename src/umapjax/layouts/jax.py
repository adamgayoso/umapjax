"""
Umap implementation using JAX, optimization algorithms.

This code was adapted from umap-learn.
Copyright (c) 2017, Leland McInnes
Licensed under the BSD 3-Clause License.
https://github.com/lmcinnes/umap/blob/master/LICENSE.txt
"""

from __future__ import annotations

from functools import partial
from typing import Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float, Int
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


class _ForceOptState(NamedTuple):
    """State for force-accumulating Adam / momentum optimization."""

    head_embedding: Float[Array, " n_head n_components"]
    m: Float[Array, " n_head n_components"]
    v: Float[Array, " n_head n_components"]
    key: Array
    neg_scale: Float[Array, ""]


class _SGDState(NamedTuple):
    """State for mini-batch SGD optimization."""

    head_embedding: Float[Array, " n_head n_components"]
    key: Array


@partial(jax.jit, static_argnames=("a", "b", "move_other"))
def _compute_attr_forces(
    head_embedding: Float[Array, " n_head n_components"],
    tail_embedding: Float[Array, " n_tail n_components"],
    head_indices: Int[Array, " chunk_size"],
    tail_indices: Int[Array, " chunk_size"],
    edge_weights: Float[Array, " chunk_size"],
    a: float,
    b: float,
    move_other: bool,
) -> tuple[Float[Array, " chunk_size n_components"], Float[Array, " chunk_size n_components"]]:
    """Compute weighted attractive forces for an edge chunk."""
    diff = head_embedding[head_indices] - tail_embedding[tail_indices]
    d2 = jnp.sum(diff * diff, axis=-1, keepdims=True)
    d2_nz = jnp.where(d2 > 0.0, d2, 1.0)
    attr_coeff = jnp.where(
        d2 > 0.0,
        (-2.0 * a * b * jnp.power(d2_nz, b - 1.0)) / (a * jnp.power(d2_nz, b) + 1.0),
        0.0,
    )
    f_head = (attr_coeff * diff) * edge_weights[:, None]
    f_tail = -f_head if move_other else jnp.zeros_like(f_head)
    return f_head, f_tail


@partial(jax.jit, static_argnames=("a", "b", "gamma", "include_self_check"))
def _compute_vertex_repulsion(
    head_embedding: Float[Array, " n_head n_components"],
    tail_embedding: Float[Array, " n_tail n_components"],
    vertex_ids: Int[Array, " v_chunk"],
    rep_weights: Float[Array, " v_chunk"],
    j_s: Int[Array, " v_chunk k_rep"],
    neg_scale: Float[Array, ""],
    a: float,
    b: float,
    gamma: float,
    include_self_check: bool,
) -> Float[Array, " v_chunk n_components"]:
    """Compute smooth-clipped repulsive forces for a chunk of vertices."""
    current = head_embedding[vertex_ids]
    neg = tail_embedding[j_s]
    diff_rep = current[:, None, :] - neg
    d2_rep = jnp.sum(diff_rep * diff_rep, axis=-1)
    d2_rep_nz = jnp.where(d2_rep > 0.0, d2_rep, 1.0)
    rep_coeff = (neg_scale * 2.0 * gamma * b) / ((0.001 + d2_rep_nz) * (a * jnp.power(d2_rep_nz, b) + 1.0))
    rep_coeff = jnp.where(d2_rep > 0.0, rep_coeff, 0.0)
    if include_self_check:
        rep_coeff = jnp.where(j_s == vertex_ids[:, None], 0.0, rep_coeff)

    gamma_safe = max(float(gamma), 1e-8)
    grad_norm = jnp.abs(rep_coeff) * jnp.sqrt(d2_rep_nz)
    norm_safe = jnp.where(grad_norm > 0.0, grad_norm, 1.0)
    clip_scale = jnp.where(
        grad_norm > 0.0,
        (min(gamma_safe, 16.0) * jnp.tanh(grad_norm / gamma_safe)) / norm_safe,
        1.0,
    )
    grad_rep = (rep_coeff * clip_scale)[:, :, None] * diff_rep
    return jnp.sum(grad_rep, axis=1) * rep_weights[:, None]


@partial(
    jax.jit,
    static_argnames=(
        "a",
        "b",
        "gamma",
        "move_other",
        "smooth_clip",
        "include_self_check",
    ),
)
def _compute_chunk_forces(
    head_embedding: Float[Array, " n_head n_components"],
    tail_embedding: Float[Array, " n_tail n_components"],
    head_indices: Int[Array, " chunk_size"],
    tail_indices: Int[Array, " chunk_size"],
    edge_weights: Float[Array, " chunk_size"],
    j_s: Int[Array, " chunk_size negative_sample_rate"],
    neg_scale: Float[Array, ""],
    a: float,
    b: float,
    gamma: float,
    move_other: bool,
    smooth_clip: bool,
    include_self_check: bool,
) -> tuple[Float[Array, " chunk_size n_components"], Float[Array, " chunk_size n_components"]]:
    """Compute weighted attractive and repulsive forces for a chunk of edges (SGD)."""
    current = head_embedding[head_indices]
    other = tail_embedding[tail_indices]
    diff_attr = current - other
    d2 = jnp.sum(diff_attr * diff_attr, axis=-1, keepdims=True)
    d2_nz = jnp.where(d2 > 0.0, d2, 1.0)
    attr_coeff = jnp.where(
        d2 > 0.0,
        (-2.0 * a * b * jnp.power(d2_nz, b - 1.0)) / (a * jnp.power(d2_nz, b) + 1.0),
        0.0,
    )
    grad_attr = attr_coeff * diff_attr if smooth_clip else jnp.clip(attr_coeff * diff_attr, -4.0, 4.0)

    if j_s.shape[1] > 0:
        neg = tail_embedding[j_s]
        diff_rep = current[:, None, :] - neg
        d2_rep = jnp.sum(diff_rep * diff_rep, axis=-1)
        d2_rep_nz = jnp.where(d2_rep > 0.0, d2_rep, 1.0)
        rep_coeff = (neg_scale * 2.0 * gamma * b) / ((0.001 + d2_rep_nz) * (a * jnp.power(d2_rep_nz, b) + 1.0))
        rep_coeff = jnp.where(d2_rep > 0.0, rep_coeff, 0.0)
        if include_self_check:
            rep_coeff = jnp.where(j_s == head_indices[:, None], 0.0, rep_coeff)
        grad_rep = jnp.clip(rep_coeff[:, :, None] * diff_rep, -4.0, 4.0)
        grad_rep_sum = jnp.sum(grad_rep, axis=1)
    else:
        grad_rep_sum = jnp.zeros_like(grad_attr)

    w = edge_weights[:, None]
    f_head = (grad_attr + grad_rep_sum) * w
    f_tail = (-grad_attr * w) if move_other else jnp.zeros_like(grad_attr)
    return f_head, f_tail


def _build_projection_order(
    head_embedding: Array,
    tail_embedding: Array,
    proj_key: Array,
    self_embedding: bool,
) -> tuple[Array, Array]:
    """Compute random-projection ordering of tail nodes and O(N) rank of each head node."""
    n_components = head_embedding.shape[1]
    n_tail = tail_embedding.shape[0]
    u = jax.random.normal(proj_key, (n_components,), dtype=jnp.float32)
    u = u / jnp.maximum(jnp.linalg.norm(u), 1e-8)
    tail_proj = tail_embedding @ u
    sorted_nodes = jnp.argsort(tail_proj)
    if self_embedding:
        rank = jnp.empty(n_tail, dtype=jnp.int32).at[sorted_nodes].set(jnp.arange(n_tail, dtype=jnp.int32))
    else:
        sorted_proj = tail_proj[sorted_nodes]
        head_proj = head_embedding @ u
        rank = jnp.clip(jnp.searchsorted(sorted_proj, head_proj), 0, n_tail - 1)
    return sorted_nodes, rank


def _adapt_neg_scale_step(
    head_emb_np: np.ndarray,
    cur_scale: float,
    prior_scale: float,
    anchor: float,
    window_size: int,
    a: float,
    b: float,
    gamma: float,
    adapt_rng: np.random.RandomState,
    n_adapt_samples: int,
) -> tuple[float, float]:
    """Adapt hard-negative repulsion multiplier from a sampled random projection."""
    u = adapt_rng.randn(head_emb_np.shape[1]).astype(np.float32)
    norm = float(np.linalg.norm(u))
    if norm > 0.0:
        u /= norm
    sorted_nodes = np.argsort(head_emb_np @ u).astype(np.int32)
    ratio = sample_negative_force_ratio(
        head_emb_np,
        sorted_nodes,
        window_size,
        a,
        b,
        gamma,
        adapt_rng,
        n_sources=n_adapt_samples,
    )
    return update_adaptive_negative_scale(cur_scale, prior_scale, anchor, ratio)


def _optimize_force_accumulating(
    head_embedding: Float[np.ndarray, " n_head n_components"],
    tail_embedding: Float[np.ndarray, " n_tail n_components"],
    head: Int[np.ndarray, " n_edges"],
    tail: Int[np.ndarray, " n_edges"],
    weight: Float[np.ndarray, " n_edges"],
    n_epochs: int,
    a: float,
    b: float,
    seed: int,
    gamma: float,
    alpha_schedule: np.ndarray,
    momentum_schedule: np.ndarray,
    negative_sample_rate: int,
    batch_size: int | None,
    optimizer: Literal["adam", "momentum"],
    negative_selection_range: int | None,
    negative_sample_scale: float | None,
    negative_sample_scale_adaptation_samples: int,
    self_embedding: bool,
    move_other: bool,
    verbose: bool,
    tqdm_kwds: dict | None,
) -> Float[np.ndarray, " n_head n_components"]:
    n_head = head_embedding.shape[0]
    n_tail = tail_embedding.shape[0]
    n_edges = weight.shape[0]

    chunk_size = int(batch_size) if batch_size is not None else min(n_edges, 262_144)
    chunk_size = max(1, chunk_size)
    n_chunks = int(np.ceil(n_edges / chunk_size))
    padding_len = n_chunks * chunk_size - n_edges

    if padding_len > 0:
        head = np.concatenate([head, np.full((padding_len,), head[-1], dtype=np.int32)])
        tail = np.concatenate([tail, np.zeros((padding_len,), dtype=np.int32)])
        weight = np.concatenate([weight, np.zeros((padding_len,), dtype=np.float32)])

    head_chunks = jnp.asarray(head.reshape(n_chunks, chunk_size))
    tail_chunks = jnp.asarray(tail.reshape(n_chunks, chunk_size))
    weight_chunks = jnp.asarray(weight.reshape(n_chunks, chunk_size))

    node_out_weight = compute_node_out_weight(head, weight, n_head)
    node_weight_sum_jnp = jnp.asarray(
        compute_node_weight_sum(head, tail, weight, n_head, move_other), dtype=jnp.float32
    )[:, None]

    k_rep = min(max(negative_sample_rate * 2, 10), 20) if negative_sample_rate > 0 else 0
    rep_weights_np = (
        (node_out_weight * (float(negative_sample_rate) / float(k_rep))).astype(np.float32)
        if k_rep > 0
        else np.zeros((n_head,), dtype=np.float32)
    )

    v_chunk = min(n_head, 65_536)
    n_v_chunks = int(np.ceil(n_head / v_chunk))
    v_pad = n_v_chunks * v_chunk - n_head
    v_ids_padded = np.arange(n_head, dtype=np.int32)
    if v_pad > 0:
        v_ids_padded = np.concatenate([v_ids_padded, np.zeros((v_pad,), dtype=np.int32)])
        rep_weights_padded = np.concatenate([rep_weights_np, np.zeros((v_pad,), dtype=np.float32)])
    else:
        rep_weights_padded = rep_weights_np
    v_id_chunks = jnp.asarray(v_ids_padded.reshape(n_v_chunks, v_chunk))
    rep_w_chunks = jnp.asarray(rep_weights_padded.reshape(n_v_chunks, v_chunk))

    head_emb_jnp = jnp.asarray(head_embedding, dtype=jnp.float32)
    tail_emb_fixed = None if self_embedding else jnp.asarray(tail_embedding, dtype=jnp.float32)

    use_hard_neg, window_size, init_neg_scale = compute_negative_selection_params(
        n_tail, negative_selection_range, negative_sample_scale
    )
    alpha_sched_jnp = jnp.asarray(alpha_schedule, dtype=jnp.float32)
    mom_sched_jnp = jnp.asarray(momentum_schedule, dtype=jnp.float32)

    @jax.jit
    def _step_epoch(n: int, state: _ForceOptState) -> _ForceOptState:
        curr_head = state.head_embedding
        curr_tail = curr_head if self_embedding else tail_emb_fixed
        key, proj_key, rep_key = jax.random.split(state.key, 3)

        # Pass 1: Attractive edge pass
        def _attr_chunk(forces_acc, chunk_inputs):
            c_head, c_tail, c_weight = chunk_inputs
            f_head, f_tail = _compute_attr_forces(
                curr_head,
                curr_tail,
                c_head,
                c_tail,
                c_weight,
                a=a,
                b=b,
                move_other=move_other,
            )
            forces_acc = forces_acc + jax.ops.segment_sum(f_head, c_head, num_segments=n_head, indices_are_sorted=True)
            if move_other:
                forces_acc = forces_acc.at[c_tail].add(f_tail)
            return forces_acc, None

        forces, _ = jax.lax.scan(
            _attr_chunk,
            jnp.zeros_like(curr_head),
            (head_chunks, tail_chunks, weight_chunks),
        )

        # Pass 2: Vertex-decoupled repulsion (zero scatter-add)
        if k_rep > 0:
            if use_hard_neg:
                sorted_nodes, head_ranks = _build_projection_order(curr_head, curr_tail, proj_key, self_embedding)
            else:
                sorted_nodes = None
                head_ranks = None

            def _rep_chunk(chunk_key, v_inputs):
                v_ids, r_w = v_inputs
                chunk_key, subkey = jax.random.split(chunk_key)
                if use_hard_neg:
                    offsets = jax.random.randint(subkey, (v_chunk, k_rep), 0, window_size)
                    lo = jnp.clip(head_ranks[v_ids] - window_size // 2, 0, n_tail - window_size)
                    j_s = sorted_nodes[lo[:, None] + offsets]
                else:
                    j_s = jax.random.randint(subkey, (v_chunk, k_rep), 0, n_tail)
                f_rep = _compute_vertex_repulsion(
                    curr_head,
                    curr_tail,
                    v_ids,
                    r_w,
                    j_s,
                    neg_scale=state.neg_scale,
                    a=a,
                    b=b,
                    gamma=gamma,
                    include_self_check=self_embedding,
                )
                return chunk_key, f_rep

            if n_v_chunks == 1 and v_pad == 0:
                _, f_rep_all = _rep_chunk(rep_key, (v_id_chunks[0], rep_w_chunks[0]))
            else:
                _, f_rep_chunks = jax.lax.scan(_rep_chunk, rep_key, (v_id_chunks, rep_w_chunks))
                f_rep_all = f_rep_chunks.reshape(-1, curr_head.shape[1])[:n_head]
            forces = forces + f_rep_all

        alpha_t = alpha_sched_jnp[n]
        if optimizer == "adam":
            active = forces != 0.0
            m_new = jnp.where(
                active,
                ADAM_BETA1 * state.m + (1.0 - ADAM_BETA1) * forces,
                state.m,
            )
            v_new = jnp.where(
                active,
                ADAM_BETA2 * state.v + (1.0 - ADAM_BETA2) * (forces * forces),
                state.v,
            )
            step_idx = jnp.asarray(n + 1, dtype=jnp.float32)
            m_hat = m_new / (1.0 - jnp.power(ADAM_BETA1, step_idx))
            v_hat = v_new / (1.0 - jnp.power(ADAM_BETA2, step_idx))
            update = jnp.where(active, alpha_t * m_hat / (jnp.sqrt(v_hat) + ADAM_EPSILON), 0.0)
            new_head = curr_head + update
            return _ForceOptState(head_embedding=new_head, m=m_new, v=v_new, key=key, neg_scale=state.neg_scale)

        mu_t = mom_sched_jnp[n]
        scaled_forces = forces / node_weight_sum_jnp
        velocity = mu_t * state.m + alpha_t * scaled_forces
        new_head = curr_head + velocity
        return _ForceOptState(head_embedding=new_head, m=velocity, v=state.v, key=key, neg_scale=state.neg_scale)

    state = _ForceOptState(
        head_embedding=head_emb_jnp,
        m=jnp.zeros_like(head_emb_jnp),
        v=jnp.zeros_like(head_emb_jnp),
        key=jax.random.PRNGKey(seed),
        neg_scale=jnp.asarray(init_neg_scale, dtype=jnp.float32),
    )

    adapt_active = (
        use_hard_neg
        and self_embedding
        and negative_sample_scale_adaptation_samples > 0
        and negative_sample_scale is None
        and n_epochs >= 20
        and k_rep > 0
    )

    if verbose:
        cur_scale = init_neg_scale
        prior_scale = init_neg_scale
        anchor = -1.0
        adapt_rng = np.random.RandomState(42)
        for epoch in tqdm(range(n_epochs), **normalize_tqdm_kwds(verbose, tqdm_kwds)):
            if adapt_active and 10 <= epoch <= n_epochs // 2 and epoch % 10 == 0:
                emb_np = np.array(jax.device_get(state.head_embedding), dtype=np.float32)
                cur_scale, anchor = _adapt_neg_scale_step(
                    emb_np,
                    cur_scale,
                    prior_scale,
                    anchor,
                    window_size,
                    a,
                    b,
                    gamma,
                    adapt_rng,
                    negative_sample_scale_adaptation_samples,
                )
                state = state._replace(neg_scale=jnp.asarray(cur_scale, dtype=jnp.float32))
            state = _step_epoch(epoch, state)
    elif adapt_active:
        cur_scale = init_neg_scale
        prior_scale = init_neg_scale
        anchor = -1.0
        adapt_rng = np.random.RandomState(42)
        half_epochs = n_epochs // 2
        seg_start = 0
        while seg_start < half_epochs:
            seg_end = min(seg_start + 10, half_epochs)
            state = jax.lax.fori_loop(seg_start, seg_end, _step_epoch, state)
            if seg_end >= 10:
                emb_np = np.array(jax.device_get(state.head_embedding), dtype=np.float32)
                cur_scale, anchor = _adapt_neg_scale_step(
                    emb_np,
                    cur_scale,
                    prior_scale,
                    anchor,
                    window_size,
                    a,
                    b,
                    gamma,
                    adapt_rng,
                    negative_sample_scale_adaptation_samples,
                )
                state = state._replace(neg_scale=jnp.asarray(cur_scale, dtype=jnp.float32))
            seg_start = seg_end
        if half_epochs < n_epochs:
            state = jax.lax.fori_loop(half_epochs, n_epochs, _step_epoch, state)
    else:
        state = jax.lax.fori_loop(0, n_epochs, _step_epoch, state)

    return np.array(jax.device_get(state.head_embedding), dtype=np.float32)


def _optimize_sgd(
    head_embedding: Float[np.ndarray, " n_head n_components"],
    tail_embedding: Float[np.ndarray, " n_tail n_components"],
    head: Int[np.ndarray, " n_edges"],
    tail: Int[np.ndarray, " n_edges"],
    weight: Float[np.ndarray, " n_edges"],
    n_epochs: int,
    a: float,
    b: float,
    seed: int,
    gamma: float,
    alpha_schedule: np.ndarray,
    negative_sample_rate: int,
    batch_size: int | None,
    negative_selection_range: int | None,
    negative_sample_scale: float | None,
    self_embedding: bool,
    move_other: bool,
    verbose: bool,
    tqdm_kwds: dict | None,
) -> Float[np.ndarray, " n_head n_components"]:
    n_head = head_embedding.shape[0]
    n_tail = tail_embedding.shape[0]
    n_edges = weight.shape[0]

    chunk_size = int(batch_size) if batch_size is not None else min(n_head, n_edges)
    chunk_size = max(1, chunk_size)
    n_batches = int(np.ceil(n_edges / chunk_size))
    padding_len = n_batches * chunk_size - n_edges

    head_emb_jnp = jnp.asarray(head_embedding, dtype=jnp.float32)
    tail_emb_fixed = None if self_embedding else jnp.asarray(tail_embedding, dtype=jnp.float32)
    head_jnp = jnp.asarray(head)
    tail_jnp = jnp.asarray(tail)
    weight_jnp = jnp.asarray(weight)

    use_hard_neg, window_size, neg_scale = compute_negative_selection_params(
        n_tail, negative_selection_range, negative_sample_scale
    )
    neg_scale_jnp = jnp.asarray(neg_scale, dtype=jnp.float32)
    alpha_sched_jnp = jnp.asarray(alpha_schedule, dtype=jnp.float32)

    @jax.jit
    def _step_epoch(n: int, state: _SGDState) -> _SGDState:
        alpha_t = alpha_sched_jnp[n]
        key, perm_key, proj_key = jax.random.split(state.key, 3)
        curr_tail = state.head_embedding if self_embedding else tail_emb_fixed

        if use_hard_neg:
            sorted_nodes, head_ranks = _build_projection_order(
                state.head_embedding, curr_tail, proj_key, self_embedding
            )
        else:
            sorted_nodes = None
            head_ranks = None

        indices = jnp.arange(n_edges, dtype=jnp.int32)
        if padding_len > 0:
            indices = jnp.concatenate([indices, jnp.full((padding_len,), -1, dtype=jnp.int32)])
        batched_indices = jax.random.permutation(perm_key, indices).reshape((n_batches, chunk_size))

        def _batch(carry, batch_indices):
            curr_head_emb, batch_key = carry
            batch_tail_emb = curr_head_emb if self_embedding else tail_emb_fixed
            batch_key, subkey = jax.random.split(batch_key)

            valid = batch_indices != -1
            safe_idx = jnp.where(valid, batch_indices, 0)
            c_head = head_jnp[safe_idx]
            c_tail = tail_jnp[safe_idx]
            c_weight = jnp.where(valid, weight_jnp[safe_idx], 0.0)

            if use_hard_neg:
                offsets = jax.random.randint(subkey, (chunk_size, negative_sample_rate), 0, window_size)
                lo = jnp.clip(head_ranks[c_head] - window_size // 2, 0, n_tail - window_size)
                j_s = sorted_nodes[lo[:, None] + offsets]
            else:
                j_s = jax.random.randint(subkey, (chunk_size, negative_sample_rate), 0, n_tail)

            f_head, f_tail = _compute_chunk_forces(
                curr_head_emb,
                batch_tail_emb,
                c_head,
                c_tail,
                c_weight,
                j_s,
                neg_scale=neg_scale_jnp,
                a=a,
                b=b,
                gamma=gamma,
                move_other=move_other,
                smooth_clip=False,
                include_self_check=self_embedding,
            )
            curr_head_emb = curr_head_emb.at[c_head].add(alpha_t * f_head)
            if move_other:
                curr_head_emb = curr_head_emb.at[c_tail].add(alpha_t * f_tail)
            return (curr_head_emb, batch_key), None

        (new_head, key), _ = jax.lax.scan(_batch, (state.head_embedding, key), batched_indices)
        return _SGDState(head_embedding=new_head, key=key)

    state = _SGDState(head_embedding=head_emb_jnp, key=jax.random.PRNGKey(seed))

    if verbose:
        for epoch in tqdm(range(n_epochs), **normalize_tqdm_kwds(verbose, tqdm_kwds)):
            state = _step_epoch(epoch, state)
    else:
        state = jax.lax.fori_loop(0, n_epochs, _step_epoch, state)

    return np.array(jax.device_get(state.head_embedding), dtype=np.float32)


def optimize_layout_euclidean(
    head_embedding: Float[np.ndarray, " n_samples n_components"],
    tail_embedding: Float[np.ndarray, " source_samples n_components"],
    head: Int[np.ndarray, " n_1_simplices"],
    tail: Int[np.ndarray, " n_1_simplices"],
    weight: Float[np.ndarray, " n_1_simplices"],
    n_epochs: int,
    a: float,
    b: float,
    rng_state: Int[np.ndarray, " n_keys"],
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
) -> Float[np.ndarray, " n_samples n_components"]:
    """Optimize a low-dimensional Euclidean embedding using JAX.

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
        Random seed array used to initialize the JAX PRNG key.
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
        Unused for JAX; accepted for backend API symmetry.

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
    alpha_schedule = create_alpha_schedule(opt, n_epochs_int, initial_alpha, good_initialization)

    if opt == "sgd":
        return _optimize_sgd(
            head_embedding=head_embedding,
            tail_embedding=tail_embedding,
            head=head_arr,
            tail=tail_arr,
            weight=weight_arr,
            n_epochs=n_epochs_int,
            a=float(a),
            b=float(b),
            seed=seed,
            gamma=float(gamma),
            alpha_schedule=alpha_schedule,
            negative_sample_rate=neg_rate,
            batch_size=batch_size,
            negative_selection_range=negative_selection_range,
            negative_sample_scale=negative_sample_scale,
            self_embedding=self_emb_flag,
            move_other=move_other_flag,
            verbose=verbose,
            tqdm_kwds=tqdm_kwds,
        )

    momentum_schedule = create_momentum_schedule(n_epochs_int)
    return _optimize_force_accumulating(
        head_embedding=head_embedding,
        tail_embedding=tail_embedding,
        head=head_arr,
        tail=tail_arr,
        weight=weight_arr,
        n_epochs=n_epochs_int,
        a=float(a),
        b=float(b),
        seed=seed,
        gamma=float(gamma),
        alpha_schedule=alpha_schedule,
        momentum_schedule=momentum_schedule,
        negative_sample_rate=neg_rate,
        batch_size=batch_size,
        optimizer=opt,
        negative_selection_range=negative_selection_range,
        negative_sample_scale=negative_sample_scale,
        negative_sample_scale_adaptation_samples=int(negative_sample_scale_adaptation_samples),
        self_embedding=self_emb_flag,
        move_other=move_other_flag,
        verbose=verbose,
        tqdm_kwds=tqdm_kwds,
    )
