"""
Umap implementation using PyTorch, optimization algorithms.

This code was adapted from umap-learn.
Copyright (c) 2017, Leland McInnes
Licensed under the BSD 3-Clause License.
https://github.com/lmcinnes/umap/blob/master/LICENSE.txt
"""

from __future__ import annotations

import functools
from typing import Literal

import numpy as np
import torch
from jaxtyping import Float, Int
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


def _default_torch_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


TORCH_DEVICE = _default_torch_device()


def _resolve_device(device: str | torch.device | None) -> torch.device:
    if device is None:
        return TORCH_DEVICE
    return torch.device(device)


def _compute_attr_forces(
    head_embedding: Float[torch.Tensor, " n_head n_components"],
    tail_embedding: Float[torch.Tensor, " n_tail n_components"],
    head_indices: Int[torch.Tensor, " chunk_size"],
    tail_indices: Int[torch.Tensor, " chunk_size"],
    edge_weights: Float[torch.Tensor, " chunk_size"],
    a: float,
    b: float,
    move_other: bool,
) -> tuple[Float[torch.Tensor, " chunk_size n_components"], Float[torch.Tensor, " chunk_size n_components"]]:
    """Compute weighted attractive forces for an edge chunk."""
    diff = head_embedding[head_indices] - tail_embedding[tail_indices]
    d2 = torch.sum(diff * diff, dim=-1, keepdim=True)
    d2_nz = torch.where(d2 > 0.0, d2, 1.0)
    attr_coeff = torch.where(
        d2 > 0.0,
        (-2.0 * a * b * torch.pow(d2_nz, b - 1.0)) / (a * torch.pow(d2_nz, b) + 1.0),
        0.0,
    )
    f_head = (attr_coeff * diff) * edge_weights[:, None]
    f_tail = -f_head if move_other else torch.zeros_like(f_head)
    return f_head, f_tail


def _compute_vertex_repulsion(
    head_embedding: Float[torch.Tensor, " n_head n_components"],
    tail_embedding: Float[torch.Tensor, " n_tail n_components"],
    vertex_ids: Int[torch.Tensor, " v_chunk"],
    rep_weights: Float[torch.Tensor, " v_chunk"],
    j_s: Int[torch.Tensor, " v_chunk k_rep"],
    neg_scale: float,
    a: float,
    b: float,
    gamma: float,
    include_self_check: bool,
) -> Float[torch.Tensor, " v_chunk n_components"]:
    """Compute smooth-clipped repulsive forces for a chunk of vertices."""
    current = head_embedding[vertex_ids]
    neg = tail_embedding[j_s]
    diff_rep = current[:, None, :] - neg
    d2_rep = torch.sum(diff_rep * diff_rep, dim=-1)
    d2_rep_nz = torch.where(d2_rep > 0.0, d2_rep, 1.0)
    rep_coeff = (neg_scale * 2.0 * gamma * b) / ((0.001 + d2_rep_nz) * (a * torch.pow(d2_rep_nz, b) + 1.0))
    rep_coeff = torch.where(d2_rep > 0.0, rep_coeff, 0.0)
    if include_self_check:
        rep_coeff = torch.where(j_s == vertex_ids[:, None], 0.0, rep_coeff)

    gamma_safe = max(float(gamma), 1e-8)
    grad_norm = torch.abs(rep_coeff) * torch.sqrt(d2_rep_nz)
    norm_safe = torch.where(grad_norm > 0.0, grad_norm, 1.0)
    clip_scale = torch.where(
        grad_norm > 0.0,
        (min(gamma_safe, 16.0) * torch.tanh(grad_norm / gamma_safe)) / norm_safe,
        1.0,
    )
    grad_rep = (rep_coeff * clip_scale)[:, :, None] * diff_rep
    return torch.sum(grad_rep, dim=1) * rep_weights[:, None]


def _compute_chunk_forces(
    head_embedding: Float[torch.Tensor, " n_head n_components"],
    tail_embedding: Float[torch.Tensor, " n_tail n_components"],
    head_indices: Int[torch.Tensor, " chunk_size"],
    tail_indices: Int[torch.Tensor, " chunk_size"],
    edge_weights: Float[torch.Tensor, " chunk_size"],
    j_s: Int[torch.Tensor, " chunk_size negative_sample_rate"],
    neg_scale: float,
    a: float,
    b: float,
    gamma: float,
    move_other: bool,
    include_self_check: bool,
) -> tuple[Float[torch.Tensor, " chunk_size n_components"], Float[torch.Tensor, " chunk_size n_components"]]:
    """Compute weighted attractive and repulsive forces for a chunk of edges (SGD)."""
    current = head_embedding[head_indices]
    other = tail_embedding[tail_indices]
    diff_attr = current - other
    d2 = torch.sum(diff_attr * diff_attr, dim=-1, keepdim=True)
    d2_nz = torch.where(d2 > 0.0, d2, 1.0)
    attr_coeff = torch.where(
        d2 > 0.0,
        (-2.0 * a * b * torch.pow(d2_nz, b - 1.0)) / (a * torch.pow(d2_nz, b) + 1.0),
        0.0,
    )
    grad_attr = torch.clamp(attr_coeff * diff_attr, -4.0, 4.0)

    if j_s.shape[1] > 0:
        neg = tail_embedding[j_s]
        diff_rep = current[:, None, :] - neg
        d2_rep = torch.sum(diff_rep * diff_rep, dim=-1)
        d2_rep_nz = torch.where(d2_rep > 0.0, d2_rep, 1.0)
        rep_coeff = (neg_scale * 2.0 * gamma * b) / ((0.001 + d2_rep_nz) * (a * torch.pow(d2_rep_nz, b) + 1.0))
        rep_coeff = torch.where(d2_rep > 0.0, rep_coeff, 0.0)
        if include_self_check:
            rep_coeff = torch.where(j_s == head_indices[:, None], 0.0, rep_coeff)
        grad_rep = torch.clamp(rep_coeff[:, :, None] * diff_rep, -4.0, 4.0)
        grad_rep_sum = torch.sum(grad_rep, dim=1)
    else:
        grad_rep_sum = torch.zeros_like(grad_attr)

    w = edge_weights[:, None]
    f_head = (grad_attr + grad_rep_sum) * w
    f_tail = (-grad_attr * w) if move_other else torch.zeros_like(grad_attr)
    return f_head, f_tail


def _build_projection_order(
    head_embedding: torch.Tensor,
    tail_embedding: torch.Tensor,
    generator: torch.Generator,
    self_embedding: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute random-projection ordering of tail nodes and O(N) rank of each head node."""
    n_components = head_embedding.shape[1]
    n_tail = tail_embedding.shape[0]
    u = torch.randn((n_components,), generator=generator, device=head_embedding.device, dtype=torch.float32)
    u = u / torch.clamp(torch.linalg.norm(u), min=1e-8)
    tail_proj = tail_embedding @ u
    sorted_nodes = torch.argsort(tail_proj)
    if self_embedding:
        rank = torch.empty(n_tail, dtype=torch.long, device=head_embedding.device)
        rank.scatter_(0, sorted_nodes, torch.arange(n_tail, dtype=torch.long, device=head_embedding.device))
    else:
        sorted_proj = tail_proj[sorted_nodes]
        head_proj = head_embedding @ u
        if head_embedding.device.type == "mps":
            rank = torch.searchsorted(sorted_proj.cpu(), head_proj.cpu()).to(head_embedding.device)
        else:
            rank = torch.searchsorted(sorted_proj, head_proj)
        rank = torch.clamp(rank, 0, n_tail - 1)
    return sorted_nodes, rank


def _maybe_compile(fn, device: torch.device, n_edges: int):
    if device.type == "cuda" or (device.type == "cpu" and n_edges >= 20_000):
        try:
            return torch.compile(fn)
        except (RuntimeError, NotImplementedError, TypeError):
            return fn
    return fn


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
    device: str | torch.device | None = None,
) -> Float[np.ndarray, " n_samples n_components"]:
    """Optimize a low-dimensional Euclidean embedding using PyTorch.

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
        Random seed array used to initialize the PyTorch RNG generator.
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
        Target PyTorch device (e.g., ``"cuda"``, ``"mps"``, ``"cpu"``). When
        ``None``, selects CUDA, then MPS, then CPU.

    Returns
    -------
    embedding
        Optimized ``(n_samples, n_components)`` float32 NumPy array.
    """
    n_epochs_int = int(n_epochs)
    if n_epochs_int <= 0 or weight.shape[0] == 0:
        return np.asarray(head_embedding, dtype=np.float32).copy()

    opt = resolve_optimizer(optimizer)
    self_emb_flag = resolve_self_embedding(head_embedding, tail_embedding, self_embedding)
    move_other_flag = resolve_move_other(head_embedding, tail_embedding, move_other, self_emb_flag)
    head_arr, tail_arr, weight_arr = prepare_edges(head, tail, weight, n_epochs_int, sort_by_head=(opt != "sgd"))
    seed = extract_seed(rng_state)
    neg_rate = max(0, int(negative_sample_rate))
    resolved_device = _resolve_device(device)

    n_head = head_embedding.shape[0]
    n_tail = tail_embedding.shape[0]
    n_edges = weight_arr.shape[0]

    head_emb_t = torch.tensor(head_embedding, dtype=torch.float32, device=resolved_device)
    tail_emb_t = (
        head_emb_t if self_emb_flag else torch.tensor(tail_embedding, dtype=torch.float32, device=resolved_device)
    )
    head_t = torch.tensor(head_arr, dtype=torch.long, device=resolved_device)
    tail_t = torch.tensor(tail_arr, dtype=torch.long, device=resolved_device)
    weight_t = torch.tensor(weight_arr, dtype=torch.float32, device=resolved_device)

    generator = torch.Generator(device=resolved_device).manual_seed(seed)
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

    alpha_schedule = create_alpha_schedule(opt, n_epochs_int, initial_alpha, good_initialization)
    progress_kwds = normalize_tqdm_kwds(verbose, tqdm_kwds)

    if opt == "sgd":
        chunk_fn = _maybe_compile(
            functools.partial(
                _compute_chunk_forces,
                a=float(a),
                b=float(b),
                gamma=float(gamma),
                move_other=move_other_flag,
                include_self_check=self_emb_flag,
            ),
            resolved_device,
            n_edges,
        )
        chunk_size = int(batch_size) if batch_size is not None else min(n_head, n_edges)
        chunk_size = max(1, chunk_size)
        n_batches = int(np.ceil(n_edges / chunk_size))
        padding_len = n_batches * chunk_size - n_edges
        pad_tensor = (
            torch.full((padding_len,), -1, dtype=torch.long, device=resolved_device) if padding_len > 0 else None
        )

        with torch.no_grad():
            for epoch in tqdm(range(n_epochs_int), **progress_kwds):
                alpha_t = float(alpha_schedule[epoch])
                if use_hard_neg:
                    sorted_nodes, head_ranks = _build_projection_order(head_emb_t, tail_emb_t, generator, self_emb_flag)

                indices = torch.arange(n_edges, dtype=torch.long, device=resolved_device)
                if pad_tensor is not None:
                    indices = torch.cat([indices, pad_tensor])
                perm = torch.randperm(indices.shape[0], generator=generator, device=resolved_device)
                batched_indices = indices[perm].reshape((n_batches, chunk_size))

                for batch_idx in range(n_batches):
                    batch_indices = batched_indices[batch_idx]
                    valid = batch_indices != -1
                    safe_idx = torch.where(valid, batch_indices, 0)
                    c_head = head_t[safe_idx]
                    c_tail = tail_t[safe_idx]
                    c_weight = torch.where(valid, weight_t[safe_idx], 0.0)

                    if neg_rate > 0:
                        if use_hard_neg:
                            offsets = torch.randint(
                                0,
                                window_size,
                                (chunk_size, neg_rate),
                                generator=generator,
                                device=resolved_device,
                            )
                            lo = torch.clamp(head_ranks[c_head] - window_size // 2, 0, n_tail - window_size)
                            j_s = sorted_nodes[lo[:, None] + offsets]
                        else:
                            j_s = torch.randint(
                                0,
                                n_tail,
                                (chunk_size, neg_rate),
                                generator=generator,
                                device=resolved_device,
                            )
                    else:
                        j_s = torch.empty((chunk_size, 0), dtype=torch.long, device=resolved_device)

                    f_head, f_tail = chunk_fn(
                        head_embedding=head_emb_t,
                        tail_embedding=tail_emb_t,
                        head_indices=c_head,
                        tail_indices=c_tail,
                        edge_weights=c_weight,
                        j_s=j_s,
                        neg_scale=cur_neg_scale,
                    )
                    head_emb_t.index_add_(0, c_head, alpha_t * f_head)
                    if move_other_flag:
                        head_emb_t.index_add_(0, c_tail, alpha_t * f_tail)

        return head_emb_t.cpu().numpy().astype(np.float32, copy=False)

    # Vertex-decoupled Force-accumulating Adam or Momentum
    attr_fn = _maybe_compile(
        functools.partial(_compute_attr_forces, a=float(a), b=float(b), move_other=move_other_flag),
        resolved_device,
        n_edges,
    )
    rep_fn = _maybe_compile(
        functools.partial(
            _compute_vertex_repulsion,
            a=float(a),
            b=float(b),
            gamma=float(gamma),
            include_self_check=self_emb_flag,
        ),
        resolved_device,
        n_edges,
    )

    chunk_size = int(batch_size) if batch_size is not None else min(n_edges, 262_144)
    chunk_size = max(1, chunk_size)
    v_chunk = min(n_head, 65_536)

    k_rep = min(max(neg_rate * 2, 10), 20) if neg_rate > 0 else 0
    if k_rep > 0:
        node_out_weight = compute_node_out_weight(head_arr, weight_arr, n_head)
        rep_weights_t = torch.tensor(
            node_out_weight * (float(neg_rate) / float(k_rep)),
            dtype=torch.float32,
            device=resolved_device,
        )
        all_v_ids_t = torch.arange(n_head, dtype=torch.long, device=resolved_device)

    forces = torch.zeros_like(head_emb_t)
    if opt == "adam":
        m = torch.zeros_like(head_emb_t)
        v = torch.zeros_like(head_emb_t)
    else:
        velocity = torch.zeros_like(head_emb_t)
        node_weight_sum = torch.tensor(
            compute_node_weight_sum(head_arr, tail_arr, weight_arr, n_head, move_other_flag),
            dtype=torch.float32,
            device=resolved_device,
        )[:, None]
        momentum_schedule = create_momentum_schedule(n_epochs_int)

    with torch.no_grad():
        for epoch in tqdm(range(n_epochs_int), **progress_kwds):
            alpha_t = float(alpha_schedule[epoch])
            forces.zero_()

            # Pass 1: Attractive edge pass
            for start in range(0, n_edges, chunk_size):
                end = min(start + chunk_size, n_edges)
                c_head = head_t[start:end]
                c_tail = tail_t[start:end]
                f_head, f_tail = attr_fn(
                    head_embedding=head_emb_t,
                    tail_embedding=tail_emb_t,
                    head_indices=c_head,
                    tail_indices=c_tail,
                    edge_weights=weight_t[start:end],
                )
                forces.index_add_(0, c_head, f_head)
                if move_other_flag:
                    forces.index_add_(0, c_tail, f_tail)

            # Pass 2: Vertex-decoupled repulsion (zero scatter-add)
            if k_rep > 0:
                if use_hard_neg:
                    sorted_nodes, head_ranks = _build_projection_order(head_emb_t, tail_emb_t, generator, self_emb_flag)
                    if adapt_active and 10 <= epoch <= n_epochs_int // 2 and epoch % 10 == 0:
                        ratio = sample_negative_force_ratio(
                            head_emb_t.cpu().numpy(),
                            sorted_nodes.cpu().numpy().astype(np.int32),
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

                for vs in range(0, n_head, v_chunk):
                    ve = min(vs + v_chunk, n_head)
                    cur_v = ve - vs
                    v_ids = all_v_ids_t[vs:ve]
                    if use_hard_neg:
                        offsets = torch.randint(
                            0,
                            window_size,
                            (cur_v, k_rep),
                            generator=generator,
                            device=resolved_device,
                        )
                        lo = torch.clamp(head_ranks[v_ids] - window_size // 2, 0, n_tail - window_size)
                        j_s = sorted_nodes[lo[:, None] + offsets]
                    else:
                        j_s = torch.randint(
                            0,
                            n_tail,
                            (cur_v, k_rep),
                            generator=generator,
                            device=resolved_device,
                        )
                    f_rep = rep_fn(
                        head_embedding=head_emb_t,
                        tail_embedding=tail_emb_t,
                        vertex_ids=v_ids,
                        rep_weights=rep_weights_t[vs:ve],
                        j_s=j_s,
                        neg_scale=cur_neg_scale,
                    )
                    forces[vs:ve].add_(f_rep)

            if opt == "adam":
                active = forces != 0.0
                m = torch.where(active, ADAM_BETA1 * m + (1.0 - ADAM_BETA1) * forces, m)
                v = torch.where(active, ADAM_BETA2 * v + (1.0 - ADAM_BETA2) * (forces * forces), v)
                m_hat = m / (1.0 - (ADAM_BETA1 ** (epoch + 1)))
                v_hat = v / (1.0 - (ADAM_BETA2 ** (epoch + 1)))
                step = torch.where(active, alpha_t * m_hat / (torch.sqrt(v_hat) + ADAM_EPSILON), 0.0)
                head_emb_t.add_(step)
            else:
                mu_t = float(momentum_schedule[epoch])
                scaled_forces = forces / node_weight_sum
                velocity.mul_(mu_t).add_(alpha_t * scaled_forces)
                head_emb_t.add_(velocity)

    return head_emb_t.cpu().numpy().astype(np.float32, copy=False)
