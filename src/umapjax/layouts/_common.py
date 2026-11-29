"""Shared helpers and schedules for layout optimization backends."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import umap.layouts as _umap_layouts

OptimizerType = Literal["adam", "momentum", "sgd"]

ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.99
ADAM_EPSILON = getattr(_umap_layouts, "ADAM_EPSILON", 1e-4)


def resolve_optimizer(optimizer: str) -> OptimizerType:
    """Validate and normalize an optimizer name across backends."""
    if optimizer == "compatibility":
        return "sgd"
    if optimizer not in ("adam", "momentum", "sgd"):
        raise ValueError(f"Unknown optimizer {optimizer!r}. Must be one of 'adam', 'momentum', 'sgd', 'compatibility'.")
    return optimizer  # type: ignore[return-value]


def resolve_self_embedding(
    head_embedding: np.ndarray,
    tail_embedding: np.ndarray,
    self_embedding: bool | None = None,
) -> bool:
    """Resolve whether head_embedding and tail_embedding represent the same point set."""
    if self_embedding is not None:
        return bool(self_embedding)
    if head_embedding is tail_embedding:
        return True
    return head_embedding.shape == tail_embedding.shape and np.array_equal(head_embedding, tail_embedding)


def resolve_move_other(
    head_embedding: np.ndarray,
    tail_embedding: np.ndarray,
    move_other: bool | None,
    self_embedding: bool | None = None,
) -> bool:
    """Resolve whether tail_embedding should be updated alongside head_embedding."""
    if move_other is not None:
        return bool(move_other)
    return resolve_self_embedding(head_embedding, tail_embedding, self_embedding)


def prepare_edges(
    head: np.ndarray,
    tail: np.ndarray,
    weight: np.ndarray,
    n_epochs: int,
    *,
    sort_by_head: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Normalize and clip edge weights, optionally sorting edges by head index."""
    head_arr = np.asarray(head, dtype=np.int32)
    tail_arr = np.asarray(tail, dtype=np.int32)
    weight_arr = np.asarray(weight, dtype=np.float32)

    if weight_arr.size == 0:
        return head_arr, tail_arr, weight_arr

    max_weight = float(np.max(weight_arr))
    if max_weight > 0.0:
        weight_arr = weight_arr / np.float32(max_weight)
    min_weight = 1.0 / max(float(n_epochs), 1.0)
    weight_arr = np.clip(weight_arr, min_weight, 1.0).astype(np.float32, copy=False)

    if sort_by_head:
        order = np.argsort(head_arr, kind="stable")
        head_arr = np.ascontiguousarray(head_arr[order])
        tail_arr = np.ascontiguousarray(tail_arr[order])
        weight_arr = np.ascontiguousarray(weight_arr[order])

    return head_arr, tail_arr, weight_arr


def compute_node_out_weight(
    head: np.ndarray,
    weight: np.ndarray,
    n_head: int,
) -> np.ndarray:
    """Compute per-vertex total outgoing edge weight for vertex-decoupled repulsion."""
    out_weight = np.zeros(n_head, dtype=np.float32)
    if weight.size > 0:
        np.add.at(out_weight, head, weight)
    return out_weight


def compute_node_weight_sum(
    head: np.ndarray,
    tail: np.ndarray,
    weight: np.ndarray,
    n_head: int,
    move_other: bool,
) -> np.ndarray:
    """Compute per-vertex total incident edge weight (floored at 1.0) for momentum scaling."""
    counts = np.zeros(n_head, dtype=np.float32)
    if weight.size > 0:
        np.add.at(counts, head, weight)
        if move_other:
            np.add.at(counts, tail, weight)
    return np.maximum(counts, 1.0).astype(np.float32)


def create_alpha_schedule(
    optimizer: OptimizerType,
    n_epochs: int,
    initial_alpha: float,
    good_initialization: bool = False,
) -> np.ndarray:
    """Create per-epoch learning rate schedule, deferring Adam schedule to umap-learn when available."""
    if n_epochs <= 0:
        return np.zeros((0,), dtype=np.float32)

    if optimizer == "adam" and hasattr(_umap_layouts, "_create_alpha_schedule"):
        return _umap_layouts._create_alpha_schedule("adam", n_epochs, float(initial_alpha), good_initialization).astype(
            np.float32
        )

    n = np.arange(n_epochs, dtype=np.float64)
    if optimizer == "sgd":
        return (initial_alpha * (1.0 - n / float(n_epochs))).astype(np.float32)

    if optimizer == "momentum":
        return (initial_alpha * (1.0 - n / float(n_epochs)) ** 1.5).astype(np.float32)

    if good_initialization:
        n_warm_up = max(1, int(min(100, n_epochs // 8)))
        start_alpha = 0.5 * initial_alpha
    else:
        n_warm_up = max(1, int(min(n_epochs // 2, 100)))
        start_alpha = 2.0 * initial_alpha

    tail_len = max(1, n_epochs - n_warm_up)
    warm = (start_alpha - 0.1) * (1.0 - np.arange(n_warm_up) / float(n_warm_up)) ** 2 + 0.1
    tail = 0.15 * (1.0 - np.arange(n_epochs - n_warm_up) / float(tail_len)) + 0.05
    return np.concatenate([warm, tail])[:n_epochs].astype(np.float32)


def create_momentum_schedule(n_epochs: int) -> np.ndarray:
    """Create per-epoch momentum coefficient schedule in [0.5, 0.85]."""
    if n_epochs <= 0:
        return np.zeros((0,), dtype=np.float32)
    t = np.arange(n_epochs, dtype=np.float64) / float(max(1, n_epochs))
    return (0.5 + 0.35 * (1.0 - (1.0 - t) ** 2)).astype(np.float32)


def compute_negative_selection_params(
    n_tail: int,
    negative_selection_range: int | None,
    negative_sample_scale: float | None = None,
) -> tuple[bool, int, float]:
    """Return (use_hard_negatives, window_size, negative_sample_scale)."""
    if negative_selection_range is not None and negative_selection_range > 0 and n_tail > int(negative_selection_range):
        window = max(2, min(n_tail, int(negative_selection_range)))
        scale = (
            float(negative_sample_scale)
            if negative_sample_scale is not None
            else float((window / float(n_tail)) ** 0.75)
        )
        return True, window, scale
    scale = 1.0 if negative_sample_scale is None else float(negative_sample_scale)
    return False, n_tail, scale


def sample_negative_force_ratio(
    embedding: np.ndarray,
    sorted_nodes: np.ndarray,
    selection_range: int,
    a: float,
    b: float,
    gamma: float,
    rng: np.random.RandomState,
    n_sources: int = 128,
    negatives_per_source: int = 5,
) -> float:
    """Estimate trimmed geometric mean of global vs. local-slab repulsive force norms."""
    if hasattr(_umap_layouts, "_sample_negative_force_ratio"):
        return _umap_layouts._sample_negative_force_ratio(
            embedding,
            sorted_nodes,
            None,
            None,
            selection_range,
            a,
            b,
            gamma,
            rng,
            n_sources,
            negatives_per_source,
            False,
        )

    n_vertices = embedding.shape[0]
    if n_vertices <= 1 or selection_range >= n_vertices:
        return 1.0
    n_sources = min(int(n_sources), n_vertices)
    source_ranks = rng.randint(0, n_vertices, size=n_sources)
    sources = sorted_nodes[source_ranks]
    starts = np.clip(source_ranks - selection_range // 2, 0, n_vertices - selection_range)
    local_ranks = starts[:, None] + rng.randint(0, selection_range, size=(n_sources, negatives_per_source))
    global_ranks = rng.randint(0, n_vertices, size=(n_sources, negatives_per_source))

    gamma_safe = max(float(gamma), 1e-8)

    def _resultants(candidate_ranks: np.ndarray) -> np.ndarray:
        candidates = sorted_nodes[candidate_ranks]
        delta = embedding[sources, None, :] - embedding[candidates]
        d2 = np.sum(delta * delta, axis=2)
        d2_nz = np.where(d2 > 0.0, d2, 1.0)
        coeff = (2.0 * gamma * b) / ((0.001 + d2_nz) * (a * np.power(d2_nz, b) + 1.0))
        coeff = np.where((d2 > 0.0) & (candidates != sources[:, None]), coeff, 0.0)
        grad_norm = np.abs(coeff) * np.sqrt(d2_nz)
        norm_safe = np.where(grad_norm > 0.0, grad_norm, 1.0)
        clipping = np.where(
            grad_norm > 0.0,
            (min(gamma_safe, 16.0) * np.tanh(grad_norm / gamma_safe)) / norm_safe,
            1.0,
        )
        vectors = (coeff * clipping)[:, :, None] * delta
        return np.linalg.norm(np.sum(vectors, axis=1), axis=1)

    global_res = _resultants(global_ranks)
    local_res = _resultants(local_ranks)
    valid = (global_res > 0.0) & (local_res > 0.0)
    if not np.any(valid):
        return 1.0
    log_ratios = np.log(global_res[valid]) - np.log(local_res[valid])
    lower, upper = np.quantile(log_ratios, [0.1, 0.9])
    return float(np.exp(np.mean(np.clip(log_ratios, lower, upper))))


def update_adaptive_negative_scale(
    cur_scale: float,
    prior_scale: float,
    anchor: float,
    force_ratio: float,
) -> tuple[float, float]:
    """Update adaptive hard-negative repulsion multiplier and anchor."""
    if anchor < 0.0:
        return cur_scale, (cur_scale / force_ratio if force_ratio > 0.0 else cur_scale)
    raw = float(np.clip(anchor * force_ratio, 0.5 * prior_scale, 2.0 * prior_scale))
    log_step = float(np.clip(np.log(raw / max(cur_scale, 1e-12)), np.log(0.9), np.log(1.1)))
    return float(cur_scale * np.exp(0.1 * log_step)), anchor


def extract_seed(rng_state: np.ndarray) -> int:
    """Extract a non-negative 31-bit integer seed from umap's rng_state array."""
    arr = np.asarray(rng_state).ravel()
    if arr.size == 0:
        return 42
    return int(arr[0]) & 0x7FFFFFFF


def normalize_tqdm_kwds(verbose: bool, tqdm_kwds: dict | None) -> dict:
    """Prepare tqdm keyword arguments with sensible defaults."""
    kwds = dict(tqdm_kwds) if tqdm_kwds is not None else {}
    kwds.setdefault("disable", not verbose)
    kwds.setdefault("desc", "Epochs completed")
    return kwds


def compute_repulsion_params(
    head: np.ndarray,
    weight: np.ndarray,
    n_head: int,
    neg_rate: int,
) -> tuple[int, np.ndarray]:
    """Compute vertex-decoupled repulsion sample count ``k_rep`` and per-vertex weights."""
    k_rep = min(max(neg_rate * 2, 10), 20) if neg_rate > 0 else 0
    if k_rep <= 0:
        return 0, np.zeros((n_head,), dtype=np.float32)
    node_out_weight = compute_node_out_weight(head, weight, n_head)
    rep_weights = (node_out_weight * (float(neg_rate) / float(k_rep))).astype(np.float32)
    return k_rep, rep_weights


@dataclass(frozen=True)
class LayoutContext:
    """Normalized inputs, schedules, and configuration shared by layout backends."""

    optimizer: OptimizerType
    self_embedding: bool
    move_other: bool
    head: np.ndarray
    tail: np.ndarray
    weight: np.ndarray
    n_head: int
    n_tail: int
    n_edges: int
    n_epochs: int
    seed: int
    neg_rate: int
    k_rep: int
    rep_weights: np.ndarray
    node_weight_sum: np.ndarray
    alpha_schedule: np.ndarray
    momentum_schedule: np.ndarray
    use_hard_neg: bool
    window_size: int
    init_neg_scale: float
    adapt_active: bool
    adapt_samples: int
    progress_kwds: dict


def prepare_layout_context(
    head_embedding: np.ndarray,
    tail_embedding: np.ndarray,
    head: np.ndarray,
    tail: np.ndarray,
    weight: np.ndarray,
    n_epochs: int,
    rng_state: np.ndarray,
    initial_alpha: float,
    negative_sample_rate: float,
    optimizer: str,
    negative_selection_range: int | None,
    negative_sample_scale: float | None,
    negative_sample_scale_adaptation_samples: int,
    self_embedding: bool | None,
    move_other: bool | None,
    good_initialization: bool,
    verbose: bool,
    tqdm_kwds: dict | None,
) -> LayoutContext:
    """Validate and prepare shared state for all layout optimization backends."""
    n_epochs_int = int(n_epochs)
    opt = resolve_optimizer(optimizer)
    self_emb_flag = resolve_self_embedding(head_embedding, tail_embedding, self_embedding)
    move_other_flag = resolve_move_other(head_embedding, tail_embedding, move_other, self_emb_flag)

    n_head = head_embedding.shape[0]
    n_tail = tail_embedding.shape[0]
    if move_other_flag and not self_emb_flag and n_head != n_tail:
        raise ValueError(
            "move_other=True requires self_embedding=True or equal head_embedding and tail_embedding lengths."
        )

    head_arr, tail_arr, weight_arr = prepare_edges(head, tail, weight, n_epochs_int, sort_by_head=(opt != "sgd"))
    seed = extract_seed(rng_state)
    neg_rate = max(0, int(negative_sample_rate))
    k_rep, rep_weights = compute_repulsion_params(head_arr, weight_arr, n_head, neg_rate)
    node_weight_sum = (
        compute_node_weight_sum(head_arr, tail_arr, weight_arr, n_head, move_other_flag)
        if opt == "momentum"
        else np.ones((n_head,), dtype=np.float32)
    )
    alpha_schedule = create_alpha_schedule(opt, n_epochs_int, initial_alpha, good_initialization)
    momentum_schedule = (
        create_momentum_schedule(n_epochs_int) if opt == "momentum" else np.zeros((0,), dtype=np.float32)
    )
    use_hard_neg, window_size, init_neg_scale = compute_negative_selection_params(
        n_tail, negative_selection_range, negative_sample_scale
    )
    adapt_samples = int(negative_sample_scale_adaptation_samples)
    adapt_active = (
        use_hard_neg
        and self_emb_flag
        and adapt_samples > 0
        and negative_sample_scale is None
        and opt != "sgd"
        and n_epochs_int >= 20
        and k_rep > 0
    )

    return LayoutContext(
        optimizer=opt,
        self_embedding=self_emb_flag,
        move_other=move_other_flag,
        head=head_arr,
        tail=tail_arr,
        weight=weight_arr,
        n_head=n_head,
        n_tail=n_tail,
        n_edges=weight_arr.shape[0],
        n_epochs=n_epochs_int,
        seed=seed,
        neg_rate=neg_rate,
        k_rep=k_rep,
        rep_weights=rep_weights,
        node_weight_sum=node_weight_sum,
        alpha_schedule=alpha_schedule,
        momentum_schedule=momentum_schedule,
        use_hard_neg=use_hard_neg,
        window_size=window_size,
        init_neg_scale=init_neg_scale,
        adapt_active=adapt_active,
        adapt_samples=adapt_samples,
        progress_kwds=normalize_tqdm_kwds(verbose, tqdm_kwds),
    )


def adapt_neg_scale_step(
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
    sorted_nodes: np.ndarray | None = None,
) -> tuple[float, float]:
    """Adapt hard-negative repulsion multiplier from a sampled random projection."""
    if sorted_nodes is None:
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
