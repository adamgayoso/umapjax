"""Initialization strategies for umapjax, deferring core routines to umap-learn."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import scipy.sparse as sp
import umap.umap_ as _umap_mod
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.neighbors import KDTree
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd
from umap.umap_ import noisy_scale_coords

try:
    import umap.label_prop as _umap_lp

    _HAS_LABEL_PROP = True
except ImportError:
    _umap_lp = None
    _HAS_LABEL_PROP = False

INT32_MIN = np.iinfo(np.int32).min + 1
INT32_MAX = np.iinfo(np.int32).max - 1


def rescale_embedding(
    embedding: np.ndarray,
    n_vertices: int,
    gamma: float = 1.0,
    method: str = "isotropic",
    scale_factor: float = 1.0,
    graph: sp.spmatrix | None = None,
) -> np.ndarray:
    """Center and robustly scale initialization coordinates before layout optimization.

    Parameters
    ----------
    embedding
        Initial coordinate array of shape ``(n_samples, n_components)``.
    n_vertices
        Total number of graph vertices used to determine target spread.
    gamma
        Repulsion strength multiplier used in target spread scaling.
    method
        Rescaling mode forwarded to ``umap.umap_._rescale_embedding`` (e.g.,
        ``"isotropic"``).
    scale_factor
        Additional multiplicative scaling factor.
    graph
        Optional fuzzy simplicial set graph forwarded to ``umap-learn``.

    Returns
    -------
    scaled_embedding
        Centered and rescaled float32 coordinate array.
    """
    if hasattr(_umap_mod, "_rescale_embedding"):
        return _umap_mod._rescale_embedding(
            embedding,
            n_vertices,
            gamma,
            method=method,
            scale_factor=scale_factor,
            graph=graph,
        )

    result = np.asarray(embedding, dtype=np.float32).copy(order="C")
    if result.shape[0] == 0:
        return result
    result -= np.mean(result, axis=0)
    target_spread = float(np.log10(max(2, n_vertices)) * 3.0 * np.log2(gamma + 1.0) * scale_factor)
    robust_spread = np.quantile(result, 0.95, axis=0) - np.quantile(result, 0.05, axis=0)
    robust_spread = np.where(robust_spread > 0.0, robust_spread, 1.0)
    characteristic = float(np.exp(np.mean(np.log(robust_spread))))
    result *= np.float32(target_spread / characteristic)
    return result


def pca_layout(
    data: np.ndarray | sp.spmatrix,
    n_components: int,
    random_state: np.random.RandomState,
    max_coord: float = 10.0,
    noise: float = 0.0001,
) -> np.ndarray:
    """Compute a PCA or TruncatedSVD initialization of ``data``.

    Parameters
    ----------
    data
        Input feature matrix (dense NumPy array or SciPy sparse matrix).
    n_components
        Number of embedding dimensions.
    random_state
        Random state used by randomized PCA / TruncatedSVD solvers and noise jitter.
    max_coord
        Maximum coordinate magnitude after rescaling.
    noise
        Standard deviation of Gaussian jitter added after rescaling.

    Returns
    -------
    embedding
        Rescaled ``(n_samples, n_components)`` float32 coordinate array.
    """
    if data is None:
        raise ValueError("data cannot be None when init='pca'")
    n_samples, n_features = data.shape
    if n_features < n_components:
        pad = np.zeros((n_samples, n_components - n_features), dtype=np.float32)
        base = data.toarray() if sp.issparse(data) else np.asarray(data, dtype=np.float32)
        coords = np.hstack([base, pad]).astype(np.float32)
        return noisy_scale_coords(coords, random_state, max_coord=max_coord, noise=noise)

    model = (
        TruncatedSVD(n_components=n_components, random_state=random_state)
        if sp.issparse(data)
        else PCA(n_components=n_components, random_state=random_state)
    )
    coords = model.fit_transform(data).astype(np.float32)
    return noisy_scale_coords(coords, random_state, max_coord=max_coord, noise=noise)


def _scale_anchor(anchor: np.ndarray) -> np.ndarray:
    """Scale an anchor independently by axis into [0, 10]."""
    out = np.asarray(anchor, dtype=np.float32, order="C").copy()
    if out.shape[0] == 0:
        return out
    out -= out.min(axis=0)
    span = out.max(axis=0) - out.min(axis=0)
    span[span == 0.0] = 1.0
    out /= span
    out *= 10.0
    return out


def _procrustes_align(reference: np.ndarray, coords: np.ndarray) -> np.ndarray:
    """Return orthogonal matrix R aligning ``coords`` onto ``reference``."""
    if reference.shape[0] < 2 or coords.shape[0] != reference.shape[0]:
        return np.eye(coords.shape[1], dtype=np.float32)
    if _HAS_LABEL_PROP:
        ref_f = np.ascontiguousarray(reference, dtype=np.float32)
        coords_f = np.ascontiguousarray(coords, dtype=np.float32)
        return _umap_lp.procrustes_align(ref_f, coords_f)
    e1_shift = reference.astype(np.float64) - np.mean(reference, axis=0, dtype=np.float64)
    e2_shift = coords.astype(np.float64) - np.mean(coords, axis=0, dtype=np.float64)
    e1_scale = float(np.sqrt(np.mean(e1_shift * e1_shift)))
    e2_scale = float(np.sqrt(np.mean(e2_shift * e2_shift)))
    if e1_scale == 0.0 or e2_scale == 0.0:
        return np.eye(coords.shape[1], dtype=np.float32)
    u, _, vh = np.linalg.svd((e2_shift / e2_scale).T @ (e1_shift / e1_scale))
    if np.linalg.det(u @ vh) < 0:
        u[:, -1] *= -1
    return (u @ vh).astype(np.float32)


def _build_pca_anchor(
    data: np.ndarray | sp.spmatrix,
    n_components: int,
    random_state: np.random.RandomState,
    method: str = "sampled_pca",
    sample_size: int = 16384,
) -> tuple[np.ndarray, np.ndarray]:
    """Build low-dimensional PCA anchor coordinates and a boolean mask of anchored rows."""
    if _HAS_LABEL_PROP and data.shape[1] >= n_components:
        return _umap_lp._anchor_reference(
            None,
            data,
            n_components,
            method,
            sample_size,
            random_state,
        )

    if method not in ("sampled_pca", "projected_pca", "full_pca"):
        raise ValueError("anchor_method must be 'sampled_pca', 'projected_pca', or 'full_pca'")

    n_samples, n_features = data.shape
    eff_sample = n_samples if method == "full_pca" else min(int(sample_size), n_samples)
    if eff_sample < n_samples:
        sample = np.sort(random_state.choice(n_samples, size=eff_sample, replace=False))
        sample_mask = np.zeros(n_samples, dtype=bool)
        sample_mask[sample] = True
        data_sample = data[sample]
    else:
        sample_mask = np.ones(n_samples, dtype=bool)
        data_sample = data

    if n_features < n_components:
        pad = np.zeros((data_sample.shape[0], n_components - n_features), dtype=np.float32)
        base = data_sample.toarray() if sp.issparse(data_sample) else np.asarray(data_sample, dtype=np.float32)
        return _scale_anchor(np.hstack([base, pad])), sample_mask

    centered_sample = (
        data_sample.toarray() - np.asarray(data_sample.mean(axis=0)).ravel()
        if sp.issparse(data_sample)
        else np.asarray(data_sample, dtype=np.float64) - np.mean(data_sample, axis=0, dtype=np.float64)
    )
    u, singular_values, _ = randomized_svd(
        centered_sample,
        n_components=n_components,
        n_iter=1,
        n_oversamples=8,
        random_state=random_state,
    )
    return _scale_anchor(u * singular_values), sample_mask


def _base_case_layout(
    graph: sp.csr_matrix,
    anchor_data: np.ndarray,
    subset_mask: np.ndarray,
    depth: int,
) -> np.ndarray:
    """Place base-case nodes from PCA anchor coordinates."""
    if _HAS_LABEL_PROP:
        return _umap_lp._base_case_layout(graph, anchor_data, subset_mask, depth)
    result = np.array(anchor_data, dtype=np.float32, copy=True)
    scale = float(np.log10(max(2, result.shape[0])) * 3.0 * np.log2(depth + 1))
    result -= np.mean(result, axis=0)
    spread = np.quantile(result, 0.95, axis=0) - np.quantile(result, 0.05, axis=0)
    spread[spread == 0.0] = 1.0
    result *= np.asarray(scale / spread, dtype=np.float32)
    return result.astype(np.float32)


def coarsen_graph_label_prop(
    graph: sp.spmatrix,
    coarsening_ratio: int = 4,
    random_state: np.random.RandomState | None = None,
    n_iters: int = 15,
) -> tuple[sp.csr_matrix, np.ndarray]:
    """Coarsen a fuzzy graph via label propagation from high-degree hubs.

    Parameters
    ----------
    graph
        Symmetric weighted graph adjacency matrix in sparse format.
    coarsening_ratio
        Target ratio between fine nodes and coarse supernodes.
    random_state
        Optional random state used for tie-breaking and outlier assignment.
    n_iters
        Maximum label propagation iterations.

    Returns
    -------
    coarse_graph
        Normalized coarsened symmetric CSR graph of shape ``(n_coarse, n_coarse)``.
    labels
        Integer cluster assignment array of shape ``(n_fine,)`` mapping each
        fine vertex to a coarse supernode.
    """
    csr = graph.tocsr(copy=True)
    csr.sum_duplicates()
    csr.sort_indices()
    n_nodes = csr.shape[0]
    n_parts = max(2, min(n_nodes // 2, n_nodes // max(2, int(coarsening_ratio))))
    rng = np.random.RandomState() if random_state is None else random_state
    degrees = np.asarray(csr.sum(axis=1)).ravel()

    if _HAS_LABEL_PROP:
        rng_state = rng.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)
        labels = np.full(n_nodes, -1, dtype=np.int32)
        labels = _umap_lp.initialize_labels_from_hubs(labels, n_parts, degrees)
        prev_unlabeled = int(np.sum(labels < 0))
        for i in range(n_iters):
            labels = _umap_lp.label_prop_iteration_share(csr.indptr, csr.indices, csr.data, labels, rng_state, 0.1)
            if i % 5 == 0:
                unlabeled = int(np.sum(labels < 0))
                if unlabeled == 0 or unlabeled == prev_unlabeled:
                    break
                prev_unlabeled = unlabeled
        labels = _umap_lp.label_outliers(csr.indptr, csr.indices, labels, rng_state)
        labels = _umap_lp.remap_labels(labels)
        reduction_map, reduced_graph = _umap_lp._coarsen_graph(csr, labels, remove_diagonal=True)
        layout_graph = _umap_lp._coarse_layout_graph(csr, reduction_map, "transition")
        coarse = _umap_lp._normalised_layout_edges(reduced_graph, layout_graph, "transition").tocsr()
        coarse.setdiag(0.0)
        coarse.eliminate_zeros()
        return coarse.astype(np.float32), labels.astype(np.int32)

    # Vectorized fallback for umap-learn 0.5.x
    hubs = np.argsort(degrees, kind="stable")[-n_parts:]
    labels = np.full(n_nodes, -1, dtype=np.int32)
    labels[hubs] = np.arange(n_parts, dtype=np.int32)

    for _ in range(n_iters):
        labeled_mask = labels >= 0
        if np.all(labeled_mask):
            break
        labeled_nodes = np.flatnonzero(labeled_mask)
        label_mat = sp.csr_matrix(
            (np.ones(labeled_nodes.shape[0], dtype=np.float32), (labeled_nodes, labels[labeled_nodes])),
            shape=(n_nodes, n_parts),
        )
        unlabeled_nodes = np.flatnonzero(~labeled_mask)
        votes = (csr[unlabeled_nodes] @ label_mat).tocsr()
        if votes.nnz == 0:
            break
        row_ids = np.repeat(np.arange(unlabeled_nodes.shape[0], dtype=np.int32), np.diff(votes.indptr))
        order = np.lexsort((-votes.data, row_ids))
        sorted_rows = row_ids[order]
        first_mask = np.concatenate(([True], sorted_rows[1:] != sorted_rows[:-1]))
        labels[unlabeled_nodes[sorted_rows[first_mask]]] = votes.indices[order[first_mask]]

    remaining = np.flatnonzero(labels < 0)
    if remaining.size > 0:
        labels[remaining] = rng.randint(0, n_parts, size=remaining.size, dtype=np.int32)

    _, labels = np.unique(labels, return_inverse=True)
    labels = labels.astype(np.int32)
    actual_parts = int(labels.max()) + 1

    reduction_map = sp.csr_matrix(
        (np.ones(n_nodes, dtype=np.float64), labels, np.arange(n_nodes + 1)),
        shape=(n_nodes, actual_parts),
    )
    summed = (reduction_map.T @ csr.astype(np.float64) @ reduction_map).tocsr()
    summed.setdiag(0.0)
    summed.eliminate_zeros()

    out_weight = np.asarray(summed.sum(axis=1)).ravel()
    inv_out = np.where(out_weight > 0.0, 1.0 / out_weight, 0.0)
    directed = sp.diags(inv_out) @ summed
    coarse = (directed + directed.T - directed.multiply(directed.T)).tocsr()
    coarse.setdiag(0.0)
    coarse.eliminate_zeros()
    if coarse.nnz > 0:
        max_w = float(coarse.data.max())
        if max_w > 0.0:
            coarse.data = (coarse.data / max_w).astype(np.float32)
    return coarse.astype(np.float32), labels


def _expand_coarse_layout(
    graph: sp.csr_matrix,
    labels: np.ndarray,
    coarse_layout: np.ndarray,
    random_state: np.random.RandomState,
    *,
    center_only: bool = False,
) -> np.ndarray:
    """Expand coarse coordinates to fine nodes using neighbor-weighted averaging."""
    if _HAS_LABEL_PROP:
        expanded = _umap_lp._expand_layout(
            graph.indptr,
            graph.indices,
            graph.data,
            labels,
            np.asarray(coarse_layout, dtype=np.float64),
        ).astype(np.float32)
    else:
        own = coarse_layout[labels]
        row_sums = np.asarray(graph.sum(axis=1)).ravel().astype(np.float32)
        inv_deg = np.where(row_sums > 0.0, 1.0 / row_sums, 0.0).astype(np.float32)
        neighbor_avg = (sp.diags(inv_deg) @ graph) @ own
        has_neighbors = (row_sums > 0.0)[:, None]
        expanded = np.where(has_neighbors, 0.5 * (neighbor_avg + own), own).astype(np.float32)

    if center_only:
        return (expanded - np.mean(expanded, axis=0)).astype(np.float32)
    return noisy_scale_coords(expanded, random_state, max_coord=10.0, noise=0.001)


def recursive_init(
    data: np.ndarray | sp.spmatrix | None,
    graph: sp.spmatrix,
    n_components: int,
    random_state: np.random.RandomState,
    optimize_layout_fn: Callable,
    spectral_fn: Callable,
    a: float,
    b: float,
    gamma: float = 1.0,
    initial_alpha: float = 1.0,
    negative_sample_rate: int = 5,
    n_epochs: int = 200,
    metric: str | Callable = "euclidean",
    metric_kwds: dict | None = None,
    coarsening_ratio: int = 4,
    recursive_init_kwds: dict[str, Any] | None = None,
    optimizer: str = "adam",
    negative_selection_range: int | None = 200_000,
    batch_size: int | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Recursively coarsen ``graph`` via label propagation and refine coarse layouts on accelerator.

    Parameters
    ----------
    data
        Source feature matrix (optional if PCA anchoring is skipped).
    graph
        Fuzzy simplicial set graph to initialize coordinates for.
    n_components
        Target embedding dimensionality.
    random_state
        ``numpy.random.RandomState`` instance.
    optimize_layout_fn
        Backend ``optimize_layout_euclidean`` callable used for coarse refinement.
    spectral_fn
        Backend ``spectral_layout`` callable used for base-case spectral embedding.
    a
        UMAP curve parameter ``a``.
    b
        UMAP curve parameter ``b``.
    gamma
        Repulsion strength weight (accepted for signature uniformity).
    initial_alpha
        Initial learning rate (accepted for signature uniformity).
    negative_sample_rate
        Negative sample rate (accepted for signature uniformity).
    n_epochs
        Nominal epoch budget (accepted for signature uniformity).
    metric
        Distance metric name or callable.
    metric_kwds
        Keyword arguments for ``metric``.
    coarsening_ratio
        Target graph coarsening factor per recursive level.
    recursive_init_kwds
        Optional configuration overrides (such as ``base_init_threshold``,
        ``n_embedding_epochs``, ``curve_schedule``, ``pca_anchor``).
    optimizer
        Optimizer passed to ``optimize_layout_fn`` at coarse levels.
    negative_selection_range
        Hard-negative projection window passed to ``optimize_layout_fn``.
    batch_size
        Batch size passed to ``optimize_layout_fn``.
    device
        Target compute device override.

    Returns
    -------
    embedding
        Initialized ``(n_samples, n_components)`` float32 coordinate array.
    """
    del gamma, initial_alpha, negative_sample_rate, n_epochs
    kwds = dict(recursive_init_kwds) if recursive_init_kwds is not None else {}
    base_threshold = max(int(kwds.get("base_init_threshold", 1024)), n_components + 2)
    base_epochs = int(kwds.get("n_embedding_epochs", 50))
    curve_schedule = kwds.get("curve_schedule", "strong_to_one")
    coarse_repulsion = float(kwds.get("recursive_repulsion_strength", 4.0))
    coarse_neg_rate = int(kwds.get("recursive_negative_sample_rate", 1))
    range_mode = kwds.get("recursive_negative_selection_range_mode", "scaled_coarse")
    range_scale = float(kwds.get("recursive_negative_selection_range_scale", 0.5))
    anchor_method = kwds.get("anchor_method", "sampled_pca")
    anchor_sample_size = int(kwds.get("anchor_sample_size", 16384))

    csr = graph.tocsr()
    n_nodes = csr.shape[0]

    def _next_ab(cur_a: float, cur_b: float) -> tuple[float, float]:
        if curve_schedule == "strong_to_one":
            return float(np.power(cur_a, 0.25)), float(np.power(cur_b, 0.25))
        return cur_a, cur_b

    anchor_top, mask_top = (
        _build_pca_anchor(
            data,
            n_components=n_components,
            random_state=random_state,
            method=anchor_method,
            sample_size=anchor_sample_size,
        )
        if data is not None
        else (None, None)
    )

    def _spectral_base(cur_graph: sp.csr_matrix) -> np.ndarray:
        if cur_graph.nnz > 0:
            coords = spectral_fn(
                None,
                cur_graph,
                n_components,
                random_state,
                metric=metric,
                metric_kwds=metric_kwds,
            )
            return noisy_scale_coords(coords, random_state, max_coord=10.0, noise=0.0001)
        return random_state.uniform(-10.0, 10.0, size=(cur_graph.shape[0], n_components)).astype(np.float32)

    def _recurse(
        cur_graph: sp.csr_matrix,
        cur_anchor: np.ndarray | None,
        cur_mask: np.ndarray | None,
        cur_a: float,
        cur_b: float,
        level_epochs: int,
        depth: int,
    ) -> np.ndarray:
        if cur_graph.shape[0] <= base_threshold:
            if cur_anchor is not None and cur_mask is not None and np.any(cur_mask):
                return _base_case_layout(cur_graph, cur_anchor, cur_mask, depth)
            return _spectral_base(cur_graph)

        coarse_graph, labels = coarsen_graph_label_prop(
            cur_graph,
            coarsening_ratio=coarsening_ratio,
            random_state=random_state,
        )
        n_coarse = coarse_graph.shape[0]
        if n_coarse >= int(0.85 * cur_graph.shape[0]) or n_coarse < max(4, n_components + 2):
            if cur_anchor is not None and cur_mask is not None and np.any(cur_mask):
                return _base_case_layout(cur_graph, cur_anchor, cur_mask, depth)
            return _spectral_base(cur_graph)

        if cur_anchor is not None and cur_mask is not None:
            red_map = sp.csr_matrix(
                (np.ones(cur_graph.shape[0], dtype=np.float64), labels, np.arange(cur_graph.shape[0] + 1)),
                shape=(cur_graph.shape[0], n_coarse),
            )
            if not np.all(cur_mask):
                sampled_map = red_map[cur_mask]
                next_mask = np.asarray(sampled_map.sum(axis=0)).ravel() > 0
                norm_map = normalize(sampled_map, axis=0, norm="l1")
                next_anchor = (norm_map.T @ cur_anchor).astype(np.float32)[next_mask]
            else:
                norm_map = normalize(red_map, axis=0, norm="l1")
                next_anchor = (norm_map.T @ cur_anchor).astype(np.float32)
                next_mask = np.ones(n_coarse, dtype=bool)
        else:
            next_anchor, next_mask = None, None

        next_a, next_b = _next_ab(cur_a, cur_b)
        coarse_init = _recurse(
            coarse_graph,
            next_anchor,
            next_mask,
            next_a,
            next_b,
            int(round(level_epochs * np.sqrt(2.0))),
            depth + 1,
        )

        coo = coarse_graph.tocoo()
        if coo.nnz > 0:
            if range_mode == "coarse_n":
                coarse_neg_range = n_coarse
            elif range_mode == "fixed_200k":
                coarse_neg_range = 200_000 if negative_selection_range is None else negative_selection_range
            else:
                coarse_neg_range = max(2, min(n_coarse, int(round(range_scale * n_coarse))))

            good_coarse_init = (n_coarse // max(2, coarsening_ratio)) > base_threshold
            rng_state = random_state.randint(INT32_MIN, INT32_MAX, 3).astype(np.int64)
            coarse_layout = optimize_layout_fn(
                head_embedding=coarse_init,
                tail_embedding=coarse_init,
                head=coo.row,
                tail=coo.col,
                weight=coo.data,
                n_epochs=level_epochs,
                a=cur_a,
                b=cur_b,
                rng_state=rng_state,
                gamma=coarse_repulsion,
                initial_alpha=0.5,
                negative_sample_rate=max(1, coarse_neg_rate),
                verbose=False,
                batch_size=batch_size,
                optimizer=optimizer if optimizer != "sgd" else "adam",
                negative_selection_range=coarse_neg_range,
                self_embedding=True,
                move_other=False,
                good_initialization=good_coarse_init,
                device=device,
            )
        else:
            coarse_layout = coarse_init

        if cur_anchor is not None and cur_mask is not None and np.any(cur_mask):
            expanded = _expand_coarse_layout(cur_graph, labels, coarse_layout, random_state, center_only=True)
            rotation = _procrustes_align(cur_anchor, expanded[cur_mask])
            return (expanded @ rotation).astype(np.float32)

        return _expand_coarse_layout(cur_graph, labels, coarse_layout, random_state)

    init_a, init_b = _next_ab(a, b)
    if n_nodes <= base_threshold:
        if anchor_top is not None and mask_top is not None and np.any(mask_top):
            return _base_case_layout(csr, anchor_top, mask_top, depth=1)
        return _spectral_base(csr)

    return _recurse(csr, anchor_top, mask_top, init_a, init_b, base_epochs, depth=1)


def initialize_embedding(
    data: np.ndarray | sp.spmatrix | None,
    graph: sp.spmatrix,
    n_components: int,
    init: str | np.ndarray,
    random_state: np.random.RandomState,
    spectral_fn: Callable,
    optimize_layout_fn: Callable,
    a: float,
    b: float,
    gamma: float,
    initial_alpha: float,
    negative_sample_rate: int,
    n_epochs: int,
    metric: str | Callable,
    metric_kwds: dict | None,
    compatibility_layout: bool = False,
    recursive_coarsening_ratio: int = 4,
    recursive_init_kwds: dict[str, Any] | None = None,
    optimizer: str = "adam",
    negative_selection_range: int | None = 200_000,
    batch_size: int | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Resolve and compute the initial low-dimensional embedding.

    Parameters
    ----------
    data
        Source feature matrix (required for ``"pca"`` and PCA anchoring in ``"recursive"``).
    graph
        Fuzzy simplicial set graph.
    n_components
        Target embedding dimensionality.
    init
        Initialization mode (``"auto"``, ``"recursive"``, ``"spectral"``,
        ``"tswspectral"``, ``"pca"``, ``"random"``) or custom coordinate array.
    random_state
        ``numpy.random.RandomState`` instance.
    spectral_fn
        Backend ``spectral_layout`` callable.
    optimize_layout_fn
        Backend ``optimize_layout_euclidean`` callable.
    a
        UMAP curve parameter ``a``.
    b
        UMAP curve parameter ``b``.
    gamma
        Repulsion strength weight.
    initial_alpha
        Initial learning rate.
    negative_sample_rate
        Negative samples per positive edge.
    n_epochs
        Optimization epoch count.
    metric
        High-dimensional distance metric.
    metric_kwds
        Keyword arguments for ``metric``.
    compatibility_layout
        Whether legacy UMAP 0.5 compatibility mode is enabled (determines
        resolution of ``init="auto"``).
    recursive_coarsening_ratio
        Target coarsening ratio for ``init="recursive"``.
    recursive_init_kwds
        Extra configuration dictionary for ``recursive_init``.
    optimizer
        Optimizer name forwarded to ``recursive_init``.
    negative_selection_range
        Hard-negative projection range forwarded to ``recursive_init``.
    batch_size
        Batch size forwarded to ``recursive_init``.
    device
        Target compute device override.

    Returns
    -------
    initial_embedding
        Centered float32 array of shape ``(n_samples, n_components)``.
    """
    if isinstance(init, str):
        resolved_init = init
        if resolved_init == "auto":
            resolved_init = "spectral" if compatibility_layout else "recursive"

        if resolved_init == "random":
            return random_state.uniform(low=-10.0, high=10.0, size=(graph.shape[0], n_components)).astype(np.float32)

        if resolved_init == "pca":
            return pca_layout(data, n_components, random_state, max_coord=10.0, noise=0.0001)

        if resolved_init in ("spectral", "tswspectral"):
            initialisation = spectral_fn(
                data,
                graph,
                n_components,
                random_state,
                metric=metric,
                metric_kwds=metric_kwds,
            )
            return noisy_scale_coords(initialisation, random_state, max_coord=10.0, noise=0.0001)

        if resolved_init == "recursive":
            return recursive_init(
                data=data,
                graph=graph,
                n_components=n_components,
                random_state=random_state,
                optimize_layout_fn=optimize_layout_fn,
                spectral_fn=spectral_fn,
                a=a,
                b=b,
                gamma=gamma,
                initial_alpha=initial_alpha,
                negative_sample_rate=negative_sample_rate,
                n_epochs=n_epochs,
                metric=metric,
                metric_kwds=metric_kwds,
                coarsening_ratio=recursive_coarsening_ratio,
                recursive_init_kwds=recursive_init_kwds,
                optimizer=optimizer,
                negative_selection_range=negative_selection_range,
                batch_size=batch_size,
                device=device,
            )

        raise ValueError(
            f"Unknown init={init!r}. Must be one of 'auto', 'recursive', 'spectral', "
            "'tswspectral', 'pca', 'random', or a 2D array."
        )

    init_data = np.asarray(init, dtype=np.float32)
    if init_data.ndim != 2 or init_data.shape[1] != n_components:
        raise ValueError(f"init array must have shape (n_samples, {n_components}), got {init_data.shape}")
    if np.unique(init_data, axis=0).shape[0] < init_data.shape[0]:
        tree = KDTree(init_data)
        dist, _ = tree.query(init_data, k=2)
        nndist = float(np.mean(dist[:, 1]))
        return (init_data + random_state.normal(scale=0.001 * nndist, size=init_data.shape).astype(np.float32)).astype(
            np.float32
        )
    return init_data.copy()
