# umapjax

[![Tests][badge-tests]][tests]

[badge-tests]: https://img.shields.io/github/actions/workflow/status/adamgayoso/umapjax/test.yaml?branch=main

UMAP, accelerated with JAX, PyTorch, and MLX — aligned with the `umap-learn` 0.6 pipeline.

`umapjax` inherits the API of [umap-learn](https://umap-learn.readthedocs.io/en/latest/). The `UmapJax` class is a drop-in replacement for `umap.UMAP`, with a few key differences:

1. `umapjax` does not support `densmap` yet.
2. `umapjax` does not support `output_metric` other than `euclidean`.

This package implements the following accelerator backends across layout optimization, initialization, spectral embedding, and optional exact k-NN search:

1. `jax` (JAX — CPU/GPU/TPU)
2. `torch` (PyTorch — CUDA/MPS/CPU)
3. `mx` (MLX — Apple Silicon Unified Memory / CPU)

## What's new (UMAP 0.6 pipeline parity)

- **Modern Force-Accumulating Optimizers (`optimizer="adam"` | `"momentum"` | `"sgd"`):**
  Per-epoch force accumulation on head-sorted edges eliminates per-epoch edge shuffling, gives deterministic embeddings across batches/threads, and handles high `repulsion_strength` cleanly.
- **Hard-Negative Sampling (`negative_selection_range`, default `200_000`):**
  For large datasets (`N > negative_selection_range`), negative samples are drawn from a local window along a randomized 1D projection of the current embedding on device.
- **Recursive Initialization (`init="auto"` | `"recursive"` | `"pca"` | `"spectral"` | `"tswspectral"` | `"random"`):**
  Coarsens the fuzzy graph via label propagation and runs coarse-level layout refinements directly on your chosen `layout_backend`.
- **Optional Accelerator Exact k-NN (`nearest_neighbor_backend="auto"` | `"pynndescent"` | `"rinnd"` | `"jax"` | `"torch"` | `"mx"`):**
  Uses `umap-learn` Stage 1 (`RINND` / `PyNNDescent`) by default, or tiled exact matrix-multiply k-NN on GPU/Apple Silicon for `"euclidean"`, `"sqeuclidean"`, `"cosine"`, and `"manhattan"` metrics.
- **Out-of-sample `transform(X)`:**
  Supports embedding unseen points against a fitted `UmapJax` model with both `umap-learn` search indices and accelerator k-NN.

## Getting started

```python
from typing import Literal
import umapjax

layout_backend: Literal["auto", "jax", "mx", "torch"] = "auto"
spectral_backend: Literal["jax", "mx", "torch", "scipy"] = "scipy"
nearest_neighbor_backend: Literal["auto", "pynndescent", "rinnd", "jax", "mx", "torch"] = "auto"

model = umapjax.UmapJax(
    n_neighbors=15,
    optimizer="adam",
    init="auto",  # resolves to 'recursive' (modern) or 'spectral' (compatibility_layout=True)
    layout_backend=layout_backend,
    spectral_backend=spectral_backend,
    nearest_neighbor_backend=nearest_neighbor_backend,
    device=None,  # e.g. 'cuda', 'mps', 'cpu' for torch
)
embedding = model.fit_transform(X_train)
test_embedding = model.transform(X_test)
```

For `torch`, `umapjax` automatically selects `cuda`, then Apple Silicon `mps`, then `cpu` (or uses `device="..."` / `umapjax.layouts.torch.TORCH_DEVICE`).

## Implementation details

`umapjax` is designed to be faithful to the `umap-learn` 0.6 algorithm while vectorizing the compute-heavy stages for GPUs, TPUs, and Apple Silicon. Wherever CPU-side logic is already fast and exact, `umapjax` delegates directly to `umap-learn`:

| Pipeline stage                                     | `umap-learn` 0.6                                                                                                             | `umapjax`                                                                                                                                                                                                                                   |
| -------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Stage 1: k-NN & fuzzy graph**                    | `RINND` / `PyNNDescent` + `smooth_knn_dist` + `compute_membership_strengths`                                                 | Identical by default (`nearest_neighbor_backend="auto"`). Optional `"jax"`/`"torch"`/`"mx"` backends use tiled exact k-NN and still delegate fuzzy membership strengths to `umap-learn`.                                                    |
| **Initialization (`init="auto"` / `"recursive"`)** | `umap.label_prop` graph coarsening, PCA anchoring + Procrustes alignment, coarse layout refinement, and `_rescale_embedding` | Delegates graph coarsening, hub/outlier labeling, layout expansion, PCA anchoring/Procrustes, and rescaling directly to `umap-learn` 0.6 (with NumPy fallbacks on 0.5.x), while running coarse layout refinements on your `layout_backend`. |
| **Multi-component spectral layout**                | `umap.spectral.component_layout` + LOBPCG / ARPACK                                                                           | Delegates `component_layout` to `umap-learn`, with dense `eigh` / LOBPCG on `spectral_backend`.                                                                                                                                             |
| **Schedules & adaptive repulsion**                 | `_create_alpha_schedule` and `_sample_negative_force_ratio`                                                                  | Delegates both directly to `umap.layouts`.                                                                                                                                                                                                  |
| **Layout optimization (`"adam"` / `"momentum"`)**  | Per-epoch force accumulation on CPU with `epochs_per_sample` edge thinning and per-edge negative sampling                    | Per-epoch force accumulation on device using continuous edge weights and vertex-decoupled repulsion (details below). Legacy mini-batch SGD remains available via `optimizer="sgd"` or `compatibility_layout=True`.                          |
| **Hard-negative sampling**                         | Random 1D projection + local window (`negative_selection_range`)                                                             | Same random 1D projection window algorithm, executed on device with an `O(N)` inverse permutation for vertex ranks.                                                                                                                         |

### Intentional differences from `umap-learn` 0.6

1. **Continuous edge weights instead of `epochs_per_sample` thinning:** Rather than skipping weak edges on some epochs with integer `epochs_per_sample` counters (which creates irregular, variable-length work per epoch on accelerators), `umapjax` processes all retained edges every epoch weighted by their normalized membership strength `w / max(w)` — the exact expected value of `umap-learn`'s sampling schedule.
2. **Two-pass vertex-decoupled repulsion:** Instead of looping over negative samples per edge, `umapjax` splits each epoch into:
    - **Pass 1 (attractive):** Accumulates attractive forces over head-sorted edges in memory-bounded chunks (`batch_size`).
    - **Pass 2 (repulsive):** Samples negative targets directly per vertex chunk (weighted by each vertex's outgoing edge weight sum), eliminating repulsive scatter-adds and improving GPU/Metal throughput.
3. **Device PRNGs and `float32` arithmetic:** Each backend uses its native PRNG (`jax.random`, `torch.Generator`, `mlx.core.random`) in `float32`. Coordinates are therefore not bit-for-bit identical to CPU `umap-learn`, but produce statistically equivalent embeddings (matching `umap-learn` 0.6 on k-NN preservation, trustworthiness, and global distance correlation in `benchmarks/benchmark_umap06.py`).

## Installation

You need Python 3.11 or newer installed on your system. If you don't have Python installed, we recommend installing [uv][].

Install `umapjax` with your preferred backend(s):

```bash
pip install "umapjax[jax]"
pip install "umapjax[torch]"
pip install "umapjax[mlx]"
pip install "umapjax[all]"
```

To install with `rinnd` for faster CPU approximate nearest neighbors under `umap-learn>=0.6`:

```bash
pip install "umapjax[jax,rinnd]"
```

## Contact

If you found a bug, please use the [issue tracker][].

## Citation

> t.b.a

[uv]: https://github.com/astral-sh/uv
[issue tracker]: https://github.com/adamgayoso/umapjax/issues
[tests]: https://github.com/adamgayoso/umapjax/actions/workflows/test.yaml
