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

* **Modern Force-Accumulating Optimizers (`optimizer="adam"` | `"momentum"` | `"sgd"`):**
  Per-epoch force accumulation on head-sorted edges eliminates per-epoch edge shuffling, gives deterministic embeddings across batches/threads, and handles high `repulsion_strength` cleanly.
* **Hard-Negative Sampling (`negative_selection_range`, default `200_000`):**
  For large datasets (`N > negative_selection_range`), negative samples are drawn from a local window along a randomized 1D projection of the current embedding on device.
* **Recursive Initialization (`init="auto"` | `"recursive"` | `"pca"` | `"spectral"` | `"tswspectral"` | `"random"`):**
  Coarsens the fuzzy graph via label propagation and runs coarse-level layout refinements directly on your chosen `layout_backend`.
* **Optional Accelerator Exact k-NN (`nearest_neighbor_backend="auto"` | `"pynndescent"` | `"rinnd"` | `"jax"` | `"torch"` | `"mx"`):**
  Uses `umap-learn` Stage 1 (`RINND` / `PyNNDescent`) by default, or tiled exact matrix-multiply k-NN on GPU/Apple Silicon for `"euclidean"`, `"sqeuclidean"`, `"cosine"`, and `"manhattan"` metrics.
* **Out-of-sample `transform(X)`:**
  Supports embedding unseen points against a fitted `UmapJax` model with both `umap-learn` search indices and accelerator k-NN.

## Getting started

```python
from typing import Literal
import umapjax

layout_backend: Literal["jax", "mx", "torch"] = "jax"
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

Rather than asynchronous single-edge Hogwild SGD, `umapjax`'s modern `"adam"` and `"momentum"` optimizers pre-sort edges by source vertex, accumulate attractive forces over memory-bounded edge chunks (`batch_size`), compute vertex-decoupled repulsive forces directly in vertex chunks without repulsive scatter-adds, and apply one bias-corrected Adam or momentum step per epoch. Legacy mini-batch weighted SGD remains available via `optimizer="sgd"` or `compatibility_layout=True`.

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
