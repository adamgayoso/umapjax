# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog][],
and this project adheres to [Semantic Versioning][].

[keep a changelog]: https://keepachangelog.com/en/1.0.0/
[semantic versioning]: https://semver.org/spec/v2.0.0.html

## [0.2.0]

### Added

- UMAP 0.6 feature parity: `optimizer` (`"adam"`, `"momentum"`, `"sgd"`, `"compatibility"`), `compatibility_layout`, `init="auto" | "recursive" | "pca"`, label-propagation recursive initialization, random-projection hard-negative sampling, and adaptive negative sample scaling.
- `transform()` out-of-sample embedding support across JAX, PyTorch, and MLX backends (`move_other=False`, `self_embedding`).
- Stage 1 exact accelerator k-NN search (`nearest_neighbor_backend`) across JAX, PyTorch, and MLX, plus `umap-learn` fuzzy simplicial set delegation.

### Changed

- Vertex-decoupled repulsion optimization, $O(N)$ inverse permutation for hard-negative ranks, compiled MLX optimizer steps, and shared `umap-learn` helpers across spectral, initialization, k-NN, and layout modules.
- Made `jax`/`jaxlib` optional extras (`umapjax[jax]`, `umapjax[torch]`, `umapjax[mlx]`, `umapjax[all]`) and defaulted `layout_backend="auto"` to select the first installed backend.

## [0.1.0]

### Added

- Multiple backends for layout and spectral initialization, improved API. See README for usage.

## [0.0.3]

### Added

-   Add `spectral_jax` argument to `UmapJax`, which defaults to `True` and uses jax for spectral layout when `init="spectral"`, the default for `UmapJax`.

## [0.0.2]

### Added

-   Add `move_other` argument to `optimize_layout_euclidean`.

### Changed

-   Optimization now updates the tail embedding in the attractive force calculation.

## [0.0.1]

### Added

-   Initial release
