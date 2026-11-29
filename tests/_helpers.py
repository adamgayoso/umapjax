from importlib.util import find_spec

import numpy as np
from sklearn.neighbors import NearestNeighbors

HAS_JAX = find_spec("jax") is not None
HAS_TORCH = find_spec("torch") is not None
HAS_MLX = find_spec("mlx") is not None and find_spec("mlx.core") is not None

AVAILABLE_LAYOUT_BACKENDS = [
    name for name, available in (("jax", HAS_JAX), ("mx", HAS_MLX), ("torch", HAS_TORCH)) if available
]
AVAILABLE_SPECTRAL_BACKENDS = [*AVAILABLE_LAYOUT_BACKENDS, "scipy"]
AVAILABLE_KNN_BACKENDS = list(AVAILABLE_LAYOUT_BACKENDS)


def compute_overlap(emb1: np.ndarray, emb2: np.ndarray, k: int = 10) -> float:
    """Compute average k-nearest-neighbor overlap fraction between two embeddings."""
    nn1 = NearestNeighbors(n_neighbors=k + 1).fit(emb1)
    nn2 = NearestNeighbors(n_neighbors=k + 1).fit(emb2)

    idx1 = nn1.kneighbors(emb1, return_distance=False)[:, 1:]
    idx2 = nn2.kneighbors(emb2, return_distance=False)[:, 1:]

    overlaps = [len(set(row1) & set(row2)) / k for row1, row2 in zip(idx1, idx2, strict=True)]
    return float(np.mean(overlaps))
