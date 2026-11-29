"""Benchmark umapjax against umap-learn 0.6 across optimizers, initializers, and backends."""

from __future__ import annotations

import argparse
import time

import numpy as np
import umap
from sklearn.datasets import load_digits, make_blobs
from sklearn.manifold import trustworthiness
from sklearn.neighbors import NearestNeighbors

import umapjax


def knn_preservation(X: np.ndarray, emb: np.ndarray, k: int = 15) -> float:
    """Fraction of k-nearest neighbors in X preserved in emb."""
    _, idx_x = NearestNeighbors(n_neighbors=k + 1).fit(X).kneighbors(X)
    _, idx_e = NearestNeighbors(n_neighbors=k + 1).fit(emb).kneighbors(emb)
    overlaps = [len(set(idx_x[i, 1:]).intersection(idx_e[i, 1:])) / k for i in range(len(X))]
    return float(np.mean(overlaps))


def global_distance_corr(X: np.ndarray, emb: np.ndarray, n_pairs: int = 5000, seed: int = 42) -> float:
    """Pearson correlation of pairwise distances on random point pairs."""
    rng = np.random.default_rng(seed)
    i = rng.integers(0, len(X), size=n_pairs)
    j = rng.integers(0, len(X), size=n_pairs)
    dx = np.linalg.norm(X[i] - X[j], axis=1)
    de = np.linalg.norm(emb[i] - emb[j], axis=1)
    return float(np.corrcoef(dx, de)[0, 1])


def run_benchmark(n_samples: int = 5000, n_features: int = 50, n_epochs: int = 200) -> None:
    """Run timing and embedding-quality benchmarks comparing umap-learn and umapjax."""
    if n_samples <= 1797:
        X = load_digits().data[:n_samples].astype(np.float32)
        dataset_name = f"digits(n={X.shape[0]}, d={X.shape[1]})"
    else:
        X, _ = make_blobs(n_samples=n_samples, n_features=n_features, centers=12, random_state=42)
        X = X.astype(np.float32)
        dataset_name = f"blobs(n={X.shape[0]}, d={X.shape[1]})"

    print(f"\nBenchmarking on {dataset_name}, n_epochs={n_epochs}")
    print(f"{'Model / Config':<44} {'Time (s)':>9} {'kNN-15':>8} {'Trust':>8} {'GlobCorr':>9}")
    print("-" * 82)

    configs: list[tuple[str, object]] = [
        (
            "umap-learn (compat=False, adam, recursive)",
            umap.UMAP(
                n_neighbors=15,
                n_epochs=n_epochs,
                compatibility_layout=False,
                optimizer="adam",
                init="recursive",
                random_state=42,
            ),
        ),
    ]

    for backend in ("jax", "torch", "mx"):
        configs.append(
            (
                f"umapjax ({backend}, adam, recursive, nn={backend})",
                umapjax.UmapJax(
                    n_neighbors=15,
                    n_epochs=n_epochs,
                    optimizer="adam",
                    init="recursive",
                    layout_backend=backend,
                    nearest_neighbor_backend=backend,
                    random_state=42,
                ),
            )
        )

    configs.append(
        (
            "umapjax (jax, momentum, spectral, nn=auto)",
            umapjax.UmapJax(
                n_neighbors=15,
                n_epochs=n_epochs,
                optimizer="momentum",
                init="spectral",
                layout_backend="jax",
                nearest_neighbor_backend="auto",
                random_state=42,
            ),
        )
    )

    for label, model in configs:
        t0 = time.perf_counter()
        emb = model.fit_transform(X)
        elapsed = time.perf_counter() - t0
        knn_p = knn_preservation(X, emb, k=15)
        tw = trustworthiness(X, emb, n_neighbors=15)
        gcorr = global_distance_corr(X, emb)
        print(f"{label:<44} {elapsed:9.3f} {knn_p:8.4f} {tw:8.4f} {gcorr:9.4f}")


def main() -> None:
    """Parse CLI arguments and run benchmarks."""
    parser = argparse.ArgumentParser(description="Benchmark umapjax vs umap-learn 0.6.")
    parser.add_argument("--quick", action="store_true", help="Run a quick 1,000-sample benchmark.")
    parser.add_argument("--n-samples", type=int, default=5000, help="Number of samples.")
    parser.add_argument("--n-features", type=int, default=50, help="Number of features.")
    parser.add_argument("--n-epochs", type=int, default=200, help="Number of epochs.")
    args = parser.parse_args()

    n_samples = 1000 if args.quick else args.n_samples
    n_epochs = 100 if args.quick else args.n_epochs
    run_benchmark(n_samples=n_samples, n_features=args.n_features, n_epochs=n_epochs)


if __name__ == "__main__":
    main()
