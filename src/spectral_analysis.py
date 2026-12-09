"""Eigen-decomposition, Fiedler vector and choice of K."""

from pathlib import Path

import numpy as np
from scipy.linalg import eigh
from scipy.sparse.linalg import eigsh

from src.graph_analysis import analyze_graph


def eigenpairs(matrix, count=11, largest=False):
    """Return the `count` smallest (or largest) eigenpairs, sorted."""
    n = matrix.shape[0]
    count = min(count, n)

    # Dense solver reliably handles repeated eigenvalues.
    if n <= 500 or count == n:
        values, vectors = eigh(matrix.toarray())
    else:
        values, vectors = eigsh(
            matrix, k=count,
            which="LA" if largest else "SA",
            tol=1e-10
        )

    order = np.argsort(values)
    if largest:
        order = order[::-1]

    order = order[:count]
    return values[order], vectors[:, order]


def estimate_clusters(eigenvalues):
    # Eigengap heuristic: K is where the drop between eigenvalues is largest.
    gaps = eigenvalues[:-1] - eigenvalues[1:]
    return int(np.argmax(gaps) + 1), gaps


def analyze_spectrum(L, S):
    lap_values, lap_vectors = eigenpairs(L)
    aff_values, aff_vectors = eigenpairs(S, largest=True)

    # Number of zero Laplacian eigenvalues = number of connected components.
    components = np.count_nonzero(
        np.isclose(lap_values, 0, atol=1e-8)
    )

    k, gaps = estimate_clusters(aff_values)
    # Fiedler vector: eigenvector of the second smallest Laplacian eigenvalue.
    fiedler = lap_vectors[:, 1]

    print("\nLaplacian eigenvalues:")
    print(np.round(lap_values, 6))

    print("\nNormalized affinity eigenvalues:")
    print(np.round(aff_values, 6))

    print("\nEigengaps:")
    print(np.round(gaps, 6))

    print(f"\nZero eigenvalues found: {components}")
    print(f"Suggested K: {k}")

    assert np.allclose(L @ fiedler, lap_values[1] * fiedler)
    assert np.allclose(S @ aff_vectors, aff_vectors * aff_values)

    print("Eigenpair validation: PASSED")

    return lap_values, fiedler, aff_values, aff_vectors, k


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"

    for filename in ("example1.dat", "example2.dat"):
        _, _, _, L, S = analyze_graph(data_dir / filename)
        analyze_spectrum(L, S)
