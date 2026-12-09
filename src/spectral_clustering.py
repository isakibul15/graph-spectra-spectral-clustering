"""NJW clustering step and evaluation of the result."""

from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score
from scipy.sparse.csgraph import connected_components

from src.graph_analysis import analyze_graph
from src.spectral_analysis import analyze_spectrum


def spectral_clustering(eigenvectors, k):
    # X: top-k eigenvectors of S as columns.
    X = eigenvectors[:, :k]
    norms = np.linalg.norm(X, axis=1, keepdims=True)

    if np.any(norms < 1e-12):
        raise ValueError("Spectral embedding contains zero-norm rows.")

    # NJW row normalization.
    Y = X / norms

    # Cluster the rows of Y; row i is the label of node i.
    model = KMeans(n_clusters=k, n_init=20, random_state=42)
    labels = model.fit_predict(Y)

    assert np.allclose(np.linalg.norm(Y, axis=1), 1)
    assert len(np.unique(labels)) == k

    return labels, Y


def evaluate_clustering(A, labels):
    # Edges whose endpoints fall in different clusters (each counted twice).
    row, col = A.nonzero()
    cut_edges = np.count_nonzero(labels[row] != labels[col]) // 2

    print("\nClustering results:")
    print(f"Cluster sizes: {np.bincount(labels)}")
    print(f"Inter-cluster edges: {cut_edges}")
    print(f"Intra-cluster edges: {A.nnz // 2 - cut_edges}")
    print(f"Edge cut ratio: {cut_edges / (A.nnz // 2):.4f}")

    count, components = connected_components(A, directed=False)

    # For disconnected graphs, compare clusters with connected components.
    if count > 1:
        ari = adjusted_rand_score(components, labels)
        print(f"Component agreement (ARI): {ari:.4f}")


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"

    for filename in ("example1.dat", "example2.dat"):
        nodes, A, _, L, S = analyze_graph(data_dir / filename)
        _, _, _, eigenvectors, k = analyze_spectrum(L, S)

        labels, embedding = spectral_clustering(eigenvectors, k)
        evaluate_clustering(A, labels)
