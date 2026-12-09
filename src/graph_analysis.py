"""Build the adjacency, Laplacian and normalized affinity matrices."""

from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, diags
from scipy.sparse.csgraph import connected_components

from src.data_loader import load_edge_list


def build_adjacency(edges, nodes):
    # Map node IDs to 0..n-1 matrix indices.
    indices = np.searchsorted(nodes, edges)
    row, col = indices.T

    A = csr_matrix(
        (np.ones(len(edges)), (row, col)),
        shape=(len(nodes), len(nodes))
    )

    # Symmetrize and remove duplicate weights.
    A = A.maximum(A.T)
    A.data[:] = 1
    A.setdiag(0)
    A.eliminate_zeros()

    return A


def build_matrices(A):
    degrees = np.asarray(A.sum(axis=1)).ravel()
    D = diags(degrees)
    # Unnormalized Laplacian L = D - A.
    L = D - A

    # Avoid division by zero for isolated nodes.
    inv_sqrt = np.divide(
        1.0, np.sqrt(degrees),
        out=np.zeros_like(degrees),
        where=degrees > 0
    )

    D_inv = diags(inv_sqrt)
    # NJW normalized affinity S = D^(-1/2) A D^(-1/2).
    S = D_inv @ A @ D_inv

    return D, L, S, degrees


def analyze_graph(file_path):
    _, edges, nodes = load_edge_list(file_path)
    A = build_adjacency(edges, nodes)
    D, L, S, degrees = build_matrices(A)

    n = len(nodes)
    m = A.nnz // 2
    count, labels = connected_components(A, directed=False)

    print(f"\nDataset: {Path(file_path).name}")
    print(f"Nodes: {n}")
    print(f"Edges: {m}")
    print(f"Density: {m / (n * (n - 1) / 2):.6f}")
    print(f"Degree range: {degrees.min():.0f}-{degrees.max():.0f}")
    print(f"Average degree: {degrees.mean():.4f}")
    print(f"Connected components: {count}")
    print(f"Component sizes: {np.bincount(labels)}")

    # Sanity checks on the constructed matrices.
    assert (A != A.T).nnz == 0
    assert np.all(A.diagonal() == 0)
    assert np.allclose(L.sum(axis=1), 0)
    assert np.allclose((S - S.T).data, 0)
    assert np.isclose(degrees.sum(), 2 * m)

    print("Matrix validation: PASSED")

    return nodes, A, D, L, S


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"

    for filename in ("example1.dat", "example2.dat"):
        analyze_graph(data_dir / filename)
