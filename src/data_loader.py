"""Load comma-separated edge lists."""

from pathlib import Path

import numpy as np


def load_edge_list(file_path):
    data = np.loadtxt(file_path, delimiter=",", dtype=int, ndmin=2)

    if data.size == 0 or data.shape[1] < 2:
        raise ValueError(f"Invalid edge list: {file_path}")

    # Only the first two columns (source, target) are used.
    edges = data[:, :2]
    return data, edges, np.unique(edges)


def inspect_dataset(file_path):
    """Print basic statistics of the raw edge list."""
    data, edges, nodes = load_edge_list(file_path)

    ordered = np.unique(edges, axis=0)
    undirected = np.unique(np.sort(edges, axis=1), axis=0)

    print(f"\nDataset: {Path(file_path).name}")
    print(f"Rows: {len(data)}")
    print(f"Columns: {data.shape[1]}")
    print(f"Nodes: {len(nodes)}")
    print(f"Node ID range: {nodes.min()}-{nodes.max()}")
    print(f"Unique ordered edges: {len(ordered)}")
    print(f"Duplicate rows: {len(edges) - len(ordered)}")
    print(f"Unique undirected edges: {len(undirected)}")
    print(f"Self-loops: {np.count_nonzero(edges[:, 0] == edges[:, 1])}")

    if data.shape[1] > 2:
        print(f"Third column values: {np.unique(data[:, 2])}")

    return data, edges, nodes


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"

    for filename in ("example1.dat", "example2.dat"):
        inspect_dataset(data_dir / filename)
