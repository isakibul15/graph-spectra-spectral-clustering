import numpy as np
from pathlib import Path


def load_edge_list(file_path):
    """
    Load a comma-separated graph edge list.

    The first two columns represent the source
    and destination nodes.
    """

    file_path = Path(file_path)

    if not file_path.exists():
        raise FileNotFoundError(
            f"Dataset not found: {file_path}"
        )

    data = np.loadtxt(
        file_path,
        delimiter=",",
        dtype=int,
        ndmin=2
    )

    if data.shape[1] < 2:
        raise ValueError(
            "The dataset must contain at least two columns."
        )

    # Extract the first two columns
    edges = data[:, :2]

    # Identify all unique nodes
    nodes = np.unique(edges)

    return data, edges, nodes


def inspect_dataset(file_path):
    """
    Display basic information about the dataset.
    """

    data, edges, nodes = load_edge_list(file_path)

    # Remove identical edge entries
    unique_edges = np.unique(edges, axis=0)

    # Count duplicate entries
    duplicates = len(edges) - len(unique_edges)

    # Count self-loops
    self_loops = np.sum(edges[:, 0] == edges[:, 1])

    # Convert edges to undirected form
    undirected_edges = np.sort(edges, axis=1)

    # Remove duplicate undirected connections
    undirected_edges = np.unique(
        undirected_edges,
        axis=0
    )

    print("\n" + "=" * 50)
    print(f"Dataset: {Path(file_path).name}")
    print("=" * 50)

    print(f"Total rows             : {len(data)}")
    print(f"Number of columns      : {data.shape[1]}")
    print(f"Number of nodes        : {len(nodes)}")
    print(f"Minimum node ID        : {nodes.min()}")
    print(f"Maximum node ID        : {nodes.max()}")
    print(f"Unique ordered edges   : {len(unique_edges)}")
    print(f"Duplicate rows         : {duplicates}")
    print(f"Unique undirected edges: {len(undirected_edges)}")
    print(f"Self-loops             : {self_loops}")

    if data.shape[1] > 2:
        print(
            f"Third column values    : "
            f"{np.unique(data[:, 2])}"
        )

    print("\nFirst 5 rows:")
    print(data[:5])

    return data, edges, nodes


# Test the data loading module independently
if __name__ == "__main__":

    project_root = Path(__file__).resolve().parents[1]

    dataset1 = project_root / "data" / "example1.dat"
    dataset2 = project_root / "data" / "example2.dat"

    inspect_dataset(dataset1)
    inspect_dataset(dataset2)
