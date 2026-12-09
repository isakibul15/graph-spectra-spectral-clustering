"""Plots of spectra, Fiedler vector, adjacency matrices and communities."""

from pathlib import Path

import matplotlib.pyplot as plt
import networkx as nx
import numpy as np

from src.graph_analysis import analyze_graph
from src.spectral_analysis import analyze_spectrum
from src.spectral_clustering import spectral_clustering


def save_figure(fig, path):
    fig.savefig(path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_spectrum(lap_values, aff_values, k, output):
    for values, name, ylabel in (
        (lap_values, "laplacian", "Laplacian eigenvalue"),
        (aff_values, "affinity", "Normalized affinity eigenvalue")
    ):
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(np.arange(1, len(values) + 1), values, "o-")

        # Mark the chosen K on the affinity spectrum.
        if name == "affinity":
            ax.axvline(k + 0.5, linestyle="--", label=f"K = {k}")
            ax.legend()

        ax.set(xlabel="Eigenvalue index", ylabel=ylabel)
        ax.set_xticks(np.arange(1, len(values) + 1))
        ax.grid(alpha=0.25)

        save_figure(fig, output / f"{name}_spectrum.png")


def plot_fiedler(fiedler, output):
    fig, ax = plt.subplots(figsize=(7, 4))

    # Sorted entries; jumps indicate cluster boundaries.
    ax.plot(np.sort(fiedler))
    ax.axhline(0, color="gray", linestyle="--")
    ax.set(
        xlabel="Sorted node index",
        ylabel="Fiedler vector entry"
    )

    save_figure(fig, output / "fiedler_vector.png")


def plot_adjacency(A, labels, output):
    # Group nodes by their assigned cluster.
    order = np.argsort(labels, kind="stable")
    reordered = A[order][:, order]

    fig, axes = plt.subplots(1, 2, figsize=(10, 5))

    axes[0].spy(A, markersize=1)
    axes[0].set_title("Original adjacency")

    axes[1].spy(reordered, markersize=1)
    axes[1].set_title("Clustered adjacency")

    save_figure(fig, output / "adjacency_matrices.png")

def plot_graph(A, labels, output):
    G = nx.from_scipy_sparse_array(A)
    pos = nx.spring_layout(G, seed=42)

    fig, ax = plt.subplots(figsize=(8, 6))

    nx.draw_networkx_edges(
        G, pos, width=0.4, alpha=0.2, ax=ax
    )

    for cluster in np.unique(labels):
        members = np.flatnonzero(labels == cluster)

        nx.draw_networkx_nodes(
            G, pos,
            nodelist=members.tolist(),
            node_color=[plt.cm.tab10(int(cluster) % 10)],
            node_size=30,
            label=f"Cluster {cluster + 1} (n={len(members)})",
            ax=ax
        )

    ax.set_title("Detected communities")
    ax.legend(loc="upper right", fontsize=9)
    ax.set_axis_off()

    save_figure(fig, output / "communities.png")

def visualize(A, lap_values, fiedler, aff_values, labels, k, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    plot_spectrum(lap_values, aff_values, k, output)
    plot_fiedler(fiedler, output)
    plot_adjacency(A, labels, output)
    plot_graph(A, labels, output)

    print(f"\nFigures saved to: {output}")


if __name__ == "__main__":
    root = Path(__file__).resolve().parents[1]

    for name in ("example1", "example2"):
        _, A, _, L, S = analyze_graph(root / "data" / f"{name}.dat")

        lap, fiedler, aff, vectors, k = analyze_spectrum(L, S)
        labels, _ = spectral_clustering(vectors, k)

        visualize(
            A, lap, fiedler, aff, labels, k,
            root / "outputs" / name
        )
