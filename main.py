"""Run the NJW spectral clustering pipeline on each dataset."""

import argparse
from pathlib import Path

from src.graph_analysis import analyze_graph
from src.spectral_analysis import analyze_spectrum
from src.spectral_clustering import spectral_clustering, evaluate_clustering
from src.visualization import visualize


def run(file_path, output_dir):
    # Graph -> spectrum -> clustering -> figures.
    _, A, _, L, S = analyze_graph(file_path)
    lap, fiedler, aff, vectors, k = analyze_spectrum(L, S)

    labels, _ = spectral_clustering(vectors, k)
    evaluate_clustering(A, labels)

    visualize(A, lap, fiedler, aff, labels, k, output_dir)


def main():
    root = Path(__file__).resolve().parent

    parser = argparse.ArgumentParser(description="NJW spectral graph clustering")
    parser.add_argument(
        "datasets", nargs="*", type=Path,
        default=[root / "data" / name
                 for name in ("example1.dat", "example2.dat")]
    )
    args = parser.parse_args()

    for dataset in args.datasets:
        run(dataset, root / "outputs" / dataset.stem)


if __name__ == "__main__":
    main()
