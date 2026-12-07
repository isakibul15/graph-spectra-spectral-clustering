# Homework 4: Graph Spectra

ID2222 — Data Mining  
KTH Royal Institute of Technology

## Overview

Implementation of the Ng–Jordan–Weiss (NJW) spectral
clustering algorithm for community detection in graphs.

The implementation uses sparse adjacency matrices,
spectral decomposition, row normalization and K-means
clustering. The number of clusters is estimated using
the eigengap heuristic.

## Requirements

Tested with Python 3.14.5.

Install dependencies:

```bash
pip install -r requirements.txt
```

## Datasets

Download the datasets from the course Canvas page:

- [example1.dat](https://canvas.kth.se/courses/65339/files/10847669/download?download_frd=1)
- [example2.dat](https://canvas.kth.se/courses/65339/files/10847821/download?download_frd=1)

Place both files in the `data/` directory.

Canvas authentication may be required.
The datasets are not included in the submission.

## Usage

Run both datasets:

```bash
python main.py
```

Run individual datasets:

```bash
python main.py data/example1.dat
python main.py data/example2.dat
```

## Project Structure

```text
src/
    data_loader.py
    graph_analysis.py
    spectral_analysis.py
    spectral_clustering.py
    visualization.py
main.py
requirements.txt
outputs/
report/
```

## Results

| Metric | Example 1 | Example 2 |
|---|---:|---:|
| Nodes | 241 | 100 |
| Edges | 923 | 1209 |
| Clusters | 4 | 2 |
| Cluster sizes | 117, 41, 48, 35 | 45, 55 |
| Inter-cluster edges | 0 | 113 |
| Edge cut ratio | 0.0000 | 0.0935 |

Generated figures are saved in `outputs/example1/`
and `outputs/example2/`.

Both datasets are treated as undirected, unweighted
graphs. Duplicate edges are consolidated.

The eigengap search considers the first ten candidate
gaps. Cluster labels are arbitrary.

## Reference

Ng, A. Y., Jordan, M. I., and Weiss, Y. (2001).
On Spectral Clustering: Analysis and an Algorithm.

https://ai.stanford.edu/~ang/papers/nips01-spectral.pdf
