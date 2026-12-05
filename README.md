# GA-MHP

Implementation and benchmarking code for **GA-MHP** (Genetic Algorithm and Manifold-based Hypergraph Partitioning), covering local neighborhood search with a Genetic Algorithm (GA), local scale/bandwidth ($\sigma$) estimation, hypergraph construction, and clustering evaluation against baseline methods such as Lumbermark.

## Repository Contents

* `GA-MHP.py` — Dataset loading/preprocessing blocks, $k$-nearest neighbor local bandwidth ($\sigma$) estimation, vectorized GA neighborhood optimization with early stopping, NFA (Number of Fitness Evaluations) tracking, and convergence/sensitivity plotting utilities.
* `Epsilon Estimation + Hypergrap Par...` — Notebook for local scale/bandwidth ($\epsilon$ / $\sigma$) estimation, hypergraph incidence matrix construction from saved neighborhoods (`all_neighborhoods`), and hypergraph partitioning experiments.
* `Lumbermark.ipynb` — Notebook for hypergraph construction/evaluation and clustering comparisons (`NMI` and `ARI`) against the Lumbermark baseline.
* `LICENSE` — Repository license.

## Method Overview

1. **Standardization & Pairwise Distances:** Features are standardized (`StandardScaler`) where applicable, and pairwise Euclidean distances are precomputed.
2. **Local Bandwidth Estimation:** Around each sample center, a local scale $\sigma$ is estimated using a $k$-nearest neighbors distance rule (`k = max(3, int(0.1 * n_samples))` by default).
3. **GA Neighborhood Discovery:** Candidate neighbor sets of size $m$ (`m = 4` in the default script) are evolved using tournament selection, crossover, single-gene mutation, elitism, and early stopping (`patience = 20`), recording cumulative fitness evaluations (NFA).
4. **Hypergraph Construction & Evaluation:** Discovered neighborhoods form a vertex-by-hyperedge incidence structure for partitioning and clustering evaluation using **Normalized Mutual Information (NMI)** and **Adjusted Rand Index (ARI)**.

## Installation

Install the core scientific Python dependencies:

```bash
pip install numpy pandas scipy scikit-learn matplotlib openpyxl
```

For the comparison notebooks and optional dataset loaders:

```bash
pip install lumbermark ucimlrepo
```

## Usage

1. Open `GA-MHP.py` and select/uncomment the target synthetic or real-world dataset block (such as *Two Moons*, *Two Circles*, *Pinwheel*, *Iris*, *Wine*, *Wisconsin Breast Cancer*, or *Banknote Authentication*).
2. Update any local file paths if loading external `.csv`, `.xlsx`, `.mat`, or `.data` files from disk.
3. Run the script or notebooks to generate neighborhood structures, convergence/NFA plots, and `NMI` / `ARI` evaluation metrics.

## Reference Benchmark Results (NMI & ARI)

Comparison of GA-based clustering (`GA_NMI`, `GA_ARI`) against Lumbermark (`LM_NMI`, `LM_ARI`) across benchmark datasets:

| Dataset | K | GA_NMI | GA_ARI | LM_NMI | LM_ARI |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Two Moons | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| Two Circles | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| Flame | 2 | 0.54 | 0.52 | 1.00 | 1.00 |
| Pathbased | 3 | 0.73 | 0.63 | 0.74 | 0.63 |
| Pinwheel | 5 | 1.00 | 1.00 | 0.57 | 0.30 |
| Balanced Spheres | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| Unbalanced Spheres | 2 | 1.00 | 1.00 | 1.00 | 1.00 |
| Iris | 3 | 0.81 | 0.83 | 0.77 | 0.70 |
| Wisconsin | 2 | 0.67 | 0.77 | 0.41 | 0.40 |
| Wine | 3 | 0.80 | 0.80 | 0.53 | 0.39 |
| Ionosphere | 2 | 0.13 | 0.16 | 0.05 | -0.04 |
| Yeast | 10 | 0.23 | 0.13 | 0.27 | 0.20 |
| Sonar | 2 | 0.04 | 0.02 | 0.00 | -0.00 |
| Glass | 6 | 0.31 | 0.16 | 0.28 | 0.13 |
| Vertebral | 3 | 0.33 | 0.25 | 0.16 | -0.02 |
| Parkinsons | 2 | 0.20 | 0.15 | 0.26 | 0.09 |
| Banknote | 2 | 0.77 | 0.82 | 0.93 | 0.96 |

## License

This project is licensed under the terms specified in the `LICENSE` file[cite: 30].
