# Vector KNN Search Library

A C++17 library implementing exact and approximate k-nearest-neighbor
search over high-dimensional vectors: brute-force linear scan, an
axis-aligned KD-tree, and a random-projection RP-tree (Dasgupta &
Freund, *"Random Projection Trees and Low Dimensional Manifolds,"*
STOC 2008). Validated end-to-end on the real Fashion-MNIST dataset
(60,000 training vectors, 784 dimensions).

No external libraries — standard library only (`vector`, `fstream`,
`sstream`, `cmath`, `algorithm`, `chrono`, `random`). Built with a
Makefile, no CMake.

## Project structure

```
Vector_KNN_Search/
├── include/          # DataVector.h, VectorDataset.h, BruteForceKNN.h, TreeIndex.h
├── src/               # corresponding .cpp implementations
├── tests/             # standalone unit tests, one executable per component
├── apps/               # fashion_mnist_demo.cpp, benchmark.cpp
├── tools/              # plot_benchmark.py (result plots via matplotlib/pandas)
├── data/               # Fashion-MNIST CSVs — gitignored, see "Dataset" below
├── results/            # benchmark_results.csv, build_stats.csv, generated plots
├── Makefile
└── README.md
```

## Components

- **`DataVector`** — a dense vector type supporting `+`, `-`, dot product,
  `norm()`, `distanceTo()`. Every other class stores or compares these.
- **`VectorDataset`** — a collection of `DataVector`s with `readDataset()`,
  a CSV loader that supports optional value normalization and dropping
  a leading label column, with malformed rows skipped rather than crashing.
- **`BruteForceKNN`** — exact O(n·d) linear-scan search, used as the
  ground truth every other method is validated against.
- **`TreeIndex`** — abstract singleton base holding the shared dataset
  and leaf-level linear-scan logic, extended by:
  - **`KDTreeIndex`** — recursive median split on one coordinate axis
    at a time, cycling axes with tree depth.
  - **`RPTreeIndex`** — recursive median split on a random unit-vector
    projection, perturbed by `delta = 0.06 × diameter / √D × uniform(-1,1)`
    per Dasgupta & Freund's Rule 2. Diameter is estimated via the
    farthest-point 2-approximation (O(n) instead of an O(n²) exact
    pairwise scan) since exact diameter is too slow at the root of a
    60K-point tree.

Both trees use **full backtracking search**: a subtree is only skipped
when the distance to its splitting boundary provably exceeds the
current k-th best candidate distance. This makes both trees *exact*,
not heuristically approximate — see Results below for what that
actually buys you at high dimensionality.

## Build & run

```powershell
mingw32-make test           # build + run all unit tests
mingw32-make run-demo       # brute-force KNN demo on real Fashion-MNIST data
mingw32-make run-benchmark  # brute-force vs KD-tree vs RP-tree benchmark (~2-4 min)
python tools/plot_benchmark.py   # generate plots from results/*.csv
```

## Dataset

Fashion-MNIST isn't checked into git (`data/*.csv` is gitignored,
~130MB). Download `fashion-mnist_train.csv` and `fashion-mnist_test.csv`
from [kaggle.com/datasets/zalando-research/fashionmnist](https://www.kaggle.com/datasets/zalando-research/fashionmnist)
and place them in `data/`. Unit tests (`mingw32-make test`) don't need
this — they run entirely on small hand-built datasets. Only
`run-demo` and `run-benchmark` need the real data present.

## Results

Benchmarked on real Fashion-MNIST: 60,000 training vectors, 784
dimensions, 30 sampled test queries, k ∈ {1, 5, 10, 20, 50}.

| Metric | Brute-force | KD-tree | RP-tree |
|---|---|---|---|
| Recall@k (all k) | 1.0 | 1.0 | 1.0 |
| % of dataset visited per query | 100% | 100% | 100% |
| Mean query latency (k=10) | ~481 ms | ~492 ms | ~489 ms |
| Build time | — | 548 ms | 12,381 ms |
| Tree depth | — | 28 | 13 |

**Key finding:** both trees are exactly correct (recall = 1.0 at
every k) but provide zero pruning benefit at 784 dimensions — every
query distance-compares the entire dataset, the same as brute-force.
This happens because the backtracking bound compares a *single-axis
or single-direction* gap against an *aggregate 784-dimensional*
distance; in high dimensions that gap is almost never large enough
to prove a subtree is safe to skip. This is a direct, measured
instance of the curse of dimensionality, not a bug — it's the same
reason production ANN systems (FAISS, HNSW) use approximate methods
instead of exact backtracking trees at this scale.

A secondary finding: RP-tree's depth (13) is roughly half the
KD-tree's (28) on the same data — likely because Fashion-MNIST has
large near-constant background regions, so KD-tree's single-axis
splits occasionally hit a near-degenerate pixel column, while
RP-tree's random linear combination of all 784 pixels rarely does.

Full plots: `results/latency_vs_k.png`, `results/recall_vs_k.png`,
`results/visited_fraction_vs_k.png`, `results/build_time.png`.

![Latency vs k](results/latency_vs_k.png)
![Recall vs k](results/recall_vs_k.png)
![Pruning effectiveness vs k](results/visited_fraction_vs_k.png)
![Build time](results/build_time.png)