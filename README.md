# Vector KNN Search Library

A C++17 library implementing exact k-nearest-neighbor search over
high-dimensional vectors: brute-force linear scan, an axis-aligned
KD-tree, and a random-projection RP-tree (Dasgupta &
Freund, *"Random Projection Trees and Low Dimensional Manifolds,"*
STOC 2008). Validated end-to-end on the real Fashion-MNIST dataset
(60,000 training vectors, 784 dimensions).

No external libraries — standard library only (`vector`, `fstream`,
`sstream`, `cmath`, `algorithm`, `chrono`, `random`). Built with a
Makefile, no CMake.

![A Fashion-MNIST query and its five nearest training images](results/neighbours.png)

**Design report:** [docs/KNN_Search_Design_Report.pdf](docs/KNN_Search_Design_Report.pdf)
covers the class design, the three search methods, exact backtracking
search, complexity, the benchmark setup and results, why the trees prune
nothing at 784 dimensions, and the fixes described below.

## Project structure

```
Vector_KNN_Search/
├── include/          # DataVector.h, VectorDataset.h, BruteForceKNN.h, TreeIndex.h
├── src/               # corresponding .cpp implementations
├── tests/             # standalone unit tests, one executable per component
├── apps/               # fashion_mnist_demo.cpp, benchmark.cpp
├── tools/              # plot_benchmark.py (result plots), show_neighbours.py (query + neighbours image)
├── docs/               # design report (PDF + LaTeX source), terminal screenshots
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
  - **`KDTreeIndex`** — recursive median split on one coordinate at a
    time, choosing the coordinate with the highest variance among the
    node's points (see "Fixes" below for why not a fixed cycle).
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
python tools/show_neighbours.py 0 18094 53939 18352 52468 15081   # query + neighbours image (indices from run-demo)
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
dimensions, 30 sampled test queries, k ∈ {1, 5, 10, 20, 50}, built
with `-O2`.

| Metric | Brute-force | KD-tree | RP-tree |
|---|---|---|---|
| Recall@k (all k) | 1.0 | 1.0 | 1.0 |
| % of dataset visited per query | 100% | 100% | 100% |
| Mean query latency (k=10) | ~42 ms | ~52 ms | ~52 ms |
| Build time | — | 780 ms | 1,485 ms |
| Tree depth | — | 12 | 13 |

**Key finding:** both trees return exactly the brute-force neighbours
(recall = 1.0 at every k), but at 784 dimensions they prune nothing:
every query still computes a distance to every point, and the tree
traversal makes them slower than a plain linear scan. A subtree can
only be skipped when the gap between the query and one splitting
boundary exceeds the distance to the current k-th neighbour; in 784
dimensions that one-coordinate gap is almost never large enough. This
is the curse of dimensionality, and it is why production systems
(FAISS, HNSW) use approximate search at this scale. In 2 dimensions the
same KD-tree visits 5 of 200 points (see `tests/test_kdtree.cpp`).

## Fixes and what they changed

An earlier version of this benchmark reported ~481 ms per brute-force
query and a KD-tree of depth 28. Investigating that exposed three
problems:

1. **The KD-tree split on the wrong dimensions.** It cycled through
   dimensions in order (`depth % 784`), so the first 28 levels split on
   the top row of pixels, which is blank in almost every image (pixel 1
   is non-zero in 13 of 60,000 training images). Those splits separated
   almost nothing, so the tree was lopsided and the "no pruning" result
   was not a fair test. The tree now splits on the dimension with the
   highest variance among the points at each node: depth dropped from
   28 to 12, a regression test checks pruning on data with a constant
   dimension, and the 100%-visited result now holds for a properly
   balanced tree.
2. **No compiler optimisation.** The Makefile had no `-O2`.
3. **An allocation per distance.** `distanceTo()` built a temporary
   vector (`(*this - other).norm()`) for each of the 60,000 distances
   per query; it now accumulates the squared differences directly. The
   "skip the point itself" check reuses that distance (distance 0 means
   every component is equal) instead of a second full comparison.

Compared with the earlier version's reported numbers (~481 ms per
brute-force query, 12,381 ms RP-tree build), these made brute-force
queries about **11x faster (~42 ms)** and RP-tree construction about
**8x faster (~1.5 s)**.

**Loader messages.** The CSV loader used to report Fashion-MNIST's header
line as `bad value 'pixel1' on row 0`, and counted "rows" as rows loaded
so far rather than lines in the file. It now skips a non-numeric first
line silently (with a test) and names the real line number in warnings.

Note: a dataset point identical to the query is excluded from its own
results by design (it would otherwise always be its own nearest
neighbour), so exact duplicates of a query are excluded too.

Full plots: `results/latency_vs_k.png`, `results/recall_vs_k.png`,
`results/visited_fraction_vs_k.png`, `results/build_time.png`.

![Latency vs k](results/latency_vs_k.png)
![Recall vs k](results/recall_vs_k.png)
![Pruning effectiveness vs k](results/visited_fraction_vs_k.png)
![Build time](results/build_time.png)