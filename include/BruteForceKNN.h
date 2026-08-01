#ifndef BRUTEFORCEKNN_H
#define BRUTEFORCEKNN_H

#include "DataVector.h"
#include "VectorDataset.h"
#include <vector>
#include <utility>

class BruteForceKNN {
public:
    // Returns the k nearest neighbours to `query` from `dataset`,
    // as (distance, index) pairs sorted by ascending distance.
    // Excludes any point exactly equal to the query (so a point isn't
    // reported as its own neighbour when querying with a dataset member).
    static std::vector<std::pair<double, int>> search(
        const VectorDataset& dataset,
        const DataVector& query,
        int k
    );
};

#endif // BRUTEFORCEKNN_H