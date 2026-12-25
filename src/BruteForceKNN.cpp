#include "BruteForceKNN.h"
#include <queue>
#include <algorithm>
#include <stdexcept>

std::vector<std::pair<double, int>> BruteForceKNN::search(
    const VectorDataset& dataset,
    const DataVector& query,
    int k
) {
    if (k <= 0 || k > dataset.size())
        throw std::invalid_argument("BruteForceKNN::search : invalid k");

    // Max-heap on distance: top() is always the *worst* (farthest) of
    // the k best-so-far. When a closer point comes along, we evict the
    // worst and insert the new one. Keeps the heap size <= k throughout,
    // giving O(n log k) instead of sorting all n distances (O(n log n)).
    std::priority_queue<std::pair<double, int>> maxHeap;

    for (int i = 0; i < dataset.size(); ++i) {
        const DataVector& candidate = dataset.getVector(i);
        double dist = query.distanceTo(candidate);

        // Skip the point itself. Distance 0 means every component is equal,
        // so this is the same rule as `candidate == query`, without a second
        // 784-value comparison for every candidate.
        if (dist == 0.0) continue;

        if (static_cast<int>(maxHeap.size()) < k) {
            maxHeap.push({dist, i});
        } else if (dist < maxHeap.top().first) {
            maxHeap.pop();
            maxHeap.push({dist, i});
        }
    }

    // Drain heap into a vector, then reverse so it's ascending (nearest first)
    std::vector<std::pair<double, int>> result;
    while (!maxHeap.empty()) {
        result.push_back(maxHeap.top());
        maxHeap.pop();
    }
    std::reverse(result.begin(), result.end());
    return result;
}