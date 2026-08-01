#include "BruteForceKNN.h"
#include "VectorDataset.h"
#include "DataVector.h"
#include <iostream>
#include <cassert>
#include <cmath>
#include <algorithm>  

bool approxEqual(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) < eps;
}

int main() {
    std::cout << "Running BruteForceKNN tests...\n";

    // Build a small, known dataset on a 1D number line: 0, 1, 2, ..., 9
    // so nearest-neighbour answers are obvious and easy to hand-verify.
    VectorDataset ds;
    for (int i = 0; i < 10; ++i) {
        DataVector v(1);
        v.assign({static_cast<double>(i)});
        ds.addVector(v);
    }

    DataVector query(1);
    query.assign({4.5});   // sits exactly between points 4 and 5

    auto result = BruteForceKNN::search(ds, query, 3);
    assert(result.size() == 3);

    // Nearest to 4.5 should be indices 4 and 5 (both distance 0.5),
    // then either 3 or 6 (both distance 1.5) as the third.
    std::vector<int> nearestIndices = {result[0].second, result[1].second};
    std::sort(nearestIndices.begin(), nearestIndices.end());
    assert(nearestIndices[0] == 4 && nearestIndices[1] == 5);
    assert(approxEqual(result[0].first, 0.5));
    assert(approxEqual(result[1].first, 0.5));
    std::cout << "[PASS] correct 3 nearest neighbours for query 4.5 on 0..9 line\n";

    // Results must be sorted ascending by distance
    for (size_t i = 1; i < result.size(); ++i) {
        assert(result[i].first >= result[i-1].first);
    }
    std::cout << "[PASS] results sorted ascending by distance\n";

    // Querying with a point that's actually IN the dataset should not
    // return itself as a neighbour
    DataVector exactMatch(1);
    exactMatch.assign({5.0});
    auto resultSelf = BruteForceKNN::search(ds, exactMatch, 3);
    for (auto& p : resultSelf) {
        assert(p.second != 5);
    }
    std::cout << "[PASS] a point equal to a dataset member does not match itself\n";

    // k larger than dataset size should throw
    bool threw = false;
    try { BruteForceKNN::search(ds, query, 100); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    std::cout << "[PASS] k > dataset size throws\n";

    std::cout << "\nAll BruteForceKNN tests passed.\n";
    return 0;
}