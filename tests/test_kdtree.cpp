#include "TreeIndex.h"
#include "VectorDataset.h"
#include "DataVector.h"
#include "BruteForceKNN.h"
#include <iostream>
#include <cassert>
#include <cmath>
#include <algorithm>
#include <set>
#include <stdexcept>

bool matchesGroundTruthDistances(const std::vector<std::pair<double,int>>& kdResult,
                                  const std::vector<std::pair<double,int>>& bruteResult) {
    if (kdResult.size() != bruteResult.size()) return false;
    for (size_t i = 0; i < kdResult.size(); ++i) {
        if (std::fabs(kdResult[i].first - bruteResult[i].first) > 1e-9) return false;
    }
    return true;
}

int main() {
    std::cout << "Running KDTreeIndex tests...\n";

    // Small leaf capacity forces the tree to actually split for a
    // dataset this size (default is 50). MUST be set before the
    // singleton's first GetInstance() call.
    TreeIndex::SetLeafCapacity(3);

    // 20 scattered 2D points, low-dimensional enough that KD-tree
    // pruning is exact, so results should exactly match brute-force.
    VectorDataset ds;
    double coords[20][2] = {
        {0,0}, {1,1}, {2,2}, {3,1}, {4,4}, {5,0}, {1,5}, {6,6}, {2,7}, {7,2},
        {3,3}, {8,1}, {1,8}, {9,9}, {4,0}, {0,4}, {6,3}, {3,6}, {7,7}, {5,8}
    };
    for (auto& c : coords) {
        DataVector v(2);
        v.assign({c[0], c[1]});
        ds.addVector(v);
    }
    TreeIndex::AssignDataset(ds);

    KDTreeIndex& kdtree = KDTreeIndex::GetInstance();
    std::cout << "[INFO] KD-tree built, depth = " << kdtree.GetTreeDepth() << "\n";
    assert(kdtree.GetTreeDepth() > 1);
    std::cout << "[PASS] tree split into multiple levels (leafCapacity forced splitting)\n";

    double queries[5][2] = {{2.5, 2.5}, {5.5, 5.5}, {0.5, 0.5}, {8.5, 8.5}, {3.5, 6.5}};
    for (auto& q : queries) {
        DataVector query(2);
        query.assign({q[0], q[1]});

        auto kdResult = kdtree.Search(query, 3);
        auto bruteResult = BruteForceKNN::search(ds, query, 3);

        assert(matchesGroundTruthDistances(kdResult, bruteResult));
    }
    std::cout << "[PASS] KD-tree search matches brute-force ground truth for 5 test queries (k=3)\n";

    DataVector exact(2);
    exact.assign({2.0, 2.0});
    auto resultSelf = kdtree.Search(exact, 3);
    for (auto& p : resultSelf) {
        assert(!(ds.getVector(p.second) == exact));
    }
    std::cout << "[PASS] a point equal to a dataset member does not match itself\n";

    DataVector newPoint(2);
    newPoint.assign({2.4, 2.4});   // very close to the {2.5,2.5} query above
    kdtree.AddData(newPoint);
    assert(TreeIndex::GetDatasetSize() == 21);

    DataVector queryNear(2);
    queryNear.assign({2.5, 2.5});
    auto afterAdd = kdtree.Search(queryNear, 1);
    assert(afterAdd[0].second == 20);   // index 20 = the point we just added
    std::cout << "[PASS] AddData rebuilds the tree and the new point is findable\n";

    kdtree.RemoveData(newPoint);
    assert(TreeIndex::GetDatasetSize() == 20);
    std::cout << "[PASS] RemoveData rebuilds the tree and shrinks the dataset\n";

    bool threw = false;
    try { kdtree.Search(queryNear, 1000); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    std::cout << "[PASS] k > dataset size throws\n";

    // Regression test: the tree must split on a dimension that actually
    // varies. Here dimension 0 is the same (0) for every point, like the
    // blank border pixels of an image. Splitting on dimension 0 first
    // separates nothing and forces a search of every point.
    VectorDataset line;
    for (int i = 0; i < 200; ++i) {
        DataVector v(2);
        v.assign({0.0, static_cast<double>(i)});
        line.addVector(v);
    }
    TreeIndex::AssignDataset(line);
    kdtree.BuildIndex();

    DataVector q(2);
    q.assign({0.0, 100.3});
    auto lineResult = kdtree.Search(q, 1);
    assert(matchesGroundTruthDistances(lineResult, BruteForceKNN::search(line, q, 1)));
    assert(lineResult[0].second == 100);
    std::cout << "[INFO] visited " << kdtree.GetLastVisitedCount() << " of 200 points\n";
    assert(kdtree.GetLastVisitedCount() < 20);
    std::cout << "[PASS] splits on the varying dimension, so search visits only a few points\n";

    std::cout << "\nAll KDTreeIndex tests passed.\n";
    return 0;
}