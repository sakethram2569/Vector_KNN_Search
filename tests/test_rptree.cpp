#include "TreeIndex.h"
#include "VectorDataset.h"
#include "DataVector.h"
#include "BruteForceKNN.h"
#include <iostream>
#include <cassert>
#include <cmath>

bool matchesGroundTruthDistances(const std::vector<std::pair<double,int>>& treeResult,
                                  const std::vector<std::pair<double,int>>& bruteResult) {
    if (treeResult.size() != bruteResult.size()) return false;
    for (size_t i = 0; i < treeResult.size(); ++i) {
        if (std::fabs(treeResult[i].first - bruteResult[i].first) > 1e-9) return false;
    }
    return true;
}

int main() {
    std::cout << "Running RPTreeIndex tests...\n";

    TreeIndex::SetLeafCapacity(3);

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

    RPTreeIndex& rptree = RPTreeIndex::GetInstance();
    std::cout << "[INFO] RP-tree built, depth = " << rptree.GetTreeDepth() << "\n";
    assert(rptree.GetTreeDepth() > 1);
    std::cout << "[PASS] tree split into multiple levels (leafCapacity forced splitting)\n";

    double queries[5][2] = {{2.5, 2.5}, {5.5, 5.5}, {0.5, 0.5}, {8.5, 8.5}, {3.5, 6.5}};
    for (auto& q : queries) {
        DataVector query(2);
        query.assign({q[0], q[1]});

        auto rpResult = rptree.Search(query, 3);
        auto bruteResult = BruteForceKNN::search(ds, query, 3);

        assert(matchesGroundTruthDistances(rpResult, bruteResult));
    }
    std::cout << "[PASS] RP-tree search matches brute-force ground truth for 5 test queries (k=3)\n";

    DataVector exact(2);
    exact.assign({2.0, 2.0});
    auto resultSelf = rptree.Search(exact, 3);
    for (auto& p : resultSelf) {
        assert(!(ds.getVector(p.second) == exact));
    }
    std::cout << "[PASS] a point equal to a dataset member does not match itself\n";

    DataVector newPoint(2);
    newPoint.assign({2.4, 2.4});
    rptree.AddData(newPoint);
    assert(TreeIndex::GetDatasetSize() == 21);

    DataVector queryNear(2);
    queryNear.assign({2.5, 2.5});
    auto afterAdd = rptree.Search(queryNear, 1);
    assert(afterAdd[0].second == 20);
    std::cout << "[PASS] AddData rebuilds the tree and the new point is findable\n";

    rptree.RemoveData(newPoint);
    assert(TreeIndex::GetDatasetSize() == 20);
    std::cout << "[PASS] RemoveData rebuilds the tree and shrinks the dataset\n";

    bool threw = false;
    try { rptree.Search(queryNear, 1000); }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    std::cout << "[PASS] k > dataset size throws\n";

    std::cout << "\nAll RPTreeIndex tests passed.\n";
    return 0;
}