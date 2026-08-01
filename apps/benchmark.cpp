#include "VectorDataset.h"
#include "DataVector.h"
#include "BruteForceKNN.h"
#include "TreeIndex.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <vector>
#include <set>
#include <algorithm>

using Clock = std::chrono::high_resolution_clock;

double elapsedMs(Clock::time_point start, Clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

double recallAtK(const std::vector<std::pair<double,int>>& result,
                  const std::vector<std::pair<double,int>>& groundTruth, int k) {
    std::set<int> truthIdx;
    for (int i = 0; i < k && i < static_cast<int>(groundTruth.size()); ++i)
        truthIdx.insert(groundTruth[i].second);
    int hits = 0;
    for (int i = 0; i < k && i < static_cast<int>(result.size()); ++i)
        if (truthIdx.count(result[i].second)) ++hits;
    return static_cast<double>(hits) / k;
}

int main() {
    const int K_VALUES[] = {1, 5, 10, 20, 50};
    const int NUM_QUERIES = 30;

    std::cout << "Loading Fashion-MNIST train set...\n";
    VectorDataset trainSet;
    int trainRows = trainSet.readDataset("data/fashion-mnist_train.csv", 255.0, true);
    std::cout << "Loaded " << trainRows << " training vectors, "
              << trainSet.getDimension() << " dimensions\n";

    std::cout << "Loading Fashion-MNIST test set (query pool)...\n";
    VectorDataset testSet;
    int testRows = testSet.readDataset("data/fashion-mnist_test.csv", 255.0, true);
    std::cout << "Loaded " << testRows << " test vectors\n";

    std::vector<int> queryIndices;
    int stride = testRows / NUM_QUERIES;
    for (int i = 0; i < NUM_QUERIES; ++i) queryIndices.push_back(i * stride);

    TreeIndex::AssignDataset(trainSet);

    auto t0 = Clock::now();
    KDTreeIndex& kdtree = KDTreeIndex::GetInstance();
    auto t1 = Clock::now();
    double kdBuildMs = elapsedMs(t0, t1);
    std::cout << "KD-tree built in " << kdBuildMs << " ms, depth = " << kdtree.GetTreeDepth() << "\n";

    auto t2 = Clock::now();
    RPTreeIndex& rptree = RPTreeIndex::GetInstance();
    auto t3 = Clock::now();
    double rpBuildMs = elapsedMs(t2, t3);
    std::cout << "RP-tree built in " << rpBuildMs << " ms, depth = " << rptree.GetTreeDepth() << "\n";

    std::ofstream buildOut("results/build_stats.csv");
    buildOut << "method,build_time_ms,tree_depth\n";
    buildOut << "KD-tree," << kdBuildMs << "," << kdtree.GetTreeDepth() << "\n";
    buildOut << "RP-tree," << rpBuildMs << "," << rptree.GetTreeDepth() << "\n";
    buildOut.close();

    std::ofstream out("results/benchmark_results.csv");
    out << "method,k,query_index,latency_ms,recall,visited_count\n";

    int qCount = 0;
    for (int qi : queryIndices) {
        const DataVector& query = testSet.getVector(qi);

        for (int k : K_VALUES) {
            if (k > trainRows) continue;

            auto bs = Clock::now();
            auto bruteResult = BruteForceKNN::search(trainSet, query, k);
            auto be = Clock::now();
            out << "Brute-force," << k << "," << qi << "," << elapsedMs(bs, be)
                << ",1.0," << trainRows << "\n";

            auto ks = Clock::now();
            auto kdResult = kdtree.Search(query, k);
            auto ke = Clock::now();
            out << "KD-tree," << k << "," << qi << "," << elapsedMs(ks, ke) << ","
                << recallAtK(kdResult, bruteResult, k) << "," << kdtree.GetLastVisitedCount() << "\n";

            auto rs = Clock::now();
            auto rpResult = rptree.Search(query, k);
            auto re = Clock::now();
            out << "RP-tree," << k << "," << qi << "," << elapsedMs(rs, re) << ","
                << recallAtK(rpResult, bruteResult, k) << "," << rptree.GetLastVisitedCount() << "\n";
        }
        std::cout << "Query " << ++qCount << "/" << NUM_QUERIES << " done\n";
    }

    out.close();
    std::cout << "\nBenchmark complete. Wrote results/benchmark_results.csv and results/build_stats.csv\n";
    return 0;
}