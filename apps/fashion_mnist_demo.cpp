#include "VectorDataset.h"
#include "BruteForceKNN.h"
#include <iostream>
#include <chrono>

int main() {
    std::cout << "=== Fashion-MNIST Brute-Force KNN Demo ===\n\n";

    VectorDataset trainSet;
    auto t0 = std::chrono::high_resolution_clock::now();
    int trainRows = trainSet.readDataset("data/fashion-mnist_train.csv", 255.0, true);
    auto t1 = std::chrono::high_resolution_clock::now();

    if (trainRows == 0) {
        std::cerr << "Failed to load training data. Check data/fashion-mnist_train.csv exists.\n";
        return 1;
    }

    double loadMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Loaded " << trainRows << " training vectors, "
              << trainSet.getDimension() << " dimensions, in "
              << loadMs << " ms\n\n";

    VectorDataset testSet;
    int testRows = testSet.readDataset("data/fashion-mnist_test.csv", 255.0, true);
    if (testRows == 0) {
        std::cerr << "Failed to load test data. Check data/fashion-mnist_test.csv exists.\n";
        return 1;
    }
    std::cout << "Loaded " << testRows << " test vectors\n\n";

    // Query with the first test image, search the training set
    const DataVector& query = testSet.getVector(0);
    int k = 5;

    auto s0 = std::chrono::high_resolution_clock::now();
    auto results = BruteForceKNN::search(trainSet, query, k);
    auto s1 = std::chrono::high_resolution_clock::now();
    double searchMs = std::chrono::duration<double, std::milli>(s1 - s0).count();

    std::cout << "Brute-force " << k << "-NN for test image 0 (searched "
              << trainRows << " training vectors in " << searchMs << " ms):\n";
    for (const auto& r : results) {
        std::cout << "  train index " << r.second << "  distance = " << r.first << "\n";
    }
    
    return 0;
}