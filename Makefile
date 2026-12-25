CXX := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -Iinclude
BUILD_DIR := build

.PHONY: all test run-demo run-benchmark clean

all: test

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/DataVector.o: src/DataVector.cpp include/DataVector.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/DataVector.cpp -o $(BUILD_DIR)/DataVector.o

$(BUILD_DIR)/VectorDataset.o: src/VectorDataset.cpp include/VectorDataset.h include/DataVector.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/VectorDataset.cpp -o $(BUILD_DIR)/VectorDataset.o

$(BUILD_DIR)/BruteForceKNN.o: src/BruteForceKNN.cpp include/BruteForceKNN.h include/VectorDataset.h include/DataVector.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/BruteForceKNN.cpp -o $(BUILD_DIR)/BruteForceKNN.o

$(BUILD_DIR)/TreeIndex.o: src/TreeIndex.cpp include/TreeIndex.h include/VectorDataset.h include/DataVector.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/TreeIndex.cpp -o $(BUILD_DIR)/TreeIndex.o

test: $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o $(BUILD_DIR)/BruteForceKNN.o $(BUILD_DIR)/TreeIndex.o tests/test_datavector.cpp tests/test_vectordataset.cpp tests/test_bruteforceknn.cpp tests/test_kdtree.cpp
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o tests/test_datavector.cpp -o $(BUILD_DIR)/test_datavector
	./$(BUILD_DIR)/test_datavector
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o tests/test_vectordataset.cpp -o $(BUILD_DIR)/test_vectordataset
	./$(BUILD_DIR)/test_vectordataset
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o $(BUILD_DIR)/BruteForceKNN.o tests/test_bruteforceknn.cpp -o $(BUILD_DIR)/test_bruteforceknn
	./$(BUILD_DIR)/test_bruteforceknn
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o $(BUILD_DIR)/BruteForceKNN.o $(BUILD_DIR)/TreeIndex.o tests/test_kdtree.cpp -o $(BUILD_DIR)/test_kdtree
	./$(BUILD_DIR)/test_kdtree
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o $(BUILD_DIR)/BruteForceKNN.o $(BUILD_DIR)/TreeIndex.o tests/test_rptree.cpp -o $(BUILD_DIR)/test_rptree
	./$(BUILD_DIR)/test_rptree

apps/fashion_mnist_demo: $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o $(BUILD_DIR)/BruteForceKNN.o apps/fashion_mnist_demo.cpp
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o $(BUILD_DIR)/BruteForceKNN.o apps/fashion_mnist_demo.cpp -o $(BUILD_DIR)/fashion_mnist_demo

run-demo: apps/fashion_mnist_demo
	./$(BUILD_DIR)/fashion_mnist_demo

apps/benchmark: $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o $(BUILD_DIR)/BruteForceKNN.o $(BUILD_DIR)/TreeIndex.o apps/benchmark.cpp
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o $(BUILD_DIR)/BruteForceKNN.o $(BUILD_DIR)/TreeIndex.o apps/benchmark.cpp -o $(BUILD_DIR)/benchmark

run-benchmark: apps/benchmark
	./$(BUILD_DIR)/benchmark

clean:
	rm -rf $(BUILD_DIR)