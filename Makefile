CXX := g++
CXXFLAGS := -std=c++17 -Wall -Wextra -Iinclude
BUILD_DIR := build

.PHONY: all test clean

all: test

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/DataVector.o: src/DataVector.cpp include/DataVector.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/DataVector.cpp -o $(BUILD_DIR)/DataVector.o

$(BUILD_DIR)/VectorDataset.o: src/VectorDataset.cpp include/VectorDataset.h include/DataVector.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/VectorDataset.cpp -o $(BUILD_DIR)/VectorDataset.o

test: $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o tests/test_datavector.cpp tests/test_vectordataset.cpp
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o tests/test_datavector.cpp -o $(BUILD_DIR)/test_datavector
	./$(BUILD_DIR)/test_datavector
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o $(BUILD_DIR)/VectorDataset.o tests/test_vectordataset.cpp -o $(BUILD_DIR)/test_vectordataset
	./$(BUILD_DIR)/test_vectordataset

clean:
	rm -rf $(BUILD_DIR)