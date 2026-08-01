CXX := g++
CXXFLAGS := -std=c++17 -Wall -Wextra -Iinclude
BUILD_DIR := build

.PHONY: all test clean

all: test

$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/DataVector.o: src/DataVector.cpp include/DataVector.h | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c src/DataVector.cpp -o $(BUILD_DIR)/DataVector.o

test: $(BUILD_DIR)/DataVector.o tests/test_datavector.cpp
	$(CXX) $(CXXFLAGS) $(BUILD_DIR)/DataVector.o tests/test_datavector.cpp -o $(BUILD_DIR)/test_datavector
	./$(BUILD_DIR)/test_datavector

clean:
	rm -rf $(BUILD_DIR)