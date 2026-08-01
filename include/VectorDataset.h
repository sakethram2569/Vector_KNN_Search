#ifndef VECTORDATASET_H
#define VECTORDATASET_H

#include "DataVector.h"
#include <vector>
#include <string>

class VectorDataset {
private:
    std::vector<DataVector> data;

public:
    explicit VectorDataset(int numVectors = 0);
    VectorDataset(const VectorDataset& other);
    VectorDataset& operator=(const VectorDataset& other);
    ~VectorDataset();

    int size() const;
    int getDimension() const;              // dimension of the vectors stored (0 if empty)

    const DataVector& getVector(int index) const;
    std::vector<DataVector>& getData();          // mutable access, needed later by tree indices
    const std::vector<DataVector>& getData() const;

    void addVector(const DataVector& v);

    // Reads a CSV file: one row per vector, comma-separated doubles.
    // normalize: if true, divides every value by maxValue (e.g. 255.0 for pixel data)
    // Returns the number of rows successfully read.
    // skipFirstColumn: if true, ignores column 0 of each row (e.g. a label/ID
    // column that isn't part of the actual vector).
    int readDataset(const std::string& filename, double normalize = 1.0, bool skipFirstColumn = false);

    void print(int maxRows = -1) const;   // maxRows = -1 means print everything
};

#endif // VECTORDATASET_H