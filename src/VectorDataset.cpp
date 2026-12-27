#include "VectorDataset.h"
#include <fstream>
#include <sstream>
#include <iostream>
#include <stdexcept>

VectorDataset::VectorDataset(int numVectors) {
    data.resize(numVectors);
}

VectorDataset::VectorDataset(const VectorDataset& other) {
    data = other.data;
}

VectorDataset& VectorDataset::operator=(const VectorDataset& other) {
    if (this != &other) {
        data = other.data;
    }
    return *this;
}

VectorDataset::~VectorDataset() {
    data.clear();
}

int VectorDataset::size() const {
    return static_cast<int>(data.size());
}

int VectorDataset::getDimension() const {
    if (data.empty()) return 0;
    return data[0].getDimension();
}

const DataVector& VectorDataset::getVector(int index) const {
    if (index < 0 || index >= size())
        throw std::out_of_range("VectorDataset::getVector : index out of range");
    return data[index];
}

std::vector<DataVector>& VectorDataset::getData() {
    return data;
}

const std::vector<DataVector>& VectorDataset::getData() const {
    return data;
}

void VectorDataset::addVector(const DataVector& v) {
    data.push_back(v);
}

int VectorDataset::readDataset(const std::string& filename, double normalize, bool skipFirstColumn) {
    std::ifstream file(filename);
    if (!file.is_open()) {
        std::cerr << "VectorDataset::readDataset : could not open file: " << filename << "\n";
        return 0;
    }

    data.clear();
    std::string line;
    int rowsRead = 0;
    int expectedDim = -1;
    int lineNumber = 0;        // 1-based line in the file, for messages
    bool firstLine = true;     // a non-numeric first line is a header

    while (std::getline(file, line)) {
        ++lineNumber;
        if (line.empty()) continue;
        bool isFirstLine = firstLine;
        firstLine = false;

        std::stringstream ss(line);
        std::string cell;
        std::vector<double> values;
        bool firstCell = true;
        bool rowOk = true;

        while (std::getline(ss, cell, ',')) {
            if (skipFirstColumn && firstCell) {
                firstCell = false;
                continue;   // discard the label/ID column
            }
            firstCell = false;

            try {
                values.push_back(std::stod(cell) / normalize);
            } catch (const std::exception&) {
                // A header such as "label,pixel1,..." is expected, not an error.
                if (!isFirstLine)
                    std::cerr << "VectorDataset::readDataset : bad value '" << cell
                              << "' on line " << lineNumber << ", skipping row\n";
                rowOk = false;
                break;
            }
        }

        if (!rowOk || values.empty()) continue;

        if (expectedDim == -1) {
            expectedDim = static_cast<int>(values.size());
        } else if (static_cast<int>(values.size()) != expectedDim) {
            std::cerr << "VectorDataset::readDataset : line " << lineNumber
                       << " has " << values.size() << " columns, expected "
                       << expectedDim << ", skipping row\n";
            continue;
        }

        DataVector dv(static_cast<int>(values.size()));
        dv.assign(values);
        data.push_back(dv);
        rowsRead++;
    }

    file.close();
    return rowsRead;
}

void VectorDataset::print(int maxRows) const {
    int rowsToPrint = (maxRows == -1) ? size() : std::min(maxRows, size());
    for (int i = 0; i < rowsToPrint; ++i) {
        std::cout << data[i] << "\n";
    }
}