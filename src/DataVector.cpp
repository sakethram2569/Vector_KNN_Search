#include "DataVector.h"
#include <cmath>

DataVector::DataVector(int dimension) {
    components.resize(dimension, 0.0);
}

DataVector::DataVector(const DataVector& other) {
    components = other.components;
}

DataVector& DataVector::operator=(const DataVector& other) {
    if (this != &other) {
        components = other.components;
    }
    return *this;
}

DataVector::~DataVector() {
    components.clear();
}

void DataVector::setDimension(int dimension) {
    components.clear();
    components.resize(dimension, 0.0);
}

void DataVector::assign(const std::vector<double>& values) {
    components = values;
}

int DataVector::getDimension() const {
    return static_cast<int>(components.size());
}

const std::vector<double>& DataVector::getValues() const {
    return components;
}

DataVector DataVector::operator+(const DataVector& other) const {
    if (getDimension() != other.getDimension())
        throw std::invalid_argument("DataVector::operator+ : dimension mismatch");
    DataVector result(getDimension());
    for (int i = 0; i < getDimension(); ++i)
        result.components[i] = components[i] + other.components[i];
    return result;
}

DataVector DataVector::operator-(const DataVector& other) const {
    if (getDimension() != other.getDimension())
        throw std::invalid_argument("DataVector::operator- : dimension mismatch");
    DataVector result(getDimension());
    for (int i = 0; i < getDimension(); ++i)
        result.components[i] = components[i] - other.components[i];
    return result;
}

double DataVector::operator*(const DataVector& other) const {
    if (getDimension() != other.getDimension())
        throw std::invalid_argument("DataVector::operator* : dimension mismatch");
    double result = 0.0;
    for (int i = 0; i < getDimension(); ++i)
        result += components[i] * other.components[i];
    return result;
}

bool DataVector::operator==(const DataVector& other) const {
    return components == other.components;
}

double DataVector::norm() const {
    double sumSquares = 0.0;
    for (double c : components) sumSquares += c * c;
    return std::sqrt(sumSquares);
}

double DataVector::distanceTo(const DataVector& other) const {
    // Same result as (*this - other).norm(), but without building a
    // temporary DataVector (a heap allocation) on every call. This runs
    // 60,000 times per query, so the allocation dominated the cost.
    if (getDimension() != other.getDimension())
        throw std::invalid_argument("DataVector::distanceTo : dimension mismatch");
    double sum = 0.0;
    for (int i = 0; i < getDimension(); ++i) {
        double diff = components[i] - other.components[i];
        sum += diff * diff;
    }
    return std::sqrt(sum);
}

std::ostream& operator<<(std::ostream& os, const DataVector& dv) {
    os << "[";
    for (size_t i = 0; i < dv.components.size(); ++i) {
        os << dv.components[i];
        if (i + 1 < dv.components.size()) os << ", ";
    }
    os << "]";
    return os;
}