#ifndef DATAVECTOR_H
#define DATAVECTOR_H

#include <vector>
#include <iostream>
#include <stdexcept>

class DataVector {
private:
    std::vector<double> components;

public:
    // explicit prevents accidental implicit conversion from int, e.g. DataVector d = 5;
    explicit DataVector(int dimension = 0);

    DataVector(const DataVector& other);
    DataVector& operator=(const DataVector& other);
    ~DataVector();

    void setDimension(int dimension);
    void assign(const std::vector<double>& values);

    int getDimension() const;
    const std::vector<double>& getValues() const;

    DataVector operator+(const DataVector& other) const;
    DataVector operator-(const DataVector& other) const;
    double operator*(const DataVector& other) const;   // dot product
    bool operator==(const DataVector& other) const;

    double norm() const;                                // Euclidean (L2) norm
    double distanceTo(const DataVector& other) const;    // Euclidean distance

    friend std::ostream& operator<<(std::ostream& os, const DataVector& dv);
};

#endif // DATAVECTOR_H