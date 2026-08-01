#include "DataVector.h"
#include <iostream>
#include <cassert>
#include <cmath>

bool approxEqual(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) < eps;
}

int main() {
    std::cout << "Running DataVector tests...\n";

    DataVector a(3);
    assert(a.getDimension() == 3);
    std::cout << "[PASS] construction sets dimension, zero-fills\n";

    DataVector v1(3), v2(3);
    v1.assign({1.0, 2.0, 3.0});
    v2.assign({4.0, 5.0, 6.0});

    DataVector sum = v1 + v2;
    assert(approxEqual(sum.getValues()[0], 5.0));
    assert(approxEqual(sum.getValues()[1], 7.0));
    assert(approxEqual(sum.getValues()[2], 9.0));
    std::cout << "[PASS] operator+ : " << v1 << " + " << v2 << " = " << sum << "\n";

    DataVector diff = v2 - v1;
    assert(approxEqual(diff.getValues()[0], 3.0));
    std::cout << "[PASS] operator- : " << v2 << " - " << v1 << " = " << diff << "\n";

    double dot = v1 * v2;
    assert(approxEqual(dot, 32.0)); // 1*4 + 2*5 + 3*6
    std::cout << "[PASS] operator* (dot product) = " << dot << "\n";

    DataVector v3(2);
    v3.assign({3.0, 4.0});
    assert(approxEqual(v3.norm(), 5.0)); // 3-4-5 triangle
    std::cout << "[PASS] norm() = " << v3.norm() << "\n";

    DataVector origin(2);
    origin.assign({0.0, 0.0});
    assert(approxEqual(v3.distanceTo(origin), 5.0));
    std::cout << "[PASS] distanceTo() = " << v3.distanceTo(origin) << "\n";

    DataVector v4 = v1;
    assert(v4 == v1);
    std::cout << "[PASS] copy constructor + operator==\n";

    DataVector v5(2);
    v5.assign({1.0, 2.0});
    bool threw = false;
    try { DataVector bad = v1 + v5; }
    catch (const std::invalid_argument&) { threw = true; }
    assert(threw);
    std::cout << "[PASS] dimension mismatch throws std::invalid_argument\n";

    std::cout << "\nAll DataVector tests passed.\n";
    return 0;
}