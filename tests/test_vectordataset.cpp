#include "VectorDataset.h"
#include <iostream>
#include <cassert>
#include <fstream>
#include <cmath>

bool approxEqual(double a, double b, double eps = 1e-9) {
    return std::fabs(a - b) < eps;
}

int main() {
    std::cout << "Running VectorDataset tests...\n";

    // --- construct a small CSV on disk for testing ---
    {
        std::ofstream out("tests/tmp_test_data.csv");
        out << "1.0,2.0,3.0\n";
        out << "4.0,5.0,6.0\n";
        out << "7.0,8.0,9.0\n";
        out.close();
    }

    VectorDataset ds;
    int rows = ds.readDataset("tests/tmp_test_data.csv");
    assert(rows == 3);
    assert(ds.size() == 3);
    assert(ds.getDimension() == 3);
    std::cout << "[PASS] readDataset loaded 3 rows of dimension 3\n";

    assert(approxEqual(ds.getVector(0).getValues()[0], 1.0));
    assert(approxEqual(ds.getVector(2).getValues()[2], 9.0));
    std::cout << "[PASS] getVector returns correct rows\n";

    // --- normalization ---
    VectorDataset dsNorm;
    dsNorm.readDataset("tests/tmp_test_data.csv", 10.0);
    assert(approxEqual(dsNorm.getVector(0).getValues()[0], 0.1));
    std::cout << "[PASS] normalize divides every value correctly\n";

    // --- malformed row handling ---
    {
        std::ofstream out("tests/tmp_test_bad.csv");
        out << "1.0,2.0,3.0\n";
        out << "bad,row,here\n";       // malformed values
        out << "4.0,5.0\n";            // wrong column count
        out << "7.0,8.0,9.0\n";
        out.close();
    }
    VectorDataset dsBad;
    int rowsBad = dsBad.readDataset("tests/tmp_test_bad.csv");
    assert(rowsBad == 2);  // only the two well-formed 3-column rows should survive
    std::cout << "[PASS] malformed/mismatched rows are skipped, not crashed on\n";

    // --- missing file ---
    VectorDataset dsMissing;
    int rowsMissing = dsMissing.readDataset("tests/does_not_exist.csv");
    assert(rowsMissing == 0);
    std::cout << "[PASS] missing file returns 0 rows instead of crashing\n";

    // --- addVector ---
    VectorDataset dsManual;
    DataVector v(2);
    v.assign({42.0, 43.0});
    dsManual.addVector(v);
    assert(dsManual.size() == 1);
    std::cout << "[PASS] addVector works\n";

    // --- skipFirstColumn (e.g. a label column like Fashion-MNIST's CSVs have) ---
    {
        std::ofstream out("tests/tmp_test_labeled.csv");
        out << "9,1.0,2.0,3.0\n";   // "9" is a fake label, should be dropped
        out << "0,4.0,5.0,6.0\n";
        out.close();
    }
    VectorDataset dsLabeled;
    int rowsLabeled = dsLabeled.readDataset("tests/tmp_test_labeled.csv", 1.0, true);
    assert(rowsLabeled == 2);
    assert(dsLabeled.getDimension() == 3);   // 3, not 4 — label column dropped
    assert(approxEqual(dsLabeled.getVector(0).getValues()[0], 1.0));
    std::cout << "[PASS] skipFirstColumn drops label column correctly\n";
    std::remove("tests/tmp_test_labeled.csv");

    // --- a header line (like Fashion-MNIST's "label,pixel1,...") is skipped ---
    {
        std::ofstream out("tests/tmp_test_header.csv");
        out << "label,pixel1,pixel2,pixel3\n";
        out << "9,1.0,2.0,3.0\n";
        out << "0,4.0,5.0,6.0\n";
        out.close();
    }
    VectorDataset dsHeader;
    int rowsHeader = dsHeader.readDataset("tests/tmp_test_header.csv", 1.0, true);
    assert(rowsHeader == 2);
    assert(approxEqual(dsHeader.getVector(0).getValues()[0], 1.0));
    std::cout << "[PASS] header line is skipped without a warning\n";
    std::remove("tests/tmp_test_header.csv");

    // cleanup
    std::remove("tests/tmp_test_data.csv");
    std::remove("tests/tmp_test_bad.csv");

    std::cout << "\nAll VectorDataset tests passed.\n";
    return 0;
}