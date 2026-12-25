#ifndef TREEINDEX_H
#define TREEINDEX_H

#include "VectorDataset.h"
#include "DataVector.h"
#include <vector>
#include <utility>
#include <random>

// One node of a binary space-partitioning tree used by tree-based ANN
// indices (KD-tree now, RP-tree in the next step). Leaf nodes store the
// point indices belonging to their region directly; internal nodes store
// a splitting rule (a threshold value) plus two children.
struct TreeNode {
    std::vector<int> indices;
    TreeNode* left  = nullptr;
    TreeNode* right = nullptr;
    bool isLeaf = true;
    double splitValue = 0.0;
    int splitAxis = -1;                 // KD-tree: which dimension this node splits on
    std::vector<double> splitVector;   // empty for KD-tree nodes (axis-aligned);
                                        // populated for RP-tree nodes (projection direction)


    TreeNode() = default;
    ~TreeNode();   // recursively deletes left/right
};

// Abstract base for tree-based Approximate Nearest Neighbour indices.
// Holds the single dataset shared by every concrete index (all index
// types search over the same underlying data) and the leaf-level
// linear-scan search routine shared by every concrete index type.
//
// IMPORTANT: GetInstance() on a derived class takes no arguments (per the
// required singleton interface), so configuration - AssignDataset /
// SetLeafCapacity - MUST happen before the first call to a derived
// class's GetInstance(), since that call is what triggers the first
// tree build.
class TreeIndex {
protected:
    static VectorDataset dataset;
    static int leafCapacity;
    mutable long long lastVisitedCount = 0;   // points distance-compared in the most recent Search()

    TreeNode* root = nullptr;

    TreeIndex() = default;
    virtual ~TreeIndex();

    static void offerCandidate(std::vector<std::pair<double,int>>& best, int k,
                                double dist, int index);

    void searchLeafLinear(const DataVector& query, int k, TreeNode* node,
                           std::vector<std::pair<double,int>>& best) const;

public:
    TreeIndex(const TreeIndex&) = delete;
    TreeIndex& operator=(const TreeIndex&) = delete;

    static void AssignDataset(const VectorDataset& ds);
    static const VectorDataset& GetDataset();
    static int GetDatasetSize();
    static int GetDatasetDimension();
    static void SetLeafCapacity(int capacity);
    long long GetLastVisitedCount() const { return lastVisitedCount; }
};

class KDTreeIndex : public TreeIndex {
private:
    KDTreeIndex();
    TreeNode* buildTree(std::vector<int> indices, int depth);
    int highestVarianceAxis(const std::vector<int>& indices);
    bool searchRecursive(TreeNode* node, const DataVector& query, int depth, int k,
                          std::vector<std::pair<double,int>>& best) const;
    static int computeDepthHelper(TreeNode* node);

public:
    static KDTreeIndex& GetInstance();
    ~KDTreeIndex() override;

    void BuildIndex();
    void AddData(const DataVector& v);
    void RemoveData(const DataVector& v);
    std::vector<std::pair<double,int>> Search(const DataVector& query, int k) const;
    int GetTreeDepth() const;   // diagnostic: useful here and in benchmarking later
};

class RPTreeIndex : public TreeIndex {
private:
    static std::mt19937 rng;

    RPTreeIndex();
    TreeNode* buildTree(std::vector<int> indices, int depth);
    bool searchRecursive(TreeNode* node, const DataVector& query, int k,
                          std::vector<std::pair<double,int>>& best) const;
    static int computeDepthHelper(TreeNode* node);

    static std::vector<double> randomUnitVector(int dimension);
    static double project(const DataVector& v, const std::vector<double>& direction);
    static double estimateDiameter(const std::vector<int>& indices);

public:
    static RPTreeIndex& GetInstance();
    ~RPTreeIndex() override;

    void BuildIndex();
    void AddData(const DataVector& v);
    void RemoveData(const DataVector& v);
    std::vector<std::pair<double,int>> Search(const DataVector& query, int k) const;
    int GetTreeDepth() const;
};

#endif // TREEINDEX_H