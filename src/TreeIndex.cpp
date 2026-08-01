#include "TreeIndex.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>

VectorDataset TreeIndex::dataset = VectorDataset(0);
int TreeIndex::leafCapacity = 50;

// ---------- TreeNode ----------

TreeNode::~TreeNode() {
    delete left;
    delete right;
}

// ---------- TreeIndex (base) ----------

TreeIndex::~TreeIndex() {
    delete root;
}

void TreeIndex::AssignDataset(const VectorDataset& ds) {
    dataset = ds;
}

const VectorDataset& TreeIndex::GetDataset() { return dataset; }
int TreeIndex::GetDatasetSize() { return dataset.size(); }
int TreeIndex::GetDatasetDimension() { return dataset.getDimension(); }

void TreeIndex::SetLeafCapacity(int capacity) {
    if (capacity < 1)
        throw std::invalid_argument("TreeIndex::SetLeafCapacity : capacity must be >= 1");
    leafCapacity = capacity;
}

// Bounded max-heap "offer": keeps at most k candidates, always evicting
// the current worst (largest distance) when a closer one shows up.
// Same idea as BruteForceKNN's heap, factored out here since both KD-
// and RP-tree leaf scans need identical logic.
void TreeIndex::offerCandidate(std::vector<std::pair<double,int>>& best, int k,
                                double dist, int index) {
    if (static_cast<int>(best.size()) < k) {
        best.push_back({dist, index});
        std::push_heap(best.begin(), best.end());
    } else if (dist < best.front().first) {
        std::pop_heap(best.begin(), best.end());
        best.back() = {dist, index};
        std::push_heap(best.begin(), best.end());
    }
}

void TreeIndex::searchLeafLinear(const DataVector& query, int k, TreeNode* node,
                                  std::vector<std::pair<double,int>>& best) const {
    for (int idx : node->indices) {
        const DataVector& candidate = dataset.getVector(idx);
        if (candidate == query) continue;
        double dist = query.distanceTo(candidate);
        offerCandidate(best, k, dist, idx);
    }
}

// ---------- KDTreeIndex ----------

KDTreeIndex::KDTreeIndex() {
    BuildIndex();
}

KDTreeIndex::~KDTreeIndex() {}

KDTreeIndex& KDTreeIndex::GetInstance() {
    static KDTreeIndex instance;
    return instance;
}

void KDTreeIndex::BuildIndex() {
    delete root;
    std::vector<int> allIndices(GetDatasetSize());
    for (int i = 0; i < GetDatasetSize(); ++i) allIndices[i] = i;
    root = buildTree(std::move(allIndices), 0);
}

TreeNode* KDTreeIndex::buildTree(std::vector<int> indices, int depth) {
    TreeNode* node = new TreeNode();

    if (static_cast<int>(indices.size()) <= leafCapacity) {
        node->isLeaf = true;
        node->indices = std::move(indices);
        return node;
    }

    int axis = depth % GetDatasetDimension();

    std::sort(indices.begin(), indices.end(), [axis](int a, int b) {
        return TreeIndex::GetDataset().getVector(a).getValues()[axis]
             < TreeIndex::GetDataset().getVector(b).getValues()[axis];
    });

    double medianValue = dataset.getVector(indices[indices.size() / 2]).getValues()[axis];

    std::vector<int> leftIdx, rightIdx;
    for (int idx : indices) {
        if (dataset.getVector(idx).getValues()[axis] <= medianValue)
            leftIdx.push_back(idx);
        else
            rightIdx.push_back(idx);
    }

    // Safety valve: if the split didn't actually separate the set (e.g.
    // every remaining point ties on this axis), stop here as a leaf
    // instead of recursing forever on an unchanged set.
    if (leftIdx.empty() || rightIdx.empty()) {
        node->isLeaf = true;
        node->indices = std::move(indices);
        return node;
    }

    node->isLeaf = false;
    node->splitValue = medianValue;
    node->left  = buildTree(std::move(leftIdx), depth + 1);
    node->right = buildTree(std::move(rightIdx), depth + 1);
    return node;
}

void KDTreeIndex::AddData(const DataVector& v) {
    dataset.addVector(v);
    BuildIndex();
}

void KDTreeIndex::RemoveData(const DataVector& v) {
    auto& raw = dataset.getData();
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == v) {
            raw.erase(raw.begin() + i);
            break;
        }
    }
    BuildIndex();
}

std::vector<std::pair<double,int>> KDTreeIndex::Search(const DataVector& query, int k) const {
    if (k <= 0 || k > GetDatasetSize())
        throw std::invalid_argument("KDTreeIndex::Search : invalid k");

    std::vector<std::pair<double,int>> best;
    searchRecursive(root, query, 0, k, best);
    std::sort_heap(best.begin(), best.end());   // ascending by distance
    return best;
}

bool KDTreeIndex::searchRecursive(TreeNode* node, const DataVector& query, int depth, int k,
                                   std::vector<std::pair<double,int>>& best) const {
    if (node->isLeaf) {
        searchLeafLinear(query, k, node, best);
        return false;
    }

    int axis = depth % GetDatasetDimension();
    double queryVal = query.getValues()[axis];

    TreeNode* nearChild = (queryVal <= node->splitValue) ? node->left : node->right;
    TreeNode* farChild  = (queryVal <= node->splitValue) ? node->right : node->left;

    searchRecursive(nearChild, query, depth + 1, k, best);

    // Distance from the query to the splitting boundary is a lower bound
    // on the distance to ANY point on the far side. Only cross over if
    // that bound is still smaller than our current worst kept candidate
    // - i.e. the far side could still hold something closer.
    double distToBoundary = std::fabs(queryVal - node->splitValue);
    bool needFarSide = (static_cast<int>(best.size()) < k) ||
                        (distToBoundary < best.front().first);

    if (needFarSide) {
        searchRecursive(farChild, query, depth + 1, k, best);
    }

    return false;
}

int KDTreeIndex::computeDepthHelper(TreeNode* node) {
    if (node == nullptr) return 0;
    if (node->isLeaf) return 1;
    return 1 + std::max(computeDepthHelper(node->left), computeDepthHelper(node->right));
}

int KDTreeIndex::GetTreeDepth() const {
    return computeDepthHelper(root);
}