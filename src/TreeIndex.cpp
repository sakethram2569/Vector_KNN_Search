#include "TreeIndex.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <random>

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
        ++lastVisitedCount;
        const DataVector& candidate = dataset.getVector(idx);
        double dist = query.distanceTo(candidate);
        if (dist == 0.0) continue;   // the point itself (all components equal)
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

int KDTreeIndex::highestVarianceAxis(const std::vector<int>& indices) {
    int dim = GetDatasetDimension();
    std::vector<double> sum(dim, 0.0), sumSq(dim, 0.0);
    for (int idx : indices) {
        const std::vector<double>& v = dataset.getVector(idx).getValues();
        for (int d = 0; d < dim; ++d) {
            sum[d] += v[d];
            sumSq[d] += v[d] * v[d];
        }
    }
    int bestAxis = 0;
    double bestVar = -1.0;
    double n = static_cast<double>(indices.size());
    for (int d = 0; d < dim; ++d) {
        double mean = sum[d] / n;
        double var = sumSq[d] / n - mean * mean;   // E[x^2] - (E[x])^2
        if (var > bestVar) { bestVar = var; bestAxis = d; }
    }
    return bestAxis;
}

TreeNode* KDTreeIndex::buildTree(std::vector<int> indices, int depth) {
    TreeNode* node = new TreeNode();

    if (static_cast<int>(indices.size()) <= leafCapacity) {
        node->isLeaf = true;
        node->indices = std::move(indices);
        return node;
    }

    (void)depth;
    // Split on the dimension where these points are most spread out
    // (highest variance). Cycling through dimensions in order (depth % d)
    // fails on images: the first dimensions are border pixels that are 0 in
    // almost every image, so the "split" separates almost nothing.
    int axis = highestVarianceAxis(indices);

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
    node->splitAxis = axis;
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

    lastVisitedCount = 0;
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

    int axis = node->splitAxis;          // chosen when the tree was built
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

// ---------- RPTreeIndex ----------

std::mt19937 RPTreeIndex::rng(std::random_device{}());

std::vector<double> RPTreeIndex::randomUnitVector(int dimension) {
    std::normal_distribution<double> gauss(0.0, 1.0);
    std::vector<double> v(dimension);
    double normSq = 0.0;
    for (int i = 0; i < dimension; ++i) {
        v[i] = gauss(rng);
        normSq += v[i] * v[i];
    }
    double norm = std::sqrt(normSq);
    if (norm < 1e-12) { v[0] = 1.0; norm = 1.0; }   // astronomically unlikely all-zero draw
    for (int i = 0; i < dimension; ++i) v[i] /= norm;
    return v;
}

double RPTreeIndex::project(const DataVector& v, const std::vector<double>& direction) {
    double sum = 0.0;
    const auto& vals = v.getValues();
    for (size_t i = 0; i < direction.size(); ++i) sum += vals[i] * direction[i];
    return sum;
}

// 2-approximate diameter via the farthest-point heuristic: pick any point,
// find the point farthest from it (a), then the point farthest from a (b).
// dist(a,b) is within a factor of 2 of the true diameter, at O(n) cost
// instead of O(n^2) exact pairwise comparison - what makes this usable at
// the root of a 60K-point tree.
double RPTreeIndex::estimateDiameter(const std::vector<int>& indices) {
    if (indices.size() <= 1) return 0.0;
    int anchor = indices[0];
    int a = anchor;
    double best = -1.0;
    for (int idx : indices) {
        double d = dataset.getVector(anchor).distanceTo(dataset.getVector(idx));
        if (d > best) { best = d; a = idx; }
    }
    int b = a;
    best = -1.0;
    for (int idx : indices) {
        double d = dataset.getVector(a).distanceTo(dataset.getVector(idx));
        if (d > best) { best = d; b = idx; }
    }
    return dataset.getVector(a).distanceTo(dataset.getVector(b));
}

RPTreeIndex::RPTreeIndex() { BuildIndex(); }
RPTreeIndex::~RPTreeIndex() {}

RPTreeIndex& RPTreeIndex::GetInstance() {
    static RPTreeIndex instance;
    return instance;
}

void RPTreeIndex::BuildIndex() {
    delete root;
    std::vector<int> allIndices(GetDatasetSize());
    for (int i = 0; i < GetDatasetSize(); ++i) allIndices[i] = i;
    root = buildTree(std::move(allIndices), 0);
}

TreeNode* RPTreeIndex::buildTree(std::vector<int> indices, int depth) {
    TreeNode* node = new TreeNode();

    if (static_cast<int>(indices.size()) <= leafCapacity) {
        node->isLeaf = true;
        node->indices = std::move(indices);
        return node;
    }

    int dimension = GetDatasetDimension();
    std::vector<double> direction = randomUnitVector(dimension);

    std::vector<double> projections;
    projections.reserve(indices.size());
    for (int idx : indices)
        projections.push_back(project(dataset.getVector(idx), direction));

    std::vector<double> sortedProj = projections;
    std::sort(sortedProj.begin(), sortedProj.end());
    double median = sortedProj[sortedProj.size() / 2];

    double diameter = estimateDiameter(indices);
    std::uniform_real_distribution<double> unif(-1.0, 1.0);
    double delta = 0.06 * diameter / std::sqrt(static_cast<double>(dimension)) * unif(rng);
    double threshold = median + delta;

    std::vector<int> leftIdx, rightIdx;
    for (size_t i = 0; i < indices.size(); ++i) {
        if (projections[i] <= threshold) leftIdx.push_back(indices[i]);
        else rightIdx.push_back(indices[i]);
    }

    // Safety valve: same reasoning as the KD-tree's - if the perturbed
    // median still fails to separate the points, stop as a leaf instead
    // of recursing forever on an unchanged set.
    if (leftIdx.empty() || rightIdx.empty()) {
        node->isLeaf = true;
        node->indices = std::move(indices);
        return node;
    }

    node->isLeaf = false;
    node->splitVector = direction;
    node->splitValue = threshold;
    node->left  = buildTree(std::move(leftIdx), depth + 1);
    node->right = buildTree(std::move(rightIdx), depth + 1);
    return node;
}

void RPTreeIndex::AddData(const DataVector& v) {
    dataset.addVector(v);
    BuildIndex();
}

void RPTreeIndex::RemoveData(const DataVector& v) {
    auto& raw = dataset.getData();
    for (size_t i = 0; i < raw.size(); ++i) {
        if (raw[i] == v) {
            raw.erase(raw.begin() + i);
            break;
        }
    }
    BuildIndex();
}

std::vector<std::pair<double,int>> RPTreeIndex::Search(const DataVector& query, int k) const {
    if (k <= 0 || k > GetDatasetSize())
        throw std::invalid_argument("RPTreeIndex::Search : invalid k");

    lastVisitedCount = 0;
    std::vector<std::pair<double,int>> best;
    searchRecursive(root, query, k, best);
    std::sort_heap(best.begin(), best.end());
    return best;
}

bool RPTreeIndex::searchRecursive(TreeNode* node, const DataVector& query, int k,
                                   std::vector<std::pair<double,int>>& best) const {
    if (node->isLeaf) {
        searchLeafLinear(query, k, node, best);
        return false;
    }

    double queryProj = project(query, node->splitVector);

    TreeNode* nearChild = (queryProj <= node->splitValue) ? node->left : node->right;
    TreeNode* farChild  = (queryProj <= node->splitValue) ? node->right : node->left;

    searchRecursive(nearChild, query, k, best);

    // splitVector is a unit vector, so |queryProj - splitValue| is exactly
    // the perpendicular distance from the query to the splitting hyperplane
    // - same lower-bound pruning argument as the KD-tree, generalised from
    // an axis to an arbitrary direction.
    double distToBoundary = std::fabs(queryProj - node->splitValue);
    bool needFarSide = (static_cast<int>(best.size()) < k) ||
                        (distToBoundary < best.front().first);

    if (needFarSide) {
        searchRecursive(farChild, query, k, best);
    }

    return false;
}

int RPTreeIndex::computeDepthHelper(TreeNode* node) {
    if (node == nullptr) return 0;
    if (node->isLeaf) return 1;
    return 1 + std::max(computeDepthHelper(node->left), computeDepthHelper(node->right));
}

int RPTreeIndex::GetTreeDepth() const {
    return computeDepthHelper(root);
}