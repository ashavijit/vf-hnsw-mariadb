#include "standard.h"
#include "distance.h"
#include <queue>
#include <unordered_set>
#include <algorithm>

using DistId = std::pair<float, uint32_t>;
using MinHeap = std::priority_queue<DistId, std::vector<DistId>, std::greater<DistId>>;
using MaxHeap = std::priority_queue<DistId>;

std::vector<uint32_t> standard_hnsw_search(const HNSWGraph& graph, const std::vector<float>& query, int ef, int k) {
    uint32_t entry = graph.entry_point;
    
    for (int l = graph.max_layer; l > 0; --l) {
        bool changed = true;
        while (changed) {
            changed = false;
            float d = l2_sq(query.data(), graph.vec(entry), graph.dim);
            for (uint32_t neighbor : graph.nodes[entry].neighbors[l]) {
                float nd = l2_sq(query.data(), graph.vec(neighbor), graph.dim);
                if (nd < d) {
                    d = nd;
                    entry = neighbor;
                    changed = true;
                }
            }
        }
    }

    MinHeap candidates;
    MaxHeap results;
    std::unordered_set<uint32_t> visited;

    float dist = l2_sq(query.data(), graph.vec(entry), graph.dim);
    candidates.emplace(dist, entry);
    results.emplace(dist, entry);
    visited.insert(entry);

    while (!candidates.empty()) {
        auto current = candidates.top();
        candidates.pop();

        if (current.first > results.top().first) {
            break;
        }

        for (uint32_t neighbor : graph.nodes[current.second].neighbors[0]) {
            if (visited.find(neighbor) == visited.end()) {
                visited.insert(neighbor);
                float nd = l2_sq(query.data(), graph.vec(neighbor), graph.dim);

                if (results.size() < static_cast<size_t>(ef) || nd < results.top().first) {
                    candidates.emplace(nd, neighbor);
                    results.emplace(nd, neighbor);
                    if (results.size() > static_cast<size_t>(ef)) {
                        results.pop();
                    }
                }
            }
        }
    }

    std::vector<DistId> res;
    res.reserve(results.size());
    while (!results.empty()) {
        res.push_back(results.top());
        results.pop();
    }
    std::sort(res.begin(), res.end());

    std::vector<uint32_t> final_results;
    for (size_t i = 0; i < std::min((size_t)k, res.size()); ++i) {
        final_results.push_back(res[i].second);
    }
    return final_results;
}
