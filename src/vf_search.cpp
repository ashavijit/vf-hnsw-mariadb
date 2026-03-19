#include "vf_search.h"
#include "distance.h"
#include <queue>
#include <unordered_set>
#include <algorithm>
#include <limits>

using DistId = std::pair<float, uint32_t>;
using MinHeap = std::priority_queue<DistId, std::vector<DistId>, std::greater<DistId>>;
using MaxHeap = std::priority_queue<DistId>;

std::vector<uint32_t> vf_search(const HNSWGraph& graph, const std::vector<float>& query, int ef, int k) {
    uint32_t entry = graph.entry_point;
    
    std::unordered_set<uint32_t> visited;
    MinHeap candidates;
    MaxHeap results;

    float initial_dist = l2_sq(query.data(), graph.vec(entry), graph.dim);
    candidates.emplace(initial_dist, entry);
    results.emplace(initial_dist, entry);
    visited.insert(entry);

    while (!candidates.empty()) {
        auto current = candidates.top();
        candidates.pop();

        float d_curr = current.first;
        uint32_t curr = current.second;

        if (d_curr > results.top().first) {
            break;
        }

        float best_upper = std::numeric_limits<float>::infinity();
        int max_layer_of_curr = graph.nodes[curr].max_layer;
        
        for (int L = max_layer_of_curr; L >= 0; --L) {
            float layer_best = std::numeric_limits<float>::infinity();
            std::vector<std::pair<uint32_t, float>> cached_dists;
            cached_dists.reserve(graph.nodes[curr].neighbors[L].size());
            
            for (uint32_t neighbor : graph.nodes[curr].neighbors[L]) {
                float nd = l2_sq(query.data(), graph.vec(neighbor), graph.dim);
                cached_dists.emplace_back(neighbor, nd);
                if (nd < layer_best) {
                    layer_best = nd;
                }
            }

            bool should_expand;
            if (L == 0) {
                should_expand = true;
            } else {
                should_expand = (layer_best < best_upper);
            }

            if (layer_best < best_upper) {
                best_upper = layer_best;
            }

            if (!should_expand) {
                continue;
            }

            for (const auto& item : cached_dists) {
                uint32_t neighbor = item.first;
                if (visited.find(neighbor) == visited.end()) {
                    visited.insert(neighbor);
                    float d_N = item.second;
                    
                    if (results.size() < static_cast<size_t>(ef) || d_N < results.top().first) {
                        candidates.emplace(d_N, neighbor);
                        results.emplace(d_N, neighbor);
                        if (results.size() > static_cast<size_t>(ef)) {
                            results.pop();
                        }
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
