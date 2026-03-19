#include "builder.h"
#include "distance.h"
#include <cmath>
#include <random>
#include <queue>
#include <algorithm>
#include <unordered_set>

using DistId = std::pair<float, uint32_t>;
using MinHeap = std::priority_queue<DistId, std::vector<DistId>, std::greater<DistId>>;
using MaxHeap = std::priority_queue<DistId>;

static std::vector<uint32_t> search_layer(
    const HNSWGraph& graph,
    const float* query,
    uint32_t entry_point,
    int ef,
    int layer)
{
    MinHeap candidates;
    MaxHeap results;
    std::unordered_set<uint32_t> visited;

    float initial_dist = l2_sq(query, graph.vec(entry_point), graph.dim);
    candidates.emplace(initial_dist, entry_point);
    results.emplace(initial_dist, entry_point);
    visited.insert(entry_point);

    while (!candidates.empty()) {
        auto current = candidates.top();
        candidates.pop();

        float dist = current.first;
        uint32_t curr_node = current.second;

        if (dist > results.top().first) {
            break;
        }

        const auto& neighbors = graph.nodes[curr_node].neighbors[layer];
        for (uint32_t neighbor : neighbors) {
            if (visited.find(neighbor) == visited.end()) {
                visited.insert(neighbor);
                float d = l2_sq(query, graph.vec(neighbor), graph.dim);

                if (results.size() < static_cast<size_t>(ef) || d < results.top().first) {
                    candidates.emplace(d, neighbor);
                    results.emplace(d, neighbor);
                    if (results.size() > static_cast<size_t>(ef)) {
                        results.pop();
                    }
                }
            }
        }
    }

    std::vector<uint32_t> res;
    res.reserve(results.size());
    while (!results.empty()) {
        res.push_back(results.top().second);
        results.pop();
    }
    std::reverse(res.begin(), res.end());
    return res;
}

static std::vector<uint32_t> select_neighbors(
    const HNSWGraph& graph,
    const float* query,
    const std::vector<uint32_t>& candidates,
    int M)
{
    if (candidates.size() <= static_cast<size_t>(M)) {
        return candidates;
    }
    
    std::vector<DistId> candidate_dists;
    candidate_dists.reserve(candidates.size());
    for (uint32_t cand : candidates) {
        candidate_dists.emplace_back(l2_sq(query, graph.vec(cand), graph.dim), cand);
    }
    std::sort(candidate_dists.begin(), candidate_dists.end());

    std::vector<uint32_t> selected;
    selected.reserve(M);

    for (const auto& item : candidate_dists) {
        if (selected.size() >= static_cast<size_t>(M)) break;
        
        uint32_t curr = item.second;
        bool good = true;
        for (uint32_t sel : selected) {
            float dist_to_sel = l2_sq(graph.vec(curr), graph.vec(sel), graph.dim);
            if (dist_to_sel < item.first) {
                good = false;
                break;
            }
        }
        if (good) {
            selected.push_back(curr);
        }
    }

    if (selected.size() < static_cast<size_t>(M)) {
        for (const auto& item : candidate_dists) {
            if (selected.size() >= static_cast<size_t>(M)) break;
            if (std::find(selected.begin(), selected.end(), item.second) == selected.end()) {
                selected.push_back(item.second);
            }
        }
    }

    return selected;
}

void build_hnsw(HNSWGraph& graph, int M, int ef_construction, const std::vector<float>& data, int dim) {
    graph.M = M;
    graph.dim = dim;
    graph.vectors = data;
    size_t num_nodes = data.size() / dim;
    graph.nodes.resize(num_nodes);

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> unif(0.0, 1.0);
    double ml = 1.0 / std::log(static_cast<double>(M));

    for (size_t i = 0; i < num_nodes; ++i) {
        graph.nodes[i].id = static_cast<uint32_t>(i);
        int layer = static_cast<int>(-std::log(unif(rng)) * ml);
        graph.nodes[i].max_layer = static_cast<uint8_t>(layer);
        graph.nodes[i].neighbors.resize(layer + 1);
    }

    graph.entry_point = 0;
    graph.max_layer = graph.nodes[0].max_layer;

    for (size_t i = 1; i < num_nodes; ++i) {
        uint32_t curr_node = static_cast<uint32_t>(i);
        const float* curr_vec = graph.vec(curr_node);
        int curr_max_layer = graph.nodes[curr_node].max_layer;

        uint32_t entry = graph.entry_point;
        int max_layer = graph.max_layer;

        for (int l = max_layer; l > curr_max_layer; --l) {
            bool changed = true;
            while (changed) {
                changed = false;
                float d = l2_sq(curr_vec, graph.vec(entry), dim);
                for (uint32_t neighbor : graph.nodes[entry].neighbors[l]) {
                    float nd = l2_sq(curr_vec, graph.vec(neighbor), dim);
                    if (nd < d) {
                        d = nd;
                        entry = neighbor;
                        changed = true;
                    }
                }
            }
        }

        int search_layer_max = std::min(curr_max_layer, max_layer);
        for (int l = search_layer_max; l >= 0; --l) {
            std::vector<uint32_t> candidates = search_layer(graph, curr_vec, entry, ef_construction, l);
            std::vector<uint32_t> neighbors = select_neighbors(graph, curr_vec, candidates, M);

            for (uint32_t neighbor : neighbors) {
                graph.nodes[curr_node].neighbors[l].push_back(neighbor);
                graph.nodes[neighbor].neighbors[l].push_back(curr_node);
            }

            int layer_M = (l == 0) ? M * 2 : M;
            for (uint32_t neighbor : neighbors) {
                auto& n_list = graph.nodes[neighbor].neighbors[l];
                if (n_list.size() > static_cast<size_t>(layer_M)) {
                    n_list = select_neighbors(graph, graph.vec(neighbor), n_list, layer_M);
                }
            }
            
            if (!candidates.empty()) {
                entry = candidates[0];
            }
        }

        if (curr_max_layer > max_layer) {
            graph.entry_point = curr_node;
            graph.max_layer = curr_max_layer;
        }
    }
}
