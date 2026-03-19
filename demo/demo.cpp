#include <iostream>
#include <vector>
#include <random>
#include <chrono>
#include <iomanip>
#include <algorithm>

#include "graph.h"
#include "builder.h"
#include "standard.h"
#include "vf_search.h"
#include "distance.h"

int main() {
    int num_vectors = 2000;
    int dim = 32;
    int M = 16;
    int ef_construction = 200;
    int num_queries = 100;
    int K = 10;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    std::vector<float> data(num_vectors * dim);
    for (int i = 0; i < num_vectors * dim; ++i) {
        data[i] = dist(rng);
    }

    std::vector<float> queries(num_queries * dim);
    for (int i = 0; i < num_queries * dim; ++i) {
        queries[i] = dist(rng);
    }

    auto start_build = std::chrono::high_resolution_clock::now();
    HNSWGraph graph;
    build_hnsw(graph, M, ef_construction, data, dim);
    auto end_build = std::chrono::high_resolution_clock::now();
    double build_time = std::chrono::duration<double>(end_build - start_build).count();

    std::cout << "Building index: " << num_vectors << " vectors, dim=" << dim 
              << ", M=" << M << ", ef_construction=" << ef_construction << "\n";
    std::cout << "Done in " << std::fixed << std::setprecision(2) << build_time << "s\n\n";

    std::vector<std::vector<uint32_t>> ground_truth(num_queries);
    for (int q = 0; q < num_queries; ++q) {
        const float* query = queries.data() + q * dim;
        std::vector<std::pair<float, uint32_t>> dists;
        dists.reserve(num_vectors);
        for (int i = 0; i < num_vectors; ++i) {
            float d = l2_sq(query, graph.vec(i), dim);
            dists.emplace_back(d, i);
        }
        std::sort(dists.begin(), dists.end());
        for (int i = 0; i < K; ++i) {
            ground_truth[q].push_back(dists[i].second);
        }
    }

    auto calc_recall = [&](const std::vector<std::vector<uint32_t>>& results) {
        int hits = 0;
        for (int q = 0; q < num_queries; ++q) {
            for (uint32_t res : results[q]) {
                if (std::find(ground_truth[q].begin(), ground_truth[q].end(), res) != ground_truth[q].end()) {
                    hits++;
                }
            }
        }
        return static_cast<double>(hits) / (num_queries * K);
    };

    std::vector<int> efs = {10, 20, 50};
    for (int ef : efs) {
        std::vector<std::vector<uint32_t>> std_results(num_queries);
        std::vector<std::vector<uint32_t>> vf_results(num_queries);

        for (int q = 0; q < num_queries; ++q) {
            std::vector<float> query(queries.begin() + q * dim, queries.begin() + (q + 1) * dim);
            std_results[q] = standard_hnsw_search(graph, query, ef, K);
            vf_results[q] = vf_search(graph, query, ef, K);
        }

        double std_rec = calc_recall(std_results);
        double vf_rec = calc_recall(vf_results);
        
        double diff = vf_rec - std_rec;
        double pct_diff = 0.0;
        if (std_rec > 0) {
            pct_diff = (diff / std_rec) * 100.0;
        }

        std::cout << "ef=" << ef << "   "
                  << "Standard recall@" << K << ": " << std::fixed << std::setprecision(3) << std_rec << "   "
                  << "VF-HNSW recall@" << K << ": " << std::fixed << std::setprecision(3) << vf_rec << "   ";
        
        if (pct_diff >= 0) {
            std::cout << "(+" << std::fixed << std::setprecision(1) << pct_diff << "%)\n";
        } else {
            std::cout << "(" << std::fixed << std::setprecision(1) << pct_diff << "%)\n";
        }
        
    }

    return 0;
}
