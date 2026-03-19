#pragma once

#include "graph.h"
#include <vector>

std::vector<uint32_t> standard_hnsw_search(
    const HNSWGraph& graph, 
    const std::vector<float>& query, 
    int ef, 
    int k
);
