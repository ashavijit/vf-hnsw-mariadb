#pragma once

#include "graph.h"
#include <vector>

std::vector<uint32_t> vf_search(
    const HNSWGraph& graph, 
    const std::vector<float>& query, 
    int ef, 
    int k
);
