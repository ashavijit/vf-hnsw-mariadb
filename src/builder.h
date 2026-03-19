#pragma once

#include "graph.h"
#include <vector>

void build_hnsw(HNSWGraph& graph, int M, int ef_construction, const std::vector<float>& data, int dim);
