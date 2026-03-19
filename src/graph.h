#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>

struct Node {
    uint32_t id;
    uint8_t  max_layer;
    std::vector<std::vector<uint32_t>> neighbors;
};

struct HNSWGraph {
    std::vector<Node>   nodes;
    std::vector<float>  vectors;
    uint32_t            entry_point = 0;
    int                 M = 16;
    int                 dim = 0;
    uint8_t             max_layer = 0;

    const float* vec(uint32_t id) const {
        return vectors.data() + static_cast<size_t>(id) * dim;
    }
};
