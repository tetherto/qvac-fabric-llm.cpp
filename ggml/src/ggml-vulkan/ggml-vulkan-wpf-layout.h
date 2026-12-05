#pragma once

#include <array>
#include <cstdint>

#include "vulkan-shaders/flash_attn_shared.h"

namespace ggml_vk_wpf_layout {

enum class matrix : uint32_t { a, b, accumulator };
constexpr uint32_t tile = FA_SHARED_PROBE_TILE, lanes = FA_SHARED_PROBE_LANES, record = 1 + tile;
constexpr uint32_t unused = FA_SHARED_PROBE_UNUSED;
using readback = std::array<uint32_t, 3 * lanes * record>;

struct difference {
    matrix type;
    uint32_t lane;
    int element; // -1 denotes length
    uint32_t got, want;
};

inline uint32_t expected(matrix type, uint32_t lane, uint32_t i) {
    switch (type) {
        case matrix::a: return (lane % tile) * tile + i;
        case matrix::b: return i * tile + lane % tile;
        case matrix::accumulator: return i < tile / 2 ? (2 * i + lane / tile) * tile + lane % tile : unused;
    }
    return unused;
}

inline bool check_lane(const readback & data, matrix type, uint32_t lane, difference & diff) {
    const auto * row = data.data() + (uint32_t(type) * lanes + lane) * record;
    const uint32_t length = type == matrix::accumulator ? tile / 2 : tile;
    if (row[0] != length) {
        diff = {type, lane, -1, row[0], length};
        return false;
    }
    for (uint32_t i = 0; i < tile; ++i) {
        const uint32_t want = expected(type, lane, i);
        if (row[1 + i] != want) {
            diff = {type, lane, int(i), row[1 + i], want};
            return false;
        }
    }
    return true;
}

inline bool check_matrix(const readback & data, matrix type, difference & diff) {
    for (uint32_t lane = 0; lane < lanes; ++lane) {
        if (!check_lane(data, type, lane, diff)) {
            return false;
        }
    }
    return true;
}

inline bool matches(const readback & data, difference & diff) {
    return check_matrix(data, matrix::a, diff) && check_matrix(data, matrix::b, diff) &&
           check_matrix(data, matrix::accumulator, diff);
}

} // namespace ggml_vk_wpf_layout
