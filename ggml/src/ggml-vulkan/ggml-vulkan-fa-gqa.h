#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace ggml_vk_fa {

enum class gqa_merge_mode : uint32_t { off = 0, resplit = 2 };

inline gqa_merge_mode parse_gqa_merge_mode(const char * value) {
    return value && std::strcmp(value, "0") == 0 ? gqa_merge_mode::off : gqa_merge_mode::resplit;
}

struct split_layout {
    uint32_t count;
    uint32_t keys;
};

struct decode_device {
    uint32_t cores;
    uint32_t waves_per_core;
    uint32_t workgroup_size;
    uint32_t subgroup_size;
};

struct split_limits {
    uint32_t groups_x;
    uint32_t storage_range;
    uint64_t bytes_per_split;
};

constexpr uint32_t ceil_div(uint32_t n, uint32_t d) {
    return n / d + (n % d != 0);
}

enum class split_reason {
    eligible, mode, not_cm1, multi_row, sparse, xe_active, per_type_k, not_gqa, no_packing, too_many_rows, xe_eligible,
    unsafe_partials, multi_stream, unknown_cores, unknown_waves, unknown_subgroup, short_tile,
};

struct gqa_grid {
    uint32_t tokens_per_wg;
    uint32_t groups_x;
    split_reason reason;

    constexpr bool merged() const { return tokens_per_wg > 1; }
    constexpr uint32_t push_rows(uint32_t n) const { return merged() ? tokens_per_wg : n; }
};

inline gqa_grid make_gqa_grid(bool enabled, bool cm1, ggml_type k_type, bool mr, bool sparse, bool xe,
                              uint32_t block_rows, uint32_t ratio, uint32_t tokens) {
    if (!enabled)   { return {1, tokens, split_reason::mode}; }
    if (!cm1)       { return {1, tokens, split_reason::not_cm1}; }
    if (mr)         { return {1, tokens, split_reason::multi_row}; }
    if (sparse)     { return {1, tokens, split_reason::sparse}; }
    if (xe)         { return {1, tokens, split_reason::xe_active}; }
    if (ggml_is_tbq_or_pq(k_type)) { return {1, tokens, split_reason::per_type_k}; }
    if (ratio <= 1) { return {1, tokens, split_reason::not_gqa}; }
    const uint32_t t = block_rows / ratio;
    if (std::min(t, tokens) <= 1) {
        return {1, tokens, split_reason::no_packing};
    }
    return {t, ceil_div(tokens, t), split_reason::eligible};
}

// Mirrors init_indices() for a dispatched GQA tile; padding rows never own an output.
constexpr uint32_t gqa_live_rows(uint32_t tokens, uint32_t ratio, uint32_t tokens_per_wg, uint32_t group) {
    return std::min(tokens_per_wg, tokens - group * tokens_per_wg) * ratio;
}

// A dead row's finite max narrows to -inf in a masked scalar/cm1 FP16 partial.
constexpr bool safe_gqa_partials(bool masked, bool f32acc, bool coopmat2) {
    return !masked || f32acc || coopmat2;
}

constexpr split_reason gqa_resplit_reason(gqa_grid grid, uint32_t tokens, uint32_t br, bool xe_eligible,
                                          bool safe_partials, uint32_t streams, decode_device device) {
    if (!grid.merged())                 { return grid.reason; }
    if (tokens > br)                    { return split_reason::too_many_rows; }
    if (xe_eligible)                    { return split_reason::xe_eligible; }
    if (!safe_partials)                 { return split_reason::unsafe_partials; }
    if (streams != 1)                   { return split_reason::multi_stream; }
    if (!device.cores)                  { return split_reason::unknown_cores; }
    if (!device.waves_per_core)         { return split_reason::unknown_waves; }
    if (!device.subgroup_size)          { return split_reason::unknown_subgroup; }
    return split_reason::eligible;
}

constexpr uint32_t legacy_groups_per_core = 2;

static inline split_layout legacy_split(uint32_t kv, uint32_t alignment, uint32_t requested) {
    if (requested <= 1) {
        return {requested, kv};
    }
    const uint32_t keys = (std::max(1u, kv / requested) + alignment - 1) & ~(alignment - 1);
    return {ceil_div(kv, keys), keys};
}

static inline split_layout decode_split(uint32_t cores, uint32_t kv, uint32_t alignment, uint32_t rows,
                                        uint32_t heads, uint32_t streams, split_limits limits) {
    const uint32_t requested = legacy_groups_per_core * cores / (rows * heads * streams);
    const split_layout legacy = legacy_split(kv, alignment, requested);
    const uint32_t capacity = uint32_t(std::min<uint64_t>(limits.groups_x / rows, limits.storage_range / limits.bytes_per_split));
    if (legacy.count <= capacity || legacy.count <= 1) {
        return legacy;
    }

    if (capacity <= 1) {
        return {1, kv};
    }

    // At a hard limit, round up before aligning so a trailing key cannot require an extra partition.
    const uint32_t keys = ceil_div(ceil_div(kv, capacity), alignment) * alignment;
    return {ceil_div(kv, keys), keys};
}

struct gqa_plan {
    gqa_grid grid;
    split_reason resplit;

    split_layout select_split(split_layout per_token, decode_device device, uint32_t kv, uint32_t alignment,
                              uint32_t heads, uint32_t streams, split_limits limits) const {
        return resplit == split_reason::eligible
            ? decode_split(device.cores, kv, alignment, grid.groups_x, heads, streams, limits) : per_token;
    }
};

inline gqa_plan make_gqa_plan(gqa_merge_mode mode, bool cm1, ggml_type k_type, bool mr, bool sparse, bool xe,
                              uint32_t br, uint32_t ratio, uint32_t tokens, bool xe_eligible, bool safe_partials,
                              uint32_t streams, decode_device device) {
    constexpr uint32_t min_tokens_without_resplit = 3;
    auto grid = make_gqa_grid(mode != gqa_merge_mode::off, cm1, k_type, mr, sparse, xe, br, ratio, tokens);
    const auto resplit = gqa_resplit_reason(grid, tokens, br, xe_eligible, safe_partials, streams, device);
    if (grid.merged() && resplit != split_reason::eligible &&
        std::min(grid.tokens_per_wg, tokens) < min_tokens_without_resplit) {
        grid = {1, tokens, split_reason::short_tile};
    }
    return {grid, resplit};
}

} // namespace ggml_vk_fa
