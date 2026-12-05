#pragma once

#include "ggml.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>

static inline size_t ggml_vk_buffer_capacity(
        uint64_t max_buffer_size,
        uint64_t max_memory_allocation_size,
        uint64_t max_storage_buffer_range,
        bool     shader_64b_indexing,
        bool     buffer_device_address) {
    (void) max_storage_buffer_range;
    (void) shader_64b_indexing;
    (void) buffer_device_address;

    uint64_t capacity = std::min({
        max_buffer_size,
        max_memory_allocation_size,
        (uint64_t) SIZE_MAX,
    });

    return (size_t) capacity;
}

class ggml_vk_staging_size {
public:
    ggml_vk_staging_size(uint64_t max_buffer_size, uint64_t block_size)
        : target(static_cast<size_t>(std::min({max_buffer_size, block_size, uint64_t{SIZE_MAX}}))) {}

    void add(size_t bytes) {
        total += std::min(bytes, target - total);
        largest = std::max(largest, bytes);
    }

    size_t size() const {
        // A single legal region may be larger than the preferred block.
        return std::max(total, largest);
    }

private:
    const size_t target;
    size_t total = 0;
    size_t largest = 0;
};

static inline bool ggml_vk_staging_fits(size_t capacity, size_t used, size_t bytes) {
    // The cursor starts at zero and advances only for regions that fit.
    return bytes <= capacity - used;
}

static inline bool ggml_vk_loop_ctrl_view_fits(const ggml_tensor * cont, size_t max_storage_buffer_range) {
    return ggml_nbytes(cont->src[0]) <= max_storage_buffer_range;
}
