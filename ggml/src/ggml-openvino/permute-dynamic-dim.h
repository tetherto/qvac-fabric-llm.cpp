#pragma once

#include <cstdint>

inline int ggml_openvino_permuted_dynamic_dim(const std::int32_t * axes, int src_dynamic_dim) {
    return src_dynamic_dim == -1 ? -1 : axes[src_dynamic_dim];
}
