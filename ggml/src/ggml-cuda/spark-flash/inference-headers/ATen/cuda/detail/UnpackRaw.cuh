#pragma once

#include <cstdint>
#include <tuple>

namespace at::cuda::philox {
// FlashAttention also parses the unpack call in the dropout-free template.
__device__ inline std::tuple<uint64_t, uint64_t> unpack(const at::PhiloxCudaState &) {
    return {0, 0};
}
}
