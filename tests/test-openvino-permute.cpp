#include "ggml.h"
#include "../ggml/src/ggml-openvino/permute-dynamic-dim.h"

#include <algorithm>
#include <array>

static void check_permutation(ggml_context * ctx, const std::array<int, GGML_MAX_DIMS> & axes) {
    // Distinct extents let the ggml view identify where each source dimension landed.
    auto * src = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 3, 5, 1);
    const auto * dst = ggml_permute(ctx, src, axes[0], axes[1], axes[2], axes[3]);
    GGML_ASSERT(ggml_openvino_permuted_dynamic_dim(dst->op_params, -1) == -1);
    for (int src_dim = 0; src_dim < GGML_MAX_DIMS; ++src_dim) {
        const auto expected = std::find(dst->ne, dst->ne + GGML_MAX_DIMS, src->ne[src_dim]) - dst->ne;
        GGML_ASSERT(ggml_openvino_permuted_dynamic_dim(dst->op_params, src_dim) == expected);
    }
}

int main() {
    constexpr size_t tensors_per_case = 2;
    ggml_context * ctx = ggml_init({tensors_per_case * ggml_tensor_overhead(), nullptr, true});
    std::array<int, GGML_MAX_DIMS> axes = {0, 1, 2, 3};
    do {
        check_permutation(ctx, axes);
        ggml_reset(ctx);
    } while (std::next_permutation(axes.begin(), axes.end()));
    ggml_free(ctx);
}
