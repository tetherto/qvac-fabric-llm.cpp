// The subsampling convolutions multiply an F16 im2col by an F16 kernel. Without an F32
// accumulator request ggml lets a backend accumulate and store that product in F16
// (cuBLAS does), which drifts the encoder far past the CPU reference.
#include "ggml.h"
#include "subsampling_conv.h"

#include <cstdio>

namespace {

constexpr int     k_context_tensors = 64;
constexpr int64_t k_width           = 16;
constexpr int64_t k_height          = 12;
constexpr int64_t k_in_channels     = 4;
constexpr int64_t k_out_channels    = 8;
constexpr int64_t k_kernel_size     = 3;
constexpr int     k_stride          = 2;
constexpr int     k_padding         = 1;

ggml_tensor * product_of(ggml_tensor * out) {
    ggml_tensor * node = out;
    while (node && node->op != GGML_OP_MUL_MAT) node = node->src[0];
    return node;
}

bool accumulates_in_f32(const char * name, ggml_tensor * out) {
    ggml_tensor * product = product_of(out);
    const bool ok = product && ggml_prec_get_acc(product) == GGML_PREC_F32;
    std::printf("[subsampling-conv-precision] %s: %s\n", name, ok ? "ok" : "FAIL");
    return ok;
}

ggml_tensor * single_channel_input(ggml_context * ctx) {
    return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k_width, k_height, 1, 1);
}

ggml_tensor * multi_channel_input(ggml_context * ctx) {
    return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k_width, k_height, k_in_channels, 1);
}

bool strided_conv_requests_f32(ggml_context * ctx) {
    ggml_tensor * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, k_kernel_size, k_kernel_size, 1, k_out_channels);
    return accumulates_in_f32("strided conv", parakeet::conv_2d_im2col(ctx, kernel, single_channel_input(ctx),
                                                                       k_stride, k_padding));
}

bool pointwise_conv_requests_f32(ggml_context * ctx) {
    ggml_tensor * kernel = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, 1, 1, k_in_channels, k_out_channels);
    return accumulates_in_f32("pointwise conv", parakeet::pointwise_conv_2d(ctx, kernel, multi_channel_input(ctx)));
}

} // namespace

int main() {
    ggml_init_params params = { ggml_tensor_overhead() * k_context_tensors, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    if (!ctx) return 1;
    int failures = 0;
    failures += !strided_conv_requests_f32(ctx);
    failures += !pointwise_conv_requests_f32(ctx);
    ggml_free(ctx);
    std::printf("[subsampling-conv-precision] %s\n", failures ? "FAIL" : "PASS");
    return failures ? 1 : 0;
}
