#pragma once

#include "ggml.h"
#include "packed_affine.h"

namespace parakeet {

inline ggml_tensor * mul_mat_f32_accumulated(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    ggml_tensor * y = affine_mul_mat(ctx, a, b);
    ggml_prec_set_acc(y, GGML_PREC_F32);
    return y;
}

// ggml_conv_2d's trailing permute+cont only reorders the batch dim, so for N == 1 the matmul
// result already has the [OW, OH, OC, 1] layout and the copy is skipped.
inline ggml_tensor * conv_2d_im2col(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b, int s, int p) {
    if (b->ne[3] != 1) return ggml_conv_2d(ctx, a, b, s, s, p, p, 1, 1);
    ggml_tensor * im2col = ggml_im2col(ctx, a, b, s, s, p, p, 1, 1, true, a->type);
    ggml_tensor * cols   = ggml_reshape_2d(ctx, im2col, im2col->ne[0], im2col->ne[1] * im2col->ne[2]);
    ggml_tensor * kernel = ggml_reshape_2d(ctx, a, a->ne[0] * a->ne[1] * a->ne[2], a->ne[3]);
    ggml_tensor * y = mul_mat_f32_accumulated(ctx, cols, kernel);
    return ggml_reshape_4d(ctx, y, im2col->ne[1], im2col->ne[2], a->ne[3], 1);
}

// A 1x1 kernel's im2col is just the channel-innermost copy of the input, so take
// that copy directly: same F16 rounding, same GEMM operands, one pass instead of im2col.
inline ggml_tensor * pointwise_conv_2d(ggml_context * ctx, ggml_tensor * a, ggml_tensor * b) {
    if (a->ne[0] != 1 || a->ne[1] != 1 || b->ne[3] != 1) return conv_2d_im2col(ctx, a, b, 1, 0);
    ggml_tensor * cols = ggml_cast(ctx, ggml_permute(ctx, b, 1, 2, 0, 3), a->type);
    cols = ggml_reshape_2d(ctx, cols, b->ne[2], b->ne[0] * b->ne[1]);
    ggml_tensor * kernel = ggml_reshape_2d(ctx, a, a->ne[2], a->ne[3]);
    ggml_tensor * y = mul_mat_f32_accumulated(ctx, cols, kernel);
    return ggml_reshape_4d(ctx, y, b->ne[0], b->ne[1], a->ne[3], 1);
}

} // namespace parakeet
