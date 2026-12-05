#pragma once

#include "ggml.h"

#include <cmath>

struct order_fa_nodes {
    ggml_tensor * weight;
    ggml_tensor * rows;
    ggml_tensor * mm;
    ggml_tensor * fa;
};

constexpr int order_fa_full_cache = 4608;

static order_fa_nodes build_order_fa(ggml_context * ctx, ggml_cgraph * graph, int t, ggml_tensor * upstream,
                                     int kv = order_fa_full_cache, ggml_type kv_type = GGML_TYPE_Q8_0) {
    constexpr int head_size = 128, q_heads = 24, kv_heads = 8, rel_width = 16, rel_extent = 1024;
    constexpr float rel_clip = 8.0f;
    auto project = [&](int width) {
        auto * w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, upstream->ne[0], width);
        return ggml_mul_mat(ctx, w, upstream);
    };
    // FA sees the cache as [width, keys, heads], but quantized rows for one key are adjacent in storage.
    auto cache = [&] {
        auto * base = ggml_new_tensor_3d(ctx, kv_type, head_size, kv_heads, kv);
        return ggml_permute(ctx, base, 0, 2, 1, 3);
    };
    auto * q = ggml_permute(ctx, ggml_reshape_3d(ctx, project(head_size * q_heads), head_size, q_heads, t), 0, 2, 1, 3);
    auto * k = cache();
    auto * v = cache();
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, t);
    auto * indices = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, kv, t);

    auto * weight = ggml_pad(ctx, ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rel_width, rel_extent), 0, 1, 0, 0);
    auto * rel = ggml_reshape_3d(ctx, project(rel_width * q_heads), rel_width, q_heads, t);
    auto * scale = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rel_width, q_heads);
    auto * rows = ggml_scale(ctx, ggml_l2_norm(ctx, ggml_mul(ctx, rel, scale), rel_clip), rel_clip);
    auto * mm = ggml_set_name(ggml_mul_mat(ctx, weight, rows), "fa.bias.mm");
    auto * qsink = ggml_reshape_3d(ctx, project(q_heads), 1, q_heads, t);
    auto * table = ggml_sub(ctx, mm, qsink);
    auto * zero = ggml_fill(ctx, ggml_new_tensor_1d(ctx, GGML_TYPE_F32, q_heads), 0.0f);

    auto * fa = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(float(head_size)), 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(fa, zero);
    ggml_flash_attn_ext_add_indexed_bias(fa, table, indices);
    ggml_prec_set_acc(fa, GGML_PREC_F32);
    ggml_set_name(fa, "fa.indexed");
    auto * flat = ggml_reshape_2d(ctx, fa, head_size * q_heads, t);
    auto * gate = ggml_sigmoid(ctx, project(head_size * q_heads));
    ggml_build_forward_expand(graph, ggml_mul(ctx, flat, gate));
    return { weight, rows, mm, fa };
}
