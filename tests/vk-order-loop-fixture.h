#pragma once

#include "ggml.h"

#include <cmath>

struct order_loop_nodes {
    ggml_tensor * cur;
    ggml_tensor * msg;
    ggml_tensor * concat;
    ggml_tensor * mix;
    ggml_tensor * out;
};

// Full attention mixes the latest block output with earlier states into three rows for Q, K and V.
static ggml_tensor * order_loop_attention_rows(ggml_context * ctx, ggml_tensor * upstream, int t) {
    constexpr int queries = 3;
    constexpr float norm_eps = 1e-6f;
    const int64_t n = upstream->ne[0];
    auto * latest = ggml_rms_norm(ctx, ggml_reshape_3d(ctx, upstream, n, 1, t), norm_eps);
    auto * earlier = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n, 1, t);
    auto * states = ggml_concat(ctx, earlier, latest, 1);
    auto * query = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, queries);
    auto * scores = ggml_mul_mat(ctx, states, ggml_repeat_4d(ctx, query, n, queries, t, 1));
    scores = ggml_soft_max_ext(ctx, scores, nullptr, 1.0f / std::sqrt(static_cast<float>(n)), 0.0f);
    auto * rows = ggml_mul_mat(ctx, scores, ggml_cont(ctx, ggml_transpose(ctx, states)));
    return ggml_cont(ctx, ggml_permute(ctx, rows, 1, 0, 2, 3));
}

static ggml_tensor * order_loop_cont_row(ggml_context * ctx, ggml_tensor * rows, int row) {
    return ggml_cont(ctx, ggml_view_2d(ctx, rows, rows->ne[0], rows->ne[2], rows->nb[2], row * rows->nb[1]));
}

static order_loop_nodes order_loop_controller(ggml_context * ctx, ggml_tensor * cur, ggml_tensor * msg) {
    constexpr int rank = 64;
    constexpr float norm_eps = 1e-6f;
    const int64_t n = cur->ne[0], t = cur->ne[1];
    auto * wd = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2*n, rank);
    auto * wf = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n);
    auto * wg = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, rank, n);
    auto * concat = ggml_concat(ctx, ggml_reshape_3d(ctx, cur, n, 1, t), ggml_reshape_3d(ctx, msg, n, 1, t), 1);
    auto * gate = ggml_mul_mat(ctx, wd, ggml_reshape_2d(ctx, ggml_rms_norm(ctx, concat, norm_eps), 2*n, t));
    auto * forget = ggml_tanh(ctx, ggml_mul_mat(ctx, wf, gate));
    auto * gain = ggml_tanh(ctx, ggml_mul_mat(ctx, wg, gate));
    auto * out = ggml_add(ctx, ggml_sub(ctx, cur, ggml_mul(ctx, forget, cur)), ggml_mul(ctx, gain, msg));
    ggml_set_name(cur, "loop.cur");
    ggml_set_name(msg, "loop.msg");
    ggml_set_name(concat, "loop.concat");
    ggml_set_name(forget, "loop.mix");
    ggml_set_name(out, "loop.out");
    return { cur, msg, concat, forget, out };
}

static order_loop_nodes build_order_loop(ggml_context * ctx, ggml_cgraph * graph, int t, ggml_tensor * upstream) {
    constexpr int message_rows = 4, key_row = 1;
    auto * cur = order_loop_cont_row(ctx, order_loop_attention_rows(ctx, upstream, t), key_row);
    auto * msg = order_loop_cont_row(ctx, ggml_new_tensor_3d(ctx, GGML_TYPE_F32, upstream->ne[0], message_rows, t), key_row);
    auto loop = order_loop_controller(ctx, cur, msg);
    ggml_build_forward_expand(graph, loop.out);
    return loop;
}
