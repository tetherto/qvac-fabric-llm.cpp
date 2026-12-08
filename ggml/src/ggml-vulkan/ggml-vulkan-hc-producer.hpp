#pragma once

#include "ggml-impl.h"

#include <algorithm>

// Identify the HC GEMM down that can consume tiles written by this RMS/gamma producer. The
// optional gated HC_PRE still reads the F32 stream. Neither it nor the down is reordered.
static const ggml_tensor * ggml_vk_hc_producer_down(const ggml_cgraph * graph, int mul_idx) {
    if (mul_idx < 1 || mul_idx >= graph->n_nodes) {
        return nullptr;
    }
    const ggml_tensor * mul = graph->nodes[mul_idx];
    const ggml_tensor * rms = graph->nodes[mul_idx - 1];
    if (mul->op != GGML_OP_MUL || rms->op != GGML_OP_RMS_NORM ||
        (mul->src[0] != rms && mul->src[1] != rms) || mul->view_src ||
        mul->ne[0] != 2048 || mul->ne[1] != 4 || mul->ne[3] != 1) {
        return nullptr;
    }
    const ggml_tensor * gamma = mul->src[mul->src[0] == rms ? 1 : 0];
    const ggml_tensor * input = rms->src[0];
    if (!ggml_is_matrix(gamma) || gamma->ne[0] != mul->ne[0] || gamma->ne[1] != mul->ne[1] ||
        !ggml_are_same_shape(rms, mul) || !ggml_node_has_n_uses(graph, mul_idx - 1, 1) ||
        ggml_node_get_use_count(graph, mul_idx) != 1) {
        return nullptr;
    }
    for (const ggml_tensor * t : { mul, rms, input, gamma }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return nullptr;
        }
    }

    // The optimizer can place other ops (including cache clears) between the MUL and
    // down. Search actual edges in a bounded neighborhood; whole-graph use counts are
    // shared by scheduler slices, so unaccounted readers outside it also cause fallback.
    const int limit = mul_idx + std::min(128, graph->n_nodes - mul_idx);
    auto reader = [&](int i, ggml_op op, int slot) {
        for (int j = i + 1; j < limit; ++j) {
            if (graph->nodes[j]->op == op && graph->nodes[j]->src[slot] == graph->nodes[i]) {
                return j;
            }
        }
        return -1;
    };
    const int f = reader(mul_idx, GGML_OP_RESHAPE, 0);
    if (f < 0) {
        return nullptr;
    }
    const ggml_tensor * flat = graph->nodes[f];
    if (flat->view_src != mul || flat->view_offs || (flat->flags & GGML_TENSOR_FLAG_OUTPUT) ||
        flat->ne[0] != hc_width || flat->ne[1] != mul->ne[2]) {
        return nullptr;
    }
    const int flat_uses = ggml_node_get_use_count(graph, f);
    if (flat_uses != 1 && flat_uses != 2) {
        return nullptr;
    }
    const int d = reader(f, GGML_OP_MUL_MAT, 1);
    if (d < 0 || graph->nodes[d]->ne[0] != hc_down_rows || !(graph->nodes[d]->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        !ggml_vk_hc_gemm_shape(graph->nodes[d])) {
        return nullptr;
    }
    if (flat_uses == 2) {
        const int x = reader(f, GGML_OP_RESHAPE, 0);
        if (x < 0 || graph->nodes[x]->view_src != mul || graph->nodes[x]->view_offs ||
            !ggml_are_same_layout(graph->nodes[x], mul) || (graph->nodes[x]->flags & GGML_TENSOR_FLAG_OUTPUT) ||
            ggml_node_get_use_count(graph, x) != 1) {
            return nullptr;
        }
        const int pre = reader(x, GGML_OP_DSV4_HC_PRE, 0);
        if (pre < 0 || !ggml_get_op_params_i32(graph->nodes[pre], 1)) {
            return nullptr;
        }
    }

    // The producer reads inject weights earlier than the down. In topological order a
    // computed weight is already available iff neither it nor its backing store is
    // written in the gap. Metadata views (including views of model weights) do not write.
    const ggml_tensor * down = graph->nodes[d];
    const ggml_tensor * w = down->src[0];
    const ggml_tensor * base = w->view_src ? w->view_src : w;
    for (int j = mul_idx + 1; j < d; ++j) {
        const ggml_tensor * t = graph->nodes[j];
        if (!ggml_op_is_empty(t->op) && (t == base || t->view_src == base || t->view_src == mul)) {
            return nullptr;
        }
    }
    return down;
}
