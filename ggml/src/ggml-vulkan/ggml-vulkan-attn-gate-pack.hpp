// Pack the gate half of each [query, gate] head directly into the sigmoid multiply.
static bool ggml_vk_attn_gate_pack_layout(const ggml_tensor * pack, const ggml_tensor * sig, const ggml_tensor * mul) {
    if (pack->op != GGML_OP_CONT || sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        mul->op != GGML_OP_MUL || sig->src[0] != pack || mul->src[1] != sig) {
        return false;
    }
    const ggml_tensor * gate = pack->src[0], * attn = mul->src[0];
    const ggml_tensor * base = gate->view_src;
    if (gate->op != GGML_OP_VIEW || !base || base != gate->src[0] || !ggml_vk_is_f32_contiguous(base) ||
        gate->type != GGML_TYPE_F32 || gate->ne[3] != 1 ||
        pack->view_src || sig->view_src || mul->view_src || attn->view_offs != 0 ||
        !ggml_vk_is_f32_contiguous(pack) || !ggml_vk_is_f32_contiguous(sig) ||
        !ggml_vk_is_f32_contiguous(attn) || !ggml_vk_is_f32_contiguous(mul)) {
        return false;
    }
    const size_t head_bytes = size_t(gate->ne[0]) * sizeof(float);
    return gate->nb[0] == sizeof(float) && gate->view_offs == head_bytes && gate->nb[1] == 2 * head_bytes &&
           gate->nb[2] == base->nb[1] && base->ne[0] == 2 * pack->ne[0] && base->ne[1] == gate->ne[2] &&
           base->ne[2] == 1 && base->ne[3] == 1 && pack->ne[0] == gate->ne[0] * gate->ne[1] &&
           pack->ne[1] == gate->ne[2] && pack->ne[2] == 1 && pack->ne[3] == 1 &&
           ggml_are_same_shape(pack, sig) && ggml_are_same_shape(pack, attn) && ggml_are_same_shape(pack, mul);
}

static bool ggml_vk_attn_gate_pack_nodes_ok(const ggml_cgraph * g, int p, int s, int m) {
    static constexpr ggml_op ops[] = { GGML_OP_CONT, GGML_OP_UNARY, GGML_OP_MUL };
    const int idx[] = { p, s, m };
    return ggml_vk_attn_gate_pack_layout(g->nodes[p], g->nodes[s], g->nodes[m]) &&
           ggml_can_fuse_subgraph_ext(g, idx, 3, ops, &m, 1);
}

static bool ggml_vk_gate_crossing_ok(const ggml_tensor * moved, const ggml_tensor * crossed) {
    if (ggml_op_is_empty(crossed->op)) {
        return true;
    }
    switch (crossed->op) {
        case GGML_OP_TOP_K: case GGML_OP_TOP_K_MASK: case GGML_OP_TOP_K_ROWS: case GGML_OP_FLASH_ATTN_EXT:
        case GGML_OP_CONT: case GGML_OP_SQR: case GGML_OP_SCALE: case GGML_OP_PAD: case GGML_OP_UNARY:
            return ggml_vk_glue_crossing_disjoint(moved, crossed);
        default:
            return false;
    }
}

// Sink only the private computes, after the attention branch, before allocation. Keep this
// order and allocation dependency with the switch off so replay can change the switch safely.
template<class IsSrcOf>
static void ggml_vk_order_attn_gate_pack(ggml_cgraph * g, const ggml_backend_graph_optimize_params * params, IsSrcOf is_src_of) {
    for (int m = 2; m < g->n_nodes; ++m) {
        ggml_tensor * mul = g->nodes[m];
        if (mul->op != GGML_OP_MUL || mul->src[1]->op != GGML_OP_UNARY || mul->src[1]->src[0]->op != GGML_OP_CONT) {
            continue;
        }
        ggml_tensor * sig = mul->src[1], * pack = sig->src[0];
        int s = m - 1;
        while (s >= 1 && g->nodes[s] != sig) { --s; }
        int p = s - 1;
        while (p >= 0 && g->nodes[p] != pack) { --p; }
        if (p < 0 || !ggml_vk_attn_gate_pack_nodes_ok(g, p, s, m)) {
            continue;
        }
        if (p != m - 2) {
            // A write through an alias of the projection must not move ahead of the pack's read.
            bool blocked = false;
            for (int k = p + 1; k < m && !blocked; ++k) {
                auto * crossed = g->nodes[k];
                blocked = k != s && (is_src_of(crossed, pack) || !ggml_vk_gate_crossing_ok(pack, crossed) ||
                        (k > s && (is_src_of(crossed, sig) || !ggml_vk_gate_crossing_ok(sig, crossed))));
            }
            if (blocked) { continue; }
            int dst = p;
            for (int k = p + 1; k < m; ++k) {
                if (k != s) { g->nodes[dst++] = g->nodes[k]; }
            }
            g->nodes[m - 2] = pack;
            g->nodes[m - 1] = sig;
        }
        if (params && params->add_alloc_dep) {
            params->add_alloc_dep(params->user_data, pack->src[0]->view_src, mul);
        }
    }
}

static bool ggml_vk_can_fuse_attn_gate_pack(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int i, int last) {
    // Rows are checked here, not in the matcher, so the order and allocation dependencies match at every width.
    if (g->nodes[i]->op != GGML_OP_CONT || i + 2 >= last || !ggml_vk_glue_fusions_enabled(ctx->device) ||
        ctx->device->disable_graph_optimize ||
        ctx->skip_node[i + 1] || ctx->skip_node[i + 2] || ggml_is_empty(g->nodes[i]) ||
        !ggml_vk_attn_gate_pack_nodes_ok(g, i, i + 1, i + 2)) {
        return false;
    }
    const char * on = getenv("GGML_VK_FUSE_ATTN_GATE_PACK");
    if (on && strcmp(on, "0") == 0) { return false; }

    const ggml_tensor * gate = g->nodes[i]->src[0], * out = g->nodes[i + 2], * attn = out->src[0];
    const auto & limits = ctx->device->properties.limits;
    if (!ggml_vk_glue_buffer_ok(gate) || !ggml_vk_glue_buffer_ok(attn) || !ggml_vk_glue_buffer_ok(out) ||
        !ggml_vk_glue_buffer_ok(g->nodes[i]) || !ggml_vk_glue_buffer_ok(g->nodes[i + 1])) { return false; }
    const auto raw = ggml_vk_tensor_range(ctx, gate), src = ggml_vk_tensor_range(ctx, attn), dst = ggml_vk_tensor_range(ctx, out);
    const auto fits = [&](const vk_subbuffer & r, uint32_t max_prefix) {
        const size_t prefix = r.offset % limits.minStorageBufferOffsetAlignment;
        return r.offset % sizeof(float) == 0 && r.size + prefix <= limits.maxStorageBufferRange &&
               prefix / sizeof(float) <= max_prefix;
    };
    // Reuse of the attention buffer is safe only at exactly matching element indices.
    return fits(raw, UINT16_MAX) && fits(src, UINT8_MAX) && fits(dst, UINT8_MAX) && !ggml_vk_subbuffers_overlap(dst, raw) &&
           (!ggml_vk_subbuffers_overlap(dst, src) || dst.offset == src.offset);
}

static void ggml_vk_attn_gate_pack(ggml_backend_vk_context * ctx, vk_context & subctx, const ggml_cgraph * g, int i) {
    const ggml_tensor * gate = g->nodes[i]->src[0];
    ggml_tensor * out = g->nodes[i + 2], * attn = out->src[0];
    const int op = ggml_vk_unary_mul_op_index(GGML_UNARY_OP_SIGMOID);
    auto & pipeline = ctx->device->pipeline_unary_mul[op][0][1][0]; // F32, no repeats, sigmoid on A
    // Heads have the same pitch across token boundaries, so the existing shader needs only one row coordinate.
    const uint32_t width = uint32_t(gate->ne[0]), rows = uint32_t(ggml_nrows(gate)), count = width * rows;
    vk_op_binary_push_constants pc = {
        count,
        width, rows, 1, 1, 1, 2 * width, 0, 0,
        width, rows, 1, 1, 1, width,     0, 0,
        width, rows, 1, 1, 1, width,     0, 0,
        0, 0.0f, 0.0f, 0,
    };
    init_pushconst_tensor_offsets(ctx, pc, gate, attn, nullptr, nullptr, out);
    ggml_pipeline_request_descriptor_sets(ctx, pipeline, 1);
    ggml_vk_dispatch_pipeline(ctx, subctx, pipeline, {ggml_vk_tensor_subbuffer(ctx, gate, true),
        ggml_vk_tensor_subbuffer(ctx, attn, true), ggml_vk_tensor_subbuffer(ctx, out, true)}, pc, ggml_vk_elementwise_dispatch(pc.ne));
    ctx->attn_gate_pack_fusion_count.fetch_add(1, std::memory_order_relaxed);
}
