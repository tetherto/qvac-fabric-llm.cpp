// The cache copy and final multiply are the only materialized outputs of this block.
static constexpr ggml_op vk_gdn_norm_ops[] = {
    GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_VIEW,
    GGML_OP_UNARY, GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL,
};
enum vk_gdn_norm_node { GDN_CORE, GDN_TAIL, GDN_COPY, GDN_RAW, GDN_SIG, GDN_RMS, GDN_WEIGHTED, GDN_OUT, GDN_NODES };
using vk_gdn_norm_indices = std::array<int, GDN_NODES>;

static bool ggml_vk_gdn_norm_layout(const ggml_cgraph * g, const vk_gdn_norm_indices & idx) {
    const int outputs[] = { idx[GDN_COPY], idx[GDN_OUT] };
    if (!ggml_can_fuse_subgraph_ext(g, idx.data(), GDN_NODES, vk_gdn_norm_ops, outputs, 2)) {
        return false;
    }
    const auto node = [&](vk_gdn_norm_node n) { return g->nodes[idx[n]]; };
    const auto * core = node(GDN_CORE), * v = core->src[2], * raw = node(GDN_RAW);
    const auto * rms = node(GDN_RMS), * weighted = node(GDN_WEIGHTED), * gamma = weighted->src[1];
    const auto * sig = node(GDN_SIG), * z = sig->src[0], * out = node(GDN_OUT);
    // Neither external binding may be an intermediate whose store this dispatch removes.
    for (int j : idx) {
        if (g->nodes[j] == z || g->nodes[j] == gamma) { return false; }
    }
    constexpr int head_dim = 128;
    return v->ne[0] == head_dim && core->src[3]->ne[0] == 1 && raw->src[0] == core && raw->view_src == core &&
           raw->view_offs == 0 && ggml_is_contiguous(raw) && ggml_are_same_shape(raw, v) &&
           node(GDN_COPY)->src[0] == node(GDN_TAIL) && node(GDN_TAIL)->src[0] == core &&
           rms->src[0] == raw && weighted->src[0] == rms && gamma->type == GGML_TYPE_F32 &&
           ggml_is_vector(gamma) && gamma->ne[0] == head_dim && ggml_is_contiguous(gamma) &&
           ggml_get_unary_op(sig) == GGML_UNARY_OP_SIGMOID && z->type == GGML_TYPE_F32 && z->nb[0] == sizeof(float) &&
           (z->nb[1] | z->nb[2] | z->nb[3]) % sizeof(float) == 0 &&
           ggml_are_same_shape(raw, z) && out->src[0] == weighted && out->src[1] == sig &&
           !out->view_src && ggml_vk_is_f32_contiguous(out) && ggml_are_same_shape(out, raw);
}

// Sink the recurrence and its views immediately before the existing sigmoid/norm block. External
// views (including the cache destination and the packed Z slice) retain their relative order.
template<class IsSrcOf>
static bool ggml_vk_pack_gdn_prefix(ggml_cgraph * g, const vk_gdn_norm_indices & idx, IsSrcOf is_src_of) {
    const int first = idx[GDN_CORE], end = idx[GDN_SIG];
    std::array<ggml_tensor *, GDN_SIG> block;
    for (int b = 0; b < GDN_SIG; ++b) {
        block[b] = g->nodes[idx[b]];
        for (int k = idx[b] + 1; k < end; ++k) {
            if (std::find(idx.begin(), idx.begin() + GDN_SIG, k) != idx.begin() + GDN_SIG) {
                continue;
            }
            if (!ggml_op_is_empty(g->nodes[k]->op) || is_src_of(g->nodes[k], block[b])) {
                return false;
            }
        }
    }
    int write = first;
    for (int k = first; k < end; ++k) {
        if (std::find(idx.begin(), idx.begin() + GDN_SIG, k) == idx.begin() + GDN_SIG) {
            g->nodes[write++] = g->nodes[k];
        }
    }
    std::copy(block.begin(), block.end(), g->nodes + write);
    return true;
}

template<class IsSrcOf>
static void ggml_vk_order_gdn_gated_norm(const ggml_backend_vk_context * ctx, ggml_cgraph * g,
        const ggml_backend_graph_optimize_params * params, IsSrcOf is_src_of) {
    constexpr int reach = 32;
    for (int sig = GDN_SIG; sig + 3 < g->n_nodes; ++sig) {
        const auto * rms = g->nodes[sig + 1];
        if (g->nodes[sig]->op != GGML_OP_UNARY || rms->op != GGML_OP_RMS_NORM || rms->src[0]->op != GGML_OP_VIEW) {
            continue;
        }
        const auto * raw = rms->src[0], * core = raw->src[0];
        if (core->op != GGML_OP_GATED_DELTA_NET) { continue; }
        const int first = ggml_vk_find_node(g, core, std::max(0, sig - reach), sig);
        const int copy_offset = first < 0 ? 0 : ggml_vk_gdn_cache_cpy_offset(ctx, g, first);
        if (!copy_offset || first + copy_offset >= sig) { continue; }
        const int cpy = first + copy_offset;
        const int tail = ggml_vk_find_node(g, g->nodes[cpy]->src[0], first + 1, cpy);
        const int scores = ggml_vk_find_node(g, raw, first + 1, sig);
        const vk_gdn_norm_indices idx = { first, tail, cpy, scores, sig, sig + 1, sig + 2, sig + 3 };
        if (scores < 0 || !ggml_vk_gdn_norm_layout(g, idx) || !ggml_vk_pack_gdn_prefix(g, idx, is_src_of)) { continue; }
        if (params && params->add_alloc_dep) {
            // The output must not reuse a recurrence input: other heads/tokens may still read it.
            auto * out = g->nodes[sig + 3];
            for (auto * t : core->src) {
                if (t) { params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, out); }
            }
            auto * gamma = g->nodes[sig + 2]->src[1];
            params->add_alloc_dep(params->user_data, gamma->view_src ? gamma->view_src : gamma, out);
            auto * cache = g->nodes[sig - 2]->src[1];
            params->add_alloc_dep(params->user_data, cache->view_src, out);
        }
    }
}

// GGML_VK_GDN_OUT_F16B=0 keeps the gated norm output in f32 for the GEMM to convert
static bool ggml_vk_gdn_out_f16b_enabled() {
    const char * value = getenv("GGML_VK_GDN_OUT_F16B");
    return value == nullptr || atoi(value) != 0;
}

static constexpr int gdn_out_f16b_reach = 32;

static int ggml_vk_gdn_out_f16b_find(const ggml_cgraph * g, int first, ggml_op op, const ggml_tensor * src, int src_slot) {
    const int last = std::min(g->n_nodes, first + gdn_out_f16b_reach);
    for (int j = first; j < last; ++j) {
        if (g->nodes[j]->op == op && g->nodes[j]->src[src_slot] == src) {
            return j;
        }
    }
    return -1;
}

// every chunk of the GEMM must take the pipeline its f32 columns take, since the f32 tensor is never written
static bool ggml_vk_gdn_out_f16b_route_ok(ggml_backend_vk_context * ctx, const ggml_tensor * mm, int64_t chunk) {
    const ggml_tensor * b = mm->src[1];
    for (int64_t n0 = 0, width = 0; n0 < b->ne[1]; n0 += width) {
        width = ggml_vk_dense_n_chunk_width(b->ne[1] - n0, chunk);
        const ggml_tensor f32 = ggml_vk_f32_columns(*b, width);
        if (ggml_vk_dense_b_route(ctx, mm->src[0], &f32, mm, GGML_TYPE_F16, false, false).wmma_map == nullptr) {
            return false;
        }
    }
    return true;
}

// Measured on RADV RDNA3: below this width the f16 B route loses to the f32 B route at 993 columns and ties at 2049; from 3071
// every measured width gains. 3072 is a multiple of the 512-column chunk.
static constexpr int64_t gdn_out_f16b_min_cols = 3072;
static_assert(gdn_token_ahead_min_tokens <= gdn_out_f16b_min_cols, "the f16 output variant always runs above the token-ahead threshold");

// The node of the GEMM that reads the gated norm output at out_idx through one reshape, when that GEMM can read the output as
// f16 from the side buffer instead; -1 otherwise.
static int ggml_vk_gdn_out_f16b_consumer(ggml_backend_vk_context * ctx, const ggml_cgraph * g, int out_idx) {
    const ggml_tensor * out = g->nodes[out_idx];
    if (!ggml_vk_gdn_out_f16b_enabled() || !ctx->device->pipeline_gdn_gated_norm_f16out ||
        !ggml_node_has_n_uses(g, out_idx, 1)) {
        return -1;
    }
    const int reshape = ggml_vk_gdn_out_f16b_find(g, out_idx + 1, GGML_OP_RESHAPE, out, 0);
    if (reshape < 0 || ggml_node_get_use_count(g, reshape) != 1 || (g->nodes[reshape]->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    const int mm_idx = ggml_vk_gdn_out_f16b_find(g, reshape + 1, GGML_OP_MUL_MAT, g->nodes[reshape], 1);
    if (mm_idx < 0) {
        return -1;
    }
    const ggml_tensor * mm = g->nodes[mm_idx];
    const int64_t chunk = ggml_vk_dense_n_chunk_cols_for(ctx, g, mm_idx, true);
    if (chunk == 0 || mm->src[1]->ne[1] < gdn_out_f16b_min_cols || mm->src[0]->type != GGML_TYPE_Q8_0 || mm->src[1]->ne[0] != mm->src[0]->ne[0] ||
        ggml_vk_hc_gemm_shape(mm) || ctx->fused_glu_q8_1 == mm->src[1] ||
        ggml_vk_can_fuse(ctx, g, mm_idx, { GGML_OP_MUL_MAT, GGML_OP_ADD, GGML_OP_ADD }) ||
        ggml_vk_can_fuse(ctx, g, mm_idx, { GGML_OP_MUL_MAT, GGML_OP_ADD })) {
        return -1;
    }
    return ggml_vk_gdn_out_f16b_route_ok(ctx, mm, chunk) ? mm_idx : -1;
}

static bool ggml_vk_gdn_norm_bindings_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * core,
        const ggml_tensor * cache, const ggml_tensor * out, const ggml_tensor * gamma, const ggml_tensor * z) {
    for (const auto * t : { out, gamma, z }) {
        if (!ggml_vk_glue_buffer_ok(t) || ggml_nbytes(t) + get_misalign_bytes(ctx, t) > ctx->device->properties.limits.maxStorageBufferRange ||
            ggml_vk_tensors_overlap(t, cache, false)) { return false; }
    }
    for (const auto * t : core->src) {
        if (t && ggml_vk_tensors_overlap(t, out, false)) { return false; }
    }
    return !ggml_vk_tensors_overlap(gamma, out, false) && !ggml_vk_tensors_overlap(z, out, false);
}

static int ggml_vk_gdn_gated_norm_end(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int i, int copy_offset, int last) {
    if (!ctx->device->pipeline_gdn_gated_norm || copy_offset != GDN_COPY || i + GDN_OUT >= last) { return 0; }
    const char * sw = getenv("GGML_VK_GDN_GATED_NORM");
    if (sw && strcmp(sw, "0") == 0) { return 0; }
    vk_gdn_norm_indices idx;
    std::iota(idx.begin(), idx.end(), i);
    if (!ggml_vk_gdn_norm_layout(g, idx) || !ggml_vk_can_fuse_sigmoid_gated_norm(ctx, g, i + GDN_SIG)) { return 0; }
    for (int j : idx) {
        if (ctx->skip_node[j]) { return 0; }
    }
    return ggml_vk_gdn_norm_bindings_ok(ctx, g->nodes[i], g->nodes[i + GDN_COPY]->src[1], g->nodes[i + GDN_OUT],
            g->nodes[i + GDN_WEIGHTED]->src[1], g->nodes[i + GDN_SIG]->src[0]) ? i + GDN_OUT : 0;
}
