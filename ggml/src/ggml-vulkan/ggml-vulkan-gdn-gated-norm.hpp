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
