#pragma once

// Reserve only within this slice; logical uses and externally visible aliases belong to the parent graph.
using vk_hc_pair_match = ggml_backend_vk_context::moe_hc_match;

static bool ggml_vk_hc_pair_row_gather(const ggml_tensor * t) {
    return (t->view_src ? t->view_src : t)->op == GGML_OP_GET_ROWS;
}

static bool ggml_vk_hc_pair_cropped(const ggml_tensor * hc) {
    // The final attention block and the residual (reshape -> gather -> reshape)
    // are cropped together. This also rejects a multi-row crop, not just decode.
    return ggml_vk_hc_pair_row_gather(hc->src[0]) || ggml_vk_hc_pair_row_gather(hc->src[1]);
}

// Structural only: do not key allocator dependencies on dispatch width, switch
// values, or allocations. Otherwise toggling the switch can change unrelated
// gallocr-dependent fusion decisions and the A/B comparison itself.
static bool ggml_vk_hc_pair_post_shape(const ggml_cgraph * g, int i, int writer, const vk_hc_pair_match & m) {
    if (i < 0 || i + 2 >= writer || !ggml_vk_hc_post_rms_norm_pair_ok(g, i) ||
        g->nodes[m.hc]->src[1] != g->nodes[i] || !ggml_node_has_n_uses(g, i, 2)) {
        return false;
    }
    const auto * post = g->nodes[i], * rms = g->nodes[i + 1], * mul = g->nodes[i + 2];
    return (post->flags & rms->flags & mul->flags & GGML_TENSOR_FLAG_COMPUTE) &&
           ggml_node_has_n_uses(g, i + 1, 1) && mul->op == GGML_OP_MUL &&
           (mul->src[0] == rms || mul->src[1] == rms) && !ggml_vk_hc_pair_cropped(post) &&
           ggml_is_matrix(post->src[0]) && ggml_is_matrix(post->src[2]) && post->ne[1] == 4 &&
           ggml_are_same_layout(post, g->nodes[m.hc]);
}

static bool ggml_vk_hc_pair_gate_shape(const ggml_cgraph * g, int i, int writer, const vk_hc_pair_match & m) {
    if (i < 0 || i + 1 >= writer || g->nodes[i + 1] != m.shared || m.shared->op != GGML_OP_MUL ||
        m.shared->src[1] != g->nodes[i] || !ggml_node_has_n_uses(g, i, 1) || !ggml_node_has_n_uses(g, i + 1, 1)) {
        return false;
    }
    const auto * sig = g->nodes[i], * hc = g->nodes[m.hc];
    if (sig->op != GGML_OP_UNARY || ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID ||
        !(sig->flags & m.shared->flags & GGML_TENSOR_FLAG_COMPUTE) ||
        ggml_vk_hc_pair_cropped(hc) || (hc->src[1]->op == GGML_OP_DSV4_HC_POST && ggml_vk_hc_pair_cropped(hc->src[1]))) {
        return false;
    }
    return ggml_is_matrix(sig) && sig->ne[0] == 1 && sig->ne[1] == hc->ne[2] &&
           ggml_are_same_layout(sig->src[0], sig) && ggml_is_matrix(m.shared) && m.shared->ne[0] == hc->ne[0] &&
           m.shared->ne[1] == hc->ne[2] && ggml_are_same_layout(m.shared->src[0], m.shared);
}

// A reshape of a whole contiguous allocation is fine, not a row crop or a
// +4-byte view, even on devices supporting 4-byte descriptor base alignment.
static bool ggml_vk_hc_pair_binding_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    const auto & lim = ctx->device->properties.limits;
    return t->buffer && t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
           (!t->view_src || (!t->view_offs && ggml_nbytes(t) == ggml_nbytes(t->view_src))) &&
           ggml_nbytes(t) <= lim.maxStorageBufferRange &&
           ggml_vk_tensor_buffer_offset(ctx, t) % lim.minStorageBufferOffsetAlignment == 0;
}

// Only cross FFN ops with explicit destinations. In particular, do not
// assume a recurrent/cache/custom op only stores to its logical output.
static bool ggml_vk_hc_pair_gap_op(const ggml_tensor * t) {
    switch (t->op) {
        case GGML_OP_ADD: case GGML_OP_ADD_ID: case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_SCALE:
        case GGML_OP_UNARY: case GGML_OP_GLU: case GGML_OP_RMS_NORM: case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_MUL_MAT: case GGML_OP_MUL_MAT_ID: case GGML_OP_SOFT_MAX: case GGML_OP_ARGSORT:
        case GGML_OP_TOP_K: case GGML_OP_SUM_ROWS: case GGML_OP_CLAMP: case GGML_OP_FILL: case GGML_OP_CPY:
        case GGML_OP_CONT: case GGML_OP_DUP:
            return true;
        case GGML_OP_GET_ROWS:
            return t->src[0]->op != GGML_OP_REPEAT; // broadcast gather can read the REPEAT's input instead
        default:
            return false;
    }
}

// The parent hash of a slice can contain foreign buffers and views not yet initialized on this backend.
static vk_subbuffer ggml_vk_hc_pair_range(const ggml_backend_vk_context * ctx, const ggml_tensor * t) {
    const auto * root = t->view_src ? t->view_src : t;
    if (!root->data || ggml_is_empty(t)) { return {}; }
    const auto buffer = t->buffer ? t->buffer : root->buffer;
    if (buffer && ggml_backend_buffer_is_vk(buffer)) {
        const auto * b = static_cast<const ggml_backend_vk_buffer_context *>(buffer->context);
        return {b->dev_buffer, vk_tensor_offset(t) + t->view_offs, ggml_nbytes(t)};
    }
    if (!ctx->device->uma) { return {}; }
    vk_buffer mapped;
    size_t offset = 0;
    const void * data = t->data ? t->data : static_cast<const char *>(root->data) + t->view_offs;
    ggml_vk_host_get(ctx->device, data, mapped, offset);
    return {std::move(mapped), offset, ggml_nbytes(t)};
}

struct vk_hc_pair_lifetime {
    int defined = -1, first_read = -1, last_read = -1, outside_uses = 0;
    bool leaf = false;
};
using vk_hc_pair_lifetimes = std::unordered_map<const ggml_tensor *, vk_hc_pair_lifetime>;

static vk_hc_pair_lifetimes ggml_vk_hc_pair_lifetimes(const ggml_cgraph * g) {
    vk_hc_pair_lifetimes life;
    const auto & parent = g->visited_hash_set;
    life.reserve(g->n_nodes + g->n_leafs);
    for (size_t k = 0; k < parent.size; ++k) {
        if (ggml_bitset_get(parent.used, k)) { life[parent.keys[k]].outside_uses = g->use_counts[k]; }
    }
    for (int k = 0; k < g->n_leafs; ++k) { life[g->leafs[k]].leaf = true; }
    for (int j = 0; j < g->n_nodes; ++j) {
        auto * t = g->nodes[j];
        auto & dst = life[t];
        if (!t->view_src && !ggml_vk_is_empty(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE) && ggml_is_contiguous(t)) {
            dst.defined = j;
        }
        for (const auto * src : t->src) {
            if (!src) { continue; }
            auto & use = life[src];
            if (use.first_read < 0) { use.first_read = j; }
            use.last_read = j;
            --use.outside_uses;
        }
    }
    return life;
}

// Lazy, per graph_compute invocation: never reuse allocation or liveness evidence on a subsequent call.
struct vk_hc_pair_alias_index {
    struct observer {
        const ggml_tensor * tensor;
        uint64_t begin, end, max_end;
        int owner_defined, last_read;
        bool outside, input;
    };
    std::unordered_map<const vk_buffer_struct *, std::vector<observer>> buffers;

    void build(const ggml_backend_vk_context * ctx, const ggml_cgraph * g) {
        const auto life = ggml_vk_hc_pair_lifetimes(g);
        for (const auto & entry : life) {
            const auto * t = entry.first;
            const auto r = ggml_vk_hc_pair_range(ctx, t);
            if (!r.buffer) { continue; }
            const auto & use = entry.second;
            const auto owner = t->view_src ? life.find(t->view_src) : life.end();
            const int produced = !t->view_src ? use.defined : owner != life.end() ? owner->second.defined : -1;
            const int defined = produced < use.first_read ? produced : -1;
            buffers[r.buffer.get()].push_back({t, r.offset, r.offset + r.size, 0, defined, use.last_read,
                    use.outside_uses != 0, use.leaf || t->op == GGML_OP_NONE || bool(t->flags & GGML_TENSOR_FLAG_INPUT)});
        }
        for (auto & bucket : buffers) {
            auto & ranges = bucket.second;
            std::sort(ranges.begin(), ranges.end(), [](const observer & a, const observer & b) { return a.begin < b.begin; });
            uint64_t max_end = 0;
            for (auto & r : ranges) { r.max_end = max_end = std::max(max_end, r.end); }
        }
    }

    bool private_store(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int store,
            const ggml_tensor * omitted, const vk_subbuffer & range, bool baseline_elided = false) {
        if (omitted->view_src || (omitted->flags & (GGML_TENSOR_FLAG_INPUT | GGML_TENSOR_FLAG_OUTPUT))) { return false; }
        if (buffers.empty()) { build(ctx, g); }
        const auto bucket = buffers.find(range.buffer.get());
        if (bucket == buffers.end()) { return false; }
        const auto & ranges = bucket->second;
        const bool arena = ggml_backend_buffer_get_usage(omitted->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE;
        auto it = std::upper_bound(ranges.begin(), ranges.end(), range.offset,
                [](uint64_t begin, const observer & o) { return begin < o.max_end; });
        for (; it != ranges.end() && it->begin < range.offset + range.size; ++it) {
            const auto * t = it->tensor;
            if (it->end <= range.offset || t == omitted) { continue; }
            if (!arena || it->outside || (t->flags & GGML_TENSOR_FLAG_OUTPUT)) { return false; }
            if (it->input && !(baseline_elided && it->last_read >= 0 && it->last_read < store)) { return false; }
            // Allocator reuse credits reads of their own newly defined root, never a presumed full physical overwrite.
            const auto * root = t->view_src ? t->view_src : t;
            if (it->last_read >= store &&
                    (root == omitted || it->owner_defined <= store || root->buffer != omitted->buffer)) { return false; }
        }
        return true;
    }
};

template<size_t N>
static bool ggml_vk_hc_pair_overlaps(const vk_subbuffer & r, const std::array<vk_subbuffer, N> & ranges) {
    return std::any_of(ranges.begin(), ranges.end(), [&](const vk_subbuffer & p) { return ggml_vk_subbuffers_overlap(r, p); });
}

template<size_t N>
static bool ggml_vk_hc_pair_gap_ok(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int start, int gap,
        int writer, const vk_hc_pair_match & m, const std::array<vk_subbuffer, N> & inputs, const vk_subbuffer & omitted,
        bool protect_input_reads) {
    auto overlaps = [&](const vk_subbuffer & r) {
        return ggml_vk_subbuffers_overlap(r, omitted) || ggml_vk_hc_pair_overlaps(r, inputs);
    };
    for (int j = start; j < gap; ++j) {
        if (ctx->skip_node[j]) { return false; }
    }
    for (const auto & conv : ctx->short_conv_dyn_matches) {
        if (conv.scale >= gap && conv.scale < m.hc) { return false; } // SCALE writes hidden state
    }
    for (int j = gap; j < m.hc; ++j) {
        if (j >= m.add && j < m.add + m.slots->ne[1]) {
            // The same writer may already be reserved by the other switch.
            if (ctx->skip_node[j] && ctx->moe_hc.hc != m.hc) { return false; }
            continue; // the ADDs have no physical reads or writes
        }
        auto * t = g->nodes[j];
        if (ctx->skip_node[j]) { return false; }
        if (ggml_vk_is_empty(t) || !(t->flags & GGML_TENSOR_FLAG_COMPUTE)) { continue; }
        if (!ggml_vk_hc_pair_gap_op(t) || !t->buffer) { return false; }
        // A fused routed writer stores into the MUL's packed prefix, not its
        // own MMID allocation. Include that range even on unscheduled graphs.
        if (j == writer || t == m.slots) {
            auto packed = ggml_vk_tensor_range(ctx, m.slots);
            packed.size /= 2;
            if (overlaps(packed)) { return false; }
        } else if (overlaps(ggml_vk_tensor_range(ctx, t))) {
            return false;
        }
        for (const auto * src : t->src) {
            if (!src || (t == m.slots && m.router && src == g->nodes[writer])) { continue; }
            if (!src->buffer) { return false; }
            const auto r = ggml_vk_tensor_range(ctx, src);
            if (ggml_vk_subbuffers_overlap(r, omitted) || (protect_input_reads && ggml_vk_hc_pair_overlaps(r, inputs))) { return false; }
        }
    }
    return true;
}

template<size_t N>
static bool ggml_vk_hc_pair_consumer_ok(const ggml_backend_vk_context * ctx, const ggml_cgraph * g,
        const vk_hc_pair_match & m, const std::array<vk_subbuffer, N> & inputs, const ggml_tensor * omitted,
        const vk_subbuffer & omitted_range) {
    const auto * hc = g->nodes[m.hc];
    const auto * norm = m.norm ? g->nodes[m.hc + 2] : nullptr;
    const auto * rms = m.norm ? g->nodes[m.hc + 1] : nullptr;
    const auto physical = ggml_vk_moe_hc_tensors(m.slots, m.router, m.shared, hc, norm, rms);
    for (const auto * t : physical) {
        if (!t || t == m.slots) { continue; } // the writer's packed prefix was checked in the gap
        if (!ggml_vk_hc_pair_binding_ok(ctx, t)) { return false; }
        if (t == omitted) { continue; }
        const auto r = ggml_vk_tensor_range(ctx, t);
        if (ggml_vk_subbuffers_overlap(r, omitted_range) || ggml_vk_hc_pair_overlaps(r, inputs)) { return false; }
    }
    if (ctx->skip_node[m.hc] || (m.norm && (ctx->skip_node[m.hc + 1] || ctx->skip_node[m.hc + 2] ||
            !(rms->flags & norm->flags & GGML_TENSOR_FLAG_COMPUTE)))) { return false; }
    // A producer G2 can also read the next down's inject rows right here.
    if (m.norm && ggml_vk_hc_producer_enabled()) {
        const auto * down = ggml_vk_hc_producer_down(g, m.hc + 2);
        if (down && (!down->src[0]->buffer || ggml_vk_subbuffers_overlap(omitted_range, ggml_vk_hc_pair_range(ctx, down->src[0])))) {
            return false;
        }
    }
    return true;
}

template<size_t N>
static bool ggml_vk_hc_pair_allocated(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int start,
        int gap, int writer, const vk_hc_pair_match & m, const std::array<const ggml_tensor *, N> & inputs,
        const ggml_tensor * omitted, bool protect_input_reads, vk_hc_pair_alias_index & aliases) {
    if (!ggml_vk_hc_pair_binding_ok(ctx, omitted)) { return false; }
    const auto omitted_range = ggml_vk_tensor_range(ctx, omitted);
    std::array<vk_subbuffer, N> ranges;
    for (size_t k = 0; k < N; ++k) {
        if (!ggml_vk_hc_pair_binding_ok(ctx, inputs[k])) { return false; }
        ranges[k] = ggml_vk_tensor_range(ctx, inputs[k]);
        if (ggml_vk_subbuffers_overlap(omitted_range, ranges[k])) { return false; }
        for (size_t j = 0; j < k; ++j) {
            if (ggml_vk_subbuffers_overlap(ranges[k], ranges[j])) { return false; }
        }
    }
    return ggml_vk_hc_pair_gap_ok(ctx, g, start, gap, writer, m, ranges, omitted_range, protect_input_reads) &&
           ggml_vk_hc_pair_consumer_ok(ctx, g, m, ranges, omitted, omitted_range) &&
           aliases.private_store(ctx, g, start, omitted, omitted_range);
}

// The caller has selected the ordinary fused attention post, passed its
// overwrite veto, and checked parity of the producer/consumer pipeline variants.
static bool ggml_vk_can_defer_post(const ggml_backend_vk_context * ctx, const ggml_cgraph * g,
        int i, int writer, const vk_hc_pair_match & m, vk_hc_pair_alias_index & aliases) {
    if (!ggml_vk_hc_pair_post_shape(g, i, writer, m) ||
        (!m.norm && !ggml_vk_has_compute_node_after(g, m.hc))) { return false; } // callback can inspect a terminal HC input
    const auto * post = g->nodes[i], * rms = g->nodes[i + 1], * mul = g->nodes[i + 2];
    const auto * gamma = mul->src[mul->src[0] == rms ? 1 : 0];
    if (!ggml_vk_hc_pair_binding_ok(ctx, gamma) || !ggml_vk_hc_pair_binding_ok(ctx, mul) ||
        !ggml_vk_hc_producer_norm_ok(ctx, rms, mul, post) ||
        ggml_vk_fusion_reads_overlap(ctx, mul, {post->src[1]})) { return false; }
    return ggml_vk_hc_pair_allocated(ctx, g, i, i + 3, writer, m,
        std::array<const ggml_tensor *, 3>{post->src[0], post->src[1], post->src[2]}, post, true, aliases);
}

static bool ggml_vk_can_fold_shared(const ggml_backend_vk_context * ctx, const ggml_cgraph * g,
        int i, int writer, const vk_hc_pair_match & m, vk_hc_pair_alias_index & aliases) {
    if (!ggml_vk_hc_pair_gate_shape(g, i, writer, m)) { return false; }
    const auto * sig = g->nodes[i], * row = m.shared->src[0];
    if (!ggml_vk_hc_pair_binding_ok(ctx, sig) || !row->buffer || !sig->src[0]->buffer ||
        ggml_vk_fusion_reads_overlap(ctx, sig, {row, sig->src[0], m.shared})) { return false; }
    // A retired arena input can share sigmoid scratch: SIGMOID_MUL already omits this store in the off arm.
    const bool elementwise[] = {true, true};
    const bool baseline_elided = ggml_backend_buffer_is_vk(sig->buffer) && ggml_backend_buffer_is_vk(m.shared->buffer) &&
            ggml_backend_buffer_is_vk(row->buffer) && ggml_backend_buffer_is_vk(sig->src[0]->buffer) &&
            ggml_vk_can_fuse_unary_mul_pair(g, i) && !ggml_vk_fusion_overwrites(g->nodes + i, 2, elementwise, m.shared);
    if (!aliases.private_store(ctx, g, i, sig, ggml_vk_tensor_range(ctx, sig), baseline_elided)) { return false; }
    return ggml_vk_hc_pair_allocated(ctx, g, i, i + 2, writer, m,
        std::array<const ggml_tensor *, 2>{row, sig->src[0]}, m.shared, false, aliases);
}

static void ggml_vk_hc_pair_alloc_deps(const ggml_cgraph * g, int writer, const vk_hc_pair_match & m,
        ggml_tensor * until, const ggml_backend_graph_optimize_params * params) {
    auto pin = [&](ggml_tensor * t) { params->add_alloc_dep(params->user_data, t->view_src ? t->view_src : t, until); };
    // Search backward in the *ordered* split, not in model construction
    // order; do not pin inputs from a post or gate outside this slice.
    auto * post = g->nodes[m.hc]->src[1];
    if (post->op == GGML_OP_DSV4_HC_POST) {
        int j = writer - 1;
        while (j >= 0 && g->nodes[j] != post && g->nodes[j]->op != GGML_OP_DSV4_HC_POST) { --j; }
        if (ggml_vk_hc_pair_post_shape(g, j, writer, m)) {
            for (auto * t : {post->src[0], post->src[1], post->src[2]}) { pin(t); }
        }
    }
    if (m.shared->op == GGML_OP_MUL) {
        int j = writer - 1;
        while (j >= 0 && g->nodes[j] != m.shared && g->nodes[j]->op != GGML_OP_DSV4_HC_POST) { --j; }
        if (ggml_vk_hc_pair_gate_shape(g, j - 1, writer, m)) {
            pin(m.shared->src[0]);
            pin(g->nodes[j - 1]->src[0]);
        }
    }
}
