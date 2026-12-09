// Included after the Vulkan graph and buffer overlap helpers.
static bool ggml_vk_ple_tap_layout(const ggml_tensor * mul) {
    if (mul->op != GGML_OP_MUL || mul->src[0]->op != GGML_OP_CONT) {
        return false;
    }
    const ggml_tensor * pack = mul->src[0], * x = pack->src[0], * w = mul->src[1];
    const ggml_tensor * base = x->view_src;
    if (x->op != GGML_OP_TRANSPOSE || !base || !ggml_is_contiguous(base) ||
        base->ne[0] < x->ne[1] || base->ne[1] != x->ne[0] || base->ne[2] != x->ne[2] || base->ne[3] != 1) {
        return false;
    }
    return x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 &&
           x->ne[3] == 1 &&
           x->nb[1] == sizeof(float) && x->nb[0] == base->nb[1] && x->nb[2] == base->nb[2] &&
           x->view_offs % sizeof(float) == 0 && x->view_offs / sizeof(float) <= uint64_t(base->ne[0] - x->ne[1]) &&
           ggml_is_contiguous(pack) && ggml_are_same_shape(pack, x) && ggml_are_same_shape(mul, pack) &&
           ggml_is_contiguous(mul) && ggml_is_vector(w) && w->ne[0] == x->ne[0] && ggml_is_contiguous(w);
}

static bool ggml_vk_ple_tap_nodes(const ggml_cgraph * g, int pack, int mul, int add = -1) {
    if (pack < 0 || mul >= g->n_nodes || !ggml_vk_ple_tap_layout(g->nodes[mul]) || g->nodes[mul]->src[0] != g->nodes[pack]) {
        return false;
    }
    const int nodes[] = {pack, mul, add};
    const ggml_op ops[] = {GGML_OP_CONT, GGML_OP_MUL, GGML_OP_ADD};
    if (add < 0) {
        return ggml_can_fuse_subgraph_ext(g, nodes, 2, ops, &mul, 1);
    }
    if (add >= g->n_nodes || g->nodes[add]->op != GGML_OP_ADD) {
        return false;
    }
    const ggml_tensor * sum = g->nodes[add], * acc = sum->src[0];
    return sum->src[1] == g->nodes[mul] && acc->type == GGML_TYPE_F32 && sum->type == GGML_TYPE_F32 &&
           ggml_are_same_shape(acc, g->nodes[mul]) && ggml_are_same_shape(acc, sum) &&
           ggml_is_contiguous(acc) && ggml_is_contiguous(sum) && ggml_can_fuse_subgraph_ext(g, nodes, 3, ops, &add, 1);
}

static bool ggml_vk_ple_tap_crossing_ok(const ggml_tensor * moved, const ggml_tensor * crossed) {
    if (ggml_op_is_empty(crossed->op)) {
        return true;
    }
    const auto op = crossed->op;
    return (op == GGML_OP_CPY || op == GGML_OP_CONT || op == GGML_OP_MUL || op == GGML_OP_ADD) &&
           ggml_vk_glue_crossing_disjoint(moved, crossed);
}

// Delay the pack until its weight is ready. Delay the private pair further when it is the right operand of an ADD.
// The normal scheduler's dependency predicate includes reads and writes through other views of the same tensor.
template<class IsSrcOf>
static void ggml_vk_order_ple_taps(ggml_cgraph * g, const ggml_backend_graph_optimize_params * params, IsSrcOf is_src_of) {
    constexpr int reach = 32;
    for (int end = 1; end < g->n_nodes; ++end) {
        ggml_tensor * out = g->nodes[end];
        const bool add = out->op == GGML_OP_ADD;
        if (!add && out->op != GGML_OP_MUL) {
            continue;
        }
        const ggml_tensor * term = add ? out->src[1] : out;
        if (!ggml_vk_ple_tap_layout(term)) {
            continue;
        }
        const int lo = std::max(0, end - reach);
        const int mul = add ? ggml_vk_find_node(g, term, lo, end) : end;
        const int pack = add ? mul - 1 : ggml_vk_find_node(g, term->src[0], lo, end);
        if (!ggml_vk_ple_tap_nodes(g, pack, mul, add ? end : -1)) {
            continue;
        }
        const int gap = add ? mul + 1 : pack + 1;
        const bool dependent = std::any_of(g->nodes + gap, g->nodes + end, [&](const ggml_tensor * crossed) {
            const ggml_tensor * p = g->nodes[pack];
            return is_src_of(crossed, p) || !ggml_vk_ple_tap_crossing_ok(p, crossed) ||
                   (add && (is_src_of(crossed, term) || !ggml_vk_ple_tap_crossing_ok(term, crossed)));
        });
        if (!dependent) {
            std::rotate(g->nodes + pack, g->nodes + gap, g->nodes + end);
        }
    }
    if (!params || !params->add_alloc_dep) {
        return;
    }
    for (int i = 0; i + 1 < g->n_nodes; ++i) {
        if (g->nodes[i]->op != GGML_OP_CONT || !ggml_vk_ple_tap_nodes(g, i, i + 1)) {
            continue;
        }
        const bool add = ggml_vk_ple_tap_nodes(g, i, i + 1, i + 2);
        ggml_tensor * out = g->nodes[i + 1 + add];
        params->add_alloc_dep(params->user_data, g->nodes[i]->src[0]->view_src, out);
        if (add) {
            ggml_tensor * w = g->nodes[i + 1]->src[1];
            params->add_alloc_dep(params->user_data, w->view_src ? w->view_src : w, out);
        }
    }
}

static bool ggml_vk_ple_tap_bindings_ok(const ggml_backend_vk_context * ctx, const ggml_tensor * x, const ggml_tensor * w,
                                        const ggml_tensor * acc, const ggml_tensor * dst) {
    const auto & lim = ctx->device->properties.limits;
    if (CEIL_DIV(x->ne[0], ple_tap_tile) > lim.maxComputeWorkGroupCount[0] ||
        CEIL_DIV(x->ne[1], ple_tap_tile) > lim.maxComputeWorkGroupCount[1] || x->ne[2] > lim.maxComputeWorkGroupCount[2]) {
        return false;
    }
    for (const ggml_tensor * t : {x, w, acc, dst}) {
        if (!t) {
            continue;
        }
        if (!ggml_vk_glue_buffer_ok(t) || !t->data || ggml_vk_tensor_buffer_offset(ctx, t) % sizeof(float)) {
            return false;
        }
        const size_t offset = get_misalign_bytes(ctx, t);
        if ((t != x && offset != 0) || ggml_nbytes(t) + offset > lim.maxStorageBufferRange) {
            return false;
        }
    }
    if (ggml_vk_fusion_reads_overlap(ctx, dst, {x, w})) {
        return false;
    }
    if (acc) {
        const auto a = ggml_vk_tensor_range(ctx, acc), d = ggml_vk_tensor_range(ctx, dst);
        return !ggml_vk_subbuffers_overlap(a, d) || (a.offset == d.offset && a.size == d.size);
    }
    return true;
}

static int ggml_vk_ple_tap_span(const ggml_backend_vk_context * ctx, const ggml_cgraph * g, int i) {
    // Rows are checked here, not in the matcher, so the order and allocation dependencies match at every width.
    if (g->nodes[i]->op != GGML_OP_CONT || i + 1 >= g->n_nodes || !ggml_vk_glue_fusions_enabled(ctx->device) ||
        ctx->device->disable_graph_optimize || ctx->skip_node[i + 1] || ggml_is_empty(g->nodes[i]) ||
        !ggml_vk_ple_tap_nodes(g, i, i + 1) || !ggml_vk_glue_buffer_ok(g->nodes[i]) || !ggml_vk_glue_buffer_ok(g->nodes[i + 1])) {
        return 0;
    }
    const char * setting = getenv("GGML_VK_FUSE_PLE_TAP");
    if ((setting && strcmp(setting, "0") == 0) || !ggml_vk_has_compute_node_after(g, i + 1)) {
        return 0;
    }
    const ggml_tensor * x = g->nodes[i]->src[0], * mul = g->nodes[i + 1], * w = mul->src[1];
    if (i + 2 < g->n_nodes && !ctx->skip_node[i + 2] && ggml_vk_ple_tap_nodes(g, i, i + 1, i + 2) &&
        ggml_vk_has_compute_node_after(g, i + 2)) {
        const ggml_tensor * add = g->nodes[i + 2];
        if (ggml_vk_ple_tap_bindings_ok(ctx, x, w, add->src[0], add)) {
            return 3;
        }
    }
    return ggml_vk_ple_tap_bindings_ok(ctx, x, w, nullptr, mul) ? 2 : 0;
}
