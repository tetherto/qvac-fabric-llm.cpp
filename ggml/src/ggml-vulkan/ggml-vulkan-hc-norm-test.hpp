#pragma once

// Allocation-only fixture. Reuse the device's real buffer sizing, base and offset rules;
// vk_buffer_struct supplies identity to the range tests, never a handle or memory.
static ggml_backend_buffer_t ggml_vk_hc_layout_buffer(ggml_backend_buffer_type_t buft, size_t bytes) {
    auto * type = static_cast<ggml_backend_vk_buffer_type_context *>(buft->context);
    auto * storage = new ggml_backend_vk_buffer_context(type->device, std::make_shared<vk_buffer_struct>(), type->name);
    ggml_backend_buffer_i iface{};
    iface.get_base = ggml_backend_vk_buffer_get_base;
    iface.free_buffer = ggml_backend_vk_buffer_free_buffer;
    return ggml_backend_buffer_init(buft, iface, storage, bytes);
}

// A buffer type over the layout-only buffers: the device's sizing and alignment rules, no memory.
struct vk_hc_layout_buft {
    ggml_backend_vk_buffer_type_context type;
    ggml_backend_buffer_type buft {};

    explicit vk_hc_layout_buft(const vk_device & device) : type{ "HC layout only", device } {
        buft.context = &type;
        buft.iface.get_name = ggml_backend_vk_buffer_type_name;
        buft.iface.alloc_buffer = ggml_vk_hc_layout_buffer;
        buft.iface.get_alignment = ggml_backend_vk_buffer_type_get_alignment;
        buft.iface.get_max_size = ggml_backend_vk_buffer_type_get_max_size;
        buft.iface.get_alloc_size = ggml_backend_vk_buffer_type_get_alloc_size;
    }
    vk_hc_layout_buft(const vk_hc_layout_buft &) = delete;
    vk_hc_layout_buft & operator=(const vk_hc_layout_buft &) = delete;
};

static void ggml_vk_configure_hc_layout_device(vk_device_struct & dev) {
    const auto pipe = dev.pipeline_q8_0_wmma_hc_pre; // capability marker from the cover device
    dev.driver_id = vk::DriverId::eMesaRadv;
    memcpy(dev.properties.deviceName.data(), "GFX1151", sizeof("GFX1151"));
    dev.radv_gfx11 = true;
    dev.properties.limits.minStorageBufferOffsetAlignment = 4; // modeled RADV, not the generic cover fixture's 16
    dev.suballocation_block_size = size_t(1) << 30; // Vulkan's default gallocr chunk limit
    dev.float_controls_rte_fp16 = dev.float_controls_denorm_preserve_fp16 = true;
    dev.fp16 = dev.coopmat_support = dev.coopmat_acc_f32_support = true;
    dev.coopmat_m = dev.coopmat_n = dev.coopmat_k = 16;
    dev.subgroup_size_control = dev.subgroup_require_full_support = true;
    dev.pipeline_hc_down_quant = dev.pipeline_hc_down32 = dev.pipeline_hc_down64 = dev.pipeline_hc_down_edge = pipe;
    dev.pipeline_hc_act_f32 = dev.pipeline_hc_up = dev.pipeline_hc_up_norm_f16 = pipe;
    dev.pipeline_hc_producer_rms = dev.pipeline_hc_producer_post = pipe;
    dev.pipeline_hc_producer_rms_norm_f16 = dev.pipeline_hc_producer_post_norm_f16 = pipe;
    dev.pipeline_mmid_routed[GGML_TYPE_Q6_K] = dev.pipeline_mmid_routed_slots[GGML_TYPE_Q6_K] = pipe;
    dev.pipeline_count_experts_f16 = pipe;
    dev.pipeline_rms_norm_hc_post_f32.fill(pipe);
    dev.pipeline_rms_norm_hc_post_defer_f32 = pipe;
    for (auto & p : dev.pipeline_hc_producer_post_defer) { p = pipe; }
    dev.pipeline_ssm_in_conv = dev.pipeline_ssm_in_conv_boundary = pipe;
}

static void ggml_vk_hc_layout_bindings(const vk_device & dev, uint32_t bindings) {
    dev->storage_bindings = bindings;
    auto & limits = dev->properties.limits;
    limits.maxDescriptorSetStorageBuffers = limits.maxPerStageDescriptorStorageBuffers = limits.maxPerStageResources = bindings;
    for (unsigned mask = 0; mask < 4; ++mask) {
        for (unsigned kind = 0; kind < 4; ++kind) {
            auto & pipe = ggml_vk_moe_hc_pipeline(dev, mask, kind);
            const uint32_t n = ggml_vk_moe_hc_bindings(dev, mask, kind);
            if (!n) {
                pipe.reset();
            } else if (!pipe) {
                pipe = std::make_shared<vk_pipeline_struct>();
                pipe->parameter_count = n;
            }
        }
    }
}

// Counterfactuals on an allocated layer which accepted BOTH independent plans. No device memory
// is touched. Every probe goes back through the real producer-to-writer preflight.
static void ggml_vk_hc_pair_veto_controls(ggml_backend_vk_context * ctx, ggml_cgraph * g, int p, int s, int g2) {
    auto accepted = [&](bool gate) {
        int writer = -1, end = -1;
        const auto m = ggml_vk_hc_pair_candidate(ctx, g, gate ? s : p, gate, writer, end);
        GGML_ASSERT(!m.slots || m.hc == g2);
        return m.slots != nullptr;
    };
    auto * post = g->nodes[p];
    GGML_ASSERT(accepted(false) && accepted(true));

    const auto flags = post->flags;
    ggml_set_output(post);
    GGML_ASSERT(!accepted(false));
    post->flags = flags;

    // A reader outside the scheduler slice is visible only through the parent use-count table.
    auto extra_reader = [&](int idx, bool gate) {
        auto & uses = g->use_counts[ggml_hash_find(&g->visited_hash_set, g->nodes[idx])];
        ++uses;
        GGML_ASSERT(!accepted(gate));
        --uses;
    };
    extra_reader(p, false);
    extra_reader(s + 1, true); // the gated row is no longer private to the skipped ADD

    // Bind a later layer's single-use leaf to the omitted bytes without changing the producer's logical uses.
    ggml_tensor * late_leaf = nullptr;
    for (int j = g2 + 3; j < g->n_nodes && !late_leaf; ++j) {
        for (auto * src : g->nodes[j]->src) {
            if (src && src->op == GGML_OP_NONE && !src->view_src && src->buffer &&
                    ggml_nbytes(src) <= ggml_nbytes(g->nodes[s + 1]) && ggml_vk_use_count(g, src) == 1) {
                late_leaf = src;
                break;
            }
        }
    }
    GGML_ASSERT(late_leaf);
    const auto original_buffer = late_leaf->buffer;
    void * const original_data = late_leaf->data;
    for (bool gate : {false, true}) {
        const auto * omitted = gate ? g->nodes[s + 1] : post;
        late_leaf->buffer = omitted->buffer;
        late_leaf->data = omitted->data;
        GGML_ASSERT(!accepted(gate));
        late_leaf->buffer = original_buffer;
        late_leaf->data = original_data;
        GGML_ASSERT(accepted(gate));
    }

    auto * r = post->src[1];
    // A genuine contiguous residual subview: its last element is within the backing allocation
    // and +4 is binding-aligned on this modeled device. The full tensor is the positive control.
    std::unique_ptr<ggml_context, decltype(&ggml_free)> tmp(
            ggml_init({3 * ggml_tensor_overhead(), nullptr, true}), ggml_free);
    auto * full = ggml_new_tensor_3d(tmp.get(), GGML_TYPE_F32, r->ne[0], r->ne[1], r->ne[2]);
    auto * root = ggml_new_tensor_1d(tmp.get(), GGML_TYPE_F32, ggml_nelements(r) + 1);
    auto * shifted = ggml_view_3d(tmp.get(), root, r->ne[0], r->ne[1], r->ne[2], r->nb[1], r->nb[2], sizeof(float));
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buf(
            ggml_backend_alloc_ctx_tensors_from_buft(tmp.get(), r->buffer->buft), ggml_backend_buffer_free);
    GGML_ASSERT(buf && ggml_are_same_layout(full, shifted));
    post->src[1] = full;
    GGML_ASSERT(accepted(false));
    post->src[1] = shifted;
    GGML_ASSERT(!accepted(false));
    post->src[1] = r;

    // Rebind the destination of a real intervening FFN mixer GEMM to the residual's prefix.
    int j = p + 3;
    for (; j < s; ++j) {
        const auto * t = g->nodes[j];
        if (t->op == GGML_OP_MUL_MAT && (t->flags & GGML_TENSOR_FLAG_COMPUTE) &&
                !t->view_src && ggml_nbytes(t) <= ggml_nbytes(r)) { break; }
    }
    GGML_ASSERT(j < s);
    auto * dst = g->nodes[j];
    const auto buffer = dst->buffer;
    void * const data = dst->data;
    dst->buffer = r->buffer;
    dst->data = r->data;
    GGML_ASSERT(!accepted(false));
    dst->buffer = buffer;
    dst->data = data;
    GGML_ASSERT(accepted(false) && accepted(true));
}

// Compare the committed G2 against the switch-off pipeline at the same allocated down and up/PRE.
static bool ggml_vk_hc_pair_selects_q8(const ggml_backend_vk_context * ctx, const ggml_cgraph * g) {
    const auto & m = ctx->moe_hc;
    const unsigned mask = ggml_vk_hc_post_mask(m.deferred_post != nullptr, m.shared_logit != nullptr);
    const auto * hc = g->nodes[m.hc];
    vk_hc_side_plan baseline{}, selected{};
    ggml_vk_select_moe_hc_pipeline(ctx, g, m.hc + 2, hc, m.norm, 0, baseline);
    const auto & pipe = ggml_vk_select_moe_hc_pipeline(ctx, g, m.hc + 2, hc, m.norm, mask, selected);
    GGML_ASSERT(selected.down == baseline.down && selected.norm.up == baseline.norm.up && selected.norm.pre == baseline.norm.pre);
    const unsigned kind = selected.down ? 2 + unsigned(selected.norm.up != nullptr) : unsigned(m.norm);
    const unsigned descriptors = 6 + 2 * unsigned(m.norm) + 2 * unsigned(selected.down != nullptr) +
                                 2 * unsigned(m.deferred_post != nullptr) + unsigned(m.shared_logit != nullptr);
    GGML_ASSERT(pipe && pipe == ggml_vk_moe_hc_pipeline(ctx->device, mask, kind) &&
                pipe->parameter_count == descriptors && descriptors <= ctx->device->storage_bindings);
    GGML_ASSERT(!selected.down || selected.down->src[0]->type == GGML_TYPE_Q8_0);
    return selected.down != nullptr;
}

// Identify physical reservations by their graph edges, not layer names or shape matches.
static void ggml_vk_hc_count_pairs(ggml_backend_vk_context * ctx, ggml_cgraph * g, ggml_vk_hc_pair_census & c) {
    std::unordered_map<const ggml_tensor *, int> starts;
    ctx->skip_node.assign(g->n_nodes, 0);
    for (int i = 0; i < g->n_nodes; ++i) {
        const auto * hc = g->nodes[i];
        if (hc->op == GGML_OP_UNARY && ggml_get_unary_op(hc) == GGML_UNARY_OP_SIGMOID && hc->ne[0] == 1) {
            starts.emplace(hc, i);
        }
        if (hc->op != GGML_OP_DSV4_HC_POST) {
            continue;
        }
        starts.emplace(hc, i);
        const auto * post = hc->src[1], * sum = hc->src[0];
        if (post->op != GGML_OP_DSV4_HC_POST || sum->op != GGML_OP_ADD || sum->src[1]->op != GGML_OP_MUL) {
            continue;
        }
        const auto * gated = sum->src[1], * sig = gated->src[1];
        const auto sig_it = starts.find(sig);
        if (sig_it == starts.end() || sig->op != GGML_OP_UNARY) {
            continue;
        }
        const int p = starts.at(post), s = sig_it->second;
        const bool adjacent = s + 1 < i && g->nodes[s + 1] == gated;
        const bool cropped = hc->ne[2] == 1;
        ++(cropped ? c.cropped_pairs : c.wide_pairs);
        c.gate_adjacent += !cropped && adjacent;

        // Layer 0: the optimizer can schedule real next-layer PLE computations
        // between the routed sum and the shared ADD. Check graph edges, not
        // layer names or a lowered count: neither fold switch can create G2.
        bool split_adds = false;
        const auto * routed = sum->src[0];
        if (!cropped && routed->op == GGML_OP_ADD) {
            const int r = ggml_vk_find_node(g, routed, s + 2, i);
            const int a = ggml_vk_find_node(g, sum, r + 1, i);
            if (r >= 0 && a > r + 1 && std::any_of(g->nodes + r + 1, g->nodes + a, [](ggml_tensor * t) {
                    return !ggml_vk_is_empty(t) && (t->flags & GGML_TENSOR_FLAG_COMPUTE);
                })) {
                const auto * slots = routed->src[1]->view_src;
                const auto * mm = slots && slots->op == GGML_OP_MUL ? slots->src[0] : slots;
                const int w = ggml_vk_find_node(g, mm, s + 2, r);
                const int e = w < 0 ? -1 : ggml_vk_find_node(g, slots, w, r);
                split_adds = w >= 0 && e >= w && e <= w + 1 && ggml_vk_moe_hc_writer_ok(ctx, mm, slots) &&
                             !ggml_vk_match_moe_hc(g, w, e).slots;
            }
        }
        c.split_add_chains += split_adds;

        int pw = -1, pe = -1, sw = -1, se = -1;
        const auto d = ggml_vk_hc_pair_candidate(ctx, g, p, false, pw, pe);
        const auto a = ggml_vk_hc_pair_candidate(ctx, g, s, true, sw, se);
        const bool defer = d.slots && d.deferred_post == post && d.hc == i;
        const bool gate  = a.slots && a.shared_logit == sig->src[0] && a.shared == gated && a.hc == i;
        GGML_ASSERT(bool(d.slots) == defer && bool(a.slots) == gate); // never reserve another layer
        // Preserve the parent graph's reader counts and allocated addresses, but end the
        // scheduler split before G2. Neither producer can commit across that boundary.
        if (defer || gate) {
            ggml_cgraph cut = ggml_graph_view(g, p, i);
            int writer = -1, end = -1;
            GGML_ASSERT(!ggml_vk_hc_pair_candidate(ctx, &cut, 0, false, writer, end).slots);
            GGML_ASSERT(!ggml_vk_hc_pair_candidate(ctx, &cut, s - p, true, writer, end).slots);
        }
        // Run the real gate commit with the post's writer and skipped ADDs already reserved.
        int writer = pw, end = pe;
        if (defer) {
            ggml_vk_reserve_moe_hc(ctx, d);
        }
        ggml_vk_try_reserve_hc_gate(ctx, g, s, writer, end);
        const auto & m = ctx->moe_hc;
        const bool committed_gate = m.shared_logit != nullptr;
        const bool both = m.deferred_post && committed_gate;
        GGML_ASSERT(m.deferred_post == d.deferred_post && bool(ctx->skip_node[s]) == committed_gate &&
                    bool(ctx->skip_node[s + 1]) == committed_gate);
        if (m.slots) {
            GGML_ASSERT(m.hc == i && (defer || committed_gate) && (!defer || (m.slots == d.slots && writer == pw && end == pe)) &&
                        (!committed_gate || (gate && m.shared_logit == a.shared_logit && m.slots == a.slots && writer == sw && end == se)));
            c.defer_post += m.deferred_post != nullptr;
            c.shared_gate += committed_gate;
            c.both += both;
            c.bare_both += both && !m.norm;
            c.gate_fallback += defer && gate && !both;
            c.q8 += ggml_vk_hc_pair_selects_q8(ctx, g);
            std::fill_n(ctx->skip_node.begin() + m.add, m.slots->ne[1], 0);
            ctx->skip_node[s] = ctx->skip_node[s + 1] = 0;
            ctx->moe_hc = {};
        }
        if (both && c.both == 1) {
            ggml_vk_hc_pair_veto_controls(ctx, g, p, s, i);
        }
        if (cropped) {
            GGML_ASSERT(!defer && !gate); // one logit: no prefill routed writer
        } else {
            if (!split_adds && ((!defer && ggml_vk_hc_defer_post_enabled()) || (!gate && ggml_vk_hc_shared_gate_enabled()))) {
                std::fprintf(stderr, "G2 [%d] '%s': post=%d (uses=%d output=%d RMS-group=%d) "
                        "gate=%d (uses sig/mul=%d/%d adjacent=%d), writers=%d/%d\n",
                        i, hc->name, int(defer), ggml_node_get_use_count(g, p),
                        int(bool(post->flags & GGML_TENSOR_FLAG_OUTPUT)), int(ggml_vk_can_fuse_hc_post_rms_norm(ctx, g, p)),
                        int(gate), ggml_node_get_use_count(g, s), int(ggml_vk_use_count(g, gated)), int(adjacent), pw, sw);
            }
        }
    }
}

// Collect the production planner's decisions at the three producer dispatch points. A matched
// normalized MoE combine owns the post and its norm; otherwise the post can fuse the norm,
// or (when it doesn't) plain RMS/MUL can win at the next node.
static void ggml_vk_hc_count_plans(ggml_backend_vk_context * ctx, ggml_cgraph * g, ggml_vk_hc_norm_census & c) {
    ctx->skip_node.assign(g->n_nodes, 0);
    const bool elementwise[] = { true, true, true };
    const bool mmid_mul[] = { false, true };
    for (int i = 0; i < g->n_nodes; ++i) {
        auto * mul = g->nodes[i];
        if (ctx->skip_node[i] || !(mul->flags & GGML_TENSOR_FLAG_COMPUTE)) {
            continue;
        }
        if (mul->op == GGML_OP_MUL_MAT_ID && ggml_vk_moe_hc_enabled(ctx) && ctx->moe_hc.hc < i &&
                ctx->device->pipeline_mmid_routed_slots[mul->src[0]->type]) {
            ctx->num_additional_fused_ops = ggml_vk_can_fuse(ctx, g, i, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL }) &&
                    !ggml_vk_fusion_overwrites(g->nodes + i, 2, mmid_mul, g->nodes[i + 1]);
            ggml_vk_can_fuse_moe_hc(ctx, g, i);
            ctx->num_additional_fused_ops = 0;
        }
        if (mul->op != GGML_OP_MUL) {
            continue;
        }
        const auto * down = ggml_vk_hc_producer_down(g, i);
        if (!down) {
            continue;
        }
        const auto * rms = g->nodes[i - 1];
        const ggml_tensor * post = nullptr;
        const bool moe = i >= 2 && ctx->moe_hc.hc == i - 2 && ctx->moe_hc.norm;
        if (moe || (i >= 2 && ggml_vk_can_fuse_hc_post_rms_norm(ctx, g, i - 2) &&
                    !ggml_vk_fusion_overwrites(g->nodes + i - 2, 3, elementwise, mul) &&
                    !ggml_vk_fusion_overwrites(g->nodes + i - 2, 3, elementwise, g->nodes[i - 2]))) {
            post = g->nodes[i - 2];
        } else if (!ggml_vk_can_fuse(ctx, g, i - 1, { GGML_OP_RMS_NORM, GGML_OP_MUL }) ||
                   ggml_vk_fusion_overwrites(g->nodes + i - 1, 2, elementwise, mul) ||
                   (i >= 2 && ggml_vk_add_rms_pair(ctx, g, i - 2))) {
            ++c.producer_veto;
            continue;
        }
        if (!ggml_vk_hc_producer_enabled() || (!moe && !ggml_vk_hc_producer_norm_ok(ctx, rms, mul, post))) {
            ++c.producer_veto;
            continue;
        }
        if (!ggml_vk_hc_side_ok(ctx, g, i, down, post)) {
            ++c.side_veto;
            continue;
        }
        const auto plan = ggml_vk_plan_hc_norm(ctx, g, i, down, post);
        if (!plan.up) {
            // Distinguish an actual up/PRE veto (including its allocated output) from a
            // joint lifetime/order veto. Find the real consumer independently of the planner.
            int pre = i + 1;
            while (pre < g->n_nodes && !(g->nodes[pre]->op == GGML_OP_DSV4_HC_PRE && g->nodes[pre]->src[0]->view_src == mul)) {
                ++pre;
            }
            const auto * gate = pre < g->n_nodes ? g->nodes[pre]->src[1]->view_src : nullptr;
            int up = pre - 1;
            while (up > i && g->nodes[up] != gate) { --up; }
            const bool up_ok = up > i && ggml_vk_match_hc_pre(ctx, g, up).out;
            int & veto = up_ok ? c.joint_veto : c.up_veto;
            if (++veto == 1) {
                std::fprintf(stderr, "first %s veto [%d] %s:", up_ok ? "joint" : "up/PRE", i, mul->name);
                for (int j = i; j < g->n_nodes && j <= pre && j - i < 32; ++j) {
                    std::fprintf(stderr, " %s", ggml_op_desc(g->nodes[j]));
                }
                std::fprintf(stderr, "\n");
            }
            continue;
        }
        auto * pre = g->nodes[plan.pre];
        GGML_ASSERT(pre->op == GGML_OP_DSV4_HC_PRE && pre->src[0]->view_src == mul && pre->src[1]->view_src == plan.up);
        ++(moe ? c.moe : post ? c.post : c.plain);
        if (!c.overlap_control) {
            // Counterfactual placement, not an extra edge: PRE writing x would race the
            // switch-off up. The joint planner must reject it too. Restore immediately.
            GGML_ASSERT(!pre->view_src);
            auto * buffer = pre->buffer;
            void * data = pre->data;
            pre->buffer = mul->buffer;
            pre->data = mul->data;
            c.overlap_control = !ggml_vk_plan_hc_norm(ctx, g, i, down, post).up;
            pre->buffer = buffer;
            pre->data = data;
            GGML_ASSERT(c.overlap_control);
        }
    }
}

static size_t ggml_vk_hc_layout_bytes(ggml_tensor * const * placed, const size_t * offsets, int n_placed) {
    size_t bytes = 0;
    for (int k = 0; k < n_placed; ++k) { bytes = std::max(bytes, offsets[k] + ggml_nbytes(placed[k])); }
    return bytes;
}

static void ggml_vk_hc_layout_bind(ggml_tensor * const * placed, const size_t * offsets, int n_placed, ggml_backend_buffer_t buffer) {
    auto * base = buffer ? static_cast<char *>(ggml_backend_buffer_get_base(buffer)) : nullptr;
    for (int k = 0; k < n_placed; ++k) {
        placed[k]->buffer = buffer;
        placed[k]->data = base ? base + offsets[k] : nullptr;
    }
}

bool ggml_vk_test_hc_private_store(const ggml_cgraph * graph, int store, const ggml_tensor * omitted,
        ggml_tensor * const * placed, const size_t * offsets, int n_placed) {
    return with_cover_test_device([&](const ggml_vk_cover_test_device & d) {
        auto * ctx = static_cast<ggml_backend_vk_context *>(d.backend->context);
        vk_hc_layout_buft layout(ctx->device);
        std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> arena(
                ggml_vk_hc_layout_buffer(&layout.buft, ggml_vk_hc_layout_bytes(placed, offsets, n_placed)), ggml_backend_buffer_free);
        ggml_backend_buffer_set_usage(arena.get(), GGML_BACKEND_BUFFER_USAGE_COMPUTE);
        ggml_vk_hc_layout_bind(placed, offsets, n_placed, arena.get());
        GGML_ASSERT(omitted->buffer == arena.get());
        vk_hc_pair_alias_index aliases;
        const bool ok = aliases.private_store(ctx, graph, store, omitted, ggml_vk_tensor_range(ctx, omitted));
        ggml_vk_hc_layout_bind(placed, offsets, n_placed, nullptr);
        return ok;
    });
}

void ggml_vk_test_hc_pair_lifetime(const ggml_cgraph * graph, const ggml_tensor * t, int * defined, int * first_read) {
    const auto life = ggml_vk_hc_pair_lifetimes(graph);
    const auto it = life.find(t);
    const auto use = it == life.end() ? vk_hc_pair_lifetime{} : it->second;
    *defined = use.first_read < 0 || use.defined < use.first_read ? use.defined : -1;
    *first_read = use.first_read;
}

bool ggml_vk_test_hc_norm_census(ggml_cgraph * graph, ggml_vk_hc_norm_census * counts) {
    *counts = {};
    if (!ggml_vk_hc_norm_enabled() || !ggml_vk_hc_producer_enabled()) {
        std::fprintf(stderr, "HC layout census requires HC_GEMM, HC_PRODUCER_Q8 and HC_NORM_F16 enabled\n");
        return false;
    }
    return with_cover_test_device([&](const ggml_vk_cover_test_device & d) {
        auto * ctx = static_cast<ggml_backend_vk_context *>(d.backend->context);
        ggml_vk_configure_hc_layout_device(*ctx->device);
        ggml_vk_hc_layout_bindings(ctx->device, 13);
        vk_hc_layout_buft layout(ctx->device);
        auto & buft = layout.buft;

        // Exactly one placement domain (the last device in a scheduler must report CPU).
        // Only graph_optimize is implemented: there is no graph_compute or memory transfer.
        ggml_backend_device dev {};
        dev.context = &buft;
        dev.iface.get_type = [](ggml_backend_dev_t) { return GGML_BACKEND_DEVICE_TYPE_CPU; };
        dev.iface.supports_op = [](ggml_backend_dev_t, const ggml_tensor *) { return true; };
        dev.iface.supports_buft = [](ggml_backend_dev_t dev, ggml_backend_buffer_type_t b) { return b == dev->context; };
        d.backend->device = &dev;
        d.backend->iface.get_name = [](ggml_backend_t) { return "HC layout only"; };

        // The model/cache buffers are zero-byte CPU placeholders. Give their roots distinct
        // aligned ranges, retain their existing views, and keep them OUT of the activation
        // free list. Do not leak these temporary bindings into the next ubatch's model.
        struct bindings {
            struct entry { ggml_tensor * tensor; ggml_backend_buffer_t buffer; void * data; };
            std::vector<entry> saved;
            ~bindings() {
                for (const auto & s : saved) { s.tensor->buffer = s.buffer; s.tensor->data = s.data; }
            }
        } restore;
        std::map<ggml_backend_buffer_t, std::vector<ggml_tensor *>> external;
        auto save = [&](ggml_tensor * t) {
            restore.saved.push_back({t, t->buffer, t->data});
            if (!t->view_src && (t->buffer || t->data)) { external[t->buffer].push_back(t); }
            t->buffer = nullptr;
            t->data = nullptr;
        };
        for (int i = 0; i < graph->n_leafs; ++i) { save(graph->leafs[i]); }
        for (int i = 0; i < graph->n_nodes; ++i) { save(graph->nodes[i]); }
        using buffer_ptr = std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)>;
        std::vector<buffer_ptr> static_buffers;
        for (auto & group : external) {
            buffer_ptr b(ggml_backend_buft_alloc_buffer_n(&buft, group.second.data(), int(group.second.size())), ggml_backend_buffer_free);
            if (!b) { return false; }
            if (group.first) { ggml_backend_buffer_set_usage(b.get(), group.first->usage); }
            static_buffers.push_back(std::move(b));
        }
        ggml_backend_t backend = d.backend;
        ggml_backend_buffer_type_t allocator = &buft;
        std::unique_ptr<ggml_backend_sched, decltype(&ggml_backend_sched_free)> sched(
                ggml_backend_sched_new(&backend, &allocator, 1, graph->n_nodes + graph->n_leafs, false, false), ggml_backend_sched_free);
        if (!ggml_backend_sched_alloc_graph(sched.get(), graph) || ggml_backend_sched_get_n_splits(sched.get()) != 1) {
            return false;
        }
        // Inspect the same kind of view graph_compute receives, with the parent's reader counts.
        ggml_cgraph split = ggml_graph_view(graph, 0, graph->n_nodes);
        ggml_vk_hc_count_pairs(ctx, &split, counts->bindings13);
        ggml_vk_hc_layout_bindings(ctx->device, 12);
        ggml_vk_hc_count_pairs(ctx, &split, counts->bindings12);
        ggml_vk_hc_count_plans(ctx, &split, *counts);
        return true;
    });
}
