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

static void ggml_vk_configure_hc_layout_device(vk_device_struct & dev) {
    const auto pipe = dev.pipeline_q8_0_wmma_hc_pre; // capability marker from the cover device
    dev.driver_id = vk::DriverId::eMesaRadv;
    memcpy(dev.properties.deviceName.data(), "GFX1151", sizeof("GFX1151"));
    dev.properties.limits.minStorageBufferOffsetAlignment = 4; // modeled RADV, not the generic cover fixture's 16
    dev.suballocation_block_size = size_t(1) << 30; // Vulkan's default gallocr chunk limit
    dev.float_controls_rte_fp16 = dev.float_controls_denorm_preserve_fp16 = true;
    dev.fp16 = dev.coopmat_support = dev.coopmat_acc_f32_support = true;
    dev.coopmat_m = dev.coopmat_n = dev.coopmat_k = 16;
    dev.subgroup_size_control = dev.subgroup_require_full_support = true;
    dev.pipeline_hc_down_quant = dev.pipeline_hc_down32 = dev.pipeline_hc_down64 = dev.pipeline_hc_down_edge = pipe;
    dev.pipeline_hc_act_f32 = dev.pipeline_hc_up = dev.pipeline_hc_up_norm_f16 = pipe;
    dev.pipeline_hc_producer_rms = dev.pipeline_hc_producer_post = dev.pipeline_hc_producer_moe = pipe;
    dev.pipeline_hc_producer_rms_norm_f16 = dev.pipeline_hc_producer_post_norm_f16 = dev.pipeline_hc_producer_moe_norm_f16 = pipe;
    dev.pipeline_mmid_routed[GGML_TYPE_Q6_K] = dev.pipeline_mmid_routed_slots[GGML_TYPE_Q6_K] = pipe;
    dev.pipeline_count_experts_f16 = dev.pipeline_moe_hc_combine[0] = dev.pipeline_moe_hc_combine[1] = pipe;
    dev.pipeline_ssm_in_conv = dev.pipeline_ssm_in_conv_boundary = pipe;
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

bool ggml_vk_test_hc_norm_census(ggml_cgraph * graph, ggml_vk_hc_norm_census * counts) {
    *counts = {};
    if (!ggml_vk_hc_norm_enabled() || !ggml_vk_hc_producer_enabled()) {
        std::fprintf(stderr, "HC layout census requires HC_GEMM, HC_PRODUCER_Q8 and HC_NORM_F16 enabled\n");
        return false;
    }
    return with_cover_test_device([&](const ggml_vk_cover_test_device & d) {
        auto * ctx = static_cast<ggml_backend_vk_context *>(d.backend->context);
        ggml_vk_configure_hc_layout_device(*ctx->device);
        ggml_backend_vk_buffer_type_context type { "HC layout only", ctx->device };
        ggml_backend_buffer_type buft {};
        buft.context = &type;
        buft.iface.get_name = ggml_backend_vk_buffer_type_name;
        buft.iface.alloc_buffer = ggml_vk_hc_layout_buffer;
        buft.iface.get_alignment = ggml_backend_vk_buffer_type_get_alignment;
        buft.iface.get_max_size = ggml_backend_vk_buffer_type_get_max_size;
        buft.iface.get_alloc_size = ggml_backend_vk_buffer_type_get_alloc_size;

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
        ggml_vk_hc_count_plans(ctx, &split, *counts);
        return true;
    });
}
