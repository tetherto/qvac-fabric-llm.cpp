enum class attn_gate_pack_probe { valid, read_pack, shifted_gate, overwrite, split_tail, unary_branch, unary_overwrite };

struct test_attn_gate_pack : test_vk_glue_fusion {
    const int64_t head, heads, tokens;
    const attn_gate_pack_probe probe;
    ggml_tensor * input = nullptr, * product = nullptr, * result = nullptr, * reader = nullptr;

    test_attn_gate_pack(int64_t head, int64_t heads, int64_t tokens, attn_gate_pack_probe probe = attn_gate_pack_probe::valid) :
        test_vk_glue_fusion("GGML_VK_FUSE_ATTN_GATE_PACK", "ggml_backend_vk_attn_gate_pack_fusion_count",
                            probe == attn_gate_pack_probe::valid || probe == attn_gate_pack_probe::unary_branch),
        head(head), heads(heads), tokens(tokens), probe(probe) {}

    std::string op_desc(ggml_tensor *) override { return "ATTN_GATE_PACK"; }
    std::string vars() override {
        static constexpr const char * probes[] = {"valid", "read_pack", "shifted_gate", "overwrite", "split_tail",
                                                  "unary_branch", "unary_overwrite"};
        return VARS_TO_STR3(head, heads, tokens) + ",probe=" + probes[int(probe)];
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const int64_t width = head * heads;
        const size_t stride = 2 * head * sizeof(float), pitch = 2 * width * sizeof(float);
        input = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 2 * width, tokens);
        ggml_tensor * full = ggml_scale(ctx, input, 0.875f);
        const size_t offset = (head - (probe == attn_gate_pack_probe::shifted_gate)) * sizeof(float);
        ggml_tensor * gate = ggml_view_3d(ctx, full, head, heads, tokens, stride, pitch, offset);
        ggml_tensor * pack = ggml_cont_2d(ctx, gate, width, tokens);
        if (gf) { ggml_build_forward_expand(gf, pack); }

        // Finish the other branch after the early pack, as top-k and attention do in prefill.
        ggml_tensor * q_src = probe == attn_gate_pack_probe::overwrite       ? ggml_scale_inplace(ctx, full, -1.0f) :
                              probe == attn_gate_pack_probe::unary_overwrite ? ggml_silu_inplace(ctx, full) : full;
        ggml_tensor * q = ggml_cont_2d(ctx, ggml_view_3d(ctx, q_src, head, heads, tokens, stride, pitch, 0), width, tokens);
        if (probe == attn_gate_pack_probe::unary_branch) {
            q = ggml_silu(ctx, q); // the pack must still sink past an unrelated unary
        }
        ggml_tensor * attn = ggml_scale(ctx, ggml_sqr(ctx, q), -0.125f);
        if (gf) { ggml_build_forward_expand(gf, attn); }
        product = ggml_mul(ctx, attn, ggml_sigmoid(ctx, pack));
        reader = probe == attn_gate_pack_probe::read_pack ? ggml_sqr(ctx, pack) : nullptr;
        result = reader ? ggml_add(ctx, product, reader) :
                 probe == attn_gate_pack_probe::split_tail ? product : ggml_scale(ctx, product, 0.5f);
        return result;
    }

    void initialize_tensors(ggml_context * ctx) override {
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            if (t == input) {
                init_tensor_offset_pattern(t, -17.3f, 0.349f);
            } else if (!t->view_src) {
                ggml_backend_tensor_memset(t, 0xff, 0, ggml_nbytes(t));
            }
        }
    }
    std::vector<ggml_tensor *> fusion_test_nodes() override {
        std::vector<ggml_tensor *> verify{product};
        if (reader) { verify.push_back(reader); }
        if (result != product) { verify.push_back(result); }
        return verify;
    }
};
