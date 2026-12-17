struct test_vk_ple_tap : test_vk_glue_fusion {
    enum variant { four_taps, inplace_adds, pack_reader, strided_weight, terminal_mul, intervening_write };
    static constexpr int channels = 67, tokens = 37, taps = 4, dilation = 3;
    const variant kind;
    ggml_tensor * out = nullptr;
    ggml_tensor * reader = nullptr;
    ggml_tensor * first_pack = nullptr;
    ggml_tensor * activations = nullptr;
    ggml_tensor * kernel = nullptr;

    explicit test_vk_ple_tap(variant kind) :
        test_vk_glue_fusion("GGML_VK_FUSE_PLE_TAP", kind == inplace_adds ? "ggml_backend_vk_ple_tap_add_count" :
                            "ggml_backend_vk_ple_tap_count", kind == four_taps ? taps : kind == inplace_adds ? taps - 1 : 0),
        kind(kind) {}

    std::string op_desc(ggml_tensor *) override { return "PLE_TAP"; }
    std::string vars() override {
        static const char * names[] = {"four_taps", "inplace_adds", "pack_reader", "strided_weight", "terminal_mul", "intervening_write"};
        return std::string("case=") + names[kind];
    }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        const bool chain = kind == four_taps || kind == inplace_adds;
        const int history = dilation * (taps - 1);
        activations = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tokens + history, channels, kind == inplace_adds ? 1 : 2);
        kernel = kind == intervening_write ? nullptr :
                 ggml_new_tensor_2d(ctx, kind == strided_weight ? GGML_TYPE_F32 : GGML_TYPE_F16, taps, channels);
        ggml_tensor * padded = kind == intervening_write ? ggml_dup(ctx, activations) : activations;
        ggml_tensor * sum = nullptr;
        for (int k = chain ? 0 : taps - 1; k < taps; ++k) {
            auto * window = ggml_view_3d(ctx, padded, tokens, channels, padded->ne[2], padded->nb[1], padded->nb[2], k*dilation*sizeof(float));
            auto * pack = ggml_cont(ctx, ggml_transpose(ctx, window));
            if (!sum) { first_pack = pack; }
            ggml_tensor * w;
            if (kind == intervening_write) {
                if (gf) { ggml_build_forward_expand(gf, pack); }
                // The weight depends on this overwrite; the pack must still read the old window.
                auto * written = ggml_cpy(ctx, ggml_neg(ctx, activations), padded);
                w = ggml_view_1d(ctx, written, channels, 0);
            } else {
                auto * col = ggml_view_2d(ctx, kernel, 1, channels, kernel->nb[1], k * kernel->nb[0]);
                w = kind == strided_weight ? ggml_transpose(ctx, col) :
                    ggml_cast(ctx, ggml_reshape_1d(ctx, ggml_cont(ctx, col), channels), GGML_TYPE_F32);
            }
            auto * term = ggml_mul(ctx, pack, w);
            sum = !sum ? term : kind == inplace_adds ? ggml_add_inplace(ctx, sum, term) : ggml_add(ctx, sum, term);
        }
        reader = kind == pack_reader ? ggml_dup(ctx, first_pack) : nullptr;
        out = kind == terminal_mul ? sum : ggml_dup(ctx, sum);
        return out;
    }

    void prepare_graph(ggml_cgraph * g) override {
        if (reader) { ggml_build_forward_expand(g, reader); }
    }
    std::vector<ggml_tensor *> fusion_test_nodes() override {
        if (reader) { return {out, reader}; }
        if (kind == terminal_mul) { return {out, first_pack}; } // the callback may inspect its operand
        return {out};
    }

    void initialize_tensors(ggml_context *) override {
        // Nonuniform mantissas exercise separate rounding of a product before its addition to the preceding sum.
        std::vector<float> x(ggml_nelements(activations));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = (int((i * 541) % 2003) - 1001) / 997.0f;
        }
        ggml_backend_tensor_set(activations, x.data(), 0, ggml_nbytes(activations));
        if (!kernel) { return; }
        x.resize(ggml_nelements(kernel));
        for (size_t i = 0; i < x.size(); ++i) {
            x[i] = (int((i * 79) % 389) - 194) / 193.0f;
        }
        if (kernel->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half(x.size());
            ggml_fp32_to_fp16_row(x.data(), half.data(), int64_t(x.size()));
            ggml_backend_tensor_set(kernel, half.data(), 0, ggml_nbytes(kernel));
        } else {
            ggml_backend_tensor_set(kernel, x.data(), 0, ggml_nbytes(kernel));
        }
    }
};

static void add_vk_ple_tap_tests(std::vector<std::unique_ptr<test_case>> & cases) {
    using t = test_vk_ple_tap;
    for (auto kind : {t::four_taps, t::inplace_adds, t::pack_reader, t::strided_weight, t::terminal_mul, t::intervening_write}) {
        cases.emplace_back(new t(kind));
    }
}
