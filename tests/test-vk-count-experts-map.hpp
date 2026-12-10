struct test_vk_count_experts_map : test_vk_glue_fusion {
    enum routing { uniform, one_expert, sparse, each_once, mixed_skips, all_skipped };
    static constexpr uint32_t experts = 256, bn = 128;
    const routing route;
    const uint32_t tokens, slots, width;
    const ggml_type type;
    ggml_tensor * id_store = nullptr;
    ggml_tensor * ids = nullptr;
    ggml_tensor * dst_store = nullptr;
    ggml_tensor * dst = nullptr;
    std::vector<uint32_t> map;

    test_vk_count_experts_map(uint32_t tokens, routing route, ggml_type type) :
        test_vk_glue_fusion("GGML_VK_COUNT_EXPERTS_WG", "ggml_backend_vk_count_experts_wg_count", 1),
        route(route), tokens(tokens), slots(route == each_once ? std::max(8u, (experts + tokens - 1) / tokens) : 8u),
        width(tokens <= 8 && route == mixed_skips ? 259 : 7), type(type) {}

    std::string op_desc(ggml_tensor *) override { return "COUNT_EXPERTS_MAP"; }
    std::string vars() override {
        static const char * names[] = {"uniform", "one_expert", "sparse", "each_once", "mixed_skips", "all_skipped"};
        return "tokens=" + std::to_string(tokens) + ",route=" + names[route] + ",dst=" + ggml_type_name(type);
    }
    bool needs_graph_optimizer(ggml_backend_t) override { return false; }

    ggml_tensor * build_graph(ggml_context * ctx) override {
        if (route == uniform || route == one_expert) {
            ids = id_store = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, slots, tokens);
        } else {
            id_store = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 2, slots + 1, tokens);
            auto * view = ggml_view_3d(ctx, id_store, 1, slots, tokens, id_store->nb[1], id_store->nb[2], sizeof(int32_t));
            ids = ggml_permute(ctx, view, 2, 0, 1, 3);
        }
        dst_store = ggml_new_tensor_3d(ctx, type, width + 3, slots + 1, tokens);
        dst = ggml_view_3d(ctx, dst_store, width, slots, tokens, dst_store->nb[1], dst_store->nb[2], 0);
        return dst;
    }

    int32_t id_at(uint32_t i) const {
        const uint32_t n = tokens * slots;
        switch (route) {
            case uniform:     return (i * 151 + 7) % experts;
            case one_expert:  return experts - 1;
            case sparse:      return i % 13 == 0 ? 127 : (i % 5 == 0 ? 254 : 1);
            case each_once: {
                // Spread the 256 live slots over the entire view, including its last token.
                const uint32_t e = i * experts / n;
                return (i + 1) * experts / n != e ? int32_t((e * 151 + 7) % experts) : -1;
            }
            case mixed_skips: return i % 5 == 0 || i == n - 1 ? -1 : int32_t((i * 79) % experts);
            case all_skipped: return -1;
        }
        GGML_ABORT("unexpected routing");
    }

    void initialize_tensors(ggml_context *) override {
        std::vector<int32_t> storage(ggml_nelements(id_store), -1);
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t s = 0; s < slots; ++s) {
                const size_t offset = ids->view_offs + t * ids->nb[1] + s * ids->nb[0];
                storage[offset / sizeof(int32_t)] = id_at(t * slots + s);
            }
        }
        ggml_backend_tensor_set(id_store, storage.data(), 0, ggml_nbytes(id_store));
        const uint32_t n = tokens * slots;
        const uint32_t max_tiles = std::min(n, (n + bn - 1) / bn + std::min(uint32_t(experts), n) - 1);
        map.resize(1 + (2 + bn) * max_tiles);
    }

    uint64_t begin_fusion_check(ggml_backend_t backend) override {
        supported = true; // An explicitly selected map replay must execute both count implementations.
        counter.sample(backend);
        return counter.before;
    }
    bool dispatch(ggml_backend_t backend, uint8_t poison) {
        using fn = bool (*)(ggml_backend_t, const ggml_tensor *, ggml_tensor *, uint32_t, uint32_t, uint32_t *, size_t);
        const auto run = backend_proc<fn>(backend, "ggml_backend_vk_test_count_experts");
        if (!run) {
            fprintf(stderr, "COUNT_EXPERTS_MAP requires GGML_VULKAN_TEST_HOOKS=ON\n");
            return false;
        }
        ggml_backend_tensor_memset(dst_store, poison, 0, ggml_nbytes(dst_store));
        return run(backend, ids, dst, experts, bn, map.data(), map.size());
    }
    ggml_status compute_test_graph(ggml_backend_t backend) override {
        return dispatch(backend, 0xa5) ? GGML_STATUS_SUCCESS : GGML_STATUS_FAILED;
    }

    std::string check_map_and_dst(uint8_t poison) {
        std::array<uint32_t, experts> counts{};
        const auto actual_dst = snapshot(dst_store);
        std::vector<uint8_t> expected_dst(actual_dst.size(), poison);
        for (uint32_t t = 0; t < tokens; ++t) {
            for (uint32_t s = 0; s < slots; ++s) {
                const int32_t e = id_at(t * slots + s);
                if (e != -1) {
                    ++counts[e];
                } else {
                    std::fill_n(expected_dst.data() + t * dst->nb[2] + s * dst->nb[1], width * dst->nb[0], 0);
                }
            }
        }
        if (actual_dst != expected_dst) {
            auto mismatch = std::mismatch(actual_dst.begin(), actual_dst.end(), expected_dst.begin());
            return "skipped zero or live/padding poison mismatch at dst byte " + std::to_string(mismatch.first - actual_dst.begin());
        }

        const size_t rows = 1 + 2 * ((map.size() - 1) / (bn + 2));
        std::vector<uint8_t> seen(tokens * slots, 0);
        uint32_t tile = 0;
        for (uint32_t e = 0; e < experts; ++e) {
            for (uint32_t base = 0; base < counts[e]; base += bn, ++tile) {
                const uint32_t valid = std::min(uint32_t(bn), counts[e] - base);
                if (map[1 + 2 * tile] != e || map[2 + 2 * tile] != valid) {
                    return "descriptor mismatch at tile " + std::to_string(tile);
                }
                for (uint32_t lane = 0; lane < valid; ++lane) {
                    const uint32_t packed = map[rows + tile * bn + lane];
                    const uint32_t t = packed >> 16, s = packed & 0xffff;
                    if (t >= tokens || s >= slots || id_at(t * slots + s) != int32_t(e) || seen[t * slots + s]++) {
                        return "invalid or duplicate live row at tile " + std::to_string(tile) + ", lane " + std::to_string(lane);
                    }
                }
            }
        }
        return map[0] == tile ? std::string() : "total tile count mismatch";
    }

    std::string check_outputs(ggml_backend_t backend) override {
        if (!counter.read) { return std::string("missing counter: ") + counter.name; }
        // Both maps must equal the same CPU descriptors and complete per-expert membership, not a scatter order.
        auto error = check_map_and_dst(0xa5);
        if (!error.empty()) { return error; }
        const char * value = getenv(switch_name);
        const bool was_set = value != nullptr;
        const std::string original = was_set ? value : "";
        const bool enable = original == "0";
        counter.sample(backend);
        if (set_test_env(switch_name, enable ? "1" : "0")) { return "cannot toggle count switch"; }
        const bool ran = dispatch(backend, 0x5a);
        if (set_test_env(switch_name, was_set ? original.c_str() : nullptr)) { return "cannot restore count switch"; }
        if (!ran || fusion_count(backend) - counter.before != uint64_t(enable)) { return "incorrect replay count dispatch"; }
        return check_map_and_dst(0x5a);
    }
};

static void add_vk_count_experts_map_tests(std::vector<std::unique_ptr<test_case>> & cases) {
    using t = test_vk_count_experts_map;
    for (uint32_t tokens : {1, 8, 455, 993, 4096, 8192}) {
        for (auto route : {t::uniform, t::one_expert, t::sparse, t::each_once, t::mixed_skips, t::all_skipped}) {
            for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16}) {
                cases.emplace_back(new t(tokens, route, type));
            }
        }
    }
}
