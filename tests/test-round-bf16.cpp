#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#ifdef DFLOW_METAL
#include "ggml-metal.h"
#else
#include "ggml-vulkan.h"
#endif
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

struct fusion_api {
    void * info;
    void (*set)(void *, bool);
    int (*stats)(void *, const char **, uint64_t *, int);
    uint64_t count(bool gelu = false) {
        int n = stats(info, nullptr, nullptr, 0);
        std::vector<const char *> labels(n);
        std::vector<uint64_t> counts(n);
        stats(info, labels.data(), counts.data(), n);
        uint64_t sum = 0;
        for (int i = 0; i < n; ++i) {
            if (!gelu || std::strcmp(labels[i], "CPY+UNARY+CPY+CPY") == 0) sum += counts[i];
        }
        return sum;
    }
};

enum test_mode {
    ROUND, KEEP_DOWN, SHARE_DOWN, TRANSPOSE,
    GELU, KEEP_UP, KEEP_ACT, SILU, SHARE_UP, SHARE_ACT, TRANSPOSE_BF16,
};

static void run(ggml_backend_t backend, fusion_api & api, int n, test_mode mode) {
    ggml_context * ctx = ggml_init({16*1024*1024, nullptr, true});
    const bool activation = mode >= GELU;
    const bool matrix = mode == TRANSPOSE || mode == TRANSPOSE_BF16;
    ggml_tensor * input = matrix ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 17, 19) : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_set_input(input);
    auto * src = mode == TRANSPOSE ? ggml_transpose(ctx, input) : input;
    auto * down = ggml_cast(ctx, src, GGML_TYPE_BF16);
    auto * up = ggml_cast(ctx, mode == TRANSPOSE_BF16 ? ggml_transpose(ctx, down) : down, GGML_TYPE_F32);
    if (mode == KEEP_DOWN || activation) ggml_set_output(down);
    auto * out = mode == SHARE_DOWN ? ggml_add(ctx, up, ggml_cast(ctx, down, GGML_TYPE_F32)) : up;
    if (activation) {
        auto * act = mode == SILU ? ggml_silu(ctx, up) : ggml_gelu_erf(ctx, up);
        if (mode == KEEP_UP) ggml_set_output(up);
        if (mode == KEEP_ACT) ggml_set_output(act);
        out = ggml_cast(ctx, ggml_cast(ctx, act, GGML_TYPE_BF16), GGML_TYPE_F32);
        if (mode == SHARE_UP) out = ggml_add(ctx, out, up);
        if (mode == SHARE_ACT) out = ggml_add(ctx, out, act);
    }
    ggml_set_output(out);
    auto * graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, out);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    GGML_ASSERT(ggml_gallocr_alloc_graph(alloc, graph));
    size_t count = ggml_nelements(input);
    std::vector<float> values(count), reference(count), actual(count);
    const uint32_t edges[] = {0, 0x80000000u, 1, 0x007fffffu, 0x00800000u, 0x3f808000u,
        0x3f818000u, 0xbf808000u, 0x7f7fffffu, 0x7f800000u, 0xff800000u, 0x7fc00000u,
        0x7f800001u, 0x7fffffffu, 0xffc00001u};
    for (size_t i = 0; i < count; ++i) {
        uint32_t bits = i < sizeof(edges)/sizeof(edges[0]) ? edges[i] : uint32_t(i*2654435761u);
        if (activation && i < 65536) bits = uint32_t(i) << 16;
        std::memcpy(&values[i], &bits, sizeof(bits));
    }
    ggml_backend_tensor_set(input, values.data(), 0, values.size()*sizeof(float));
    api.set(api.info, false);
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(out, reference.data(), 0, reference.size()*sizeof(float));
    std::vector<uint8_t> saved_down(ggml_nbytes(down));
    ggml_backend_tensor_get(down, saved_down.data(), 0, saved_down.size());
    std::vector<uint8_t> zero(saved_down.size(), 0);
    ggml_backend_tensor_set(down, zero.data(), 0, zero.size());
    auto before = api.count(activation);
    api.set(api.info, true);
    ggml_backend_tensor_set(input, values.data(), 0, values.size()*sizeof(float));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    ggml_backend_tensor_get(out, actual.data(), 0, actual.size()*sizeof(float));
    for (size_t i = 0; i < count; ++i) {
        if (std::memcmp(&reference[i], &actual[i], sizeof(float)) != 0) {
            uint32_t a, b;
            std::memcpy(&a, &reference[i], sizeof(a));
            std::memcpy(&b, &actual[i], sizeof(b));
            std::cerr << "MISMATCH mode=" << mode << " i=" << i << " reference=" << std::hex << a << " actual=" << b << std::dec << std::endl;
            GGML_ASSERT(false);
        }
    }
    auto fused = api.count(activation) - before;
    if (activation) {
        GGML_ASSERT(fused == (mode == GELU ? 1 : 0));
    } else {
        GGML_ASSERT((mode == ROUND && fused > 0) || (mode != ROUND && fused == 0));
    }
    if (mode == KEEP_DOWN || activation) {
        std::vector<uint8_t> actual_down(saved_down.size());
        ggml_backend_tensor_get(down, actual_down.data(), 0, actual_down.size());
        GGML_ASSERT(saved_down == actual_down);
    }
    std::cout << "PASS n=" << count << " mode=" << mode << " fused=" << fused << std::endl;
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
}

int main() {
#ifdef DFLOW_METAL
    auto backend = ggml_backend_metal_init();
#else
    auto backend = ggml_backend_vk_init(0);
#endif
    if (!backend) {
        return 77;
    }
    auto dev = ggml_backend_get_device(backend);
    auto reg = ggml_backend_dev_backend_reg(dev);
    auto get = (void * (*)(ggml_backend_dev_t))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_get");
    auto set = (void (*)(void *, bool))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_set_enabled");
    auto init = (void (*)(void *))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_init");
    auto stats = (int (*)(void *, const char **, uint64_t *, int))ggml_backend_reg_get_proc_address(reg, "ggml_backend_fusion_stats_get");
    GGML_ASSERT(get && set && init && stats);
    fusion_api api{get(dev), set, stats};
    init(api.info);
    for (int n : {1, 3, 7, 31, 255, 257, 1025, 65539}) run(backend, api, n, ROUND);
    for (auto mode : {KEEP_DOWN, SHARE_DOWN, TRANSPOSE}) run(backend, api, 1025, mode);
#ifdef DFLOW_METAL
    for (auto mode : {GELU, KEEP_UP, KEEP_ACT, SILU, SHARE_UP, SHARE_ACT, TRANSPOSE_BF16}) run(backend, api, 65539, mode);
#endif
    ggml_backend_free(backend);
}
