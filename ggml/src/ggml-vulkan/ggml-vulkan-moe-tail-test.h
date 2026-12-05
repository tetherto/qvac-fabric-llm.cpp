#pragma once

#include "ggml-backend.h"

struct ggml_backend_vk_context;

// Test-only access to the production decisions; no Vulkan instance or command buffer is created.
struct ggml_vk_moe_tail_test_device {
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;
    bool enabled;
    uint32_t (*multi_add)(ggml_backend_vk_context *, const ggml_cgraph *, int);
    int (*match)(const ggml_backend_vk_context *, const ggml_cgraph *, int);
    int (*short_conv)(const ggml_backend_vk_context *, const ggml_cgraph *, int);
};

// per cover bit of graph_optimize: the queries whose pattern search matched, and those a clear bit hid
struct ggml_vk_cover_counts {
    static constexpr int slots = 8;
    uint64_t found[slots];
    uint64_t hidden[slots];
};

struct ggml_vk_order_test_device {
    ggml_backend_t backend;
    ggml_backend_buffer_t buffer;
    bool tiled;
    void (*mark_mmid)(const ggml_backend_vk_context *, ggml_cgraph *, bool *);
    using matcher = bool (*)(const ggml_backend_vk_context *, const ggml_cgraph *, int);
    matcher mmid, controller, mix, skip_cont, fold;
    // hands out the counts gathered so far (when counts is set), clears them, and turns counting on or off
    void (*cover_check)(bool enable, ggml_vk_cover_counts * counts);
};

extern "C" {
GGML_BACKEND_API int ggml_vk_with_moe_tail_test_device(int (*test)(const ggml_vk_moe_tail_test_device &));
using ggml_vk_order_test = int (*)(const ggml_vk_order_test_device &, const ggml_vk_order_test_device &);
GGML_BACKEND_API int ggml_vk_with_order_test_devices(ggml_vk_order_test test);
}
