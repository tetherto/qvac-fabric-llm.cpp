#pragma once

#include "ggml-backend.h"

#include <cstdint>

// per cover bit of graph_optimize: the queries whose pattern search matched, and those a clear bit hid
struct ggml_vk_cover_counts {
    static constexpr int slots = 8;
    uint64_t found[slots];
    uint64_t hidden[slots];
};

// Test-only backend whose device has the fused-block pipelines graph_optimize checks for; no Vulkan instance is created.
struct ggml_vk_cover_test_device {
    ggml_backend_t backend;
    // hands out the counts gathered so far (when counts is set), clears them, and turns counting on or off
    void (*cover_check)(bool enable, ggml_vk_cover_counts * counts);
};

struct ggml_vk_hc_norm_census {
    int plain, post, moe;                   // accepted by the joint planner, by selected producer
    int producer_veto, side_veto, up_veto, joint_veto;
    bool overlap_control;                   // an otherwise accepted PRE placed on x must be rejected
};

extern "C" {
GGML_BACKEND_API int ggml_vk_with_cover_test_device(int (*test)(const ggml_vk_cover_test_device &));
// Order a graph on the same test device without consulting the process-wide HC_ACT switch.
GGML_BACKEND_API void ggml_vk_test_order_graph(ggml_cgraph * graph, bool hc_act, struct ggml_backend_graph_optimize_params * params);
// Unoptimized ordering oracle, with the same test device, switches, and allocator callback contract.
GGML_BACKEND_API void ggml_vk_test_order_graph_reference(ggml_cgraph * graph, bool hc_act, struct ggml_backend_graph_optimize_params * params);
GGML_BACKEND_API bool ggml_vk_test_indexer_fast_shape(const ggml_tensor * node);
// Report a structural pair and whether the production size policy would enable it (no buffer/device checks).
GGML_BACKEND_API bool ggml_vk_test_select_mask(const ggml_cgraph * graph, int i, bool * profitable);
// Production HC GEMM geometry/precision gate; independent of a device, allocation addresses and the env switch.
GGML_BACKEND_API bool ggml_vk_test_hc_gemm_shape(const ggml_tensor * mm);
// Return the HC GEMM down fed by the grouped RMS/gamma MUL, or null if the producer cannot side-pack.
GGML_BACKEND_API const ggml_tensor * ggml_vk_test_hc_producer_down(const ggml_cgraph * graph, int mul_idx);
// Run the scheduler/allocator and planner on metadata only. Leaves the graph in Vulkan order;
// restores its original tensor bindings. No Vulkan instance, compute dispatch, or tensor I/O.
GGML_BACKEND_API bool ggml_vk_test_hc_norm_census(ggml_cgraph * graph, ggml_vk_hc_norm_census * counts);
}
