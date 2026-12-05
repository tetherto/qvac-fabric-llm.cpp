#include "ggml-cpp.h"

#include <cstdint>
#include <cstdio>

using submit_count_fn = uint32_t (*)(ggml_backend_t);

// Square matmul chains that span several submits, and one tiny matmul. Above the 100 MFLOP per-submit floor a uniform
// chain gets the same submit count at any width, so the narrow chain checks that a scheduler-planned total follows its graph.
static constexpr int64_t large_width = 512, large_depth = 48, small_width = 32, narrow_width = 384;
static constexpr size_t sched_graph_size = 256;

struct test_graph {
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_cgraph * graph = nullptr;
};

static ggml_tensor * build_chain(ggml_context * ctx, ggml_tensor * w, ggml_tensor * x, int64_t depth) {
    for (int64_t i = 0; i < depth; i++) {
        x = ggml_mul_mat(ctx, w, x);
    }
    return x;
}

static void build_graph(int64_t width, int64_t depth, test_graph & out) {
    const size_t capacity = depth + 2;
    out.ctx.reset(ggml_init({capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true}));
    auto * w = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, width, width);
    auto * x = ggml_new_tensor_2d(out.ctx.get(), GGML_TYPE_F32, width, width);
    auto * y = build_chain(out.ctx.get(), w, x, depth);
    ggml_set_output(y);
    out.graph = ggml_new_graph_custom(out.ctx.get(), capacity, false);
    ggml_build_forward_expand(out.graph, y);
}

static bool make_graph(ggml_backend_t backend, int64_t width, int64_t depth, test_graph & out) {
    build_graph(width, depth, out);
    out.buf.reset(ggml_backend_alloc_ctx_tensors(out.ctx.get(), backend));
    if (!out.buf) {
        std::fprintf(stderr, "width=%lld: graph allocation failed\n", (long long) width);
        return false;
    }
    ggml_backend_buffer_clear(out.buf.get(), 0);
    return true;
}

static bool run(ggml_backend_t backend, const test_graph & g, submit_count_fn submit_count, uint32_t & count) {
    if (ggml_backend_graph_compute(backend, g.graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "graph compute failed\n");
        return false;
    }
    ggml_backend_synchronize(backend);
    count = submit_count(backend);
    return true;
}

static bool run_scheduled(ggml_backend_t backend, ggml_backend_sched_t sched, const test_graph & g, submit_count_fn submit_count,
                          uint32_t & count) {
    ggml_backend_sched_reset(sched);
    if (!ggml_backend_sched_alloc_graph(sched, g.graph) || ggml_backend_sched_graph_compute(sched, g.graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "scheduled graph compute failed\n");
        return false;
    }
    ggml_backend_sched_synchronize(sched);
    count = submit_count(backend);
    return true;
}

// Runs large, large, narrow, large through one scheduler, so every graph is planned at the same split.
static bool check_scheduled(ggml_backend_t backend, submit_count_fn submit_count) {
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend, cpu.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, sched_graph_size, false, false));
    test_graph large, narrow;
    build_graph(large_width, large_depth, large);
    build_graph(narrow_width, large_depth, narrow);
    uint32_t warmup = 0, after_large = 0, narrow_count = 0, after_narrow = 0;
    if (!run_scheduled(backend, sched.get(), large, submit_count, warmup) ||
        !run_scheduled(backend, sched.get(), large, submit_count, after_large) ||
        !run_scheduled(backend, sched.get(), narrow, submit_count, narrow_count) ||
        !run_scheduled(backend, sched.get(), large, submit_count, after_narrow)) {
        return false;
    }
    std::printf("scheduled submits: large %u, narrow %u, large after narrow %u\n", after_large, narrow_count, after_narrow);
    if (narrow_count != after_large || after_narrow != after_large) {
        std::fprintf(stderr, "a scheduled graph was sized from another graph's flops\n");
        return false;
    }
    return true;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name("Vulkan0", nullptr));
    if (!backend) {
        std::fprintf(stderr, "Vulkan0 unavailable\n");
        return 1;
    }
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
    const auto submit_count = reinterpret_cast<submit_count_fn>(ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_vk_last_submit_count"));
    if (!submit_count) {
        std::fprintf(stderr, "Vulkan submit counter unavailable\n");
        return 1;
    }

    test_graph large, small;
    if (!make_graph(backend.get(), large_width, large_depth, large) || !make_graph(backend.get(), small_width, 1, small)) {
        return 1;
    }
    uint32_t warmup = 0, after_large = 0, after_small = 0, small_count = 0;
    if (!run(backend.get(), large, submit_count, warmup) || !run(backend.get(), large, submit_count, after_large) ||
        !run(backend.get(), small, submit_count, small_count) || !run(backend.get(), large, submit_count, after_small)) {
        return 1;
    }
    std::printf("large graph submits: %u after itself, %u after the small graph (small graph: %u)\n",
                after_large, after_small, small_count);
    if (after_large < 2) {
        std::fprintf(stderr, "the large graph must span several submits\n");
        return 1;
    }
    if (after_small != after_large) {
        std::fprintf(stderr, "submit count depends on the previous graph\n");
        return 1;
    }
    return check_scheduled(backend.get(), submit_count) ? 0 : 1;
}
