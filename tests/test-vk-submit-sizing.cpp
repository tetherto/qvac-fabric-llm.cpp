#include "ggml-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using count_fn = uint32_t (*)(ggml_backend_t);
constexpr int width = 256, depth = 40, narrow = 96, wide = 192;
constexpr int capacity = depth + 2;

// 40 * 256 * tokens * 511 FLOPs: 502,333,440 or 1,004,666,880. The wide case only just
// clears 1 GFLOP to keep software Vulkan cheap. Both chains use the same graph node array.
bool run_shape(ggml_backend_t vk, ggml_backend_sched_t sched, ggml_cgraph * graph,
               count_fn count, int tokens, int repetitions) {
    if (sched) {
        ggml_backend_sched_reset(sched);
    }
    ggml_graph_clear(graph);
    ggml_context_ptr ctx(ggml_init({capacity * ggml_tensor_overhead(), nullptr, true}));
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, width);
    auto * x = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, width, tokens);
    ggml_set_input(w);
    ggml_set_input(x);
    auto * y = x;
    for (int i = 0; i < depth; ++i) {
        y = ggml_mul_mat(ctx.get(), w, y);
    }
    ggml_set_output(y);
    ggml_build_forward_expand(graph, y);

    ggml_backend_buffer_ptr buffer;
    if (sched) {
        ggml_backend_sched_set_tensor_backend(sched, w, vk);
        ggml_backend_sched_set_tensor_backend(sched, x, vk);
        ggml_backend_sched_set_tensor_backend(sched, y, vk);
        if (!ggml_backend_sched_alloc_graph(sched, graph) || ggml_backend_sched_get_n_splits(sched) != 1 ||
                ggml_backend_sched_get_tensor_backend(sched, y) != vk) {
            std::fprintf(stderr, "expected one Vulkan split for %d tokens\n", tokens);
            return false;
        }
    } else {
        buffer.reset(ggml_backend_alloc_ctx_tensors(ctx.get(), vk));
        if (!buffer) {
            std::fprintf(stderr, "Vulkan allocation failed for %d tokens\n", tokens);
            return false;
        }
    }

    // Each matmul rotates its input one position left. Integers <= 251 stay exact even with F16 accumulation.
    std::vector<float> weights(width * width, 0.0f);
    for (int c = 0; c < width; ++c) {
        weights[c * width + (c + 1) % width] = 1.0f;
    }
    ggml_backend_tensor_set(w, weights.data(), 0, ggml_nbytes(w));
    std::vector<float> expected(width * tokens), actual(width * tokens);
    bool ok = true;
    for (int rep = 0; rep < repetitions; ++rep) {
        for (int i = 0; i < width * tokens; ++i) {
            expected[i] = float(1 + (i + rep) % 251);
        }
        ggml_backend_tensor_set(x, expected.data(), 0, ggml_nbytes(x));
        const auto status = sched ? ggml_backend_sched_graph_compute(sched, graph) : ggml_backend_graph_compute(vk, graph);
        if (status != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "compute failed for %d tokens\n", tokens);
            return false;
        }

        // With first/max node limits 16/100, the narrow chain splits after nodes 17, 34 (almost ready), 40.
        // On the wide chain, the 100/200/400/800 MFLOP ramp adds boundaries after 3, 10 and 25 instead of 17.
        const uint32_t want = tokens == wide ? 5 : 3;
        const uint32_t got = count(vk);
        std::printf("%s tokens=%d run=%d: %" PRIu32 " submits (expected %" PRIu32 ")\n",
                    sched ? "scheduled" : "direct", tokens, rep + 1, got, want);
        ok = (got == want) && ok;
        ggml_backend_tensor_get(y, actual.data(), 0, ggml_nbytes(y));
        for (int t = 0; t < tokens; ++t) {
            auto row = expected.begin() + t * width;
            std::rotate(row, row + depth, row + width);
        }
        if (std::memcmp(expected.data(), actual.data(), ggml_nbytes(y)) != 0) {
            std::fprintf(stderr, "%s tokens=%d run=%d: output bytes differ\n", sched ? "scheduled" : "direct", tokens, rep + 1);
            return false;
        }
    }
    return ok;
}

bool check(ggml_backend_t vk, ggml_backend_sched_t sched, count_fn count) {
    ggml_context_ptr ctx(ggml_init({ggml_graph_overhead_custom(capacity, false), nullptr, true}));
    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    // Replanning changes shapes without changing the split address, node array or node count.
    // The second wide compute reuses the allocation and plan without another optimize call.
    bool ok = run_shape(vk, sched, graph, count, narrow, 1);
    ok = run_shape(vk, sched, graph, count, wide, 2) && ok;
    return run_shape(vk, sched, graph, count, narrow, 1) && ok;
}

} // namespace

int main() {
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("Vulkan0");
    if (!dev) {
        std::puts("no Vulkan0, skipped");
        return 77;
    }
    ggml_backend_ptr vk(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    auto * reg = ggml_backend_dev_backend_reg(dev);
    auto count = reinterpret_cast<count_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_last_submit_count"));
    if (!vk || !cpu || !count) {
        std::fprintf(stderr, "Vulkan0, CPU and the Vulkan test submit counter are required\n");
        return 1;
    }
    const bool direct = check(vk.get(), nullptr, count);
    ggml_backend_t backends[] = {vk.get(), cpu.get()};
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, capacity, false, false));
    return check(vk.get(), sched.get(), count) && direct ? 0 : 1;
}
