#include "ggml-cpp.h"

#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr int n_values = 256;
constexpr float scale = 2.0f;
constexpr int runs = 3;

// Two backends on one device, like a drafter that reads its target's tensors: the destination's graph runs right
// after an async copy from the source backend, which leaves the destination's compute context open.
struct copy_case {
    ggml_backend_t src_backend;
    ggml_backend_t dst_backend;
    ggml_tensor * src;
    ggml_tensor * dst;
    ggml_tensor * out;
    ggml_cgraph * graph;
};

std::vector<float> ramp(int run) {
    std::vector<float> values(n_values);
    for (int i = 0; i < n_values; ++i) {
        values[i] = float(1 + (i + run) % 251);
    }
    return values;
}

std::vector<float> scaled(std::vector<float> values) {
    for (float & v : values) {
        v *= scale;
    }
    return values;
}

bool run_once(const copy_case & c, int run) {
    const auto input = ramp(run);
    ggml_backend_tensor_set(c.src, input.data(), 0, ggml_nbytes(c.src));
    ggml_backend_tensor_copy_async(c.src_backend, c.dst_backend, c.src, c.dst);
    if (ggml_backend_graph_compute(c.dst_backend, c.graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "run %d: compute failed\n", run);
        return false;
    }
    std::vector<float> got(n_values);
    ggml_backend_tensor_get(c.out, got.data(), 0, ggml_nbytes(c.out));
    const bool ok = std::memcmp(scaled(input).data(), got.data(), ggml_nbytes(c.out)) == 0;
    std::printf("run %d: %s\n", run, ok ? "ok" : "output bytes differ");
    return ok;
}

bool run_all(const copy_case & c) {
    bool ok = true;
    for (int run = 0; run < runs; ++run) {
        ok = run_once(c, run) && ok;
    }
    return ok;
}

bool check(ggml_backend_t src_backend, ggml_backend_t dst_backend) {
    ggml_context_ptr src_ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    ggml_context_ptr dst_ctx(ggml_init({2 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    copy_case c{src_backend, dst_backend, nullptr, nullptr, nullptr, nullptr};
    c.src = ggml_new_tensor_1d(src_ctx.get(), GGML_TYPE_F32, n_values);
    c.dst = ggml_new_tensor_1d(dst_ctx.get(), GGML_TYPE_F32, n_values);
    c.out = ggml_scale(dst_ctx.get(), c.dst, scale);
    c.graph = ggml_new_graph(dst_ctx.get());
    ggml_build_forward_expand(c.graph, c.out);
    ggml_backend_buffer_ptr src_buffer(ggml_backend_alloc_ctx_tensors(src_ctx.get(), src_backend));
    ggml_backend_buffer_ptr dst_buffer(ggml_backend_alloc_ctx_tensors(dst_ctx.get(), dst_backend));
    if (!src_buffer || !dst_buffer) {
        std::fprintf(stderr, "Vulkan allocation failed\n");
        return false;
    }
    return run_all(c);
}

} // namespace

int main() {
    ggml_backend_load_all();
    auto * dev = ggml_backend_dev_by_name("Vulkan0");
    if (!dev) {
        std::puts("no Vulkan0, skipped");
        return 77;
    }
    ggml_backend_ptr src_backend(ggml_backend_dev_init(dev, nullptr));
    ggml_backend_ptr dst_backend(ggml_backend_dev_init(dev, nullptr));
    if (!src_backend || !dst_backend) {
        std::fprintf(stderr, "two Vulkan0 backends are required\n");
        return 1;
    }
    return check(src_backend.get(), dst_backend.get()) ? 0 : 1;
}
