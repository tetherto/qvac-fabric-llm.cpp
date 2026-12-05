#include "ggml-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
#include <vector>

using counter_fn = uint64_t (*)(ggml_backend_t);

// The DFlash head: 200058 vocabulary rows kept from a Q8_0 projection padded to 201024 rows.
static constexpr int64_t head_width = 2304, padded_rows = 201024, kept_rows = 200058;

static void fill_random(float * data, size_t count, std::mt19937 & rng) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    std::generate_n(data, count, [&] { return uniform(rng); });
}

static void upload_weights(ggml_tensor * w) {
    // Quantize in chunks so we never need a full F32 copy of the head.
    const int64_t chunk = std::min<int64_t>(1024, w->ne[1]);
    std::vector<float> values(chunk * w->ne[0]);
    std::vector<uint8_t> quantized(chunk * w->nb[1]);
    std::mt19937 rng(7351);
    for (int64_t first = 0; first < w->ne[1]; first += chunk) {
        const int64_t rows = std::min(chunk, w->ne[1] - first);
        fill_random(values.data(), rows * w->ne[0], rng);
        const size_t bytes = ggml_quantize_chunk(w->type, values.data(), quantized.data(), 0, rows, w->ne[0], nullptr);
        GGML_ASSERT(bytes == rows * w->nb[1]);
        ggml_backend_tensor_set(w, quantized.data(), first * w->nb[1], bytes);
    }
}

static bool run_case(ggml_backend_t backend, ggml_tensor * w, int rows, int n, counter_fn count, bool candidate) {
    constexpr size_t capacity = 8;
    ggml_context_ptr ctx(ggml_init({capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false), nullptr, true}));
    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    auto * b     = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, w->ne[0], n);
    auto * mm    = ggml_mul_mat(ctx.get(), w, b);
    auto * view  = ggml_view_2d(ctx.get(), mm, rows, n, mm->nb[1], 0);
    auto * out   = ggml_cont(ctx.get(), view);
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buf) {
        std::fprintf(stderr, "n=%d: graph allocation failed\n", n);
        return false;
    }

    std::mt19937 rng(n);
    std::vector<float> input(ggml_nelements(b));
    fill_random(input.data(), input.size(), rng);
    ggml_backend_tensor_set(b, input.data(), 0, ggml_nbytes(b));
    // Unwritten outputs must not compare equal between arms.
    ggml_backend_tensor_memset(out, candidate ? 0xff : 0x7f, 0, ggml_nbytes(out));
    const uint64_t before = count(backend);
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "n=%d: graph compute failed\n", n);
        return false;
    }
    const uint64_t after = count(backend);
    if (candidate ? after <= before : after != 0) {
        std::fprintf(stderr, "n=%d %s: unexpected row-trim count %" PRIu64 " -> %" PRIu64 "\n",
                     n, candidate ? "ON" : "OFF", before, after);
        return false;
    }

    std::vector<float> logits(rows * n);
    ggml_backend_tensor_get(out, logits.data(), 0, ggml_nbytes(out));
    std::ofstream file(std::to_string(n) + ".f32", std::ios::binary);
    file.write(reinterpret_cast<const char *>(logits.data()), logits.size() * sizeof(float));
    file.close();
    if (!file) {
        std::fprintf(stderr, "n=%d: failed to write logits\n", n);
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    const std::string arm = argc == 2 ? argv[1] : "";
    if (arm != "reference" && arm != "candidate") {
        std::fprintf(stderr, "Usage: %s {reference|candidate} (run via CTest)\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_ptr backend(ggml_backend_init_by_name("Vulkan0", nullptr));
    if (!backend) {
        std::fprintf(stderr, "Vulkan0 unavailable\n");
        return 1;
    }
    auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
    const auto count = reinterpret_cast<counter_fn>(ggml_backend_reg_get_proc_address(
                reg, "ggml_backend_vk_mul_mat_row_trim_fusion_count"));
    if (!count) {
        std::fprintf(stderr, "Vulkan row-trim fusion counter unavailable\n");
        return 1;
    }

    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto * w = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, head_width, padded_rows);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend.get()));
    if (!buf) {
        std::fprintf(stderr, "weight allocation failed\n");
        return 1;
    }
    ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    upload_weights(w);
    for (int n : {33, 48, 56, 64}) {
        if (!run_case(backend.get(), w, kept_rows, n, count, arm == "candidate")) {
            return 1;
        }
    }
    return 0;
}
