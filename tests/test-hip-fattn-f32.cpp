#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "../ggml/src/ggml-cuda/fattn-tile-precision.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>
#include <cstring>
#include <iterator>
#include <vector>

namespace {
constexpr int64_t head_size = 128;
constexpr size_t context_bytes = 2 * 1024 * 1024;
constexpr int skip = 77;
constexpr double tolerance = 2e-5;

bool check_dispatch() {
    ggml_tensor q = {}, k = {}, other = {}, out = {};
    q.ne[1] = 33;
    q.ne[2] = k.ne[2] = 2;
    out.op = GGML_OP_FLASH_ATTN_EXT;
    out.src[0] = &q;
    out.src[1] = &k;
    if (!ggml_prec_set_acc(&out, GGML_PREC_F32)) { return false; }
    const auto selected = [&](bool device = true) {
        return ggml_cuda_fattn_tile_use_f32_pv<128, 128, 1, false>(device, &out);
    };
    if (!selected() || selected(false) ||
        ggml_cuda_fattn_tile_use_f32_pv<64, 64, 1, false>(true, &out) ||
        ggml_cuda_fattn_tile_use_f32_pv<128, 64, 1, false>(true, &out) ||
        ggml_cuda_fattn_tile_use_f32_pv<128, 128, 2, false>(true, &out) ||
        ggml_cuda_fattn_tile_use_f32_pv<128, 128, 1, true>(true, &out) ||
        ggml_cuda_fattn_tile_use_f32_pv<128, 128, 1, false, true>(true, &out)) {
        return false;
    }
    q.ne[1] = 32;
    if (selected()) { return false; }
    q.ne[1] = 33;
    if (!ggml_prec_set_acc(&out, GGML_PREC_UNDEFINED)) { return false; }
    if (selected()) { return false; }
    if (!ggml_prec_set_acc(&out, GGML_PREC_F32)) { return false; }
    out.src[3] = &other;
    if (selected()) { return false; }
    out.src[3] = nullptr;
    out.src[4] = &other;
    if (selected()) { return false; }
    out.src[4] = nullptr;
    k.ne[2] = 1;
    return !selected();
}

struct test_shape {
    int64_t queries;
    int64_t keys;
    int64_t heads;
    int64_t batches;
    float amplitude;
    ggml_prec precision;
    bool weighted = false;
};

float value_at(int64_t channel, int64_t token, int64_t head, int64_t batch, float amplitude) {
    const float sign = channel % 2 == 0 ? 1.0f : -1.0f;
    return sign * amplitude + float(token % 4) * 0.25f + float(head + batch) * 0.5f;
}

std::vector<float> make_values(const test_shape & shape) {
    std::vector<float> values(head_size * shape.keys * shape.heads * shape.batches);
    for (size_t i = 0; i < values.size(); ++i) {
        const int64_t channel = i % head_size;
        const int64_t token = (i / head_size) % shape.keys;
        const int64_t head = (i / (head_size * shape.keys)) % shape.heads;
        const int64_t batch = i / (head_size * shape.keys * shape.heads);
        values[i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(value_at(channel, token, head, batch, shape.amplitude)));
    }
    return values;
}

float key_logit(const test_shape & shape, int64_t token) {
    constexpr int segments = 4;
    return shape.weighted ? float(token / (shape.keys / segments)) * 0.5f : 0.0f;
}

void fill_queries(ggml_tensor * q) {
    std::vector<float> values(ggml_nelements(q), 0.0f);
    for (size_t i = 0; i < values.size(); i += head_size) {
        values[i] = 1.0f;
    }
    ggml_backend_tensor_set(q, values.data(), 0, values.size() * sizeof(float));
}

void fill_keys(ggml_tensor * k, const test_shape & shape) {
    std::vector<float> values(ggml_nelements(k), 0.0f);
    for (size_t i = 0; i < values.size(); i += head_size) {
        values[i] = key_logit(shape, (i / head_size) % shape.keys);
    }
    ggml_backend_tensor_set(k, values.data(), 0, values.size() * sizeof(float));
}

double reference_denominator(const test_shape & shape) {
    double denominator = 0.0;
    for (int64_t token = 0; token < shape.keys; ++token) {
        denominator += std::exp(double(key_logit(shape, token)));
    }
    return denominator;
}

void normalize_means(std::vector<double> & means, double denominator) {
    for (double & mean : means) {
        mean /= denominator;
    }
}

std::vector<double> reference_means(const test_shape & shape, const std::vector<float> & values) {
    std::vector<double> means(head_size * shape.heads * shape.batches, 0.0);
    for (size_t i = 0; i < values.size(); ++i) {
        const size_t channel = i % head_size;
        const size_t plane = i / (head_size * shape.keys);
        const size_t token = (i / head_size) % shape.keys;
        means[plane * head_size + channel] += double(values[i]) * std::exp(double(key_logit(shape, token)));
    }
    normalize_means(means, reference_denominator(shape));
    return means;
}

bool compare_output(const test_shape & shape, ggml_tensor * output, const std::vector<double> & means, bool is_gpu) {
    constexpr double weighted_tolerance = 1e-3;
    constexpr double gpu_tolerance = 5e-4;
    const double limit = shape.weighted ? weighted_tolerance : (is_gpu ? gpu_tolerance : tolerance);
    std::vector<float> actual(ggml_nelements(output));
    ggml_backend_tensor_get(output, actual.data(), 0, actual.size() * sizeof(float));
    for (size_t i = 0; i < actual.size(); ++i) {
        const size_t channel = i % head_size;
        const size_t head = (i / head_size) % shape.heads;
        const size_t batch = i / (head_size * shape.heads * shape.queries);
        const double expected = means[(batch * shape.heads + head) * head_size + channel];
        if (!std::isfinite(actual[i]) || std::abs(actual[i] - expected) > limit * (1.0 + std::abs(expected))) {
            std::fprintf(stderr, "output[%zu]: expected %.9g, got %.9g\n", i, expected, actual[i]);
            return false;
        }
    }
    return true;
}

bool run_graph(ggml_backend_t backend, ggml_context * ctx, const test_shape & shape) {
    auto * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, shape.queries, shape.heads, shape.batches);
    auto * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, shape.keys, shape.heads, shape.batches);
    auto * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, head_size, shape.keys, shape.heads, shape.batches);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, nullptr, 1.0f, 0.0f, 0.0f);
    if (!ggml_prec_set_acc(out, shape.precision)) { return false; }
    if (!ggml_backend_supports_op(backend, out)) {
        std::fprintf(stderr, "Selected backend does not support the test operation\n");
        return false;
    }
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) { return false; }
    ggml_backend_buffer_clear(buffer, 0);
    fill_queries(q);
    fill_keys(k, shape);
    const auto values = make_values(shape);
    ggml_backend_tensor_set(v, values.data(), 0, values.size() * sizeof(float));
    const bool computed = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    const auto device_type = ggml_backend_dev_type(ggml_backend_get_device(backend));
    const bool is_gpu = device_type == GGML_BACKEND_DEVICE_TYPE_GPU || device_type == GGML_BACKEND_DEVICE_TYPE_IGPU;
    const bool passed = computed && compare_output(shape, out, reference_means(shape, values), is_gpu);
    ggml_backend_buffer_free(buffer);
    return passed;
}

bool run_case(ggml_backend_t backend, const test_shape & shape) {
    ggml_context * ctx = ggml_init({context_bytes, nullptr, true});
    if (!ctx) { return false; }
    const bool passed = run_graph(backend, ctx, shape);
    ggml_free(ctx);
    std::printf("%s: queries=%lld keys=%lld heads=%lld batches=%lld amplitude=%g precision=%d weighted=%d: %s\n",
                ggml_backend_name(backend), (long long) shape.queries, (long long) shape.keys,
                (long long) shape.heads, (long long) shape.batches, shape.amplitude, shape.precision, shape.weighted,
                passed ? "PASS" : "FAIL");
    return passed;
}

bool run_cases(ggml_backend_t backend) {
    const test_shape cases[] = {
        {33, 4096, 1, 1, 256.0f, GGML_PREC_F32},
        {65, 8192, 2, 2, 256.0f, GGML_PREC_F32},
        {33, 4096, 2, 1, 0.0f, GGML_PREC_F32},
        {65, 4096, 2, 1, 0.0f, GGML_PREC_F32, true},
        {32, 256,  1, 1, 0.0f, GGML_PREC_F32},
        {33, 256,  1, 1, 0.0f, GGML_PREC_UNDEFINED},
    };
    bool passed = true;
    for (const auto & shape : cases) {
        passed = run_case(backend, shape) && passed;
    }
    return passed;
}

// The keys in [begin, begin + count).
std::vector<int> key_span(int begin, int count) {
    std::vector<int> cols(count);
    for (int i = 0; i < count; ++i) {
        cols[i] = begin + i;
    }
    return cols;
}

std::vector<int> join_keys(std::vector<int> head, const std::vector<int> & tail) {
    head.insert(head.end(), tail.begin(), tail.end());
    return head;
}

// Head one attends to live_cols; the first half of them carry large values, which make F16 partial sums round.
void fill_live_keys(const std::vector<int> & live_cols, int keys, std::vector<ggml_fp16_t> & values, std::vector<ggml_fp16_t> & masks) {
    for (size_t i = 0; i < live_cols.size(); ++i) {
        masks[keys + live_cols[i]] = ggml_fp32_to_fp16(0.0f);
        if (i < live_cols.size() / 2) {
            std::fill_n(values.begin() + (size_t) head_size * live_cols[i], head_size, ggml_fp32_to_fp16(16.0f));
        }
    }
}

// Head zero is completely masked, head one attends to live_cols. Both heads carry a sink of the given value.
bool run_masked_decode(ggml_backend_t backend, const std::vector<int> & live_cols, int keys, std::array<float, 2 * head_size> & result,
                       float sink = 0.0f) {
    ggml_context * ctx = ggml_init({context_bytes, nullptr, true});
    if (!ctx) { return false; }
    auto * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, head_size, 1, 2);
    auto * k = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, head_size, keys);
    auto * v = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, head_size, keys);
    auto * mask = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, keys, 1, 2);
    auto * sinks = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 2);
    auto * out = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f, 0.0f, 0.0f);
    ggml_flash_attn_ext_add_sinks(out, sinks);
    auto * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, out);
    auto * buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        ggml_free(ctx);
        return false;
    }
    ggml_backend_buffer_clear(buffer, 0);

    std::vector<ggml_fp16_t> values((size_t) head_size * keys, ggml_fp32_to_fp16(0.25f));
    std::vector<ggml_fp16_t> masks(2 * (size_t) keys, ggml_fp32_to_fp16(-INFINITY));
    fill_live_keys(live_cols, keys, values, masks);
    const float sink_values[2] = { sink, sink };
    ggml_backend_tensor_set(v, values.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(mask, masks.data(), 0, ggml_nbytes(mask));
    ggml_backend_tensor_set(sinks, sink_values, 0, sizeof(sink_values));
    const bool ok = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    if (ok) {
        ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return ok;
}

struct masked_layout {
    std::vector<int> live_cols;
    int              keys;
};

// Two layouts of the same live keys must decode to the same bytes.
bool same_masked_decode(ggml_backend_t backend, const masked_layout & a, const masked_layout & b) {
    std::array<float, 2 * head_size> ra, rb;
    const bool live = !a.live_cols.empty();
    if (!run_masked_decode(backend, a.live_cols, a.keys, ra) || !run_masked_decode(backend, b.live_cols, b.keys, rb) ||
        ra != rb || ra[0] != 0.0f || !(live ? ra[head_size] > 0.0f : ra[head_size] == 0.0f)) {
        std::fprintf(stderr, "CPU decode differs with %zu live keys in %d and %d columns\n", a.live_cols.size(), a.keys, b.keys);
        return false;
    }
    return true;
}

bool same_decodes_across_padding(ggml_backend_t backend) {
    const auto raw_300 = key_span(0, 300);
    const auto raw_600 = key_span(0, 600);
    // Trailing padding: cross the split threshold, change the partition, mask every key.
    // Masked holes between two key ranges, as in a window cache joined to compressed keys: under and over the threshold.
    const std::pair<masked_layout, masked_layout> cases[] = {
        { { key_span(0, 384), 384 },   { key_span(0, 384), 512 } },
        { { key_span(0, 1536), 1536 }, { key_span(0, 1536), 2048 } },
        { { {}, 1 },                   { {}, 512 } },
        { { join_keys(raw_300, key_span(384, 3)), 512 },  { join_keys(raw_300, key_span(768, 3)), 1024 } },
        { { join_keys(raw_600, key_span(768, 3)), 1024 }, { join_keys(raw_600, key_span(1024, 3)), 1536 } },
    };
    for (const auto & [a, b] : cases) {
        if (!same_masked_decode(backend, a, b)) {
            return false;
        }
    }
    return true;
}

// one thread, 2 threads and an odd count whose mask slices are not block aligned
constexpr int padding_thread_counts[] = { 1, 2, 5 };

constexpr int   sink_thread_counts[] = { 1, 4, 16 };
constexpr float sink_value           = 1.0f;

// Enough live keys to split, with the masked gap before them that a unified cache leaves when its first cells belong
// to another sequence. The sink must count once, as with the same keys at column 0.
bool same_decode_with_leading_gap(ggml_backend_t backend) {
    std::array<float, 2 * head_size> ra, rb;
    if (!run_masked_decode(backend, key_span(0, 600), 1024, ra, sink_value) ||
        !run_masked_decode(backend, key_span(64, 600), 1024, rb, sink_value)) {
        return false;
    }
    float max_diff = 0.0f;
    for (size_t i = 0; i < ra.size(); ++i) {
        max_diff = std::max(max_diff, std::fabs(ra[i] - rb[i]));
    }
    std::printf("sink %.1f, 600 live keys at column 0 vs column 64: max diff %g\n", sink_value, max_diff);
    return ra == rb;
}

bool run_on_thread_counts(ggml_backend_t backend, ggml_backend_set_n_threads_t set_threads, const int * counts, size_t n,
                          bool (*check)(ggml_backend_t)) {
    bool ok = true;
    for (size_t i = 0; i < n; ++i) {
        set_threads(backend, counts[i]);
        if (!check(backend)) {
            std::fprintf(stderr, "with %d threads\n", counts[i]);
            ok = false;
        }
    }
    return ok;
}

bool test_cpu_decode_padding(ggml_backend_t backend) {
    auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    auto set_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    if (!set_threads) { return false; }
    const bool padding = run_on_thread_counts(backend, set_threads, padding_thread_counts, std::size(padding_thread_counts),
                                              same_decodes_across_padding);
    const bool sinks   = run_on_thread_counts(backend, set_threads, sink_thread_counts, std::size(sink_thread_counts),
                                              same_decode_with_leading_gap);
    return padding && sinks;
}
}

int main(int argc, char ** argv) {
    if (!check_dispatch()) {
        std::fprintf(stderr, "FP32 tile dispatch guards failed\n");
        return 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "dispatch") == 0) { return 0; }
    ggml_backend_load_all();
    const bool cpu_padding = argc == 2 && std::strcmp(argv[1], "cpu-padding") == 0;
    const char * name = argc == 2 && !cpu_padding ? argv[1] : "CPU";
    auto * device = ggml_backend_dev_by_name(name);
    if (!device) {
        std::printf("SKIP: backend %s unavailable\n", name);
        return skip;
    }
    auto * backend = ggml_backend_dev_init(device, nullptr);
    if (!backend) { return 1; }
    const bool passed = cpu_padding ? test_cpu_decode_padding(backend) : run_cases(backend);
    ggml_backend_free(backend);
    return passed ? 0 : 1;
}
