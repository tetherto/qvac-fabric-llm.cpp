#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <vector>

#ifdef _WIN32
#include <process.h>
#else
#include <unistd.h>
#endif

namespace {
constexpr int heads = 56, dim = 128;
constexpr float kv_scale = 1.0f / 128.0f;
const float scale = (1.0f / std::sqrt(float(dim))) / kv_scale;
int flash_activations = 0;
bool fused_key = false;
bool fused_value = false;
bool fused_output = false;
bool long_tile_checked = false;
bool long_tile_fits = false;
bool wide_tile_selected = false;
int graph_captures = 0;
int scratch_releases = 0;

void log_message(ggml_log_level, const char * message, void *) {
    if (std::strstr(message, "Spark FlashAttention active:")) {
        ++flash_activations;
    }
    if (const char * tile = std::strstr(message, "H3 Spark FlashAttention long tile shared memory:")) {
        size_t available = 0, required = 0;
        long_tile_checked = std::sscanf(tile,
            "H3 Spark FlashAttention long tile shared memory: available=%zu required=%zu", &available, &required) == 2;
        long_tile_fits = available >= required;
    }
    wide_tile_selected |= std::strstr(message, "H3 Spark FlashAttention using 256x64") != nullptr;
    graph_captures += std::strstr(message, "CUDA graph warmup complete") != nullptr;
    scratch_releases += std::strstr(message, "H3 Spark FlashAttention released ") != nullptr;
    fused_key |= std::strstr(message, "H3 Spark fused K scale and cast preparation") != nullptr;
    fused_value |= std::strstr(message, "H3 Spark fused V scale, permutation, and cast preparation") != nullptr;
    fused_output |= std::strstr(message, "H3 Spark fused FlashAttention output conversion and scale") != nullptr;
    std::fputs(message, stderr);
}

// Alternating channel values exercise every dimension. Their repeated structure
// permits an independent FP64 dot product at the full sequence lengths.
float q0(int t, int h) {
    return float((t + h * 5) % 13 - 6) / 8.0f + float((t * 13 + h) % 7 - 3) / 8192.0f;
}
float q1(int t, int h) {
    return float((t * 3 + h) % 11 - 5) / 8.0f + float((t + h * 7) % 5 - 2) / 16384.0f;
}
float k0(int t, int h) { return float((t + h * 2) % 17 - 8) / 8.0f; }
float k1(int t, int h) { return float((t * 5 + h) % 19 - 9) / 8.0f; }
float value(int t, int h, int d) { return float((t * 3 + h * 5 + d) % 23 - 11 + 2 * ((t + h * 2) % 17 - 8)) / 128.0f; }

bool run(ggml_backend_t backend, int tokens, bool masked, bool optimized, bool repeat_input = false) {
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ggml_tensor_overhead() * 32 + ggml_graph_overhead_custom(32, false), nullptr, true}), ggml_free);
    if (!ctx) {
        return false;
    }
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, tokens, heads);
    auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, dim, tokens, heads);
    auto * packed = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, dim, heads, tokens);
    auto * v = ggml_permute(ctx.get(), packed, 0, 2, 1, 3);
    auto * mask = masked ? ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F16, tokens, tokens) : nullptr;
    auto * dst = ggml_flash_attn_ext(ctx.get(), q, k, v, mask, scale, 0, 0);
    ggml_prec_set_acc(dst, GGML_PREC_F32);
    auto * graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(graph, dst);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!buffer) {
        return false;
    }
    const size_t count = size_t(dim) * tokens * heads;
    std::vector<float> qs(count), output(count);
    std::vector<ggml_fp16_t> ks(count), vs(count);
    for (int t = 0; t < tokens; ++t) {
        for (int h = 0; h < heads; ++h) {
            const size_t key = size_t(dim) * (t + h * tokens);
            const auto even = ggml_fp32_to_fp16(k0(t, h) * kv_scale);
            const auto odd = ggml_fp32_to_fp16(k1(t, h) * kv_scale);
            for (int d = 0; d < dim; ++d) {
                ks[key + d] = (d % 2) ? odd : even;
                vs[d + dim * (h + heads * t)] = ggml_fp32_to_fp16(value(t, h, d) * kv_scale);
            }
        }
    }
    ggml_backend_tensor_set(k, ks.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(packed, vs.data(), 0, ggml_nbytes(packed));
    ks.clear(); ks.shrink_to_fit();
    vs.clear(); vs.shrink_to_fit();
    if (mask) {
        std::vector<ggml_fp16_t> m(size_t(tokens) * tokens, ggml_fp32_to_fp16(-std::numeric_limits<float>::infinity()));
        for (int t = 0; t < tokens; ++t) {
            for (int i = 0; i < 8; ++i) {
                m[t * tokens + i] = ggml_fp32_to_fp16(0.0f);
            }
        }
        ggml_backend_tensor_set(mask, m.data(), 0, ggml_nbytes(mask));
    }
    constexpr int phases[] = {0, 3, 7, 0};
    std::vector<float> initial_output;
    for (int pass = 0; pass < (repeat_input ? 4 : 3); ++pass) {
        const int phase = phases[pass];
        for (int h = 0; h < heads; ++h) {
            for (int t = 0; t < tokens; ++t) {
                const size_t query = size_t(dim) * (t + h * tokens);
                const float even = q0(t + phase, h), odd = q1(t + phase, h);
                for (int d = 0; d < dim; d += 2) {
                    qs[query + d] = even;
                    qs[query + d + 1] = odd;
                }
            }
        }
        ggml_backend_tensor_set(q, qs.data(), 0, ggml_nbytes(q));
        const auto started = std::chrono::steady_clock::now();
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        const double compute_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        ggml_backend_tensor_get(dst, output.data(), 0, ggml_nbytes(dst));
        if (repeat_input && pass == 0) {
            initial_output = output;
        }
        if (repeat_input && pass == 3 && std::memcmp(initial_output.data(), output.data(), ggml_nbytes(dst)) != 0) {
            std::fprintf(stderr, "Spark attention output changed on identical input\n");
            return false;
        }
        for (float x : output) {
            if (!std::isfinite(x)) {
                return false;
            }
        }
        double max_abs = 0.0, sum_error = 0.0, sum_expected = 0.0;
        for (int t : {0, tokens / 2, tokens - 1}) {
            for (int h : {0, heads / 2, heads - 1}) {
                for (int d : {0, 7, dim - 1}) {
                    double sum = 0.0, total = 0.0;
                    for (int i = 0; i < (masked ? 8 : tokens); ++i) {
                        const double dot = (dim / 2) * double(kv_scale) *
                            (double(q0(t + phase, h)) * k0(i, h) + double(q1(t + phase, h)) * k1(i, h));
                        const double weight = std::exp(double(scale) * dot);
                        sum += weight * value(i, h, d);
                        total += weight;
                    }
                    const double actual = output[d + dim * (h + heads * t)] / kv_scale;
                    const double expected = sum / total;
                    const double error = actual - expected;
                    max_abs = std::max(max_abs, std::abs(error));
                    sum_error += error * error;
                    sum_expected += expected * expected;
                }
            }
        }
        const double rel_l2 = std::sqrt(sum_error / sum_expected);
        std::printf("tokens=%d masked=%d phase=%d scale=%.8g max_abs=%.8g rel_l2=%.8g compute_ms=%.3f\n",
                    tokens, int(masked), phase, scale, max_abs, rel_l2, compute_ms);
        // On this fixture, pristine Spark attention reached 1.0834e-3 / 4.8522e-3 at long
        // sequences. Preserve its measured range. Check the opted-in kernel and short
        // native cases against the tighter post-scale FP64 reference throughout.
        const bool long_native = !optimized && tokens > 256;
        const double abs_limit = long_native ? 1.2e-3 : 1e-4;
        const double rel_limit = long_native ? 5.5e-3 : 1e-3;
        if (!(max_abs <= abs_limit && rel_l2 <= rel_limit)) {
            return false;
        }
    }
    return true;
}

// Compare the three default fusions with explicitly prepared K/V and a separate output scale.
bool run_fused_layout(ggml_backend_t backend) {
    constexpr int tokens = 384;
    constexpr size_t count = size_t(dim) * tokens * heads;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({ggml_tensor_overhead() * 32 + 2 * ggml_graph_overhead_custom(32, false), nullptr, true}), ggml_free);
    if (!ctx) {
        return false;
    }
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, tokens, heads);
    auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, tokens, heads);
    auto * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, heads, tokens);
    auto * k_reference = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, dim, tokens, heads);
    auto * v_reference = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, dim, tokens, heads);
    auto * k_f16 = ggml_cast(ctx.get(), ggml_scale(ctx.get(), k, kv_scale), GGML_TYPE_F16);
    auto * v_layout = ggml_rope_flux(ctx.get(), ggml_scale(ctx.get(), v, kv_scale), nullptr);
    auto * v_f16 = ggml_cast(ctx.get(), v_layout, GGML_TYPE_F16);
    auto * reference = ggml_flash_attn_ext(ctx.get(), q, k_reference, v_reference, nullptr, scale, 0, 0);
    auto * attention = ggml_flash_attn_ext(ctx.get(), q, k_f16, v_f16, nullptr, scale, 0, 0);
    ggml_prec_set_acc(reference, GGML_PREC_F32);
    ggml_prec_set_acc(attention, GGML_PREC_F32);
    auto * output = ggml_scale(ctx.get(), attention, 1.0f / kv_scale);
    auto * reference_graph = ggml_new_graph_custom(ctx.get(), 32, false);
    auto * fused_graph = ggml_new_graph_custom(ctx.get(), 32, false);
    ggml_build_forward_expand(reference_graph, reference);
    ggml_build_forward_expand(fused_graph, output);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!buffer) {
        return false;
    }

    std::vector<float> qs(count), ks(count), vs(count);
    std::vector<ggml_fp16_t> k_half(count), v_half(count);
    for (int h = 0; h < heads; ++h) {
        for (int t = 0; t < tokens; ++t) {
            for (int d = 0; d < dim; ++d) {
                const size_t i = d + size_t(dim) * (t + tokens * h);
                const size_t packed = d + size_t(dim) * (h + heads * t);
                qs[i] = d % 2 ? q1(t, h) : q0(t, h);
                ks[i] = (d % 2 ? k1(t, h) : k0(t, h)) + float((d + t) % 5 - 2) / 4096.0f;
                vs[packed] = value(t, h, d) / kv_scale + float((d + h) % 7 - 3) / 1024.0f;
                k_half[i] = ggml_fp32_to_fp16(ks[i] * kv_scale);
                v_half[i] = ggml_fp32_to_fp16(vs[packed] * kv_scale);
            }
        }
    }
    ggml_backend_tensor_set(q, qs.data(), 0, ggml_nbytes(q));
    ggml_backend_tensor_set(k, ks.data(), 0, ggml_nbytes(k));
    ggml_backend_tensor_set(v, vs.data(), 0, ggml_nbytes(v));
    ggml_backend_tensor_set(k_reference, k_half.data(), 0, ggml_nbytes(k_reference));
    ggml_backend_tensor_set(v_reference, v_half.data(), 0, ggml_nbytes(v_reference));
    if (ggml_backend_graph_compute(backend, reference_graph) != GGML_STATUS_SUCCESS ||
        ggml_backend_graph_compute(backend, fused_graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    ggml_backend_tensor_get(reference, qs.data(), 0, ggml_nbytes(reference));
    ggml_backend_tensor_get(output, ks.data(), 0, ggml_nbytes(output));
    for (float & expected : qs) {
        expected = std::fma(expected, 1.0f / kv_scale, 0.0f);
    }
    if (!fused_key || !fused_value || !fused_output || std::memcmp(qs.data(), ks.data(), ggml_nbytes(output)) != 0) {
        std::fprintf(stderr, "Spark fused layout mismatch (K=%d V=%d output=%d)\n", fused_key, fused_value, fused_output);
        return false;
    }
    return true;
}
constexpr float near_zero_contribution = 0x1p-19f;

std::vector<ggml_fp16_t> near_zero_values(int tokens) {
    std::vector<ggml_fp16_t> values(dim * tokens * heads, ggml_fp32_to_fp16(0));
    for (int i = 0; i < heads * dim; ++i) {
        const int h = i / dim;
        const int d = i % dim;
        values[h * tokens * dim + d] = ggml_fp32_to_fp16(near_zero_contribution * ((h + d) % 3 - 1));
    }
    return values;
}

bool check_near_zero(const std::vector<float> & actual, int tokens) {
    for (size_t i = 0; i < actual.size(); ++i) {
        const int h = i / dim % heads;
        const int d = i % dim;
        const float expected = near_zero_contribution / tokens / kv_scale * ((h + d) % 3 - 1);
        if (actual[i] != expected) {
            std::fprintf(stderr, "near-zero attention mismatch at element=%zu: got %.9g expected %.9g\n",
                         i, actual[i], expected);
            return false;
        }
    }
    return true;
}

bool run_near_zero(ggml_backend_t backend) {
    constexpr int tokens = 256;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true}), ggml_free);
    if (!ctx) {
        return false;
    }
    auto * q = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, dim, tokens, heads);
    auto * k = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, dim, tokens, heads);
    auto * v = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F16, dim, tokens, heads);
    auto * attention = ggml_flash_attn_ext(ctx.get(), q, k, v, nullptr, scale, 0, 0);
    ggml_prec_set_acc(attention, GGML_PREC_F32);
    auto * output = ggml_scale(ctx.get(), attention, 1.0f / kv_scale);
    auto * graph = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!buffer) {
        return false;
    }
    ggml_backend_buffer_clear(buffer.get(), 0);
    const auto values = near_zero_values(tokens);
    ggml_backend_tensor_set(v, values.data(), 0, ggml_nbytes(v));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        return false;
    }
    std::vector<float> actual(ggml_nelements(output));
    ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
    return check_near_zero(actual, tokens);
}

int run_cutlass(const char * executable, ggml_backend_dev_t dev) {
    const char * arguments[] = { executable, "-b", ggml_backend_dev_name(dev), "-o", "MUL_MAT_CUTLASS",
                                "-p", "m=260,n=256,k=576", nullptr };
#ifdef _WIN32
    const intptr_t result = _spawnv(_P_WAIT, executable, arguments);
    return result < 0 ? 1 : int(result);
#else
    execv(executable, const_cast<char * const *>(arguments));
    std::perror("execv test-backend-ops");
    return 1;
#endif
}
} // namespace

int main(int argc, char ** argv) {
    ggml_log_set(log_message, nullptr);
    ggml_backend_load_all();
    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * candidate = ggml_backend_dev_get(i);
        if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(candidate)), "CUDA") == 0 &&
            std::strstr(ggml_backend_dev_description(candidate), "GB10")) {
            dev = candidate;
            break;
        }
    }
    if (!dev) {
        return 77;
    }
    if (argc == 3 && std::strcmp(argv[1], "--cutlass") == 0) {
        return run_cutlass(argv[2], dev);
    }
    std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(ggml_backend_dev_init(dev, nullptr), ggml_backend_free);
    if (argc > 1 && std::strcmp(argv[1], "--near-zero") == 0) {
        return backend && run_near_zero(backend.get()) && flash_activations == 1 ? 0 : 1;
    }
    if (argc > 1 && std::strcmp(argv[1], "--graphs") == 0) {
        if (!backend || !run(backend.get(), 256, true, false) || graph_captures == 0 || flash_activations) {
            return 1;
        }
        const int native_captures = graph_captures;
        return run(backend.get(), 384, false, true, true) && flash_activations == 1 &&
               graph_captures == native_captures && scratch_releases == 4 ? 0 : 1;
    }
    const bool flash = argc > 1 && std::strcmp(argv[1], "--flash") == 0;
    if (!backend || !run(backend.get(), 256, true, false) || flash_activations ||
        !run(backend.get(), 256, false, flash) || flash_activations != int(flash) ||
        !run(backend.get(), 5912, false, flash) || long_tile_checked ||
        !run(backend.get(), 15435, false, flash) ||
        (flash && (!long_tile_checked || long_tile_fits != wide_tile_selected)) ||
        (flash && (!run_fused_layout(backend.get()) || !run_near_zero(backend.get())))) {
        return 1;
    }
    return 0;
}
