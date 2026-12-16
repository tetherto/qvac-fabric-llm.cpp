#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {
struct projection {
    const char * name;
    int width;
    int rows;
};

constexpr projection projections[] = {
    { "model.diffusion_model.blocks.0.attn.qkv_proj.weight", 5376, 21504 },
    { "model.diffusion_model.blocks.0.attn.out_proj.weight", 7168, 5376 },
    { "model.diffusion_model.blocks.0.mlp.fc1.weight", 5376, 28672 },
    { "model.diffusion_model.blocks.0.mlp.fc2.weight", 14336, 5376 },
};

bool dispatched = false;
int scratch_fallbacks = 0;
int graph_captures = 0;

void log_message(ggml_log_level, const char * message, void *) {
    dispatched |= std::strstr(message, "H3 BF16 cuBLAS projections active on Spark") != nullptr;
    scratch_fallbacks += std::strstr(message, "H3 BF16 cuBLAS scratch unavailable") != nullptr;
    graph_captures += std::strstr(message, "CUDA graph warmup complete") != nullptr;
    std::fputs(message, stderr);
}

float bfloat16_round(float x) {
    return ggml_bf16_to_fp32(ggml_fp32_to_bf16(x));
}

bool repeat_fallback_graph(ggml_backend_t backend, ggml_cgraph * graph, ggml_tensor * output) {
    constexpr int repetitions = 3;
    std::vector<float> expected(ggml_nelements(output));
    std::vector<float> actual(expected.size());
    ggml_backend_tensor_get(output, expected.data(), 0, ggml_nbytes(output));
    for (int iteration = 0; iteration < repetitions; ++iteration) {
        const int previous_fallbacks = scratch_fallbacks;
        std::fill(actual.begin(), actual.end(), NAN);
        ggml_backend_tensor_set(output, actual.data(), 0, ggml_nbytes(output));
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
        if (graph_captures != 1 || scratch_fallbacks != previous_fallbacks + (iteration == 0 ? 1 : 0) ||
            std::memcmp(actual.data(), expected.data(), ggml_nbytes(output)) != 0) {
            std::fprintf(stderr, "MMQ fallback capture/replay failed at iteration %d\n", iteration);
            return false;
        }
    }
    return true;
}

bool run(ggml_backend_t backend, const projection & proj, const char * mode) {
    constexpr int tokens = 1024;
    constexpr int patterns = 7;
    const bool expect_bf16 = std::strcmp(mode, "bf16") == 0;
    const bool graphs = std::strcmp(mode, "fallback-graphs") == 0;
    const bool expect_fallback = graphs || std::strcmp(mode, "fallback") == 0;
    const bool padded = std::strcmp(mode, "padded") == 0;
    std::unique_ptr<ggml_context, decltype(&ggml_free)> ctx(
        ggml_init({8 * ggml_tensor_overhead() + ggml_graph_overhead_custom(8, false), nullptr, true}), ggml_free);
    if (!ctx) {
        return false;
    }
    const int padded_width = proj.width + (padded ? ggml_blck_size(GGML_TYPE_Q4_K) : 0);
    auto * backing = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q4_K, padded_width, proj.rows);
    auto * weights = padded ? ggml_view_2d(ctx.get(), backing, proj.width, proj.rows, backing->nb[1], 0) : backing;
    auto * input = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, proj.width, tokens);
    ggml_set_name(weights, proj.name);
    auto * output = ggml_mul_mat(ctx.get(), weights, input);
    if (std::strcmp(mode, "f32-op") == 0) {
        ggml_prec_set_acc(output, GGML_PREC_F32);
    }
    auto * graph = ggml_new_graph_custom(ctx.get(), 8, false);
    ggml_build_forward_expand(graph, output);
    std::unique_ptr<ggml_backend_buffer, decltype(&ggml_backend_buffer_free)> buffer(
        ggml_backend_alloc_ctx_tensors(ctx.get(), backend), ggml_backend_buffer_free);
    if (!buffer) {
        return false;
    }
    const size_t row_size = ggml_row_size(GGML_TYPE_Q4_K, proj.width);
    const size_t stride = backing->nb[1];
    std::vector<uint8_t> quantized(stride * proj.rows, 0x5a);
    std::vector<float> dequantized(size_t(patterns) * proj.width);
    std::vector<float> row(proj.width);
    for (int pattern = 0; pattern < patterns; ++pattern) {
        for (int k = 0; k < proj.width; ++k) {
            row[k] = float((k * 71 + (k / 256) * 3 + pattern * 133) % 997 - 498) / 4096.f;
        }
        auto * encoded = quantized.data() + pattern * stride;
        if (ggml_quantize_chunk(GGML_TYPE_Q4_K, row.data(), encoded, 0, 1, proj.width, nullptr) != row_size) {
            return false;
        }
        ggml_get_type_traits(GGML_TYPE_Q4_K)->to_float(encoded, dequantized.data() + pattern * proj.width, proj.width);
    }
    for (int index = patterns; index < proj.rows; ++index) {
        std::memcpy(quantized.data() + index * stride, quantized.data() + (index % patterns) * stride, row_size);
    }
    ggml_backend_tensor_set(backing, quantized.data(), 0, quantized.size());

    std::vector<float> activations(size_t(tokens) * proj.width);
    for (int token = 0; token < tokens; ++token) {
        for (int k = 0; k < proj.width; ++k) {
            activations[size_t(token) * proj.width + k] = float((k * 47 + (k / 256) * 9 + token * 89) % 499 - 249) / 8192.f;
        }
    }
    ggml_backend_tensor_set(input, activations.data(), 0, ggml_nbytes(input));
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS ||
        dispatched != expect_bf16 || (scratch_fallbacks > 0) != expect_fallback) {
        std::fprintf(stderr, "%s: incorrect dispatch for %s (BF16=%d fallback=%d)\n",
                     proj.name, mode, dispatched, scratch_fallbacks);
        return false;
    }

    if (graphs && !repeat_fallback_graph(backend, graph, output)) {
        return false;
    }

    if (padded || expect_fallback) {
        std::vector<float> actual(ggml_nelements(output));
        std::vector<float> reference(actual.size());
        ggml_backend_tensor_get(output, actual.data(), 0, ggml_nbytes(output));
        ggml_set_name(weights, "native-mmq-reference");
        if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
            return false;
        }
        ggml_backend_tensor_get(output, reference.data(), 0, ggml_nbytes(output));
        if (std::memcmp(actual.data(), reference.data(), ggml_nbytes(output)) != 0) {
            std::fprintf(stderr, "%s output differs from native MMQ\n", mode);
            return false;
        }
    }

    double max_error = 0;
    for (int token : {0, 359, tokens - 1}) {
        const float * x = activations.data() + size_t(token) * proj.width;
        for (int index : {0, 29, proj.rows / 2, proj.rows - 1}) {
            float actual;
            ggml_backend_tensor_get(output, &actual, (size_t(token) * proj.rows + index) * sizeof(float), sizeof(float));
            if (!std::isfinite(actual)) {
                return false;
            }
            if (expect_bf16) {
                const float * w = dequantized.data() + size_t(index % patterns) * proj.width;
                double expected = 0;
                for (int k = 0; k < proj.width; ++k) {
                    expected += double(bfloat16_round(w[k])) * bfloat16_round(x[k]);
                }
                const double error = std::abs(double(actual) - expected);
                max_error = std::max(max_error, error);
                if (error > 5e-5 + 4e-5 * std::abs(expected)) {
                    std::fprintf(stderr, "%s[%d, %d]: got %.8g, expected %.8g\n",
                                 proj.name, token, index, actual, expected);
                    return false;
                }
            }
        }
    }
    std::printf("%s mode=%s max_abs_error=%.8g\n", proj.name, mode, max_error);
    return true;
}
} // namespace

int main(int argc, char ** argv) {
    if (argc != 3 || std::strlen(argv[1]) != 1 || argv[1][0] < '0' || argv[1][0] > '3') {
        return 1;
    }
    ggml_log_set(log_message, nullptr);
    ggml_backend_load_all();
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (std::strcmp(ggml_backend_reg_name(ggml_backend_dev_backend_reg(dev)), "CUDA") == 0 &&
            std::strstr(ggml_backend_dev_description(dev), "GB10")) {
            std::unique_ptr<ggml_backend, decltype(&ggml_backend_free)> backend(
                ggml_backend_dev_init(dev, nullptr), ggml_backend_free);
            return backend && run(backend.get(), projections[argv[1][0] - '0'], argv[2]) ? 0 : 1;
        }
    }
    return 77;
}
