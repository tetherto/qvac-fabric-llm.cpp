#include "model/diffusion/ltxv.hpp"
#include "ggml-alloc.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

static_assert(LTXV::LTXAVModelBlock::PATCH_PROJECTION_FORCE_F32_WEIGHTS,
              "LTX video/audio patch projection weights must stay F32");
static_assert(LTXV::LTXAVModelBlock::PATCH_PROJECTION_FORCE_F32_ACCUMULATION,
              "LTX video/audio patch projection accumulation must stay F32");

static uint64_t hash_float_bits(const std::vector<float>& values) {
    uint64_t hash = 1469598103934665603ULL;
    for (float value : values) {
        uint32_t bits;
        std::memcpy(&bits, &value, sizeof(bits));
        for (int shift = 0; shift < 32; shift += 8) {
            hash ^= (bits >> shift) & 0xffU;
            hash *= 1099511628211ULL;
        }
    }
    return hash;
}

static bool has_valid_rotation_blocks(const std::vector<float>& values) {
    if (values.size() % 4 != 0) {
        return false;
    }
    for (size_t i = 0; i < values.size(); i += 4) {
        if (values[i] != values[i + 3] || values[i + 1] != -values[i + 2]) {
            return false;
        }
        const double norm = static_cast<double>(values[i]) * values[i] +
                            static_cast<double>(values[i + 2]) * values[i + 2];
        if (std::abs(norm - 1.0) > 1e-7) {
            return false;
        }
    }
    return true;
}

#ifdef SD_GGML_HAS_ROPE_FLUX
static constexpr int64_t kDispatchHeadDim = 8;
static constexpr int64_t kDispatchHeads = 3;
static constexpr int64_t kDispatchLength = 5;
static constexpr int64_t kDispatchBatches = 2;
static constexpr size_t kDispatchContextBytes = 4 * 1024 * 1024;
static constexpr float kDispatchTolerance = 1e-5f;
static constexpr float kDispatchTheta = 10000.f;
static constexpr float kDispatchPositionScale = 4096.f;

static ggml_tensor* copy_based_rope(ggml_context* ctx, ggml_tensor* x, ggml_tensor* pe) {
    auto input = ggml_reshape_4d(ctx, x, x->ne[0] / 2, 2, x->ne[1], x->ne[2] * x->ne[3]);
    input = ggml_cont(ctx, ggml_permute(ctx, input, 1, 0, 2, 3));
    input = ggml_reshape_4d(ctx, input, x->ne[0], x->ne[1], x->ne[2], x->ne[3]);
    auto out = ggml_rope_flux(ctx, input, pe);
    out = ggml_reshape_4d(ctx, out, 2, x->ne[0] / 2, x->ne[2], x->ne[1] * x->ne[3]);
    out = ggml_cont(ctx, ggml_permute(ctx, out, 1, 0, 2, 3));
    return ggml_reshape_3d(ctx, out, x->ne[0], x->ne[2], x->ne[1] * x->ne[3]);
}

static bool selects_split_half(ggml_tensor* out, ggml_tensor* x, ggml_tensor* pe) {
    if (out->op != GGML_OP_RESHAPE || !ggml_is_contiguous(out) ||
        out->ne[0] != kDispatchHeadDim || out->ne[1] != kDispatchLength ||
        out->ne[2] != kDispatchHeads * kDispatchBatches || out->ne[3] != 1) {
        return false;
    }
    const auto rope = out->src[0];
    return rope && rope->op == GGML_OP_ROPE_FLUX && rope->op_params[0] == 1 &&
           rope->src[0] == x && rope->src[1] == pe;
}

static std::vector<float> dispatch_input(size_t count) {
    std::vector<float> values(count);
    for (size_t i = 0; i < count; ++i) {
        values[i] = std::sin(static_cast<float>(i));
    }
    return values;
}

static bool dispatch_values_match(const std::vector<float>& actual, const std::vector<float>& expected) {
    for (size_t i = 0; i < actual.size(); ++i) {
        const float error = std::abs(actual[i] - expected[i]);
        if (!std::isfinite(error) || error > kDispatchTolerance) {
            std::fprintf(stderr, "LTX RoPE mismatch at %zu: %g vs %g\n", i, actual[i], expected[i]);
            return false;
        }
    }
    return true;
}

static std::vector<float> numerical_split_half(const std::vector<float>& input,
                                                const std::vector<float>& positions) {
    std::vector<float> expected(input.size());
    const int64_t half = kDispatchHeadDim / 2;
    for (size_t i = 0; i < expected.size(); ++i) {
        const int64_t d = i % kDispatchHeadDim;
        const int64_t position = (i / kDispatchHeadDim) % kDispatchLength;
        const int64_t head_batch = i / (kDispatchHeadDim * kDispatchLength);
        const int64_t head = head_batch % kDispatchHeads;
        const int64_t batch = head_batch / kDispatchHeads;
        const int64_t pair = d % half;
        const int64_t offset = kDispatchHeadDim * (head + kDispatchHeads * (position + kDispatchLength * batch));
        const int64_t matrix = 4 * (pair + half * position) + (d < half ? 0 : 2);
        expected[i] = input[offset + pair] * positions[matrix] +
                      input[offset + pair + half] * positions[matrix + 1];
    }
    return expected;
}

static bool selects_metal_fallback(ggml_backend_t backend, ggml_context* ctx,
                                   ggml_tensor* out, ggml_tensor* x, ggml_tensor* pe) {
#ifdef SD_GGML_HAS_ROPE_FLUX_EXT
    if (ggml_backend_supports_op(backend, ggml_rope_flux_ext(ctx, x, pe, true))) {
        return false;
    }
#endif
    return out->op == GGML_OP_RESHAPE && out->src[0]->op == GGML_OP_CONCAT &&
           ggml_is_contiguous(out) && out->ne[0] == kDispatchHeadDim &&
           out->ne[1] == kDispatchLength && out->ne[2] == kDispatchHeads * kDispatchBatches &&
           out->ne[3] == 1;
}

static bool compute_dispatch(ggml_backend_t backend, ggml_context* ctx, ggml_tensor* x,
                             ggml_tensor* pe, ggml_tensor* actual, ggml_tensor* expected,
                             const std::vector<float>& positions) {
    auto graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, actual);
    ggml_build_forward_expand(graph, expected);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buffer) {
        return false;
    }
    const auto input = dispatch_input(ggml_nelements(x));
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));
    ggml_backend_tensor_set(pe, positions.data(), 0, ggml_nbytes(pe));
    const bool computed = ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS;
    std::vector<float> result(input.size()), reference(input.size());
    if (computed) {
        ggml_backend_tensor_get(actual, result.data(), 0, ggml_nbytes(actual));
        ggml_backend_tensor_get(expected, reference.data(), 0, ggml_nbytes(expected));
    }
    ggml_backend_buffer_free(buffer);
    return computed && dispatch_values_match(result, reference) &&
           dispatch_values_match(result, numerical_split_half(input, positions));
}

static bool test_dispatch(const char* backend_name, bool fused) {
    ggml_backend_load_all();
    auto backend = ggml_backend_init_by_name(backend_name, nullptr);
    if (!backend) {
        std::fprintf(stderr, "LTX dispatch test requires %s\n", backend_name);
        return false;
    }
    auto ctx = ggml_init({kDispatchContextBytes, nullptr, true});
    auto x = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDispatchHeadDim, kDispatchHeads,
                               kDispatchLength, kDispatchBatches);
    const auto positions = LTXV::build_1d_rope_matrix(kDispatchLength, kDispatchHeadDim, 1,
                                                    kDispatchTheta, kDispatchPositionScale, true);
    auto pe = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, kDispatchHeadDim / 2, kDispatchLength);
    GGMLRunnerContext runner;
    runner.backend = backend;
    runner.ggml_ctx = ctx;
    auto actual = LTXV::apply_rope(&runner, x, pe, false);
    const bool selected = fused ? selects_split_half(actual, x, pe) :
                                 selects_metal_fallback(backend, ctx, actual, x, pe);
    if (!selected) {
        std::fprintf(stderr, "LTX %s caller selected an unexpected RoPE path\n", backend_name);
    }
    auto expected = copy_based_rope(ctx, x, pe);
    const bool ok = selected && compute_dispatch(backend, ctx, x, pe, actual, expected, positions);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return ok;
}

#else
static bool test_dispatch(const char*, bool) {
    std::fprintf(stderr, "LTX dispatch test requires Flux RoPE support\n");
    return false;
}
#endif

int main(int argc, char** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--cuda") == 0) {
        return test_dispatch("CUDA0", true) ? 0 : 1;
    }
    if (argc == 2 && std::strcmp(argv[1], "--metal") == 0) {
        return test_dispatch("MTL0", false) ? 0 : 1;
    }
    const auto video = LTXV::build_video_rope_matrix(
        4, 3, 2, 4096, 32, 24.f, 10000.f, {20, 2048, 2048}, {8, 32, 32}, false, true);
    const auto connector = LTXV::build_1d_rope_matrix(37, 1024, 8, 10000.f, 4096.f, true);

    const uint64_t video_hash = hash_float_bits(video);
    const uint64_t connector_hash = hash_float_bits(connector);

    if (!has_valid_rotation_blocks(video) || !has_valid_rotation_blocks(connector)) {
        std::fprintf(stderr, "invalid RoPE rotation block\n");
        return 1;
    }

    // Golden hashes cover frequency generation, coordinate normalization,
    // head splitting, and binary64 sin/cos rounding to the shared F32 table.
    constexpr uint64_t expected_video_hash = 0x17060c3ec6c902ebULL;
    constexpr uint64_t expected_connector_hash = 0x89d227927a382d13ULL;
    if (video_hash != expected_video_hash || connector_hash != expected_connector_hash) {
        std::fprintf(stderr,
                     "RoPE hash mismatch: video=%016llx connector=%016llx\n",
                     static_cast<unsigned long long>(video_hash),
                     static_cast<unsigned long long>(connector_hash));
        return 1;
    }

    return 0;
}
