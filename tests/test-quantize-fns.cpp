// Unit tests for quantization specific functions - quantize, dequantize and dot product

#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"

#undef NDEBUG
#include <assert.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <string>
#include <cstring>
#include <vector>

#if defined(_MSC_VER)
#pragma warning(disable: 4244 4267) // possible loss of data
#endif

constexpr float MAX_QUANTIZATION_REFERENCE_ERROR = 0.0001f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR = 0.002f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_BINARY = 0.025f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_TERNARY = 0.01f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_2BITS = 0.0075f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_3BITS = 0.0040f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_3BITS_XXS = 0.0050f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_FP4 = 0.0030f;
constexpr float MAX_DOT_PRODUCT_ERROR = 0.02f;
constexpr float MAX_DOT_PRODUCT_ERROR_LOWBIT = 0.04f;
constexpr float MAX_DOT_PRODUCT_ERROR_FP4 = 0.03f;
constexpr float MAX_DOT_PRODUCT_ERROR_BINARY = 0.40f;
constexpr float MAX_DOT_PRODUCT_ERROR_TERNARY = 0.15f;
constexpr float MAX_QUANTIZATION_TOTAL_ERROR_TURBOQUANT = 0.005f;
constexpr float MAX_DOT_PRODUCT_ERROR_TURBOQUANT = 0.05f;

static const char* RESULT_STR[] = {"ok", "FAILED"};

static float max_quantization_error_for(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q1_0:    return MAX_QUANTIZATION_TOTAL_ERROR_BINARY;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:  return MAX_QUANTIZATION_TOTAL_ERROR_TERNARY;
        case GGML_TYPE_TBQ3_0:
        case GGML_TYPE_TBQ4_0:
        case GGML_TYPE_TBQ3_0_64:
        case GGML_TYPE_TBQ4_0_64:
        case GGML_TYPE_PQ3_0:
        case GGML_TYPE_PQ3_0_64:
        case GGML_TYPE_PQ4_0:
        case GGML_TYPE_PQ4_0_64: return MAX_QUANTIZATION_TOTAL_ERROR_TURBOQUANT;
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ2_S:   return MAX_QUANTIZATION_TOTAL_ERROR_2BITS;
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_S:   return MAX_QUANTIZATION_TOTAL_ERROR_3BITS;
        case GGML_TYPE_IQ3_XXS: return MAX_QUANTIZATION_TOTAL_ERROR_3BITS_XXS;
        case GGML_TYPE_NVFP4:   return MAX_QUANTIZATION_TOTAL_ERROR_FP4;
        default:                return MAX_QUANTIZATION_TOTAL_ERROR;
    }
}

static float max_dot_product_error_for(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ2_S:   return MAX_DOT_PRODUCT_ERROR_LOWBIT;
        case GGML_TYPE_Q1_0:    return MAX_DOT_PRODUCT_ERROR_BINARY;
        case GGML_TYPE_TQ1_0:
        case GGML_TYPE_TQ2_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_PTQ1_0:  return MAX_DOT_PRODUCT_ERROR_TERNARY;
        case GGML_TYPE_TBQ3_0:
        case GGML_TYPE_TBQ4_0:
        case GGML_TYPE_TBQ3_0_64:
        case GGML_TYPE_TBQ4_0_64:
        case GGML_TYPE_PQ3_0:
        case GGML_TYPE_PQ3_0_64:
        case GGML_TYPE_PQ4_0:
        case GGML_TYPE_PQ4_0_64: return MAX_DOT_PRODUCT_ERROR_TURBOQUANT;
        case GGML_TYPE_NVFP4:   return MAX_DOT_PRODUCT_ERROR_FP4;
        default:                return MAX_DOT_PRODUCT_ERROR;
    }
}


// Generate synthetic data
static void generate_data(float offset, size_t n, float * dst, float amplitude = 2.0f) {
    for (size_t i = 0; i < n; i++) {
        dst[i] = 0.1 + amplitude*std::cos(i + offset);
    }
}

// Calculate RMSE between two float arrays
static float array_rmse(const float * a1, const float * a2, size_t n) {
    double sum = 0;
    for (size_t i = 0; i < n; i++) {
        double diff = a1[i] - a2[i];
        sum += diff * diff;
    }
    return std::sqrt(sum) / n;
}

static float dot_product(const float * a1, const float * a2, size_t test_size) {
    double sum = 0;
    for (size_t i = 0; i < test_size; i++) {
        sum += a1[i] * a2[i];
    }
    return sum;
}

static float total_quantization_error(const ggml_type_traits * qfns, const ggml_type_traits_cpu * qfns_cpu, size_t test_size, const float * test_data) {
    std::vector<uint8_t> tmp_q(2*test_size);
    std::vector<float> tmp_out(test_size);

    qfns_cpu->from_float(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out.data(), test_size);
    return array_rmse(test_data, tmp_out.data(), test_size);
}

static float reference_quantization_error(const ggml_type_traits * qfns, const ggml_type_traits_cpu * qfns_cpu, size_t test_size, const float * test_data) {
    std::vector<uint8_t> tmp_q(2*test_size);
    std::vector<float> tmp_out(test_size);
    std::vector<float> tmp_out_ref(test_size);

    qfns_cpu->from_float(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out.data(), test_size);

    qfns->from_float_ref(test_data, tmp_q.data(), test_size);
    qfns->to_float(tmp_q.data(), tmp_out_ref.data(), test_size);

    return array_rmse(tmp_out.data(), tmp_out_ref.data(), test_size);
}

// Total dot product error
static float dot_product_error(const ggml_type_traits_cpu * qfns_cpu, ggml_type src0_type, size_t test_size,
                               const float * test_data1, const float * test_data2,
                               const float * test_data3, const float * test_data4,
                               const int nrc) {
    const auto * vdot = ggml_get_type_traits_cpu(qfns_cpu->vec_dot_type);
    const size_t pad  = 64;
    const size_t bx   = ggml_row_size(src0_type, test_size) + pad;
    const size_t by   = ggml_row_size(qfns_cpu->vec_dot_type, test_size) + pad;

    std::vector<uint8_t> tmp_q1(bx * nrc);
    std::vector<uint8_t> tmp_q2(by * nrc);

    qfns_cpu->from_float(test_data1, tmp_q1.data(), test_size);
    vdot->from_float(test_data2, tmp_q2.data(), test_size);

    if (nrc == 1) {
        float result = INFINITY;
        qfns_cpu->vec_dot(test_size, &result, 0, tmp_q1.data(), 0, tmp_q2.data(), 0, 1);

        const float dot_ref = dot_product(test_data1, test_data2, test_size);
        return std::fabs(result - dot_ref) / test_size;
    }

    // nrc == 2: kernel computes a 2x2 dot product matrix
    // Output layout: s[0]=dot(vx0,vy0), s[1]=dot(vx1,vy0), s[bs]=dot(vx0,vy1), s[bs+1]=dot(vx1,vy1)
    // row and output strides are padded, same as in the mul_mat path
    qfns_cpu->from_float(test_data3, tmp_q1.data() + bx, test_size);
    vdot->from_float(test_data4, tmp_q2.data() + by, test_size);

    const size_t bs = 16;
    std::vector<float> result(bs + 2, INFINITY);
    qfns_cpu->vec_dot(test_size, result.data(), bs, tmp_q1.data(), bx, tmp_q2.data(), by, 2);

    const float ref00 = dot_product(test_data1, test_data2, test_size);
    const float ref10 = dot_product(test_data3, test_data2, test_size);
    const float ref01 = dot_product(test_data1, test_data4, test_size);
    const float ref11 = dot_product(test_data3, test_data4, test_size);

    const auto err = [test_size](float val, float ref) {
        const float e = std::fabs(val - ref) / test_size;
        return std::isfinite(e) ? e : INFINITY;
    };

    return std::max({err(result[0], ref00), err(result[1], ref10), err(result[bs], ref01), err(result[bs + 1], ref11)});
}

static int test_vec_dot_f32(bool verbose) {
    const auto * f32 = ggml_get_type_traits_cpu(GGML_TYPE_F32);
    int num_failed = 0;
    for (int n : {1, 2, 3, 5, 7, 8, 15, 16, 17, 31, 33, 63, 67, 127, 129, 193, 255, 1023}) {
        std::vector<float> a(n);
        std::vector<float> b(n);
        generate_data(0.0, n, a.data());
        generate_data(1.0, n, b.data());

        float result = 0.0f;
        f32->vec_dot(n, &result, 0, a.data(), 0, b.data(), 0, 1);
        const float ref = dot_product(a.data(), b.data(), n);
        const float error = std::fabs(result - ref) / n;

        const bool failed = !(error < MAX_QUANTIZATION_REFERENCE_ERROR);
        num_failed += failed;
        if (failed || verbose) {
            printf(" f32 vec_dot n=%4d:                 %s (ref=%f got=%f err=%f)\n",
                   n, RESULT_STR[failed], ref, result, error);
        }
    }
    return num_failed;
}

// Positive finite E4M3 values in encoding order, from OCP FP8 rev. 1.1, section 5.1.
static const float F8_E4M3_VALUES[] = {
    0.0f, 0.001953125f, 0.00390625f, 0.005859375f, 0.0078125f, 0.009765625f, 0.01171875f, 0.013671875f,
    0.015625f, 0.017578125f, 0.01953125f, 0.021484375f, 0.0234375f, 0.025390625f, 0.02734375f, 0.029296875f,
    0.03125f, 0.03515625f, 0.0390625f, 0.04296875f, 0.046875f, 0.05078125f, 0.0546875f, 0.05859375f,
    0.0625f, 0.0703125f, 0.078125f, 0.0859375f, 0.09375f, 0.1015625f, 0.109375f, 0.1171875f,
    0.125f, 0.140625f, 0.15625f, 0.171875f, 0.1875f, 0.203125f, 0.21875f, 0.234375f,
    0.25f, 0.28125f, 0.3125f, 0.34375f, 0.375f, 0.40625f, 0.4375f, 0.46875f,
    0.5f, 0.5625f, 0.625f, 0.6875f, 0.75f, 0.8125f, 0.875f, 0.9375f,
    1.0f, 1.125f, 1.25f, 1.375f, 1.5f, 1.625f, 1.75f, 1.875f,
    2.0f, 2.25f, 2.5f, 2.75f, 3.0f, 3.25f, 3.5f, 3.75f,
    4.0f, 4.5f, 5.0f, 5.5f, 6.0f, 6.5f, 7.0f, 7.5f,
    8.0f, 9.0f, 10.0f, 11.0f, 12.0f, 13.0f, 14.0f, 15.0f,
    16.0f, 18.0f, 20.0f, 22.0f, 24.0f, 26.0f, 28.0f, 30.0f,
    32.0f, 36.0f, 40.0f, 44.0f, 48.0f, 52.0f, 56.0f, 60.0f,
    64.0f, 72.0f, 80.0f, 88.0f, 96.0f, 104.0f, 112.0f, 120.0f,
    128.0f, 144.0f, 160.0f, 176.0f, 192.0f, 208.0f, 224.0f, 240.0f,
    256.0f, 288.0f, 320.0f, 352.0f, 384.0f, 416.0f, 448.0f,
};

static uint8_t fp32_to_f8_e4m3_ref(float value) {
    if (std::isnan(value)) {
        return 0x7F;
    }
    const uint8_t sign = std::signbit(value) ? 0x80 : 0;
    const double magnitude = std::fabs((double) value);
    if (magnitude >= F8_E4M3_VALUES[126]) {
        return sign | 126;
    }
    int nearest = 0;
    double distance = magnitude;
    for (int i = 1; i < 127; ++i) {
        const double candidate = std::fabs(magnitude - F8_E4M3_VALUES[i]);
        if (candidate < distance || (candidate == distance && (i & 1) == 0)) {
            nearest = i;
            distance = candidate;
        }
    }
    return sign | (uint8_t) nearest;
}

static int test_f8_e4m3(bool verbose) {
    static_assert(sizeof(ggml_fp8_e4m3_t) == 1);

    const auto * traits = ggml_get_type_traits(GGML_TYPE_F8_E4M3);
    const auto * traits_cpu = ggml_get_type_traits_cpu(GGML_TYPE_F8_E4M3);
    std::vector<uint8_t> encoded(256);
    std::vector<uint8_t> roundtrip(256);
    std::vector<float> decoded(256);
    int num_failed = 0;

    const bool traits_failed = traits->blck_size != 1 || traits->type_size != sizeof(ggml_fp8_e4m3_t) || traits->is_quantized;
    num_failed += traits_failed;
    if (verbose || traits_failed) {
        printf("f8_e4m3 scalar type traits:          %s\n", RESULT_STR[traits_failed]);
    }

    for (int i = 0; i < 256; ++i) {
        encoded[i] = (uint8_t) i;
    }
    traits->to_float(encoded.data(), decoded.data(), decoded.size());
    traits_cpu->from_float(decoded.data(), roundtrip.data(), decoded.size());

    for (int i = 0; i < 256; ++i) {
        const bool is_nan = (i & 0x7F) == 0x7F;
        const float expected = is_nan ? NAN : std::copysign(F8_E4M3_VALUES[i & 0x7F], i & 0x80 ? -1.0f : 1.0f);
        const bool decode_failed = is_nan ? !std::isnan(decoded[i])
            : decoded[i] != expected || (expected == 0.0f && std::signbit(decoded[i]) != std::signbit(expected));
        const bool encode_failed = !is_nan && roundtrip[i] != encoded[i];
        if (decode_failed || encode_failed) {
            num_failed++;
            if (verbose) {
                printf("f8_e4m3 code 0x%02x failed: decoded=%f expected=%f roundtrip=0x%02x\n",
                        i, decoded[i], expected, roundtrip[i]);
            }
        }
    }

    std::vector<float> inputs;
    for (float value : F8_E4M3_VALUES) {
        inputs.push_back(value);
        inputs.push_back(-value);
    }
    for (int i = 0; i < 126; ++i) {
        const float midpoint = (F8_E4M3_VALUES[i] + F8_E4M3_VALUES[i + 1]) / 2.0f;
        for (float value : {std::nextafter(midpoint, -INFINITY), midpoint, std::nextafter(midpoint, INFINITY)}) {
            inputs.push_back(value);
            inputs.push_back(-value);
        }
    }
    for (float value : {std::numeric_limits<float>::denorm_min(), std::numeric_limits<float>::max(),
                       std::nextafter(448.0f, INFINITY), std::nextafter(464.0f, -INFINITY), 464.0f,
                       std::nextafter(464.0f, INFINITY), INFINITY, NAN}) {
        inputs.push_back(value);
        inputs.push_back(-value);
    }

    std::vector<uint8_t> quantized(inputs.size());
    std::vector<uint8_t> quantized_ref(inputs.size());
    traits_cpu->from_float(inputs.data(), quantized.data(), inputs.size());
    traits->from_float_ref(inputs.data(), quantized_ref.data(), inputs.size());
    for (size_t i = 0; i < inputs.size(); ++i) {
        const uint8_t expected = fp32_to_f8_e4m3_ref(inputs[i]);
        if (quantized[i] != expected || quantized_ref[i] != expected) {
            num_failed++;
            if (verbose) {
                printf("f8_e4m3 input %a failed: encoded=0x%02x reference=0x%02x expected=0x%02x\n",
                       inputs[i], quantized[i], quantized_ref[i], expected);
            }
        }
    }

    for (int n : {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 65, 129, 257}) {
        std::vector<uint8_t> x(n + 1);
        std::vector<float> y(n + 1);
        double expected = 0.0;
        for (int i = 0; i < n; ++i) {
            const uint8_t code = (uint8_t) (i % 254 + (i % 254 >= 127));
            x[i + 1] = code;
            y[i + 1] = (i % 7 - 3) * 0.125f;
            expected += std::copysign(F8_E4M3_VALUES[code & 0x7F], code & 0x80 ? -1.0f : 1.0f) * y[i + 1];
        }
        float actual;
        traits_cpu->vec_dot(n, &actual, 0, x.data() + 1, 0, y.data() + 1, 0, 1);
        const bool failed = std::fabs(actual - expected) > 1e-5 * std::max(1.0, std::fabs(expected));
        num_failed += failed;
        if (verbose || failed) {
            printf("f8_e4m3 dot n=%d:                  %s (ref=%f got=%f)\n", n, RESULT_STR[failed], expected, actual);
        }
    }

    for (uint8_t code : {0x7F, 0xFF}) {
        std::vector<uint8_t> x(65, 0);
        std::vector<float> y(65, 1.0f);
        x[0] = x.back() = code;
        float actual;
        traits_cpu->vec_dot(x.size(), &actual, 0, x.data(), 0, y.data(), 0, 1);
        num_failed += !std::isnan(actual);
    }

    if (verbose || num_failed) {
        printf("f8_e4m3 exhaustive conversion:      %s (%d failures)\n", RESULT_STR[num_failed != 0], num_failed);
    }
    return num_failed;
}

// Backend path: builds ggml compute graphs and runs them through the scheduler.
struct backend_context {
    ggml_backend_t backend;
    ggml_backend_t cpu_backend;

    backend_context(ggml_backend_t b, ggml_backend_t cpu) : backend(b), cpu_backend(cpu) {}

    ~backend_context() {
        ggml_backend_free(backend);
        ggml_backend_free(cpu_backend);
    }
};

static constexpr size_t BACKEND_TEST_CTX_MEM_SIZE = 1 << 20; // 1 MiB

static bool backend_supports_cpy(ggml_backend_t backend, ggml_type qtype, int64_t test_size, bool verbose = false) {
    ggml_init_params params = { BACKEND_TEST_CTX_MEM_SIZE, nullptr, true };
    ggml_context *   ctx    = ggml_init(params);

    ggml_tensor * f32_in = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, test_size);
    ggml_tensor * q_buf  = ggml_new_tensor_1d(ctx, qtype, test_size);
    ggml_tensor * result = ggml_cpy(ctx, f32_in, q_buf);

    bool supported = ggml_backend_supports_op(backend, result);

    if (verbose) {
        fprintf(stderr, "[backend-debug] cpy op supported: type=%s test_size=%lld -> %s\n",
                ggml_type_name(qtype), (long long) test_size, supported ? "true" : "false");
    }

    ggml_free(ctx);
    return supported;
}

static float backend_quantization_error(backend_context & bctx,
                                        ggml_type         qtype,
                                        size_t            test_size,
                                        const float *     test_data) {
    const int64_t n = (int64_t) test_size;

    ggml_init_params params = { BACKEND_TEST_CTX_MEM_SIZE, nullptr, true };
    ggml_context *   ctx    = ggml_init(params);

    // f32 input -> quantized -> f32 output
    ggml_tensor * f32_src = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * q_tmp   = ggml_new_tensor_1d(ctx, qtype, n);
    ggml_tensor * f32_dst = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);

    ggml_tensor * cpy_to_q   = ggml_cpy(ctx, f32_src, q_tmp);
    ggml_tensor * cpy_to_f32 = ggml_cpy(ctx, cpy_to_q, f32_dst);

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, cpy_to_f32);

    ggml_backend_t backends[2] = { bctx.backend, bctx.cpu_backend };
    ggml_backend_sched_t sched =
        ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
    ggml_backend_sched_alloc_graph(sched, graph);

    ggml_backend_tensor_set(f32_src, test_data, 0, n * sizeof(float));

    ggml_backend_sched_graph_compute(sched, graph);

    std::vector<float> out(test_size);
    ggml_backend_tensor_get(f32_dst, out.data(), 0, n * sizeof(float));

    ggml_backend_sched_free(sched);
    ggml_free(ctx);

    return array_rmse(test_data, out.data(), test_size);
}

static float backend_dot_product_error(backend_context & bctx,
                                       ggml_type         qtype,
                                       size_t            test_size,
                                       const float *     test_data1,
                                       const float *     test_data2,
                                       bool              verbose = false) {
    const bool print_debug = verbose;
    const int64_t n = (int64_t) test_size;

    // mul_mat: A is [n, 1] quantized, B is [n, 1] f32 => result is [1, 1]
    // mul_mat computes A^T * B, so with A=[n,1] and B=[n,1] we get a [1,1] dot product
    ggml_init_params params = { BACKEND_TEST_CTX_MEM_SIZE, nullptr, true };
    ggml_context *   ctx    = ggml_init(params);

    ggml_tensor * f32_a  = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n);
    ggml_tensor * q_a    = ggml_new_tensor_1d(ctx, qtype, n);
    ggml_tensor * f32_b  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, n, 1);
    ggml_tensor * cpy_a  = ggml_cpy(ctx, f32_a, q_a);
    // reshape to [n, 1] for mul_mat
    ggml_tensor * q_a_2d = ggml_reshape_2d(ctx, cpy_a, n, 1);

    ggml_tensor * mm = ggml_mul_mat(ctx, q_a_2d, f32_b);

    if (print_debug) {
        fprintf(stderr,
                "[backend-debug] dot op details: type=%s n=%lld src0=%llux%llux%llux%llu src1=%llux%llux%llu%llu dst=%llux%llux%llux%llu\n",
                ggml_type_name(qtype),
                (long long) n,
                (unsigned long long) mm->src[0]->ne[0], (unsigned long long) mm->src[0]->ne[1],
                (unsigned long long) mm->src[0]->ne[2], (unsigned long long) mm->src[0]->ne[3],
                (unsigned long long) mm->src[1]->ne[0], (unsigned long long) mm->src[1]->ne[1],
                (unsigned long long) mm->src[1]->ne[2], (unsigned long long) mm->src[1]->ne[3],
                (unsigned long long) mm->ne[0], (unsigned long long) mm->ne[1],
                (unsigned long long) mm->ne[2], (unsigned long long) mm->ne[3]);
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, mm);

    ggml_backend_t backends[2] = { bctx.backend, bctx.cpu_backend };
    const bool supports_mul = ggml_backend_supports_op(bctx.backend, mm);
    if (print_debug) {
        fprintf(stderr, "[backend-debug] ggml_backend_supports_op(mm)=%s for type=%s\n", supports_mul ? "true" : "false", ggml_type_name(qtype));
    }

    if (!supports_mul) {
        ggml_free(ctx);
        return -1.0f;
    }

    ggml_backend_sched_t sched =
        ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);

    if (!ggml_backend_sched_alloc_graph(sched, graph)) {
        if (print_debug) {
            fprintf(stderr, "[backend-debug] ggml_backend_sched_alloc_graph(mm) failed for type=%s\n", ggml_type_name(qtype));
        }
        ggml_backend_sched_free(sched);
        ggml_free(ctx);
        return -1.0f;
    }

    ggml_backend_tensor_set(f32_a, test_data1, 0, n * sizeof(float));
    ggml_backend_tensor_set(f32_b, test_data2, 0, n * sizeof(float));

    ggml_backend_sched_graph_compute(sched, graph);

    float gpu_dot = 0.0f;
    ggml_backend_tensor_get(mm, &gpu_dot, 0, sizeof(float));

    if (print_debug) {
        fprintf(stderr, "[backend-debug] mm result from backend=%f\n", gpu_dot);
    }

    ggml_backend_sched_free(sched);
    ggml_free(ctx);

    const float dot_ref = dot_product(test_data1, test_data2, test_size);
    const float err = fabsf(gpu_dot - dot_ref) / test_size;
    if (print_debug) {
        fprintf(stderr, "[backend-debug] dot ref=%f err=%f\n", dot_ref, err);
    }
    return err;
}

struct test_results {
    float quant_errors[GGML_TYPE_COUNT] = {};
    float dot_errors[GGML_TYPE_COUNT]   = {};
    bool  tested[GGML_TYPE_COUNT]       = {};
    int   num_failed                    = 0;
};

// Run all quantization tests via the backend compute graph API
static int run_backend_tests(const char *   backend_name,
                             size_t         test_size,
                             bool           verbose,
                             const float *  test_data,
                             const float *  test_data2,
                             test_results & res) {
    printf("=== Backend mode: %s ===\n\n", backend_name);

    ggml_backend_load_all();

    ggml_backend_dev_t dev = nullptr;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        ggml_backend_dev_t d    = ggml_backend_dev_get(i);
        const char *       name = ggml_backend_dev_name(d);
        std::string        dev_name_lower(name);
        std::string        filter_lower(backend_name);
        for (auto & c : dev_name_lower) {
            c = tolower(c);
        }
        for (auto & c : filter_lower) {
            c = tolower(c);
        }
        if (dev_name_lower.find(filter_lower) != std::string::npos) {
            dev = d;
            break;
        }
    }

    if (!dev) {
        fprintf(stderr, "Backend '%s' not found. Available backends:\n", backend_name);
        for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
            fprintf(stderr, "  %s (%s)\n", ggml_backend_dev_name(ggml_backend_dev_get(i)),
                    ggml_backend_dev_description(ggml_backend_dev_get(i)));
        }
        return 1;
    }

    printf("Using device: %s (%s)\n\n", ggml_backend_dev_name(dev), ggml_backend_dev_description(dev));

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    assert(backend);

    ggml_backend_t cpu_backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    assert(cpu_backend);

    backend_context bctx(backend, cpu_backend);

    bool failed = false;

    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        ggml_type    type = (ggml_type) i;
        const auto * qfns = ggml_get_type_traits(type);

        if (qfns->blck_size == 0 || !ggml_is_quantized(type)) {
            continue;
        }

        if ((int64_t) test_size % qfns->blck_size != 0) {
            continue;
        }

        printf("Testing %s (backend)\n", ggml_type_name(type));

        if (!backend_supports_cpy(bctx.backend, type, (int64_t) test_size, verbose)) {
            printf("  %s: cpy not supported on this backend, skipping\n", ggml_type_name(type));
            continue;
        }

        res.tested[i] = true;

        const float total_error   = backend_quantization_error(bctx, type, test_size, test_data);
        const float max_quant_err = max_quantization_error_for(type);
        failed                    = !(total_error < max_quant_err);
        res.num_failed += failed;
        if (failed || verbose) {
            printf("%5s absolute quantization error:    %s (%f)\n", ggml_type_name(type), RESULT_STR[failed],
                   total_error);
        }
        res.quant_errors[i] = total_error;

        const float vec_dot_error = backend_dot_product_error(bctx, type, test_size, test_data, test_data2, verbose);
        if (vec_dot_error < 0.0f) {
            res.dot_errors[i] = vec_dot_error;
            if (verbose) {
                printf("%5s dot product: mul_mat not supported, skipping\n", ggml_type_name(type));
            }
        } else {
            const float max_allowed_error = max_dot_product_error_for(type);
            failed                        = !(vec_dot_error < max_allowed_error);
            res.num_failed += failed;
            if (failed || verbose) {
                printf("%5s dot product error:              %s (%f)\n", ggml_type_name(type), RESULT_STR[failed],
                       vec_dot_error);
            }
            res.dot_errors[i] = vec_dot_error;
        }
    }

    return 0;
}

static void run_cpu_tests(size_t         test_size,
                          bool           verbose,
                          const float *  test_data,
                          const float *  test_data2,
                          test_results & res) {
    printf("=== CPU mode ===\n\n");

    ggml_cpu_init();

    // nrc=2 kernels need a second pair of rows.
    std::vector<float> test_data3(test_size);
    std::vector<float> test_data4(test_size);
    generate_data(3.0, test_data3.size(), test_data3.data(), 1.0f);
    generate_data(4.0, test_data4.size(), test_data4.data(), 1.5f);

    bool failed = false;

    for (int i = 0; i < GGML_TYPE_COUNT; i++) {
        ggml_type    type     = (ggml_type) i;
        const auto * qfns = ggml_get_type_traits(type);
        const auto * qfns_cpu = ggml_get_type_traits_cpu(type);

        if (qfns->blck_size == 0) {
            continue;
        }

        printf("Testing %s\n", ggml_type_name(type));
        ggml_quantize_init(type);

        if (qfns_cpu->from_float && qfns->to_float) {
            res.tested[i] = true;

            const float total_error = total_quantization_error(qfns, qfns_cpu, test_size, test_data);
            const float max_quantization_error = max_quantization_error_for(type);
            failed = !(total_error < max_quantization_error);
            res.num_failed += failed;
            if (failed || verbose) {
                printf("%5s absolute quantization error:    %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], total_error);
            }
            res.quant_errors[i] = total_error;

            const float reference_error = reference_quantization_error(qfns, qfns_cpu, test_size, test_data);
            failed = !(reference_error < MAX_QUANTIZATION_REFERENCE_ERROR);
            res.num_failed += failed;
            if (failed || verbose) {
                printf("%5s reference implementation error: %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], reference_error);
            }

            const float vec_dot_error = dot_product_error(qfns_cpu, type, test_size, test_data, test_data2, nullptr, nullptr, 1);
            const float max_allowed_error = max_dot_product_error_for(type);
            failed = !(vec_dot_error < max_allowed_error);
            res.num_failed += failed;
            if (failed || verbose) {
                printf("%5s dot product error:              %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], vec_dot_error);
            }
            res.dot_errors[i] = vec_dot_error;

            // Test nrc=2 path for types that support it
            if (qfns_cpu->nrows == 2) {
                const float vec_dot_error_nrc2 = dot_product_error(qfns_cpu, type, test_size, test_data, test_data2, test_data3.data(), test_data4.data(), 2);
                failed = !(vec_dot_error_nrc2 < max_allowed_error);
                res.num_failed += failed;
                if (failed || verbose) {
                    printf("%5s dot product error (nrc=2):    %s (%f)\n", ggml_type_name(type), RESULT_STR[failed], vec_dot_error_nrc2);
                }
            }
        }
    }
}

static void run_cross_type_checks(bool verbose, test_results & res) {
    printf("\nCross-type checks\n");

    bool failed = false;

    auto check_lower = [&](ggml_type better, ggml_type worse, const char * metric, const float * errors) {
        if (!res.tested[better] || !res.tested[worse]) {
            return;
        }
        if (errors[better] < 0.0f || errors[worse] < 0.0f) {
            return;
        }

        failed = !(errors[better] < errors[worse]);
        res.num_failed += failed;
        if (failed || verbose) {
            printf("%s %s should be lower than %s: %s (%f vs %f)\n", ggml_type_name(better), metric,
                   ggml_type_name(worse), RESULT_STR[failed], errors[better], errors[worse]);
        }
    };

    // Quant error: deterministic — higher bitwidth always wins.
    // TBQ and PQ share the same Stage 1 codebook, so quant errors are identical
    // within a bitwidth. We use PQ for cross-bitwidth quant checks and TBQ for
    // "better than ternary" checks.

    // block=128
    check_lower(GGML_TYPE_PQ4_0, GGML_TYPE_PQ3_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_PQ4_0, GGML_TYPE_TQ1_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_PQ4_0, GGML_TYPE_TQ2_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_PQ3_0, GGML_TYPE_TQ1_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_PQ3_0, GGML_TYPE_TQ2_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ4_0, GGML_TYPE_TBQ3_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ3_0, GGML_TYPE_TQ1_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ3_0, GGML_TYPE_TQ2_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ4_0, GGML_TYPE_TQ1_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ4_0, GGML_TYPE_TQ2_0, "quant error", res.quant_errors);

    // Dot error for PQ (no QJL): deterministic, higher bitwidth always wins.
    check_lower(GGML_TYPE_PQ4_0, GGML_TYPE_PQ3_0, "dot error", res.dot_errors);

    // TBQ vs PQ dot error is NOT checked here. The QJL correction improves
    // dot products on real data (verified via perplexity in test-kv-cache-quantization.sh),
    // but this test can't reliably validate it: on CPU the synthetic dataset is
    // too small for the 1-bit sketch variance to average out, and on GPU the
    // cpy_f32_quant shader doesn't compute QJL (fields are zeroed).

    // block=64
    check_lower(GGML_TYPE_PQ4_0_64, GGML_TYPE_PQ3_0_64, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_PQ4_0_64, GGML_TYPE_TQ1_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_PQ4_0_64, GGML_TYPE_TQ2_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_PQ3_0_64, GGML_TYPE_TQ1_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_PQ3_0_64, GGML_TYPE_TQ2_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ4_0_64, GGML_TYPE_TBQ3_0_64, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ3_0_64, GGML_TYPE_TQ1_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ3_0_64, GGML_TYPE_TQ2_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ4_0_64, GGML_TYPE_TQ1_0, "quant error", res.quant_errors);
    check_lower(GGML_TYPE_TBQ4_0_64, GGML_TYPE_TQ2_0, "quant error", res.quant_errors);

    check_lower(GGML_TYPE_PQ4_0_64, GGML_TYPE_PQ3_0_64, "dot error", res.dot_errors);
}

// ===================== TurboQuant-specific unit tests =====================

static void test_tq_forward_inverse_roundtrip(void) {
    printf("\nTurboQuant forward/inverse roundtrip test\n");

    // Hardcoded sign tables matching tq_utils.comp / ggml-quants.c (seed 42)
    static const uint32_t TQ_SIGN_BITS[4] = { 0x40f54e8cu, 0x6587b7b0u, 0xc31220eau, 0x32f6449bu };

    for (int d : { 64, 128 }) {
        std::vector<float> signs(d);
        for (int i = 0; i < d; i++) {
            signs[i] = ((TQ_SIGN_BITS[i / 32] >> (i % 32)) & 1u) ? 1.0f : -1.0f;
        }

        std::vector<float> original(d);
        std::vector<float> buf(d);
        for (int i = 0; i < d; i++) {
            original[i] = (float)(i + 1) / d;
        }

        memcpy(buf.data(), original.data(), d * sizeof(float));
        tq_forward_inplace(buf.data(), d, signs.data());
        tq_inverse_inplace(buf.data(), d, signs.data());

        double max_err = 0.0;
        for (int i = 0; i < d; i++) {
            double err = fabs((double)buf[i] - (double)original[i]);
            if (err > max_err) { max_err = err; }
        }

        bool ok = max_err < 1e-5;
        printf("  d=%3d: max_err=%.2e %s\n", d, max_err, ok ? "OK" : "FAILED");
        assert(ok);
    }
}

static void test_tq_quantize_val_boundaries(void) {
    printf("\nTurboQuant quantize_val boundary tests\n");

    bool failed = false;

    for (int d : { 64, 128 }) {
        const float * cb3 = tq3_codebook_for(d);
        const float * cb4 = tq4_codebook_for(d);

        // TQ3: each centroid value should quantize to itself
        {
            float b[7];
            tq_compute_boundaries(cb3, b, 8);
            printf("  TQ3 d=%d centroid self-mapping: ", d);
            bool ok = true;
            for (int i = 0; i < 8; i++) {
                uint8_t idx = tq3_quantize_val(cb3[i], b);
                if (idx != i) {
                    printf("FAILED (centroid %d -> bucket %d)\n", i, idx);
                    ok = false;
                    failed = true;
                    break;
                }
            }
            if (ok) { printf("OK\n"); }
        }

        // TQ3: values just inside each boundary should map to correct neighbor
        {
            float b[7];
            tq_compute_boundaries(cb3, b, 8);
            printf("  TQ3 d=%d boundary neighbors:   ", d);
            bool ok = true;
            for (int i = 0; i < 7; i++) {
                float eps = 1e-7f;
                uint8_t lo = tq3_quantize_val(b[i] - eps, b);
                uint8_t hi = tq3_quantize_val(b[i] + eps, b);
                if (lo != (uint8_t)i || hi != (uint8_t)(i + 1)) {
                    printf("FAILED at boundary %d (lo=%d expected %d, hi=%d expected %d)\n", i, lo, i, hi, i+1);
                    ok = false;
                    failed = true;
                    break;
                }
            }
            if (ok) { printf("OK\n"); }
        }

        // TQ4: each centroid value should quantize to itself
        {
            float b[15];
            tq_compute_boundaries(cb4, b, 16);
            printf("  TQ4 d=%d centroid self-mapping: ", d);
            bool ok = true;
            for (int i = 0; i < 16; i++) {
                uint8_t idx = tq4_quantize_val(cb4[i], b);
                if (idx != i) {
                    printf("FAILED (centroid %d -> bucket %d)\n", i, idx);
                    ok = false;
                    failed = true;
                    break;
                }
            }
            if (ok) { printf("OK\n"); }
        }

        // TQ4: boundary neighbors
        {
            float b[15];
            tq_compute_boundaries(cb4, b, 16);
            printf("  TQ4 d=%d boundary neighbors:   ", d);
            bool ok = true;
            for (int i = 0; i < 15; i++) {
                float eps = 1e-7f;
                uint8_t lo = tq4_quantize_val(b[i] - eps, b);
                uint8_t hi = tq4_quantize_val(b[i] + eps, b);
                if (lo != (uint8_t)i || hi != (uint8_t)(i + 1)) {
                    printf("FAILED at boundary %d (lo=%d expected %d, hi=%d expected %d)\n", i, lo, i, hi, i+1);
                    ok = false;
                    failed = true;
                    break;
                }
            }
            if (ok) { printf("OK\n"); }
        }
    }

    assert(!failed);
}

// In every group, all values with importance are equal, and the max (0) has none.
// The scale search in make_qkx3_quants then fits min == max and passes inf/nan to nearest_int (#29804).
static int test_quantize_imatrix_degenerate(bool verbose) {
    const int64_t n = 256;
    std::vector<float> x(n);
    std::vector<float> imatrix(n);
    std::vector<float> out(n);
    int num_failed = 0;

    printf("Testing degenerate imatrix:\n");
    for (ggml_type type : {GGML_TYPE_Q2_K, GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q4_1, GGML_TYPE_Q5_1}) {
        const int64_t group = type == GGML_TYPE_Q2_K ? 16 : 32;
        for (int64_t i = 0; i < n; ++i) {
            const int64_t g = i / group;
            const int64_t p = i % group;
            const bool important = p % 3 == 1;
            x[i] = important ? -0.02f*(g + 1) : (p % 2 ? -1.0f : 0.0f);
            imatrix[i] = important ? 1.0f : 0.0f;
        }
        printf("  - %s\n", ggml_type_name(type));

        std::vector<uint8_t> q(ggml_row_size(type, n));
        ggml_quantize_init(type);
        ggml_quantize_chunk(type, x.data(), q.data(), 0, 1, n, imatrix.data());
        ggml_get_type_traits(type)->to_float(q.data(), out.data(), n);

        const bool failed = !std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); });
        num_failed += failed;
        if (failed || verbose) {
            printf("%5s imatrix degenerate groups:      %s\n", ggml_type_name(type), RESULT_STR[failed]);
        }
    }

    return num_failed;
}

// Weights that are already ternary with one scale per 128 elements must survive a
// PTQ1_0 round trip exactly. The scales are exact in fp16, so any difference is a codec bug.
static int test_ptq1_0_roundtrip(bool verbose) {
    const auto * qfns     = ggml_get_type_traits(GGML_TYPE_PTQ1_0);
    const auto * qfns_cpu = ggml_get_type_traits_cpu(GGML_TYPE_PTQ1_0);
    static_assert(GGML_TYPE_PTQ1_0 == 143, "published PTQ1_0 tensor type");
    if (qfns->blck_size != 128 || qfns->type_size != 28 || ggml_blck_size(GGML_TYPE_TQ1_0) != 256) {
        return 1;
    }

    int byte_failures = 0;
    for (int value : {0, 1, -1}) {
        std::vector<float> block(128, (float) value);
        std::vector<uint8_t> encoded(28);
        qfns->from_float_ref(block.data(), encoded.data(), 128);
        // the scale is a ggml_half in host byte order, so compare against the host encoding of 0 or 1
        const ggml_fp16_t d = ggml_fp32_to_fp16(value == 0 ? 0.0f : 1.0f);
        uint8_t d_bytes[2];
        memcpy(d_bytes, &d, sizeof(d_bytes));
        for (size_t i = 0; i < encoded.size(); ++i) {
            const uint8_t expected = i < 24 ? (value == 0 ? 128 : value == 1 ? 255 : 0) :
                                     i < 26 ? (value == 0 ? 127 : value == 1 ? 253 : 0) :
                                     d_bytes[i - 26];
            byte_failures += encoded[i] != expected;
        }
    }
    if (byte_failures || verbose) {
        printf("ptq1_0 published block bytes:        %s (%d differing bytes)\n", RESULT_STR[byte_failures != 0], byte_failures);
    }

    const int n_blocks = 64;
    const int n        = n_blocks * 128;

    std::vector<float>   x(n), y(n);
    std::vector<uint8_t> q(ggml_row_size(GGML_TYPE_PTQ1_0, n));

    uint32_t seed = 1;
    for (int b = 0; b < n_blocks; b++) {
        const float scale = 0.25f * (1 + b % 8);
        for (int i = 0; i < 128; i++) {
            seed = seed * 1103515245u + 12345u;
            x[b*128 + i] = scale * (float) ((int) ((seed >> 16) % 3) - 1);
        }
        x[b*128 + b % 128] = scale; // keep the block maximum at the scale
    }

    qfns_cpu->from_float(x.data(), q.data(), n);
    qfns->to_float(q.data(), y.data(), n);

    int n_diff = 0;
    for (int i = 0; i < n; i++) {
        n_diff += x[i] != y[i];
    }

    const bool failed = n_diff != 0;
    if (failed || verbose) {
        printf("%5s ternary round trip:            %s (%d of %d values differ)\n", ggml_type_name(GGML_TYPE_PTQ1_0), RESULT_STR[failed], n_diff, n);
    }
    return failed || byte_failures != 0;
}

static void test_pq2_raw_decode_levels(void) {
    block_pq2_0 block = {};
    block.d = ggml_fp32_to_fp16(2.0f);
    block.qs[0] = 0xe4;

    float decoded[QK_PQ2_0];
    dequantize_row_pq2_0(&block, decoded, QK_PQ2_0);
    assert(decoded[0] == -2.0f);
    assert(decoded[1] ==  0.0f);
    assert(decoded[2] ==  2.0f);
    assert(decoded[3] ==  4.0f);

    float ternary[QK_PQ2_0];
    for (int i = 0; i < QK_PQ2_0; ++i) {
        ternary[i] = (float) (i % 3 - 1);
    }
    quantize_row_pq2_0_ref(ternary, &block, QK_PQ2_0);
    for (int i = 0; i < QK_PQ2_0; ++i) {
        const uint8_t code = (block.qs[i / 4] >> (2 * (i % 4))) & 3;
        assert(code <= 2);
    }
}

int main(int argc, char * argv[]) {
    bool verbose = false;
    size_t test_size = 32 * 128;
    const char * backend_env = getenv("GGML_TEST_BACKEND");
    bool use_backend = (backend_env != nullptr && strlen(backend_env) > 0 && strcmp(backend_env, "cpu") != 0);

    std::string arg;
    for (int i = 1; i < argc; i++) {
        arg = argv[i];

        if (arg == "-v") {
            verbose = true;
        } else if (arg == "-b" && i + 1 < argc) {
            backend_env = argv[++i];
            use_backend = true;
        } else if (arg == "-s" && i + 1 < argc) {
            test_size = std::stoul(argv[++i]);
            if (test_size % 128 != 0) {
                fprintf(stderr, "error: test size must be a multiple of 128\n");
                return 1;
            }
        } else {
            fprintf(stderr, "error: unknown argument: %s\n", arg.c_str());
            fprintf(stderr, "usage: %s [-v] [-b backend_name] [-s test_size]\n", argv[0]);
            fprintf(stderr, "  -s  number of floats to test (must be multiple of 128, default: 4096)\n");
            fprintf(stderr, "  or set GGML_TEST_BACKEND=vulkan (or cuda, etc.)\n");
            return 1;
        }
    }

    std::vector<float> test_data(test_size);
    std::vector<float> test_data2(test_size);

    generate_data(0.0, test_data.size(), test_data.data());
    generate_data(1.0, test_data2.size(), test_data2.data());

    test_results res;

    if (use_backend) {
        int err = run_backend_tests(backend_env, test_size, verbose, test_data.data(), test_data2.data(), res);
        if (err) return err;
    } else {
        run_cpu_tests(test_size, verbose, test_data.data(), test_data2.data(), res);
        res.num_failed += test_vec_dot_f32(verbose);
        res.num_failed += test_f8_e4m3(verbose);
        res.num_failed += test_quantize_imatrix_degenerate(verbose);
        res.num_failed += test_ptq1_0_roundtrip(verbose);
    }

    run_cross_type_checks(verbose, res);

    test_tq_forward_inverse_roundtrip();
    test_tq_quantize_val_boundaries();
    test_pq2_raw_decode_levels();

    if (res.num_failed || verbose) {
        printf("%d tests failed\n", res.num_failed);
    }

    return res.num_failed > 0;
}
