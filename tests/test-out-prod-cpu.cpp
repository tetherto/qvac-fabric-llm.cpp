#include "ggml.h"
#include "ggml-backend.h"

#include <array>
#include <cstdio>

int main() {
    ggml_backend_load_all();
    ggml_backend_t backend = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(backend != nullptr);

    ggml_context * ctx = ggml_init({ 1024 * 1024, nullptr, true });
    GGML_ASSERT(ctx != nullptr);

    constexpr int64_t m = 2, n = 2, k = 3;
    constexpr int64_t a2 = 2, a3 = 2, groups2 = 2, groups3 = 3;
    constexpr int64_t b2 = a2 * groups2, b3 = a3 * groups3;
    ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, m, k, a2, a3);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, k, n, b2, b3);
    ggml_tensor * output = ggml_out_prod(ctx, a, ggml_transpose(ctx, b));
    if (!ggml_backend_supports_op(backend, output)) {
        std::fprintf(stderr, "CPU backend rejected grouped F16 OUT_PROD\n");
        ggml_free(ctx);
        ggml_backend_free(backend);
        return 1;
    }

    ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, output);
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    GGML_ASSERT(buffer != nullptr);

    std::array<ggml_fp16_t, m * k * a2 * a3> values_a;
    for (size_t i = 0; i < values_a.size(); ++i) {
        values_a[i] = ggml_fp32_to_fp16(float(i + 1));
    }
    std::array<float, k * n * b2 * b3> values_b;
    for (size_t i = 0; i < values_b.size(); ++i) {
        values_b[i] = float(i + 1);
    }
    ggml_backend_tensor_set(a, values_a.data(), 0, ggml_nbytes(a));
    ggml_backend_tensor_set(b, values_b.data(), 0, ggml_nbytes(b));
    GGML_ASSERT(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);

    std::array<float, m * n * b2 * b3> result;
    ggml_backend_tensor_get(output, result.data(), 0, ggml_nbytes(output));
    for (int64_t i3 = 0; i3 < b3; ++i3) {
        for (int64_t i2 = 0; i2 < b2; ++i2) {
            const int64_t a_group = i2 / groups2 + a2 * (i3 / groups3);
            const int64_t b_group = i2 + b2 * i3;
            for (int64_t j = 0; j < n; ++j) {
                for (int64_t i = 0; i < m; ++i) {
                    float expected = 0;
                    for (int64_t l = 0; l < k; ++l) {
                        expected += ggml_fp16_to_fp32(values_a[i + m * (l + k * a_group)]) *
                                    values_b[l + k * (j + n * b_group)];
                    }
                    GGML_ASSERT(result[i + m * (j + n * b_group)] == expected);
                }
            }
        }
    }

    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return 0;
}
