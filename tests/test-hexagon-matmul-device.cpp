#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return false; } } while (0)

// Exercise both tiled kernels in separate processes with GGML_HEXAGON_NHMX=0/1.
// Run directly on HTP0 so unsupported operators cannot fall back to the CPU.
static bool test_matmul(ggml_backend_t backend, ggml_type type, int m, int n, int k, bool bench) {
    ggml_context_ptr ctx(ggml_init({ 2 * 1024 * 1024, nullptr, true }));
    CHECK(ctx);
    auto * a = ggml_new_tensor_2d(ctx.get(), type, k, m);
    auto * b = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
    auto * c = ggml_mul_mat(ctx.get(), a, b);
    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, c);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    CHECK(buf && ggml_backend_supports_op(backend, c));

    // Exact binary fractions with enough dynamic range to expose v69 HMX clipping.
    std::vector<float> weights(m*k), activations(n*k), result(m*n), reference(m*n);
    uint32_t seed = 327;
    for (auto * input : { &weights, &activations }) {
        for (float & x : *input) {
            seed = 1664525u * seed + 1013904223u;
            x = (int(seed >> 24) - 128) / 128.0f;
        }
    }
    std::vector<uint8_t> packed(ggml_nbytes(a));
    CHECK(ggml_quantize_chunk(type, weights.data(), packed.data(), 0, m, k, nullptr) == packed.size());
    ggml_backend_tensor_set(a, packed.data(), 0, packed.size());
    ggml_backend_tensor_set(b, activations.data(), 0, ggml_nbytes(b));

    // Compare against the actual stored weights, accumulated in FP32.
    ggml_get_type_traits(type)->to_float(packed.data(), weights.data(), m*k);
    for (int j = 0; j < n; ++j) {
        for (int i = 0; i < m; ++i) {
            float sum = 0;
            for (int z = 0; z < k; ++z) {
                sum += weights[i*k + z] * activations[j*k + z];
            }
            reference[j*m + i] = sum;
        }
    }

    auto verify = [&]() {
        ggml_backend_tensor_get(c, result.data(), 0, ggml_nbytes(c));
        double error = 0, energy = 0;
        for (size_t i = 0; i < result.size(); ++i) {
            const double ref = reference[i];
            const double diff = result[i] - ref;
            error += diff * diff;
            energy += ref * ref;
        }
        const double nmse = error / energy;
        std::printf("%s m=%d n=%d k=%d NMSE=%.8g\n", ggml_type_name(type), m, n, k, nmse);
        return std::isfinite(nmse) && nmse <= 5e-4;
    };
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    CHECK(verify());
    if (bench) {
        using clock = std::chrono::steady_clock;
        constexpr int reps = 20;
        std::array<double, 11> times;
        for (int i = 0; i < 5; ++i) {
            CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        }
        for (double & us : times) {
            const auto start = clock::now();
            for (int i = 0; i < reps; ++i) {
                CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            }
            us = std::chrono::duration<double, std::micro>(clock::now() - start).count() / reps;
        }
        std::sort(times.begin(), times.end());
        std::printf("median_us=%.2f min_us=%.2f max_us=%.2f\n", times[times.size()/2], times.front(), times.back());
        CHECK(verify());
    }
    return true;
}

int main(int argc, char ** argv) {
    const bool bench = argc == 2 && std::strcmp(argv[1], "--bench") == 0;
    if (argc != 1 && !bench) {
        std::fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    auto * device = ggml_backend_dev_by_name("HTP0");
    if (!device) {
        std::puts("SKIP: Hexagon device unavailable");
        return 77;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    if (!backend) {
        return 1;
    }
    for (int size : { 512, 1024 }) {
        for (auto type : { GGML_TYPE_F16, GGML_TYPE_Q4_0, GGML_TYPE_Q8_0 }) {
            if (!test_matmul(backend.get(), type, size, 128, size, bench)) {
                return 1;
            }
        }
    }
    return 0;
}
