#include "ggml-cpp.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #expr); return false; } } while (0)

enum class op { gdn, scan, attention, conv, conv0, indexer };
struct test_case {
    const char * name;
    op kind;
    int size;
    double limit;
};

static const test_case cases[] = {
    { "gdn",     op::gdn,       128, 1e-7 },
    { "scan",    op::scan,      128, 2e-7 },
    { "fa64",    op::attention,  64, 1e-5 },
    { "fa128",   op::attention, 128, 1e-5 },
    { "conv1",   op::conv,        1, 1e-6 },
    { "conv2",   op::conv,        2, 1e-6 },
    { "indexer", op::indexer,   128, 1e-6 },
    { "conv0",   op::conv0,    1100, 1e-6 },
};

// Generate the same input tensors for two independently allocated graphs.
static bool run(ggml_backend_t backend, const test_case & tc, bool reference, bool bench, std::vector<float> & expected) {
    ggml_context_ptr ctx(ggml_init({ 2 * 1024 * 1024, nullptr, true }));
    CHECK(ctx);
    auto * c = ctx.get();
    const auto f = GGML_TYPE_F32;
    const auto h = GGML_TYPE_F16;
    struct input {
        ggml_tensor * t;
        float range;
        float center;
    };
    std::vector<input> inputs;
    auto tensor = [&](ggml_type type, int a, int b, int d, float range = 0.5f, float center = 0.f) {
        auto * t = ggml_new_tensor_4d(c, type, a, b, d, 1);
        inputs.push_back({t, range, center});
        return t;
    };
    ggml_tensor * out = nullptr;
    const int size = tc.size;
    const char * nhmx = std::getenv("GGML_HEXAGON_NHMX");
    switch (tc.kind) {
        case op::gdn: {
            auto * q = tensor(f, 128, 8, size, 0.125f);
            auto * k = tensor(f, 128, 8, size, 0.125f);
            auto * v = tensor(f, 128, 8, size);
            auto * g = tensor(f, 1, 8, size, 0.125f, -0.15625f);
            auto * beta = tensor(f, 1, 8, size, 0.5f, 0.5f);
            auto * state = tensor(f, 128, 128, 8);
            out = ggml_gated_delta_net(c, q, k, v, g, beta, state, 1);
        } break;
        case op::scan: {
            auto * state = tensor(f, 128, 64, 8);
            auto * x = tensor(f, 64, 8, size);
            auto * dt = tensor(f, 8, size, 1);
            auto * a = tensor(f, 1, 8, 1, 0.25f, -0.5f);
            auto * b = tensor(f, 128, 1, size);
            auto * y = tensor(f, 128, 1, size);
            auto * ids = tensor(GGML_TYPE_I32, 1, 1, 1);
            out = ggml_ssm_scan(c, state, x, dt, a, b, y, ids, 1);
        } break;
        case op::attention: {
            auto * q = tensor(f, size, 128, 8, 1.0f);
            auto * k = tensor(h, size, 512, 2, 1.0f);
            auto * v = tensor(h, size, 512, 2);
            out = ggml_flash_attn_ext(c, q, k, v, nullptr, 1.f / std::sqrt(float(size)), 0, 0);
        } break;
        case op::conv0: {
            // Parakeet TDT 0.6B, 11 seconds of log-mel input. Use the same
            // planar output layout as the encoder's single-batch lowering.
            auto * w = ggml_new_tensor_4d(c, h, 3, 3, 1, 256);
            inputs.push_back({w, 0.5f, 0.f});
            auto * x = tensor(f, 128, size, 1, 1.f);
            if (!reference && nhmx && std::strcmp(nhmx, "0") == 0) {
                auto * patches = ggml_im2col(c, w, x, 2, 2, 1, 1, 1, 1, true, h);
                auto * cols = ggml_reshape_2d(c, patches, 9, patches->ne[1] * patches->ne[2]);
                auto * y = ggml_mul_mat(c, cols, ggml_reshape_2d(c, w, 9, 256));
                out = ggml_reshape_4d(c, y, patches->ne[1], patches->ne[2], 256, 1);
            } else {
                out = ggml_conv_2d_direct(c, w, x, 2, 2, 1, 1, 1, 1);
            }
        } break;
        case op::conv: {
            auto * w = ggml_new_tensor_4d(c, h, 3, 3, 32, 64);
            inputs.push_back({w, 0.5f, 0.f});
            auto * x = tensor(f, 32, 32, 32, 1.f);
            // Direct Conv2D requires HMX. Lower the same convolution to IM2COL
            // and MUL_MAT on the HVX-only backend, including the layout conversion.
            if (!reference && nhmx && std::strcmp(nhmx, "0") == 0) {
                out = ggml_conv_2d(c, w, x, size, size, 1, 1, 1, 1);
            } else {
                out = ggml_conv_2d_direct(c, w, x, size, size, 1, 1, 1, 1);
            }
        } break;
        case op::indexer: {
            auto * q = tensor(f, 128, 8, size, 1.f);
            auto * k = tensor(h, 128, 1, 512, 1.f);
            auto * w = tensor(f, 8, size, 1, 1.f);
            auto * mask = tensor(h, 512, size, 1, 0.125f);
            out = ggml_lightning_indexer(c, q, k, w, mask);
        } break;
    }
    auto * graph = ggml_new_graph(c);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(c, backend));
    CHECK(buf);
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto * node = ggml_graph_node(graph, i);
        if (!ggml_backend_supports_op(backend, node)) {
            std::fprintf(stderr, "Unsupported %s on %s\n", ggml_op_name(node->op), ggml_backend_name(backend));
            return false;
        }
    }

    uint32_t seed = 327;
    for (const auto & src : inputs) {
        if (src.t->type == GGML_TYPE_I32) {
            const int32_t id = 0;
            ggml_backend_tensor_set(src.t, &id, 0, sizeof(id));
            continue;
        }
        std::vector<float> data(ggml_nelements(src.t));
        for (auto & x : data) {
            seed = 1664525u * seed + 1013904223u;
            x = src.center + (int(seed >> 8) - 8388608) * (src.range / 8388608.f);
        }
        if (src.t->type == h) {
            std::vector<ggml_fp16_t> fp16(data.size());
            ggml_fp32_to_fp16_row(data.data(), fp16.data(), data.size());
            ggml_backend_tensor_set(src.t, fp16.data(), 0, ggml_nbytes(src.t));
        } else {
            ggml_backend_tensor_set(src.t, data.data(), 0, ggml_nbytes(src.t));
        }
    }
    CHECK(out->type == f && ggml_is_contiguous(out));
    CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    if (reference) {
        expected.resize(ggml_nelements(out));
        ggml_backend_tensor_get(out, expected.data(), 0, ggml_nbytes(out));
        return true;
    }

    CHECK(expected.size() == size_t(ggml_nelements(out)));
    auto verify = [&]() {
        std::vector<float> data(expected.size());
        ggml_backend_tensor_get(out, data.data(), 0, ggml_nbytes(out));
        double error = 0, energy = 0, peak = 0;
        for (size_t j = 0; j < data.size(); ++j) {
            const double ref = expected[j];
            const double delta = data[j] - ref;
            error += delta * delta;
            energy += ref * ref;
            peak = std::max(peak, std::abs(delta));
        }
        const double nmse = error / energy;
        std::printf("%s NMSE=%.8g max_abs=%.8g\n", tc.name, nmse, peak);
        return std::isfinite(nmse) && nmse <= tc.limit;
    };
    CHECK(verify());
    if (bench) {
        using clock = std::chrono::steady_clock;
        constexpr int reps = 10;
        std::array<double, 9> times;
        for (int i = 0; i < 5; ++i) {
            CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
        }
        for (auto & us : times) {
            const auto start = clock::now();
            for (int i = 0; i < reps; ++i) {
                CHECK(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
            }
            us = std::chrono::duration<double, std::micro>(clock::now() - start).count() / reps;
        }
        std::sort(times.begin(), times.end());
        std::printf("%s median_us=%.2f\n", tc.name, times[times.size() / 2]);
        CHECK(verify());
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc > 2 || (argc == 2 && std::strcmp(argv[1], "--bench") != 0)) {
        std::fprintf(stderr, "usage: %s [--bench]\n", argv[0]);
        return 1;
    }
    ggml_backend_load_all();
    auto * device = ggml_backend_dev_by_name("HTP0");
    if (!device) {
        std::puts("SKIP: Hexagon device unavailable");
        return 77;
    }
    ggml_backend_ptr htp(ggml_backend_dev_init(device, nullptr));
    ggml_backend_ptr cpu(ggml_backend_init_by_name("CPU", nullptr));
    if (!htp || !cpu) {
        return 1;
    }
    bool pass = true;
    const bool bench = argc > 1 && std::strcmp(argv[1], "--bench") == 0;
    for (const auto & tc : cases) {
        std::printf("Testing %s\n", tc.name);
        std::vector<float> expected;
        if (!run(cpu.get(), tc, true, false, expected) || !run(htp.get(), tc, false, bench, expected)) {
            pass = false;
        }
    }
    return pass ? 0 : 1;
}
