// CONCAT(state, transpose(x)) -> SSM_CONV -> SILU plus the conv-state store, as the GDN layers build it, run through
// ggml_backend_sched on the first GPU and compared with the CPU backend. test-backend-ops computes graphs without the
// scheduler, so graph_optimize never adds its alloc deps there and the CUDA direct conv never runs; this test goes
// through the scheduler so it does. Cases: token counts below and above the direct conv threshold, a state that is a
// view of the cache row the store writes (in-place recurrent state), and two GPU splits with a CPU node between them.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

// exit code ctest maps to "skipped": no GPU device to test
static constexpr int      skip_return_code  = 77;
// the GDN layers of Qwen3.5 and Qwen4 use a kernel of 4
static constexpr int64_t  d_conv            = 4;
static constexpr int64_t  n_win             = d_conv - 1;
// the CUDA conv kernels assume whole blocks of 128 channels
static constexpr int64_t  channel_block     = 128;
// the CUDA direct conv starts at 8 tokens (ssm_conv_direct_min_tokens): one below, at, and a ragged multi-block count
static constexpr int64_t  direct_min_tokens = 8;
// normalized mean squared error test-backend-ops accepts for F32 ops
static constexpr double   max_nmse          = 1e-7;
static constexpr uint32_t seed              = 42;

struct test_case {
    int64_t channels;
    int64_t tokens;
    bool    in_place;  // the state is a view of the cache that the store writes
    bool    split;     // a second chain after a node forced onto the CPU
};

struct chain_io {
    ggml_tensor * x;
    ggml_tensor * w;
    ggml_tensor * cache;
    ggml_tensor * state_out;  // the store target when not in place
    ggml_tensor * y;
};

static void build_inputs(ggml_context * ctx, const test_case & tc, chain_io & io) {
    io.x         = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, tc.channels, tc.tokens, 1);
    io.w         = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, d_conv, tc.channels);
    io.cache     = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_win, tc.channels, 1);
    io.state_out = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, n_win, tc.channels, 1);
}

// the GDN conv of build_conv: concat, the conv-state store through a tail view, then the conv
static void build_chain(ggml_context * ctx, ggml_cgraph * gf, const test_case & tc, chain_io & io, ggml_tensor * x) {
    ggml_tensor * state = tc.in_place ?
                              ggml_view_3d(ctx, io.cache, n_win, tc.channels, 1, io.cache->nb[1], io.cache->nb[2], 0) :
                              io.cache;
    ggml_tensor * cc    = ggml_concat(ctx, state, ggml_transpose(ctx, x), 0);
    ggml_tensor * tail =
        ggml_view_3d(ctx, cc, n_win, tc.channels, 1, cc->nb[1], cc->nb[2], tc.tokens * ggml_element_size(cc));
    ggml_build_forward_expand(gf, ggml_cpy(ctx, tail, tc.in_place ? io.cache : io.state_out));

    io.y = ggml_silu(ctx, ggml_ssm_conv(ctx, cc, io.w));
    ggml_set_output(io.y);
    ggml_build_forward_expand(gf, io.y);
}

struct run_result {
    std::vector<float> y[2];
    std::vector<float> state[2];
};

static std::vector<float> read(const ggml_tensor * t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, ggml_nbytes(t));
    return v;
}

// on_gpu: through the scheduler with the inputs in a GPU buffer, else on the CPU backend alone
static run_result run(const test_case & tc, ggml_backend_t gpu, ggml_backend_t cpu, bool on_gpu) {
    const int n_chains = tc.split ? 2 : 1;

    ggml_init_params ip     = { ggml_tensor_overhead() * 16, nullptr, true };
    ggml_context *   ctx_in = ggml_init(ip);
    chain_io         io[2];
    for (int c = 0; c < n_chains; ++c) {
        build_inputs(ctx_in, tc, io[c]);
    }
    ggml_backend_buffer_t buf_in = ggml_backend_alloc_ctx_tensors(ctx_in, on_gpu ? gpu : cpu);

    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int c = 0; c < n_chains; ++c) {
        for (ggml_tensor * t : { io[c].x, io[c].w, io[c].cache, io[c].state_out }) {
            std::vector<float> v(ggml_nelements(t));
            for (float & f : v) {
                f = dist(rng);
            }
            ggml_backend_tensor_set(t, v.data(), 0, ggml_nbytes(t));
        }
    }

    ggml_init_params gp  = { ggml_tensor_overhead() * GGML_DEFAULT_GRAPH_SIZE + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(gp);
    ggml_cgraph *    gf  = ggml_new_graph(ctx);

    build_chain(ctx, gf, tc, io[0], io[0].x);
    ggml_tensor * on_cpu = nullptr;
    if (tc.split) {
        // the second chain's x goes through a CPU node, so the GPU work is cut in two splits
        on_cpu = ggml_scale(ctx, io[1].x, 1.0f);
        build_chain(ctx, gf, tc, io[1], on_cpu);
    }

    run_result r;
    if (on_gpu) {
        ggml_backend_t       backends[2] = { gpu, cpu };
        ggml_backend_sched_t sched = ggml_backend_sched_new(backends, nullptr, 2, GGML_DEFAULT_GRAPH_SIZE, false, true);
        if (on_cpu) {
            ggml_backend_sched_set_tensor_backend(sched, on_cpu, cpu);
        }
        GGML_ASSERT(ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS);
        ggml_backend_sched_synchronize(sched);
        for (int c = 0; c < n_chains; ++c) {
            r.y[c]     = read(io[c].y);
            r.state[c] = read(tc.in_place ? io[c].cache : io[c].state_out);
        }
        ggml_backend_sched_free(sched);
    } else {
        ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, cpu);
        GGML_ASSERT(ggml_backend_graph_compute(cpu, gf) == GGML_STATUS_SUCCESS);
        for (int c = 0; c < n_chains; ++c) {
            r.y[c]     = read(io[c].y);
            r.state[c] = read(tc.in_place ? io[c].cache : io[c].state_out);
        }
        ggml_backend_buffer_free(buf);
    }

    ggml_free(ctx);
    ggml_backend_buffer_free(buf_in);
    ggml_free(ctx_in);
    return r;
}

static double nmse(const std::vector<float> & ref, const std::vector<float> & got) {
    double err = 0.0;
    double nrm = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double d = (double) got[i] - ref[i];
        err += d * d;
        nrm += (double) ref[i] * ref[i];
    }
    return nrm > 0.0 ? err / nrm : err;
}

int main() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (dev == nullptr) {
        // unified-memory boards such as the DGX Spark report their GPU as integrated
        dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (dev == nullptr) {
        std::printf("no GPU device, skipping\n");
        return skip_return_code;
    }
    ggml_backend_t gpu = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
    GGML_ASSERT(gpu && cpu);
    std::printf("device: %s\n", ggml_backend_dev_name(dev));

    std::vector<test_case> cases;
    for (int64_t channels : { channel_block, 2 * channel_block }) {
        for (int64_t tokens : { direct_min_tokens - 1, direct_min_tokens, 4 * direct_min_tokens + 1 }) {
            cases.push_back({ channels, tokens, false, false });
            cases.push_back({ channels, tokens, true, false });
            cases.push_back({ channels, tokens, false, true });
        }
    }

    int n_fail = 0;
    for (const test_case & tc : cases) {
        const run_result ref   = run(tc, gpu, cpu, false);
        const run_result got   = run(tc, gpu, cpu, true);
        double           worst = 0.0;
        for (int c = 0; c < (tc.split ? 2 : 1); ++c) {
            worst = std::fmax(worst, nmse(ref.y[c], got.y[c]));
            worst = std::fmax(worst, nmse(ref.state[c], got.state[c]));
        }
        const bool ok = worst <= max_nmse;
        n_fail += !ok;
        std::printf("channels=%lld tokens=%lld in_place=%d split=%d nmse=%.3e %s\n", (long long) tc.channels,
                    (long long) tc.tokens, tc.in_place, tc.split, worst, ok ? "OK" : "FAIL");
    }

    ggml_backend_free(gpu);
    ggml_backend_free(cpu);
    std::printf("%d/%zu failed\n", n_fail, cases.size());
    return n_fail == 0 ? 0 : 1;
}
