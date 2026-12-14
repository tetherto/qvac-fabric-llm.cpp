// Runs a real ggml graph (Q8_0 weights x F32 activations) through the CoreML
// backend with ggml_backend_graph_compute and checks the result against an
// fp32 reference built from the dequantized weights.
//
// Needs a CoreML program for the shape: set GGML_COREML_TEMPLATES to a
// directory produced by ggml/src/ggml-coreml/derive-templates.py. Without a
// program the backend does not claim the op and the test exits 77 (skipped).
//
// usage: test-coreml-matmul [K N M]   (default 2048 6144 256)
//        M above 2048 exercises the chunked path.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-coreml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <chrono>
#include <vector>

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t g_lcg = 0x9e3779b97f4a7c15ull;
static float lcg_unit() {  // uniform in [-1, 1)
    g_lcg = g_lcg * 6364136223846793005ull + 1442695040888963407ull;
    return (float) ((g_lcg >> 40) & 0xffffff) / (float) (1 << 23) - 1.0f;
}

// KL(softmax(ref) || softmax(out)) for one row, in double.
static double row_kl(const float * ref, const float * out, int64_t n) {
    double mr = -1e300, mo = -1e300;
    for (int64_t i = 0; i < n; i++) { mr = std::max(mr, (double) ref[i]); mo = std::max(mo, (double) out[i]); }
    double zr = 0, zo = 0;
    for (int64_t i = 0; i < n; i++) { zr += std::exp(ref[i] - mr); zo += std::exp(out[i] - mo); }
    double kl = 0;
    for (int64_t i = 0; i < n; i++) {
        const double p = std::exp(ref[i] - mr) / zr;
        const double q = std::exp(out[i] - mo) / zo;
        if (p > 0) kl += p * (std::log(p) - std::log(std::max(q, 1e-300)));
    }
    return kl;
}

int main(int argc, char ** argv) {
    const int64_t K = argc > 3 ? atoll(argv[1]) : 2048;
    const int64_t N = argc > 3 ? atoll(argv[2]) : 6144;
    const int64_t M = argc > 3 ? atoll(argv[3]) : 256;

    ggml_backend_t backend = ggml_backend_coreml_init(nullptr);
    if (backend == nullptr) { std::printf("FAIL: backend init\n"); return 1; }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(ggml_backend_coreml_reg(), 0);

    struct ggml_init_params ip = { /*mem_size*/ 4 << 20, /*mem_buffer*/ nullptr, /*no_alloc*/ true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * w = ggml_new_tensor_2d(ctx, GGML_TYPE_Q8_0, K, N);
    struct ggml_tensor * x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, M);
    struct ggml_tensor * y = ggml_mul_mat(ctx, w, x);

    ggml_backend_coreml_set_min_m(8);
    if (!ggml_backend_dev_supports_op(dev, y)) {
        std::printf("SKIP: no CoreML program for K=%lld N=%lld M=%lld (set GGML_COREML_TEMPLATES)\n",
                    (long long) K, (long long) N, (long long) M);
        return 77;
    }

    struct ggml_cgraph * graph = ggml_new_graph(ctx);
    ggml_build_forward_expand(graph, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) { std::printf("FAIL: tensor allocation\n"); return 1; }

    // Deterministic fixture: weights ~ U(-0.1, 0.1), activations ~ U(-1, 1).
    std::vector<float> wf((size_t) (K * N)), xf((size_t) (K * M));
    for (float & v : wf) v = 0.1f * lcg_unit();
    for (float & v : xf) v = lcg_unit();
    std::vector<uint8_t> wq(ggml_nbytes(w));
    ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq.data(), 0, N, K, nullptr);
    ggml_backend_tensor_set(w, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(x, xf.data(), 0, xf.size() * sizeof(float));
    // Sentinel so an op that writes nothing cannot pass.
    std::vector<float> sentinel((size_t) (N * M), NAN);
    ggml_backend_tensor_set(y, sentinel.data(), 0, sentinel.size() * sizeof(float));

    // First call: compiles the program and dequantizes the weights.
    double t0 = now_ms();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) {
        std::printf("FAIL: graph_compute returned an error\n");
        return 1;
    }
    const double first_ms = now_ms() - t0;
    std::vector<float> out((size_t) (N * M));
    ggml_backend_tensor_get(y, out.data(), 0, out.size() * sizeof(float));

    // Reference on sampled rows: fp32 dot products over the dequantized weights.
    std::vector<float> wd((size_t) (K * N));
    const struct ggml_type_traits * tt = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (int64_t n = 0; n < N; n++) tt->to_float(wq.data() + n * w->nb[1], &wd[(size_t) (n * K)], K);

    std::vector<int64_t> rows = {0, 1, 2, M / 2, M - 2, M - 1};
    if (M > 2048) { rows.push_back(2047); rows.push_back(2048); rows.push_back(2049); }
    std::sort(rows.begin(), rows.end());
    rows.erase(std::unique(rows.begin(), rows.end()), rows.end());

    int failures = 0;
    double worst_rel = 0, worst_kl = 0;
    for (int64_t m : rows) {
        if (m < 0 || m >= M) continue;
        std::vector<float> ref((size_t) N);
        double ref_max = 0;
        for (int64_t n = 0; n < N; n++) {
            double acc = 0;
            for (int64_t k = 0; k < K; k++) acc += (double) xf[(size_t) (m * K + k)] * (double) wd[(size_t) (n * K + k)];
            ref[(size_t) n] = (float) acc;
            ref_max = std::max(ref_max, std::fabs(acc));
        }
        const float * got = &out[(size_t) (m * N)];
        double max_err = 0;
        bool finite = true;
        for (int64_t n = 0; n < N; n++) {
            if (!std::isfinite(got[n])) { finite = false; break; }
            max_err = std::max(max_err, (double) std::fabs(got[n] - ref[(size_t) n]));
        }
        if (!finite) { std::printf("FAIL row %lld: non-finite or unwritten output\n", (long long) m); failures++; continue; }
        const double rel = max_err / std::max(ref_max, 1e-12);
        const double kl = row_kl(ref.data(), got, N);
        worst_rel = std::max(worst_rel, rel);
        worst_kl = std::max(worst_kl, kl);
        const bool ok = rel <= 5e-3 && kl <= 4e-4;
        std::printf("row %5lld  max_abs_err/max|ref| %.3e  kl %.3e  %s\n", (long long) m, rel, kl, ok ? "ok" : "FAIL");
        if (!ok) failures++;
    }
    std::printf("K=%lld N=%lld M=%lld  worst rel %.3e  worst kl %.3e  %s\n",
                (long long) K, (long long) N, (long long) M, worst_rel, worst_kl, failures ? "FAIL" : "PASS");

    // Warm call (program loaded, weights cached) and, with
    // GGML_COREML_TEST_TIMING=1, the same graph on the ggml CPU backend.
    t0 = now_ms();
    if (ggml_backend_graph_compute(backend, graph) != GGML_STATUS_SUCCESS) { std::printf("FAIL: warm graph_compute\n"); failures++; }
    const double warm_ms = now_ms() - t0;
    std::printf("graph_compute: first %.1f ms, warm %.1f ms\n", first_ms, warm_ms);
    if (getenv("GGML_COREML_TEST_TIMING")) {
        ggml_backend_t cpu = ggml_backend_cpu_init();
        struct ggml_context * cctx = ggml_init(ip);
        struct ggml_tensor * cw = ggml_new_tensor_2d(cctx, GGML_TYPE_Q8_0, K, N);
        struct ggml_tensor * cx = ggml_new_tensor_2d(cctx, GGML_TYPE_F32, K, M);
        struct ggml_tensor * cy = ggml_mul_mat(cctx, cw, cx);
        struct ggml_cgraph * cg = ggml_new_graph(cctx);
        ggml_build_forward_expand(cg, cy);
        ggml_backend_buffer_t cbuf = ggml_backend_alloc_ctx_tensors(cctx, cpu);
        ggml_backend_tensor_set(cw, wq.data(), 0, wq.size());
        ggml_backend_tensor_set(cx, xf.data(), 0, xf.size() * sizeof(float));
        ggml_backend_graph_compute(cpu, cg);   // warm
        t0 = now_ms();
        ggml_backend_graph_compute(cpu, cg);
        std::printf("ggml CPU backend, same graph: %.1f ms\n", now_ms() - t0);
        ggml_backend_buffer_free(cbuf);
        ggml_free(cctx);
        ggml_backend_free(cpu);
    }

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    ggml_backend_free(backend);
    return failures ? 1 : 0;
}
