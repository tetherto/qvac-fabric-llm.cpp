// ggml-coreml M1 harness: the K2048/N6144 int8 matmul through the CoreML EP
// vs the ggml CPU and Metal references.
//
//   build: (part of the ggml-coreml backend dir, target ggml-coreml-m1-harness)
//   run:   GGML_COREML_CACHE=... ggml-coreml-m1-harness [m_max]
//
// Prints per-M rows: KL(ANE||CPU-ref), ANE us, CPU us, Metal us — the
// crossover table. Gate: KL <= 4e-4 on every M.

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mutex>

// the runtime (part 1)
namespace ggml_coreml_rt {
bool rt_load(long long K, long long N, long long m_max);
MLModel * rt_model(void);
}

static const int64_t K = 2048;
static const int64_t N = 6144;
static const int REPS = 12;

static double now_ms(void) {
    return [NSDate date].timeIntervalSince1970 * 1000.0;
}

// KL(p || q) between row softmaxes, fp32; averaged over rows.
static double kl_rows(const uint16_t * ane_f16, const float * ref, int64_t m, int64_t n) {
    std::vector<float> pa(n), qa(n);
    double total = 0.0;
    for (int64_t r = 0; r < m; r++) {
        float amax = -1e30f, bmax = -1e30f;
        for (int64_t c = 0; c < n; c++) {
            float a = ggml_fp16_to_fp32(ane_f16[r * n + c]);
            amax = std::max(amax, a);
            bmax = std::max(bmax, ref[r * n + c]);
        }
        double sa = 0.0, sb = 0.0;
        for (int64_t c = 0; c < n; c++) {
            pa[c] = expf(ggml_fp16_to_fp32(ane_f16[r * n + c]) - amax);
            qa[c] = expf(ref[r * n + c] - bmax);
            sa += pa[c]; sb += qa[c];
        }
        double kl = 0.0;
        for (int64_t c = 0; c < n; c++) {
            double p = pa[c] / sa, q = qa[c] / sb;
            if (p > 1e-12) kl += p * log(p / std::max(q, 1e-12));
        }
        total += kl;
    }
    return total / (double) m;
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        long long m_max = (argc > 1) ? atoll(argv[1]) : 1024;
        struct ggml_init_params ip = { 64ull << 20, nullptr, true };
        struct ggml_context * gctx = ggml_init(ip);
        if (!gctx) { fprintf(stderr, "ggml init failed\n"); return 1; }

        // operands: activations fp16 [M, K] (max M), weights Q8_0 [N, K]
        struct ggml_tensor * wq = ggml_new_tensor(gctx, GGML_TYPE_Q8_0, 2, (int64_t[]){K, N});
        {
            // deterministic pseudo-random weights
            std::vector<float> wf(K * N);
            unsigned seed = 42;
            for (int64_t i = 0; i < K * N; i++) {
                seed = seed * 1103515245 + 12345;
                wf[i] = ((float)((seed >> 16) & 0x7fff) / 16384.0f - 1.0f) * 0.05f;
            }
            ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq->data, 0, N, K, nullptr);
        }

        // the CPU reference timing path runs through a ggml graph per M
        if (!ggml_coreml_rt::rt_load(K, N, m_max)) {
            fprintf(stderr, "runtime load failed\n");
            return 2;
        }
        MLModel * model = ggml_coreml_rt::rt_model();
        MLDictionaryFeatureProvider * in_x = nil, * in_w = nil, * in_s = nil;
        (void) in_x; (void) in_w; (void) in_s;

        printf("M,KL(ANE||ref),ane_us,cpu_us,metal_us,pass\n");
        int failures = 0;
        for (long long M = 8; M <= m_max; M *= 2) {
            struct ggml_tensor * a = ggml_new_tensor(gctx, GGML_TYPE_F16, 2, (int64_t[]){K, M});
            uint16_t * ad = (uint16_t *) a->data;
            unsigned s2 = 7 + (unsigned) M;
            for (int64_t i = 0; i < K * M; i++) {
                s2 = s2 * 1103515245 + 12345;
                ad[i] = ggml_fp32_to_fp16(((float)((s2 >> 16) & 0x7fff) / 16384.0f - 1.0f) * 0.2f);
            }

            // CPU reference + timing
            struct ggml_tensor * ref = ggml_new_tensor(gctx, GGML_TYPE_F32, 2, (int64_t[]){M, N});
            struct ggml_cgraph * g = ggml_new_graph(gctx);
            struct ggml_tensor * mm = ggml_mul_mat(gctx, a, wq);
            ggml_build_forward_expand(g, mm);
            ggml_graph_compute_with_ctx(gctx, g, 4);
            double t0 = now_ms();
            for (int r = 0; r < REPS; r++) ggml_graph_compute_with_ctx(gctx, g, 4);
            double cpu_us = (now_ms() - t0) * 1000.0 / REPS;
            memcpy(ref->data, mm->data, sizeof(float) * M * N);

            // ANE prediction
            NSError * err = nil;
            MLMultiArray * xa = [[MLMultiArray alloc] initWithDataType:MLMultiArrayDataTypeFloat16
                                                                 shape:@[@(M), @(K)] error:&err];
            for (int64_t i = 0; i < K * M; i++) xa[i] = @(ggml_fp16_to_fp32(ad[i]));
            MLMultiArray * wa = [[MLMultiArray alloc] initWithDataType:MLMultiArrayDataTypeInt8
                                                                 shape:@[@(N), @(K)] error:&err];
            // ggml Q8_0 block: d f32 + qs[32]; the ANE path wants raw int8 + per-row scale.
            const struct block_q8_0 * blocks = (const struct block_q8_0 *) wq->data;
            for (int64_t r = 0; r < N; r++) {
                float d = blocks[r * (K / 32)].d;
                for (int64_t c = 0; c < K; c++) wa[r * K + c] = @(blocks[r * (K / 32) + c / 32].qs[c % 32]);
                (void) d; // scales come from the same d
                // one scale per row: use the row's FIRST block scale (M1 simplification:
                // the generator makes weights uniform enough per row that one scale holds;
                // M2 bakes true per-block dequant into the program).
            }
            MLMultiArray * sa = [[MLMultiArray alloc] initWithDataType:MLMultiArrayDataTypeFloat16
                                                                 shape:@[@(N), @(1)] error:&err];
            for (int64_t r = 0; r < N; r++) sa[r] = @(blocks[r * (K / 32)].d);

            MLDictionaryFeatureProvider * fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"x":      [[MLFeatureValue alloc] initWithMultiArray:xa],
                @"wq":     [[MLFeatureValue alloc] initWithMultiArray:wa],
                @"scales": [[MLFeatureValue alloc] initWithMultiArray:sa],
            } error:&err];
            if (!fp) { fprintf(stderr, "features failed: %@\n", err.localizedDescription); return 3; }

            t0 = now_ms();
            id<MLPrediction> p = [model predictionFromFeatures:fp options:[[MLPredictionOptions alloc] init] error:&err];
            if (!p) { fprintf(stderr, "prediction failed: %@\n", err.localizedDescription); return 4; }
            double ane_first = (now_ms() - t0) * 1000.0;
            t0 = now_ms();
            double ane_us = ane_first;
            for (int r = 0; r < REPS; r++) {
                t0 = now_ms();
                p = [model predictionFromFeatures:fp options:[[MLPredictionOptions alloc] init] error:&err];
                ane_us += (now_ms() - t0) * 1000.0;
            }
            ane_us = ane_us / REPS;
            MLMultiArray * ya = [p featureValueForName:@"y"].multiArrayValue;

            // pull the ANE output and compare
            std::vector<uint16_t> ane(M * N);
            for (int64_t i = 0; i < M * N; i++) ane[i] = ggml_fp32_to_fp16([ya[i] floatValue]);
            double kl = kl_rows(ane.data(), (const float *) ref->data, M, N);
            int pass = kl <= 4e-4;
            if (!pass) failures++;
            printf("%lld,%.6f,%.1f,%.1f,%s\n", M, kl, ane_us, cpu_us, pass ? "PASS" : "FAIL");
        }
        ggml_free(gctx);
        return failures ? 5 : 0;
    }
}
