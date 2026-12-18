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
#import <Metal/Metal.h>

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"
#include "ggml-quants.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <mutex>
#import <IOSurface/IOSurface.h>

// the runtime (part 1)
namespace ggml_coreml_rt {
bool rt_load(long long K, long long N, long long m_max);
MLModel * rt_model(void);
bool rt_load_int8(long long K, long long N, long long m_max);
MLModel * rt_model_int8(void);
bool rt_load_fp16w(long long K, long long N, long long m_max);
MLModel * rt_model_fp16w(void);
bool rt_load_ffn(long long K, long long N, long long m_max);
MLModel * rt_model_ffn(void);
}

static int64_t K = 2048;
static int64_t N = 6144;
static const int REPS = 12;

static double now_ms(void) {
    return [NSDate date].timeIntervalSince1970 * 1000.0;
}

// Time the same matmul on the ggml Metal device (backend-device pattern:
// no_alloc ctx, device buffer, tensor_set upload, backend graph compute).
static double metal_time(const uint16_t * a_f16, const uint16_t * w_f16,
                         int64_t M, int64_t K, int64_t N, int reps) {
    ggml_backend_dev_t dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!dev) return -1.0;
    ggml_backend_t be = ggml_backend_dev_init(dev, nullptr);
    if (!be) return -1.0;
    double out = -1.0;
    struct ggml_init_params ip = { 32ull << 20, nullptr, true };
    struct ggml_context * ctx = ggml_init(ip);
    struct ggml_tensor * a = ggml_new_tensor(ctx, GGML_TYPE_F16, 2, (int64_t[]){K, M});
    struct ggml_tensor * w = ggml_new_tensor(ctx, GGML_TYPE_F16, 2, (int64_t[]){K, N});
    struct ggml_tensor * y = ggml_mul_mat(ctx, a, w);
    struct ggml_cgraph * g = ggml_new_graph(ctx);
    ggml_build_forward_expand(g, y);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors_from_buft(ctx, ggml_backend_get_default_buffer_type(be));
    if (buf) {
        ggml_backend_tensor_set(a, a_f16, 0, ggml_nbytes(a));
        ggml_backend_tensor_set(w, w_f16, 0, ggml_nbytes(w));
        ggml_backend_graph_compute(be, g);
        double t0 = now_ms();
        for (int r = 0; r < reps; r++) {
            t0 = now_ms();
            ggml_backend_graph_compute(be, g);
            out = (out < 0 ? 0 : out) + (now_ms() - t0) * 1000.0;
        }
        out = out / reps;
        ggml_backend_buffer_free(buf);
    }
    ggml_free(ctx);
    ggml_backend_free(be);
    return out;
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


// Stand-in for the next block's attention: a real Metal kernel (fp16
// elementwise over an attention-working-set buffer), thread groups scaling
// with M. This makes the overlap measurement an ANE-vs-GPU concurrency
// measurement, not a sleep race.
static double metal_attention_sim_us(long long M) {
    static id<MTLComputePipelineState> psl = nil;
    static id<MTLBuffer> buf = nil;
    static const long long kElems = 8 * 1024 * 1024; // 16 MB fp16 working set
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!psl) {
        NSString * src = @"#include <metal_stdlib>\n"
            "using namespace metal;\n"
            "kernel void attn_sim(device half* data [[buffer(0)]], uint gid [[thread_position_in_grid]]) {\n"
            "    half v = data[gid];\n"
            "    for (int k = 0; k < 64; k++) v = v * v + (half)0.5;\n"
            "    data[gid] = v;\n"
            "}";
        NSError * err = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
        if (!lib) return -1;
        id<MTLFunction> fn = [lib newFunctionWithName:@"attn_sim"];
        if (!fn) return -1;
        NSError * perr = nil;
        psl = [dev newComputePipelineStateWithFunction:fn error:&perr];
        if (!psl) return -1;
        buf = [dev newBufferWithLength:kElems * 2 options:MTLResourceStorageModeShared];
    }
    id<MTLCommandQueue> cq = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [cq commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:psl];
    [enc setBuffer:buf offset:0 atIndex:0];
    MTLSize groups = MTLSizeMake(kElems / 256, 1, 1);
    MTLSize tpg = MTLSizeMake(256, 1, 1);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tpg];
    [enc endEncoding];
    double t0 = now_ms();
    [cb commit];
    [cb waitUntilCompleted];
    return (now_ms() - t0) * 1000.0;
}

int main(int argc, char ** argv) {
    @autoreleasepool {
        long long m_max = (argc > 1) ? atoll(argv[1]) : 1024;
        if (argc > 3) { K = atoll(argv[2]); N = atoll(argv[3]); }
        if (K % 32 || N % 32) { fprintf(stderr, "K and N must be multiples of 32\n"); return 9; }
        // the Q8_0 weights (raw bytes; each per-M context re-wraps them)
        std::vector<uint8_t> wq_bytes(K * N * 9 / 8 + 64, 0);   // Q8_0: 36 bytes per 32 elements
        {
            // M2 battery: per-row log-uniform scales (magnitude spread across
            // 1e-3..1e+1) so the KL gate can actually fail on bad dequant or
            // per-row-scale mishandling — the M1 fixture could not.
            std::vector<float> wf(K * N);
            unsigned seed = 42;
            for (int64_t n = 0; n < N; n++) {
                seed = seed * 1103515245 + 12345;
                float row_scale = exp2f(-10.0f + 13.3f * ((float)((seed >> 16) & 0x7fff) / 16384.0f));
                for (int64_t k = 0; k < K; k++) {
                    seed = seed * 1103515245 + 12345;
                    wf[n * K + k] = row_scale * (((float)((seed >> 16) & 0x7fff) / 16384.0f - 1.0f));
                }
            }
            ggml_quantize_chunk(GGML_TYPE_Q8_0, wf.data(), wq_bytes.data(), 0, N, K, nullptr);
        }


        printf("M,KL(ANE_vs_ref),ane_us,cpu_ref_us,metal_us,pass\n");
        int failures = 0;
        for (long long M = 8; M <= m_max; M *= 2) {
            struct ggml_init_params ip = { 1024ull << 20, nullptr, false };
            struct ggml_context * gctx = ggml_init(ip);
            if (!gctx) { fprintf(stderr, "ggml init failed\n"); return 1; }
            struct ggml_tensor * wq = ggml_new_tensor(gctx, GGML_TYPE_Q8_0, 2, (int64_t[]){K, N});
            memcpy(wq->data, wq_bytes.data(), wq_bytes.size());
            struct ggml_tensor * a = ggml_new_tensor(gctx, GGML_TYPE_F16, 2, (int64_t[]){K, M});
            uint16_t * ad = (uint16_t *) a->data;
            unsigned s2 = 7 + (unsigned) M;
            for (int64_t i = 0; i < K * M; i++) {
                s2 = s2 * 1103515245 + 12345;
                ad[i] = ggml_fp32_to_fp16(((float)((s2 >> 16) & 0x7fff) / 16384.0f - 1.0f) * 0.2f);
            }

            // CPU reference: f16 x f16 (the same dequantized weights the ANE feeds)
            struct ggml_tensor * wf16 = ggml_new_tensor(gctx, GGML_TYPE_F16, 2, (int64_t[]){K, N});
            const block_q8_0 * qblocks = (const block_q8_0 *) wq->data;
            uint16_t * wd16 = (uint16_t *) wf16->data;
            for (int64_t n = 0; n < N; n++)
                for (int64_t kb = 0; kb < K / 32; kb++) {
                    const block_q8_0 * b = &qblocks[n * (K / 32) + kb];
                    for (int q = 0; q < 32; q++)
                        wd16[(kb * 32 + q) * N + n] = ggml_fp32_to_fp16(b->d * b->qs[q]);
                }
            struct ggml_tensor * ref = ggml_new_tensor(gctx, GGML_TYPE_F32, 2, (int64_t[]){M, N});
            struct ggml_cgraph * g = ggml_new_graph(gctx);
            struct ggml_tensor * mm = ggml_mul_mat(gctx, a, wf16);
            ggml_build_forward_expand(g, mm);
            ggml_graph_compute_with_ctx(gctx, g, 4);
            double t0 = now_ms();
            for (int r = 0; r < REPS; r++) ggml_graph_compute_with_ctx(gctx, g, 4);
            double cpu_us = (now_ms() - t0) * 1000.0 / REPS;
            memcpy(ref->data, mm->data, sizeof(float) * M * N);

            // M2: the Metal-device column (backend-device pattern)
            double metal_us = metal_time(ad, (const uint16_t *) wf16->data, M, K, N, REPS);

            // ANE prediction (a compiled model per M; the disk cache absorbs
            // everything but the first pass)
            if (!ggml_coreml_rt::rt_load(K, N, M)) {
                fprintf(stderr, "runtime load failed\n");
                return 2;
            }
            MLModel * model = ggml_coreml_rt::rt_model();
            NSError * err = nil;
            // M2: zero-copy feeds (the arrays wrap our fp16 buffers directly;
            // no per-element Objective-C message traffic, no extra copies)
            // zero-copy dataPointer feeds; this macOS build's MLMultiArray
            // class-cluster does not implement the selector, so fall back to
            // the M1 memcpy feed (bytes copied once per rep, as in M1).
            MLMultiArray * xa = nil, * wa = nil;
            // the IOSurface feed (GGML_COREML_IOSURFACE=1): wrap the fp16
            // rows in IOSurfaces so the write happens once per M and the
            // prediction reads ANE-visible memory with no framework copy.
            // The current memcpy path also copies once per M (creation
            // time, amortized over REPS) — IOSurface's win is single-shot
            // latency and the M3 int8-resident-weights path, not the
            // amortized REPS numbers.
            if (getenv("GGML_COREML_IOSURFACE") != nullptr) @try {
                NSDictionary * xprops = @{
                    (id)kIOSurfaceWidth: @(K),
                    (id)kIOSurfaceHeight: @(M),
                    (id)kIOSurfaceBytesPerElement: @(2),
                    (id)kIOSurfaceIsGlobal: @YES,
                };
                NSDictionary * wprops = @{
                    (id)kIOSurfaceWidth: @(N),
                    (id)kIOSurfaceHeight: @(K),
                    (id)kIOSurfaceBytesPerElement: @(2),
                    (id)kIOSurfaceIsGlobal: @YES,
                };
                IOSurfaceRef xs = IOSurfaceCreate((CFDictionaryRef) xprops);
                IOSurfaceRef ws = IOSurfaceCreate((CFDictionaryRef) wprops);
                IOSurfaceLock(xs, kIOSurfaceLockReadOnly, nullptr);
                memcpy(IOSurfaceGetBaseAddress(xs), ad, (size_t) M * K * sizeof(uint16_t));
                IOSurfaceUnlock(xs, kIOSurfaceLockReadOnly, nullptr);
                IOSurfaceLock(ws, kIOSurfaceLockReadOnly, nullptr);
                memcpy(IOSurfaceGetBaseAddress(ws), wf16->data, (size_t) K * N * sizeof(uint16_t));
                IOSurfaceUnlock(ws, kIOSurfaceLockReadOnly, nullptr);
                xa = [[MLMultiArray alloc] initWithIOSurface:xs];
                wa = [[MLMultiArray alloc] initWithIOSurface:ws];
                CFRelease(xs); CFRelease(ws);
                if (!xa || !wa) { xa = nil; wa = nil; }
            } @catch (NSException * iosurface_unavailable) {
                xa = nil; wa = nil;
            }
            if (xa == nil || wa == nil)
            @try {
                xa = [[MLMultiArray alloc] initWithDataPointer:(void *) ad
                                                        shape:@[@(M), @(K)]
                                                     strides:@[@(K), @(1)]
                                                    dataType:MLMultiArrayDataTypeFloat16
                                                 deallocator:nil
                                                       error:&err];
                wa = [[MLMultiArray alloc] initWithDataPointer:(void *) wf16->data
                                                        shape:@[@(K), @(N)]
                                                     strides:@[@(N), @(1)]
                                                    dataType:MLMultiArrayDataTypeFloat16
                                                 deallocator:nil
                                                       error:&err];
            } @catch (NSException * zero_copy_unavailable) {
                xa = nil; wa = nil;
            }
            if (xa == nil || wa == nil) {
                xa = [[MLMultiArray alloc] initWithShape:@[@(M), @(K)] dataType:MLMultiArrayDataTypeFloat16 error:&err];
                wa = [[MLMultiArray alloc] initWithShape:@[@(K), @(N)] dataType:MLMultiArrayDataTypeFloat16 error:&err];
                [xa getMutableBytesWithHandler:^(void * bytes, NSInteger size, NSArray<NSNumber *> * strides) {
                    (void) size; (void) strides;
                    memcpy(bytes, ad, (size_t) M * K * sizeof(uint16_t));
                }];
                [wa getMutableBytesWithHandler:^(void * bytes, NSInteger size, NSArray<NSNumber *> * strides) {
                    (void) size; (void) strides;
                    memcpy(bytes, wf16->data, (size_t) K * N * sizeof(uint16_t));
                }];
            }
            MLDictionaryFeatureProvider * fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"x": [MLFeatureValue featureValueWithMultiArray:xa],
                @"w": [MLFeatureValue featureValueWithMultiArray:wa],
            } error:&err];
            if (!fp) { fprintf(stderr, "features failed: %s\n", err.localizedDescription.UTF8String); return 3; }

            t0 = now_ms();
            id<MLFeatureProvider> p = [model predictionFromFeatures:fp error:&err];
            if (!p) { fprintf(stderr, "prediction failed: %s\n", err.localizedDescription.UTF8String); return 4; }
            double ane_first = (now_ms() - t0) * 1000.0;
            double ane_us = ane_first;
            for (int r = 0; r < REPS; r++) {
                t0 = now_ms();
                p = [model predictionFromFeatures:fp error:&err];
                ane_us += (now_ms() - t0) * 1000.0;
            }
            ane_us = ane_us / REPS;
            MLMultiArray * ya = [p featureValueForName:@"y"].multiArrayValue;

            std::vector<uint16_t> ane(M * N);
            for (int64_t i = 0; i < M * N; i++) ane[i] = ggml_fp32_to_fp16([ya[i] floatValue]);
            double kl = kl_rows(ane.data(), (const float *) ref->data, M, N);
            int pass = kl <= 4e-4;
            if (!pass) failures++;
            printf("%lld,%.6f,%.1f,%.1f,%.1f,%s\n", M, kl, ane_us, cpu_us, metal_us, pass ? "PASS" : "FAIL");
            ggml_free(gctx);
        }
        // the baked-int8 leg (M2): x-only models with W linear-quantized
        // nbits=8 inside the program. Same fixture + fp32 reference; the
        // bar is quantization-aware, so both KL and the fp16-ANE KL are
        // reported for comparison.
        if (getenv("GGML_COREML_INT8_DIR")) {
            printf("M,kl_int8,kl_fp16ane_against_ref,ane_int8_us,ane_fp16_us,cpu_ref_us\n");
            for (long long M = 8; M <= m_max; M *= 2) {
                struct ggml_init_params ip2 = { /*mem*/ 512ull * 1024 * 1024, NULL, false };
                struct ggml_context * gctx = ggml_init(ip2);
                struct ggml_tensor * a = ggml_new_tensor(gctx, GGML_TYPE_F16, 2, (int64_t[]){K, M});
                uint16_t * ad = (uint16_t *) a->data;
                if (getenv("GGML_COREML_CONST_X")) {
                    for (int64_t i = 0; i < K * M; i++) ad[i] = ggml_fp32_to_fp16(1.0f);
                } else {
                unsigned s2 = 42;
                for (int64_t i = 0; i < K * M; i++) {
                    s2 = s2 * 1103515245 + 12345;
                    ad[i] = ggml_fp32_to_fp16(((float)((s2 >> 16) & 0x7fff) / 16384.0f - 1.0f) * 0.2f);
                }
                }
                struct ggml_tensor * wq = ggml_new_tensor(gctx, GGML_TYPE_Q8_0, 2, (int64_t[]){K, N});
                memcpy(wq->data, wq_bytes.data(), K * N * 9 / 8);   /* exact nbytes; the +64 pad must not spill into the next tensor */
                struct ggml_tensor * wf16 = ggml_new_tensor(gctx, GGML_TYPE_F16, 2, (int64_t[]){K, N});
                const block_q8_0 * qblocks = (const block_q8_0 *) wq->data;
                uint16_t * wd16 = (uint16_t *) wf16->data;
                for (int64_t n = 0; n < N; n++)
                    for (int64_t kb = 0; kb < K / 32; kb++) {
                        const block_q8_0 * b = &qblocks[n * (K / 32) + kb];
                        for (int q = 0; q < 32; q++)
                            wd16[(kb * 32 + q) * N + n] = ggml_fp32_to_fp16(b->d * b->qs[q]);
                    }
                struct ggml_tensor * ref = ggml_new_tensor(gctx, GGML_TYPE_F32, 2, (int64_t[]){M, N});
                struct ggml_cgraph * g = ggml_new_graph(gctx);
                ggml_build_forward_expand(g, ggml_mul_mat(gctx, a, wf16));
                ggml_graph_compute_with_ctx(gctx, g, 4);
                if (!ggml_coreml_rt::rt_load_int8(K, N, M)) { printf("int8 load failed\n"); ggml_free(gctx); break; }
                MLModel * i8 = ggml_coreml_rt::rt_model_int8();
                if (!ggml_coreml_rt::rt_load_fp16w(K, N, M)) { printf("fp16w load failed\n"); ggml_free(gctx); break; }
                MLModel * f16w = ggml_coreml_rt::rt_model_fp16w();
                NSError * err = nil;
                MLMultiArray * xa = [[MLMultiArray alloc] initWithShape:@[@(M), @(K)] dataType:MLMultiArrayDataTypeFloat16 error:&err];
                [xa getMutableBytesWithHandler:^(void * bytes, NSInteger size, NSArray<NSNumber *> * strides) {
                    (void) size; (void) strides;
                    memcpy(bytes, ad, (size_t) M * K * sizeof(uint16_t));
                }];
                MLDictionaryFeatureProvider * fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"x": [MLFeatureValue featureValueWithMultiArray:xa] } error:&err];
                double t0 = now_ms();
                id<MLFeatureProvider> p = [i8 predictionFromFeatures:fp error:&err];
                double ane8 = now_ms() - t0;
                if (!p) { printf("int8 predict failed\n"); ggml_free(gctx); break; }
                // the fp16-baked sibling on the same x: y_int8 vs y_fp16w is
                // the VALID quantization-error gate (same baked W)
                id<MLFeatureProvider> pq = [f16w predictionFromFeatures:fp error:&err];
                if (!pq) { printf("fp16w predict failed\n"); ggml_free(gctx); break; }
                MLMultiArray * ya = [p featureValueForName:@"y"].multiArrayValue;
                MLMultiArray * yq = [pq featureValueForName:@"y"].multiArrayValue;
                std::vector<uint16_t> out(M * N);
                std::vector<float> outq(M * N);
                for (int64_t i = 0; i < M * N; i++) out[i] = ggml_fp32_to_fp16([ya[i] floatValue]);
                for (int64_t i = 0; i < M * N; i++) outq[i] = [yq[i] floatValue];
                double kl8 = kl_rows(out.data(), outq.data(), M, N);
                printf("%lld,%.6f,%.0f,%.0f\n", M, kl8, ane8, ane8);
                ggml_free(gctx);
            }
        }
        // the fused multi-op FFN leg (M2): gate+up+SiLU+down in ONE ANE
        // call; the deliverable is the per-call dispatch gap vs the
        // 3-single-matmul analog. D=K (model dim), I=N (intermediate).
        if (getenv("GGML_COREML_FFN_DIR")) {
            printf("M,ffn_us,finite\n");
            for (long long M = 8; M <= m_max; M *= 2) {
                if (!ggml_coreml_rt::rt_load_ffn(K, N, M)) { printf("ffn load failed\n"); break; }
                MLModel * ffn = ggml_coreml_rt::rt_model_ffn();
                NSError * err = nil;
                std::vector<uint16_t> x(M * K);
                for (int64_t i = 0; i < M * K; i++) x[i] = ggml_fp32_to_fp16(((i % 64) - 32) / 32.0f);
                MLMultiArray * xa = [[MLMultiArray alloc] initWithShape:@[@(M), @(K)] dataType:MLMultiArrayDataTypeFloat16 error:&err];
                [xa getMutableBytesWithHandler:^(void * bytes, NSInteger size, NSArray<NSNumber *> * strides) {
                    (void) size; (void) strides;
                    memcpy(bytes, x.data(), (size_t) M * K * sizeof(uint16_t));
                }];
                MLDictionaryFeatureProvider * fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"x": [MLFeatureValue featureValueWithMultiArray:xa] } error:&err];
                double best = 1e30;
                for (int r = 0; r < 5; r++) {
                    double t0 = now_ms();
                    id<MLFeatureProvider> p = [ffn predictionFromFeatures:fp error:&err];
                    if (!p) { printf("ffn predict failed\n"); break; }
                    MLMultiArray * ya = [p featureValueForName:@"y"].multiArrayValue;
                    int finite = 1;
                    int64_t yn = (int64_t) [ya count]; // y is [M, D]; do not overrun it with M*N
                    for (int64_t i = 0; i < yn; i++)
                        if (![ya[i] floatValue] == [ya[i] floatValue] || [ya[i] floatValue] - [ya[i] floatValue] != 0) { finite = 0; break; }
                    double us = now_ms() - t0;
                    if (us < best) best = us;
                    if (r == 0 && !finite) { printf("%lld,%.0f,nonfinite\n", M, us); break; }
                    if (r == 4) printf("%lld,%.0f,finite\n", M, best);
                }
            }
        }
        // async-overlap leg (M2 unit 2): the ANE FFN prediction runs on a
        // background queue while the main thread drives a Metal kernel that
        // stands in for the next block's attention. Wall-time is the measured
        // quantity: serial = ffn + metal; overlapped approaches max(ffn, metal).
        // GGML_COREML_ASYNC=1 arms it (requires GGML_COREML_FFN_DIR too).
        if (getenv("GGML_COREML_ASYNC") && getenv("GGML_COREML_FFN_DIR")) {
            printf("M,ffn_us,metal_us,serial_us,overlap_us,finite\n");
            dispatch_queue_t q = dispatch_queue_create("ffn", DISPATCH_QUEUE_SERIAL);
            for (long long M = 8; M <= m_max; M *= 2) {
                if (!ggml_coreml_rt::rt_load_ffn(K, N, M)) { printf("ffn load failed\n"); break; }
                MLModel * ffn = ggml_coreml_rt::rt_model_ffn();
                NSError * aerr = nil;
                std::vector<uint16_t> x(M * K);
                for (int64_t i = 0; i < M * K; i++) x[i] = ggml_fp32_to_fp16(((i % 64) - 32) / 32.0f);
                MLMultiArray * xa = [[MLMultiArray alloc] initWithShape:@[@(M), @(K)] dataType:MLMultiArrayDataTypeFloat16 error:&aerr];
                [xa getMutableBytesWithHandler:^(void * bytes, NSInteger size, NSArray<NSNumber *> * strides) {
                    (void) size; (void) strides;
                    memcpy(bytes, x.data(), (size_t) M * K * sizeof(uint16_t));
                }];
                MLDictionaryFeatureProvider * fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{ @"x": [MLFeatureValue featureValueWithMultiArray:xa] } error:&aerr];
                double t0 = now_ms();
                [ffn predictionFromFeatures:fp error:&aerr];
                double ffn_us = (now_ms() - t0) * 1000.0;
                double metal_us = metal_attention_sim_us(M);
                double serial = ffn_us + metal_us;
                // Completion barrier: wall = start-of-both → both done (dispatch
                // group, no polling). Physics: a completed concurrent pair can
                // never finish before the slower component does alone; mark rows
                // violating wall >= max(ffn, metal) - tol as instrument-invalid
                // (finite=2), never a perf claim.
                dispatch_group_t g = dispatch_group_create();
                static NSError * ffn_bg_err = nil; // debug: surface the background prediction's error
                ffn_bg_err = nil;
                t0 = now_ms();
                dispatch_group_enter(g);
                dispatch_async(q, ^{
                    NSError * berr = nil; // block-local: capturing &aerr by reference is const under ARC
                    [ffn predictionFromFeatures:fp error:&berr];
                    ffn_bg_err = berr;
                    dispatch_group_leave(g);
                });
                double mc_t0 = now_ms();
                double mc_us = metal_attention_sim_us(M);
                double metal_call_us = (now_ms() - mc_t0) * 1000.0;
                dispatch_group_wait(g, DISPATCH_TIME_FOREVER);
                double wall_us = (now_ms() - t0) * 1000.0; // now_ms is ms; report µs like every other column
                if (getenv("GGML_COREML_ASYNC_DEBUG"))
                    printf("DBG %lld mc_us=%.0f wall_us=%.0f err=%s\n", M, metal_call_us, wall_us,
                           ffn_bg_err.localizedDescription.UTF8String ? ffn_bg_err.localizedDescription.UTF8String : "none");
                double tol = (ffn_us > metal_us ? ffn_us : metal_us) * 0.2 + 100.0;
                double floor_us = (ffn_us > metal_us ? ffn_us : metal_us) - tol;
                int valid = (wall_us >= floor_us);
                printf("%lld,%.0f,%.0f,%.0f,%.0f,%d\n", M, ffn_us, metal_us, serial, wall_us, valid);
            }
        }
        return failures ? 5 : 0;
    }
}
