// ggml-coreml runtime: CoreML programs for MUL_MAT.
//
// Programs are NeuralNetwork-spec templates (one per shape and per row count
// M in {8, 16, ..., 2048}) produced by derive-templates.py, compiled to
// .mlmodelc with `xcrun coremlcompiler` on first use and cached under
// GGML_COREML_CACHE (default ~/.cache/ggml-coreml). GGML_COREML_TEMPLATES
// points at the template directory. There is no Python in the runtime path.
//
// Each program takes fp16 x [M, K] and fp16 w [K, N] and returns y [M, N].
// CoreML decides placement (compute units are unrestricted); this code does
// not claim a given call ran on the Neural Engine.
//
// Numerics are checked by tests/test-coreml-matmul.cpp against an fp32
// reference.

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <string>
#include <sys/stat.h>

extern "C" {
#include "ggml.h"
}

#include "ggml-coreml-rt.h"

#define GGML_LOG_RT(...) do { fprintf(stderr, __VA_ARGS__); } while (0)

namespace ggml_coreml_rt {

static NSString * cache_root(void) {
    const char * env = getenv("GGML_COREML_CACHE");
    NSString * root = env ? [NSString stringWithUTF8String:env]
                          : [NSHomeDirectory() stringByAppendingPathComponent:@".cache/ggml-coreml"];
    return root;
}

static long long pick_template_m(long long m_max) {
    long long t = 8;
    while (t < m_max && t < 2048) t *= 2;
    return t;
}

static NSString * template_path(long long K, long long N, long long tm) {
    const char * tpl_env = getenv("GGML_COREML_TEMPLATES");
    NSString * tpl_dir = tpl_env ? [NSString stringWithUTF8String:tpl_env]
                                 : [cache_root() stringByAppendingPathComponent:@"templates"];
    // derive-templates.py names the K=2048, N=6144 set m1template_M* and any
    // other shape m2template_K<K>_N<N>_M*
    if (K == 2048 && N == 6144) {
        return [tpl_dir stringByAppendingFormat:@"/m1template_M%lld.mlmodel", tm];
    }
    return [tpl_dir stringByAppendingFormat:@"/m2template_K%lld_N%lld_M%lld.mlmodel", K, N, tm];
}

static NSString * compile_program(long long K, long long N, long long m_max) {
    NSString * root = cache_root();
    NSString * pkg_root = [root stringByAppendingPathComponent:@"mil"];
    long long tm = pick_template_m(m_max);
    NSString * modelc = [pkg_root stringByAppendingFormat:@"/matmul_K%lld_N%lld_M%lld.mlmodelc", K, N, tm];
    NSFileManager * fm = [NSFileManager defaultManager];
    if ([fm fileExistsAtPath:modelc]) return modelc;
    [fm createDirectoryAtPath:pkg_root withIntermediateDirectories:YES attributes:nil error:nil];
    NSString * tpl = template_path(K, N, tm);
    NSString * mlmodel = [pkg_root stringByAppendingFormat:@"/matmul_K%lld_N%lld_M%lld.mlmodel", K, N, tm];
    [fm removeItemAtPath:mlmodel error:nil];
    if (![fm copyItemAtPath:tpl toPath:mlmodel error:nil]) {
        GGML_LOG_RT("ggml-coreml: no template %s (set GGML_COREML_TEMPLATES)\n", tpl.UTF8String);
        return nil;
    }
    NSTask * which = [[NSTask alloc] init];
    which.launchPath = @"/usr/bin/xcrun";
    which.arguments = @[@"-f", @"coremlcompiler"];
    which.standardOutput = [NSPipe pipe];
    [which launch];
    [which waitUntilExit];
    NSData * wout = ((NSPipe *) which.standardOutput).fileHandleForReading.readDataToEndOfFile;
    NSString * cc = [[[NSString alloc] initWithData:wout encoding:NSUTF8StringEncoding]
                     stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
    if (which.terminationStatus != 0 || cc.length == 0) cc = @"/usr/bin/coremlcompiler";
    NSTask * t = [[NSTask alloc] init];
    t.launchPath = cc;
    t.arguments = @[@"compile", mlmodel, pkg_root];
    t.standardOutput = [NSFileHandle fileHandleWithNullDevice];   // coremlcompiler lists every file it writes
    [t launch];
    [t waitUntilExit];
    if (t.terminationStatus != 0) {
        GGML_LOG_RT("ggml-coreml: coremlcompiler failed rc=%ld\n", (long) t.terminationStatus);
        return nil;
    }
    if (![fm fileExistsAtPath:modelc]) return nil;
    return modelc;
}

// ---- the entry points the backend uses ---------------------------------

long long max_m_per_call(void) { return 2048; }

bool have_program(long long K, long long N, long long m) {
    if (m > max_m_per_call()) m = max_m_per_call();
    long long tm = pick_template_m(m);
    NSFileManager * fm = [NSFileManager defaultManager];
    NSString * modelc = [[cache_root() stringByAppendingPathComponent:@"mil"]
        stringByAppendingFormat:@"/matmul_K%lld_N%lld_M%lld.mlmodelc", K, N, tm];
    return [fm fileExistsAtPath:modelc] || [fm fileExistsAtPath:template_path(K, N, tm)];
}

struct program_key {
    long long k, n, tm;
    bool operator<(const program_key & o) const {
        if (k != o.k) return k < o.k;
        if (n != o.n) return n < o.n;
        return tm < o.tm;
    }
};

static MLModel * get_program(long long K, long long N, long long tm) {
    static std::map<program_key, MLModel *> models;
    static std::mutex mu;
    std::lock_guard<std::mutex> lock(mu);
    program_key key{K, N, tm};
    auto it = models.find(key);
    if (it != models.end()) return it->second;
    NSString * modelc = compile_program(K, N, tm);
    if (!modelc) return nullptr;
    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsAll;
    NSError * err = nil;
    MLModel * model = [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:modelc] configuration:cfg error:&err];
    if (!model) {
        GGML_LOG_RT("ggml-coreml: MLModel load failed: %s\n", err.localizedDescription.UTF8String);
        return nullptr;
    }
    models[key] = model;
    return model;
}

// Copy `rows` rows of `cols` fp16 values into a [tm, cols] MLMultiArray and
// zero the remaining tm - rows rows. Honours the array's own strides.
static MLMultiArray * make_input(const uint16_t * src, long long rows, long long tm, long long cols) {
    NSError * err = nil;
    MLMultiArray * a = [[MLMultiArray alloc] initWithShape:@[@(tm), @(cols)]
                                                  dataType:MLMultiArrayDataTypeFloat16
                                                     error:&err];
    if (!a) return nil;
    [a getMutableBytesWithHandler:^(void * bytes, NSInteger size, NSArray<NSNumber *> * strides) {
        (void) size;
        const long long rs = strides[0].longLongValue, cs = strides[1].longLongValue;
        uint16_t * dst = (uint16_t *) bytes;
        if (cs == 1) {
            for (long long r = 0; r < tm; r++) {
                if (r < rows) memcpy(dst + r * rs, src + r * cols, (size_t) cols * sizeof(uint16_t));
                else memset(dst + r * rs, 0, (size_t) cols * sizeof(uint16_t));
            }
        } else {
            for (long long r = 0; r < tm; r++)
                for (long long c = 0; c < cols; c++)
                    dst[r * rs + c * cs] = r < rows ? src[r * cols + c] : 0;
        }
    }];
    return a;
}

bool matmul_f16(const uint16_t * x, const uint16_t * w, float * y,
                long long M, long long K, long long N) {
    @try {
        MLMultiArray * wa = nil;   // built once; the weights are shared by every chunk
        for (long long m0 = 0; m0 < M; m0 += max_m_per_call()) {
            const long long mc = std::min(M - m0, max_m_per_call());
            const long long tm = pick_template_m(mc);
            MLModel * model = get_program(K, N, tm);
            if (!model) return false;
            MLMultiArray * xa = make_input(x + m0 * K, mc, tm, K);
            if (!wa) wa = make_input(w, K, K, N);
            if (!xa || !wa) { GGML_LOG_RT("ggml-coreml: could not allocate input arrays\n"); return false; }
            NSError * err = nil;
            MLDictionaryFeatureProvider * fp = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{
                @"x": [MLFeatureValue featureValueWithMultiArray:xa],
                @"w": [MLFeatureValue featureValueWithMultiArray:wa],
            } error:&err];
            if (!fp) { GGML_LOG_RT("ggml-coreml: feature provider failed: %s\n", err.localizedDescription.UTF8String); return false; }
            id<MLFeatureProvider> out = [model predictionFromFeatures:fp error:&err];
            if (!out) {
                GGML_LOG_RT("ggml-coreml: prediction failed: %s\n", err.localizedDescription.UTF8String);
                return false;
            }
            MLMultiArray * ya = [out featureValueForName:@"y"].multiArrayValue;
            if (!ya) { GGML_LOG_RT("ggml-coreml: program returned no output y\n"); return false; }
            __block bool ok = true;
            const MLMultiArrayDataType dt = ya.dataType;
            NSArray<NSNumber *> * strides = ya.strides;
            [ya getBytesWithHandler:^(const void * bytes, NSInteger size) {
                (void) size;
                const long long rs = strides[0].longLongValue, cs = strides[1].longLongValue;
                if (dt == MLMultiArrayDataTypeFloat16) {
                    const uint16_t * s = (const uint16_t *) bytes;
                    for (long long r = 0; r < mc; r++)
                        for (long long c = 0; c < N; c++)
                            y[(m0 + r) * N + c] = ggml_fp16_to_fp32((ggml_fp16_t) s[r * rs + c * cs]);
                } else if (dt == MLMultiArrayDataTypeFloat32) {
                    const float * s = (const float *) bytes;
                    for (long long r = 0; r < mc; r++)
                        for (long long c = 0; c < N; c++)
                            y[(m0 + r) * N + c] = s[r * rs + c * cs];
                } else if (dt == MLMultiArrayDataTypeDouble) {
                    const double * s = (const double *) bytes;
                    for (long long r = 0; r < mc; r++)
                        for (long long c = 0; c < N; c++)
                            y[(m0 + r) * N + c] = (float) s[r * rs + c * cs];
                } else {
                    ok = false;
                }
            }];
            if (!ok) {
                GGML_LOG_RT("ggml-coreml: unsupported output data type %ld\n", (long) dt);
                return false;
            }
        }
        return true;
    } @catch (NSException * e) {
        GGML_LOG_RT("ggml-coreml: exception in matmul_f16: %s\n", e.reason.UTF8String);
        return false;
    }
}

} // namespace ggml_coreml_rt
