// ggml-coreml runtime: the M1 CoreML EP for int8 weight-only MUL_MAT.
//
// Strategy (the no-Python path): hand-write a one-op ML Program in MIL text
// with int8 weights as runtime inputs (dequantize -> matmul, fp16), wrap it
// as an .mlpackage, compile with /usr/bin/coremlcompiler (ships with macOS),
// execute with MLModel pinned to the ANE. Shape-keyed compile cache on disk;
// weights stay runtime inputs for M1 so one program serves the bench grid
// (M flexible), and M2 bakes weights per weight-set into the cache.
//
// Numerics bar: <= 4e-4 KL divergence vs the ggml CPU reference on the same
// operands (the sidecar's published bar).

#import <Foundation/Foundation.h>
#import <CoreML/CoreML.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/stat.h>

extern "C" {
#include "ggml.h"
}

#define GGML_LOG_RT(...) do { fprintf(stderr, __VA_ARGS__); } while (0)

namespace ggml_coreml_rt {

static NSString * cache_root(void) {
    const char * env = getenv("GGML_COREML_CACHE");
    NSString * root = env ? [NSString stringWithUTF8String:env]
                          : [NSHomeDirectory() stringByAppendingPathComponent:@".cache/ggml-coreml"];
    return root;
}

// The MIL text: x [M, K] fp16, w [N, K] int8, scales [N, 1] fp16 ->
// y [M, N] fp16 = matmul(x, dequantize(w, scale=scales)^T)
static NSString * mil_text(long long K, long long N, long long m_max) {
    NSMutableString * s = [NSMutableString string];
    [s appendFormat:@"program(ios18) {\n    version 1;\n    block main() {\n"];
    [s appendFormat:@"        %%x: (%lld, %lld)*fp16 = input(name=\"x\", distributions=[fixed, flexible(size=[1, %lld])]);\n", m_max, K, m_max];
    [s appendFormat:@"        %%wq: (%lld, %lld)*int8 = input(name=\"wq\");\n", N, K];
    [s appendFormat:@"        %%scales: (%lld, 1)*fp16 = input(name=\"scales\");\n", N];
    [s appendFormat:@"        %%wf: (%lld, %lld)*fp16 = dequantize(%%wq, scale=%%scales);\n", N, K];
    [s appendFormat:@"        %%wt: (%lld, %lld)*fp16 = transpose(%%wf, dim=1, transpose_to=[1, 0]);\n", K, N];
    [s appendFormat:@"        %%y: (%lld, %lld)*fp16 = matmul(%%x, %%wt);\n", m_max, N];
    [s appendFormat:@"        %%y.0 = output(name=\"y\", source=%%y);\n"];
    [s appendString:@"    }\n}\n"];
    return s;
}

static NSString * write_package(NSString * dir, NSString * mil, long long K, long long N) {
    NSFileManager * fm = [NSFileManager defaultManager];
    [fm removeItemAtPath:dir error:nil];
    NSString * data = [dir stringByAppendingPathComponent:@"Data"];
    [fm createDirectoryAtPath:data withIntermediateDirectories:YES attributes:nil error:nil];
    NSString * coreml = [dir stringByAppendingPathComponent:@"coreml"];
    [fm createDirectoryAtPath:coreml withIntermediateDirectories:YES attributes:nil error:nil];
    [mil writeToFile:[coreml stringByAppendingPathComponent:@"program"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
    NSString * manifest = @"{\"fileFormatVersion\": \"1.0.0\", \"program\": \"coreml/program\", \"sourceLanguage\": \"python\"}\n";
    [manifest writeToFile:[dir stringByAppendingPathComponent:@"Manifest.json"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
    return dir;
}

static long long pick_template_m(long long m_max) {
    long long t = 8;
    while (t < m_max && t < 2048) t *= 2;
    return t;
}

static NSString * compile_program(long long K, long long N, long long m_max) {
    NSString * root = cache_root();
    NSString * pkg_root = [root stringByAppendingPathComponent:@"mil"];
    long long tm = pick_template_m(m_max);
    NSString * modelc = [pkg_root stringByAppendingFormat:@"/matmul_K%lld_N%lld_M%lld.mlmodelc", K, N, tm];
    NSFileManager * fm = [NSFileManager defaultManager];
    if ([fm fileExistsAtPath:modelc]) return modelc;
    [fm createDirectoryAtPath:pkg_root withIntermediateDirectories:YES attributes:nil error:nil];
    // the committed NeuralNetwork-spec template for this M (M2 replaces this
    // with the on-demand int8 MIL program; general shapes follow there too)
    const char * tpl_env = getenv("GGML_COREML_TEMPLATES");
    NSString * tpl_dir = tpl_env ? [NSString stringWithUTF8String:tpl_env]
                                 : [@"/tmp" stringByAppendingPathComponent:@"mil-iter/templates"];
    // the generator names the primary shape m1template_M*, diverse shapes
    // m2template_K<N>_N<N>_M* (derive-templates.py)
    NSString * tpl;
    if (K == 2048 && N == 6144) {
        tpl = [tpl_dir stringByAppendingFormat:@"/m1template_M%lld.mlmodel", tm];
    } else {
        tpl = [tpl_dir stringByAppendingFormat:@"/m2template_K%lld_N%lld_M%lld.mlmodel", K, N, tm];
    }
    NSString * mlmodel = [pkg_root stringByAppendingFormat:@"/matmul_K%lld_N%lld_M%lld.mlmodel", K, N, tm];
    [fm copyItemAtPath:tpl toPath:mlmodel error:nil];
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
    [t launch];
    [t waitUntilExit];
    if (t.terminationStatus != 0) {
        GGML_LOG_RT("ggml-coreml: coremlcompiler failed rc=%ld\n", (long) t.terminationStatus);
        return nil;
    }
    if (![fm fileExistsAtPath:modelc]) return nil;
    return modelc;
}

struct rt_state {
    MLModel * model = nullptr;
    long long k = 0, n = 0, m_max = 0;
};

static rt_state g_state;

bool rt_load(long long K, long long N, long long m_max) {
    if (g_state.model && g_state.k == K && g_state.n == N && g_state.m_max >= m_max) return true;
    NSString * modelc = compile_program(K, N, m_max);
    if (!modelc) return false;
    NSURL * url = [NSURL fileURLWithPath:modelc];
    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsAll;
    NSError * err = nil;
    MLModel * model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&err];
    if (!model) {
        GGML_LOG_RT("ggml-coreml: MLModel load failed: %@\n", err.localizedDescription);
        return false;
    }
    g_state.model = model;
    g_state.k = K; g_state.n = N; g_state.m_max = m_max;
    return true;
}

MLModel * rt_model(void) {
    return g_state.model;
}

// the baked-int8 (x-only) program: same copy+compile flow, separate slot
static rt_state g_state8;

static rt_state g_state16;

static MLModel * load_model_path(NSString * path, NSError ** err) {
    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsAll;
    return [MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:path] configuration:cfg error:err];
}

bool rt_load_xonly(long long K, long long N, long long m_max, const char * env_name, const char * prefix, rt_state * st) {
    if (st->model && st->k == K && st->n == N && st->m_max >= m_max) return true;
    const char * d_env = getenv(env_name);
    if (!d_env) return false;
    long long tm = pick_template_m(m_max);
    NSString * pkg_root = [[NSString stringWithUTF8String:d_env] stringByAppendingPathComponent:@"mil"];
    NSString * modelc = [pkg_root stringByAppendingFormat:@"/%@_K%lld_N%lld_M%lld.mlmodelc", [NSString stringWithUTF8String:prefix], K, N, tm];
    NSString * mlmodel = [pkg_root stringByAppendingFormat:@"/%@_K%lld_N%lld_M%lld.mlmodel", [NSString stringWithUTF8String:prefix], K, N, tm];
    NSString * tpl = [[NSString stringWithUTF8String:d_env]
        stringByAppendingFormat:@"/%@_K%lld_N%lld_M%lld.mlmodel", [NSString stringWithUTF8String:prefix], K, N, tm];
    NSFileManager * fm = [NSFileManager defaultManager];
    [fm createDirectoryAtPath:pkg_root withIntermediateDirectories:YES attributes:nil error:nil];
    if (![fm fileExistsAtPath:modelc]) [fm copyItemAtPath:tpl toPath:mlmodel error:nil];
    NSError * err = nil;
    MLModel * model = load_model_path(modelc, &err);
    if (!model) {
        // coremlcompiler nests the package under the SOURCE basename; a
        // stale modelc from a differently-named source breaks both loads.
        // Purge, re-copy, re-compile once, then retry outer and inner.
        [fm removeItemAtPath:modelc error:nil];
        [fm copyItemAtPath:tpl toPath:mlmodel error:nil];
        NSTask * which = [[NSTask alloc] init];
        which.launchPath = @"/usr/bin/xcrun";
        which.arguments = @[@"-f", @"coremlcompiler"];
        which.standardOutput = [NSPipe pipe];
        [which launch];
        [which waitUntilExit];
        NSData * wout = ((NSPipe *) which.standardOutput).fileHandleForReading.readDataToEndOfFile;
        NSString * cc = [[NSString alloc] initWithData:wout encoding:NSUTF8StringEncoding];
        cc = [cc stringByTrimmingCharactersInSet:[NSCharacterSet whitespaceAndNewlineCharacterSet]];
        NSTask * task = [[NSTask alloc] init];
        task.launchPath = cc;
        task.arguments = @[ @"compile", mlmodel, modelc ];
        NSPipe * errPipe = [NSPipe pipe];
        task.standardError = errPipe;
        [task launch];
        [task waitUntilExit];
        NSString * eo = [[NSString alloc] initWithData:errPipe.fileHandleForReading.readDataToEndOfFile
                                              encoding:NSUTF8StringEncoding];
        fprintf(stderr, "int8 compile rc=%d: %s\n", task.terminationStatus,
                eo.UTF8String ? eo.UTF8String : "(no stderr)");
        if (task.terminationStatus != 0) return false;
        model = load_model_path(modelc, &err);
        if (!model) {
            NSString * innerName = [[mlmodel lastPathComponent] stringByDeletingPathExtension];
            model = load_model_path([modelc stringByAppendingPathComponent:[innerName stringByAppendingPathExtension:@"mlmodelc"]], &err);
            if (!model) return false;
        }
    }
    st->model = model;
    st->k = K; st->n = N; st->m_max = m_max;
    return true;
}

bool rt_load_int8(long long K, long long N, long long m_max) {
    return rt_load_xonly(K, N, m_max, "GGML_COREML_INT8_DIR", "int8", &g_state8);
}

bool rt_load_fp16w(long long K, long long N, long long m_max) {
    return rt_load_xonly(K, N, m_max, "GGML_COREML_FP16W_DIR", "fp16w", &g_state16);
}

static rt_state g_state_ffn;

bool rt_load_ffn(long long K, long long N, long long m_max) {
    return rt_load_xonly(K, N, m_max, "GGML_COREML_FFN_DIR", "ffn", &g_state_ffn);
}

MLModel * rt_model_ffn(void) {
    return g_state_ffn.model;
}

MLModel * rt_model_fp16w(void) {
    return g_state16.model;
}

MLModel * rt_model_int8(void) {
    return g_state8.model;
}

} // namespace ggml_coreml_rt
