#include "llama-coreml-lin.h"
#include "llama-impl.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>
#import <TargetConditionals.h>

#include <algorithm>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
bool overlap_enabled() {
    return TARGET_OS_OSX && getenv("QWEN_ANE_W8") && !getenv("QWEN_NO_ROUTER_OVERLAP");
}

void require(bool condition, const std::string & message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct lin_surface {
    CVPixelBufferRef pb = nullptr;
    MLMultiArray * array = nil;

    ~lin_surface() {
        if (pb) {
            CVPixelBufferUnlockBaseAddress(pb, 0);
            CVPixelBufferRelease(pb);
        }
    }
};

struct lin_runtime;
struct lin_entry;

struct lin_call {
    lin_entry * entry;
    bool finish;
};

struct lin_package {
    MLModel * model = nil;
    int a = 0, b = 0; // output channels [a, b)
    lin_surface * out = nullptr;
    MLPredictionOptions * options = nil;
};

struct lin_entry {
    lin_runtime * owner = nullptr;
    int layer = -1;
    int K = 0, N = 0;
    std::vector<lin_package> pkgs;
    lin_surface * in = nullptr;
    MLDictionaryFeatureProvider * features = nil;
    lin_call start{this, false};
    lin_call finish{this, true};
    std::deque<uint64_t> started;
};

void lin_op_cpu(ggml_tensor *, int, int, void *) { GGML_ABORT("Core ML linear operations require Metal"); }

struct lin_runtime {
    int rows = 0;
    std::map<std::pair<std::string, int>, std::unique_ptr<lin_entry>> entries;
    std::map<std::pair<int, int>, std::unique_ptr<lin_surface>> surfaces; // (cols, slot)
    id<MTLSharedEvent> ready = nil, done = nil;
    dispatch_queue_t queue = nil;
    uint64_t sequence = 0;

    // calls run one at a time, so the entries share one input surface per width and one output per width and slot
    lin_surface * surface(int cols, int slot) {
        auto & s = surfaces[{cols, slot}];
        if (s) { return s.get(); }
        s = std::make_unique<lin_surface>();
        NSDictionary * attrs = @{(id) kCVPixelBufferIOSurfacePropertiesKey: @{}, (id) kCVPixelBufferMetalCompatibilityKey: @YES};
        require(CVPixelBufferCreate(kCFAllocatorDefault, cols, rows, kCVPixelFormatType_OneComponent16Half,
            (__bridge CFDictionaryRef) attrs, &s->pb) == kCVReturnSuccess, "CVPixelBufferCreate failed");
        CVPixelBufferLockBaseAddress(s->pb, 0);
        require(CVPixelBufferGetBytesPerRow(s->pb) == size_t(cols) * 2, "padded IOSurface rows are not supported");
        s->array = [[MLMultiArray alloc] initWithPixelBuffer:s->pb shape:@[@(rows), @(cols)]];
        return s.get();
    }
};

template <typename F>
void par_rows(size_t rows, F f) {
    const size_t parts = 8, step = (rows + parts - 1) / parts;
    dispatch_apply(parts, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        for (size_t r = i * step; r < std::min(rows, (i + 1) * step); ++r) { f(r); }
    });
}

void predict(const lin_entry & e, const lin_package & p) {
    NSError * failure = nil;
    id<MLFeatureProvider> result = [p.model predictionFromFeatures:e.features options:p.options error:&failure];
    require(result, failure ? failure.localizedDescription.UTF8String : "Core ML linear prediction failed");
    MLMultiArray * y = [result featureValueForName:@"y"].multiArrayValue;
    require(y.pixelBuffer == p.out->pb || y.dataPointer == CVPixelBufferGetBaseAddress(p.out->pb), "Core ML ignored the output backing");
}

// the worker: input F32 [K, T] -> FP16 surface, programs, FP16 surfaces -> output F32 [N, T]
void run(lin_entry & e, const float * x, float * y, size_t T) {
    _Float16 * in = (_Float16 *) CVPixelBufferGetBaseAddress(e.in->pb);
    const size_t K = e.K;
    if (T == 1 && e.pkgs.size() == 1 && overlap_enabled()) {
        for (size_t c = 0; c < K; ++c) { in[c] = (_Float16) x[c]; }
        const auto & pk = e.pkgs.front();
        try {
            predict(e, pk);
        } catch (const std::exception & ex) {
            GGML_ABORT("Core ML prediction failed: %s", ex.what());
        }
        const auto * out = (const _Float16 *) CVPixelBufferGetBaseAddress(pk.out->pb);
        for (int c = 0; c < e.N; ++c) { y[c] = (float) out[c]; }
        return;
    }
    par_rows(T, [=](size_t r) {
        for (size_t c = 0; c < K; ++c) { in[r*K + c] = (_Float16) x[r*K + c]; }
    });
    lin_entry * ep = &e;
    dispatch_apply(e.pkgs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t p) {
        @autoreleasepool {
            const lin_package & pk = ep->pkgs[p];
            try {
                predict(*ep, pk);
            } catch (const std::exception & ex) {
                GGML_ABORT("Core ML prediction failed: %s", ex.what());
            }
            const _Float16 * out = (const _Float16 *) CVPixelBufferGetBaseAddress(pk.out->pb);
            const size_t n = pk.b - pk.a, N = ep->N;
            float * dst = y + pk.a;
            par_rows(T, [=](size_t r) {
                for (size_t c = 0; c < n; ++c) { dst[r*N + c] = (float) out[r*n + c]; }
            });
        }
    });
}

void launch(lin_entry * ep, const float * x, float * y, size_t T, uint64_t value, bool wait) {
    dispatch_async(ep->owner->queue, ^{
        @autoreleasepool {
            if (wait && ![ep->owner->ready waitUntilSignaledValue:value timeoutMS:60000]) {
                GGML_ABORT("Core ML input wait timed out");
            }
            run(*ep, x, y, T);
            ep->owner->done.signaledValue = value;
        }
    });
}

// The serial graph keeps x and y alive through finish. The router sync makes x readable.
struct deferred_call {
    ggml_backend_t backend;
    lin_entry * entry;
    const float * x;
    float * y;
    uint64_t seq;
};
thread_local deferred_call deferred{};

bool execute(ggml_backend_t backend, ggml_tensor * dst, void * userdata) {
    auto & call = *static_cast<lin_call *>(userdata);
    auto & e = *call.entry;
    auto & rt = *e.owner;
    if (call.finish) {
        if (e.started.empty()) {
            LLAMA_LOG_ERROR("Core ML linear: finish without start\n");
            return false;
        }
        const uint64_t seq = e.started.front();
        // Fall back to an ordered GPU signal if this graph did not use the cache callback.
        if (deferred.entry) {
            GGML_ASSERT(deferred.entry == &e && deferred.seq == seq && deferred.backend == backend);
            ggml_backend_metal_shared_event(backend, (__bridge void *) rt.ready, seq, false);
            launch(&e, deferred.x, deferred.y, 1, seq, true);
            deferred = {};
        }
        if (!overlap_enabled() || rt.done.signaledValue < seq) {
            ggml_backend_metal_shared_event(backend, (__bridge void *) rt.done, seq, true);
        }
        e.started.pop_front();
        return true;
    }
    const float * x = (const float *) dst->src[0]->data;
    const size_t T = dst->src[0]->ne[1];
    float * y = (float *) dst->data;
    const uint64_t value = ++rt.sequence;
    e.started.push_back(value);
    if (T == 1 && overlap_enabled()) {
        GGML_ASSERT(!deferred.entry);
        deferred = {backend, &e, x, y, value};
        return true;
    }
    ggml_backend_metal_shared_event(backend, (__bridge void *) rt.ready, value, false);
    launch(&e, x, y, T, value, true);
    return true;
}

// manifest.txt: "rows R", then one line per projection: tag layer K N n_programs {program first_channel end_channel}...
std::unique_ptr<lin_runtime> load(const std::string & root) {
    auto rt = std::make_unique<lin_runtime>();
    std::ifstream manifest(root + "/manifest.txt");
    require(bool(manifest), "no manifest.txt in " + root);
    std::string line, word;
    std::getline(manifest, line);
    std::istringstream(line) >> word >> rt->rows;
    require(word == "rows" && rt->rows == 1, "bad manifest header");
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    rt->ready = [device newSharedEvent];
    rt->done = [device newSharedEvent];
    rt->queue = dispatch_queue_create("llama-coreml-lin",
        dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    while (std::getline(manifest, line)) {
        std::istringstream in(line);
        std::string tag;
        int il = 0, npkg = 0;
        auto e = std::make_unique<lin_entry>();
        if (!(in >> tag >> il >> e->K >> e->N >> npkg)) { continue; }
        require(tag == "shexp" && e->K > 0 && e->K == e->N && npkg > 0, "invalid shared expert dimensions");
        e->layer = il;
        e->owner = rt.get();
        e->in = rt->surface(e->K, -1);
        NSError * failure = nil;
        e->features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": e->in->array} error:&failure];
        require(e->features, "feature provider failed");
        int next = 0;
        for (int p = 0; p < npkg; ++p) {
            std::string path;
            lin_package pk;
            require(bool(in >> path >> pk.a >> pk.b) && pk.a == next && pk.b > pk.a, "bad manifest line: " + line);
            require(pk.b <= e->N && pk.a >= 0 && path.find("..") == std::string::npos, "invalid channel range or path");
            next = pk.b;
            NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:(root + "/" + path).c_str()]];
            pk.model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&failure];
            require(pk.model, "loading " + path + " failed");
            pk.out = rt->surface(pk.b - pk.a, p);
            pk.options = [[MLPredictionOptions alloc] init];
            pk.options.outputBackings = @{@"y": pk.out->array};
            e->pkgs.push_back(pk);
            predict(*e, e->pkgs.back()); // the first call compiles for the ANE
        }
        require(next == e->N, "programs do not cover the projection: " + line);
        rt->entries[{tag, il}] = std::move(e);
    }
    return rt;
}

} // namespace

struct llama_coreml_lin {
    std::unique_ptr<lin_runtime> runtime;
};

std::shared_ptr<llama_coreml_lin> llama_coreml_lin_load(const char * directory) {
    try {
        @autoreleasepool {
            auto result = std::make_shared<llama_coreml_lin>();
            result->runtime = load(directory);
            ggml_backend_metal_set_custom_serial(lin_op_cpu, execute);
            LLAMA_LOG_INFO("Core ML shared experts: %zu projections loaded\n", result->runtime->entries.size());
            return result;
        }
    } catch (const std::exception & ex) {
        LLAMA_LOG_ERROR("Core ML shared experts: %s\n", ex.what());
        return nullptr;
    }
}

llama_coreml_lin_pending llama_coreml_lin_start(llama_coreml_lin * runtime, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * input, const char * tag, int il) {
    llama_coreml_lin_pending res;
    auto it = runtime->runtime->entries.find({tag, il});
    if (it == runtime->runtime->entries.end()) {
        return res;
    }
    auto * e = it->second.get();
    if (input->type != GGML_TYPE_F32 || input->ne[0] != e->K || input->ne[0] != e->N || input->ne[1] > e->owner->rows ||
            input->ne[2] != 1 || input->ne[3] != 1) {
        return res;
    }
    // the worker writes the first n_tok rows of the [N, rows] output
    res.xin = ggml_is_contiguous(input) ? input : ggml_cont(ctx, input);
    res.start = ggml_custom_4d(ctx, GGML_TYPE_F32, e->N, e->owner->rows, 1, 1, &res.xin, 1, lin_op_cpu, 1, &e->start);
    ggml_build_forward_expand(graph, res.start);
    res.n_out = e->N;
    res.n_tok = input->ne[1];
    res.entry = e;
    return res;
}

ggml_tensor * llama_coreml_lin_finish(ggml_context * ctx, const llama_coreml_lin_pending & pd) {
    auto * e = static_cast<lin_entry *>(pd.entry);
    // the in-place identity waits for the ANE; xin as a source keeps the input alive until the worker has read it
    ggml_tensor * fin = ggml_custom_inplace(ctx, pd.start, (ggml_tensor **) &pd.xin, 1, lin_op_cpu, 1, &e->finish);
    return ggml_view_2d(ctx, fin, pd.n_out, pd.n_tok, fin->nb[1], 0);
}

void llama_coreml_after_router(ggml_backend_t backend, int layer) {
    if (deferred.entry && deferred.backend == backend && deferred.entry->layer == layer) {
        launch(deferred.entry, deferred.x, deferred.y, 1, deferred.seq, false);
        deferred = {};
    }
}
