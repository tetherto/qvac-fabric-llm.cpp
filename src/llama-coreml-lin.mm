#include "llama-coreml-lin.h"
#include "llama-model.h"
#include "llama-impl.h"
#include "ggml-backend.h"
#include "ggml-metal.h"

#import <CommonCrypto/CommonDigest.h>
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

// Each start and finish is a GGML_OP_CUSTOM node run serially by the Metal backend (the graph is split there).
// start signals `ready` after the GPU has written the input; a worker thread then converts it to FP16 into an
// IOSurface, runs the programs (one per output channel range, concurrently: one per ANE) and converts their outputs
// into the F32 result before it signals `done`. finish makes the GPU wait for `done`. The GPU never touches the
// IOSurfaces: GPU access to them makes the next ANE call slower.
namespace {
void require(bool condition, const std::string & message) {
    if (!condition) { throw std::runtime_error(message); }
}

struct lin_surface {
    CVPixelBufferRef pb = nullptr;
    MLMultiArray * array = nil;
    bool locked = false;

    ~lin_surface() {
        if (locked) { CVPixelBufferUnlockBaseAddress(pb, 0); }
        if (pb) { CVPixelBufferRelease(pb); }
    }
};

struct lin_runtime;
struct lin_entry;
struct lin_worker;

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
    lin_worker * worker = nullptr;
    int K = 0, N = 0;
    std::vector<lin_package> pkgs;
    lin_surface * in = nullptr;
    MLDictionaryFeatureProvider * features = nil;
    lin_call start{this, false};
    lin_call finish{this, true};
    std::deque<uint64_t> started;
};

void lin_op_cpu(ggml_tensor *, int, int, void *) { GGML_ABORT("Core ML linear operations require Metal"); }

// QKVZ can overlap the output projection or a shared expert. Each serial queue needs
// its own IOSurfaces and completion event because the two queues can finish out of order.
struct lin_worker {
    id<MTLSharedEvent> done = nil;
    dispatch_queue_t queue = nil;
    std::map<std::pair<int, int>, std::unique_ptr<lin_surface>> surfaces; // (cols, slot)

    void init(id<MTLDevice> device, const char * name) {
        done = [device newSharedEvent];
        require(done, "Metal shared event creation failed");
        queue = dispatch_queue_create(name,
            dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
    }

    // calls run one at a time, so the entries share one input surface per width and one output per width and slot
    lin_surface * surface(int rows, int cols, int slot) {
        auto & s = surfaces[{cols, slot}];
        if (s) { return s.get(); }
        s = std::make_unique<lin_surface>();
        NSDictionary * attrs = @{(id) kCVPixelBufferIOSurfacePropertiesKey: @{}, (id) kCVPixelBufferMetalCompatibilityKey: @YES};
        require(CVPixelBufferCreate(kCFAllocatorDefault, cols, rows, kCVPixelFormatType_OneComponent16Half,
            (__bridge CFDictionaryRef) attrs, &s->pb) == kCVReturnSuccess, "CVPixelBufferCreate failed");
        s->locked = CVPixelBufferLockBaseAddress(s->pb, 0) == kCVReturnSuccess;
        require(s->locked && CVPixelBufferGetBaseAddress(s->pb), "Core ML buffer lock failed");
        require(CVPixelBufferGetBytesPerRow(s->pb) == size_t(cols) * 2, "padded IOSurface rows are not supported");
        s->array = [[MLMultiArray alloc] initWithPixelBuffer:s->pb shape:@[@(rows), @(cols)]];
        require(s->array, "Core ML array creation failed");
        return s.get();
    }
};

struct lin_runtime {
    int rows = 0;
    lin_worker qkvz, other;
    std::map<std::pair<std::string, int>, std::unique_ptr<lin_entry>> entries;
    id<MTLSharedEvent> ready = nil;
    uint64_t sequence = 0;
    uint64_t checked_sequence = 0;
    std::atomic<bool> failed{false};

    void drain() {
        if (qkvz.queue) { dispatch_sync(qkvz.queue, ^{}); }
        if (other.queue) { dispatch_sync(other.queue, ^{}); }
    }

    ~lin_runtime() { drain(); }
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
                ep->owner->failed.store(true);
                LLAMA_LOG_ERROR("Core ML linear: %s\n", ex.what());
                return;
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

bool execute(ggml_backend_t backend, ggml_tensor * dst, void * userdata) {
    auto & call = *static_cast<lin_call *>(userdata);
    auto & e = *call.entry;
    auto & rt = *e.owner;
    if (call.finish) {
        if (e.started.empty()) {
            LLAMA_LOG_ERROR("Core ML linear: finish without start\n");
            return false;
        }
        ggml_backend_metal_shared_event(backend, (__bridge void *) e.worker->done, e.started.front(), true);
        e.started.pop_front();
        return true;
    }
    if (!ggml_backend_metal_tensor_is_shared(dst->src[0]) || !ggml_backend_metal_tensor_is_shared(dst)) {
        LLAMA_LOG_ERROR("Core ML linear requires shared Metal storage\n");
        rt.failed.store(true);
        return false;
    }
    const float * x = (const float *) dst->src[0]->data;
    const size_t T = dst->src[0]->ne[1];
    float * y = (float *) dst->data;
    const uint64_t value = ++rt.sequence;
    if (value == 1) { LLAMA_LOG_INFO("Core ML linear executing %zu rows\n", T); }
    e.started.push_back(value);
    ggml_backend_metal_shared_event(backend, (__bridge void *) rt.ready, value, false);
    lin_entry * ep = &e;
    dispatch_async(e.worker->queue, ^{
        @autoreleasepool {
            if (![ep->owner->ready waitUntilSignaledValue:value timeoutMS:60000]) {
                LLAMA_LOG_ERROR("Core ML linear: input wait timed out\n");
                ep->owner->failed.store(true);
            } else if (!ep->owner->failed.load()) {
                const size_t rows = ep->owner->rows;
                for (size_t i = 0; i < T; i += rows) {
                    run(*ep, x + i*ep->K, y + i*ep->N, std::min(rows, T - i));
                }
            }
            ep->worker->done.signaledValue = value;
        }
    });
    return true;
}

// Hash the same GGUF tensor bytes, types and shapes as coreml-lin-export.py.
std::string weight_digest(const llama_model & model, const std::string & tag, int il) {
    require(il >= 0 && size_t(il) < model.layers.size(), "bad projection layer");
    const auto & layer = model.layers[il];
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    auto add = [&](const ggml_tensor * w) {
        require(w && ggml_is_contiguous(w) && w->data && w->buffer &&
                (ggml_backend_metal_tensor_is_shared(w) || ggml_backend_buffer_is_host(w->buffer)), "projection weights unavailable");
        const std::string shape = std::to_string(int(w->type)) + ":" + std::to_string(w->ne[0]) + ":" + std::to_string(ggml_nrows(w)) + ":";
        CC_SHA256_Update(&ctx, shape.data(), (CC_LONG) shape.size());
        const auto * data = static_cast<const uint8_t *>(w->data);
        for (size_t left = ggml_nbytes(w); left; ) {
            const CC_LONG n = (CC_LONG) std::min<size_t>(left, UINT32_MAX);
            CC_SHA256_Update(&ctx, data, n);
            data += n;
            left -= n;
        }
    };
    if (tag == "qkvz") {
        add(layer.wqkv_z);
    } else if (tag == "out") {
        add(layer.ssm_out);
    } else if (tag == "shexp") {
        add(layer.ffn_down_shexp);
        add(layer.ffn_gate_shexp);
        add(layer.ffn_up_shexp);
        add(layer.ffn_gate_inp_shexp);
    } else {
        throw std::runtime_error("unknown projection: " + tag);
    }
    unsigned char hash[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(hash, &ctx);
    const char * hex = "0123456789abcdef";
    std::string result;
    for (auto byte : hash) {
        result += hex[byte >> 4];
        result += hex[byte & 15];
    }
    return result;
}

// manifest.txt: "rows R", then tag layer K N n_programs sha256 {program first_channel end_channel}...
std::unique_ptr<lin_runtime> load(const std::string & root, const llama_model & model, int rows) {
    auto rt = std::make_unique<lin_runtime>();
    std::ifstream manifest(root + "/manifest.txt");
    require(bool(manifest), "no manifest.txt in " + root);
    std::string line, word;
    std::getline(manifest, line);
    std::istringstream(line) >> word >> rt->rows;
    require(word == "rows" && rt->rows == rows, "bad manifest header");
    // Verify every projection before loading any program.
    struct projection {
        std::string tag, digest, packages;
        int il, k, n, count;
        bool verified = false;
    };
    std::vector<projection> projections;
    while (std::getline(manifest, line)) {
        if (line.empty()) { continue; }
        std::istringstream in(line);
        projection p;
        require(bool(in >> p.tag >> p.il >> p.k >> p.n >> p.count >> p.digest) && p.digest.size() == 64,
                "missing weight digest, re-export Core ML programs");
        require(p.k > 0 && p.n > 0 && p.count > 0, "bad projection shape");
        std::getline(in, p.packages);
        projections.push_back(std::move(p));
    }
    require(manifest.eof() && !projections.empty(), "invalid manifest");
    auto * data = projections.data();
    const auto * source = &model;
    dispatch_apply(projections.size(), DISPATCH_APPLY_AUTO, ^(size_t i) {
        auto & p = data[i];
        try {
            p.verified = p.digest == weight_digest(*source, p.tag, p.il);
        } catch (const std::exception & ex) {
            LLAMA_LOG_ERROR("Core ML linear: %s\n", ex.what());
        }
    });
    for (const auto & p : projections) {
        require(p.verified, "weight mismatch for " + p.tag + " layer " + std::to_string(p.il));
    }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    rt->ready = [device newSharedEvent];
    require(rt->ready, "Metal shared event creation failed");
    rt->qkvz.init(device, "llama-coreml-qkvz");
    rt->other.init(device, "llama-coreml-lin");
    MLModelConfiguration * cfg = [[MLModelConfiguration alloc] init];
    cfg.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
    for (const auto & proj : projections) {
        std::istringstream in(proj.packages);
        auto e = std::make_unique<lin_entry>();
        e->K = proj.k;
        e->N = proj.n;
        e->owner = rt.get();
        e->worker = proj.tag == "qkvz" ? &rt->qkvz : &rt->other;
        e->in = e->worker->surface(rt->rows, e->K, -1);
        NSError * failure = nil;
        e->features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": e->in->array} error:&failure];
        require(e->features, "feature provider failed");
        int next = 0;
        for (int p = 0; p < proj.count; ++p) {
            std::string path;
            lin_package pk;
            require(bool(in >> path >> pk.a >> pk.b) && pk.a == next && pk.b > pk.a && pk.b <= e->N, "bad manifest line: " + proj.packages);
            next = pk.b;
            NSURL * url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:(root + "/" + path).c_str()]];
            pk.model = [MLModel modelWithContentsOfURL:url configuration:cfg error:&failure];
            require(pk.model, "loading " + path + " failed");
            pk.out = e->worker->surface(rt->rows, pk.b - pk.a, p);
            pk.options = [[MLPredictionOptions alloc] init];
            pk.options.outputBackings = @{@"y": pk.out->array};
            e->pkgs.push_back(pk);
            predict(*e, e->pkgs.back()); // the first call compiles for the ANE
        }
        require(next == e->N, "programs do not cover the projection: " + proj.packages);
        require(rt->entries.emplace(std::make_pair(proj.tag, proj.il), std::move(e)).second, "duplicate projection");
    }
    return rt;
}

std::mutex registry_mutex;
size_t registered_contexts = 0;
} // namespace

struct llama_coreml_lin {
    const llama_model & model;
    int fixed_rows;
    std::map<int, std::string> dirs;
    std::unique_ptr<lin_runtime> runtime;
};

llama_coreml_lin * llama_coreml_lin_init(const llama_model & model, ggml_backend_dev_t dev, const char * dir) {
    for (uint32_t il = 0; il < model.hparams.n_layer(); ++il) {
        if (model.dev_layer(il) != dev) { return nullptr; }
    }
    const std::string root(dir);
    std::ifstream manifest(root + "/manifest.txt");
    if (manifest) {
        std::string word;
        int rows;
        if (manifest >> word >> rows && word == "rows" && rows > 0) {
            return new llama_coreml_lin{model, rows, {{rows, root}}, nullptr};
        }
    } else {
        std::map<int, std::string> dirs;
        for (int rows : {1024, 2048, 4096}) {
            const auto path = root + "/" + std::to_string(rows);
            if (std::ifstream(path + "/manifest.txt")) {
                dirs.emplace(rows, path);
            }
        }
        if (!dirs.empty()) {
            return new llama_coreml_lin{model, 0, std::move(dirs), nullptr};
        }
    }
    LLAMA_LOG_ERROR("Core ML linear: missing or invalid manifest in %s\n", dir);
    return nullptr;
}

void llama_coreml_lin_free(llama_coreml_lin * lin) {
    if (lin->runtime) {
        std::lock_guard<std::mutex> lock(registry_mutex);
        if (--registered_contexts == 0) { ggml_backend_metal_set_custom_serial(lin_op_cpu, nullptr); }
    }
    delete lin;
}

bool llama_coreml_lin_check(llama_coreml_lin * lin) {
    auto * rt = lin->runtime.get();
    if (!rt || (rt->sequence == rt->checked_sequence && !rt->failed.load())) { return true; }
    rt->drain();
    rt->checked_sequence = rt->sequence;
    bool ok = !rt->failed.exchange(false);
    // An interrupted graph can leave starts without matching finishes.
    for (auto & it : rt->entries) {
        if (!it.second->started.empty()) {
            it.second->started.clear();
            ok = false;
        }
    }
    return ok;
}

bool llama_coreml_lin_select(llama_coreml_lin * lin, int64_t n_tokens) {
    const int rows = llama_coreml_lin_rows(n_tokens, lin->fixed_rows, lin->runtime ? lin->runtime->rows : 0);
    if (!rows) { return false; }

    // Keep one set resident. A second set can exceed the ANE program limit and trigger recompilation.
    if (!lin->runtime) {
        auto it = lin->dirs.upper_bound(rows);
        if (it == lin->dirs.begin()) { return false; }
        --it;
        try {
            @autoreleasepool {
                const auto t0 = std::chrono::steady_clock::now();
                auto rt = load(it->second, lin->model, it->first);
                LLAMA_LOG_INFO("Core ML linear: %zu projections, %d rows, loaded in %.1f s\n", rt->entries.size(), rt->rows,
                    std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
                std::lock_guard<std::mutex> lock(registry_mutex);
                if (registered_contexts == 0) { ggml_backend_metal_set_custom_serial(lin_op_cpu, execute); }
                ++registered_contexts;
                lin->runtime = std::move(rt);
            }
        } catch (const std::exception & ex) {
            LLAMA_LOG_ERROR("Core ML linear: %s\n", ex.what());
            lin->dirs.erase(it);
        }
    }
    return lin->runtime != nullptr;
}

static lin_entry * find(llama_coreml_lin * lin, const char * tag, int il) {
    auto & entries = lin->runtime->entries;
    auto it = entries.find({tag, il});
    return it == entries.end() ? nullptr : it->second.get();
}

bool llama_coreml_lin_has(llama_coreml_lin * lin, const char * tag, int il, int64_t n_in, int64_t n_out) {
    auto * e = find(lin, tag, il);
    return e && e->K == n_in && e->N == n_out;
}

llama_coreml_lin_pending llama_coreml_lin_start(llama_coreml_lin * lin, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * input, const char * tag, int il) {
    llama_coreml_lin_pending res;
    auto * e = find(lin, tag, il);
    if (!e || input->type != GGML_TYPE_F32 || input->ne[0] != e->K ||
            input->ne[2] != 1 || input->ne[3] != 1) {
        return res;
    }
    res.xin = ggml_is_contiguous(input) ? input : ggml_cont(ctx, input);
    res.start = ggml_custom_4d(ctx, GGML_TYPE_F32, e->N, input->ne[1], 1, 1, &res.xin, 1, lin_op_cpu, 1, &e->start);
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
