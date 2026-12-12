#include "mtmd-coreml-ffn.h"
#include "mtmd-model.h"
#include "mtmd-impl.h"
#include "llama-coreml-ffn-export.h"
#include "ggml-metal.h"

#import <CoreML/CoreML.h>
#import <Metal/Metal.h>

#include <atomic>
#include <deque>
#include <memory>
#include <mutex>

#include "mtmd-coreml-ffn-templates.inc"

namespace {
constexpr int rows = 512;
constexpr int min_tokens = 256;
// the Qwen3.5-2B/4B vision encoder and the bundled template gelu-f16-h1024-c3072
constexpr int n_layers = 24;
constexpr int hidden_size = 1024;
constexpr int ffn_channels = 4096;
constexpr int coreml_channels = 3072;
constexpr int metal_channels = ffn_channels - coreml_channels;
// larger encodes keep the normal FFN: their speed with the sidecar is not measured, and a layer's GPU wait lasts all
// of its chunks
constexpr int max_chunks = 32;
// upper bound on waiting for the GPU to reach a layer: a stall fails the encode instead of hanging
constexpr uint64_t input_wait_ms = 60000;
std::mutex registry_mutex;
size_t registered_runtimes = 0;

void require(bool condition, const std::string & message) {
    if (!condition) { throw std::runtime_error(message); }
}

std::string failure_message(NSError * failure, const char * fallback) {
    return failure ? failure.localizedDescription.UTF8String : fallback;
}

struct ffn_layer;
struct ffn_call {
    ffn_layer * layer;
    bool finish;
};

struct ffn_layer {
    mtmd_coreml_ffn * owner;
    MLModel * model = nil;
    ffn_call start{this, false};
    ffn_call finish{this, true};
    std::deque<uint64_t> started;
};

void coreml_op_cpu(ggml_tensor *, int, int, void *) {
    GGML_ABORT("mtmd Core ML FFN custom operations require Metal");
}

MLMultiArray * bind_array(float * data, int hidden, NSError ** failure) {
    return [[MLMultiArray alloc] initWithDataPointer:data shape:@[@(rows), @(hidden)]
        dataType:MLMultiArrayDataTypeFloat32 strides:@[@(hidden), @1] deallocator:nil error:failure];
}

void predict(MLModel * model, MLDictionaryFeatureProvider * features, float * output, int hidden) {
    NSError * failure = nil;
    MLMultiArray * backing = bind_array(output, hidden, &failure);
    require(backing, failure_message(failure, "Core ML output binding failed"));
    MLPredictionOptions * options = [[MLPredictionOptions alloc] init];
    options.outputBackings = @{@"y": backing};
    id<MLFeatureProvider> result = [model predictionFromFeatures:features options:options error:&failure];
    require(result, failure_message(failure, "Core ML FFN prediction failed"));
    MLMultiArray * y = [result featureValueForName:@"y"].multiArrayValue;
    require(y && y.dataType == MLMultiArrayDataTypeFloat32 && y.shape.count == 2 &&
        y.shape[0].intValue == rows && y.shape[1].intValue == hidden, "invalid Core ML FFN output");
    if (y.dataPointer != output) {
        const float * data = static_cast<const float *>(y.dataPointer);
        const size_t s0 = y.strides[0].unsignedLongLongValue;
        const size_t s1 = y.strides[1].unsignedLongLongValue;
        for (int r = 0; r < rows; ++r) {
            for (int c = 0; c < hidden; ++c) { output[r * hidden + c] = data[r * s0 + c * s1]; }
        }
    }
}

bool execute(ggml_backend_t backend, ggml_tensor * dst, void * userdata);
} // namespace

struct mtmd_coreml_ffn {
    int hidden = 0;
    int channels = 0;
    int first_layer = 0; // earlier layers keep the normal FFN: FP16 errors there grow through the later layers
    std::vector<std::unique_ptr<ffn_layer>> layers;
    id<MTLSharedEvent> ready = nil;
    id<MTLSharedEvent> done = nil;
    dispatch_queue_t queue = nil;
    uint64_t sequence = 0;
    uint64_t checked_sequence = 0;
    std::atomic<bool> failed{false};
    bool registered = false;
    std::mutex error_mutex;
    std::string error;

    ~mtmd_coreml_ffn() {
        if (queue) { dispatch_sync(queue, ^{}); }
        if (registered) {
            std::lock_guard<std::mutex> lock(registry_mutex);
            if (--registered_runtimes == 0) { ggml_backend_metal_set_custom_serial(coreml_op_cpu, nullptr); }
        }
    }

    void fail(const std::string & message) {
        std::lock_guard<std::mutex> lock(error_mutex);
        if (error.empty()) { error = message; }
        failed.store(true);
    }
};

namespace {
bool execute(ggml_backend_t backend, ggml_tensor * dst, void * userdata) {
    auto & call = *static_cast<ffn_call *>(userdata);
    auto & layer = *call.layer;
    auto & state = *layer.owner;
    const int hidden = state.hidden;
    @autoreleasepool {
        try {
            if (call.finish) {
                require(!layer.started.empty(), "Core ML FFN finish without start");
                const uint64_t value = layer.started.front();
                // a GPU wait committed long before its event fires hits the GPU timeout: commit it once the GPU reaches this layer
                require([state.ready waitUntilSignaledValue:value timeoutMS:input_wait_ms], "Core ML FFN input wait timed out");
                ggml_backend_metal_shared_event(backend, (__bridge void *) state.done, value, true);
                layer.started.pop_front();
                return true;
            }
            // one start per layer: src[0] is the layer input, src[1] the padded last chunk, dst one block of rows per chunk
            auto * input = dst->src[0];
            auto * padded = dst->src[1];
            const int64_t chunks = dst->ne[1] / rows;
            const int64_t full = padded ? chunks - 1 : chunks;
            require(ggml_backend_metal_tensor_is_shared(input) && (!padded || ggml_backend_metal_tensor_is_shared(padded)) &&
                ggml_backend_metal_tensor_is_shared(dst), "Core ML FFN requires shared Metal tensors");
            NSMutableArray<MLDictionaryFeatureProvider *> * inputs = [NSMutableArray arrayWithCapacity:chunks];
            for (int64_t c = 0; c < chunks; ++c) {
                void * x = c < full ? static_cast<char *>(input->data) + c * rows * input->nb[1] : padded->data;
                NSError * failure = nil;
                MLMultiArray * array = bind_array(static_cast<float *>(x), hidden, &failure);
                require(array, failure_message(failure, "Core ML input binding failed"));
                MLDictionaryFeatureProvider * features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": array} error:&failure];
                require(features, failure_message(failure, "Core ML input provider failed"));
                [inputs addObject:features];
            }
            const uint64_t value = ++state.sequence;
            layer.started.push_back(value);
            ggml_backend_metal_shared_event(backend, (__bridge void *) state.ready, value, false);
            ffn_layer * worker = &layer;
            mtmd_coreml_ffn * owner = &state;
            char * output = static_cast<char *>(dst->data);
            const size_t stride = rows * dst->nb[1];
            dispatch_async(state.queue, ^{
                @autoreleasepool {
                    try {
                        require([owner->ready waitUntilSignaledValue:value timeoutMS:input_wait_ms], "Core ML FFN input wait timed out");
                        for (int64_t c = 0; c < chunks; ++c) {
                            // drain each prediction's temporaries before the next chunk
                            @autoreleasepool {
                                predict(worker->model, inputs[NSUInteger(c)], reinterpret_cast<float *>(output + c * stride), hidden);
                            }
                        }
                    } catch (const std::exception & e) { owner->fail(e.what()); }
                    owner->done.signaledValue = value;
                }
            });
            return true;
        } catch (const std::exception & e) {
            state.fail(e.what());
            return false;
        }
    }
}

otf_template builtin_template() {
    otf_template result;
    result.dir = "gelu-f16-h1024-c3072";
    result.program.assign(ffn_gelu_model_mlmodel, ffn_gelu_model_mlmodel + sizeof(ffn_gelu_model_mlmodel));
    result.manifest.assign(reinterpret_cast<const char *>(ffn_gelu_Manifest_json), sizeof(ffn_gelu_Manifest_json));
    result.layout_text.assign(reinterpret_cast<const char *>(ffn_gelu_layout_txt), sizeof(ffn_gelu_layout_txt));
    std::istringstream input(result.layout_text);
    result.parse(input);
    require(result.hidden == hidden_size && result.channels == coreml_channels, "invalid bundled FFN template");
    return result;
}
} // namespace

mtmd_coreml_ffn * mtmd_coreml_ffn_load(const mtmd_model & model, ggml_backend_t backend, const std::string & mmproj_path,
        const std::string & cache_dir, std::string & error) {
    @autoreleasepool {
        try {
            require(!cache_dir.empty(), "cache directory is required");
            if (@available(macOS 15.0, iOS 18.0, *)) {} else { throw std::runtime_error("Core ML FFN requires macOS 15 or iOS 18"); }
            // the shared events are created on the default Metal device
            ggml_backend_dev_t dev = backend ? ggml_backend_get_device(backend) : nullptr;
            require(dev && std::string(ggml_backend_dev_name(dev)) == "MTL0", "Core ML FFN requires the default Metal device");
            const auto & hp = model.hparams;
            require(model.modality == MTMD_MODALITY_VISION && model.proj_type == PROJECTOR_TYPE_QWEN3VL &&
                model.layers.size() == size_t(n_layers) && hp.n_embd == hidden_size && hp.n_ff == ffn_channels && hp.ffn_op == FFN_GELU,
                "Core ML FFN supports the Qwen3.5-2B/4B vision encoder (24 layers, 1024 hidden, 4096 FFN channels, GELU)");
            for (const auto & layer : model.layers) {
                require(layer.ff_up_w && layer.ff_up_b && layer.ff_down_w && layer.ff_down_b && !layer.ff_gate_w &&
                    layer.ff_up_w->ne[0] == hp.n_embd && layer.ff_up_w->ne[1] == hp.n_ff &&
                    layer.ff_down_w->ne[0] == hp.n_ff && layer.ff_down_w->ne[1] == hp.n_embd &&
                    layer.ff_up_b->type == GGML_TYPE_F32 && layer.ff_up_b->ne[0] == hp.n_ff &&
                    layer.ff_down_b->type == GGML_TYPE_F32 && layer.ff_down_b->ne[0] == hp.n_embd,
                    "every vision layer needs a dense FFN with biases and no gate");
                // not measured with the encoders that feed intermediate layers to the text model (Qwen3-VL)
                require(!layer.has_deepstack(), "Core ML FFN does not support deepstack vision encoders");
                // compute buffers use the same buffer type as the weights; private ones cannot be bound to Core ML
                require(ggml_backend_metal_tensor_is_shared(layer.ff_up_w) && ggml_backend_metal_tensor_is_shared(layer.ff_down_w),
                    "Core ML FFN requires shared Metal storage");
            }
            const auto tmpl = builtin_template();
            require(hp.n_ff - metal_channels == tmpl.channels, "template does not match the FFN");
            const auto cache = otf_cache_dir(cache_dir, mmproj_path, tmpl);
            auto state = std::make_unique<mtmd_coreml_ffn>();
            state->hidden = hp.n_embd;
            state->channels = hp.n_ff;
            state->first_layer = int(model.layers.size()) / 2;
            id<MTLDevice> device = MTLCreateSystemDefaultDevice();
            require(device, "no Metal device");
            state->ready = [device newSharedEvent];
            state->done = [device newSharedEvent];
            state->queue = dispatch_queue_create("mtmd-coreml-ffn", DISPATCH_QUEUE_SERIAL);
            require(state->ready && state->done && state->queue, "could not create Core ML FFN synchronization objects");
            MLModelConfiguration * configuration = [[MLModelConfiguration alloc] init];
            configuration.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
            double exported_total = 0, compiled_total = 0;
            state->layers.resize(model.layers.size());
            for (size_t i = state->first_layer; i < model.layers.size(); ++i) {
                @autoreleasepool {
                    auto layer = std::make_unique<ffn_layer>();
                    layer->owner = state.get();
                    otf_layer weights;
                    double exported = 0, compiled = 0;
                    NSURL * url = otf_compiled(tmpl, cache, int(i), metal_channels, [&]() -> const otf_layer & {
                        weights.read(mmproj_path, int(i), "v.blk.", false);
                        return weights;
                    }, exported, compiled);
                    exported_total += exported;
                    compiled_total += compiled;
                    NSError * failure = nil;
                    layer->model = [MLModel modelWithContentsOfURL:url configuration:configuration error:&failure];
                    require(layer->model, failure_message(failure, "Core ML FFN load failed"));
                    MLMultiArray * zeros = [[MLMultiArray alloc] initWithShape:@[@(rows), @(hp.n_embd)] dataType:MLMultiArrayDataTypeFloat32 error:&failure];
                    require(zeros, "Core ML FFN warm-up input allocation failed");
                    memset(zeros.dataPointer, 0, size_t(rows) * hp.n_embd * sizeof(float));
                    MLDictionaryFeatureProvider * features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": zeros} error:&failure];
                    require(features && [layer->model predictionFromFeatures:features error:&failure],
                        failure_message(failure, "Core ML FFN warm-up failed"));
                    state->layers[i] = std::move(layer);
                }
            }
            {
                std::lock_guard<std::mutex> lock(registry_mutex);
                ggml_backend_metal_set_custom_serial(coreml_op_cpu, execute);
                ++registered_runtimes;
                state->registered = true;
            }
            LOG_INF("%s: Core ML FFN: vision layers %d-%zu, %d Metal channels; export %.1f s, compile %.1f s; cache %s\n", __func__,
                state->first_layer, model.layers.size() - 1, metal_channels, exported_total, compiled_total, cache.c_str());
            return state.release();
        } catch (const std::exception & e) {
            error = e.what();
            return nullptr;
        }
    }
}

void mtmd_coreml_ffn_free(mtmd_coreml_ffn * runtime) { delete runtime; }

bool mtmd_coreml_ffn_check(mtmd_coreml_ffn * runtime) {
    if (!runtime) { return true; }
    if (runtime->sequence == runtime->checked_sequence && !runtime->failed.load()) { return true; }
    dispatch_sync(runtime->queue, ^{});
    runtime->checked_sequence = runtime->sequence;
    // a graph that stopped between a start and its finish leaves that start queued; the next finish must not wait on it
    bool stopped = false;
    for (auto & layer : runtime->layers) {
        if (!layer) { continue; }
        stopped = stopped || !layer->started.empty();
        layer->started.clear();
    }
    std::lock_guard<std::mutex> lock(runtime->error_mutex);
    if (runtime->error.empty()) { return !stopped; }
    LOG_ERR("%s: Core ML FFN: %s\n", __func__, runtime->error.c_str());
    runtime->error.clear();
    runtime->failed.store(false);
    return false;
}

ggml_tensor * mtmd_coreml_ffn_build(mtmd_coreml_ffn * runtime, ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * input,
        ggml_tensor * up, ggml_tensor * up_b, ggml_tensor * down, ggml_tensor * down_b, int il) {
    if (!runtime || il < runtime->first_layer || size_t(il) >= runtime->layers.size() || input->type != GGML_TYPE_F32 ||
        input->ne[0] != runtime->hidden || !ggml_is_contiguous(input)) {
        return nullptr;
    }
    const int64_t hidden = runtime->hidden;
    const int64_t channels = runtime->channels;
    const int64_t m = metal_channels;
    const int64_t n = ggml_nrows(input);
    const int64_t full = n / rows;
    const int64_t chunks = full + (n % rows >= min_tokens ? 1 : 0);
    if (n < min_tokens || chunks > max_chunks) {
        return nullptr;
    }
    input = ggml_reshape_2d(ctx, input, hidden, n);
    auto & layer = *runtime->layers[il];
    // one start and one finish per layer, so the GPU waits once whatever the chunk count
    ggml_tensor * args[] = {input, nullptr};
    if (chunks > full) {
        const int64_t count = n - full * rows;
        args[1] = ggml_pad(ctx, ggml_view_2d(ctx, input, hidden, count, input->nb[1], full * rows * input->nb[1]), 0, rows - count, 0, 0);
    }
    const int n_args = args[1] ? 2 : 1;
    auto * start = ggml_custom_4d(ctx, GGML_TYPE_F32, hidden, chunks * rows, 1, 1, args, n_args, coreml_op_cpu, 1, &layer.start);
    ggml_build_forward_expand(graph, start);
    auto * u = ggml_add(ctx, ggml_mul_mat(ctx, ggml_view_2d(ctx, up, hidden, m, up->nb[1], 0), input), ggml_view_1d(ctx, up_b, m, 0));
    auto * gpu = ggml_mul_mat(ctx, ggml_view_2d(ctx, down, m, down->ne[1], down->nb[1], 0), ggml_gelu(ctx, u));
    ggml_build_forward_expand(graph, gpu);
    // the identity op waits on the GPU and keeps the inputs alive until the worker has read them
    ggml_tensor * dependencies[] = {input, gpu, args[1]};
    auto * finish = ggml_custom_inplace(ctx, start, dependencies, n_args + 1, coreml_op_cpu, 1, &layer.finish);
    auto * ane = ggml_view_2d(ctx, finish, hidden, std::min(n, chunks * rows), finish->nb[1], 0);
    if (chunks * rows < n) {
        // rows after the last chunk run the Core ML channels on Metal
        const int64_t first = chunks * rows, count = n - first, rest = channels - m;
        auto * x = ggml_view_2d(ctx, input, hidden, count, input->nb[1], first * input->nb[1]);
        auto * ut = ggml_add(ctx, ggml_mul_mat(ctx, ggml_view_2d(ctx, up, hidden, rest, up->nb[1], m * up->nb[1]), x),
            ggml_view_1d(ctx, up_b, rest, m * ggml_element_size(up_b)));
        auto * dt = ggml_mul_mat(ctx, ggml_view_2d(ctx, down, rest, hidden, down->nb[1], ggml_row_size(down->type, m)), ggml_gelu(ctx, ut));
        ane = ggml_concat(ctx, ane, dt, 1);
    }
    return ggml_add(ctx, ggml_add(ctx, gpu, ane), down_b);
}
