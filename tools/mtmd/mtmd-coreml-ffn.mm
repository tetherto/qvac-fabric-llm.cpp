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

// a supported vision encoder and its bundled template; Core ML takes coreml_channels, Metal the rest
struct encoder_shape {
    int n_layers;
    int hidden;
    int ffn_channels;
    int coreml_channels;
    const char * dir;
    const unsigned char * program;
    size_t program_size;
    const unsigned char * manifest;
    size_t manifest_size;
    const unsigned char * layout;
    size_t layout_size;
};

#define FFN_TEMPLATE(S) \
    ffn_gelu_##S##_model_mlmodel, sizeof(ffn_gelu_##S##_model_mlmodel), \
    ffn_gelu_##S##_Manifest_json, sizeof(ffn_gelu_##S##_Manifest_json), \
    ffn_gelu_##S##_layout_txt, sizeof(ffn_gelu_##S##_layout_txt)

// splits chosen by measured encode speed and embedding error. Metal takes a column view of ffn_down, so its
// channel count only has to be a multiple of that weight's block size, not of 256: 9B's 4304-column ffn_down
// can only be F16, BF16 or F32
const encoder_shape encoder_shapes[] = {
    // Qwen3.5-0.8B
    {12, 768, 3072, 2304, "gelu-f16-h768-c2304", FFN_TEMPLATE(h768_c2304)},
    // Qwen3.5-2B and 4B
    {24, 1024, 4096, 3072, "gelu-f16-h1024-c3072", FFN_TEMPLATE(h1024_c3072)},
    // Qwen3.5-9B
    {27, 1152, 4304, 3072, "gelu-f16-h1152-c3072", FFN_TEMPLATE(h1152_c3072)},
};
#undef FFN_TEMPLATE

const encoder_shape * find_shape(int n_layers, int hidden, int ffn_channels) {
    for (const auto & shape : encoder_shapes) {
        if (shape.n_layers == n_layers && shape.hidden == hidden && shape.ffn_channels == ffn_channels) { return &shape; }
    }
    return nullptr;
}

// each chunk adds about 7 graph nodes per layer; keep the graph within its fixed max_nodes
constexpr int max_chunks = 32;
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
    int metal_channels = 0;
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
                ggml_backend_metal_shared_event(backend, (__bridge void *) state.done, layer.started.front(), true);
                layer.started.pop_front();
                return true;
            }
            auto * x = dst->src[0];
            require(ggml_backend_metal_tensor_is_shared(x) && ggml_backend_metal_tensor_is_shared(dst),
                "Core ML FFN requires shared Metal tensors");
            NSError * failure = nil;
            MLMultiArray * array = bind_array(static_cast<float *>(x->data), hidden, &failure);
            require(array, failure_message(failure, "Core ML input binding failed"));
            MLDictionaryFeatureProvider * features = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": array} error:&failure];
            require(features, failure_message(failure, "Core ML input provider failed"));
            const uint64_t value = ++state.sequence;
            layer.started.push_back(value);
            ggml_backend_metal_shared_event(backend, (__bridge void *) state.ready, value, false);
            ffn_layer * worker = &layer;
            mtmd_coreml_ffn * owner = &state;
            float * output = static_cast<float *>(dst->data);
            dispatch_async(state.queue, ^{
                @autoreleasepool {
                    try {
                        require([owner->ready waitUntilSignaledValue:value timeoutMS:60000], "Core ML FFN input wait timed out");
                        predict(worker->model, features, output, hidden);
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

otf_template builtin_template(const encoder_shape & shape) {
    otf_template result;
    result.dir = shape.dir;
    result.program.assign(shape.program, shape.program + shape.program_size);
    result.manifest.assign(reinterpret_cast<const char *>(shape.manifest), shape.manifest_size);
    result.layout_text.assign(reinterpret_cast<const char *>(shape.layout), shape.layout_size);
    std::istringstream input(result.layout_text);
    result.parse(input);
    require(result.hidden == shape.hidden && result.channels == shape.coreml_channels, "invalid bundled FFN template");
    return result;
}
} // namespace

size_t mtmd_coreml_ffn_resident_bytes(const mtmd_model & model) {
    const auto & hp = model.hparams;
    const encoder_shape * shape = find_shape(int(model.layers.size()), hp.n_embd, hp.n_ff);
    if (model.modality != MTMD_MODALITY_VISION || model.proj_type != PROJECTOR_TYPE_QWEN3VL || !shape || hp.ffn_op != FFN_GELU) {
        return 0;
    }
    for (const auto & layer : model.layers) {
        if (layer.has_deepstack()) { return 0; }
    }
    // FP16 up and down weights and up bias of the Core ML channels, in the layers from first_layer on
    const size_t per_layer = (2 * size_t(shape->coreml_channels) * shape->hidden + shape->coreml_channels) * sizeof(uint16_t);
    return per_layer * (model.layers.size() - model.layers.size() / 2);
}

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
            const encoder_shape * shape = find_shape(int(model.layers.size()), hp.n_embd, hp.n_ff);
            require(model.modality == MTMD_MODALITY_VISION && model.proj_type == PROJECTOR_TYPE_QWEN3VL && shape && hp.ffn_op == FFN_GELU,
                "Core ML FFN supports the Qwen3.5-0.8B (12 layers, 768 hidden, 3072 FFN channels), 2B/4B (24 layers, 1024 hidden, 4096 FFN "
                "channels) and 9B (27 layers, 1152 hidden, 4304 FFN channels) vision encoders with GELU");
            const int metal_channels = shape->ffn_channels - shape->coreml_channels;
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
            const auto tmpl = builtin_template(*shape);
            const auto cache = otf_cache_dir(cache_dir, mmproj_path, tmpl);
            auto state = std::make_unique<mtmd_coreml_ffn>();
            state->hidden = hp.n_embd;
            state->channels = hp.n_ff;
            state->metal_channels = metal_channels;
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
    const int64_t m = runtime->metal_channels;
    const int64_t n = ggml_nrows(input);
    const int64_t chunks = n / rows + (n % rows >= min_tokens ? 1 : 0);
    if (n < min_tokens || chunks > max_chunks) {
        return nullptr;
    }
    input = ggml_reshape_2d(ctx, input, hidden, n);
    auto & layer = *runtime->layers[il];
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> started;
    for (int64_t c = 0; c < chunks; ++c) {
        const int64_t count = std::min<int64_t>(rows, n - c * rows);
        auto * x = ggml_view_2d(ctx, input, hidden, count, input->nb[1], c * rows * input->nb[1]);
        if (count < rows) { x = ggml_pad(ctx, x, 0, rows - count, 0, 0); }
        auto * start = ggml_custom_4d(ctx, GGML_TYPE_F32, hidden, rows, 1, 1, &x, 1, coreml_op_cpu, 1, &layer.start);
        ggml_build_forward_expand(graph, start);
        started.emplace_back(start, x);
    }
    auto * u = ggml_add(ctx, ggml_mul_mat(ctx, ggml_view_2d(ctx, up, hidden, m, up->nb[1], 0), input), ggml_view_1d(ctx, up_b, m, 0));
    auto * gpu = ggml_mul_mat(ctx, ggml_view_2d(ctx, down, m, down->ne[1], down->nb[1], 0), ggml_gelu(ctx, u));
    ggml_build_forward_expand(graph, gpu);
    std::vector<ggml_tensor *> parts;
    for (int64_t c = 0; c < chunks; ++c) {
        // the identity op waits on the GPU and keeps the input alive until the worker has read it
        ggml_tensor * dependencies[] = {started[c].second, gpu};
        auto * finish = ggml_custom_inplace(ctx, started[c].first, dependencies, 2, coreml_op_cpu, 1, &layer.finish);
        auto * partial = ggml_view_2d(ctx, finish, hidden, rows, finish->nb[1], 0);
        const int64_t count = std::min<int64_t>(rows, n - c * rows);
        if (count < rows) { partial = ggml_view_2d(ctx, partial, hidden, count, partial->nb[1], 0); }
        parts.push_back(partial);
    }
    if (chunks * rows < n) {
        // rows after the last chunk run the Core ML channels on Metal
        const int64_t first = chunks * rows, count = n - first, rest = channels - m;
        auto * x = ggml_view_2d(ctx, input, hidden, count, input->nb[1], first * input->nb[1]);
        auto * ut = ggml_add(ctx, ggml_mul_mat(ctx, ggml_view_2d(ctx, up, hidden, rest, up->nb[1], m * up->nb[1]), x),
            ggml_view_1d(ctx, up_b, rest, m * ggml_element_size(up_b)));
        auto * dt = ggml_mul_mat(ctx, ggml_view_2d(ctx, down, rest, hidden, down->nb[1], ggml_row_size(down->type, m)), ggml_gelu(ctx, ut));
        parts.push_back(dt);
    }
    // join neighbours pairwise so each row is copied about log2(parts) times; the finish ops keep the start order
    while (parts.size() > 1) {
        size_t joined = 0;
        for (size_t i = 0; i < parts.size(); i += 2) {
            parts[joined++] = i + 1 < parts.size() ? ggml_concat(ctx, parts[i], parts[i + 1], 1) : parts[i];
        }
        parts.resize(joined);
    }
    return ggml_add(ctx, ggml_add(ctx, gpu, parts[0]), down_b);
}
