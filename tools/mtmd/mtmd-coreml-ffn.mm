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
struct encoder_shape {
    int n_layers;
    int hidden;
    int ffn_channels;
    int coreml_channels;
    bool gated;
    int first_layer;
    int rows;
    int min_rows;
    const char * dir;
    const unsigned char * program;
    size_t program_size;
    const unsigned char * manifest;
    size_t manifest_size;
    const unsigned char * layout;
    size_t layout_size;
};

#define FFN_TEMPLATE(S) \
    ffn_##S##_model_mlmodel, sizeof(ffn_##S##_model_mlmodel), \
    ffn_##S##_Manifest_json, sizeof(ffn_##S##_Manifest_json), \
    ffn_##S##_layout_txt, sizeof(ffn_##S##_layout_txt)

// splits chosen by measured encode speed and embedding error. Metal takes a column view of ffn_down, so its
// channel count only has to be a multiple of that weight's block size, not of 256: 9B's 4304-column ffn_down
// can only be F16, BF16 or F32
const encoder_shape encoder_shapes[] = {
    // Qwen3.5-0.8B
    {12, 768, 3072, 2304, false, 6, 512, 256, "gelu-f16-h768-c2304", FFN_TEMPLATE(gelu_h768_c2304)},
    // Qwen3.5-2B and 4B
    {24, 1024, 4096, 3072, false, 12, 512, 256, "gelu-f16-h1024-c3072", FFN_TEMPLATE(gelu_h1024_c3072)},
    // Qwen3.5-9B
    {27, 1152, 4304, 3072, false, 13, 512, 256, "gelu-f16-h1152-c3072", FFN_TEMPLATE(gelu_h1152_c3072)},
    // Cohere Transcribe 2.0
    {48, 1280, 3840, 2048, true, 12, 256, 96, "swiglu-f16-h1280-c2048-r256", FFN_TEMPLATE(cohere)},
};
#undef FFN_TEMPLATE

const encoder_shape * find_shape(const mtmd_model & model) {
    const auto & hp = model.hparams;
    const bool cohere = model.modality == MTMD_MODALITY_AUDIO &&
        model.proj_type == PROJECTOR_TYPE_COHERE_ASR_V2 && hp.swiglu_clamp == 0;
    const bool vision = model.modality == MTMD_MODALITY_VISION &&
        model.proj_type == PROJECTOR_TYPE_QWEN3VL && hp.ffn_op == FFN_GELU;
    if (!cohere && !vision) { return nullptr; }
    for (const auto & shape : encoder_shapes) {
        if (shape.gated == cohere && shape.n_layers == int(model.layers.size()) &&
                shape.hidden == hp.n_embd && shape.ffn_channels == hp.n_ff) {
            return &shape;
        }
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

MLMultiArray * bind_array(float * data, int rows, int hidden, NSError ** failure) {
    return [[MLMultiArray alloc] initWithDataPointer:data shape:@[@(rows), @(hidden)]
        dataType:MLMultiArrayDataTypeFloat32 strides:@[@(hidden), @1] deallocator:nil error:failure];
}

void predict(MLModel * model, MLDictionaryFeatureProvider * features, float * output, int rows, int hidden) {
    NSError * failure = nil;
    MLMultiArray * backing = bind_array(output, rows, hidden, &failure);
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
    int rows = 0;
    int min_rows = 0;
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
            MLMultiArray * array = bind_array(static_cast<float *>(x->data), state.rows, hidden, &failure);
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
                        predict(worker->model, features, output, owner->rows, owner->hidden);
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

bool supported_projection(const ggml_tensor * weights, const ggml_tensor * bias, int in, int out, int split) {
    return weights && bias && weights->ne[0] == in && weights->ne[1] == out &&
        bias->type == GGML_TYPE_F32 && bias->ne[0] == out && split % ggml_blck_size(weights->type) == 0 &&
        ggml_backend_metal_tensor_is_shared(weights);
}

void validate_layers(const mtmd_model & model, bool cohere, int split, int down_split, int first_layer) {
    const auto & hp = model.hparams;
    for (size_t i = first_layer; i < model.layers.size(); ++i) {
        const auto & layer = model.layers[i];
        require(supported_projection(layer.ff_up_w, layer.ff_up_b, hp.n_embd, hp.n_ff, split) &&
                supported_projection(layer.ff_down_w, layer.ff_down_b, hp.n_ff, hp.n_embd, down_split),
                "Core ML FFN needs dense biased projections with shared Metal storage");
        if (cohere) {
            require(supported_projection(layer.ff_gate_w, layer.ff_gate_b, hp.n_embd, hp.n_ff, split),
                    "Core ML SwiGLU requires a dense biased gate projection with shared Metal storage");
        } else {
            require(!layer.ff_gate_w && !layer.has_deepstack(), "Core ML FFN requires a GELU vision encoder without deepstack");
        }
    }
}
} // namespace

size_t mtmd_coreml_ffn_resident_bytes(const mtmd_model & model) {
    const encoder_shape * shape = find_shape(model);
    if (!shape) { return 0; }
    for (const auto & layer : model.layers) {
        if (layer.has_deepstack()) { return 0; }
    }
    const size_t projections = shape->gated ? 3 : 2;
    const size_t per_channel = projections * shape->hidden + (projections - 1);
    return per_channel * sizeof(uint16_t) * shape->coreml_channels * (model.layers.size() - shape->first_layer);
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
            const encoder_shape * shape = find_shape(model);
            require(shape, "unsupported Core ML FFN encoder or projection dimensions");
            const bool cohere = shape->gated;
            const auto tmpl = builtin_template(*shape);
            const auto cache = otf_cache_dir(cache_dir, mmproj_path, tmpl);
            auto state = std::make_unique<mtmd_coreml_ffn>();
            state->hidden = hp.n_embd;
            state->channels = hp.n_ff;
            state->metal_channels = hp.n_ff - tmpl.channels;
            state->rows = shape->rows;
            state->min_rows = shape->min_rows;
            state->first_layer = shape->first_layer;
            validate_layers(model, cohere, hp.n_embd, state->metal_channels, cohere ? state->first_layer : 0);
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
                    NSURL * url = otf_compiled(tmpl, cache, int(i), state->metal_channels, [&]() -> const otf_layer & {
                        weights.read(mmproj_path, int(i), cohere ? "a.blk." : "v.blk.", cohere, cohere);
                        return weights;
                    }, exported, compiled);
                    exported_total += exported;
                    compiled_total += compiled;
                    NSError * failure = nil;
                    layer->model = [MLModel modelWithContentsOfURL:url configuration:configuration error:&failure];
                    require(layer->model, failure_message(failure, "Core ML FFN load failed"));
                    MLMultiArray * zeros = [[MLMultiArray alloc] initWithShape:@[@(state->rows), @(hp.n_embd)] dataType:MLMultiArrayDataTypeFloat32 error:&failure];
                    require(zeros, "Core ML FFN warm-up input allocation failed");
                    memset(zeros.dataPointer, 0, size_t(state->rows) * hp.n_embd * sizeof(float));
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
            LOG_INF("%s: Core ML FFN: %s layers %d-%zu, %d Metal channels; export %.1f s, compile %.1f s; cache %s\n", __func__,
                cohere ? "Cohere audio" : "vision", state->first_layer, model.layers.size() - 1, state->metal_channels,
                exported_total, compiled_total, cache.c_str());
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
    const auto predictions = runtime->sequence - runtime->checked_sequence;
    runtime->checked_sequence = runtime->sequence;
    // a graph that stopped between a start and its finish leaves that start queued; the next finish must not wait on it
    bool stopped = false;
    for (auto & layer : runtime->layers) {
        if (!layer) { continue; }
        stopped = stopped || !layer->started.empty();
        layer->started.clear();
    }
    std::lock_guard<std::mutex> lock(runtime->error_mutex);
    if (runtime->error.empty()) {
        if (!stopped && predictions) {
            LOG_DBG("%s: completed %" PRIu64 " Core ML FFN predictions\n", __func__, predictions);
        }
        return !stopped;
    }
    LOG_ERR("%s: Core ML FFN: %s\n", __func__, runtime->error.c_str());
    runtime->error.clear();
    runtime->failed.store(false);
    return false;
}

ggml_tensor * mtmd_coreml_ffn_build(mtmd_coreml_ffn * runtime, ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * input,
        ggml_tensor * up, ggml_tensor * up_b, ggml_tensor * down, ggml_tensor * down_b, int il,
        ggml_tensor * gate, ggml_tensor * gate_b) {
    if (!runtime || il < runtime->first_layer || size_t(il) >= runtime->layers.size() || input->type != GGML_TYPE_F32 ||
        input->ne[0] != runtime->hidden || !ggml_is_contiguous(input)) {
        return nullptr;
    }
    const int64_t hidden = runtime->hidden;
    const int64_t channels = runtime->channels;
    const int64_t m = runtime->metal_channels;
    const int64_t rows = runtime->rows;
    const int64_t n = ggml_nrows(input);
    const int64_t chunks = n / rows + (n % rows >= runtime->min_rows ? 1 : 0);
    if (chunks == 0 || chunks > max_chunks) {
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
    auto partial_ffn = [&](ggml_tensor * x, int64_t first, int64_t count) {
        auto project = [&](ggml_tensor * weights, ggml_tensor * bias) {
            auto * w = ggml_view_2d(ctx, weights, hidden, count, weights->nb[1], first * weights->nb[1]);
            auto * b = ggml_view_1d(ctx, bias, count, first * ggml_element_size(bias));
            return ggml_add(ctx, ggml_mul_mat(ctx, w, x), b);
        };
        auto * u = project(up, up_b);
        auto * activated = gate ? ggml_swiglu_split(ctx, project(gate, gate_b), u) : ggml_gelu(ctx, u);
        auto * w = ggml_view_2d(ctx, down, count, hidden, down->nb[1], ggml_row_size(down->type, first));
        return ggml_mul_mat(ctx, w, activated);
    };
    auto * gpu = partial_ffn(input, 0, m);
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
        parts.push_back(partial_ffn(x, m, rest));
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
