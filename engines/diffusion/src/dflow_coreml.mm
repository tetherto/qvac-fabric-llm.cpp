#include "dflow_coreml.h"
#include <array>
#include <stdexcept>
#include "coreml_utils.h"
#include "ggml-cpp.h"
#ifdef GGML_USE_METAL
#include "ggml-metal.h"
#endif

namespace DFlowNative {
    struct CoreMLPrefix {
        std::array<MLModel*, 6> models{};
        std::vector<int64_t> shape;
        std::vector<float> staging;
    };

    std::shared_ptr<CoreMLPrefix> load_prefix(const std::string& path, ggml_backend_t backend, int64_t tokens) {
#ifdef GGML_USE_METAL
        if (!ggml_backend_is_metal(backend))
            throw std::runtime_error("DFlow Core ML prefix requires Metal");
#else
        throw std::runtime_error("DFlow Core ML prefix requires a Metal build");
#endif
        auto prefix = std::make_shared<CoreMLPrefix>();
        @autoreleasepool {
            auto units  = sd_coreml::compute_units_from_env();
            auto config = sd_coreml::model_config(units, "", "DFlow");
            for (size_t i = 0; i < prefix->models.size(); ++i) {
                auto file      = path + "/prefix_layers." + std::to_string(i) + ".mlmodelc";
                NSURL* url     = [NSURL fileURLWithPath:@(file.c_str())];
                NSError* error = nil;
                MLModel* model = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
                if (!model)
                    throw std::runtime_error("DFlow: cannot load " + file + ": " + (error.localizedDescription.UTF8String ?: "unknown Core ML error"));
                auto input  = model.modelDescription.inputDescriptionsByName[@"x"];
                auto output = model.modelDescription.outputDescriptionsByName[@"y"];
                auto shape  = sd_coreml::declared_shape(input);
                if (shape.size() != 3 || shape[0] != 1 || shape[1] <= 4 || shape[1] >= 16383 || shape[2] != 2304 ||
                    (i && shape != prefix->shape) || sd_coreml::declared_shape(output) != shape ||
                    sd_coreml::declared_type(input) != MLMultiArrayDataTypeFloat32 ||
                    sd_coreml::declared_type(output) != MLMultiArrayDataTypeFloat32)
                    throw std::runtime_error("DFlow: incompatible prefix model " + file);
                if (shape[1] != tokens) {
                    LOG_WARN("DFlow: Core ML prefix expects %lld tokens, got %lld. Using Metal.", (long long)shape[1], (long long)tokens);
                    return {};
                }
                prefix->shape     = shape;
                prefix->models[i] = model;
            }
            LOG_INFO("DFlow: six Core ML prefix MLPs, %lld tokens, %s", (long long)prefix->shape[1], sd_coreml::compute_units_name(units));
        }
        return prefix;
    }

    static void predict(CoreMLPrefix& prefix, size_t layer, ggml_tensor* out) {
        auto x = out->src[0];
        if (!x || x->type != GGML_TYPE_F32 || x->ne[0] != 2304 || x->ne[1] != prefix.shape[1] ||
            !ggml_is_matrix(x) || !ggml_is_contiguous(x) || out->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, out) || !ggml_is_contiguous(out))
            throw std::runtime_error("DFlow: unexpected prefix activation");
        @autoreleasepool {
            const float* data = nullptr;
#if defined(GGML_USE_METAL) && defined(GGML_METAL_CUSTOM_OPS)
            if (ggml_backend_metal_tensor_is_shared(x))
                data = static_cast<const float*>(x->data);
#endif
            if (!data) {
                prefix.staging.resize(ggml_nelements(x));
                ggml_backend_tensor_get(x, prefix.staging.data(), 0, ggml_nbytes(x));
                data = prefix.staging.data();
            }
            NSError* error = nil;
            auto input     = sd_coreml::wrap(data, prefix.shape, &error);
            auto feed      = input ? [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x" : input} error:&error] : nil;
            auto result    = feed ? [prefix.models[layer] predictionFromFeatures:feed error:&error] : nil;
            auto y         = [result featureValueForName:@"y"].multiArrayValue;
            if (!y || y.dataType != MLMultiArrayDataTypeFloat32 || ![y.shape isEqual:input.shape] ||
                y.strides[1].longLongValue != 2304 || y.strides[2].longLongValue != 1)
                throw std::runtime_error("DFlow: invalid Core ML prefix output");
            ggml_backend_tensor_set(out, y.dataPointer, 0, ggml_nbytes(out));
        }
    }

    void compute_prefix(CoreMLPrefix& prefix, ggml_backend_t backend, ggml_cgraph* graph, const std::vector<ggml_tensor*>& mlps) {
        if (mlps.size() != prefix.models.size())
            throw std::runtime_error("DFlow: unexpected prefix depth");
        const int n = ggml_graph_n_nodes(graph);
        ggml_context_ptr ctx(ggml_init({ggml_graph_overhead_custom(n, false), nullptr, true}));
        if (!ctx)
            throw std::runtime_error("DFlow: graph allocation failed");
        auto segment = ggml_new_graph_custom(ctx.get(), n, false);
        auto flush   = [&]() {
            if (ggml_graph_n_nodes(segment) && ggml_backend_graph_compute(backend, segment) != GGML_STATUS_SUCCESS)
                throw std::runtime_error("DFlow: Metal graph execution failed");
            ggml_backend_synchronize(backend);
            ggml_graph_clear(segment);
        };
        // Split on explicit MLP edges, independent of the Metal backend's fusion patterns.
        size_t layer = 0;
        for (int i = 0; i < n; ++i) {
            auto node = ggml_graph_node(graph, i);
            if (layer < mlps.size() && node == mlps[layer]) {
                flush();
                predict(prefix, layer++, node);
            } else {
                ggml_graph_add_node(segment, node);
            }
        }
        if (layer != mlps.size())
            throw std::runtime_error("DFlow: incomplete prefix graph");
        flush();
    }
}
