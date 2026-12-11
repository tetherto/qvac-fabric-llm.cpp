#if !__has_feature(objc_arc)
#error "qwen_image_coreml.mm requires Objective-C ARC"
#endif

#include "qwen_image_coreml.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "coreml_utils.h"

namespace qwen_coreml {

    constexpr const char* kTag    = "coreml qwen image";
    constexpr int64_t kChannels   = 64;
    constexpr int64_t kHeads      = 32;
    constexpr int64_t kHeadDim    = 128;
    constexpr int64_t kRopePairs  = kHeadDim / 2;

    struct Function {
        std::string name;  // empty for a single-function model
        int64_t latent_h = 0;  // fixed size, or the largest one when any_size is set
        int64_t latent_w = 0;
        bool any_size    = false;
        int64_t prefix_min = 0;  // prefix lengths every chunk accepts
        int64_t prefix_max = 0;
        NSArray<MLModel*>* __strong stages = nil;  // loaded on first use
    };

    bool is_prefix_input(NSString* name) {
        return [name isEqualToString:@"context"] || [name isEqualToString:@"ref_tokens"] ||
               [name isEqualToString:@"prefix_index"] || [name isEqualToString:@"prefix_mask"] ||
               [name isEqualToString:@"prefix_rope_cos"] || [name isEqualToString:@"prefix_rope_sin"] ||
               [name isEqualToString:@"key_bias"];
    }

    bool is_engine_input(NSString* name) {
        return [name isEqualToString:@"latent"] || [name isEqualToString:@"timesteps"] ||
               [name isEqualToString:@"rope_cos"] || [name isEqualToString:@"rope_sin"] ||
               [name hasPrefix:@"prefix_k_"] || [name hasPrefix:@"prefix_v_"] || is_prefix_input(name);
    }

    // Every chunk input is an engine input or an earlier chunk's output, and the last chunk returns output. A model
    // that takes the new prefix (context) must return new_k_<i> and new_v_<i> for every layer.
    bool check_stages(const std::vector<MLModelDescription*>& stages, int* layers, bool* computes_prefix, std::string* error) {
        NSMutableSet<NSString*>* produced = [NSMutableSet set];
        int count                         = 0;
        for (size_t i = 0; i < stages.size(); ++i) {
            if (stages[i] == nil) {
                *error = "chunk " + std::to_string(i + 1) + " lacks this function";
                return false;
            }
            for (NSString* name in stages[i].inputDescriptionsByName) {
                if ([name hasPrefix:@"prefix_k_"])
                    ++count;
                if (![produced containsObject:name] && !is_engine_input(name)) {
                    *error = "chunk " + std::to_string(i + 1) + " takes '" + name.UTF8String +
                             "', which is neither an engine input nor an earlier chunk's output";
                    return false;
                }
            }
            [produced addObjectsFromArray:stages[i].outputDescriptionsByName.allKeys];
        }
        if (stages.back().outputDescriptionsByName[@"output"] == nil) {
            *error = "the last chunk has no 'output'";
            return false;
        }
        *layers          = count;
        *computes_prefix = stages.front().inputDescriptionsByName[@"context"] != nil;
        for (int layer = 0; *computes_prefix && layer < count; ++layer) {
            for (NSString* kind in @[ @"k", @"v" ]) {
                NSString* name = [NSString stringWithFormat:@"new_%@_%d", kind, layer];
                if (![produced containsObject:name]) {
                    *error = std::string("the chunks take a new prefix but do not return ") + name.UTF8String;
                    return false;
                }
            }
        }
        return true;
    }

    // Core ML reports a size range as its lower bound and the number of sizes in it.
    int64_t range_max(NSRange range) {
        if (range.length == 0 || range.length >= static_cast<NSUInteger>(INT64_MAX - range.location))
            return INT64_MAX;
        return static_cast<int64_t>(range.location + range.length - 1);
    }

    // A latent input declared with size ranges (export --size any) takes every size up to the ranges' upper bounds.
    bool latent_size(const std::vector<MLModelDescription*>& stages, int64_t* h, int64_t* w, bool* any_size) {
        for (MLModelDescription* stage : stages) {
            MLFeatureDescription* latent = stage.inputDescriptionsByName[@"latent"];
            std::vector<int64_t> shape   = sd_coreml::declared_shape(latent);
            if (shape.size() != 4 || shape[0] != 1 || shape[1] != kChannels)
                continue;
            MLMultiArrayShapeConstraint* constraint = latent.multiArrayConstraint.shapeConstraint;
            *any_size = constraint.type == MLMultiArrayShapeConstraintTypeRange;
            if (*any_size && constraint.sizeRangeForDimension.count == 4) {
                NSRange rh = constraint.sizeRangeForDimension[2].rangeValue;
                NSRange rw = constraint.sizeRangeForDimension[3].rangeValue;
                *h         = range_max(rh);
                *w         = range_max(rw);
            } else {
                *any_size = false;
                *h        = shape[2];
                *w        = shape[3];
            }
            return true;
        }
        return false;
    }

    // Every prefix_k_<i> must be [1, 32, P, 128] and every prefix_v_<i> [1, P, 32, 128]; P's bounds are those all of
    // them accept.
    bool prefix_bounds(const std::vector<MLModelDescription*>& stages, int64_t* min, int64_t* max, std::string* error) {
        *min = 1;
        *max = INT64_MAX;
        for (MLModelDescription* stage : stages) {
            for (NSString* name in stage.inputDescriptionsByName) {
                const bool is_k = [name hasPrefix:@"prefix_k_"];
                if (!is_k && ![name hasPrefix:@"prefix_v_"])
                    continue;
                MLMultiArrayConstraint* constraint = stage.inputDescriptionsByName[name].multiArrayConstraint;
                std::vector<int64_t> shape         = sd_coreml::declared_shape(stage.inputDescriptionsByName[name]);
                const size_t length_axis           = is_k ? 2 : 1;
                const size_t heads_axis            = is_k ? 1 : 2;
                if (shape.size() != 4 || shape[0] != 1 || shape[heads_axis] != kHeads || shape[3] != kHeadDim) {
                    *error = std::string(name.UTF8String) + " must be " +
                             (is_k ? "[1, 32, P, 128]" : "[1, P, 32, 128]") + ", the model declares " +
                             sd_coreml::shape_str(shape.data(), shape.size());
                    return false;
                }
                int64_t lo = shape[length_axis], hi = shape[length_axis];
                if (constraint.shapeConstraint.type == MLMultiArrayShapeConstraintTypeRange &&
                    constraint.shapeConstraint.sizeRangeForDimension.count == 4) {
                    NSRange range = constraint.shapeConstraint.sizeRangeForDimension[length_axis].rangeValue;
                    lo            = static_cast<int64_t>(range.location);
                    hi            = range_max(range);
                }
                *min = std::max(*min, lo);
                *max = std::min(*max, hi);
            }
        }
        if (*min > *max) {
            *error = "the chunks accept no common prefix length";
            return false;
        }
        return true;
    }

    bool accepts(const Function& f, int64_t h, int64_t w) {
        return f.any_size ? h <= f.latent_h && w <= f.latent_w : h == f.latent_h && w == f.latent_w;
    }

    bool accepts(const Function& f, int64_t h, int64_t w, int64_t prefix_length) {
        return accepts(f, h, w) && prefix_length >= f.prefix_min && prefix_length <= f.prefix_max;
    }

    // The last chunk returns [1, 64, h, w] or, for exports without a fixed size, [1, 64, h * w].
    bool output_shape_ok(MLMultiArray* array, int64_t h, int64_t w) {
        std::vector<int64_t> shape;
        for (NSNumber* d in array.shape)
            shape.push_back(d.longLongValue);
        return shape == std::vector<int64_t>{1, kChannels, h, w} || shape == std::vector<int64_t>{1, kChannels, h * w};
    }

    MLMultiArray* copy_array(const void* data, size_t element_size, MLMultiArrayDataType type, NSArray<NSNumber*>* shape,
                             std::string* error) {
        NSError* ns_error   = nil;
        MLMultiArray* array = [[MLMultiArray alloc] initWithShape:shape dataType:type error:&ns_error];
        if (array == nil) {
            *error = ns_error ? ns_error.localizedDescription.UTF8String : "allocation failed";
            return nil;
        }
        std::memcpy(array.dataPointer, data, static_cast<size_t>(array.count) * element_size);
        return array;
    }

    MLMultiArray* f32_array(const float* data, NSArray<NSNumber*>* shape, std::string* error) {
        return copy_array(data, sizeof(float), MLMultiArrayDataTypeFloat32, shape, error);
    }

    // Runs stages in order; each takes its inputs from values, and their outputs are added to values.
    bool run_stages(NSArray<MLModel*>* stages, NSMutableDictionary<NSString*, MLFeatureValue*>* values, const char* what,
                    std::string* error) {
        for (NSUInteger i = 0; i < stages.count; ++i) {
            MLModel* stage                                        = stages[i];
            NSMutableDictionary<NSString*, MLFeatureValue*>* feed = [NSMutableDictionary dictionary];
            for (NSString* name in stage.modelDescription.inputDescriptionsByName) {
                MLFeatureValue* value = values[name];
                if (value == nil) {
                    *error = std::string(what) + " chunk " + std::to_string(i + 1) + " input is unavailable: " + name.UTF8String;
                    return false;
                }
                feed[name] = value;
            }
            NSError* ns_error                     = nil;
            MLDictionaryFeatureProvider* provider = [[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:&ns_error];
            id<MLFeatureProvider> result          = provider ? [stage predictionFromFeatures:provider error:&ns_error] : nil;
            if (result == nil) {
                *error = std::string(what) + " chunk " + std::to_string(i + 1) + ": " +
                         (ns_error ? ns_error.localizedDescription.UTF8String : "prediction failed");
                return false;
            }
            for (NSString* name in result.featureNames)
                values[name] = [result featureValueForName:name];
        }
        return true;
    }

}  // namespace qwen_coreml

struct QwenImageCoreMLModel {
    std::vector<NSURL*> urls;
    MLComputeUnits compute_units = MLComputeUnitsCPUAndGPU;
    std::vector<qwen_coreml::Function> functions;  // one per image size or size range
    int layers           = 0;
    bool computes_prefix = false;  // the step also takes a new prefix and returns its K/V
    struct Prefix {
        int64_t length = 0;
        NSDictionary<NSString*, MLFeatureValue*>* __strong values = nil;
    };
    std::map<std::string, Prefix> prefixes;
    std::mutex mutex;

    bool load(qwen_coreml::Function& f, std::string* error) {
        MLModelConfiguration* config = sd_coreml::model_config(compute_units, f.name, qwen_coreml::kTag);
        if (config == nil) {
            *error = "multifunction models need macOS 15";
            return false;
        }
        for (qwen_coreml::Function& other : functions)
            other.stages = nil;  // one size resident at a time
        const auto start                 = std::chrono::steady_clock::now();
        NSMutableArray<MLModel*>* stages = [NSMutableArray array];
        for (NSURL* url : urls) {
            NSError* ns_error = nil;
            MLModel* stage    = [MLModel modelWithContentsOfURL:url configuration:config error:&ns_error];
            if (stage == nil) {
                *error = std::string(url.path.UTF8String) + ": " +
                         (ns_error ? ns_error.localizedDescription.UTF8String : "load failed");
                return false;
            }
            [stages addObject:stage];
        }
        f.stages = stages;
        LOG_INFO("%s: loaded %s on %s in %.2f s", qwen_coreml::kTag, f.name.empty() ? "the model" : f.name.c_str(),
                 sd_coreml::compute_units_name(compute_units),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return true;
    }
};

QwenImageCoreMLModel* qwen_image_coreml_open(const char* path, std::string* error) {
    @autoreleasepool {
        if (path == nullptr || path[0] == '\0') {
            *error = "Core ML model path is empty";
            return nullptr;
        }
        NSString* string_path = [NSString stringWithUTF8String:path];
        std::vector<std::string> paths = {path};
        BOOL is_dir                    = NO;
        NSString* extension            = string_path.pathExtension.lowercaseString;
        if ([[NSFileManager defaultManager] fileExistsAtPath:string_path isDirectory:&is_dir] && is_dir &&
            ![extension isEqualToString:@"mlmodelc"] && ![extension isEqualToString:@"mlpackage"]) {
            paths = sd_coreml::find_chunks(path, qwen_coreml::kTag);
            if (paths.empty()) {
                *error = "folder holds no Core ML chunks (chunk1.mlmodelc, chunk2.mlmodelc, ...)";
                return nullptr;
            }
        }
        auto model = std::make_unique<QwenImageCoreMLModel>();
        // The denoiser is compute bound; CPU and GPU outruns the Neural Engine on Max and Ultra chips.
        const char* units = std::getenv("SD_COREML_COMPUTE_UNITS");
        if (units != nullptr && units[0] != '\0')
            model->compute_units = sd_coreml::compute_units_from_env();
        for (const std::string& chunk : paths) {
            NSURL* url = sd_coreml::compiled_model_url(chunk, qwen_coreml::kTag);
            if (url == nil) {
                *error = "could not compile " + chunk;
                return nullptr;
            }
            model->urls.push_back(url);
        }
        std::vector<std::map<std::string, MLModelDescription*>> listed(model->urls.size());
        for (size_t i = 0; i < model->urls.size(); ++i) {
            for (const sd_coreml::ModelFunction& f : sd_coreml::list_functions(model->urls[i]))
                listed[i][f.name] = f.description;
        }
        auto add_function = [&](const std::string& name, const std::vector<MLModelDescription*>& stages) {
            int layers           = 0;
            bool computes_prefix = false;
            if (!qwen_coreml::check_stages(stages, &layers, &computes_prefix, error)) {
                *error = "Core ML Qwen-Image-2.1 function '" + name + "': " + *error;
                return false;
            }
            qwen_coreml::Function f;
            f.name = name;
            if (!qwen_coreml::latent_size(stages, &f.latent_h, &f.latent_w, &f.any_size)) {
                *error = "Core ML Qwen-Image-2.1 model needs a [1, 64, h, w] 'latent' input";
                return false;
            }
            if (!qwen_coreml::prefix_bounds(stages, &f.prefix_min, &f.prefix_max, error)) {
                *error = "Core ML Qwen-Image-2.1 function '" + name + "': " + *error;
                return false;
            }
            if (!model->functions.empty() && (model->layers != layers || model->computes_prefix != computes_prefix)) {
                *error = "Core ML Qwen-Image-2.1 functions take different numbers of layers or prefix inputs";
                return false;
            }
            model->layers          = layers;
            model->computes_prefix = computes_prefix;
            model->functions.push_back(f);
            return true;
        };
        auto stages_of = [&](const std::string& name) {
            std::vector<MLModelDescription*> stages;
            for (const auto& chunk : listed) {
                auto it = chunk.find(name);
                stages.push_back(it == chunk.end() ? nil : it->second);
            }
            return stages;
        };
        MLModelDescription* first = nil;
        if (!listed[0].empty()) {
            for (const auto& [name, description] : listed[0]) {
                if (!add_function(name, stages_of(name)))
                    return nullptr;
                first = description;
            }
        } else {
            qwen_coreml::Function probe;
            if (!model->load(probe, error))
                return nullptr;
            std::vector<MLModelDescription*> stages;
            for (MLModel* stage in probe.stages)
                stages.push_back(stage.modelDescription);
            if (!add_function("", stages))
                return nullptr;
            model->functions.back().stages = probe.stages;
            first = stages.front();
        }
        std::string sizes;
        for (const qwen_coreml::Function& f : model->functions)
            sizes += std::string(f.any_size ? " any up to " : " ") + std::to_string(f.latent_w * 16) + "x" +
                     std::to_string(f.latent_h * 16);
        LOG_INFO("%s: %zu chunk(s), %d layers, sizes:%s%s, compute units %s", qwen_coreml::kTag, model->urls.size(),
                 model->layers, sizes.c_str(), model->computes_prefix ? ", computes the prefix" : "",
                 sd_coreml::compute_units_name(model->compute_units));
        // The exporter records which Diffusers checkpoint it read; nothing ties that to the GGUF file.
        NSDictionary* creator = first.metadata[MLModelCreatorDefinedKey];
        NSString* source      = [creator[@"qwen21.source_sha256"] isKindOfClass:[NSString class]] ? creator[@"qwen21.source_sha256"] : nil;
        LOG_INFO("%s: exported from %s", qwen_coreml::kTag,
                 source ? ("Diffusers checkpoint with config and index SHA-256 " + std::string(source.UTF8String)).c_str()
                        : "an unrecorded checkpoint");
        return model.release();
    }
}

void qwen_image_coreml_close(QwenImageCoreMLModel* model) {
    delete model;
}

int qwen_image_coreml_layers(const QwenImageCoreMLModel* model) {
    return model ? model->layers : 0;
}

bool qwen_image_coreml_check_dims(const QwenImageCoreMLModel* model,
                                  int layers,
                                  int64_t hidden_size,
                                  int64_t head_dim,
                                  int64_t channels,
                                  std::string* error) {
    if (model == nullptr) {
        *error = "no Core ML model";
        return false;
    }
    if (model->layers != layers) {
        *error = "the Core ML model takes " + std::to_string(model->layers) + " layers of prefix K/V, the GGML model has " +
                 std::to_string(layers);
        return false;
    }
    using qwen_coreml::kChannels, qwen_coreml::kHeadDim, qwen_coreml::kHeads;
    if (hidden_size != kHeads * kHeadDim || head_dim != kHeadDim || channels != kChannels) {
        *error = "the Core ML model takes " + std::to_string(kHeads) + " heads of " + std::to_string(kHeadDim) +
                 " and " + std::to_string(kChannels) + " latent channels, the GGML model has hidden size " +
                 std::to_string(hidden_size) + ", head size " + std::to_string(head_dim) + " and " +
                 std::to_string(channels) + " channels";
        return false;
    }
    return true;
}

bool qwen_image_coreml_supports(const QwenImageCoreMLModel* model, int64_t latent_h, int64_t latent_w, int64_t prefix_length) {
    if (model == nullptr)
        return false;
    for (const qwen_coreml::Function& f : model->functions) {
        if (qwen_coreml::accepts(f, latent_h, latent_w, prefix_length))
            return true;
    }
    return false;
}

bool qwen_image_coreml_store_prefix(QwenImageCoreMLModel* model,
                                    const std::string& key,
                                    int64_t prefix_length,
                                    const std::function<bool(int layer, bool is_v, uint16_t* dst, size_t count)>& fill,
                                    std::string* error) {
    @autoreleasepool {
        std::lock_guard<std::mutex> lock(model->mutex);
        NSMutableDictionary<NSString*, MLFeatureValue*>* values = [NSMutableDictionary dictionary];
        NSArray<NSNumber*>* k_shape = @[ @1, @(qwen_coreml::kHeads), @(prefix_length), @(qwen_coreml::kHeadDim) ];
        NSArray<NSNumber*>* v_shape = @[ @1, @(prefix_length), @(qwen_coreml::kHeads), @(qwen_coreml::kHeadDim) ];
        for (int layer = 0; layer < model->layers; ++layer) {
            for (bool is_v : {false, true}) {
                NSError* ns_error   = nil;
                MLMultiArray* array = [[MLMultiArray alloc] initWithShape:is_v ? v_shape : k_shape
                                                                 dataType:MLMultiArrayDataTypeFloat16
                                                                    error:&ns_error];
                if (array == nil) {
                    *error = ns_error ? ns_error.localizedDescription.UTF8String : "prefix allocation failed";
                    return false;
                }
                __block bool ok = true;
                [array getMutableBytesWithHandler:^(void* bytes, NSInteger size, NSArray<NSNumber*>*) {
                  ok = fill(layer, is_v, static_cast<uint16_t*>(bytes), static_cast<size_t>(size) / sizeof(uint16_t));
                }];
                if (!ok) {
                    *error = "could not read the cached prefix of layer " + std::to_string(layer);
                    return false;
                }
                NSString* name = [NSString stringWithFormat:@"prefix_%@_%d", is_v ? @"v" : @"k", layer];
                values[name]   = [MLFeatureValue featureValueWithMultiArray:array];
            }
        }
        model->prefixes[key] = {prefix_length, values};
        return true;
    }
}

bool qwen_image_coreml_has_prefix(QwenImageCoreMLModel* model, const std::string& key, int64_t prefix_length) {
    std::lock_guard<std::mutex> lock(model->mutex);
    auto it = model->prefixes.find(key);
    return it != model->prefixes.end() && it->second.length == prefix_length;
}

void qwen_image_coreml_drop_prefix(QwenImageCoreMLModel* model, const std::string& key) {
    std::lock_guard<std::mutex> lock(model->mutex);
    model->prefixes.erase(key);
}

size_t qwen_image_coreml_drop_prefixes(QwenImageCoreMLModel* model) {
    if (model == nullptr)
        return 0;
    std::lock_guard<std::mutex> lock(model->mutex);
    const size_t count = model->prefixes.size();
    model->prefixes.clear();
    return count;
}

bool qwen_image_coreml_predict(QwenImageCoreMLModel* model,
                               const std::string& prefix_key,
                               const float* latent,
                               int64_t latent_h,
                               int64_t latent_w,
                               float timestep,
                               const float* rope_cos,
                               const float* rope_sin,
                               float* output,
                               std::string* error,
                               const QwenImageCoreMLPrefixInputs* new_prefix) {
    @autoreleasepool {
        using qwen_coreml::copy_array;
        using qwen_coreml::f32_array;
        using qwen_coreml::kHeadDim;
        using qwen_coreml::kHeads;
        using qwen_coreml::kRopePairs;
        std::lock_guard<std::mutex> lock(model->mutex);
        if (new_prefix != nullptr && !model->computes_prefix) {
            *error = "this Core ML model takes the prefix K/V from GGML; export it with the prefix inputs";
            return false;
        }
        auto prefix = model->prefixes.find(prefix_key);
        if (new_prefix == nullptr && prefix == model->prefixes.end()) {
            *error = "no cached prefix for " + prefix_key;
            return false;
        }
        const int64_t prefix_length = new_prefix ? new_prefix->prefix_length : prefix->second.length;
        qwen_coreml::Function* f    = nullptr;
        for (qwen_coreml::Function& candidate : model->functions) {
            if (f == nullptr && qwen_coreml::accepts(candidate, latent_h, latent_w, prefix_length))
                f = &candidate;
        }
        if (f == nullptr) {
            *error = "no Core ML function for a " + std::to_string(latent_w * 16) + "x" + std::to_string(latent_h * 16) +
                     " image with a " + std::to_string(prefix_length) + "-token prefix";
            return false;
        }
        if (f->stages == nil && !model->load(*f, error))
            return false;

        const int64_t tokens = latent_h * latent_w;
        NSMutableDictionary<NSString*, MLFeatureValue*>* values = [NSMutableDictionary dictionary];
        auto put = [&](NSString* name, MLMultiArray* array) {
            if (array != nil)
                values[name] = [MLFeatureValue featureValueWithMultiArray:array];
            return array != nil;
        };
        if (!put(@"latent", f32_array(latent, @[ @1, @(qwen_coreml::kChannels), @(latent_h), @(latent_w) ], error)) ||
            !put(@"timesteps", f32_array(&timestep, @[ @1 ], error)) ||
            !put(@"rope_cos", f32_array(rope_cos, @[ @1, @1, @(tokens), @(kRopePairs) ], error)) ||
            !put(@"rope_sin", f32_array(rope_sin, @[ @1, @1, @(tokens), @(kRopePairs) ], error)))
            return false;
        if (model->computes_prefix) {
            // A run's first step computes the prefix and hides a one-token cached placeholder from the target;
            // later steps hide a one-token new-prefix placeholder instead.
            const int64_t context_dim = kHeads * kHeadDim;
            const std::vector<float> zero_context(new_prefix ? 0 : context_dim, 0.f);
            const std::vector<float> zero_ref(qwen_coreml::kChannels, 0.f), one(kRopePairs, 1.f), zero(kRopePairs, 0.f);
            const int32_t zero_index = 0;
            const uint16_t open = 0, hidden = 0xFB53;  // 0 and -60000 as IEEE half
            const QwenImageCoreMLPrefixInputs placeholder{zero_context.data(), 1, context_dim, zero_ref.data(), 1,
                                                          &zero_index, &open, one.data(), zero.data(), 1};
            const QwenImageCoreMLPrefixInputs& in = new_prefix ? *new_prefix : placeholder;
            const int64_t p = in.prefix_length, cached = new_prefix ? 1 : prefix_length;
            std::vector<uint16_t> bias(cached + p, new_prefix ? open : hidden);
            std::fill(bias.begin(), bias.begin() + cached, new_prefix ? hidden : open);
            if (!put(@"context", copy_array(in.context, sizeof(float), MLMultiArrayDataTypeFloat32,
                                            @[ @1, @(in.text_tokens), @(in.context_dim) ], error)) ||
                !put(@"ref_tokens", copy_array(in.ref_tokens, sizeof(float), MLMultiArrayDataTypeFloat32,
                                               @[ @1, @(in.ref_count), @(qwen_coreml::kChannels) ], error)) ||
                !put(@"prefix_index", copy_array(in.index, sizeof(int32_t), MLMultiArrayDataTypeInt32, @[ @(p) ], error)) ||
                !put(@"prefix_mask", copy_array(in.mask, sizeof(uint16_t), MLMultiArrayDataTypeFloat16, @[ @1, @1, @(p), @(p) ], error)) ||
                !put(@"prefix_rope_cos", f32_array(in.rope_cos, @[ @1, @1, @(p), @(kRopePairs) ], error)) ||
                !put(@"prefix_rope_sin", f32_array(in.rope_sin, @[ @1, @1, @(p), @(kRopePairs) ], error)) ||
                !put(@"key_bias", copy_array(bias.data(), sizeof(uint16_t), MLMultiArrayDataTypeFloat16,
                                             @[ @1, @1, @1, @(bias.size()) ], error)))
                return false;
        }
        if (new_prefix != nullptr) {
            const std::vector<uint16_t> zeros(kHeads * kHeadDim, 0);
            MLMultiArray* k = copy_array(zeros.data(), sizeof(uint16_t), MLMultiArrayDataTypeFloat16, @[ @1, @(kHeads), @1, @(kHeadDim) ], error);
            MLMultiArray* v = copy_array(zeros.data(), sizeof(uint16_t), MLMultiArrayDataTypeFloat16, @[ @1, @1, @(kHeads), @(kHeadDim) ], error);
            for (int layer = 0; layer < model->layers; ++layer) {
                if (!put([NSString stringWithFormat:@"prefix_k_%d", layer], k) ||
                    !put([NSString stringWithFormat:@"prefix_v_%d", layer], v))
                    return false;
            }
        } else {
            [values addEntriesFromDictionary:prefix->second.values];
        }

        if (!qwen_coreml::run_stages(f->stages, values, "step", error))
            return false;
        MLMultiArray* array = values[@"output"].multiArrayValue;
        if (array == nil || !qwen_coreml::output_shape_ok(array, latent_h, latent_w) ||
            !sd_coreml::copy_output(array, qwen_coreml::kChannels * tokens, output, qwen_coreml::kTag)) {
            *error = "Core ML output must be [1, 64, " + std::to_string(latent_h) + ", " + std::to_string(latent_w) +
                     "] or [1, 64, " + std::to_string(tokens) + "]";
            return false;
        }
        if (new_prefix != nullptr) {
            NSMutableDictionary<NSString*, MLFeatureValue*>* kv = [NSMutableDictionary dictionary];
            for (int layer = 0; layer < model->layers; ++layer) {
                for (NSString* kind in @[ @"k", @"v" ]) {
                    MLFeatureValue* value = values[[NSString stringWithFormat:@"new_%@_%d", kind, layer]];
                    MLMultiArray* array = value.multiArrayValue;
                    // Later steps take these as prefix_k_<i> [1, 32, P, 128] and prefix_v_<i> [1, P, 32, 128] in FP16.
                    const bool is_k = [kind isEqualToString:@"k"];
                    const std::vector<int64_t> expected = is_k ? std::vector<int64_t>{1, kHeads, prefix_length, kHeadDim}
                                                               : std::vector<int64_t>{1, prefix_length, kHeads, kHeadDim};
                    std::vector<int64_t> shape;
                    for (NSNumber* d in array.shape)
                        shape.push_back(d.longLongValue);
                    if (array == nil || array.dataType != MLMultiArrayDataTypeFloat16 || shape != expected) {
                        *error = std::string("the step's new_") + kind.UTF8String + "_" + std::to_string(layer) + " must be " +
                                 (array == nil ? "returned" : "FP16 " + sd_coreml::shape_str(expected.data(), expected.size()) +
                                                                  ", got " + sd_coreml::shape_str(shape.data(), shape.size()));
                        return false;
                    }
                    kv[[NSString stringWithFormat:@"prefix_%@_%d", kind, layer]] = value;
                }
            }
            model->prefixes[prefix_key] = {prefix_length, kv};
        }
        return true;
    }
}

bool qwen_image_coreml_computes_prefix(const QwenImageCoreMLModel* model) {
    return model != nullptr && model->computes_prefix;
}
