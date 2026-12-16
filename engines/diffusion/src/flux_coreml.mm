#if !__has_feature(objc_arc)
#error "flux_coreml.mm requires Objective-C ARC"
#endif

#include "flux_coreml.h"

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>
#import <TargetConditionals.h>

#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <vector>

#include "core/util.h"
#include "coreml_utils.h"

// One fixed-shape denoiser. A multifunction model has one per resolution, all sharing the same weights.
struct FluxFunction {
    std::string name;
    NSArray<NSNumber*>* __strong latent    = nil;
    NSArray<NSNumber*>* __strong reference = nil;
    NSArray<MLModel*>* __strong stages     = nil;
};

struct FluxCoreMLModel {
    // One model, or the chunks of one in order. Chunk inputs other than the engine's are outputs of
    // earlier chunks, which are passed on without conversion.
    std::vector<NSURL*> urls;
    MLComputeUnits compute_units;
    bool automatic_compute_units;
    std::vector<FluxFunction> functions;
    std::mutex prediction_mutex;
};

namespace flux_coreml_detail {

    bool matches_shape(NSArray<NSNumber*>* shape, const int64_t ne[4]) {
        if (shape.count != 4)
            return false;
        for (int i = 0; i < 4; ++i) {
            if (shape[i].longLongValue != ne[3 - i])
                return false;
        }
        return true;
    }

    bool is_contiguous(MLMultiArray* array) {
        int64_t stride = 1;
        for (NSInteger i = array.shape.count - 1; i >= 0; --i) {
            if (array.strides[i].longLongValue != stride)
                return false;
            stride *= array.shape[i].longLongValue;
        }
        return true;
    }

    MLMultiArray* make_input(MLFeatureDescription* description,
                             const FluxCoreMLTensor& tensor,
                             std::string* error) {
        MLMultiArrayConstraint* constraint = description.multiArrayConstraint;
        if (description.type != MLFeatureTypeMultiArray ||
            constraint.dataType != MLMultiArrayDataTypeFloat32 ||
            !matches_shape(constraint.shape, tensor.ne)) {
            *error = "Core ML input must be fixed-shape float32 with dimensions reversed from ggml";
            return nil;
        }
        NSError* ns_error   = nil;
        MLMultiArray* array = [[MLMultiArray alloc] initWithShape:constraint.shape
                                                         dataType:MLMultiArrayDataTypeFloat32
                                                            error:&ns_error];
        if (!array || !is_contiguous(array)) {
            *error = "Core ML could not allocate a contiguous input array";
            return nil;
        }
        std::memcpy(array.dataPointer, tensor.data,
                    static_cast<size_t>(array.count) * sizeof(float));
        return array;
    }

    bool is_engine_input(NSString* name) {
        for (NSString* engine in @[ @"latent", @"timesteps", @"context", @"pooled", @"guidance", @"reference_latent" ]) {
            if ([name isEqualToString:engine])
                return true;
        }
        return false;
    }

    bool fixed_shapes_match(MLFeatureDescription* producer, MLFeatureDescription* consumer) {
        MLMultiArrayConstraint* output = producer.multiArrayConstraint;
        MLMultiArrayConstraint* input  = consumer.multiArrayConstraint;
        if (!output || !input)
            return true;
        if (output.shapeConstraint.type != MLMultiArrayShapeConstraintTypeEnumerated ||
            input.shapeConstraint.type != MLMultiArrayShapeConstraintTypeEnumerated)
            return true;
        NSArray<NSArray<NSNumber*>*>* output_shapes = output.shapeConstraint.enumeratedShapes;
        NSArray<NSArray<NSNumber*>*>* input_shapes  = input.shapeConstraint.enumeratedShapes;
        return output_shapes.count != 1 || input_shapes.count != 1 ||
               [output_shapes.firstObject isEqualToArray:input_shapes.firstObject];
    }

    // Every chunk input must be an engine input or an earlier chunk's output, and the last chunk returns output.
    bool check_stages(const std::vector<MLModelDescription*>& stages, const std::string& label, std::string* error) {
        NSMutableDictionary<NSString*, MLFeatureDescription*>* outputs = [NSMutableDictionary dictionary];
        for (size_t i = 0; i < stages.size(); ++i) {
            if (stages[i] == nil) {
                *error = label + ": chunk " + std::to_string(i + 1) + " has no such function";
                return false;
            }
            NSDictionary<NSString*, MLFeatureDescription*>* inputs = stages[i].inputDescriptionsByName;
            for (NSString* name in inputs) {
                MLFeatureDescription* producer = outputs[name];
                if (producer && !fixed_shapes_match(producer, inputs[name])) {
                    *error = label + ": chunk " + std::to_string(i + 1) + " takes '" + name.UTF8String +
                             "' with a different shape than the earlier chunk's output";
                    return false;
                }
                if (!producer && !is_engine_input(name)) {
                    *error = label + ": chunk " + std::to_string(i + 1) + " takes '" + name.UTF8String +
                             "', which is neither an engine input nor an earlier chunk's output";
                    return false;
                }
            }
            [outputs addEntriesFromDictionary:stages[i].outputDescriptionsByName];
        }
        for (NSString* required in @[ @"latent", @"timesteps", @"context" ]) {
            bool taken = false;
            for (MLModelDescription* stage : stages) {
                MLFeatureDescription* input = stage.inputDescriptionsByName[required];
                taken |= input != nil && input.type == MLFeatureTypeMultiArray;
            }
            if (!taken) {
                *error = label + " is missing input: " + required.UTF8String;
                return false;
            }
        }
        MLFeatureDescription* output = stages.back().outputDescriptionsByName[@"output"];
        if (!output || output.type != MLFeatureTypeMultiArray) {
            *error = label + " is missing output: output";
            return false;
        }
        return true;
    }

    NSArray<NSNumber*>* input_shape(const std::vector<MLModelDescription*>& stages,
                                    NSString* name,
                                    bool external_only = false) {
        for (MLModelDescription* stage : stages) {
            MLFeatureDescription* input = stage.inputDescriptionsByName[name];
            if (input)
                return input.multiArrayConstraint.shape;
            if (external_only && stage.outputDescriptionsByName[name])
                return nil;
        }
        return nil;
    }

    std::string size_name(NSArray<NSNumber*>* latent) {
        // FLUX.2 latents are 1/16 of the image size.
        return latent.count == 4 ? std::to_string(latent[3].longLongValue * 16) + "x" +
                                       std::to_string(latent[2].longLongValue * 16)
                                 : "?";
    }

    struct FluxInputShapes {
        NSArray<NSNumber*>* __strong latent    = nil;
        NSArray<NSNumber*>* __strong reference = nil;
    };

    static FluxInputShapes single_function_input_shapes(const std::vector<NSURL*>& urls) {
        if (@available(macOS 15.0, iOS 18.0, *)) {
            std::vector<MLModelDescription*> stages;
            stages.reserve(urls.size());
            for (NSURL* url : urls) {
                MLModelAsset* asset = [MLModelAsset modelAssetWithURL:url error:nil];
                if (!asset)
                    return {};
                __block MLModelDescription* description = nil;
                dispatch_semaphore_t done               = dispatch_semaphore_create(0);
                [asset modelDescriptionWithCompletionHandler:^(MLModelDescription* result, NSError*) {
                  description = result;
                  dispatch_semaphore_signal(done);
                }];
                dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
                if (!description)
                    return {};
                stages.push_back(description);
            }
            return {input_shape(stages, @"latent"), input_shape(stages, @"reference_latent", /*external_only=*/true)};
        }
        return {};
    }

#if TARGET_OS_OSX
    static bool has_at_least_tokens(NSArray<NSNumber*>* shape, int tokens) {
        return shape.count == 4 && shape[2].doubleValue * shape[3].doubleValue >= tokens;
    }

    static MLComputeUnits function_compute_units(const FluxCoreMLModel& model, const FluxFunction& f) {
        if (!model.automatic_compute_units)
            return model.compute_units;
        const FluxInputShapes shapes = f.name.empty() ? single_function_input_shapes(model.urls)
                                                      : FluxInputShapes{f.latent, f.reference};
        // At 1024x1024 the stock denoiser can fail on the Neural Engine. A 768x768 reference also
        // adds enough latent tokens for the GPU to be a better default.
        if (has_at_least_tokens(shapes.latent, 64 * 64) || has_at_least_tokens(shapes.reference, 48 * 48))
            return MLComputeUnitsCPUAndGPU;
        return model.compute_units;
    }
#endif

    // Loads f's chunks and releases the other functions', so one resolution's Core ML programs are
    // resident at a time (iOS counts them against the app's memory limit).
    bool load_function(FluxCoreMLModel* model, FluxFunction& f, std::string* error) {
        MLComputeUnits units = model->compute_units;
#if TARGET_OS_OSX
        units = function_compute_units(*model, f);
#endif
        MLModelConfiguration* config = sd_coreml::model_config(units, f.name, "coreml flux");
        if (!config) {
            *error = "multifunction models need iOS 18 / macOS 15";
            return false;
        }
        for (FluxFunction& other : model->functions)
            other.stages = nil;
        const auto start                 = std::chrono::steady_clock::now();
        NSMutableArray<MLModel*>* stages = [NSMutableArray arrayWithCapacity:model->urls.size()];
        std::vector<MLModelDescription*> descriptions;
        for (size_t i = 0; i < model->urls.size(); ++i) {
            NSError* ns_error = nil;
            MLModel* stage    = [MLModel modelWithContentsOfURL:model->urls[i] configuration:config error:&ns_error];
            if (!stage) {
                *error = std::string(model->urls[i].path.UTF8String) + ": " +
                         (ns_error ? ns_error.localizedDescription.UTF8String : "Core ML model load failed");
                return false;
            }
            [stages addObject:stage];
            descriptions.push_back(stage.modelDescription);
        }
        if (!check_stages(descriptions, "Core ML FLUX.2 model", error))
            return false;
        f.latent    = input_shape(descriptions, @"latent");
        f.reference = input_shape(descriptions, @"reference_latent", /*external_only=*/true);
        f.stages    = stages;
        LOG_INFO("coreml flux: loaded %s (%s), compute units %s in %.2f s",
                 f.name.empty() ? "default function" : f.name.c_str(), size_name(f.latent).c_str(),
                 sd_coreml::compute_units_name(units),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count());
        return true;
    }

}  // namespace flux_coreml_detail

FluxCoreMLModel* flux_coreml_open(const char* path, std::string* error, bool shapes_only) {
    @autoreleasepool {
        if (!path || !path[0]) {
            *error = "Core ML model path is empty";
            return nullptr;
        }
        NSString* string_path = [NSString stringWithUTF8String:path];
        if (!string_path) {
            *error = "Core ML model path is invalid UTF-8";
            return nullptr;
        }
        // A folder that is not itself a model holds chunk1.mlmodelc, chunk2.mlmodelc, ...
        std::vector<std::string> paths = {path};
        BOOL is_dir                    = NO;
        NSString* extension            = string_path.pathExtension.lowercaseString;
        if ([[NSFileManager defaultManager] fileExistsAtPath:string_path isDirectory:&is_dir] && is_dir &&
            ![extension isEqualToString:@"mlmodelc"] && ![extension isEqualToString:@"mlpackage"]) {
            paths = sd_coreml::find_chunks(path, "coreml flux");
            if (paths.empty()) {
                *error = "folder holds no Core ML chunks (chunk1.mlmodelc, chunk2.mlmodelc, ...)";
                return nullptr;
            }
        }
        auto result = std::make_unique<FluxCoreMLModel>();
        // A function can choose CPU and GPU for large models when there is no explicit override.
        // A float32 export (export_flux2_klein_coreml.py convert) needs SD_COREML_COMPUTE_UNITS=all.
        const char* override_units      = std::getenv("SD_COREML_COMPUTE_UNITS");
        result->automatic_compute_units = !override_units || !*override_units;
        result->compute_units           = sd_coreml::compute_units_from_env();
        for (const std::string& chunk : paths) {
            if (sd_get_metadata_only_read() && std::filesystem::path(chunk).extension() != ".mlmodelc") {
                *error = "FLUX.2 fit requires a compiled Core ML bundle";
                return nullptr;
            }
            NSURL* url = sd_coreml::compiled_model_url(chunk, "coreml flux");
            if (!url) {
                *error = "could not compile " + chunk;
                return nullptr;
            }
            result->urls.push_back(url);
        }
        // A multifunction model (export_flux2_klein_coreml.py --sizes) has one function per resolution in
        // every chunk. Each is checked from its description here and loaded when a latent of its size arrives.
        std::vector<std::map<std::string, MLModelDescription*>> listed(result->urls.size());
        for (size_t i = 0; i < result->urls.size(); ++i) {
            for (const sd_coreml::ModelFunction& f : sd_coreml::list_functions(result->urls[i]))
                listed[i][f.name] = f.description;
        }
        for (const auto& [name, description] : listed[0]) {
            std::vector<MLModelDescription*> stages;
            for (const auto& chunk : listed) {
                auto it = chunk.find(name);
                stages.push_back(it == chunk.end() ? nil : it->second);
            }
            if (!flux_coreml_detail::check_stages(stages, "Core ML FLUX.2 function " + name, error))
                return nullptr;
            FluxFunction f;
            f.name      = name;
            f.latent    = flux_coreml_detail::input_shape(stages, @"latent");
            f.reference = flux_coreml_detail::input_shape(stages, @"reference_latent", /*external_only=*/true);
            result->functions.push_back(f);
        }
        if (result->functions.empty()) {
            result->functions.emplace_back();
            auto& f = result->functions.front();
            if (shapes_only) {
                const auto shapes = flux_coreml_detail::single_function_input_shapes(result->urls);
                f.latent = shapes.latent;
                f.reference = shapes.reference;
                if (!f.latent && sd_get_metadata_only_read()) {
                    *error = "cannot inspect the FLUX.2 input shapes without loading the model";
                    return nullptr;
                }
            }
            if (!f.latent && !flux_coreml_detail::load_function(result.get(), f, error))
                return nullptr;
        }
        std::string sizes;
        for (const FluxFunction& f : result->functions)
            sizes += " " + flux_coreml_detail::size_name(f.latent);
        LOG_INFO("coreml flux: %zu stage(s), %zu function(s), WxH:%s, base compute units %s", paths.size(),
                 result->functions.size(), sizes.c_str(), sd_coreml::compute_units_name(result->compute_units));
        return result.release();
    }
}

void flux_coreml_close(FluxCoreMLModel* model) {
    delete model;
}

static FluxCoreMLShape flux_shape(NSArray<NSNumber*>* shape) {
    return {shape[3].longLongValue, shape[2].longLongValue, shape[1].longLongValue, shape[0].longLongValue};
}

std::vector<FluxCoreMLInputs> flux_coreml_input_shapes(FluxCoreMLModel* model) {
    std::lock_guard<std::mutex> lock(model->prediction_mutex);
    std::vector<FluxCoreMLInputs> inputs;
    for (const auto& function : model->functions) {
        if (function.latent.count != 4 || (function.reference && function.reference.count != 4))
            continue;
        FluxCoreMLInputs shape{flux_shape(function.latent), std::nullopt};
        if (function.reference)
            shape.reference = flux_shape(function.reference);
        inputs.push_back(shape);
    }
    return inputs;
}

std::optional<std::vector<FluxCoreMLInputs>> flux_coreml_inspect_inputs(const char* path) {
    std::string error;
    std::unique_ptr<FluxCoreMLModel, decltype(&flux_coreml_close)> model(
        flux_coreml_open(path, &error, true), flux_coreml_close);
    if (!model) {
        LOG_ERROR("Core ML FLUX.2 model inspection failed: %s", error.c_str());
        return std::nullopt;
    }
    auto inputs = flux_coreml_input_shapes(model.get());
    if (inputs.empty())
        return std::nullopt;
    return inputs;
}

bool flux_coreml_predict(FluxCoreMLModel* model,
                         const FluxCoreMLTensor& latent,
                         const FluxCoreMLTensor& timesteps,
                         const FluxCoreMLTensor& context,
                         const FluxCoreMLTensor* pooled,
                         const FluxCoreMLTensor* guidance,
                         float* output,
                         std::string* error,
                         const FluxCoreMLTensor* reference) {
    @autoreleasepool {
        if (!model || !output) {
            *error = "Core ML model or output is missing";
            return false;
        }
        // One compiled model instance is shared by calls from the same engine context.
        std::lock_guard<std::mutex> lock(model->prediction_mutex);
        FluxFunction* function = nullptr;
        for (FluxFunction& f : model->functions) {
            const bool reference_matches = reference ? flux_coreml_detail::matches_shape(f.reference, reference->ne)
                                                     : f.reference == nil;
            if (reference_matches && flux_coreml_detail::matches_shape(f.latent, latent.ne)) {
                function = &f;
                break;
            }
        }
        if (!function) {
            *error = "no Core ML function for a " + std::to_string(latent.ne[0] * 16) + "x" +
                     std::to_string(latent.ne[1] * 16) + " image";
            if (reference)
                *error += " and a " + std::to_string(reference->ne[0] * 16) + "x" +
                          std::to_string(reference->ne[1] * 16) + " reference";
            *error += "; the model has:";
            for (const FluxFunction& f : model->functions) {
                *error += " " + flux_coreml_detail::size_name(f.latent);
                if (f.reference)
                    *error += "+reference:" + flux_coreml_detail::size_name(f.reference);
            }
            return false;
        }
        if (!function->stages && !flux_coreml_detail::load_function(model, *function, error))
            return false;
        NSMutableDictionary<NSString*, MLFeatureValue*>* values = [NSMutableDictionary dictionary];
        id<MLFeatureProvider> result                            = nil;
        for (NSUInteger i = 0; i < function->stages.count; ++i) {
            MLModel* stage = function->stages[i];
            NSDictionary<NSString*, MLFeatureDescription*>* descriptions =
                stage.modelDescription.inputDescriptionsByName;
            NSMutableDictionary<NSString*, MLFeatureValue*>* feed =
                [NSMutableDictionary dictionaryWithCapacity:descriptions.count];
            for (NSString* name in descriptions) {
                if (!flux_coreml_detail::is_engine_input(name)) {
                    feed[name] = values[name];
                    continue;
                }
                if (!values[name]) {
                    const FluxCoreMLTensor* tensor = nullptr;
                    if ([name isEqualToString:@"latent"])
                        tensor = &latent;
                    else if ([name isEqualToString:@"timesteps"])
                        tensor = &timesteps;
                    else if ([name isEqualToString:@"context"])
                        tensor = &context;
                    else if ([name isEqualToString:@"pooled"])
                        tensor = pooled;
                    else if ([name isEqualToString:@"guidance"])
                        tensor = guidance;
                    else if ([name isEqualToString:@"reference_latent"])
                        tensor = reference;
                    if (!tensor || !tensor->data) {
                        *error = "Core ML model requires an unavailable input: ";
                        *error += name.UTF8String;
                        return false;
                    }
                    MLMultiArray* array = flux_coreml_detail::make_input(descriptions[name], *tensor, error);
                    if (!array) {
                        *error += " (";
                        *error += name.UTF8String;
                        *error += ")";
                        return false;
                    }
                    values[name] = [MLFeatureValue featureValueWithMultiArray:array];
                }
                feed[name] = values[name];
            }
            NSError* ns_error = nil;
            MLDictionaryFeatureProvider* provider =
                [[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:&ns_error];
            if (!provider) {
                *error = ns_error ? ns_error.localizedDescription.UTF8String : "Core ML input provider failed";
                return false;
            }
            result = [stage predictionFromFeatures:provider error:&ns_error];
            if (!result) {
                *error = "chunk " + std::to_string(i + 1) + ": ";
                if (ns_error) {
                    *error += ns_error.localizedDescription.UTF8String;
                    *error += " (" + std::string(ns_error.domain.UTF8String) + " " +
                              std::to_string(ns_error.code) + ")";
                    NSError* underlying = ns_error.userInfo[NSUnderlyingErrorKey];
                    if (underlying)
                        *error += ": " + std::string(underlying.localizedDescription.UTF8String);
                } else {
                    *error += "Core ML prediction failed";
                }
                return false;
            }
            for (NSString* name in result.featureNames) {
                values[name] = [result featureValueForName:name];
            }
        }
        MLMultiArray* array = [result featureValueForName:@"output"].multiArrayValue;
        if (!array || !flux_coreml_detail::matches_shape(array.shape, latent.ne)) {
            *error = "Core ML output must match the latent shape";
            return false;
        }
        // Outputs can be fp16 or have padded rows, so copy element by element.
        if (!sd_coreml::copy_output(array, array.count, output, "coreml flux")) {
            *error = "Core ML output must be float32 or float16";
            return false;
        }
        return true;
    }
}
