#ifndef __COREML_UTILS_H__
#define __COREML_UTILS_H__

// Helpers shared by the CoreML sidecars (coreml_unet.mm, coreml_tae.mm, flux_coreml.mm). Objective-C++ only.

#import <CoreML/CoreML.h>
#import <Foundation/Foundation.h>

#include <cstdlib>
#include <cstring>
#include <map>
#include <regex>
#include <string>
#include <vector>

#include "util.h"

namespace sd_coreml {

struct ComputeUnitsName {
    const char* name;
    MLComputeUnits units;
};

// The SD_COREML_COMPUTE_UNITS values; the first entry is the default.
inline constexpr ComputeUnitsName kComputeUnits[] = {
    {"cpu_ne", MLComputeUnitsCPUAndNeuralEngine},
    {"all", MLComputeUnitsAll},
    {"cpu_gpu", MLComputeUnitsCPUAndGPU},
    {"cpu", MLComputeUnitsCPUOnly},
};

// SD_COREML_COMPUTE_UNITS: cpu_ne (default) | all | cpu_gpu | cpu.
inline MLComputeUnits compute_units_from_env() {
    const char* env = getenv("SD_COREML_COMPUTE_UNITS");
    if (env == nullptr || *env == '\0') {
        return kComputeUnits[0].units;
    }
    for (const ComputeUnitsName& c : kComputeUnits) {
        if (strcmp(env, c.name) == 0) {
            return c.units;
        }
    }
    LOG_WARN("SD_COREML_COMPUTE_UNITS=%s is not one of cpu_ne, all, cpu_gpu, cpu; using cpu_ne", env);
    return kComputeUnits[0].units;
}

inline const char* compute_units_name(MLComputeUnits units) {
    for (const ComputeUnitsName& c : kComputeUnits) {
        if (c.units == units) {
            return c.name;
        }
    }
    return "unknown";
}

inline std::string shape_str(const int64_t* shape, size_t n) {
    std::string s = "[";
    for (size_t i = 0; i < n; i++) {
        s += (i ? ", " : "") + std::to_string(shape[i]);
    }
    return s + "]";
}

// Shape of a fixed-size multiarray input or output, or empty if the model does not declare one.
inline std::vector<int64_t> declared_shape(MLFeatureDescription* desc) {
    std::vector<int64_t> shape;
    if (desc == nil || desc.multiArrayConstraint == nil) {
        return shape;
    }
    for (NSNumber* d in desc.multiArrayConstraint.shape) {
        shape.push_back(d.longLongValue);
    }
    return shape;
}

// The compiled model to load: an .mlmodelc as is, anything else compiled first (slow, done on every load).
inline NSURL* compiled_model_url(const std::string& path, const char* tag) {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    if ([url.pathExtension isEqualToString:@"mlmodelc"]) {
        return url;
    }
    LOG_INFO("%s: compiling %s (ship a .mlmodelc to skip this step)", tag, path.c_str());
    NSError* error = nil;
    NSURL* out     = [MLModel compileModelAtURL:url error:&error];
    if (out == nil) {
        LOG_ERROR("%s: failed to compile %s: %s", tag, path.c_str(), error.localizedDescription.UTF8String);
    }
    return out;
}

struct ModelFunction {
    std::string name;
    MLModelDescription* description;
};

// The functions of a multifunction model (one fixed shape per resolution, iOS 18 / macOS 15) with their
// descriptions, read without loading the model. Empty for a single-function model or on older systems.
inline std::vector<ModelFunction> list_functions(NSURL* url) {
    std::vector<ModelFunction> functions;
    if (@available(macOS 15.0, iOS 18.0, *)) {
        MLModelAsset* asset = [MLModelAsset modelAssetWithURL:url error:nil];
        if (asset == nil) {
            return functions;
        }
        __block NSArray<NSString*>* names = nil;
        dispatch_semaphore_t done         = dispatch_semaphore_create(0);
        [asset functionNamesWithCompletionHandler:^(NSArray<NSString*>* result, NSError* err) {
            (void)err;
            names = result;
            dispatch_semaphore_signal(done);
        }];
        dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
        for (NSString* name in names) {
            __block MLModelDescription* description = nil;
            [asset modelDescriptionOfFunctionNamed:name
                                 completionHandler:^(MLModelDescription* result, NSError* err) {
                                     (void)err;
                                     description = result;
                                     dispatch_semaphore_signal(done);
                                 }];
            dispatch_semaphore_wait(done, DISPATCH_TIME_FOREVER);
            functions.push_back({name.UTF8String, description});
        }
    }
    return functions;
}

// A configuration that selects `function` of a multifunction model (none when it is empty).
inline MLModelConfiguration* model_config(MLComputeUnits units, const std::string& function, const char* tag) {
    MLModelConfiguration* config = [[MLModelConfiguration alloc] init];
    config.computeUnits          = units;
    if (!function.empty()) {
        if (@available(macOS 15.0, iOS 18.0, *)) {
            config.functionName = [NSString stringWithUTF8String:function.c_str()];
        } else {
            LOG_ERROR("%s: multifunction models need iOS 18 / macOS 15", tag);
            return nil;
        }
    }
    return config;
}

// Wraps contiguous float32 memory as a multiarray without copying.
inline MLMultiArray* wrap(const float* data, const std::vector<int64_t>& shape, NSError** error) {
    NSMutableArray<NSNumber*>* dims    = [NSMutableArray array];
    NSMutableArray<NSNumber*>* strides = [NSMutableArray array];
    int64_t stride                     = 1;
    for (size_t i = 0; i < shape.size(); i++) {
        [dims addObject:@(shape[i])];
    }
    for (size_t i = shape.size(); i-- > 0;) {
        [strides insertObject:@(stride) atIndex:0];
        stride *= shape[i];
    }
    // CoreML only reads inputs, so the const_cast does not let it write to caller memory.
    return [[MLMultiArray alloc] initWithDataPointer:const_cast<float*>(data)
                                               shape:dims
                                            dataType:MLMultiArrayDataTypeFloat32
                                             strides:strides
                                         deallocator:nil
                                               error:error];
}

// The data type a model declares for a multiarray input (float32 when it declares none).
inline MLMultiArrayDataType declared_type(MLFeatureDescription* desc) {
    return desc && desc.multiArrayConstraint ? desc.multiArrayConstraint.dataType : MLMultiArrayDataTypeFloat32;
}

// An input in the type the model declares: float32 memory is wrapped without copying, float16 is converted.
inline MLMultiArray* make_input(const float* data, const std::vector<int64_t>& shape, MLMultiArrayDataType type, NSError** error) {
    if (type != MLMultiArrayDataTypeFloat16) {
        return wrap(data, shape, error);
    }
    NSMutableArray<NSNumber*>* dims = [NSMutableArray array];
    int64_t n                       = 1;
    for (int64_t d : shape) {
        [dims addObject:@(d)];
        n *= d;
    }
    MLMultiArray* array = [[MLMultiArray alloc] initWithShape:dims dataType:MLMultiArrayDataTypeFloat16 error:error];
    if (array != nil) {
        [array getMutableBytesWithHandler:^(void* bytes, NSInteger size, NSArray<NSNumber*>* strides) {
            (void)size;
            (void)strides;  // a freshly allocated array is contiguous
            _Float16* dst = (_Float16*)bytes;
            for (int64_t i = 0; i < n; i++) {
                dst[i] = (_Float16)data[i];
            }
        }];
    }
    return array;
}

// Copies a model output into contiguous float32 memory. The output may be float16 and may have
// padded strides, so it is read element by element in logical order.
inline bool copy_output(MLMultiArray* result, int64_t n, float* out, const char* tag) {
    if (result.count != n) {
        LOG_ERROR("%s: output has %lld elements, expected %lld", tag, (long long)result.count, (long long)n);
        return false;
    }
    __block bool ok = true;
    [result getBytesWithHandler:^(const void* bytes, NSInteger size) {
        (void)size;
        const int rank = (int)result.shape.count;
        std::vector<int64_t> shape(rank), strides(rank), idx(rank, 0);
        for (int i = 0; i < rank; i++) {
            shape[i]   = result.shape[i].longLongValue;
            strides[i] = result.strides[i].longLongValue;
        }
        for (int64_t i = 0; i < n; i++) {
            int64_t offset = 0;
            for (int d = 0; d < rank; d++) {
                offset += idx[d] * strides[d];
            }
            switch (result.dataType) {
                case MLMultiArrayDataTypeFloat32:
                    out[i] = ((const float*)bytes)[offset];
                    break;
                case MLMultiArrayDataTypeFloat16:
                    out[i] = (float)((const _Float16*)bytes)[offset];
                    break;
                default:
                    ok = false;
                    return;
            }
            for (int d = rank - 1; d >= 0; d--) {
                if (++idx[d] < shape[d]) {
                    break;
                }
                idx[d] = 0;
            }
        }
    }];
    if (!ok) {
        LOG_ERROR("%s: unsupported output data type", tag);
    }
    return ok;
}

// The chunks in `dir`: files named <prefix>chunk<k>.mlmodelc or .mlpackage (any case), k = 1, 2, ...
// An .mlmodelc is preferred over an .mlpackage of the same chunk. Empty if `dir` holds no chunks.
inline std::vector<std::string> find_chunks(const std::string& dir, const char* tag) {
    NSArray<NSString*>* entries = [[NSFileManager defaultManager] contentsOfDirectoryAtPath:@(dir.c_str()) error:nil];
    const std::regex pattern("^(.*)chunk([0-9]+)\\.(mlmodelc|mlpackage)$", std::regex::icase);
    std::map<int, std::string> chunks;
    std::string prefix;
    for (NSString* entry in entries) {
        std::smatch m;
        std::string file = entry.UTF8String;
        if (!std::regex_match(file, m, pattern)) {
            continue;
        }
        if (!prefix.empty() && m[1].str() != prefix) {
            LOG_ERROR("%s: %s holds chunks of more than one model (%schunk*, %schunk*)",
                      tag, dir.c_str(), prefix.c_str(), m[1].str().c_str());
            return {};
        }
        prefix          = m[1].str();
        std::string& to = chunks[std::stoi(m[2].str())];
        if (to.empty() || m[3].str() == "mlmodelc") {
            to = dir + "/" + file;
        }
    }
    std::vector<std::string> paths;
    for (auto& [index, path] : chunks) {
        if (index != (int)paths.size() + 1) {
            LOG_ERROR("%s: %s has no chunk %zu", tag, dir.c_str(), paths.size() + 1);
            return {};
        }
        paths.push_back(path);
    }
    return paths;
}

}  // namespace sd_coreml

#endif  // __COREML_UTILS_H__
