#include "coreml_image_decoder.h"

#include <algorithm>
#include <chrono>

#include "coreml_utils.h"

using namespace sd_coreml;

namespace {

// One fixed-shape decoder. A multifunction model has one per resolution, all sharing the same weights.
struct DecoderFunction {
    std::string name;  // empty for a single-function model
    std::vector<int64_t> latent_shape;
    std::vector<int64_t> image_shape;
    MLModel* model = nil;  // loaded on first use
};

class CoreMLImageDecoderImpl : public CoreMLImageDecoder {
public:
    NSURL* url = nil;
    MLComputeUnits compute_units;
    const char* tag;
    std::vector<DecoderFunction> functions;

    int64_t scale() const override { return functions[0].image_shape[2] / functions[0].latent_shape[2]; }

    bool supports_latent_shape(const int64_t shape[4]) const override {
        return std::any_of(functions.begin(), functions.end(), [&](const DecoderFunction& f) {
            return std::equal(f.latent_shape.begin(), f.latent_shape.end(), shape, shape + 4);
        });
    }

    bool load_function(DecoderFunction& f) {
        MLModelConfiguration* config = model_config(compute_units, f.name, tag);
        if (config == nil) {
            return false;
        }
        NSError* error = nil;
        f.model        = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (f.model == nil) {
            LOG_ERROR("%s: failed to load %s: %s", tag, f.name.empty() ? url.path.UTF8String : f.name.c_str(),
                      error.localizedDescription.UTF8String);
            return false;
        }
        f.latent_shape = declared_shape(f.model.modelDescription.inputDescriptionsByName[@"latent"]);
        f.image_shape  = declared_shape(f.model.modelDescription.outputDescriptionsByName[@"image"]);
        return true;
    }

    bool decode(const float* latent, const int64_t shape[4], float* image, const int64_t out_shape[4]) override {
        @autoreleasepool {
            DecoderFunction* f = nullptr;
            for (DecoderFunction& candidate : functions) {
                if (std::equal(candidate.latent_shape.begin(), candidate.latent_shape.end(), shape, shape + 4)) {
                    f = &candidate;
                }
            }
            if (f == nullptr) {
                std::string available;
                for (const DecoderFunction& candidate : functions) {
                    available += " " + shape_str(candidate.latent_shape.data(), candidate.latent_shape.size());
                }
                LOG_ERROR("%s: no function for latent %s; the model takes:%s", tag, shape_str(shape, 4).c_str(),
                          available.c_str());
                return false;
            }
            if (f->model == nil && !load_function(*f)) {
                return false;
            }
            if (!std::equal(f->latent_shape.begin(), f->latent_shape.end(), shape, shape + 4)) {
                LOG_ERROR("%s: loaded function '%s' does not accept latent %s", tag, f->name.c_str(), shape_str(shape, 4).c_str());
                return false;
            }
            if (!std::equal(f->image_shape.begin(), f->image_shape.end(), out_shape, out_shape + 4)) {
                LOG_ERROR("%s: image buffer %s does not match the model's output %s",
                          tag, shape_str(out_shape, 4).c_str(), shape_str(f->image_shape.data(), f->image_shape.size()).c_str());
                return false;
            }

            NSError* error  = nil;
            MLMultiArray* z = wrap(latent, f->latent_shape, &error);
            if (z == nil) {
                LOG_ERROR("%s: failed to wrap the latent: %s", tag, error.localizedDescription.UTF8String);
                return false;
            }
            MLDictionaryFeatureProvider* provider =
                [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"latent" : [MLFeatureValue featureValueWithMultiArray:z]}
                                                                  error:&error];
            if (provider == nil) {
                LOG_ERROR("%s: %s", tag, error.localizedDescription.UTF8String);
                return false;
            }

            auto t0                          = std::chrono::steady_clock::now();
            id<MLFeatureProvider> prediction = [f->model predictionFromFeatures:provider error:&error];
            auto t1                          = std::chrono::steady_clock::now();
            if (prediction == nil) {
                LOG_ERROR("%s: prediction failed: %s", tag, error.localizedDescription.UTF8String);
                return false;
            }
            LOG_DEBUG("%s: prediction took %.2f ms", tag, std::chrono::duration<double, std::milli>(t1 - t0).count());

            MLMultiArray* result = [prediction featureValueForName:@"image"].multiArrayValue;
            if (result == nil) {
                LOG_ERROR("%s: model has no 'image' output", tag);
                return false;
            }
            int64_t n = 1;
            for (int64_t d : f->image_shape) {
                n *= d;
            }
            return copy_output(result, n, image, tag);
        }
    }
};

}  // namespace

std::unique_ptr<CoreMLImageDecoder> CoreMLImageDecoder::load(const std::string& path, Kind kind) {
    @autoreleasepool {
        auto t0         = std::chrono::steady_clock::now();
        auto impl       = std::make_unique<CoreMLImageDecoderImpl>();
        const bool qwen = kind == Kind::QwenImage21;
        impl->tag       = qwen ? "coreml qwen vae" : "coreml tae";
        impl->url       = compiled_model_url(path, impl->tag);
        if (impl->url == nil) {
            return nullptr;
        }
        impl->compute_units = qwen ? MLComputeUnitsCPUAndGPU : compute_units_from_env();

        // A multifunction model (convert_tae_decoder.py --size with several sizes) has one function per
        // resolution; each is loaded when a latent of its size arrives.
        for (const ModelFunction& listed : list_functions(impl->url)) {
            DecoderFunction f;
            f.name         = listed.name;
            f.latent_shape = declared_shape(listed.description.inputDescriptionsByName[@"latent"]);
            f.image_shape  = declared_shape(listed.description.outputDescriptionsByName[@"image"]);
            impl->functions.push_back(f);
        }
        if (impl->functions.empty()) {
            impl->functions.emplace_back();
            if (!impl->load_function(impl->functions[0])) {
                return nullptr;
            }
        }

        std::string shapes;
        int64_t scale = 0;
        for (const DecoderFunction& f : impl->functions) {
            const std::vector<int64_t>& z = f.latent_shape;
            const int64_t s               = z.size() == 4 && z[2] > 0 && f.image_shape.size() == 4 ? f.image_shape[2] / z[2] : 0;
            if (scale == 0) {
                scale = s;
            }
            const int64_t channels = qwen ? 4 : 3;
            if ((s != 8 && s != 16) || s != scale ||
                (qwen && (s != 16 || z[0] != 1 || z[1] != 64)) ||
                f.image_shape != std::vector<int64_t>{z[0], channels, s * z[2], s * z[3]}) {
                LOG_ERROR("%s: incompatible 'latent' and 'image' shapes in %s%s. Expected %s",
                          impl->tag, path.c_str(), f.name.empty() ? "" : (" (" + f.name + ")").c_str(),
                          qwen ? "[1, 64, h, w] -> [1, 4, 16h, 16w]" : "[N, C, h, w] -> [N, 3, sh, sw], scale 8 or 16");
                return nullptr;
            }
            shapes += " " + shape_str(f.image_shape.data(), 4);
        }
        LOG_INFO("%s: %s ready in %.2f s, compute units %s, latent %s, image%s",
                 impl->tag, path.c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 compute_units_name(impl->compute_units),
                 shape_str(impl->functions[0].latent_shape.data(), impl->functions[0].latent_shape.size()).c_str(),
                 shapes.c_str());
        return impl;
    }
}
