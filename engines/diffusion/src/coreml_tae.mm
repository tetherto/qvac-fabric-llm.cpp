#include "coreml_tae.h"

#include <algorithm>
#include <chrono>

#include "coreml_utils.h"

using namespace sd_coreml;

namespace {

// One fixed-shape decoder. A multifunction model has one per resolution, all sharing the same weights.
struct TAEFunction {
    std::string name;  // empty for a single-function model
    std::vector<int64_t> latent_shape;
    std::vector<int64_t> image_shape;
    MLModel* model = nil;  // loaded on first use
};

class CoreMLTAEDecoderImpl : public CoreMLTAEDecoder {
public:
    NSURL* url = nil;
    MLComputeUnits compute_units;
    std::vector<TAEFunction> functions;

    int64_t scale() const override { return functions[0].image_shape[2] / functions[0].latent_shape[2]; }

    bool load_function(TAEFunction& f) {
        MLModelConfiguration* config = model_config(compute_units, f.name, "coreml tae");
        if (config == nil) {
            return false;
        }
        NSError* error = nil;
        f.model        = [MLModel modelWithContentsOfURL:url configuration:config error:&error];
        if (f.model == nil) {
            LOG_ERROR("coreml tae: failed to load %s: %s", f.name.empty() ? url.path.UTF8String : f.name.c_str(),
                      error.localizedDescription.UTF8String);
            return false;
        }
        f.latent_shape = declared_shape(f.model.modelDescription.inputDescriptionsByName[@"latent"]);
        f.image_shape  = declared_shape(f.model.modelDescription.outputDescriptionsByName[@"image"]);
        return true;
    }

    bool decode(const float* latent, const int64_t shape[4], float* image, const int64_t out_shape[4]) override {
        @autoreleasepool {
            TAEFunction* f = nullptr;
            for (TAEFunction& candidate : functions) {
                if (std::equal(candidate.latent_shape.begin(), candidate.latent_shape.end(), shape)) {
                    f = &candidate;
                }
            }
            if (f == nullptr) {
                std::string available;
                for (const TAEFunction& candidate : functions) {
                    available += " " + shape_str(candidate.latent_shape.data(), candidate.latent_shape.size());
                }
                LOG_ERROR("coreml tae: no function for latent %s; the model takes:%s", shape_str(shape, 4).c_str(),
                          available.c_str());
                return false;
            }
            if (f->model == nil && !load_function(*f)) {
                return false;
            }
            if (!std::equal(f->image_shape.begin(), f->image_shape.end(), out_shape)) {
                LOG_ERROR("coreml tae: image buffer %s does not match the model's output %s",
                          shape_str(out_shape, 4).c_str(), shape_str(f->image_shape.data(), f->image_shape.size()).c_str());
                return false;
            }

            NSError* error  = nil;
            MLMultiArray* z = wrap(latent, f->latent_shape, &error);
            if (z == nil) {
                LOG_ERROR("coreml tae: failed to wrap the latent: %s", error.localizedDescription.UTF8String);
                return false;
            }
            MLDictionaryFeatureProvider* provider =
                [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"latent" : [MLFeatureValue featureValueWithMultiArray:z]}
                                                                  error:&error];
            if (provider == nil) {
                LOG_ERROR("coreml tae: %s", error.localizedDescription.UTF8String);
                return false;
            }

            auto t0                          = std::chrono::steady_clock::now();
            id<MLFeatureProvider> prediction = [f->model predictionFromFeatures:provider error:&error];
            auto t1                          = std::chrono::steady_clock::now();
            if (prediction == nil) {
                LOG_ERROR("coreml tae: prediction failed: %s", error.localizedDescription.UTF8String);
                return false;
            }
            LOG_DEBUG("coreml tae: prediction took %.2f ms", std::chrono::duration<double, std::milli>(t1 - t0).count());

            MLMultiArray* result = [prediction featureValueForName:@"image"].multiArrayValue;
            if (result == nil) {
                LOG_ERROR("coreml tae: model has no 'image' output");
                return false;
            }
            int64_t n = 1;
            for (int64_t d : f->image_shape) {
                n *= d;
            }
            return copy_output(result, n, image, "coreml tae");
        }
    }
};

}  // namespace

std::unique_ptr<CoreMLTAEDecoder> CoreMLTAEDecoder::load(const std::string& path) {
    @autoreleasepool {
        auto t0   = std::chrono::steady_clock::now();
        auto impl = std::make_unique<CoreMLTAEDecoderImpl>();
        impl->url = compiled_model_url(path, "coreml tae");
        if (impl->url == nil) {
            return nullptr;
        }
        impl->compute_units = compute_units_from_env();

        // A multifunction model (convert_tae_decoder.py --size with several sizes) has one function per
        // resolution; each is loaded when a latent of its size arrives.
        for (const ModelFunction& listed : list_functions(impl->url)) {
            TAEFunction f;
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
        for (const TAEFunction& f : impl->functions) {
            const std::vector<int64_t>& z = f.latent_shape;
            const int64_t s               = z.size() == 4 && z[2] > 0 && f.image_shape.size() == 4 ? f.image_shape[2] / z[2] : 0;
            if (scale == 0) {
                scale = s;
            }
            if ((s != 8 && s != 16) || s != scale || f.image_shape != std::vector<int64_t>{z[0], 3, s * z[2], s * z[3]}) {
                LOG_ERROR("coreml tae: %s%s needs a fixed-shape 'latent' input and an 'image' output with 3 channels, "
                          "8x or 16x the latent size (the same for every function)",
                          path.c_str(), f.name.empty() ? "" : (" (" + f.name + ")").c_str());
                return nullptr;
            }
            shapes += " " + shape_str(f.image_shape.data(), 4);
        }
        LOG_INFO("coreml tae: %s ready in %.2f s, compute units %s, latent %s, image%s",
                 path.c_str(),
                 std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(),
                 compute_units_name(impl->compute_units),
                 shape_str(impl->functions[0].latent_shape.data(), impl->functions[0].latent_shape.size()).c_str(),
                 shapes.c_str());
        return impl;
    }
}
