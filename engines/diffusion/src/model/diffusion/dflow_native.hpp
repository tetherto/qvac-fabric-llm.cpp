#ifndef __SD_MODEL_DIFFUSION_DFLOW_NATIVE_HPP__
#define __SD_MODEL_DIFFUSION_DFLOW_NATIVE_HPP__
#include "model/common/dflow_native.hpp"
#include "model/diffusion/dflow.hpp"
#ifdef SD_USE_COREML
#include "dflow_coreml.h"
#endif

namespace DFlowNative {
    inline std::vector<float> position_matrices(int width, int height, int text_length) {
        require(text_length > 0 && text_length < 8191 && width >= 0 && height >= 0,
                "invalid rotary dimensions");
        const int64_t image = int64_t(width) * height;
        require(image <= 8192, "too many image tokens");
        std::vector<float> result(size_t(image + text_length) * 64 * 4);
        const int dimensions[] = {32, 48, 48};
        for (int64_t n = 0; n < image + text_length; ++n) {
            double positions[3] = {double(n < image ? text_length + 1 : n - image + 1), 0, 0};
            if (n < image) {
                positions[1] = double(n / width) - (height - 1) / 2.;
                positions[2] = double(n % width) - (width - 1) / 2.;
            }
            int offset = 0;
            for (int axis = 0; axis < 3; ++axis)
                for (int pair = 0; pair < dimensions[axis] / 2; ++pair) {
                    const float angle = float(positions[axis] / std::pow(10000., double(2 * pair) / dimensions[axis]));
                    auto r            = &result[(n * 64 + offset++) * 4];
                    r[0] = r[3] = std::cos(angle);
                    r[1]        = -std::sin(angle);
                    r[2]        = std::sin(angle);
                }
        }
        return result;
    }
    class Denoiser {
        Weights weights_;
        std::unique_ptr<DFlow::Model> model_;
#ifdef SD_USE_COREML
        std::shared_ptr<CoreMLPrefix> prefix_;
#endif

    public:
        Denoiser(ggml_backend_t backend, const std::string& path) : weights_(backend) {
            weights_.load({{path, "", "denoiser."}}, [&](ggml_context* c, const String2TensorStorage& storage, std::map<std::string, ggml_tensor*>& parameters) {
                model_ = std::make_unique<DFlow::Model>(DFlow::DFlowConfig::detect_from_weights(storage, "denoiser"));
                model_->init(c, storage, "denoiser");
                model_->get_param_tensors(parameters, "denoiser");
            });
        }
#ifdef SD_USE_COREML
        void enable_coreml(const std::string& path, int64_t tokens) {
            prefix_ = load_prefix(path, weights_.backend, tokens);
        }
#endif
        std::vector<float> prepare(const std::vector<float>& text) {
            require(text.size() % 2304 == 0 && !text.empty() && text.size() / 2304 < 8191, "invalid conditioning dimensions");
            const int64_t length = text.size() / 2304;
            auto rotations       = position_matrices(0, 0, length);
            Graph graph;
            auto x  = graph.input({2304, length}, text.data());
            auto pe = graph.input({2, 2, 64, length}, rotations.data());
            return graph.compute(weights_.backend, model_->prepare_text(graph.c, x, pe));
        }
        std::vector<float> forward(const std::vector<float>& latent, const std::vector<float>& text, const std::vector<float>& rotations, const std::vector<ggml_fp16_t>& register_bias, float time, bool drop, float query_scale) {
            require(latent.size() % 96 == 0 && text.size() % 2304 == 0, "invalid denoiser input dimensions");
            const int64_t image = latent.size() / 96, length = text.size() / 2304;
            require(image > 0 && image <= 8192 && length > 3 && length < 8191 && std::isfinite(time) && std::isfinite(query_scale), "invalid denoiser input");
            require(rotations.size() == size_t(image + length) * 64 * 4, "invalid denoiser rotary matrices");
            require(register_bias.empty() || register_bias.size() == size_t(image + length), "invalid register bias");
            std::array<float, 256> features;
            for (int i = 0; i < 128; ++i) {
                const float frequency = std::exp(float(-std::log(10000.)) * float(i) / 127.f);
                const float angle     = (time * 1000.f) * frequency;
                features[i]           = std::sin(angle);
                features[i + 128]     = std::cos(angle);
            }
            Graph graph;
            auto c    = graph.c;
            auto x    = graph.input({96, image}, latent.data());
            auto tx   = graph.input({2304, length}, text.data());
            auto t    = graph.input({256, 1}, features.data());
            auto pe   = graph.input({2, 2, 64, image + length}, rotations.data());
            ggml_tensor* mask = nullptr;
            if (!register_bias.empty()) {
                const int64_t padded = (image + length + 31) / 32 * 32;
                auto row = graph.input({image + length}, register_bias.data(), GGML_TYPE_F16);
                mask = ggml_repeat_4d(c, row, image + length, padded, 1, 1);
            }
            const auto path = drop ? DFlow::Path::Drop : DFlow::Path::Full;
#ifdef SD_USE_COREML
            if (prefix_) {
                std::vector<ggml_tensor*> mlps;
                auto out = model_->forward(c, x, tx, t, pe, path, query_scale, nullptr, mask, &mlps);
                return graph.compute(weights_.backend, out, [&](ggml_cgraph* g) {
                    compute_prefix(*prefix_, weights_.backend, g, mlps);
                });
            }
#endif
            return graph.compute(weights_.backend, model_->forward(c, x, tx, t, pe, path, query_scale, nullptr, mask));
        }
    };
}
#endif
