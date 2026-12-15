#ifndef __SD_MODEL_VAE_COREML_QWEN_VAE_HPP__
#define __SD_MODEL_VAE_COREML_QWEN_VAE_HPP__

#include "coreml_image_decoder.h"
#include "model/vae/wan_vae.hpp"

struct CoreMLQwenImageVAE : public WAN::WanVAERunner {
    std::unique_ptr<CoreMLImageDecoder> decoder;

    using WAN::WanVAERunner::WanVAERunner;

    sd::Tensor<float> decode(int n_threads,
                             const sd::Tensor<float>& x,
                             sd_tiling_params_t tiling_params,
                             bool decode_video,
                             bool circular_x,
                             bool circular_y,
                             bool silent) override {
        if (decoder && !measure_mode_enabled() && !decode_video && !circular_x && !circular_y &&
            !resolve_tiling_params(tiling_params).enabled && x.dim() == 4) {
            const auto& s                 = x.shape();
            const int64_t latent_shape[4] = {s[3], s[2], s[1], s[0]};
            if (decoder->supports_latent_shape(latent_shape)) {
                const int64_t width          = s[0] * decoder->scale();
                const int64_t height         = s[1] * decoder->scale();
                const int64_t image_shape[4] = {s[3], 4, height, width};
                sd::Tensor<float> image({width, height, 4, s[3]});
                if (!decoder->decode(x.data(), latent_shape, image.data(), image_shape)) {
                    return {};
                }
                scale_tensor_to_0_1(&image);
                return image;
            }
            LOG_DEBUG("coreml qwen vae: no function for this resolution, using the native VAE");
        }
        return WAN::WanVAERunner::decode(n_threads, x, tiling_params, decode_video, circular_x, circular_y, silent);
    }
};

#endif  // __SD_MODEL_VAE_COREML_QWEN_VAE_HPP__
