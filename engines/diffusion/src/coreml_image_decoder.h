#ifndef __SD_COREML_IMAGE_DECODER_H__
#define __SD_COREML_IMAGE_DECODER_H__

#include <cstdint>
#include <memory>
#include <string>

// Runs a fixed-shape Core ML image decoder for a tiny autoencoder or Qwen-Image-2.1.
// Tiny autoencoders (TAESD, TAEF2 and SDXS) are exported to Core ML
// (see script/coreml/convert_tae_decoder.py) in place of the ggml TinyDecoder.
// Expected model I/O (float32, fixed shapes):
//   latent [N, C, h, w] -> image [N, 3, s*h, s*w], in [0, 1] before sd.cpp clamps it
// s is 8, or 16 for TAEF2, whose graph includes the 2x2 unpatchify of FLUX.2's 128-channel latent.
// A multifunction model (iOS 18 / macOS 15) holds one fixed-shape function per resolution; each decode uses
// the function whose latent shape matches, loading it on first use.
// Tiny autoencoders use SD_COREML_COMPUTE_UNITS (default cpu_ne).
// Qwen-Image-2.1 decodes 64-channel latents to 4-channel RGBA at 16x in [-1, 1], using CPU and GPU.
class CoreMLImageDecoder {
public:
    enum class Kind { Tiny,
                      QwenImage21 };

    static std::unique_ptr<CoreMLImageDecoder> load(const std::string& path, Kind kind = Kind::Tiny);
    virtual ~CoreMLImageDecoder() = default;

    // Image pixels per latent pixel along each axis: 8, or 16 for TAEF2.
    virtual int64_t scale() const = 0;

    virtual bool supports_latent_shape(const int64_t latent_shape[4]) const = 0;

    // latent is [N, C, h, w] and image is [N, channels, s*h, s*w], both contiguous float32. Both shapes must match
    // the model's, so the decoder never writes more than image_shape holds.
    virtual bool decode(const float* latent, const int64_t latent_shape[4], float* image, const int64_t image_shape[4]) = 0;
};

#endif  // __SD_COREML_IMAGE_DECODER_H__
