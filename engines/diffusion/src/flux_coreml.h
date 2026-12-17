#ifndef __SD_FLUX_COREML_H__
#define __SD_FLUX_COREML_H__

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

// Core ML sidecars use float32 I/O with shapes in reverse ggml dimension
// order: ggml [W,H,C,N] is Core ML [N,C,H,W]. All arrays are contiguous.
struct FluxCoreMLTensor {
    const float* data;
    int64_t ne[4];
};

// A model, or a folder of chunk<k> models run in order. A multifunction model (iOS 18 / macOS 15) holds one
// fixed-shape function per resolution; each prediction uses the function whose latent shape matches,
// loading it on first use and releasing the one used before.
struct FluxCoreMLModel;

using FluxCoreMLShape = std::array<int64_t, 4>;

struct FluxCoreMLInputs {
    FluxCoreMLShape latent;
    std::optional<FluxCoreMLShape> reference;

    bool operator==(const FluxCoreMLInputs& other) const {
        return latent == other.latent && reference == other.reference;
    }
};

FluxCoreMLModel* flux_coreml_open(const char* path, std::string* error, bool shapes_only = false);
std::vector<FluxCoreMLInputs> flux_coreml_input_shapes(FluxCoreMLModel* model);
std::optional<std::vector<FluxCoreMLInputs>> flux_coreml_inspect_inputs(const char* path);
void flux_coreml_close(FluxCoreMLModel* model);
bool flux_coreml_predict(FluxCoreMLModel* model,
                         const FluxCoreMLTensor& latent,
                         const FluxCoreMLTensor& timesteps,
                         const FluxCoreMLTensor& context,
                         const FluxCoreMLTensor* pooled,
                         const FluxCoreMLTensor* guidance,
                         float* output,
                         std::string* error,
                         const FluxCoreMLTensor* reference = nullptr);

#endif
