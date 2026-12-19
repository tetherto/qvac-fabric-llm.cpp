#pragma once

#include "parakeet/fit.h"

#include <cstdint>
#include <optional>
#include <string>

namespace parakeet::moss::detail {

// The Core ML encoder the engine would take, as fit charges it: the route
// ("prebuilt", "generate" or "none"), its charge in bytes (0 for a prebuilt
// bundle with no estimate), whether the charge is a template's validated
// envelope, and why Core ML is off for the instance (empty when it is on).
struct CoremlEncoderProjection {
    std::string route = "none";
    uint64_t bytes = 0;
    bool validated = false;
    std::string disabled_reason;
};

bool charge_coreml_encoder(FitResult & result, uint64_t bytes);
// Records the projection in result.coreml and charges a routed encoder to
// host memory. False, with the result an Error, when a routed encoder's
// charge has no estimate.
bool apply_coreml_encoder(FitResult & result, const CoremlEncoderProjection & projection);
void finish_transcribe_fit(FitResult &result, uint64_t margin);
// The ggml-only and Core ML-inclusive verdicts, against device_free_bytes.
// With a memory `budget`, memory-degrade is decided as the engine decides it,
// against the budget alone: a Core ML-inclusive total over it with the ggml
// total within it turns Core ML off for memory, and the effective verdict is
// ggml's.
void finish_coreml_fit(FitResult & result, uint64_t ggml_host_bytes, uint64_t margin,
                       std::optional<uint64_t> budget = std::nullopt);

}
