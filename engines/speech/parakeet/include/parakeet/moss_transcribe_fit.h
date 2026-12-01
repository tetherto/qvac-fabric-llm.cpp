#pragma once

#include "parakeet/fit.h"
#include "parakeet/moss_transcribe.h"

namespace parakeet::moss {

// The Core ML encoder the engine would use (an adjacent bundle, or the encoder
// generated from the GGUF) adds a conservative memory envelope to the ggml
// projection: FitResult::coreml reports it, host_bytes and the top-level
// verdict include it (coreml.fits == fits), and ggml_only_fits is the verdict
// without it. A bundle without a readable weights file, or a backend with a
// separate memory pool, returns "coreml-memory-estimate-unavailable".

PARAKEET_API FitResult fit_params(const TranscribeOptions & options, const TranscribeRequest & request,
                                 double audio_seconds, uint64_t margin_bytes);

}
