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
//
// With options.coreml.memory_budget_bytes set (a Core ML build on a device
// that shares host memory; elsewhere it is ignored), both verdicts compare
// against the smaller of that budget and the device's free memory
// (device_free_bytes reports it). Memory-degrade follows the budget alone, as
// the engine decides it: when the Core ML-inclusive total exceeds the budget
// and the ggml-only total fits it, coreml.fits is false,
// coreml.disabled_reason is "memory", coreml.bytes keeps the charge, and the
// top-level verdict and host_bytes are the ggml-only ones the engine runs
// with.

PARAKEET_API FitResult fit_params(const TranscribeOptions & options, const TranscribeRequest & request,
                                 double audio_seconds, uint64_t margin_bytes);

}
