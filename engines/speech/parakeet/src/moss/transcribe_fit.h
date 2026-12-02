#pragma once

#include "parakeet/fit.h"

namespace parakeet::moss::detail {

bool charge_coreml_encoder(FitResult & result, uint64_t bytes);
void finish_transcribe_fit(FitResult &result, uint64_t margin);
// The ggml-only and Core ML-inclusive verdicts. With `memory_degrade` (the
// options carry a memory budget), a Core ML charge that fails where ggml alone
// fits turns Core ML off for memory and the effective verdict is ggml's.
void finish_coreml_fit(FitResult & result, uint64_t ggml_host_bytes, uint64_t margin,
                       bool memory_degrade = false);

}
