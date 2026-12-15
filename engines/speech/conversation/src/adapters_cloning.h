#pragma once

#include "conversation/adapters.h"

namespace qvac::conversation::detail {
std::unique_ptr<Synthesizer> make_cloning_synthesizer(const SynthesizerConfig & config);
} // namespace qvac::conversation::detail
