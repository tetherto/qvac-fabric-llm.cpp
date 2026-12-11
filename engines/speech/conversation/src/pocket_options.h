#pragma once

#include "conversation/adapters.h"
#include "tts-cpp/pocket/engine.h"

#include <stdexcept>

namespace qvac::conversation::detail {
inline tts_cpp::pocket::EngineOptions pocket_options(const SynthesizerConfig & config) {
    if (!config.pace.empty()) throw std::invalid_argument("Pocket does not support pace control");
    if (config.pocket_mimi_path.empty() || config.pocket_frontend_path.empty()) {
        throw std::invalid_argument("Pocket requires Mimi and frontend model paths");
    }
    if (config.voice.empty() == config.reference_audio_path.empty()) {
        throw std::invalid_argument("Pocket requires exactly one prepared voice path or reference WAV supported by an encoder-enabled checkpoint");
    }
    tts_cpp::pocket::EngineOptions options;
    options.flow_lm_path = config.model_path;
    options.mimi_path = config.pocket_mimi_path;
    options.frontend_path = config.pocket_frontend_path;
    options.voice_path = config.voice;
    options.reference_audio_path = config.reference_audio_path;
    options.n_threads = config.threads;
    options.use_gpu = config.gpu_layers > 0;
    options.backend = config.backend;
    options.backends_dir = config.backends_dir;
    options.output_sample_rate = config.sample_rate;
    options.max_tokens = config.pocket_max_tokens;
    options.steps = config.steps > 0 ? config.steps : 1;
    options.seed = static_cast<uint32_t>(config.seed);
    return options;
}

} // namespace qvac::conversation::detail
