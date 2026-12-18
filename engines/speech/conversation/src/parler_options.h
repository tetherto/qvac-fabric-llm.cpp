#pragma once

#include "conversation/adapters.h"
#include "tts-cpp/parler/engine.h"

#include <cmath>
#include <stdexcept>

namespace qvac::conversation::detail {
inline tts_cpp::parler::EngineOptions parler_options(const SynthesizerConfig & config) {
    if (!config.pace.empty()) throw std::invalid_argument("Parler uses per-segment pace; enable voice controls instead of static pace");
    tts_cpp::parler::EngineOptions options;
    options.model_gguf_path = config.model_path;
    options.default_description = config.description;
    options.n_threads = config.threads;
    options.n_gpu_layers = config.gpu_layers;
    options.backend = config.backend;
    options.backends_dir = config.backends_dir;
    options.seed = config.seed;
    options.max_frames = config.max_frames;
    options.stream_chunk_frames = config.stream_chunk_size;
    return options;
}

inline std::string describe_parler_segment(const std::string & base, const SpeechSegment & segment) {
    if (!std::isfinite(segment.pace) || segment.pace < 0.5f || segment.pace > 2.0f) {
        throw std::invalid_argument("Segment pace must be between 0.5 and 2.0");
    }
    const std::string emotions[] = {"neutral", "happy", "sad", "calm", "excited"};
    bool supported = false;
    for (const auto & emotion : emotions) supported = supported || segment.emotion == emotion;
    if (!supported) throw std::invalid_argument("Unsupported segment emotion");
    std::string description = base;
    if (segment.pace < 1.0f) description += " The speaker speaks slowly.";
    if (segment.pace > 1.0f) description += " The speaker speaks quickly.";
    if (segment.emotion != "neutral") description += " The speaker sounds " + segment.emotion + ".";
    return description;
}

} // namespace qvac::conversation::detail
