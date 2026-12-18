#pragma once

#include <cstddef>
#include <functional>
#include <optional>
#include <string>

namespace qvac::conversation {

struct AmphionLiveConfig {
    std::string encoder_path;
    std::string yield_path;
    std::string backend = "cpu";
    std::string backends_dir;
    int threads = 4;
    static constexpr float default_threshold = 0.005f;
    float threshold = default_threshold;
};

struct AmphionLiveDecision {
    AmphionLiveDecision() = default;
    AmphionLiveDecision(std::optional<float> probability, bool fallback = false)
        : score(probability), duration_fallback(fallback) {}

    std::optional<float> score;
    bool duration_fallback = false;
};

// Queues PCM on the capture thread and reports a decision for its active overlap.
// A zero-length frame can end the active overlap without queuing more audio.
using AmphionLiveBargeIn = std::function<AmphionLiveDecision(const float *, std::size_t, bool)>;
AmphionLiveBargeIn make_amphionlive_barge_in(const AmphionLiveConfig & config);

} // namespace qvac::conversation
