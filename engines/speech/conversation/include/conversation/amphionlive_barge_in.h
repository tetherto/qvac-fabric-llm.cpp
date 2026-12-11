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

// Queues PCM on the capture thread and reports a decision for its active overlap.
using AmphionLiveBargeIn = std::function<std::optional<float>(const float *, std::size_t, bool)>;
AmphionLiveBargeIn make_amphionlive_barge_in(const AmphionLiveConfig & config);

} // namespace qvac::conversation
