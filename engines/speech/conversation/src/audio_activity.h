#pragma once

#include <algorithm>
#include <cstddef>
#include <vector>

namespace qvac::conversation::detail {

inline bool has_minimum_rms(const std::vector<float> & samples, float minimum_rms) {
    if (samples.empty()) return false;
    if (minimum_rms == 0) return true;
    constexpr std::size_t activity_frame_samples = 320;
    const double minimum_squared_rms = double(minimum_rms) * minimum_rms;
    for (std::size_t begin = 0; begin < samples.size(); begin += activity_frame_samples) {
        const auto count = std::min(activity_frame_samples, samples.size() - begin);
        double squared_energy = 0;
        for (std::size_t index = 0; index < count; ++index) {
            const auto sample = samples[begin + index];
            squared_energy += double(sample) * sample;
        }
        if (squared_energy >= minimum_squared_rms * count) return true;
    }
    return false;
}

} // namespace qvac::conversation::detail
