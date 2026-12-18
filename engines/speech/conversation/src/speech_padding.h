#pragma once

#include "conversation/defaults.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <stdexcept>

namespace qvac::conversation::detail {

struct SpeechPaddingConfig {
    bool trim_silence = defaults::tts_trim_silence;
    int leading_silence_ms = defaults::tts_leading_silence_ms;
    int trailing_silence_ms = defaults::tts_trailing_silence_ms;
    float silence_rms = defaults::tts_silence_rms;
};

struct AudioRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

inline constexpr int padding_window_ms = 10;
inline constexpr int padding_milliseconds_per_second = 1000;
inline constexpr int maximum_speech_padding_ms = 2000;
inline constexpr int minimum_padding_sample_rate = 8000;
inline constexpr int maximum_padding_sample_rate = 192000;
inline constexpr float minimum_padding_rms = 0.000001f;
inline constexpr float maximum_padding_rms = 0.1f;
inline constexpr float relative_padding_rms = 0.01f;

inline void validate_speech_padding(const SpeechPaddingConfig & config) {
    if (config.leading_silence_ms < 0 || config.leading_silence_ms > maximum_speech_padding_ms ||
        config.trailing_silence_ms < 0 || config.trailing_silence_ms > maximum_speech_padding_ms ||
        !std::isfinite(config.silence_rms) || config.silence_rms < minimum_padding_rms ||
        config.silence_rms > maximum_padding_rms) {
        throw std::invalid_argument("Invalid speech padding margins or RMS threshold");
    }
}

inline double padding_window_rms(const float * samples, std::size_t count) {
    double energy = 0;
    for (std::size_t index = 0; index < count; ++index) {
        if (!std::isfinite(samples[index])) throw std::invalid_argument("Speech padding PCM must be finite");
        energy += double(samples[index]) * samples[index];
    }
    return std::sqrt(energy / count);
}

inline double find_padding_peak_rms(const float * samples, std::size_t count, std::size_t window) {
    double peak = 0;
    for (std::size_t offset = 0; offset < count; offset += window) {
        peak = std::max(peak, padding_window_rms(samples + offset, std::min(window, count - offset)));
    }
    return peak;
}

inline AudioRange find_padding_activity(const float * samples, std::size_t count,
                                        std::size_t window, double threshold) {
    AudioRange active{count, 0};
    for (std::size_t offset = 0; offset < count; offset += window) {
        const auto size = std::min(window, count - offset);
        if (padding_window_rms(samples + offset, size) >= threshold) {
            active.begin = std::min(active.begin, offset);
            active.end = offset + size;
        }
    }
    return active;
}

// Return a contiguous view: internal pauses and every retained sample are unchanged.
// The relative threshold protects quiet voices; digital silence has an empty view.
inline AudioRange find_speech_range(const float * samples, std::size_t count, int sample_rate,
                                    const SpeechPaddingConfig & config = {}) {
    validate_speech_padding(config);
    if ((!samples && count) || sample_rate < minimum_padding_sample_rate || sample_rate > maximum_padding_sample_rate) {
        throw std::invalid_argument("Invalid speech padding PCM or sample rate");
    }
    if (!config.trim_silence || !count) return {0, count};
    const auto window = static_cast<std::size_t>(sample_rate) * padding_window_ms / padding_milliseconds_per_second;
    const auto peak = find_padding_peak_rms(samples, count, window);
    if (peak == 0) return {};
    const auto threshold = std::min(double(config.silence_rms), peak * relative_padding_rms);
    const auto active = find_padding_activity(samples, count, window, threshold);
    const auto leading = static_cast<std::size_t>(sample_rate) * config.leading_silence_ms / padding_milliseconds_per_second;
    const auto trailing = static_cast<std::size_t>(sample_rate) * config.trailing_silence_ms / padding_milliseconds_per_second;
    return {active.begin > leading ? active.begin - leading : 0,
            active.end + std::min(trailing, count - active.end)};
}

} // namespace qvac::conversation::detail
