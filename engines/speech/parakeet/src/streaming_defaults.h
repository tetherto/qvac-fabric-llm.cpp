#pragma once

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace parakeet {

constexpr int kTdtMinimumPushChunkMs = 30000;
constexpr int kTranscribePsy2MinimumPushChunkMs = 2000;
constexpr const char * kTranscribePsy2DescriptionMark = "TranscribePsy2";
constexpr const char * kMinimumPushChunkKey = "parakeet.streaming.min_push_chunk_ms";
constexpr int kStreamMillisecondsPerSecond = 1000;
constexpr int64_t kLargestSampleCount = std::numeric_limits<int>::max();

// The shortest push chunk a TDT model streams without losing phrases: the
// GGUF's parakeet.streaming.min_push_chunk_ms key when it carries one,
// TranscribePsy2's measured 2 s (identified by its description), and the
// 30 s guard for every other offline TDT model. A key too large for a chunk
// length is a malformed GGUF.
inline int tdt_minimum_push_chunk_ms(uint32_t key_ms, const std::string & description) {
    if (key_ms > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        throw std::runtime_error(std::string("gguf: ") + kMinimumPushChunkKey + " is out of range");
    }
    if (key_ms > 0) return static_cast<int>(key_ms);
    if (description.find(kTranscribePsy2DescriptionMark) != std::string::npos) {
        return kTranscribePsy2MinimumPushChunkMs;
    }
    return kTdtMinimumPushChunkMs;
}

inline int resolve_auto_language_gate_ms(int requested_ms, int maximum_ms) {
    if (requested_ms < 0 || requested_ms > maximum_ms) {
        throw std::invalid_argument("The automatic-language gate must be between 0 and 20000 ms");
    }
    return requested_ms == 0 ? maximum_ms : requested_ms;
}

inline int resolve_tdt_push_chunk_ms(int requested_ms, int minimum_ms = kTdtMinimumPushChunkMs) {
    if (requested_ms == 0) return minimum_ms;
    if (requested_ms < minimum_ms) {
        const std::string minimum = std::to_string(minimum_ms);
        throw std::runtime_error(
            "Engine::stream_start: this offline TDT model requires chunk_ms >= " + minimum + "; "
            "shorter push-stream windows can silently drop phrases. "
            "Use chunk_ms=" + minimum + " or a cache-aware streaming model.");
    }
    return requested_ms;
}

inline int checked_sample_count(int64_t samples) {
    if (samples > kLargestSampleCount) {
        throw std::runtime_error("Engine::stream_start: chunk_ms, left_context_ms and right_lookahead_ms "
                                 "span more audio than a stream window can hold");
    }
    return static_cast<int>(samples);
}

inline int stream_samples(int sample_rate, int duration_ms) {
    return checked_sample_count(int64_t{sample_rate} * duration_ms / kStreamMillisecondsPerSecond);
}

inline int stream_window_samples(int left_context_samples, int chunk_samples, int right_lookahead_samples) {
    return checked_sample_count(int64_t{left_context_samples} + chunk_samples + right_lookahead_samples);
}

inline int resolve_transcription_chunk_ms(int requested_ms, bool full_eu) {
    constexpr int kAutomaticChunkMs = 0;
    constexpr int kDefaultChunkMs = 1000;
    constexpr int kFullEuChunkMs = 2000;
    if (requested_ms != kAutomaticChunkMs) return requested_ms;
    return full_eu ? kFullEuChunkMs : kDefaultChunkMs;
}

}  // namespace parakeet
