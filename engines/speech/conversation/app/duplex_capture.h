#pragma once

#include "audio.h"

#include <mutex>
#include <chrono>
#include <optional>
#include <vector>

namespace qvac::conversation::app {

struct CaptureUpdate {
    bool became_ready = false;
    bool interrupted = false;
    bool completed = false;
    bool discarded = false;
    bool speech_started = false;
    float rms = 0;
    AudioClock::time_point speech_end;
    AudioClock::time_point interruption_onset;
    std::optional<float> playback_yield_score;
    // Echo-reduced, confirmed speech deltas, including retained onset audio.
    std::vector<float> live_samples;
    std::vector<float> samples;
};

namespace capture_detail {
struct EchoSearchWindow {
    std::size_t first_start;
    std::size_t last_start;
};

std::optional<EchoSearchWindow> find_echo_search_window(const std::vector<float> & reference,
    std::size_t frame_samples, std::size_t maximum_delay);
}

// The same processor accepts actual device frames and deterministic test PCM.
// Only record_playback() may be called concurrently with capture processing.
class DuplexCaptureProcessor {
public:
    explicit DuplexCaptureProcessor(CaptureOptions options, bool playback_echo_cancelled = false);
    std::vector<CaptureUpdate> push_updates(const float * samples, std::size_t count);
    // Convenience for callers that cannot encounter multiple turns during priming.
    CaptureUpdate push(const float * samples, std::size_t count);
    CaptureUpdate force_endpoint(bool guard_until_pause = true);
    bool can_endpoint() const noexcept;
    void set_responding(bool responding);
    void record_playback(const float * samples, std::size_t count, int sample_rate);
    bool ready() const noexcept { return ready_; }
    float effective_threshold() const noexcept { return effective_threshold_; }
private:
    CaptureOptions options_;
    TurnDetector detector_;
    bool responding_ = false;
    bool ready_ = false;
    std::size_t interruption_speech_samples_ = 0;
    std::size_t interruption_quiet_samples_ = 0;
    std::size_t response_playback_sequence_ = 0;
    bool overlap_candidate_ = false;
    bool overlap_completed_ = false;
    AudioClock::time_point voiced_onset_;
    AudioClock::time_point last_voiced_;
    std::size_t streamed_samples_ = 0;
    bool streaming_ = false;
    bool guarding_interjection_ = false;
    bool guard_playback_started_ = false;
    std::atomic<std::size_t> audible_playback_sequence_{0};
    std::size_t guard_playback_sequence_ = 0;
    std::size_t guard_samples_ = 0;
    std::size_t guard_silence_samples_ = 0;
    float effective_threshold_;
    std::vector<float> priming_;
    std::vector<float> calibration_rms_;
    const bool playback_echo_cancelled_;
    std::mutex reference_mutex_;
    std::vector<float> reference_;
    double reference_fraction_ = 0;
    int reference_rate_ = 0;
    std::chrono::steady_clock::time_point reference_time_{};

    void calibrate();
    void reset_detector(bool reset_classifier = true);
    void append_live_audio(CaptureUpdate &);
    bool suppress_continuation(const float *, std::size_t);
    std::vector<float> remove_echo(const float *, std::size_t);
    bool track_interruption(const float * pcm, std::size_t count, bool completed, CaptureUpdate &);
    void process_frame(const float *, std::size_t, CaptureUpdate &);
    std::vector<CaptureUpdate> replay_priming();
};

} // namespace qvac::conversation::app
