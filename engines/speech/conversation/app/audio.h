#pragma once

#include "played_speech.h"
#include "conversation/amphionlive_barge_in.h"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qvac::conversation::app {

constexpr int capture_sample_rate = 16000;
using AudioClock = std::chrono::steady_clock;

struct PlaybackTiming {
    AudioClock::time_point first_submitted;
    AudioClock::time_point last_submitted;
    std::chrono::milliseconds buffer_delay{};
};

struct CaptureOptions {
    int device = -1;
    float threshold = 0.012f;
    int silence_ms = 1500;
    int minimum_speech_ms = 200;
    int maximum_utterance_ms = 120000;
    int priming_ms = 500;
    int preroll_ms = 500;
    // Quiet speech can take longer than energy onset to receive neural approval.
    int speech_preroll_ms = 1500;
    bool adaptive_threshold = true;
    int interruption_speech_ms = 200;
    int playback_barge_in_ms = 0;
    // Process echo-reduced PCM and poll the current playback candidate off-thread.
    AmphionLiveBargeIn playback_yield;
    float playback_yield_threshold = AmphionLiveConfig::default_threshold;
    // Continuation protection starts at audible playback, after synthesis latency.
    int interjection_guard_silence_ms = 250;
    int interjection_guard_max_ms = 3000;
    float speech_probability_threshold = 0.6f;
    // The optional classifier consumes mono 16 kHz PCM on the capture thread.
    // Negative probabilities mean that its initial analysis window is pending.
    std::function<float(const float *, std::size_t)> speech_probability;
    std::function<void()> speech_probability_reset;
};

class TurnDetector {
public:
    explicit TurnDetector(CaptureOptions options);
    bool push(const float * samples, std::size_t count, bool hold_candidate = false);
    bool has_speech() const;
    void accept_candidate();
    const std::vector<float> & audio_samples() const noexcept { return audio_; }
    bool voiced_last_frame() const noexcept { return voiced_last_frame_; }
    bool exceeded_limit() const noexcept { return exceeded_limit_; }
    std::vector<float> take();
private:
    CaptureOptions options_;
    std::vector<float> audio_;
    std::size_t speech_samples_ = 0;
    std::size_t silence_samples_ = 0;
    bool started_ = false;
    bool exceeded_limit_ = false;
    bool voiced_last_frame_ = false;
    void update_activity(bool voiced, std::size_t count);
};

struct AudioDeviceInfo {
    int index;
    std::string name;
    bool is_default;
};

struct AudioDevices {
    std::vector<AudioDeviceInfo> capture;
    std::vector<AudioDeviceInfo> playback;
};

struct CaptureUpdate;
// False rejects a completed turn without stopping microphone capture.
using CaptureObserver = std::function<bool(const CaptureUpdate &)>;

class DuplexAudioDevice;
std::shared_ptr<DuplexAudioDevice> open_voice_processing_audio(int capture_device, int playback_device,
    int playback_rate, const std::function<void(const std::string &)> & on_fallback = {});

AudioDevices audio_devices();
void list_audio_devices();
std::vector<float> capture_turn(const CaptureOptions & options, const std::atomic<bool> & stop,
                                const std::function<void()> & on_ready = {},
                                const std::function<void()> & on_limit = {},
                                const std::function<void(float)> & on_level = {},
                                const CaptureObserver & on_capture = {});
std::vector<float> read_audio_file(const std::string & path, int maximum_ms);

class PersistentAudioInput {
public:
    PersistentAudioInput(const CaptureOptions &, const std::atomic<bool> & stop,
                         std::function<void()> on_ready = {},
                         std::function<void()> on_limit = {},
                         std::function<void(float)> on_level = {},
                         std::function<void(const std::string &)> on_notice = {},
                         CaptureObserver on_capture = {},
                         std::shared_ptr<DuplexAudioDevice> duplex = {});
    ~PersistentAudioInput();
    PersistentAudioInput(const PersistentAudioInput &) = delete;
    PersistentAudioInput & operator=(const PersistentAudioInput &) = delete;
    void wait_ready();
    std::vector<float> wait_turn();
    // A timeout returns nullopt; an ended capture returns an empty vector.
    std::optional<std::vector<float>> wait_turn_for(std::chrono::milliseconds timeout);
    // Freeze confirmed speech now; deliver completion on the capture worker.
    // Guarded boundaries protect continuation until playback and a pause/bound.
    bool request_endpoint(bool guard_until_pause = true);
    // Ending a response also releases its interjection guard, including no audio.
    void set_responding(bool responding);
    void set_interrupt_handler(std::function<void(AudioClock::time_point)> handler);
    void record_playback(const float *, std::size_t, int sample_rate);
    float effective_threshold() const;
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

class AudioOutput {
public:
    AudioOutput(bool play, int device, std::string output_path, const std::atomic<bool> & stop,
                std::shared_ptr<DuplexAudioDevice> duplex = {}, std::string input_path = {});
    ~AudioOutput();
    AudioOutput(const AudioOutput &) = delete;
    AudioOutput & operator=(const AudioOutput &) = delete;
    void write(const float * samples, std::size_t count, int sample_rate);
    void drain();
    void interrupt();
    void reset_interrupt();
    PlaybackTiming playback_timing();
    void set_playback_reference(std::function<void(const float *, std::size_t, int)> callback);
    void mark_speech_boundary(std::size_t text_end, bool segment_finished);
    // Called off the device thread; clearing the callback waits for its caller.
    void set_speech_progress(std::function<void(std::size_t spoken_chars, std::size_t speaking_chars)> callback);
    void enable_word_feedback(bool enabled);
    // Move the active segment's device-clock-confirmed PCM prefix, at 16 kHz.
    // Frozen interruption snapshots survive reset until taken; headless is empty.
    PlayedSpeechSnapshot take_played_speech();
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};
}
