#pragma once

#include "conversation/pipeline.h"

#include <chrono>
#include <future>

namespace qvac::conversation {

struct LiveTranscript {
    std::string text;
    std::chrono::steady_clock::time_point completed;
};

struct LiveRecognitionOptions {
    std::size_t maximum_samples = input_sample_rate * 120;
    std::size_t snapshot_interval_samples = input_sample_rate;
    // Native previews are provisional; a final batch pass preserves offline accuracy.
    bool finalize_with_batch = true;
    bool skip_batch_when_stable = false;
};

// Capture only enqueues PCM. One worker owns the recognizer and its streams.
// Partial text replaces the previous hypothesis, rather than appending to it.
class LiveRecognition {
public:
    using PartialCallback = std::function<void(int, const std::string &)>;
    LiveRecognition(Recognizer &, Cancellation & session, PartialCallback,
                    LiveRecognitionOptions = {});
    ~LiveRecognition();
    LiveRecognition(const LiveRecognition &) = delete;
    LiveRecognition & operator=(const LiveRecognition &) = delete;
    void start(int turn);
    // A full pending-turn queue is recoverable; invalid or duplicate IDs still throw.
    bool try_start(int turn);
    bool push(int turn, const float *, std::size_t);
    // A nonempty final capture replaces streamed PCM for authoritative batch recognition.
    std::future<LiveTranscript> finish(int turn, Audio final_audio = {});
    // Optional playback-reference ASR uses the same worker, never a live stream.
    // Busy recognition or resumed user speech produces an empty result.
    std::future<std::string> transcribe_reference(Audio);
    void discard(int turn);
private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace qvac::conversation
