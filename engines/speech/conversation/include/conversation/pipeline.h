#pragma once

#include "conversation/defaults.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qvac::conversation {

constexpr int input_sample_rate = 16000;

struct Audio {
    std::vector<float> samples;
    int sample_rate = input_sample_rate;
};

enum class SpeechStatus { completed, interrupted, stopped, not_played, failed };

struct SpeechOutcome {
    SpeechStatus status = SpeechStatus::not_played;
    // Conservative UTF-8 byte boundaries from played audio and optional word confirmation.
    std::size_t spoken_chars = 0;
    std::size_t speaking_chars = 0;
};

struct Message {
    std::string role;
    std::string content;
    std::optional<SpeechOutcome> speech_outcome;
};

struct SpeechSegment {
    std::string text;
    float pace = 1.0f;
    std::string emotion = "neutral";
};

class Cancellation {
public:
    explicit Cancellation(const Cancellation * parent = nullptr) : parent_(parent) {}
    void cancel() noexcept { set_reason(cancelled_reason); }
    void interrupt() noexcept { set_reason(interrupted_reason); }
    void reset() noexcept { reason_.store(active_reason); }
    bool cancelled() const noexcept {
        return reason_.load() != active_reason || (parent_ && parent_->cancelled());
    }
    bool interrupted() const noexcept {
        return reason_.load() == interrupted_reason && !(parent_ && parent_->cancelled());
    }

private:
    static constexpr unsigned char active_reason = 0;
    static constexpr unsigned char cancelled_reason = 1;
    static constexpr unsigned char interrupted_reason = 2;
    const Cancellation * parent_;
    std::atomic<unsigned char> reason_{active_reason};
    void set_reason(unsigned char reason) noexcept {
        auto expected = active_reason;
        reason_.compare_exchange_strong(expected, reason);
    }
};

using TokenCallback = std::function<bool(const std::string &)>;
using AudioCallback = std::function<bool(const float *, std::size_t, int)>;
using TranscriptCallback = std::function<void(const std::string &)>;

class RecognitionStream {
public:
    virtual ~RecognitionStream() = default;
    virtual void push(const Audio &, Cancellation &) = 0;
    virtual std::string finish(Cancellation &) = 0;
};

class Recognizer {
public:
    virtual ~Recognizer() = default;
    virtual std::string transcribe(const Audio &, Cancellation &) = 0;
    // A null stream selects the host's throttled snapshot fallback.
    virtual std::unique_ptr<RecognitionStream> start_stream(const TranscriptCallback &) { return {}; }
};

class LanguageModel {
public:
    virtual ~LanguageModel() = default;
    // Stop generation when the callback returns false. Do not retain callbacks.
    virtual void generate(const std::vector<Message> &, const TokenCallback &, Cancellation &) = 0;
    virtual void generate_turn(const std::vector<Message> & messages, const TokenCallback & callback,
                               Cancellation & cancellation) {
        generate(messages, callback, cancellation);
    }
    // Optional private reasoning for judgments; adapters keep it out of callbacks.
    virtual void generate_reasoned(const std::vector<Message> & messages, const TokenCallback & callback,
                                   Cancellation & cancellation) {
        generate(messages, callback, cancellation);
    }
    // Callback receives only the continuation after a caller-supplied assistant prefix.
    // Unsupported implementations return false without calling the callback.
    virtual bool generate_continuation(const std::vector<Message> &, const std::string &,
                                       const TokenCallback &, Cancellation &) { return false; }
};

class Synthesizer {
public:
    virtual ~Synthesizer() = default;
    // PCM pointers are valid only during the callback. Stop on false.
    virtual void synthesize(const SpeechSegment &, const AudioCallback &, Cancellation &) = 0;
    // Release calling-thread inference caches before its persistent worker exits.
    virtual void release_thread_resources() noexcept {}
};

struct PipelineConfig {
    std::string system_prompt = defaults::system_prompt;
    std::string runtime_context;
    std::size_t max_history_messages = 12;
    std::size_t max_history_chars = defaults::history_chars;
    std::size_t max_input_chars = 2048;
    std::size_t max_output_chars = defaults::max_output_chars;
    std::size_t max_segment_chars = defaults::segment_chars;
    float max_utterance_seconds = 30.0f;
    bool voice_controls = false;
    bool assistant_interruption = false;
    // Retry a failed segment only if it delivered no PCM. Maximum: three retries.
    int synthesis_retries = 1;
    // Zero retains the legacy seconds limit; CLI input uses exact PCM samples.
    std::size_t max_utterance_samples = 0;
};

std::string effective_system_prompt(const PipelineConfig & config);

struct TurnCallbacks {
    std::function<void(const std::string &)> on_transcript;
    // Generated segments may be displayed before their speech is synthesized.
    std::function<void(const std::string &)> on_text;
    AudioCallback on_audio;
    // Before/after each segment's PCM delivery. Offset counts UTF-8 reply bytes;
    // true marks the end of its queued audio, not completed audible playback.
    std::function<void(std::size_t text_end, bool segment_finished)> on_speech_boundary;
};

struct TurnResult {
    std::string transcript;
    std::string reply;
    bool cancelled = false;
    bool output_limited = false;
    bool interrupted = false;
    std::uint64_t reply_id = 0;
    bool speech_failed = false;
    std::string speech_error;
    int synthesis_retries = 0;
};

class SynthesisExecutor;

// A single caller owns turns; Cancellation may be signalled from another thread.
// Generation, synthesis, and callback delivery run as separate stages.
// Generation yields to TTS computation at token callbacks. One completed next
// segment may wait ahead; PCM delivery and playback still overlap generation.
// Queued PCM is limited to two seconds.
// Turn callbacks remain serialized on the caller thread.
class Pipeline {
public:
    Pipeline(Recognizer &, LanguageModel &, Synthesizer &, PipelineConfig = {});
    ~Pipeline();
    TurnResult run_audio(const Audio &, Cancellation &, const TurnCallbacks & = {});
    TurnResult run_text(const std::string &, Cancellation &, const TurnCallbacks & = {});
    // Retain heard words without invoking generation or synthesizing an acknowledgement.
    TurnResult observe_text(const std::string &, Cancellation &, const TurnCallbacks & = {});
    TurnResult run_interjection(const std::string & input, const std::string & text,
                                Cancellation &, const TurnCallbacks & = {});
    void clear_history();
    void interrupt_reply(TurnResult & result);
    // Call after playback drains or stops. Duplicate or stale reports are ignored.
    void record_speech_outcome(const TurnResult &, SpeechOutcome);
    // Refine a failed/interrupted report from confirmed played words, without changing its status.
    bool refine_speech_outcome(const TurnResult &, std::size_t confirmed_chars);
    const std::vector<Message> & history() const noexcept { return history_; }
    const PipelineConfig & config() const noexcept { return config_; }

private:
    Recognizer & recognizer_;
    LanguageModel & language_model_;
    Synthesizer & synthesizer_;
    PipelineConfig config_;
    std::string system_prompt_;
    std::vector<Message> history_;
    bool previous_response_interrupted_ = false;
    std::uint64_t next_reply_id_ = 0;
    std::uint64_t latest_reply_id_ = 0;
    std::unique_ptr<SynthesisExecutor> synthesis_executor_;

    void validate_config() const;
    TurnResult run_reply(const std::string &, LanguageModel &, Cancellation &, const TurnCallbacks &, bool protect_capabilities);
    std::vector<Message> prepare_messages(const std::string & input) const;
    void trim_history(std::vector<Message> &, std::size_t reserve_chars,
                      std::size_t reserve_messages) const;
};

} // namespace qvac::conversation
