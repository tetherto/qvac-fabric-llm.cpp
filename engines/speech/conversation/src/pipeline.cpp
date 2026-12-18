#include "conversation/pipeline.h"
#include "interjection_capability.h"
#include "speech_text.h"
#include "speech_outcome.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <exception>
#include <future>
#include <mutex>
#include <thread>
#include <cctype>
#include <locale>
#include <sstream>
#include <stdexcept>
#include <utility>

namespace qvac::conversation {

// Keep model caches on one synthesis thread for the lifetime of the session.
class SynthesisExecutor {
public:
    explicit SynthesisExecutor(Synthesizer & synthesizer)
        : synthesizer_(synthesizer), worker_([this] { run(); }) {}

    ~SynthesisExecutor() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_one();
        worker_.join();
    }

    std::future<void> submit(std::function<void()> action) {
        auto task = std::make_shared<std::packaged_task<void()>>(std::move(action));
        auto completed = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex_);
            action_ = [task] { (*task)(); };
        }
        changed_.notify_one();
        return completed;
    }

private:
    Synthesizer & synthesizer_;
    std::mutex mutex_;
    std::condition_variable changed_;
    bool stopping_ = false;
    std::function<void()> action_;
    std::thread worker_;

    void run() {
        for (;;) {
            std::unique_lock<std::mutex> lock(mutex_);
            changed_.wait(lock, [this] { return stopping_ || static_cast<bool>(action_); });
            if (stopping_) break;
            auto action = std::move(action_);
            action_ = {};
            lock.unlock();
            action();
        }
        synthesizer_.release_thread_resources();
    }
};

namespace {

constexpr std::size_t minimum_segment_chars = 80;
constexpr std::size_t preferred_segment_chars = 240;
constexpr int audio_block_milliseconds = 100;
constexpr std::size_t maximum_queued_audio_blocks = 20;
constexpr std::size_t maximum_queued_speech_jobs = 1;
constexpr int milliseconds_per_second = 1000;
constexpr int minimum_output_sample_rate = 8000;
constexpr int maximum_output_sample_rate = 192000;
constexpr auto cancellation_poll_interval = std::chrono::milliseconds(10);
constexpr std::size_t maximum_control_chars = 64;
constexpr float minimum_pace = 0.5f;
constexpr float maximum_pace = 2.0f;
constexpr auto unknown_asr_token = "<unk>";
constexpr auto interruption_context =
    "\nThe previous response was stopped before completion. Its assistant message contains the text "
    "already sent to the user; playback may have stopped earlier. Answer the latest user message directly "
    "instead of resuming or repeating the interrupted answer.";

bool is_space(char value) {
    return std::isspace(static_cast<unsigned char>(value)) != 0;
}

std::string remove_unknown_asr_tokens(std::string transcript) {
    const auto token_size = std::char_traits<char>::length(unknown_asr_token);
    for (auto position = transcript.find(unknown_asr_token); position != std::string::npos;
         position = transcript.find(unknown_asr_token, position)) {
        transcript.erase(position, token_size);
    }
    return transcript;
}

std::string trim(std::string value) {
    const auto begin = std::find_if_not(value.begin(), value.end(), is_space);
    const auto end = std::find_if_not(value.rbegin(), value.rend(), is_space).base();
    return begin < end ? std::string(begin, end) : std::string{};
}

std::size_t utf8_prefix(const std::string & value, std::size_t limit) {
    if (limit >= value.size()) return value.size();
    while (limit > 0 && (static_cast<unsigned char>(value[limit]) & 0xc0) == 0x80) --limit;
    return limit;
}

void trim_incomplete_utf8(std::string & value) {
    if (value.empty()) return;
    auto start = value.size() - 1;
    while (start > 0 && (static_cast<unsigned char>(value[start]) & 0xc0) == 0x80) --start;
    const auto lead = static_cast<unsigned char>(value[start]);
    const std::size_t expected = lead < 0x80 ? 1 : lead < 0xe0 ? 2 : lead < 0xf0 ? 3 : 4;
    if (value.size() - start < expected) value.resize(start);
}

bool is_emotion(const std::string & value) {
    return value == "neutral" || value == "happy" || value == "sad" ||
           value == "calm" || value == "excited";
}

SpeechSegment parse_segment(std::string value, bool controls) {
    SpeechSegment segment;
    value = trim(std::move(value));
    if (!controls || value.empty() || value.front() != '[') {
        segment.text = std::move(value);
        return segment;
    }
    const auto end = value.find(']');
    if (end == std::string::npos || end > maximum_control_chars) {
        throw std::runtime_error("Malformed speech control prefix");
    }
    std::istringstream fields(value.substr(1, end - 1));
    fields.imbue(std::locale::classic());
    std::string pace_field, emotion_field, extra;
    fields >> pace_field >> emotion_field;
    if (pace_field.rfind("pace=", 0) == 0 && emotion_field.rfind("emotion=", 0) == 0 && !(fields >> extra)) {
        std::istringstream number(pace_field.substr(5));
        number.imbue(std::locale::classic());
        float pace = 1.0f;
        const auto emotion = emotion_field.substr(8);
        if ((number >> pace) && number.peek() == std::char_traits<char>::eof() &&
            std::isfinite(pace) && pace >= minimum_pace && pace <= maximum_pace && is_emotion(emotion)) {
            segment.pace = pace;
            segment.emotion = emotion;
        }
    }
    segment.text = trim(value.substr(end + 1));
    return segment;
}

std::size_t find_sentence_end(const std::string & value) {
    std::size_t start = 0;
    if (!value.empty() && value.front() == '[') {
        const auto closing = value.find(']');
        if (closing == std::string::npos) return std::string::npos;
        start = closing + 1;
    }
    for (auto index = start; index < value.size(); ++index) {
        const char current = value[index];
        if (current == '\n') return index + 1;
        const bool punctuation = current == '.' || current == '?' || current == '!';
        if (punctuation && index + 1 < value.size() && is_space(value[index + 1])) return index + 1;
    }
    return std::string::npos;
}

std::size_t find_chunk_end(const std::string & value, std::size_t limit) {
    auto end = utf8_prefix(value, limit);
    const auto space = value.find_last_of(" \t\n", end);
    if (space != std::string::npos && space >= end / 2) end = space + 1;
    return end;
}

std::size_t find_clause_end(const std::string & value, std::size_t limit) {
    const auto end = std::min(value.size(), limit);
    std::size_t boundary = std::string::npos;
    for (std::size_t index = 0; index + 1 < end; ++index) {
        const auto current = value[index];
        if ((current == ',' || current == ';' || current == ':') && is_space(value[index + 1])) {
            boundary = index + 1;
        }
    }
    return boundary;
}

struct ReplyEvent {
    std::string text;
    std::vector<float> samples;
    int sample_rate = 0;
    std::size_t text_end = 0;
    bool speech_boundary = false;
    bool segment_finished = false;
};

struct SpeechJob {
    SpeechSegment segment;
    std::size_t text_end;
};

// One completed speech job may wait ahead of active synthesis. Generation
// yields at token callbacks while TTS computes, and resumes during PCM delivery.
// Text notifications remain independent of the twenty-block PCM queue.
class ReplyFlow {
    class AudioDeliveryScope {
    public:
        explicit AudioDeliveryScope(ReplyFlow & flow) : flow_(flow) { flow_.set_audio_delivery(true); }
        ~AudioDeliveryScope() { flow_.set_audio_delivery(false); }
    private:
        ReplyFlow & flow_;
    };

public:
    explicit ReplyFlow(Cancellation & stop) : stop_(stop) {}

    bool publish(const SpeechSegment & segment) {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!wait_generation_turn(lock)) return false;
        text_.push_back(segment.text);
        published_chars_ += (published_chars_ ? 1 : 0) + segment.text.size();
        speech_.push_back({segment, published_chars_});
        changed_.notify_all();
        return wait_generation_turn(lock);
    }

    bool wait_generation_turn() {
        std::unique_lock<std::mutex> lock(mutex_);
        return wait_generation_turn(lock);
    }

    bool take_speech(SpeechJob & segment) {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_.cancelled() && speech_.empty() && !generated_) {
            changed_.wait_for(lock, cancellation_poll_interval);
        }
        if (stop_.cancelled() || speech_.empty()) return false;
        segment = std::move(speech_.front());
        speech_.pop_front();
        synthesizing_ = true;
        changed_.notify_all();
        return true;
    }

    bool publish_audio(const float * samples, std::size_t count, int rate) {
        if (count && (!samples || rate < minimum_output_sample_rate || rate > maximum_output_sample_rate)) {
            throw std::invalid_argument("Invalid synthesized PCM");
        }
        if (!count) return !stop_.cancelled();
        // The engine is not computing while its synchronous PCM callback is
        // copying or waiting for playback space. Use that time for next text.
        AudioDeliveryScope delivery(*this);
        const auto block_size = static_cast<std::size_t>(rate) * audio_block_milliseconds / milliseconds_per_second;
        for (std::size_t offset = 0; offset < count;) {
            const auto accepted = std::min(block_size, count - offset);
            std::unique_lock<std::mutex> lock(mutex_);
            while (!stop_.cancelled() && audio_.size() == maximum_queued_audio_blocks) {
                changed_.wait_for(lock, cancellation_poll_interval);
            }
            if (stop_.cancelled()) return false;
            audio_.push_back({{}, std::vector<float>(samples + offset, samples + offset + accepted), rate});
            offset += accepted;
            changed_.notify_all();
        }
        return !stop_.cancelled();
    }

    bool publish_boundary(std::size_t text_end, bool finished) {
        if (!wait_boundary_capacity()) return false;
        std::lock_guard<std::mutex> lock(mutex_);
        if (stop_.cancelled()) return false;
        audio_.push_back({{}, {}, 0, text_end, true, finished});
        changed_.notify_all();
        return true;
    }

    void finish_segment() {
        std::lock_guard<std::mutex> lock(mutex_);
        synthesizing_ = false;
        changed_.notify_all();
    }

    bool take_event(ReplyEvent & event) {
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_.cancelled() && text_.empty() && audio_.empty() && !synthesized_) {
            changed_.wait_for(lock, cancellation_poll_interval);
        }
        if (error_) std::rethrow_exception(error_);
        if (stop_.cancelled()) return false;
        if (!text_.empty()) {
            event = {std::move(text_.front()), {}, 0};
            text_.pop_front();
            return true;
        }
        if (audio_.empty()) return false;
        event = std::move(audio_.front());
        audio_.pop_front();
        changed_.notify_all();
        return true;
    }

    void finish_generation() {
        std::lock_guard<std::mutex> lock(mutex_);
        generated_ = true;
        changed_.notify_all();
    }

    void finish_synthesis() {
        std::lock_guard<std::mutex> lock(mutex_);
        synthesized_ = true;
        changed_.notify_all();
    }

    void fail(std::exception_ptr error) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!error_) error_ = error;
        stop_.cancel();
        changed_.notify_all();
    }

    void retry_synthesis() {
        std::lock_guard<std::mutex> lock(mutex_);
        ++synthesis_retries_;
    }

    void fail_synthesis(std::string error) {
        std::lock_guard<std::mutex> lock(mutex_);
        speech_error_ = std::move(error);
        synthesis_failed_ = true;
        speech_.clear();
        synthesizing_ = false;
        generated_ = synthesized_ = true;
        changed_.notify_all();
    }

    void copy_speech_result(TurnResult & result, const Cancellation & cancellation) {
        std::lock_guard<std::mutex> lock(mutex_);
        result.synthesis_retries = synthesis_retries_;
        if (!cancellation.cancelled() && synthesis_failed_) {
            result.speech_failed = true;
            result.speech_error = speech_error_;
        }
    }

    void rethrow_failure() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (error_) std::rethrow_exception(error_);
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stop_.cancel();
        speech_.clear();
        text_.clear();
        audio_.clear();
        changed_.notify_all();
    }

private:
    Cancellation & stop_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<SpeechJob> speech_;
    std::deque<std::string> text_;
    std::deque<ReplyEvent> audio_;
    std::exception_ptr error_;
    bool generated_ = false;
    bool synthesized_ = false;
    bool synthesizing_ = false;
    bool delivering_audio_ = false;
    std::size_t published_chars_ = 0;
    bool synthesis_failed_ = false;
    std::string speech_error_;
    int synthesis_retries_ = 0;

    bool wait_generation_turn(std::unique_lock<std::mutex> & lock) {
        while (!stop_.cancelled() && !synthesis_failed_ &&
               (speech_.size() >= maximum_queued_speech_jobs || (synthesizing_ && !delivering_audio_))) {
            changed_.wait_for(lock, cancellation_poll_interval);
        }
        return !stop_.cancelled() && !synthesis_failed_;
    }

    void set_audio_delivery(bool delivering) {
        std::lock_guard<std::mutex> lock(mutex_);
        delivering_audio_ = delivering;
        changed_.notify_all();
    }

    bool wait_boundary_capacity() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (audio_.size() < maximum_queued_audio_blocks) return !stop_.cancelled();
        }
        AudioDeliveryScope delivery(*this);
        std::unique_lock<std::mutex> lock(mutex_);
        while (!stop_.cancelled() && audio_.size() == maximum_queued_audio_blocks) {
            changed_.wait_for(lock, cancellation_poll_interval);
        }
        return !stop_.cancelled();
    }
};

class SegmentStream {
public:
    using Emit = std::function<bool(const SpeechSegment &)>;
    SegmentStream(const PipelineConfig & config, Emit emit) : config_(config), emit_(std::move(emit)) {}

    bool append(const std::string & value) {
        // The caller caps total generated bytes before append.
        pending_ += value;
        return drain(false);
    }

    bool finish() {
        // Token pieces may split a code point precisely at the output byte limit.
        trim_incomplete_utf8(pending_);
        return drain(true);
    }

private:
    const PipelineConfig & config_;
    Emit emit_;
    std::string pending_;

    bool emit_prefix(std::size_t end) {
        auto segment = parse_segment(pending_.substr(0, end), config_.voice_controls);
        pending_.erase(0, end);
        pending_ = trim(std::move(pending_));
        return segment.text.empty() || emit_(segment);
    }

    bool drain(bool final) {
        while (!pending_.empty()) {
            auto end = find_sentence_end(pending_);
            const auto hard_limit = config_.max_segment_chars;
            if (end == std::string::npos || end > hard_limit) {
                const auto target = std::min(preferred_segment_chars, hard_limit);
                const auto clause = find_clause_end(pending_, hard_limit);
                if (pending_.size() >= target && clause != std::string::npos) {
                    end = clause;
                } else if (pending_.size() > hard_limit) {
                    end = find_chunk_end(pending_, hard_limit);
                } else if (final) {
                    end = pending_.size();
                } else {
                    return true;
                }
            }
            if (!emit_prefix(end)) return false;
        }
        return true;
    }
};

constexpr std::size_t minimum_example_retry_input_chars = 256;

std::string previous_prompt_example(const std::vector<Message> & messages) {
    if (messages.size() < 4 || messages.front().role != "system" || messages.back().role != "user" ||
        messages.back().content.size() < minimum_example_retry_input_chars) return {};
    const auto & previous = messages[messages.size() - 2];
    if (previous.role != "assistant" || previous.content.empty() ||
        messages.front().content.find(previous.content) == std::string::npos) return {};
    return previous.content;
}

std::vector<Message> remove_prompt_example(const std::vector<Message> & messages, const std::string & example) {
    auto retry = messages;
    auto & system = retry.front().content;
    auto position = system.find(example);
    while (position != std::string::npos) {
        system.erase(position, example.size());
        position = system.find(example, position);
    }
    return retry;
}

void generate_reply_attempt(LanguageModel & model, const std::vector<Message> & messages,
                    const PipelineConfig & config, Cancellation & stop,
                    ReplyFlow & flow, bool & limited, bool protect_capabilities,
                    const std::string & previous_example, bool & echoed_example, bool allow_actions) {
    std::size_t published_chars = 0;
    bool capability_repaired = false;
    SegmentStream stream(config, [&](const SpeechSegment & incoming) {
        if (capability_repaired) return false;
        if (!published_chars && !previous_example.empty() && incoming.text == previous_example) {
            echoed_example = true;
            return false;
        }
        auto segment = incoming;
        if (protect_capabilities && config.assistant_interruption && detail::denies_active_interjection(segment.text)) {
            segment.text = detail::active_interjection_acknowledgement;
            capability_repaired = true;
        }
        const auto separator = published_chars ? std::size_t{1} : std::size_t{0};
        const auto remaining = config.max_output_chars - published_chars;
        if (remaining <= separator) { limited = true; return false; }
        const auto accepted = utf8_prefix(segment.text, remaining - separator);
        if (accepted < segment.text.size()) { limited = true; segment.text.resize(accepted); }
        if (segment.text.empty()) return false;
        published_chars += separator + segment.text.size();
        return flow.publish(segment) && !capability_repaired;
    });
    std::size_t generated_chars = 0;
    const TokenCallback tokens = [&](const std::string & token) {
        if (!flow.wait_generation_turn() || limited || echoed_example) return false;
        const auto accepted = utf8_prefix(token, config.max_output_chars - generated_chars);
        generated_chars += accepted;
        limited = accepted < token.size() || generated_chars == config.max_output_chars;
        return stream.append(token.substr(0, accepted)) && !limited && flow.wait_generation_turn();
    };
    if (!stop.cancelled()) {
        if (allow_actions) model.generate_turn(messages, tokens, stop);
        else model.generate(messages, tokens, stop);
    }
    if (!stop.cancelled() && !echoed_example) stream.finish();
}

void generate_reply(LanguageModel & model, const std::vector<Message> & messages,
                    const PipelineConfig & config, Cancellation & stop,
                    ReplyFlow & flow, bool & limited, bool protect_capabilities) {
    const auto example = protect_capabilities ? previous_prompt_example(messages) : std::string{};
    bool echoed_example = false;
    generate_reply_attempt(model, messages, config, stop, flow, limited, protect_capabilities,
                           example, echoed_example, protect_capabilities);
    if (echoed_example && !stop.cancelled()) {
        const auto retry = remove_prompt_example(messages, example);
        echoed_example = false;
        limited = false;
        generate_reply_attempt(model, retry, config, stop, flow, limited, protect_capabilities,
                               {}, echoed_example, false);
    }
    flow.finish_generation();
}

struct SynthesisAttempt {
    bool delivered_pcm = false;
    bool failed = false;
    std::string error;
};

std::string synthesis_error(std::exception_ptr error) {
    constexpr auto unknown_error = "Unknown speech synthesis failure";
    try { std::rethrow_exception(error); }
    catch (const std::exception & failure) { return *failure.what() ? failure.what() : unknown_error; }
    catch (...) { return unknown_error; }
}

SynthesisAttempt run_synthesis_attempt(Synthesizer & synthesizer, const SpeechSegment & segment,
                                     ReplyFlow & flow, Cancellation & stop) {
    SynthesisAttempt attempt;
    std::exception_ptr callback_error;
    const AudioCallback audio = [&](const float * samples, std::size_t count, int rate) {
        try {
            if (stop.cancelled()) return false;
            attempt.delivered_pcm = attempt.delivered_pcm || count != 0;
            return flow.publish_audio(samples, count, rate);
        } catch (...) { callback_error = std::current_exception(); throw; }
    };
    try {
        synthesizer.synthesize(segment, audio, stop);
        if (!attempt.delivered_pcm && !stop.cancelled()) {
            attempt.failed = true;
            attempt.error = "Speech synthesis returned no audio";
        }
    }
    catch (...) {
        if (callback_error) std::rethrow_exception(callback_error);
        if (!stop.cancelled()) {
            attempt.failed = true;
            attempt.error = synthesis_error(std::current_exception());
        }
    }
    return attempt;
}

bool synthesize_segment(Synthesizer & synthesizer, SpeechSegment segment, ReplyFlow & flow,
                        Cancellation & stop, Cancellation & generation_stop, int maximum_retries) {
    segment.text = detail::speech_text(segment.text);
    if (segment.text.empty()) return true;
    for (int retry = 0; !stop.cancelled(); ++retry) {
        const auto attempt = run_synthesis_attempt(synthesizer, segment, flow, stop);
        if (!attempt.failed) return !stop.cancelled();
        if (attempt.delivered_pcm || retry >= maximum_retries) {
            flow.fail_synthesis(attempt.error);
            generation_stop.cancel();
            return false;
        }
        flow.retry_synthesis();
    }
    return false;
}

void synthesize_reply(Synthesizer & synthesizer, ReplyFlow & flow, Cancellation & stop,
                      Cancellation & generation_stop, int maximum_retries) {
    SpeechJob job;
    while (flow.take_speech(job)) {
        if (!flow.publish_boundary(job.text_end, false)) break;
        if (!synthesize_segment(synthesizer, job.segment, flow, stop, generation_stop, maximum_retries)) break;
        flow.finish_segment();
        if (!flow.publish_boundary(job.text_end, true)) break;
    }
    flow.finish_synthesis();
}

void dispatch_reply(ReplyFlow & flow, Cancellation & cancellation, TurnResult & result,
                    const TurnCallbacks & callbacks) {
    ReplyEvent event;
    while (flow.take_event(event)) {
        if (cancellation.cancelled()) break;
        if (!event.text.empty()) {
            if (!result.reply.empty()) result.reply += ' ';
            result.reply += event.text;
            if (callbacks.on_text) callbacks.on_text(event.text);
        } else if (event.speech_boundary) {
            if (callbacks.on_speech_boundary) callbacks.on_speech_boundary(event.text_end, event.segment_finished);
        } else if (callbacks.on_audio && !callbacks.on_audio(event.samples.data(), event.samples.size(), event.sample_rate)) {
            cancellation.cancel();
        }
    }
}

bool stream_reply(LanguageModel & model, Synthesizer & synthesizer, SynthesisExecutor & executor,
                  const std::vector<Message> & messages, const PipelineConfig & config,
                  Cancellation & cancellation, TurnResult & result, const TurnCallbacks & callbacks,
                  bool protect_capabilities) {
    Cancellation stop(&cancellation);
    Cancellation generation_stop(&stop);
    ReplyFlow flow(stop);
    bool limited = false;
    std::thread producer;
    std::future<void> speaker;
    try {
        producer = std::thread([&] {
            try { generate_reply(model, messages, config, generation_stop, flow, limited, protect_capabilities); }
            catch (...) { if (!generation_stop.cancelled()) flow.fail(std::current_exception()); }
        });
        speaker = executor.submit([&] {
            try { synthesize_reply(synthesizer, flow, stop, generation_stop, config.synthesis_retries); }
            catch (...) { flow.fail(std::current_exception()); }
        });
        dispatch_reply(flow, cancellation, result, callbacks);
    } catch (...) {
        flow.stop();
        if (producer.joinable()) producer.join();
        if (speaker.valid()) speaker.get();
        throw;
    }
    flow.stop();
    producer.join();
    speaker.get();
    flow.rethrow_failure();
    flow.copy_speech_result(result, cancellation);
    return limited;
}

std::size_t count_chars(const std::vector<Message> & messages) {
    std::size_t count = detail::speech_outcome_context(messages).size();
    for (const auto & message : messages) count += message.content.size();
    return count;
}

class InterjectionReply final : public LanguageModel {
public:
    explicit InterjectionReply(const std::string & text) : text_(text) {}
    void generate(const std::vector<Message> &, const TokenCallback & emit, Cancellation & stop) override {
        if (!stop.cancelled()) emit(text_);
    }
private:
    const std::string & text_;
};

} // namespace

Pipeline::Pipeline(Recognizer & recognizer, LanguageModel & language_model,
                   Synthesizer & synthesizer, PipelineConfig config)
    : recognizer_(recognizer), language_model_(language_model), synthesizer_(synthesizer),
      config_(std::move(config)), system_prompt_(effective_system_prompt(config_)) {
    if (config_.system_prompt.empty()) throw std::invalid_argument("Conversation style prompt must not be empty");
    validate_config();
    clear_history();
    synthesis_executor_ = std::make_unique<SynthesisExecutor>(synthesizer_);
}

Pipeline::~Pipeline() = default;

void Pipeline::validate_config() const {
    constexpr int maximum_synthesis_retries = 3;
    if (config_.system_prompt.empty() || config_.max_history_messages < 3 ||
        config_.max_input_chars == 0 || config_.max_output_chars == 0 ||
        config_.max_segment_chars < minimum_segment_chars ||
        !std::isfinite(config_.max_utterance_seconds) || config_.max_utterance_seconds <= 0 ||
        config_.synthesis_retries < 0 || config_.synthesis_retries > maximum_synthesis_retries) {
        throw std::invalid_argument("Invalid conversation limits or empty system prompt");
    }
    const auto budget = config_.max_history_chars;
    if (system_prompt_.size() > budget ||
        config_.max_input_chars > budget - system_prompt_.size() ||
        config_.max_output_chars > budget - system_prompt_.size() - config_.max_input_chars) {
        throw std::invalid_argument("History budget must fit the system prompt and one maximum turn");
    }
}

void Pipeline::clear_history() {
    history_ = {{"system", system_prompt_}};
    previous_response_interrupted_ = false;
    latest_reply_id_ = 0;
}

void Pipeline::record_speech_outcome(const TurnResult & result, SpeechOutcome outcome) {
    if (!result.reply_id || result.reply_id != latest_reply_id_ || history_.empty()) return;
    auto & message = history_.back();
    if (message.role != "assistant" || message.content != result.reply || message.speech_outcome) return;
    outcome.spoken_chars = detail::speech_text_boundary(message.content, outcome.spoken_chars);
    outcome.speaking_chars = std::max(outcome.spoken_chars,
        detail::speech_text_boundary(message.content, outcome.speaking_chars));
    if (outcome.status == SpeechStatus::not_played) outcome.spoken_chars = outcome.speaking_chars = 0;
    message.speech_outcome = outcome;
}

bool Pipeline::refine_speech_outcome(const TurnResult & result, std::size_t confirmed_chars) {
    if (!result.reply_id || result.reply_id != latest_reply_id_) return false;
    const auto found = std::find_if(history_.rbegin(), history_.rend(),
        [](const Message & message) { return message.role == "assistant"; });
    if (found == history_.rend() || found->content != result.reply || !found->speech_outcome) return false;
    auto & outcome = *found->speech_outcome;
    if (outcome.status != SpeechStatus::interrupted && outcome.status != SpeechStatus::failed) return false;
    if (confirmed_chars <= outcome.spoken_chars || confirmed_chars > outcome.speaking_chars ||
        confirmed_chars > found->content.size() ||
        detail::speech_text_boundary(found->content, confirmed_chars) != confirmed_chars) return false;
    outcome.spoken_chars = confirmed_chars;
    return true;
}

void Pipeline::interrupt_reply(TurnResult & result) {
    result.cancelled = true;
    result.interrupted = true;
    result.speech_failed = false;
    result.speech_error.clear();
    if (history_.size() < 3) return;
    const auto user = history_.size() - 2;
    if (history_[user].role != "user" || history_[user].content != result.transcript ||
        history_.back().role != "assistant" || history_.back().content != result.reply) return;
    previous_response_interrupted_ = true;
}

std::vector<Message> Pipeline::prepare_messages(const std::string & input) const {
    auto messages = history_;
    const auto reserved_chars = input.size() + config_.max_output_chars;
    const auto system_budget = config_.max_history_chars - reserved_chars;
    if (previous_response_interrupted_ && !messages.back().speech_outcome &&
        system_prompt_.size() + std::char_traits<char>::length(interruption_context) <= system_budget) {
        messages.front().content += interruption_context;
    }
    trim_history(messages, reserved_chars, 2);
    messages.front().content += detail::speech_outcome_context(messages);
    messages.push_back({"user", input});
    return messages;
}

void Pipeline::trim_history(std::vector<Message> & messages, std::size_t reserve_chars,
                            std::size_t reserve_messages) const {
    while (messages.size() > 1 &&
           (messages.size() + reserve_messages > config_.max_history_messages ||
            count_chars(messages) > config_.max_history_chars - reserve_chars)) {
        const auto count = messages.size() > 2 && messages[1].role == "user" && messages[2].role == "assistant" ? 2 : 1;
        messages.erase(messages.begin() + 1, messages.begin() + 1 + count);
    }
}

TurnResult Pipeline::run_audio(const Audio & audio, Cancellation & cancellation,
                               const TurnCallbacks & callbacks) {
    if (cancellation.cancelled()) return {{}, {}, true, false};
    if (audio.sample_rate != input_sample_rate) {
        throw std::invalid_argument("Conversation input must be mono PCM at 16000 Hz");
    }
    const bool exceeds_limit = config_.max_utterance_samples
        ? audio.samples.size() > config_.max_utterance_samples
        : static_cast<double>(audio.samples.size()) > static_cast<double>(config_.max_utterance_seconds) * input_sample_rate;
    if (exceeds_limit) {
        throw std::invalid_argument("Audio exceeds the configured utterance limit");
    }
    if (audio.samples.empty()) return {};
    if (std::any_of(audio.samples.begin(), audio.samples.end(), [](float value) { return !std::isfinite(value); })) {
        throw std::invalid_argument("Audio contains non-finite samples");
    }
    const auto transcript = recognizer_.transcribe(audio, cancellation);
    return run_text(remove_unknown_asr_tokens(transcript), cancellation, callbacks);
}

TurnResult Pipeline::run_text(const std::string & input, Cancellation & cancellation,
                              const TurnCallbacks & callbacks) {
    return run_reply(input, language_model_, cancellation, callbacks, true);
}

TurnResult Pipeline::observe_text(const std::string & input, Cancellation & cancellation,
                                  const TurnCallbacks & callbacks) {
    TurnResult result;
    result.cancelled = cancellation.cancelled();
    if (result.cancelled) return result;
    result.transcript = trim(input);
    if (result.transcript.size() > config_.max_input_chars) {
        throw std::invalid_argument("Transcript exceeds the configured input limit");
    }
    if (result.transcript.empty()) return result;
    if (callbacks.on_transcript) callbacks.on_transcript(result.transcript);
    auto messages = prepare_messages(result.transcript);
    messages.front().content = system_prompt_;
    history_ = std::move(messages);
    return result;
}

TurnResult Pipeline::run_interjection(const std::string & input, const std::string & text,
                                      Cancellation & cancellation, const TurnCallbacks & callbacks) {
    if (trim(text).empty() || text.size() > config_.max_output_chars) {
        throw std::invalid_argument("An interjection must contain text within the reply budget");
    }
    InterjectionReply reply(text);
    return run_reply(input, reply, cancellation, callbacks, false);
}

TurnResult Pipeline::run_reply(const std::string & input, LanguageModel & model, Cancellation & cancellation,
                               const TurnCallbacks & callbacks, bool protect_capabilities) {
    TurnResult result;
    result.cancelled = cancellation.cancelled();
    if (result.cancelled) return result;
    result.transcript = trim(input);
    if (result.transcript.size() > config_.max_input_chars) {
        throw std::invalid_argument("Transcript exceeds the configured input limit");
    }
    if (result.transcript.empty()) return result;
    if (callbacks.on_transcript) callbacks.on_transcript(result.transcript);
    auto messages = prepare_messages(result.transcript);
    const auto generation_limited = stream_reply(model, synthesizer_, *synthesis_executor_, messages,
        config_, cancellation, result, callbacks, protect_capabilities);
    result.output_limited = result.output_limited || generation_limited;
    result.cancelled = cancellation.cancelled();
    result.interrupted = cancellation.interrupted();
    messages.front().content = system_prompt_;
    if (result.interrupted) {
        messages.push_back({"assistant", result.reply});
        history_ = std::move(messages);
        previous_response_interrupted_ = true;
        latest_reply_id_ = result.reply_id = ++next_reply_id_;
    }
    if (!result.cancelled && (!result.reply.empty() || result.speech_failed)) {
        messages.push_back({"assistant", result.reply});
        history_ = std::move(messages);
        previous_response_interrupted_ = result.speech_failed;
        latest_reply_id_ = result.reply_id = ++next_reply_id_;
    }
    return result;
}

} // namespace qvac::conversation
