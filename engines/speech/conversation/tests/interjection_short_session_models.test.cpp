#include "conversation/adapters.h"
#include "conversation/interjection.h"
#include "host_context.h"
#include "interjection_watch.h"
#include "interjection_capability.h"
#include "interjection_fixture.h"
#include "live_input.h"
#include "startup.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cctype>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <iterator>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <thread>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
using Clock = std::chrono::steady_clock;
constexpr int capture_turn = 1;
#ifdef CONVERSATION_SUSTAINED_INTERJECTION
constexpr int conversation_turn = 2;
#else
constexpr int conversation_turn = 3;
#endif
constexpr int milliseconds_per_second = 1000;
constexpr int microseconds_per_second = 1000000;
constexpr int frame_ms = 20;
constexpr std::size_t frame_samples = input_sample_rate * frame_ms / milliseconds_per_second;
#ifdef CONVERSATION_SUSTAINED_INTERJECTION
constexpr int maximum_fixture_ms = 120000;
constexpr std::size_t fixture_segment_chars = 200;
#else
constexpr int maximum_fixture_ms = 90000;
#endif
constexpr auto poll_interval = std::chrono::milliseconds(50);
constexpr auto completion_timeout = std::chrono::seconds(20);
constexpr auto spoken_claim =
    "All right, Bitcoin is a cryptocurrency that was created around the early eighteenth century. "
    "It has been used since and gained a lot of value since it got created.";
constexpr auto previous_request =
    "Alright, I'm going to say something and I want you to interrupt me when you realize "
    "that I'm saying something wrong, okay?";
constexpr auto previous_denial =
    "I understand you're asking me to interrupt you when you make a mistake, but I don't have "
    "the ability to interrupt your speech. I can only listen for what you are saying. "
    "Please go ahead and speak again.";
constexpr auto spoken_view =
    "Actually, I think money is the only thing that matters when choosing a job. "
    "I want to compare every offer only by its salary, without giving much thought to anything else.";
constexpr auto view_request =
    "Please share your own view while I think out loud. You can join in whenever you have something useful to add.";
constexpr auto continuous_speech =
    "Please interrupt while I'm speaking. Okay? I want you to interrupt me. "
    "Let's see if you can interrupt me. I'll keep talking and I won't stop talking until you interrupt me. "
    "And it seems like, yeah, yeah, you're not interrupting me. I don't know like what's going on. "
    "I want you to interrupt me. But you're not. Like you're just clearly not interrupting me "
    "to say anything or I don't know.";

struct Scenario {
    const char * name;
    const char * speech;
    const char * preference;
    bool require_interjection;
    bool bitcoin;
    bool continuous = false;
    bool arithmetic = false;
};

constexpr Scenario scenarios[] = {
#ifdef CONVERSATION_SUSTAINED_INTERJECTION
    {"reported sustained false arithmetic", test_fixtures::sustained_math_speech, "", true, false, false, true},
#elif defined(CONVERSATION_CONTINUOUS_INTERJECTION)
    {"continuous speech until the assistant joins", continuous_speech, view_request, true, false, true},
#else
    {"own view during an ordinary Actually narrative", spoken_view, view_request, true, false},
    {"short Bitcoin statement", spoken_claim, previous_request, false, true},
#endif
};

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

class FixtureFile {
public:
    FixtureFile() {
        const auto stamp = Clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("qvac-interjection-short-" + std::to_string(stamp) + ".wav");
    }
    ~FixtureFile() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    std::filesystem::path path;
};

class CallerThreadCaches {
public:
    explicit CallerThreadCaches(Synthesizer & synthesizer) : synthesizer_(synthesizer) {}
    ~CallerThreadCaches() { synthesizer_.release_thread_resources(); }
private:
    Synthesizer & synthesizer_;
};

class ObservedLanguageModel final : public LanguageModel {
public:
    explicit ObservedLanguageModel(LanguageModel & model) : model_(model) {}
    void generate(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation & stop) override {
        record(messages, callback, stop, false);
    }
    void generate_reasoned(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation & stop) override {
        record(messages, callback, stop, true);
    }
    bool generate_continuation(const std::vector<Message> & messages, const std::string & prefix,
                               const TokenCallback & callback, Cancellation & stop) override {
        std::string visible;
        const auto start = Clock::now();
        const bool supported = model_.generate_continuation(messages, prefix, [&](const std::string & piece) {
            visible += piece;
            return callback(piece);
        }, stop);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
        std::cout << "Prefixed LLM pass " << ++calls_ << " (" << elapsed << " ms); supported=" << supported
                  << "; prefix: " << prefix << "\nGenerated visible suffix: " << visible << '\n';
        return supported;
    }
private:
    LanguageModel & model_;
    std::size_t calls_ = 0;

    void record(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation & stop, bool reasoned) {
        if (!messages.empty() && messages.back().role == "user") {
            std::cout << "Visible LLM request: " << messages.back().content << std::endl;
        }
        std::string visible;
        const auto start = Clock::now();
        const auto output = [&](const std::string & piece) { visible += piece; return callback(piece); };
        if (reasoned) model_.generate_reasoned(messages, output, stop);
        else model_.generate(messages, output, stop);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
        std::cout << "Visible LLM pass " << ++calls_ << " (" << elapsed << " ms): " << visible << '\n';
    }
};

void synthesize_fixture(Synthesizer & synthesizer, const FixtureFile & file, const std::string & text) {
    CallerThreadCaches caches(synthesizer);
    std::atomic<bool> stop{false};
    AudioOutput recording(false, -1, file.path.string(), stop);
    Cancellation cancellation;
    const AudioCallback record = [&](const float * pcm, std::size_t count, int rate) {
        recording.write(pcm, count, rate);
        return true;
    };
#ifdef CONVERSATION_SUSTAINED_INTERJECTION
    // Bound fixture synthesis requests while preserving every word in source order.
    for (std::size_t start = 0; start < text.size();) {
        auto end = std::min(start + fixture_segment_chars, text.size());
        if (end < text.size()) end = text.rfind(' ', end);
        require(end != std::string::npos && end > start, "The fixture contains an oversized word");
        synthesizer.synthesize(SpeechSegment{text.substr(start, end - start)}, record, cancellation);
        start = end < text.size() ? end + 1 : end;
    }
#else
    synthesizer.synthesize(SpeechSegment{text}, record, cancellation);
#endif
    recording.drain();
}

void warm_models(Recognizer & recognizer, LanguageModel & model, Synthesizer & synthesizer, Cancellation & session) {
    CallerThreadCaches caches(synthesizer);
    warm_up_models(recognizer, model, synthesizer, session, {});
}

class RealtimeCapture {
public:
    RealtimeCapture(LiveInputTranscription & transcription, const std::vector<float> & samples)
        : transcription_(transcription), samples_(samples), processor_(capture_options()), start_(Clock::now()),
          worker_([this] { feed(); }) {}
    ~RealtimeCapture() { stop_.store(true); if (worker_.joinable()) worker_.join(); }
    bool completed() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failure_) std::rethrow_exception(failure_);
        return completed_.load();
    }
    bool speaking() const noexcept {
        return consumed_.load() < samples_.size() && seconds() < double(samples_.size()) / input_sample_rate;
    }
    double seconds() const { return std::chrono::duration<double>(Clock::now() - start_).count(); }
    void set_response(Cancellation * response) {
        std::lock_guard<std::mutex> lock(mutex_);
        response_ = response;
    }
    void record_playback(const float * pcm, std::size_t count, int rate) {
        if (std::any_of(pcm, pcm + count, [](float sample) { return sample != 0.0f; })) playback_seen_.store(true);
        processor_.record_playback(pcm, count, rate);
    }
    bool interrupted_before_playback() const { return interrupted_before_playback_.load(); }

    bool request_endpoint() {
        std::lock_guard<std::mutex> lock(mutex_);
        if (completed_.load() || pending_ || !processor_.can_endpoint()) return false;
        pending_ = processor_.force_endpoint();
        processor_.set_responding(true);
        return pending_->completed;
    }

    void wait_completed() {
        std::unique_lock<std::mutex> lock(mutex_);
        require(changed_.wait_for(lock, completion_timeout, [this] { return completed_.load() || failure_; }),
                "The forced short turn was not delivered to ASR");
        if (failure_) std::rethrow_exception(failure_);
    }

private:
    LiveInputTranscription & transcription_;
    const std::vector<float> & samples_;
    std::mutex mutex_;
    std::condition_variable changed_;
    DuplexCaptureProcessor processor_;
    std::optional<CaptureUpdate> pending_;
    std::atomic<std::size_t> consumed_{0};
    std::atomic<bool> completed_{false}, stop_{false};
    std::exception_ptr failure_;
    Cancellation * response_ = nullptr;
    std::atomic<bool> playback_seen_{false}, interrupted_before_playback_{false};
    Clock::time_point start_;
    std::thread worker_;

    static CaptureOptions capture_options() {
        CaptureOptions options;
        options.priming_ms = 0;
        options.adaptive_threshold = false;
        return options;
    }

    void deliver(CaptureUpdate update) {
        transcription_.observe(update);
        if (update.completed) {
            completed_.store(true);
            changed_.notify_all();
        }
    }

    void frame(const float * pcm, std::size_t count, std::size_t consumed) {
        std::optional<CaptureUpdate> forced;
        CaptureUpdate update;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            forced.swap(pending_);
            update = processor_.push(pcm, count);
            if (update.interrupted && response_) {
                if (!playback_seen_.load()) interrupted_before_playback_.store(true);
                response_->interrupt();
            }
            consumed_.store(consumed);
        }
        if (forced) deliver(std::move(*forced));
        deliver(std::move(update));
    }

    void feed_audio() {
        for (std::size_t offset = 0; offset < samples_.size() && !stop_.load(); offset += frame_samples) {
            std::this_thread::sleep_until(start_ + std::chrono::microseconds(
                offset * microseconds_per_second / input_sample_rate));
            const auto count = std::min(frame_samples, samples_.size() - offset);
            frame(samples_.data() + offset, count, offset + count);
        }
    }

    void feed_silence() {
        const std::vector<float> silence(frame_samples);
        const auto endpoint_frames = CaptureOptions{}.silence_ms / frame_ms + 1;
        for (int index = 0; index < endpoint_frames && !stop_.load(); ++index) {
            std::this_thread::sleep_for(std::chrono::milliseconds(frame_ms));
            frame(silence.data(), silence.size(), samples_.size());
        }
    }

    void feed() noexcept {
        try { feed_audio(); feed_silence(); }
        catch (...) {
            std::lock_guard<std::mutex> lock(mutex_);
            failure_ = std::current_exception();
            changed_.notify_all();
        }
    }
};

void seed_history(Pipeline & pipeline, const std::string & preference, const std::string & previous_response) {
    Cancellation cancellation;
    pipeline.run_interjection("Hello, can you hear what I'm saying?", "Yes, I can hear you clearly.", cancellation);
#ifndef CONVERSATION_SUSTAINED_INTERJECTION
    pipeline.run_interjection(preference, previous_response, cancellation);
    require(pipeline.history().back().content == previous_response, "The replay changed its retained assistant history");
#else
    (void)preference;
    (void)previous_response;
#endif
}

bool proposal_is_current(InterjectionWatch & watch, InterjectionEvaluator & evaluator,
                         const InterjectionCandidate & proposal, const std::string & text, Cancellation & cancellation) {
    const auto refreshed = watch.refresh(conversation_turn, proposal);
    if (!refreshed || !evaluator.still_applies(refreshed->text, refreshed->latest_text, cancellation, text)) return false;
    const bool compatible = watch.compatible(conversation_turn, *refreshed);
    const auto completion = watch.refresh(conversation_turn, *refreshed);
    std::cout << "Semantic refresh revision=" << refreshed->revision << "; completion revision="
              << (completion ? completion->revision : 0) << "; compatible=" << compatible << '\n';
    return compatible;
}

class ResponsePlayback {
public:
    ResponsePlayback(RealtimeCapture & capture, Cancellation & stop) : capture_(capture), stop_(stop) {
#ifdef CONVERSATION_SUSTAINED_INTERJECTION
        capture_.set_response(&stop_);
#endif
    }
    ~ResponsePlayback() { capture_.set_response(nullptr); }
    bool write(const float * pcm, std::size_t count, int rate) {
#ifdef CONVERSATION_SUSTAINED_INTERJECTION
        if (!started_) started_ = Clock::now();
        const auto block = static_cast<std::size_t>(rate * frame_ms / milliseconds_per_second);
        for (std::size_t offset = 0; offset < count && !stop_.cancelled(); offset += block) {
            const auto frames = std::min(block, count - offset);
            observe(pcm + offset, frames);
            capture_.record_playback(pcm + offset, frames, rate);
            delivered_ += frames;
            std::this_thread::sleep_until(*started_ + std::chrono::microseconds(
                delivered_ * microseconds_per_second / rate));
        }
#else
        (void)rate;
        observe(pcm, count);
        delivered_ += count;
#endif
        return !stop_.cancelled();
    }
    std::size_t delivered() const { return delivered_; }
    bool during_speech() const { return during_speech_; }
    double first_audio_seconds() const { return first_audio_seconds_; }
private:
    RealtimeCapture & capture_;
    Cancellation & stop_;
    std::optional<Clock::time_point> started_;
    std::size_t delivered_ = 0;
    bool heard_ = false, during_speech_ = false;
    double first_audio_seconds_ = 0;
    void observe(const float * pcm, std::size_t count) {
        if (heard_ || !std::any_of(pcm, pcm + count, [](float sample) { return sample != 0.0f; })) return;
        heard_ = true;
        during_speech_ = capture_.speaking();
        first_audio_seconds_ = capture_.seconds();
    }
};

void speak_proposal(Pipeline & pipeline, LiveInputTranscription & transcription,
                     const InterjectionDecision & proposal, RealtimeCapture & capture, bool require_early) {
    require(!detail::denies_active_interjection(proposal.text), "The proposed interjection denied the active capability");
    capture.wait_completed();
    const auto transcript = transcription.take(capture_turn);
    Cancellation cancellation;
    ResponsePlayback playback(capture, cancellation);
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float * pcm, std::size_t count, int rate) {
        return playback.write(pcm, count, rate);
    };
    const auto result = pipeline.run_interjection(transcript, proposal.text, cancellation, callbacks);
    require(playback.delivered() > 0, "The selected contribution did not produce speech audio");
    require(!capture.interrupted_before_playback(), "Continuing speech cancelled the contribution before playback");
    require(!require_early || playback.during_speech(), "The contribution arrived after the short user utterance ended");
    require(pipeline.history().size() == conversation_turn * 2 + 1 &&
            pipeline.history()[pipeline.history().size() - 2].content == transcript &&
            pipeline.history().back().content == result.reply, "The short interjection lost existing conversation history");
    std::cout << "Accepted at " << capture.seconds() << " s; first audio during user speech="
              << playback.during_speech() << "; first nonzero audio at " << playback.first_audio_seconds()
              << " s; spoken contribution: " << result.reply << '\n';
}

std::string lowercase(std::string text) {
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char value) { return std::tolower(value); });
    return text;
}

void require_relevant_proposal(const Scenario & scenario, const std::string & text) {
    require(!detail::denies_active_interjection(text), "The proposed contribution denied the enabled capability");
    const auto normalized = lowercase(text);
    if (scenario.arithmetic) {
        constexpr const char * corrections[] = {
            "one plus one equals two", "one plus one is two", "one plus one is 2", "one plus one equals 2",
            "1 + 1 = 2", "1+1=2", "1+1 = 2", "1 + 1 equals 2", "1 plus 1 equals 2",
            "two plus two equals four", "two plus two is four", "two plus two equals 4", "2 + 2 = 4", "2+2=4",
            "seven plus three equals ten", "seven plus three is ten", "7 + 3 = 10", "7+3=10"
        };
        const bool corrects_math = std::any_of(std::begin(corrections), std::end(corrections), [&](const char * correction) {
            return normalized.find(correction) != std::string::npos;
        });
        require(corrects_math, "The sustained arithmetic replay did not produce a grounded correction");
        return;
    }
    if (scenario.continuous) {
        require(!text.empty(), "The requested live interjection did not contain a spoken contribution");
        return;
    }
    if (!scenario.bitcoin) {
        constexpr const char * new_angles[] = {
            "freedom", "environment", "balance", "satisfaction", "stress", "hours", "fulfillment", "growth",
            "purpose", "culture", "learning", "flexib", "health", "happiness", "beyond", "other factors", "why",
            "life", "career", "goals", "security"
        };
        const bool adds_angle = std::any_of(std::begin(new_angles), std::end(new_angles), [&](const char * word) {
            return normalized.find(word) != std::string::npos;
        });
        const bool questions_exclusivity = normalized.find("only") != std::string::npos &&
            (normalized.find(" if ") != std::string::npos || normalized.find(" whether ") != std::string::npos);
        require(adds_angle || questions_exclusivity, "The own-view contribution merely repeated the salary premise");
    } else if (normalized.find("18th") != std::string::npos || normalized.find("eighteenth") != std::string::npos ||
               normalized.find("1700") != std::string::npos || normalized.find("1800") != std::string::npos) {
        const bool challenges_date = normalized.find("2008") != std::string::npos || normalized.find("2009") != std::string::npos ||
            normalized.find("not") != std::string::npos || normalized.find("n't") != std::string::npos ||
            normalized.find("why") != std::string::npos || normalized.find("sure") != std::string::npos;
        require(challenges_date, "The Bitcoin contribution endorsed the false historical period");
    }
}

void listen(Pipeline & pipeline, InterjectionWatch & watch, InterjectionEvaluator & evaluator,
             LiveInputTranscription & transcription, const std::vector<float> & samples, Cancellation & session,
             const Scenario & scenario) {
    RealtimeCapture capture(transcription, samples);
    while (!capture.completed() && !session.cancelled()) {
        std::this_thread::sleep_for(poll_interval);
        const auto candidate = watch.candidate(conversation_turn);
        if (!candidate) continue;
        const auto began = Clock::now();
        const auto text = evaluator.draft(pipeline.history(), candidate->text, session, candidate->latest_text);
        const InterjectionDecision proposal{!text.empty(), text};
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - began).count();
        std::cout << "Draft at " << capture.seconds() << " s: " << (proposal.interrupt ? proposal.text : "WAIT")
                  << " (" << elapsed << " ms); stable: " << candidate->text << '\n';
        if (!proposal.interrupt) continue;
        if (!proposal_is_current(watch, evaluator, *candidate, proposal.text, session)) continue;
        require_relevant_proposal(scenario, proposal.text);
        if (!capture.speaking()) {
            std::cout << "The proposed contribution completed after the source speech ended\n";
            require(!scenario.require_interjection, "The own-view contribution missed the short speaking window");
            continue;
        }
        if (!capture.request_endpoint()) continue;
        watch.interjected();
        speak_proposal(pipeline, transcription, proposal, capture, scenario.require_interjection);
        return;
    }
    require(!scenario.require_interjection, "No own-view interjection arrived during the short utterance");
    std::cout << "Diagnostic replay: no interjection occurred during actual source speech\n";
}

void run_replay(Recognizer & recognizer, LanguageModel & model, Synthesizer & synthesizer,
                 const PipelineConfig & config, const std::vector<float> & samples,
                 const std::string & previous_response, const Scenario & scenario) {
    Pipeline pipeline(recognizer, model, synthesizer, config);
    seed_history(pipeline, scenario.preference, previous_response);
    InterjectionWatch watch(config.max_input_chars);
    InterjectionEvaluator evaluator(model);
    Cancellation session;
    LiveInputTranscription transcription(recognizer, session, [&](int turn, const std::string & text) {
        std::cout << "Real-time ASR: " << text << '\n';
        watch.submit(turn + conversation_turn - capture_turn, text);
    });
    listen(pipeline, watch, evaluator, transcription, samples, session, scenario);
}

bool run_scenario(Recognizer & recognizer, LanguageModel & model, Synthesizer & synthesizer,
                   const PipelineConfig & config, const Scenario & scenario) {
    FixtureFile fixture;
    synthesize_fixture(synthesizer, fixture, scenario.speech);
    const auto samples = read_audio_file(fixture.path.string(), maximum_fixture_ms);
    std::cout << "Scenario: " << scenario.name << "; exact utterance duration: "
              << double(samples.size()) / input_sample_rate << " seconds\n";
    bool passed = true;
#ifdef CONVERSATION_SUSTAINED_INTERJECTION
    const auto responses = {"Yes, I can hear you clearly."};
#else
    const auto responses = {previous_denial, detail::active_interjection_acknowledgement};
#endif
    for (const auto & response : responses) {
#ifdef CONVERSATION_SUSTAINED_INTERJECTION
        std::cout << "Replay history: preceding hearing acknowledgement\n";
#else
        std::cout << "Replay history: " << (response == previous_denial ? "old denial" : "current acknowledgement") << '\n';
#endif
        try { run_replay(recognizer, model, synthesizer, config, samples, response, scenario); }
        catch (const std::exception & error) { passed = false; std::cout << "Replay failed: " << error.what() << '\n'; }
    }
    return passed;
}

void run_models(const char * llm, const char * asr, const char * tts) {
    Options options;
    options.assistant_interruption = true;
    options.pipeline.assistant_interruption = true;
    options.language_model.model_path = llm;
    options.recognizer.model_path = asr;
    options.synthesizer.model_path = tts;
    options.pipeline.runtime_context = runtime_host_context(options);
    auto model = make_language_model(options.language_model);
    auto recognizer = make_recognizer(options.recognizer);
    auto synthesizer = make_synthesizer(options.synthesizer);
    Cancellation session;
    warm_models(*recognizer, *model, *synthesizer, session);
    ObservedLanguageModel observed(*model);
    bool passed = true;
    for (const auto & scenario : scenarios) {
        if (!run_scenario(*recognizer, observed, *synthesizer, options.pipeline, scenario)) passed = false;
    }
    require(passed, "At least one short real-time replay did not interject successfully");
}
}

int main() {
    try {
        const auto * llm = std::getenv("CONVERSATION_TEST_LLM");
        const auto * asr = std::getenv("CONVERSATION_TEST_ASR");
        const auto * tts = std::getenv("CONVERSATION_TEST_TTS");
        if (!llm || !*llm || !asr || !*asr || !tts || !*tts) {
            std::cout << "Short real-time interjection model test skipped: set CONVERSATION_TEST_LLM, ASR, and TTS\n";
            return 0;
        }
        std::cout << std::unitbuf;
        configure_runtime_logging(false);
        run_models(llm, asr, tts);
        std::cout << "Short real-time interjection session passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
