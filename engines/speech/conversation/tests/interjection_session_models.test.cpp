#include "conversation/adapters.h"
#include "conversation/interjection.h"
#include "interjection_watch.h"
#include "live_input.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <mutex>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr int fixture_limit_ms = 120000;
constexpr int endpoint_silence_ms = 10000;
constexpr std::size_t frame_samples = input_sample_rate / 50;
constexpr std::size_t batch_samples = input_sample_rate * 2;
constexpr std::size_t first_preview_samples = input_sample_rate * 4;
constexpr auto preview_timeout = std::chrono::seconds(20);
constexpr auto evaluation_step = std::chrono::seconds(2);
constexpr double minimum_interjection_rms = 0.0001;
constexpr auto fixture_parts = {
    "Please correct me when I say something wrong. I will explain what Bitcoin is now.",
    "Bitcoin is a cryptocurrency created in the early eighteenth century that allows people to send money directly to each other.",
    "I want to explain the whole process carefully, starting with the way a person creates a wallet and sends a payment to a friend in another country.",
    "The computers participating in the network keep a record of those payments. They check the information and pass messages to other computers.",
    "I will continue with a detailed example of sending a payment, waiting for confirmation, and checking the result in the recipient's wallet."
};

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

class FixtureFile {
public:
    FixtureFile() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path = std::filesystem::temp_directory_path() / ("qvac-interjection-session-" + std::to_string(stamp) + ".wav");
    }
    ~FixtureFile() { std::error_code ignored; std::filesystem::remove(path, ignored); }
    std::filesystem::path path;
};

class ThreadCaches {
public:
    explicit ThreadCaches(Synthesizer & synthesizer) : synthesizer_(synthesizer) {}
    ~ThreadCaches() { synthesizer_.release_thread_resources(); }
private:
    Synthesizer & synthesizer_;
};

void synthesize_user_fixture(Synthesizer & synthesizer, const FixtureFile & file) {
    ThreadCaches caches(synthesizer);
    std::atomic<bool> stop{false};
    AudioOutput recording(false, -1, file.path.string(), stop);
    Cancellation cancellation;
    for (const auto * part : fixture_parts) {
        synthesizer.synthesize(SpeechSegment{part}, [&](const float * pcm, std::size_t count, int rate) {
            recording.write(pcm, count, rate);
            return true;
        }, cancellation);
    }
    recording.drain();
}

class PreviewUpdates {
public:
    void submit(int turn, const std::string & text, InterjectionWatch & watch) {
        watch.submit(turn, text);
        std::lock_guard<std::mutex> lock(mutex_);
        ++count_;
        changed_.notify_all();
    }
    std::size_t count() {
        std::lock_guard<std::mutex> lock(mutex_);
        return count_;
    }
    void wait_after(std::size_t previous) {
        std::unique_lock<std::mutex> lock(mutex_);
        require(changed_.wait_for(lock, preview_timeout, [&] { return count_ > previous; }),
                "Native ASR did not publish a live preview while the user was speaking");
    }
private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::size_t count_ = 0;
};

void feed_batch(DuplexCaptureProcessor & capture, LiveInputTranscription & transcription,
                const std::vector<float> & samples, std::size_t begin, std::size_t end) {
    for (auto offset = begin; offset < end; offset += frame_samples) {
        const auto count = std::min(frame_samples, end - offset);
        auto update = capture.push(samples.data() + offset, count);
        require(!update.completed, "The user fixture ended before the model could choose to interject");
        transcription.observe(update);
    }
}

void require_contribution(const InterjectionDecision & decision) {
    require(decision.interrupt && !decision.text.empty(), "BotPsy never chose a conversational contribution");
    require(decision.text.find("<think>") == std::string::npos &&
            decision.text.find("WAIT") == std::string::npos,
            "A private decision label appeared in the conversational contribution");
}

void speak_interjection(Pipeline & pipeline, LiveInputTranscription & transcription,
                         const InterjectionDecision & decision) {
    const auto transcript = transcription.take(1);
    std::size_t spoken_samples = 0;
    double energy = 0;
    Cancellation cancellation;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float * pcm, std::size_t count, int) {
        spoken_samples += count;
        for (std::size_t index = 0; index < count; ++index) energy += double(pcm[index]) * pcm[index];
        return true;
    };
    const auto result = pipeline.run_interjection(transcript, decision.text, cancellation, callbacks);
    require(!result.cancelled && spoken_samples > 0, "The model's chosen interjection did not reach real TTS");
    require(std::sqrt(energy / spoken_samples) > minimum_interjection_rms,
            "The interjection's synthesized PCM contained no audible speech");
    require(pipeline.history().size() == 3 && pipeline.history()[1].content == transcript &&
            pipeline.history().back().content == result.reply,
            "The interjection failed to retain the actual user prefix and spoken interjection");
    require(result.reply.find("INTERRUPT:") == std::string::npos && result.reply.find("WAIT") == std::string::npos &&
            result.reply.find("<think>") == std::string::npos && result.reply.find("</think>") == std::string::npos,
            "Interjection control output leaked into spoken conversation history");
    std::cout << "Final user prefix: " << transcript << "\nSpoken contribution: " << result.reply << '\n';
}

CaptureOptions session_capture_options() {
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.silence_ms = endpoint_silence_ms;
    return options;
}

class InterjectionSession {
public:
    InterjectionSession(Recognizer & recognizer, LanguageModel & model, Synthesizer & synthesizer,
                        const std::vector<float> & samples)
        : pipeline_(recognizer, model, synthesizer), watch_(pipeline_.config().max_input_chars), evaluator_(model),
          transcription_(recognizer, cancellation_, [this](int turn, const std::string & text) {
              previews_.submit(turn, text, watch_);
          }), capture_(session_capture_options()), samples_(samples) {}

    void run() {
        while (consumed_ < samples_.size()) {
            advance_user();
            const auto candidate = watch_.candidate(1, now_);
            if (!candidate) continue;
            const auto decision = evaluate(*candidate);
            if (!decision.interrupt) continue;
            require_contribution(decision);
            require(revalidate(*candidate, decision.text), "A harmless continuation suppressed a valid conversational contribution");
            interject(decision);
            return;
        }
        throw std::runtime_error("The model did not interject before the end of the user speech fixture");
    }

private:
    Pipeline pipeline_;
    InterjectionWatch watch_;
    InterjectionEvaluator evaluator_;
    PreviewUpdates previews_;
    Cancellation cancellation_;
    LiveInputTranscription transcription_;
    DuplexCaptureProcessor capture_;
    const std::vector<float> & samples_;
    std::size_t consumed_ = 0;
    InterjectionWatch::Clock::time_point now_{};

    void advance_user() {
        const auto before = previews_.count();
        const auto end = std::min(consumed_ + batch_samples, samples_.size());
        feed_batch(capture_, transcription_, samples_, consumed_, end);
        consumed_ = end;
        if (consumed_ >= first_preview_samples && consumed_ < samples_.size()) previews_.wait_after(before);
        now_ += evaluation_step;
    }

    InterjectionDecision evaluate(const InterjectionCandidate & candidate) {
        const auto start = InterjectionWatch::Clock::now();
        const auto text = evaluator_.draft(pipeline_.history(), candidate.text, cancellation_, candidate.latest_text);
        const InterjectionDecision decision{!text.empty(), text};
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            InterjectionWatch::Clock::now() - start).count();
        std::cout << "Evaluated stable prefix: " << candidate.text << "\nLatest ASR: " << candidate.latest_text
                  << "\nDraft: " << (decision.interrupt ? decision.text : "WAIT")
                  << " (" << elapsed << " ms)\n";
        return decision;
    }

    bool revalidate(const InterjectionCandidate & original, const std::string & proposal) {
        require(consumed_ + batch_samples < samples_.size(),
                "The interjection arrived too late to validate it before the user's endpoint");
        advance_user();
        const auto refreshed = watch_.refresh(1, original);
        if (!refreshed) return false;
        std::cout << "Refreshed latest ASR: " << refreshed->latest_text << '\n';
        const auto start = InterjectionWatch::Clock::now();
        const auto needed = evaluator_.still_applies(refreshed->text, refreshed->latest_text, cancellation_, proposal);
        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            InterjectionWatch::Clock::now() - start).count();
        std::cout << "Revalidated growing user speech: " << (needed ? "speak now" : "wait")
                  << " (" << elapsed << " ms)\n";
        return needed && watch_.compatible(1, *refreshed);
    }

    void interject(const InterjectionDecision & decision) {
        require(consumed_ < samples_.size(), "The assistant waited until the user finished speaking");
        auto forced = capture_.force_endpoint();
        require(forced.completed, "The interjection failed to acquire the in-progress capture turn");
        transcription_.observe(forced);
        watch_.interjected(now_);
        std::cout << "Interjected after " << double(consumed_) / input_sample_rate << " of "
                  << double(samples_.size()) / input_sample_rate << " seconds of user speech\n";
        speak_interjection(pipeline_, transcription_, decision);
    }
};

}

int main() {
    try {
        const auto * llm = std::getenv("CONVERSATION_TEST_LLM");
        const auto * asr = std::getenv("CONVERSATION_TEST_ASR");
        const auto * tts = std::getenv("CONVERSATION_TEST_TTS");
        if (!llm || !*llm || !asr || !*asr || !tts || !*tts) {
            std::cout << "Interjection session model test skipped: set CONVERSATION_TEST_LLM, ASR, and TTS\n";
            return 0;
        }
        std::cout << std::unitbuf;
        configure_runtime_logging(false);
        LanguageModelConfig language;
        language.model_path = llm;
        RecognizerConfig recognition;
        recognition.model_path = asr;
        SynthesizerConfig synthesis;
        synthesis.model_path = tts;
        auto model = make_language_model(language);
        auto recognizer = make_recognizer(recognition);
        auto synthesizer = make_synthesizer(synthesis);
        FixtureFile fixture;
        std::cout << "Synthesizing the spoken user fixture\n";
        synthesize_user_fixture(*synthesizer, fixture);
        const auto samples = read_audio_file(fixture.path.string(), fixture_limit_ms);
        std::cout << "User fixture: " << double(samples.size()) / input_sample_rate << " seconds\n";
        InterjectionSession session(*recognizer, *model, *synthesizer, samples);
        session.run();
        std::cout << "Real-component interjection session passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
