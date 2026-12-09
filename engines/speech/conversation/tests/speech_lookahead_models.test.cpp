#include "conversation/adapters.h"

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

using namespace qvac::conversation;

namespace {
using Clock = std::chrono::steady_clock;
constexpr auto first_sentence = "This process ensures that all participants have access to an accurate record of every transaction made on the network.";
constexpr auto second_sentence = "Everyone can verify it.";
constexpr std::size_t expected_text_events = 2;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

std::int64_t milliseconds_since(Clock::time_point start) {
    return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
}

class UnusedRecognizer final : public Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("Scripted lookahead test uses text input");
    }
};

class ScriptedModel final : public LanguageModel {
    void generate(const std::vector<Message> &, const TokenCallback & emit, Cancellation &) override {
        if (!emit(std::string(first_sentence) + " ")) return;
        emit(second_sentence);
    }
};

struct Progress {
    Clock::time_point start = Clock::now();
    std::atomic<std::size_t> first_samples{0};
    std::atomic<std::size_t> played_samples{0};
    std::atomic<std::size_t> played_at_second_synthesis{0};
    std::atomic<std::int64_t> second_synthesis_ms{-1};
};

class ObservedSynthesizer final : public Synthesizer {
public:
    ObservedSynthesizer(std::unique_ptr<Synthesizer> engine, Progress & progress)
        : engine_(std::move(engine)), progress_(progress) {}

    void release_thread_resources() noexcept override { engine_->release_thread_resources(); }

    void synthesize(const SpeechSegment & segment, const AudioCallback & emit, Cancellation & cancellation) override {
        const bool first = ++calls_ == 1;
        if (!first) {
            progress_.played_at_second_synthesis.store(progress_.played_samples.load());
            progress_.second_synthesis_ms.store(milliseconds_since(progress_.start));
        }
        engine_->synthesize(segment, [&](const float * pcm, std::size_t count, int rate) {
            if (first) progress_.first_samples.fetch_add(count);
            return emit(pcm, count, rate);
        }, cancellation);
    }

private:
    std::unique_ptr<Synthesizer> engine_;
    Progress & progress_;
    int calls_ = 0;
};

void test_real_synthesis_lookahead(const std::string & model_path) {
    SynthesizerConfig config;
    config.model_path = model_path;
    Progress progress;
    ObservedSynthesizer synthesizer(make_synthesizer(config), progress);
    UnusedRecognizer recognizer;
    ScriptedModel model;
    Pipeline pipeline(recognizer, model, synthesizer);
    Cancellation cancellation;
    std::size_t text_events = 0;
    std::int64_t all_text_ms = -1;
    std::int64_t first_playback_end_ms = -1;
    const auto caller = std::this_thread::get_id();
    TurnCallbacks callbacks;
    callbacks.on_text = [&](const std::string &) {
        require(std::this_thread::get_id() == caller, "Lookahead text callback changed thread");
        if (++text_events == expected_text_events) all_text_ms = milliseconds_since(progress.start);
    };
    callbacks.on_audio = [&](const float *, std::size_t count, int rate) {
        require(std::this_thread::get_id() == caller, "Lookahead audio callback changed thread");
        std::this_thread::sleep_for(std::chrono::duration<double>(static_cast<double>(count) / rate));
        const auto played = progress.played_samples.fetch_add(count) + count;
        if (first_playback_end_ms < 0 && played >= progress.first_samples.load()) {
            first_playback_end_ms = milliseconds_since(progress.start);
        }
        return true;
    };
    progress.start = Clock::now();
    const auto result = pipeline.run_text("Read both sentences.", cancellation, callbacks);
    require(!result.cancelled && result.reply == std::string(first_sentence) + " " + second_sentence,
            "Real-model lookahead changed the scripted response");
    require(progress.first_samples.load() > 0 && progress.second_synthesis_ms.load() >= 0,
            "Real-model lookahead did not synthesize both sentences");
    require(progress.played_at_second_synthesis.load() < progress.first_samples.load(),
            "Second sentence TTS waited for first sentence playback to complete");
    require(text_events == expected_text_events && all_text_ms >= 0 && all_text_ms < first_playback_end_ms,
            "Generated text waited for first sentence playback to complete");
    require(progress.second_synthesis_ms.load() < first_playback_end_ms,
            "Second sentence synthesis did not overlap first sentence playback");
    std::cout << "Real Supertonic lookahead: all text at " << all_text_ms
              << " ms; second sentence synthesis at " << progress.second_synthesis_ms.load()
              << " ms; first sentence playback finished at " << first_playback_end_ms << " ms\n";
}
}

int main() {
    try {
        const char * path = std::getenv("CONVERSATION_TEST_SUPERTONIC");
        if (!path || !*path) {
            std::cout << "Real-model lookahead skipped: set CONVERSATION_TEST_SUPERTONIC\n";
            return 0;
        }
        configure_runtime_logging(false);
        test_real_synthesis_lookahead(path);
    } catch (const std::exception & error) {
        std::cerr << "Real-model lookahead failed: " << error.what() << '\n';
        return 1;
    }
}
