#include "conversation/pipeline.h"

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <stdexcept>
#include <vector>

using namespace qvac::conversation;
using namespace std::chrono_literals;

namespace {
constexpr auto phase_timeout = 3s;
constexpr auto blocked_observation = 30ms;
constexpr int test_sample_rate = 8000;
constexpr int backpressure_seconds = 6;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct UnusedRecognizer : Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("This test uses typed input");
    }
};

struct PriorityModel : LanguageModel {
    std::promise<void> first_returned;
    std::promise<void> second_entered;
    std::promise<void> finished;
    std::atomic<int> completed_callbacks{0};

    void generate(const std::vector<Message> &, const TokenCallback & emit, Cancellation &) override {
        if (emit("First sentence. ")) {
            ++completed_callbacks;
            first_returned.set_value();
            second_entered.set_value();
            if (emit("Second sentence. ")) {
                ++completed_callbacks;
                emit("Third sentence. ");
            }
        }
        finished.set_value();
    }
};

struct HeldComputeSynthesizer : Synthesizer {
    std::promise<void> computing;
    std::future<void> & release;
    int calls = 0;

    explicit HeldComputeSynthesizer(std::future<void> & ready) : release(ready) {}

    void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
        if (++calls == 1) {
            computing.set_value();
            require(release.wait_for(phase_timeout) == std::future_status::ready,
                    "The compute phase was never released");
        }
        constexpr float pcm[] = {0.1f};
        emit(pcm, 1, test_sample_rate);
    }
};

void test_generation_waits_for_active_synthesis() {
    UnusedRecognizer recognizer;
    PriorityModel model;
    auto first_returned = model.first_returned.get_future();
    std::promise<void> release;
    auto released = release.get_future();
    HeldComputeSynthesizer synthesizer(released);
    auto computing = synthesizer.computing.get_future();
    Pipeline pipeline(recognizer, model, synthesizer);
    Cancellation cancellation;
    auto turn = std::async(std::launch::async, [&] { return pipeline.run_text("Speak", cancellation); });
    const auto started = computing.wait_for(phase_timeout) == std::future_status::ready;
    const auto yielded = first_returned.wait_for(blocked_observation) == std::future_status::timeout;
    release.set_value();
    const auto result = turn.get();
    require(started && yielded, "LLM generation continued while current speech still needed computation");
    require(!result.cancelled && synthesizer.calls == 3 && model.completed_callbacks == 2,
            "Yielding lost or duplicated a generated sentence");
}

struct LongAudioSynthesizer : Synthesizer {
    int calls = 0;
    void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
        ++calls;
        const std::vector<float> pcm(test_sample_rate * backpressure_seconds, 0.1f);
        emit(pcm.data(), pcm.size(), test_sample_rate);
    }
};

void test_one_pending_segment_and_shutdown(bool fail_playback) {
    UnusedRecognizer recognizer;
    PriorityModel model;
    auto next_text = model.second_entered.get_future();
    auto producer_finished = model.finished.get_future();
    LongAudioSynthesizer synthesizer;
    Pipeline pipeline(recognizer, model, synthesizer);
    Cancellation cancellation;
    bool resumed_for_audio = false;
    bool bounded = false;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float *, std::size_t, int) {
        resumed_for_audio = next_text.wait_for(phase_timeout) == std::future_status::ready;
        bounded = producer_finished.wait_for(blocked_observation) == std::future_status::timeout &&
                  model.completed_callbacks == 1;
        if (fail_playback) throw std::runtime_error("Playback failed while generation was yielding");
        cancellation.interrupt();
        return false;
    };
    bool failed = false;
    TurnResult result;
    try { result = pipeline.run_text("Speak", cancellation, callbacks); }
    catch (const std::runtime_error &) { failed = true; }
    require(resumed_for_audio, "LLM did not prepare next text while PCM delivery waited for playback");
    require(bounded, "More than one completed speech job accumulated ahead of active synthesis");
    require(producer_finished.wait_for(phase_timeout) == std::future_status::ready && synthesizer.calls == 1,
            "Shutdown did not release the blocked producer and PCM publisher");
    require(failed == fail_playback, "Playback failure was swallowed or manufactured");
    if (fail_playback) {
        require(!cancellation.cancelled() && pipeline.history().size() == 1,
                "Playback failure cancelled the session or committed a partial turn");
    } else {
        require(result.interrupted, "User interruption was lost while generation yielded");
    }
}

void test_synthesis_failure_releases_generation() {
    struct FailedSynthesizer : Synthesizer {
        void synthesize(const SpeechSegment &, const AudioCallback &, Cancellation &) override {
            throw std::runtime_error("Synthesis failed before audio was ready");
        }
    } synthesizer;
    UnusedRecognizer recognizer;
    PriorityModel model;
    auto finished = model.finished.get_future();
    Pipeline pipeline(recognizer, model, synthesizer);
    Cancellation cancellation;
    const auto result = pipeline.run_text("Speak", cancellation);
    require(result.speech_failed && finished.wait_for(phase_timeout) == std::future_status::ready,
            "TTS failure left generation blocked behind synthesis priority");
    require(model.completed_callbacks == 0 && !cancellation.cancelled() && pipeline.history().size() == 3 &&
            pipeline.history().back().content == result.reply,
            "Failed synthesis resumed future generation, stopped the session, or lost generated history");
}

struct StreamingModel : LanguageModel {
    std::future<void> & recomputing;
    std::promise<void> partial_ready;
    std::promise<void> callback_entered;
    std::promise<void> callback_returned;

    explicit StreamingModel(std::future<void> & active) : recomputing(active) {}

    void generate(const std::vector<Message> &, const TokenCallback & emit, Cancellation &) override {
        if (!emit("First sentence. ") || !emit("Next partial")) return;
        partial_ready.set_value();
        require(recomputing.wait_for(phase_timeout) == std::future_status::ready,
                "Streaming synthesis did not resume computation");
        callback_entered.set_value();
        if (!emit(" continuation")) return;
        callback_returned.set_value();
        emit(" completed. ");
    }
};

struct StreamingSynthesizer : Synthesizer {
    std::promise<void> recomputing;
    std::future<void> & release;
    int calls = 0;

    explicit StreamingSynthesizer(std::future<void> & ready) : release(ready) {}

    void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
        if (++calls == 1) {
            const std::vector<float> pcm(test_sample_rate * 3, 0.1f);
            if (!emit(pcm.data(), pcm.size(), test_sample_rate)) return;
            recomputing.set_value();
            require(release.wait_for(phase_timeout) == std::future_status::ready,
                    "Streaming computation was never released");
        }
        constexpr float tail[] = {0.1f};
        emit(tail, 1, test_sample_rate);
    }
};

void test_streaming_callback_restores_compute_priority() {
    std::promise<void> release;
    auto released = release.get_future();
    StreamingSynthesizer synthesizer(released);
    auto recomputing = synthesizer.recomputing.get_future();
    StreamingModel model(recomputing);
    auto partial = model.partial_ready.get_future();
    auto entered = model.callback_entered.get_future();
    auto returned = model.callback_returned.get_future();
    UnusedRecognizer recognizer;
    Pipeline pipeline(recognizer, model, synthesizer);
    Cancellation cancellation;
    bool first_audio = true;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float *, std::size_t, int) {
        if (first_audio) {
            first_audio = false;
            require(partial.wait_for(phase_timeout) == std::future_status::ready,
                    "Prepared PCM delivery did not permit partial next-sentence generation");
        }
        return true;
    };
    auto turn = std::async(std::launch::async, [&] { return pipeline.run_text("Speak", cancellation, callbacks); });
    const auto attempting = entered.wait_for(phase_timeout) == std::future_status::ready;
    const auto paused = returned.wait_for(blocked_observation) == std::future_status::timeout;
    release.set_value();
    const auto result = turn.get();
    require(attempting && paused, "LLM continued token callbacks while streaming TTS resumed computation");
    require(!result.cancelled && result.reply == "First sentence. Next partial continuation completed.",
            "Streaming compute priority changed the generated response");
}
} // namespace

int main() {
    try {
        test_generation_waits_for_active_synthesis();
        test_one_pending_segment_and_shutdown(false);
        test_one_pending_segment_and_shutdown(true);
        test_synthesis_failure_releases_generation();
        test_streaming_callback_restores_compute_priority();
        std::cout << "Playback priority tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
