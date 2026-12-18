#include "live_input.h"

#include <chrono>
#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;
using namespace std::chrono_literals;

namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

class CountRecognizer final : public Recognizer {
    std::string transcribe(const Audio & audio, Cancellation &) override {
        return std::to_string(audio.samples.size());
    }
};

class BlockedFinalRecognizer final : public Recognizer {
public:
    std::promise<void> entered, release;
    std::shared_future<void> released = release.get_future().share();

    struct Stream final : RecognitionStream {
        void push(const Audio &, Cancellation &) override {}
        std::string finish(Cancellation &) override { return "draft"; }
    };

    std::unique_ptr<RecognitionStream> start_stream(const TranscriptCallback &) override {
        return std::make_unique<Stream>();
    }

    std::string transcribe(const Audio & audio, Cancellation &) override {
        if (++calls_ == 1) { entered.set_value(); released.wait(); }
        return std::to_string(audio.samples.size());
    }

private:
    int calls_ = 0;
};

struct ReleaseFinalRecognizer {
    BlockedFinalRecognizer & recognizer;
    ~ReleaseFinalRecognizer() {
        try { recognizer.release.set_value(); } catch (const std::future_error &) {}
    }
};

CaptureUpdate onset() {
    CaptureUpdate update;
    update.speech_started = true;
    update.live_samples = {0.1f, 0.2f};
    return update;
}

void test_capture_turns_finalize_in_order() {
    CountRecognizer recognizer;
    Cancellation cancellation;
    LiveRecognitionOptions options;
    options.snapshot_interval_samples = 1;
    LiveInputTranscription input(recognizer, cancellation, {}, options);
    for (int turn = 1; turn <= 2; ++turn) {
        input.observe(onset());
        CaptureUpdate completed;
        completed.completed = true;
        completed.speech_end = AudioClock::now() - std::chrono::milliseconds(turn);
        completed.live_samples = {0.3f};
        input.observe(completed);
        CaptureTiming timing;
        require(input.take(turn, &timing) == "3", "Live finalization lost or duplicated capture delta samples");
        require(timing.speech_end == completed.speech_end && timing.endpoint >= timing.speech_end &&
                timing.asr_ready >= timing.endpoint,
                "Capture timing did not follow its finalized transcript");
    }
}

void test_asr_ready_survives_delayed_retrieval() {
    CountRecognizer recognizer;
    Cancellation cancellation;
    std::promise<void> next_turn_started;
    auto next_partial = next_turn_started.get_future();
    LiveRecognitionOptions options;
    options.snapshot_interval_samples = 1;
    LiveInputTranscription input(recognizer, cancellation, [&](int turn, const std::string & text) {
        if (turn == 2 && !text.empty()) next_turn_started.set_value();
    }, options);

    auto completed = onset();
    completed.completed = true;
    input.observe(completed);
    input.observe(onset());
    require(next_partial.wait_for(2s) == std::future_status::ready, "Worker did not advance before transcript retrieval");
    const auto before_retrieval = AudioClock::now();
    CaptureTiming timing;
    require(input.take(1, &timing) == "2", "Delayed retrieval lost the transcript");
    require(timing.asr_ready >= timing.endpoint && timing.asr_ready <= before_retrieval,
            "Delayed retrieval replaced the worker completion timestamp");
}

void test_discard_reuses_turn_without_leaking_audio() {
    CountRecognizer recognizer;
    Cancellation cancellation;
    LiveInputTranscription input(recognizer, cancellation, {});
    input.observe(onset());
    CaptureUpdate discarded;
    discarded.completed = discarded.discarded = true;
    input.observe(discarded);
    auto accepted = onset();
    accepted.completed = true;
    input.observe(accepted);
    require(input.take(1) == "2", "Discarded audio leaked into the replacement turn");
}

void test_overflow_does_not_answer_truncated_speech() {
    CountRecognizer recognizer;
    Cancellation cancellation;
    LiveRecognitionOptions options;
    options.maximum_samples = 1;
    LiveInputTranscription input(recognizer, cancellation, {}, options);
    auto rejected = onset();
    rejected.completed = true;
    input.observe(rejected);
    require(input.take(1).empty(), "An overflowing ASR queue generated an answer to truncated speech");
    auto next = onset();
    next.live_samples.resize(1);
    next.completed = true;
    input.observe(next);
    require(input.take(2) == "1", "A rejected utterance stopped later live recognition");
}

void test_saturation_drops_one_utterance_and_recovers() {
    BlockedFinalRecognizer recognizer;
    auto entered = recognizer.entered.get_future();
    Cancellation cancellation;
    LiveInputTranscription input(recognizer, cancellation, {});
    ReleaseFinalRecognizer release{recognizer};
    auto complete = onset();
    complete.completed = true;
    require(input.observe(complete), "The first utterance was unexpectedly rejected");
    require(entered.wait_for(2s) == std::future_status::ready, "The first final ASR pass did not block");
    require(input.observe(complete), "The second utterance did not use the remaining ASR slot");
    require(input.observe(onset()), "Saturation must be reported at the utterance endpoint");
    CaptureUpdate endpoint;
    endpoint.completed = true;
    endpoint.live_samples = {0.3f};
    require(!input.observe(endpoint), "The third utterance was accepted while ASR was saturated");
    recognizer.release.set_value();
    require(input.take(1) == "2" && input.take(2) == "2", "Saturation lost earlier queued transcripts");
    require(input.observe(complete), "A saturated utterance stopped subsequent capture");
    require(input.take(3) == "2", "The dropped utterance advanced its turn ID or leaked truncated PCM");
}

void test_half_duplex_close_preserves_completed_turn_and_discards_next_onset() {
    CountRecognizer recognizer;
    Cancellation cancellation;
    LiveInputTranscription input(recognizer, cancellation, {});
    auto completed = onset();
    completed.completed = true;
    for (const auto & update : {completed, onset()}) input.observe(update);
    input.discard_unfinished();
    require(input.take(1) == "2", "Closing capture discarded its completed priming turn");
    auto next = onset();
    next.completed = true;
    next.live_samples = {0.4f};
    input.observe(next);
    require(input.take(2) == "1", "A restarted half-duplex capture reused unfinished ASR state");
    input.discard_unfinished();
}
}

int main() {
    try {
        test_capture_turns_finalize_in_order();
        test_asr_ready_survives_delayed_retrieval();
        test_discard_reuses_turn_without_leaking_audio();
        test_overflow_does_not_answer_truncated_speech();
        test_saturation_drops_one_utterance_and_recovers();
        test_half_duplex_close_preserves_completed_turn_and_discards_next_onset();
        std::cout << "Live capture transcription tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
