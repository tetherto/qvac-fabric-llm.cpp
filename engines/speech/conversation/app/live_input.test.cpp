#include "live_input.h"

#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

class CountRecognizer final : public Recognizer {
    std::string transcribe(const Audio & audio, Cancellation &) override {
        return std::to_string(audio.samples.size());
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
        completed.live_samples = {0.3f};
        input.observe(completed);
        require(input.take(turn) == "3", "Live finalization lost or duplicated capture delta samples");
    }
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
}

int main() {
    try {
        test_capture_turns_finalize_in_order();
        test_discard_reuses_turn_without_leaking_audio();
        test_overflow_does_not_answer_truncated_speech();
        std::cout << "Live capture transcription tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
