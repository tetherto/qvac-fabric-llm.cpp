#include "playback_feedback.h"

#include <algorithm>
#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr auto spoken_text = "The quick brown fox jumps over the lazy dog.";
constexpr std::size_t confirmed_bytes = 15; // The quick brown
constexpr std::size_t reference_samples = input_sample_rate / 2;

void require(bool value, const char * message) { if (!value) throw std::runtime_error(message); }

struct RecognizerStub : Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override { return {}; }
};
struct ModelStub : LanguageModel {
    std::vector<Message> prompt;
    void generate(const std::vector<Message> & messages, const TokenCallback & emit, Cancellation &) override {
        prompt = messages;
        emit(spoken_text);
    }
};
struct SynthesizerStub : Synthesizer {
    void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
        constexpr float sample = 0.1f;
        emit(&sample, 1, input_sample_rate);
    }
};
struct Fixture {
    RecognizerStub recognizer;
    ModelStub model;
    SynthesizerStub synthesizer;
    Cancellation stop;
    Pipeline pipeline{recognizer, model, synthesizer};
    TurnResult seed() {
        auto result = pipeline.run_text("Explain", stop);
        pipeline.interrupt_reply(result);
        pipeline.record_speech_outcome(result, {SpeechStatus::interrupted, 0, result.reply.size()});
        return result;
    }
};

PlayedSpeechSnapshot played() {
    return {Audio{std::vector<float>(reference_samples, 0.2f)}, 0, std::char_traits<char>::length(spoken_text)};
}

void test_confirmed_prefix_reaches_history_and_progress() {
    Fixture fixture;
    const auto result = fixture.seed();
    PlaybackFeedback feedback;
    feedback.remember(played(), result, 1);
    std::size_t heard = 0;
    require(feedback.refine(fixture.pipeline, fixture.stop,
        [](Audio audio) { require(audio.sample_rate == input_sample_rate, "Reference audio has the wrong rate"); return "The quick brown fox"; },
        [&](int turn, std::size_t bytes) { require(turn == 1, "Heard progress used the next user's turn"); heard = bytes; }),
        "Confirmed words did not refine the previous interrupted turn");
    require(heard == confirmed_bytes && fixture.pipeline.history().back().speech_outcome->spoken_chars == heard,
            "ASR's final predicted word was credited as fully heard");
    fixture.pipeline.run_text("Continue", fixture.stop);
    require(fixture.model.prompt.front().content.find("heard_prefix=\"The quick brown\"") != std::string::npos,
            "The next model prompt lost the refined playback prefix");
}

void test_unconfirmed_audio_and_stale_turns_do_not_advance() {
    Fixture fixture;
    const auto result = fixture.seed();
    PlaybackFeedback feedback;
    auto silent = played();
    std::fill(silent.audio.samples.begin(), silent.audio.samples.end(), 0.0f);
    feedback.remember(std::move(silent), result, 1);
    int calls = 0;
    const auto recognize = [&](Audio) { ++calls; return std::string("The quick brown fox"); };
    require(!feedback.refine(fixture.pipeline, fixture.stop, recognize, {}) && calls == 0,
            "Silent playback was sent to ASR and could hallucinate a heard prefix");
    feedback.remember(played(), result, 1);
    fixture.pipeline.run_text("A new topic", fixture.stop);
    require(!feedback.refine(fixture.pipeline, fixture.stop, recognize, {}),
            "A stale reference updated a newer identical answer");
    require(!fixture.pipeline.history().back().speech_outcome, "The newer reply inherited stale playback data");
}

void test_reference_failure_and_shutdown_preserve_segment_feedback() {
    Fixture fixture;
    const auto result = fixture.seed();
    PlaybackFeedback feedback;
    feedback.remember(played(), result, 1);
    bool failed = false;
    try {
        feedback.refine(fixture.pipeline, fixture.stop, [](Audio) -> std::string { throw std::runtime_error("ASR unavailable"); }, {});
    } catch (const std::runtime_error &) { failed = true; }
    require(failed && fixture.pipeline.history().back().speech_outcome->spoken_chars == 0,
            "Reference failure changed conservative segment feedback");
    int calls = 0;
    const auto recognize = [&](Audio) { ++calls; return std::string("The quick brown fox"); };
    require(!feedback.refine(fixture.pipeline, fixture.stop, recognize, {}) && calls == 0,
            "Failed reference ASR was retried after its pending turn expired");
    feedback.remember(played(), result, 1);
    fixture.stop.cancel();
    require(!feedback.refine(fixture.pipeline, fixture.stop, recognize, {}) && calls == 0,
            "Shutdown started optional reference recognition");
}
} // namespace

int main() {
    try {
        test_confirmed_prefix_reaches_history_and_progress();
        test_unconfirmed_audio_and_stale_turns_do_not_advance();
        test_reference_failure_and_shutdown_preserve_segment_feedback();
        std::cout << "Playback feedback integration tests passed\n";
    } catch (const std::exception & error) { std::cerr << error.what() << '\n'; return 1; }
}
