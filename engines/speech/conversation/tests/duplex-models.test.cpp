#include "audio.h"
#include "duplex_capture.h"
#include "startup.h"
#include "conversation/adapters.h"
#include "tts-cpp/supertonic/engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr std::size_t frame_samples = input_sample_rate / 50;
constexpr float quiet_frame_rms = 0.006f;
constexpr int short_reply_tokens = 64;

void require(bool value, const std::string & message) {
    if (!value) throw std::runtime_error(message);
}

std::string environment(const char * name) {
    const auto * value = std::getenv(name);
    return value ? value : "";
}

std::vector<float> closing_silence(const CaptureOptions & options) {
    return std::vector<float>(static_cast<std::size_t>(options.silence_ms + 200) * input_sample_rate / 1000, 0);
}

void require_fixture_words(std::string text, const std::string & context) {
    auto expected = environment("CONVERSATION_TEST_DUPLEX_EXPECT");
    if (expected.empty()) expected = "hello";
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    std::transform(expected.begin(), expected.end(), expected.begin(), [](unsigned char value) { return static_cast<char>(std::tolower(value)); });
    require(text.find(expected) != std::string::npos, context + " lost the fixture's initial words: " + text);
}

void feed(DuplexCaptureProcessor & capture, const std::vector<float> & samples,
          std::vector<float> & completed, const std::function<void()> & interrupt = {}) {
    for (std::size_t begin = 0; begin < samples.size(); begin += frame_samples) {
        const auto count = std::min(frame_samples, samples.size() - begin);
        auto update = capture.push(samples.data() + begin, count);
        if (update.interrupted && interrupt) interrupt();
        if (update.completed && !update.discarded) completed = std::move(update.samples);
    }
}

std::vector<float> quiet_copy(std::vector<float> samples) {
    double maximum_rms = 0;
    for (std::size_t begin = 0; begin < samples.size(); begin += frame_samples) {
        const auto count = std::min(frame_samples, samples.size() - begin);
        double energy = 0;
        for (std::size_t index = 0; index < count; ++index) energy += double(samples[begin + index]) * samples[begin + index];
        maximum_rms = std::max(maximum_rms, std::sqrt(energy / count));
    }
    require(maximum_rms > 0, "The real speech fixture is silent");
    for (auto & sample : samples) sample *= static_cast<float>(quiet_frame_rms / maximum_rms);
    return samples;
}

void test_first_and_quiet_utterances(Recognizer & recognizer, const Audio & fixture, Cancellation & session) {
    CaptureOptions options;
    DuplexCaptureProcessor first_capture(options);
    std::vector<float> first;
    feed(first_capture, fixture.samples, first);
    feed(first_capture, closing_silence(options), first);
    require(!first.empty(), "Speech starting during microphone priming was discarded");
    const auto first_text = recognizer.transcribe(Audio{first}, session);
    require(!first_text.empty(), "The first user utterance after model warmup was not recognized");
    require_fixture_words(first_text, "First utterance");

    DuplexCaptureProcessor quiet_capture(options);
    std::vector<float> quiet;
    feed(quiet_capture, std::vector<float>(input_sample_rate, 0), quiet);
    require(quiet_capture.effective_threshold() < quiet_frame_rms, "Quiet startup sensitivity stayed at the old fixed threshold");
    feed(quiet_capture, quiet_copy(fixture.samples), quiet);
    feed(quiet_capture, closing_silence(options), quiet);
    require(!quiet.empty(), "A quiet first utterance below the old threshold was ignored");
    const auto quiet_text = recognizer.transcribe(Audio{quiet}, session);
    require(!quiet_text.empty(), "A valid quiet utterance was rejected after capture");
    require_fixture_words(quiet_text, "Quiet first utterance");
    std::cout << "First utterance: " << first_text << "\nQuiet utterance: " << quiet_text << '\n';
}

void test_real_response_interruption(Recognizer & recognizer, LanguageModel & model,
                                     Synthesizer & synthesizer, const Audio & fixture,
                                     Cancellation & session) {
    Pipeline pipeline(recognizer, model, synthesizer);
    CaptureOptions options;
    DuplexCaptureProcessor capture(options);
    std::vector<float> completed;
    feed(capture, std::vector<float>(input_sample_rate, 0), completed);
    capture.set_responding(true);
    Cancellation turn(&session);
    std::atomic<bool> stopped{false};
    AudioOutput output(false, -1, {}, stopped);
    bool interrupted = false;
    std::size_t callback_count = 0;
    TurnCallbacks callbacks;
    std::string emitted;
    callbacks.on_text = [&](const std::string & text) {
        if (!emitted.empty()) emitted += ' ';
        emitted += text;
    };
    callbacks.on_audio = [&](const float * pcm, std::size_t count, int rate) {
        ++callback_count;
        output.write(pcm, count, rate);
        feed(capture, fixture.samples, completed, [&] {
            interrupted = true;
            turn.interrupt();
            output.interrupt();
        });
        return !turn.cancelled();
    };
    auto result = pipeline.run_text("Explain how photosynthesis works in three sentences.", turn, callbacks);
    output.drain();
    require(interrupted && result.interrupted && result.cancelled && !session.cancelled(),
            "Real speech did not interrupt the real LLM/TTS turn independently of the session");
    require(callback_count == 1, "Stale audio callbacks continued after interruption");
    feed(capture, closing_silence(options), completed);
    require(!completed.empty(), "The interrupting user's initial speech was lost");
    require(!emitted.empty() && result.reply == emitted &&
            pipeline.history().size() == 3 && pipeline.history().back().content == emitted,
            "Interrupted response lost emitted assistant text");
    pipeline.record_speech_outcome(result, {SpeechStatus::interrupted, 0, 0});
    const auto & outcome = pipeline.history().back().speech_outcome;
    require(outcome && outcome->status == SpeechStatus::interrupted &&
            outcome->spoken_chars == 0 && outcome->speaking_chars == 0,
            "Headless interruption recorded assistant audio as played");
    Cancellation next(&session);
    output.reset_interrupt();
    const auto next_result = pipeline.run_audio(Audio{completed}, next);
    require(!next_result.transcript.empty() && !next_result.reply.empty() && !next_result.cancelled,
            "The session failed to transcribe and answer the interrupting user");
    require_fixture_words(next_result.transcript, "Interrupting utterance");
    require(pipeline.history().size() == 5, "The follow-up turn lost bounded conversation context");
    std::cout << "Interrupting utterance: " << next_result.transcript << "\nFollow-up reply: " << next_result.reply << '\n';
}

void test_native_supertonic_request_cancellation(const std::string & path) {
    tts_cpp::supertonic::EngineOptions options;
    options.model_gguf_path = path;
    options.n_threads = 4;
    options.backend = "cpu";
    options.stream_chunk_tokens = 4;
    tts_cpp::supertonic::Engine engine(options);
    engine.cancel();
    const auto batch = engine.synthesize("Hello again.");
    require(!batch.pcm.empty(), "A previous cancellation latched the native Supertonic batch API");
    engine.cancel();
    std::size_t samples = 0;
    engine.synthesize("Hello once more.", [&](const float *, std::size_t count, int, bool) { samples += count; });
    require(samples > 0, "A previous cancellation latched the native Supertonic streaming API");
}
}

int main() {
    try {
        const auto model_path = environment("CONVERSATION_TEST_LLM");
        const auto asr_path = environment("CONVERSATION_TEST_PARAKEET");
        const auto tts_path = environment("CONVERSATION_TEST_SUPERTONIC");
        const auto audio_path = environment("CONVERSATION_TEST_DUPLEX_AUDIO");
        if (model_path.empty() || asr_path.empty() || tts_path.empty() || audio_path.empty()) {
            std::cout << "Real duplex model test requires CONVERSATION_TEST_LLM, PARAKEET, SUPERTONIC and DUPLEX_AUDIO paths\n";
            return 0;
        }
        configure_runtime_logging(false);
        RecognizerConfig recognizer_config;
        recognizer_config.model_path = asr_path;
        LanguageModelConfig model_config;
        model_config.model_path = model_path;
        model_config.max_tokens = short_reply_tokens;
        model_config.temperature = 0;
        SynthesizerConfig synthesizer_config;
        synthesizer_config.model_path = tts_path;
        auto recognizer = make_recognizer(recognizer_config);
        auto model = make_language_model(model_config);
        auto synthesizer = make_synthesizer(synthesizer_config);
        Cancellation session;
        const Audio fixture{read_audio_file(audio_path, CaptureOptions{}.maximum_utterance_ms)};
        warm_up_models(*recognizer, *model, *synthesizer, session);
        test_first_and_quiet_utterances(*recognizer, fixture, session);
        test_real_response_interruption(*recognizer, *model, *synthesizer, fixture, session);
        test_native_supertonic_request_cancellation(tts_path);
        std::cout << "Real duplex and startup model regressions passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
