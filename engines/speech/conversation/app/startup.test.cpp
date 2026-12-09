#include "startup.h"

#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <utility>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr int synthesis_rate = 32000;
constexpr int low_synthesis_rate = 8000;
constexpr std::size_t maximum_warmup_samples = 5 * input_sample_rate;

void require(bool value, const std::string & message) {
    if (!value) throw std::runtime_error(message);
}

struct RecordingRecognizer final : Recognizer {
    explicit RecordingRecognizer(std::vector<std::string> & events) : events(events) {}
    std::string transcribe(const Audio & audio, Cancellation & cancellation) override {
        events.push_back("asr");
        received = audio;
        if (cancel_during_recognition) cancellation.cancel();
        return "Discard this warm-up transcript.";
    }
    std::vector<std::string> & events;
    Audio received;
    bool cancel_during_recognition = false;
};

struct RecordingLanguageModel final : LanguageModel {
    explicit RecordingLanguageModel(std::vector<std::string> & events) : events(events) {}
    void generate(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation &) override {
        events.push_back("llm");
        received = messages;
        require(callback(""), "Empty token stopped LLM warm-up prematurely");
        require(callback("Ready"), "LLM warm-up did not accept its first nonempty token");
        require(callback(""), "Empty token after text stopped LLM warm-up prematurely");
        require(!callback("."), "LLM warm-up did not stop on the second nonempty token");
        ++stops;
    }
    std::vector<std::string> & events;
    std::vector<Message> received;
    int stops = 0;
};

struct RecordingSynthesizer final : Synthesizer {
    explicit RecordingSynthesizer(std::vector<std::string> & events) : events(events) {}
    void synthesize(const SpeechSegment & segment, const AudioCallback & callback, Cancellation & cancellation) override {
        events.push_back("tts");
        require(segment.text == "Ready.", "Warm-up synthesis used unexpected speech");
        require(segment.pace == 1 && segment.emotion == "neutral", "Warm-up synthesis requested voice controls");
        if (cancel_before_callback) cancellation.cancel();
        for (const auto & chunk : chunks) {
            const bool keep_going = callback(chunk.data(), chunk.size(), rate);
            callback_results.push_back(keep_going);
            if (!keep_going) break;
        }
    }
    std::vector<std::string> & events;
    std::vector<std::vector<float>> chunks{{0, 0.25f, 0.5f}, {0.75f, 1, 0.5f}};
    std::vector<bool> callback_results;
    int rate = synthesis_rate;
    bool cancel_before_callback = false;
};

struct Fixture {
    std::vector<std::string> events;
    RecordingRecognizer recognizer{events};
    RecordingLanguageModel language_model{events};
    RecordingSynthesizer synthesizer{events};
    Cancellation cancellation;

    int warm() {
        return warm_up_models(recognizer, language_model, synthesizer, cancellation,
            [&](const std::string & status) { events.push_back(status); });
    }
};

void test_order_and_discarded_content() {
    Fixture fixture;
    require(fixture.warm() == synthesis_rate, "Warm-up exposes the native TTS rate for duplex audio");
    const std::vector<std::string> expected = {"Warming speech synthesis...", "tts",
        "Warming recognition...", "asr", "Warming language model...", "llm"};
    require(fixture.events == expected, "Warm-up stages or statuses ran out of order");
    const auto & audio = fixture.recognizer.received;
    require(audio.sample_rate == input_sample_rate, "Recognition warm-up used the wrong sample rate");
    require(audio.samples == std::vector<float>({0, 0.5f, 1}), "Downsampling did not preserve the expected PCM");
    for (float sample : audio.samples) require(std::isfinite(sample), "Recognition warm-up received nonfinite PCM");
    require(fixture.language_model.received.size() == 2, "Warm-up added unexpected conversation messages");
    require(fixture.language_model.received[0].role == "system" &&
            fixture.language_model.received[1].role == "user" &&
            fixture.language_model.received[1].content == "Reply with Ready.", "Warm-up leaked ASR text into the LLM prompt");
    require(fixture.language_model.stops == 1, "Warm-up did not stop generated text");
    require(!fixture.cancellation.cancelled(), "Warm-up token stop cancelled the application session");
}

void test_upsampling() {
    Fixture fixture;
    fixture.synthesizer.rate = low_synthesis_rate;
    fixture.synthesizer.chunks = {{0, 1, 0, -1}};
    fixture.warm();
    const std::vector<float> expected = {0, 0.5f, 1, 0.5f, 0, -0.5f, -1, -1};
    require(fixture.recognizer.received.samples == expected, "Linear upsampling produced incorrect PCM");
}

void test_bounded_collection() {
    Fixture fixture;
    fixture.synthesizer.rate = low_synthesis_rate;
    constexpr int excess_seconds = 6;
    fixture.synthesizer.chunks = {std::vector<float>(excess_seconds * low_synthesis_rate, 0.25f), {0.75f}};
    fixture.warm();
    const auto & audio = fixture.recognizer.received.samples;
    require(audio.size() == maximum_warmup_samples, "Warm-up retained more than five seconds of PCM");
    require(audio.front() == 0.25f && audio.back() == 0.25f, "Warm-up did not retain the synthesis prefix");
    require(fixture.synthesizer.callback_results == std::vector<bool>({true, true}), "PCM collection limit cancelled synthesis");
    Fixture fractional_ratio;
    constexpr int fractional_sample_rate = 44100;
    fractional_ratio.synthesizer.rate = fractional_sample_rate;
    fractional_ratio.synthesizer.chunks = {std::vector<float>(excess_seconds * fractional_sample_rate, 0.25f)};
    fractional_ratio.warm();
    require(fractional_ratio.recognizer.received.samples.size() == maximum_warmup_samples,
            "Fractional sample-rate conversion exceeded the five-second bound");
}

void test_cancellation() {
    Fixture pre_cancelled;
    pre_cancelled.cancellation.cancel();
    require(pre_cancelled.warm() == 0, "Cancelled warm-up has no playback rate");
    require(pre_cancelled.events.empty(), "Cancelled startup ran a warm-up stage");

    Fixture during_synthesis;
    during_synthesis.synthesizer.cancel_before_callback = true;
    during_synthesis.warm();
    require(during_synthesis.events.size() == 2, "Startup continued after synthesis cancellation");
    require(during_synthesis.synthesizer.callback_results == std::vector<bool>({false}), "Cancelled synthesis callback did not stop");

    Fixture during_recognition;
    during_recognition.recognizer.cancel_during_recognition = true;
    require(during_recognition.warm() == 0, "Cancellation after synthesis clears the playback rate");
    require(during_recognition.events.size() == 4, "Startup continued after recognition cancellation");

    Fixture during_status;
    warm_up_models(during_status.recognizer, during_status.language_model, during_status.synthesizer,
        during_status.cancellation, [&](const std::string &) { during_status.cancellation.cancel(); });
    require(during_status.events.empty(), "Startup ignored cancellation in a status callback");
}

void test_invalid_audio() {
    const auto rejects = [](Fixture & fixture) {
        try {
            fixture.warm();
        } catch (const std::runtime_error &) {
            return;
        }
        throw std::runtime_error("Warm-up accepted invalid synthesis PCM");
    };
    Fixture empty;
    empty.synthesizer.chunks.clear();
    rejects(empty);
    Fixture invalid_rate;
    invalid_rate.synthesizer.rate = 0;
    rejects(invalid_rate);
    Fixture nonfinite;
    nonfinite.synthesizer.chunks = {{std::numeric_limits<float>::quiet_NaN()}};
    rejects(nonfinite);
}
} // namespace

int main() {
    try {
        test_order_and_discarded_content();
        test_upsampling();
        test_bounded_collection();
        test_cancellation();
        test_invalid_audio();
        std::cout << "Conversation startup tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
