#include "conversation/adapters.h"
#include "conversation/live_recognition.h"
#include "audio.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr std::size_t feed_samples = input_sample_rate / 10;
constexpr int fixture_limit_ms = 120000;
constexpr std::size_t maximum_first_partial_samples = input_sample_rate * 5;

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

std::string environment(const char * name) {
    const auto * value = std::getenv(name);
    return value ? value : "";
}

std::string lowercase(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::tolower(c); });
    return value;
}

void test_stream(Recognizer & recognizer, const Audio & audio) {
    Cancellation cancellation;
    std::string latest;
    std::size_t callbacks = 0, first_update_samples = 0, fed = 0;
    auto stream = recognizer.start_stream([&](const std::string & text) {
        if (text.empty()) return;
        if (!callbacks) first_update_samples = fed;
        ++callbacks;
        latest = text;
        std::cout << "Partial: " << text << '\n';
    });
    require(bool(stream), "The default Parakeet adapter did not provide incremental recognition");
    for (std::size_t offset = 0; offset < audio.samples.size(); offset += feed_samples) {
        const auto count = std::min(feed_samples, audio.samples.size() - offset);
        fed = offset + count;
        stream->push(Audio{std::vector<float>(audio.samples.begin() + offset, audio.samples.begin() + fed)}, cancellation);
    }
    const auto before_finish = callbacks;
    const auto text = stream->finish(cancellation);
    require(before_finish > 0, "No transcript arrived while the user was still speaking");
    require(first_update_samples < audio.samples.size(), "The first partial waited for the complete input");
    require(first_update_samples <= maximum_first_partial_samples,
            "Automatic language selection delayed the first partial beyond five seconds");
    require(!text.empty() && text == latest, "Finalization lost or duplicated the native stream transcript");
    const auto expected = environment("CONVERSATION_TEST_ASR_EXPECT");
    require(expected.empty() || lowercase(text).find(lowercase(expected)) != std::string::npos,
            "The native streaming transcript lost expected fixture words");
    std::cout << "First partial after " << double(first_update_samples) / input_sample_rate
              << " seconds of input; callbacks before finalization: " << before_finish
              << "\nFinal: " << text << '\n';
}

void test_authoritative_worker_final(Recognizer & recognizer, const Audio & audio) {
    Cancellation cancellation;
    const auto started = std::chrono::steady_clock::now();
    const auto reference = recognizer.transcribe(audio, cancellation);
    const auto milliseconds = std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count();
    std::string latest;
    LiveRecognition live(recognizer, cancellation, [&](int, const std::string & text) { latest = text; });
    live.start(1);
    for (std::size_t offset = 0; offset < audio.samples.size(); offset += feed_samples) {
        const auto count = std::min(feed_samples, audio.samples.size() - offset);
        require(live.push(1, audio.samples.data() + offset, count), "The bounded worker refused valid fixture PCM");
    }
    const auto final = live.finish(1).get();
    require(final == reference && latest == final, "The streamed final transcript differs from offline recognition");
    std::cout << "Authoritative offline pass: " << milliseconds << " ms for "
              << double(audio.samples.size()) / input_sample_rate << " seconds of input\n"
              << "Worker final: " << final << '\n';
}
} // namespace

int main() {
    try {
        const auto model = environment("CONVERSATION_TEST_ASR");
        const auto wav = environment("CONVERSATION_TEST_ASR_WAV");
        if (model.empty() || wav.empty()) {
            std::cout << "Live ASR model test skipped: set CONVERSATION_TEST_ASR and CONVERSATION_TEST_ASR_WAV\n";
            return 0;
        }
        configure_runtime_logging(false);
        RecognizerConfig config;
        config.model_path = model;
        const auto gate = environment("CONVERSATION_TEST_ASR_LANGUAGE_GATE_MS");
        if (!gate.empty()) config.streaming_language_gate_ms = std::stoi(gate);
        auto recognizer = make_recognizer(config);
        const Audio audio{read_audio_file(wav, fixture_limit_ms)};
        test_stream(*recognizer, audio);
        test_stream(*recognizer, audio);
        test_authoritative_worker_final(*recognizer, audio);
        std::cout << "Live recognition model tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
