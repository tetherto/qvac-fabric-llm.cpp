#include "conversation/adapters.h"
#include "live_input.h"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr int milliseconds_per_second = 1000;
constexpr int frame_ms = 20;
constexpr std::size_t frame_samples = capture_sample_rate * frame_ms / milliseconds_per_second;
constexpr std::size_t preview_samples = capture_sample_rate * 4;
constexpr int fixture_limit_ms = 120000;
constexpr int endpoint_silence_ms = 3000;
constexpr auto preview_timeout = std::chrono::seconds(20);

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void test_live_capture(Recognizer & recognizer, const std::vector<float> & samples) {
    Cancellation session;
    std::promise<std::string> first_partial;
    auto partial = first_partial.get_future();
    bool published = false;
    LiveInputTranscription transcription(recognizer, session, [&](int turn, const std::string & text) {
        if (!published && !text.empty()) { published = true; first_partial.set_value(text); }
        require(turn == 1, "A live hypothesis was attributed to another capture turn");
    });
    CaptureOptions options;
    options.priming_ms = 0;
    options.adaptive_threshold = false;
    options.silence_ms = endpoint_silence_ms;
    DuplexCaptureProcessor capture(options);
    bool completed = false;
    for (std::size_t offset = 0; offset < samples.size(); offset += frame_samples) {
        auto update = capture.push(samples.data() + offset, std::min(frame_samples, samples.size() - offset));
        transcription.observe(update);
        completed = update.completed;
        if (completed) break;
        if (offset < preview_samples && offset + frame_samples >= preview_samples) {
            require(partial.wait_for(preview_timeout) == std::future_status::ready,
                    "No live hypothesis arrived before the utterance endpoint");
            std::cout << "Capture preview before endpoint: " << partial.get() << '\n';
        }
    }
    const std::vector<float> silence(frame_samples);
    const auto closing_frames = endpoint_silence_ms / frame_ms;
    for (int frame = 0; frame <= closing_frames && !completed; ++frame) {
        auto update = capture.push(silence.data(), silence.size());
        transcription.observe(update);
        completed = update.completed;
    }
    require(completed, "The capture stream did not finalize at its silence endpoint");
    const auto final = transcription.take(1);
    require(!final.empty() && final.find("<unk>") == std::string::npos,
            "The capture-to-worker path lost the final transcription or leaked ASR placeholders");
    std::cout << "Capture final: " << final << '\n';
}
}

int main() {
    try {
        const auto * model = std::getenv("CONVERSATION_TEST_ASR");
        const auto * wav = std::getenv("CONVERSATION_TEST_ASR_WAV");
        if (!model || !*model || !wav || !*wav) {
            std::cout << "Live capture model test skipped: set CONVERSATION_TEST_ASR and CONVERSATION_TEST_ASR_WAV\n";
            return 0;
        }
        configure_runtime_logging(false);
        RecognizerConfig options;
        options.model_path = model;
        auto recognizer = make_recognizer(options);
        const auto samples = read_audio_file(wav, fixture_limit_ms);
        require(samples.size() > preview_samples, "The live capture fixture must exceed four seconds");
        test_live_capture(*recognizer, samples);
        std::cout << "Live capture model integration passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
