#include "conversation/adapters.h"
#include "conversation/live_recognition.h"
#include "audio.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <thread>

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
    const auto final = live.finish(1).get().text;
    require(final == reference && latest == final, "The streamed final transcript differs from offline recognition");
    std::cout << "Authoritative offline pass: " << milliseconds << " ms for "
              << double(audio.samples.size()) / input_sample_rate << " seconds of input\n"
              << "Worker final: " << final << '\n';
}

class CountingRecognizer final : public Recognizer {
public:
    explicit CountingRecognizer(Recognizer & recognizer) : recognizer_(recognizer) {}
    std::string transcribe(const Audio & audio, Cancellation & cancellation) override {
        ++batch_calls;
        return recognizer_.transcribe(audio, cancellation);
    }
    std::unique_ptr<RecognitionStream> start_stream(const TranscriptCallback & callback) override {
        auto stream = recognizer_.start_stream(callback);
        require(bool(stream), "ASR benchmark requires native streaming support");
        return stream;
    }
    int batch_calls = 0;
private:
    Recognizer & recognizer_;
};

struct FinalizationMeasurement {
    double milliseconds;
    int batch_calls;
    std::string transcript;
};

FinalizationMeasurement measure_finalization(Recognizer & recognizer, const Audio & audio, bool fast_final) {
    CountingRecognizer counted(recognizer);
    Cancellation cancellation;
    LiveRecognitionOptions options;
    options.skip_batch_when_stable = fast_final;
    LiveRecognition live(counted, cancellation, {}, options);
    live.start(1);
    const auto started = std::chrono::steady_clock::now();
    using AudioSamples = std::chrono::duration<double, std::ratio<1, input_sample_rate>>;
    for (std::size_t offset = 0; offset < audio.samples.size(); offset += feed_samples) {
        const auto count = std::min(feed_samples, audio.samples.size() - offset);
        std::this_thread::sleep_until(started + AudioSamples(offset + count));
        require(live.push(1, audio.samples.data() + offset, count), "The benchmark rejected fixture PCM");
    }
    const auto endpoint = std::chrono::steady_clock::now();
    auto transcript = live.finish(1, audio).get().text;
    const auto elapsed = std::chrono::steady_clock::now() - endpoint;
    const auto milliseconds = std::chrono::duration<double, std::milli>(elapsed).count();
    return {milliseconds, counted.batch_calls, std::move(transcript)};
}

void benchmark_finalization(Recognizer & recognizer, int argc, char ** argv) {
    const Audio warmup{read_audio_file(argv[2], fixture_limit_ms)};
    Cancellation cancellation;
    recognizer.transcribe(warmup, cancellation);
    for (int index = 2; index < argc; ++index) {
        const auto path = argv[index];
        const Audio audio{read_audio_file(path, fixture_limit_ms)};
        if (audio.samples.empty()) throw std::invalid_argument("The benchmark requires nonempty WAV input");
        const bool fast_first = index % 2 != 0;
        const auto first = measure_finalization(recognizer, audio, fast_first);
        const auto second = measure_finalization(recognizer, audio, !fast_first);
        const auto & baseline = fast_first ? second : first;
        const auto & fast = fast_first ? first : second;
        require(baseline.batch_calls == 1 && fast.batch_calls <= 1, "Unexpected final batch call count");
        std::cout << path << "\n  Baseline " << baseline.milliseconds << " ms, fast " << fast.milliseconds
                  << " ms, batch " << (fast.batch_calls ? "ran" : "skipped")
                  << ", transcripts " << (baseline.transcript == fast.transcript ? "match" : "differ") << '\n';
        if (baseline.transcript != fast.transcript) {
            std::cout << "  Baseline: " << baseline.transcript << "\n  Fast: " << fast.transcript << '\n';
        }
    }
}
} // namespace

int main(int argc, char ** argv) {
    try {
        const auto model = environment("CONVERSATION_TEST_ASR");
        const auto wav = environment("CONVERSATION_TEST_ASR_WAV");
        const bool benchmark = argc >= 3 && std::string(argv[1]) == "--benchmark";
        if (argc > 1 && (!benchmark || model.empty())) {
            throw std::invalid_argument("Set CONVERSATION_TEST_ASR, then run --benchmark WAV [WAV ...]");
        }
        if (!benchmark && (model.empty() || wav.empty())) {
            std::cout << "Live ASR model test skipped: set CONVERSATION_TEST_ASR and CONVERSATION_TEST_ASR_WAV\n";
            return 0;
        }
        configure_runtime_logging(false);
        RecognizerConfig config;
        config.model_path = model;
        const auto gate = environment("CONVERSATION_TEST_ASR_LANGUAGE_GATE_MS");
        if (!gate.empty()) config.streaming_language_gate_ms = std::stoi(gate);
        auto recognizer = make_recognizer(config);
        if (benchmark) {
            benchmark_finalization(*recognizer, argc, argv);
            return 0;
        }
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
