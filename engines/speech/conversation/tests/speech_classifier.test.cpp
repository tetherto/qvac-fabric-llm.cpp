#include "speech_classifier.h"
#include "audio.h"
#include "duplex_capture.h"
#include "whisper.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <functional>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>

using namespace qvac::conversation::app;

namespace {
constexpr std::size_t frame_samples = capture_sample_rate / 50;
constexpr float speech_threshold = 0.6f;
constexpr float noise_amplitude = 0.2f;
constexpr float tone_amplitude = 0.1f;
constexpr double circle_radians = 6.283185307179586;
constexpr double tone_frequency = 180;
constexpr std::size_t minimum_speech_frames = 10;
constexpr unsigned noise_seed = 42;
constexpr int fixture_limit_ms = 60000;
constexpr int fixture_seconds = 2;
constexpr int warmup_silence_seconds = 1;
constexpr float quiet_frame_rms = 0.006f;
constexpr std::size_t initial_word_samples = capture_sample_rate / 2;

void require(bool value, const std::string & message) {
    if (!value) throw std::runtime_error(message);
}

void rejects(const std::function<void()> & action) {
    try { action(); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("Expected invalid argument");
}

std::string environment(const char * name) {
    const auto * value = std::getenv(name);
    return value ? value : "";
}

std::vector<float> probabilities(SpeechClassifier & classifier, const std::vector<float> & audio,
                                  std::size_t frame = frame_samples) {
    std::vector<float> result;
    for (std::size_t offset = 0; offset < audio.size(); offset += frame) {
        result.push_back(classifier.process(audio.data() + offset, std::min(frame, audio.size() - offset)));
    }
    return result;
}

std::size_t confirmed_frames(const std::vector<float> & values) {
    return static_cast<std::size_t>(std::count_if(values.begin(), values.end(),
        [](float probability) { return probability >= speech_threshold; }));
}

std::vector<float> make_noise() {
    std::minstd_rand generator(noise_seed);
    std::uniform_real_distribution<float> distribution(-noise_amplitude, noise_amplitude);
    std::vector<float> samples(capture_sample_rate * fixture_seconds);
    for (auto & sample : samples) sample = distribution(generator);
    return samples;
}

std::vector<float> make_tone() {
    std::vector<float> samples(capture_sample_rate * fixture_seconds);
    for (std::size_t index = 0; index < samples.size(); ++index) {
        samples[index] = static_cast<float>(tone_amplitude * std::sin(circle_radians * tone_frequency * index / capture_sample_rate));
    }
    return samples;
}

void test_validation(SpeechClassifier & classifier) {
    CaptureOptions invalid_preroll;
    invalid_preroll.speech_preroll_ms = -1;
    rejects([&] { TurnDetector detector(invalid_preroll); });
    invalid_preroll.speech_preroll_ms = 5001;
    rejects([&] { TurnDetector detector(invalid_preroll); });
    rejects([&] { classifier.process(nullptr, 1); });
    std::vector<float> oversized(frame_samples + 1, 0);
    rejects([&] { classifier.process(oversized.data(), oversized.size()); });
    const float nan = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { classifier.process(&nan, 1); });
    classifier.reset();
    require(classifier.process(nullptr, 0) == -1, "Reset exposed a stale probability");
    std::vector<float> silence(frame_samples, 0);
    require(classifier.process(silence.data(), silence.size()) == -1, "Partial inference window was zero-padded");
    const auto first = classifier.process(silence.data(), silence.size());
    require(first >= 0 && first <= 1, "A full inference window did not produce a probability");
    require(classifier.process(silence.data(), 1) == first, "Incomplete next window lost the latest probability");
}

void test_non_speech(SpeechClassifier & classifier) {
    const std::vector<std::vector<float>> fixtures{
        std::vector<float>(capture_sample_rate * fixture_seconds, 0), make_noise(), make_tone()};
    for (const auto & audio : fixtures) {
        classifier.reset();
        const auto scores = probabilities(classifier, audio);
        require(confirmed_frames(scores) < minimum_speech_frames, "Sustained silence, random noise, or a tone was classified as speech");
    }
    std::cout << "Silero silence, loud noise, and tonal noise rejection passed\n";
}

void test_speech_and_reset(SpeechClassifier & classifier, const std::string & path) {
    const auto audio = read_audio_file(path, fixture_limit_ms);
    require(!audio.empty(), "Speech classifier fixture is empty");
    classifier.reset();
    const auto first = probabilities(classifier, audio);
    require(confirmed_frames(first) >= minimum_speech_frames, "Real speech failed neural confirmation");
    classifier.reset();
    const auto repeated = probabilities(classifier, audio);
    require(first == repeated, "Reset retained recurrent state from the previous utterance");
    classifier.reset();
    const auto smaller_frames = probabilities(classifier, audio, frame_samples / 2);
    for (std::size_t index = 0; index < first.size(); ++index) {
        const auto corresponding = std::min(index * 2 + 1, smaller_frames.size() - 1);
        require(first[index] == smaller_frames[corresponding], "Frame boundaries changed buffered inference windows");
    }
    std::cout << "Silero real speech: " << confirmed_frames(first) << '/' << first.size()
              << " frames confirmed; reset and frame-boundary invariance passed\n";
}

void feed_capture(DuplexCaptureProcessor & capture, const std::vector<float> & audio,
                  std::size_t & interruptions, std::size_t & completed,
                  std::vector<float> * retained_turn = nullptr) {
    for (std::size_t offset = 0; offset < audio.size(); offset += frame_samples) {
        const auto update = capture.push(audio.data() + offset, std::min(frame_samples, audio.size() - offset));
        if (update.interrupted) ++interruptions;
        if (update.completed) {
            ++completed;
            if (retained_turn) *retained_turn = update.samples;
        }
    }
}

CaptureOptions speech_capture_options(const std::shared_ptr<SpeechClassifier> & classifier) {
    CaptureOptions options;
    options.speech_probability = [classifier](const float * samples, std::size_t count) {
        return classifier->process(samples, count);
    };
    options.speech_probability_reset = [classifier] { classifier->reset(); };
    options.speech_probability_threshold = speech_threshold;
    return options;
}

void test_real_interruption_gate(const std::shared_ptr<SpeechClassifier> & classifier,
                                  const std::string & path) {
    classifier->reset();
    auto options = speech_capture_options(classifier);
    DuplexCaptureProcessor capture(options);
    std::size_t interruptions = 0, completed = 0;
    const std::vector<float> silence(capture_sample_rate * warmup_silence_seconds, 0);
    feed_capture(capture, silence, interruptions, completed);
    capture.set_responding(true);
    feed_capture(capture, make_noise(), interruptions, completed);
    feed_capture(capture, make_tone(), interruptions, completed);
    feed_capture(capture, silence, interruptions, completed);
    require(interruptions == 0 && completed == 0,
            "Real neural VAD let noise interrupt or submit a bogus user turn");
    feed_capture(capture, read_audio_file(path, fixture_limit_ms), interruptions, completed);
    require(interruptions == 1, "Real neural VAD failed to interrupt on a spoken utterance");
    std::cout << "Silero capture integration: noise did not interrupt or submit a turn; real speech interrupted once\n";
}

std::vector<float> quiet_copy(std::vector<float> samples) {
    double maximum_rms = 0;
    for (std::size_t offset = 0; offset < samples.size(); offset += frame_samples) {
        const auto count = std::min(frame_samples, samples.size() - offset);
        double energy = 0;
        for (std::size_t index = 0; index < count; ++index) {
            energy += double(samples[offset + index]) * samples[offset + index];
        }
        maximum_rms = std::max(maximum_rms, std::sqrt(energy / count));
    }
    require(maximum_rms > 0, "The real speech fixture is silent");
    for (auto & sample : samples) sample *= static_cast<float>(quiet_frame_rms / maximum_rms);
    return samples;
}

void test_quiet_speech_capture(const std::shared_ptr<SpeechClassifier> & classifier,
                               const std::vector<float> & quiet, bool interrupting) {
    classifier->reset();
    auto options = speech_capture_options(classifier);
    DuplexCaptureProcessor capture(options);
    std::size_t interruptions = 0, completed = 0;
    std::vector<float> retained;
    feed_capture(capture, std::vector<float>(capture_sample_rate * warmup_silence_seconds, 0), interruptions, completed);
    require(capture.effective_threshold() < quiet_frame_rms,
            "Neural speech confirmation disabled quiet microphone calibration");
    if (interrupting) capture.set_responding(true);
    feed_capture(capture, quiet, interruptions, completed, &retained);
    feed_capture(capture, std::vector<float>(capture_sample_rate * fixture_seconds, 0), interruptions, completed, &retained);
    require(completed == 1 && !retained.empty(), "Real quiet speech was rejected or split into separate turns");
    require(interruptions == (interrupting ? 1 : 0), "Quiet speech interruption did not match response activity");
    require(quiet.size() >= initial_word_samples, "The speech fixture cannot exercise initial-word retention");
    const auto prefix = std::search(retained.begin(), retained.end(), quiet.begin(), quiet.begin() + initial_word_samples);
    if (prefix == retained.end()) {
        std::size_t earliest_retained = quiet.size();
        for (std::size_t offset = 0; offset + frame_samples <= quiet.size(); offset += frame_samples) {
            if (std::search(retained.begin(), retained.end(), quiet.begin() + offset,
                            quiet.begin() + offset + frame_samples) != retained.end()) {
                earliest_retained = offset;
                break;
            }
        }
        std::cerr << "Quiet speech earliest retained fixture PCM: "
                  << earliest_retained * 1000 / capture_sample_rate << " ms; captured "
                  << retained.size() * 1000 / capture_sample_rate << " ms; interrupting=" << interrupting << '\n';
    }
    require(prefix != retained.end(), "Neural VAD latency dropped PCM containing the initial spoken words");
}

void test_quiet_speech(const std::shared_ptr<SpeechClassifier> & classifier, const std::string & path) {
    const auto quiet = quiet_copy(read_audio_file(path, fixture_limit_ms));
    test_quiet_speech_capture(classifier, quiet, false);
    test_quiet_speech_capture(classifier, quiet, true);
    std::cout << "Silero quiet speech: startup and interruption accepted below the old energy threshold; initial-word PCM retained\n";
}
} // namespace

int main() {
    try {
        rejects([] { make_speech_classifier(""); });
        rejects([] { make_speech_classifier("unused.bin", 0); });
        const auto model = environment("CONVERSATION_TEST_VAD");
        if (model.empty()) {
            std::cout << "Silero model tests skipped: set CONVERSATION_TEST_VAD and CONVERSATION_TEST_VAD_AUDIO\n";
            return 0;
        }
        whisper_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
        bool rejected_missing = false;
        try { make_speech_classifier(model + ".missing"); }
        catch (const std::runtime_error &) { rejected_missing = true; }
        require(rejected_missing, "A missing model did not fail explicitly");
        auto classifier = make_speech_classifier(model);
        test_validation(*classifier);
        test_non_speech(*classifier);
        const auto audio = environment("CONVERSATION_TEST_VAD_AUDIO");
        if (!audio.empty()) {
            test_speech_and_reset(*classifier, audio);
            test_real_interruption_gate(classifier, audio);
            test_quiet_speech(classifier, audio);
        }
        std::cout << "Speech classifier tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
