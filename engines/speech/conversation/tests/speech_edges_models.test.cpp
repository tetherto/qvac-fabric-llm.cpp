#include "conversation/adapters.h"
#include "tts-cpp/supertonic/engine.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac::conversation;

namespace {
constexpr int analysis_window_ms = 10;
constexpr int milliseconds_per_second = 1000;
constexpr float measurement_rms = 0.00316227766f;
constexpr double maximum_boundary_ms = 260;
constexpr double minimum_excess_padding_ms = 400;
constexpr auto first_sentence =
    "This process ensures that all participants have access to an accurate record of every transaction made on the network.";
constexpr auto second_sentence = "Everyone can verify it.";

struct Samples {
    std::vector<float> pcm;
    int rate = 0;
};

struct AudibleRange {
    std::size_t begin = 0;
    std::size_t end = 0;
};

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

double milliseconds(std::size_t samples, int rate) {
    return static_cast<double>(samples) * milliseconds_per_second / rate;
}

AudibleRange audible_range(const Samples & audio) {
    const auto window = static_cast<std::size_t>(audio.rate) * analysis_window_ms / milliseconds_per_second;
    AudibleRange range{audio.pcm.size(), 0};
    for (std::size_t offset = 0; offset < audio.pcm.size(); offset += window) {
        const auto count = std::min(window, audio.pcm.size() - offset);
        double energy = 0;
        for (std::size_t index = 0; index < count; ++index) {
            const auto sample = static_cast<double>(audio.pcm[offset + index]);
            energy += sample * sample;
        }
        if (std::sqrt(energy / count) >= measurement_rms) {
            range.begin = std::min(range.begin, offset);
            range.end = offset + count;
        }
    }
    require(range.begin < range.end, "Supertonic edge fixture contained no audible speech");
    return range;
}

std::vector<Samples> synthesize_raw(const std::string & path) {
    const SynthesizerConfig defaults;
    tts_cpp::supertonic::EngineOptions options;
    options.model_gguf_path = path;
    options.n_threads = defaults.threads;
    options.output_sample_rate = defaults.sample_rate;
    options.seed = defaults.seed;
    tts_cpp::supertonic::Engine engine(options);
    std::vector<Samples> result;
    for (const auto * text : {first_sentence, second_sentence}) {
        auto generated = engine.synthesize_segment(text);
        result.push_back({std::move(generated.pcm), generated.sample_rate});
    }
    engine.release_thread_resources();
    return result;
}

std::vector<Samples> synthesize_conversation(const std::string & path, bool trim) {
    SynthesizerConfig config;
    config.model_path = path;
    config.trim_silence = trim;
    auto synthesizer = make_synthesizer(config);
    std::vector<Samples> result;
    for (const auto * text : {first_sentence, second_sentence}) {
        Samples audio;
        Cancellation cancellation;
        synthesizer->synthesize({text}, [&](const float * pcm, std::size_t count, int rate) {
            require(audio.rate == 0 || audio.rate == rate, "Supertonic changed rate within a segment");
            audio.rate = rate;
            audio.pcm.insert(audio.pcm.end(), pcm, pcm + count);
            return true;
        }, cancellation);
        require(!cancellation.cancelled() && !audio.pcm.empty(), "Conversation edge fixture emitted no PCM");
        result.push_back(std::move(audio));
    }
    synthesizer->release_thread_resources();
    return result;
}

void assert_speech_preserved(const Samples & raw, const Samples & trimmed, const SynthesizerConfig & config) {
    require(raw.rate == trimmed.rate, "Edge trimming changed the sample rate");
    const auto start = std::search(raw.pcm.begin(), raw.pcm.end(), trimmed.pcm.begin(), trimmed.pcm.end());
    require(start != raw.pcm.end(), "Edge trimming changed speech PCM or removed an internal pause");
    const auto retained_begin = static_cast<std::size_t>(start - raw.pcm.begin());
    const auto retained_end = retained_begin + trimmed.pcm.size();
    const auto audible = audible_range(raw);
    const auto leading = static_cast<std::size_t>(config.leading_silence_ms) * raw.rate / milliseconds_per_second;
    const auto trailing = static_cast<std::size_t>(config.trailing_silence_ms) * raw.rate / milliseconds_per_second;
    const auto required_begin = audible.begin > leading ? audible.begin - leading : 0;
    const auto required_end = std::min(raw.pcm.size(), audible.end + trailing);
    require(retained_begin <= required_begin && retained_end >= required_end,
            "Edge trimming cut audible speech or its configured protection margin");
}

double boundary_quiet_ms(const std::vector<Samples> & audio) {
    const auto first = audible_range(audio[0]);
    const auto second = audible_range(audio[1]);
    return milliseconds(audio[0].pcm.size() - first.end, audio[0].rate) +
           milliseconds(second.begin, audio[1].rate);
}

void write_wave(const std::filesystem::path & path, const std::vector<Samples> & segments) {
    std::ofstream output(path, std::ios::binary);
    require(static_cast<bool>(output), "Could not create speech-edge audio artifact");
    const auto rate = static_cast<std::uint32_t>(segments.front().rate);
    std::uint32_t bytes = 0;
    for (const auto & segment : segments) {
        require(segment.rate == static_cast<int>(rate), "Artifact segments have different sample rates");
        bytes += static_cast<std::uint32_t>(segment.pcm.size() * sizeof(float));
    }
    const std::uint32_t riff_size = bytes + 36, format_size = 16;
    const std::uint16_t format = 3, channels = 1, alignment = sizeof(float), bits = 32;
    const std::uint32_t byte_rate = rate * alignment;
    const auto put = [&](const auto & value) { output.write(reinterpret_cast<const char *>(&value), sizeof(value)); };
    output.write("RIFF", 4); put(riff_size); output.write("WAVEfmt ", 8); put(format_size);
    put(format); put(channels); put(rate); put(byte_rate); put(alignment); put(bits);
    output.write("data", 4); put(bytes);
    for (const auto & segment : segments) {
        output.write(reinterpret_cast<const char *>(segment.pcm.data()),
                     static_cast<std::streamsize>(segment.pcm.size() * sizeof(float)));
    }
    require(static_cast<bool>(output), "Could not write speech-edge audio artifact");
}

void save_artifacts(const std::vector<Samples> & raw, const std::vector<Samples> & trimmed) {
    const char * directory = std::getenv("CONVERSATION_TEST_SPEECH_EDGE_DIR");
    if (!directory || !*directory) return;
    const std::filesystem::path path(directory);
    std::filesystem::create_directories(path);
    write_wave(path / "sentence-boundary-before.wav", raw);
    write_wave(path / "sentence-boundary-after.wav", trimmed);
}

void test_sentence_boundary_padding(const std::string & path) {
    const SynthesizerConfig defaults;
    require(defaults.trim_silence, "Conversation edge trimming must be enabled by default");
    const auto raw = synthesize_raw(path);
    const auto trimmed = synthesize_conversation(path, true);
    const auto untrimmed = synthesize_conversation(path, false);
    for (std::size_t index = 0; index < raw.size(); ++index) {
        require(raw[index].rate == untrimmed[index].rate && raw[index].pcm == untrimmed[index].pcm,
                "Disabling trimming did not restore the native model output exactly");
        assert_speech_preserved(raw[index], trimmed[index], defaults);
    }
    const auto raw_gap = boundary_quiet_ms(raw);
    const auto trimmed_gap = boundary_quiet_ms(trimmed);
    require(trimmed_gap <= maximum_boundary_ms, "Excessive silence remains between prepared sentences");
    require(raw_gap - trimmed_gap >= minimum_excess_padding_ms,
            "Supertonic's generated sentence padding was not substantially reduced");
    save_artifacts(raw, trimmed);
    std::cout << "Real Supertonic sentence boundary: " << raw_gap << " ms quiet before, "
              << trimmed_gap << " ms after; speech PCM and internal pauses preserved exactly\n";
}
}

int main() {
    try {
        const char * path = std::getenv("CONVERSATION_TEST_SUPERTONIC");
        if (!path || !*path) {
            std::cout << "Real speech-edge model tests skipped: set CONVERSATION_TEST_SUPERTONIC\n";
            return 0;
        }
        configure_runtime_logging(false);
        test_sentence_boundary_padding(path);
    } catch (const std::exception & error) {
        std::cerr << "Speech-edge regression failed: " << error.what() << '\n';
        return 1;
    }
}
