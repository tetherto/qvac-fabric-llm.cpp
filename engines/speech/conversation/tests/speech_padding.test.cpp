#include "speech_padding.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <functional>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace qvac::conversation::detail;

namespace {
constexpr int test_sample_rate = 24000;
constexpr int long_padding_ms = 600;
constexpr int speech_ms = 300;
constexpr float speech_amplitude = 0.1f;
constexpr float quiet_amplitude = 0.0001f;
constexpr int internal_pause_ms = 900;
constexpr int quiet_lead_ms = 60;
constexpr int quiet_tail_ms = 100;

void require(bool value, const char * message) {
    if (!value) throw std::runtime_error(message);
}

void rejects(const std::function<void()> & action) {
    try { action(); }
    catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("Expected invalid_argument");
}

std::size_t samples_for_ms(int milliseconds, int rate = test_sample_rate) {
    return static_cast<std::size_t>(rate) * milliseconds / padding_milliseconds_per_second;
}

void append_audio(std::vector<float> & audio, int milliseconds, float amplitude,
                   int rate = test_sample_rate) {
    const auto count = samples_for_ms(milliseconds, rate);
    for (std::size_t index = 0; index < count; ++index) {
        audio.push_back(index % 2 ? -amplitude : amplitude);
    }
}

std::vector<float> padded_speech(int rate = test_sample_rate) {
    std::vector<float> audio;
    append_audio(audio, long_padding_ms, 0, rate);
    append_audio(audio, speech_ms, speech_amplitude, rate);
    append_audio(audio, long_padding_ms, 0, rate);
    return audio;
}

void test_defaults_and_sample_rates() {
    const SpeechPaddingConfig config;
    require(config.trim_silence && config.leading_silence_ms == 80 && config.trailing_silence_ms == 120,
            "Speech padding defaults changed unexpectedly");
    const std::array<int, 5> rates{8000, 24000, 44100, 48000, 192000};
    for (const auto rate : rates) {
        const auto audio = padded_speech(rate);
        const auto range = find_speech_range(audio.data(), audio.size(), rate);
        require(range.begin == samples_for_ms(long_padding_ms - config.leading_silence_ms, rate),
                "Leading padding was not reduced to its configured margin");
        require(range.end == samples_for_ms(long_padding_ms + speech_ms + config.trailing_silence_ms, rate),
                "Trailing padding was not reduced to its configured margin");
        const auto speech_begin = samples_for_ms(long_padding_ms, rate);
        const auto speech_end = samples_for_ms(long_padding_ms + speech_ms, rate);
        require(range.begin <= speech_begin && range.end >= speech_end, "Edge trim removed active speech");
    }
}

void test_internal_pauses_and_quiet_phonemes() {
    std::vector<float> audio;
    append_audio(audio, long_padding_ms, 0);
    append_audio(audio, quiet_lead_ms, quiet_amplitude);
    append_audio(audio, speech_ms, speech_amplitude);
    append_audio(audio, internal_pause_ms, 0);
    append_audio(audio, speech_ms, speech_amplitude);
    append_audio(audio, quiet_tail_ms, quiet_amplitude);
    append_audio(audio, long_padding_ms, 0);
    const auto original = audio;
    const auto range = find_speech_range(audio.data(), audio.size(), test_sample_rate);
    require(audio == original, "Padding trim mutated the input waveform");
    require(range.begin <= samples_for_ms(long_padding_ms) &&
            range.end >= samples_for_ms(long_padding_ms + quiet_lead_ms + 2 * speech_ms + internal_pause_ms + quiet_tail_ms),
            "Quiet initial or final phonemes were clipped despite protective margins");
    const auto pause_begin = samples_for_ms(long_padding_ms + quiet_lead_ms + speech_ms);
    require(range.begin < pause_begin && range.end > pause_begin + samples_for_ms(internal_pause_ms),
            "Internal sentence pause was removed");
    const std::vector<float> kept(audio.begin() + range.begin, audio.begin() + range.end);
    require(std::equal(kept.begin(), kept.end(), original.begin() + range.begin),
            "Retained waveform was not a bit-exact contiguous view");
}

void test_quiet_voice_and_short_audio() {
    auto quiet = padded_speech();
    constexpr float quiet_voice_scale = 0.0001f;
    for (auto & sample : quiet) sample *= quiet_voice_scale;
    const auto quiet_range = find_speech_range(quiet.data(), quiet.size(), test_sample_rate);
    require(quiet_range.begin <= samples_for_ms(long_padding_ms) &&
            quiet_range.end >= samples_for_ms(long_padding_ms + speech_ms),
            "Relative RMS threshold dropped a quiet voice");
    const std::array<float, 3> short_audio{0, speech_amplitude, 0};
    const auto short_range = find_speech_range(short_audio.data(), short_audio.size(), test_sample_rate);
    require(short_range.begin == 0 && short_range.end == short_audio.size(), "Short speech was dropped");
    const std::vector<float> uniformly_quiet(17, quiet_amplitude);
    const auto quiet_only = find_speech_range(uniformly_quiet.data(), uniformly_quiet.size(), test_sample_rate);
    require(quiet_only.begin == 0 && quiet_only.end == uniformly_quiet.size(),
            "Quiet-only audio was erased instead of conservatively preserved");
}

void test_disabled_empty_zero_and_partial_windows() {
    const auto audio = padded_speech();
    SpeechPaddingConfig disabled;
    disabled.trim_silence = false;
    const auto untouched = find_speech_range(audio.data(), audio.size(), test_sample_rate, disabled);
    require(untouched.begin == 0 && untouched.end == audio.size(), "Disabling trimming changed PCM bounds");
    const auto empty = find_speech_range(nullptr, 0, test_sample_rate);
    require(empty.begin == 0 && empty.end == 0, "Empty PCM produced speech");
    const std::vector<float> silence(samples_for_ms(long_padding_ms), 0);
    const auto silent_range = find_speech_range(silence.data(), silence.size(), test_sample_rate);
    require(silent_range.begin == 0 && silent_range.end == 0, "Digital silence was forwarded as a speech segment");
    std::vector<float> partial(samples_for_ms(long_padding_ms), 0);
    partial.push_back(speech_amplitude);
    const auto partial_range = find_speech_range(partial.data(), partial.size(), test_sample_rate);
    require(partial_range.end == partial.size() && partial_range.begin < partial.size(),
            "The final partial RMS window lost speech");
    const auto repeated = find_speech_range(audio.data(), audio.size(), test_sample_rate);
    require(repeated.begin == samples_for_ms(long_padding_ms - SpeechPaddingConfig{}.leading_silence_ms),
            "A preceding silent or partial call leaked state into subsequent speech");
}

void test_custom_margins_and_invalid_inputs() {
    const auto audio = padded_speech();
    SpeechPaddingConfig config;
    config.leading_silence_ms = 0;
    config.trailing_silence_ms = 0;
    const auto range = find_speech_range(audio.data(), audio.size(), test_sample_rate, config);
    require(range.begin == samples_for_ms(long_padding_ms) &&
            range.end == samples_for_ms(long_padding_ms + speech_ms), "Custom zero margins were ignored");
    config.leading_silence_ms = -1;
    rejects([&] { validate_speech_padding(config); });
    config.leading_silence_ms = 0;
    config.trailing_silence_ms = maximum_speech_padding_ms + 1;
    rejects([&] { validate_speech_padding(config); });
    config.trailing_silence_ms = 0;
    config.silence_rms = std::numeric_limits<float>::quiet_NaN();
    rejects([&] { validate_speech_padding(config); });
    config.silence_rms = 0;
    rejects([&] { validate_speech_padding(config); });
    rejects([&] { find_speech_range(nullptr, 1, test_sample_rate); });
    rejects([&] { find_speech_range(audio.data(), audio.size(), minimum_padding_sample_rate - 1); });
    const float invalid = std::numeric_limits<float>::infinity();
    rejects([&] { find_speech_range(&invalid, 1, test_sample_rate); });
}
} // namespace

int main() {
    try {
        test_defaults_and_sample_rates();
        test_internal_pauses_and_quiet_phonemes();
        test_quiet_voice_and_short_audio();
        test_disabled_empty_zero_and_partial_windows();
        test_custom_margins_and_invalid_inputs();
        std::cout << "Speech padding tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
