#pragma once

#include "conversation/pipeline.h"
#include <cmath>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace qvac::conversation::app {

inline bool has_word_feedback_evidence(const Audio & audio) {
    constexpr std::size_t milliseconds_per_second = 1000;
    constexpr std::size_t minimum_audio_milliseconds = 400;
    constexpr double minimum_rms = 0.001;
    if (audio.sample_rate <= 0 || audio.samples.size() <
        static_cast<std::size_t>(audio.sample_rate) * minimum_audio_milliseconds / milliseconds_per_second) return false;
    double energy = 0;
    for (const auto sample : audio.samples) {
        if (!std::isfinite(sample)) return false;
        energy += static_cast<double>(sample) * sample;
    }
    return energy >= minimum_rms * minimum_rms * audio.samples.size();
}

namespace word_prefix_detail {
struct Scalar { std::uint32_t value; std::size_t end; };
struct Word { std::u32string normalized; std::size_t end; };

inline Scalar decode(const std::string & text, std::size_t begin) {
    const auto lead = static_cast<unsigned char>(text[begin]);
    const std::size_t width = lead < 0x80 ? 1 : lead >= 0xc2 && lead < 0xe0 ? 2 :
        lead >= 0xe0 && lead < 0xf0 ? 3 : lead >= 0xf0 && lead < 0xf5 ? 4 : 0;
    if (!width || begin + width > text.size()) return {0, begin + 1};
    std::uint32_t value = lead & (width == 1 ? 0x7f : width == 2 ? 0x1f : width == 3 ? 0x0f : 0x07);
    for (std::size_t index = 1; index < width; ++index) {
        const auto next = static_cast<unsigned char>(text[begin + index]);
        if ((next & 0xc0) != 0x80) return {0, begin + 1};
        value = (value << 6) | (next & 0x3f);
    }
    constexpr std::uint32_t minimum[] = {0, 0, 0x80, 0x800, 0x10000};
    if (value < minimum[width] || value > 0x10ffff || (value >= 0xd800 && value <= 0xdfff)) return {0, begin + 1};
    return {value, begin + width};
}

inline std::uint32_t fold(std::uint32_t value) {
    if (value >= 'A' && value <= 'Z') value += 'a' - 'A';
    if ((value >= 0xc0 && value <= 0xd6) || (value >= 0xd8 && value <= 0xde)) value += 0x20;
    if (value >= 0x410 && value <= 0x42f) value += 0x20;
    switch (value) {
        case 0xe0: case 0xe1: case 0xe2: case 0xe3: case 0xe4: case 0xe5: return 'a';
        case 0xe7: return 'c';
        case 0xe8: case 0xe9: case 0xea: case 0xeb: return 'e';
        case 0xec: case 0xed: case 0xee: case 0xef: return 'i';
        case 0xf1: return 'n';
        case 0xf2: case 0xf3: case 0xf4: case 0xf5: case 0xf6: return 'o';
        case 0xf9: case 0xfa: case 0xfb: case 0xfc: return 'u';
        default: return value;
    }
}

inline bool is_word(std::uint32_t value) {
    if (value < 0x80) return (value >= 'a' && value <= 'z') || (value >= '0' && value <= '9');
    return value != 0x85 && value != 0xa0 && value >= 0xc0 &&
        !(value >= 0x2000 && value <= 0x303f) && !(value >= 0xfe00 && value <= 0xfe0f) && value < 0x1f000;
}

inline std::vector<Word> words(const std::string & text) {
    std::vector<Word> result;
    Word current;
    for (std::size_t offset = 0; offset < text.size();) {
        const auto scalar = decode(text, offset);
        offset = scalar.end;
        const auto value = fold(scalar.value);
        if (value >= 0x300 && value <= 0x36f) { if (!current.normalized.empty()) current.end = offset; continue; }
        if (value == '\'' || value == 0x2019) { if (!current.normalized.empty()) current.end = offset; continue; }
        if (is_word(value)) {
            current.normalized += static_cast<char32_t>(value);
            current.end = offset;
        } else if (!current.normalized.empty()) {
            result.push_back(std::move(current));
            current = {};
        }
    }
    if (!current.normalized.empty()) result.push_back(std::move(current));
    return result;
}

inline bool valid_text(const std::string & text) {
    for (std::size_t offset = 0; offset < text.size();) {
        const auto scalar = decode(text, offset);
        if (!scalar.value) return false;
        offset = scalar.end;
    }
    return true;
}
} // namespace word_prefix_detail

// ASR may complete a cut-off last word. Hold back the final matching word even
// when it is spelled out; this confirms a conservative prefix, not timestamps.
inline std::size_t confirmed_word_prefix(const std::string & original, const std::string & transcript) {
    constexpr std::size_t minimum_words = 2;
    constexpr std::size_t minimum_characters = 6;
    if (!word_prefix_detail::valid_text(original) || !word_prefix_detail::valid_text(transcript)) return 0;
    const auto expected = word_prefix_detail::words(original);
    const auto recognized = word_prefix_detail::words(transcript);
    if (recognized.size() > expected.size()) return 0;
    std::size_t matched = 0, characters = 0;
    while (matched < recognized.size()) {
        const auto & actual = recognized[matched].normalized;
        const auto & wanted = expected[matched].normalized;
        if (actual != wanted) {
            if (matched + 1 != recognized.size() || actual.size() >= wanted.size() || wanted.compare(0, actual.size(), actual) != 0) return 0;
            break;
        }
        characters += actual.size();
        ++matched;
    }
    return matched >= minimum_words && characters >= minimum_characters ? expected[matched - 2].end : 0;
}
} // namespace qvac::conversation::app
