#include "speech_text.h"
#include "emoji_ranges.h"

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string_view>
#include <vector>

namespace qvac::conversation::detail {
namespace {
constexpr std::uint32_t text_presentation = 0xFE0E;
constexpr std::uint32_t emoji_presentation = 0xFE0F;
constexpr std::uint32_t zero_width_joiner = 0x200D;
constexpr std::uint32_t combining_keycap = 0x20E3;
constexpr std::uint32_t first_skin_tone = 0x1F3FB;
constexpr std::uint32_t last_skin_tone = 0x1F3FF;
constexpr std::uint32_t first_tag_character = 0xE0020;
constexpr std::uint32_t last_tag_character = 0xE007F;
constexpr std::string_view phrase_closing_punctuation = ".,!?;:)]}";
constexpr std::string_view silent_punctuation = ".,!?;:\"'()[]{}";

struct Scalar {
    std::uint32_t value;
    std::size_t begin;
    std::size_t width;
    bool valid;
};

template<std::size_t count>
bool in_ranges(std::uint32_t value, const unicode_emoji::CodepointRange (&ranges)[count]) {
    const auto found = std::lower_bound(std::begin(ranges), std::end(ranges), value,
        [](const auto & range, std::uint32_t point) { return range.last < point; });
    return found != std::end(ranges) && found->first <= value;
}

std::size_t utf8_width(unsigned char lead) {
    if (lead < 0x80) return 1;
    if (lead >= 0xC2 && lead <= 0xDF) return 2;
    if (lead >= 0xE0 && lead <= 0xEF) return 3;
    if (lead >= 0xF0 && lead <= 0xF4) return 4;
    return 0;
}

Scalar decode_scalar(const std::string & text, std::size_t offset) {
    const auto lead = static_cast<unsigned char>(text[offset]);
    const auto width = utf8_width(lead);
    const Scalar invalid{0, offset, 1, false};
    if (!width || width > text.size() - offset) return invalid;
    if (width == 1) return {lead, offset, width, true};
    std::uint32_t value = lead & ((1u << (7 - width)) - 1);
    for (std::size_t index = 1; index < width; ++index) {
        const auto next = static_cast<unsigned char>(text[offset + index]);
        if ((next & 0xC0) != 0x80) return invalid;
        value = (value << 6) | (next & 0x3F);
    }
    constexpr std::uint32_t minimum[] = {0, 0, 0x80, 0x800, 0x10000};
    if (value < minimum[width] || value > 0x10FFFF || (value >= 0xD800 && value <= 0xDFFF)) return invalid;
    return {value, offset, width, true};
}

std::vector<Scalar> decode_text(const std::string & text) {
    std::vector<Scalar> scalars;
    for (std::size_t offset = 0; offset < text.size();) {
        const auto scalar = decode_scalar(text, offset);
        scalars.push_back(scalar);
        offset += scalar.width;
    }
    return scalars;
}

std::uint32_t point_at(const std::vector<Scalar> & text, std::size_t index) {
    return index < text.size() && text[index].valid ? text[index].value : 0;
}

bool is_keycap_base(std::uint32_t value) {
    return value == '#' || value == '*' || (value >= '0' && value <= '9');
}

std::size_t keycap_end(const std::vector<Scalar> & text, std::size_t offset) {
    if (!is_keycap_base(point_at(text, offset))) return offset;
    auto end = offset + 1;
    if (point_at(text, end) == emoji_presentation) ++end;
    return point_at(text, end) == combining_keycap ? end + 1 : offset;
}

bool is_skin_tone(std::uint32_t value) {
    return value >= first_skin_tone && value <= last_skin_tone;
}

bool is_emoji_decoration(std::uint32_t value) {
    return value == emoji_presentation || value == text_presentation || is_skin_tone(value) ||
           (value >= first_tag_character && value <= last_tag_character);
}

bool is_joined_emoji(std::uint32_t value) {
    return !is_keycap_base(value) && in_ranges(value, unicode_emoji::emoji);
}

char arithmetic_symbol(const std::vector<Scalar> & text, std::size_t offset) {
    const auto next = point_at(text, offset + 1);
    if (next == text_presentation) return 0;
    switch (point_at(text, offset)) {
        case 0x2795: return '+';
        case 0x2796: return '-';
        case 0x2797: return '/';
        case 0x1F7F0: return '=';
        case 0x2716: return next == emoji_presentation ? '*' : 0;
        default: return 0;
    }
}

bool is_common_bare_emoji(std::uint32_t value) {
    return value == 0x2639 || value == 0x263A || value == 0x2665 || value == 0x2763 || value == 0x2764;
}

bool starts_emoji(const std::vector<Scalar> & text, std::size_t offset) {
    const auto value = point_at(text, offset);
    const auto next = point_at(text, offset + 1);
    if (next == text_presentation || is_keycap_base(value)) return false;
    if (in_ranges(value, unicode_emoji::emoji_presentation) || is_common_bare_emoji(value)) return true;
    if (!in_ranges(value, unicode_emoji::emoji)) return false;
    return next == emoji_presentation || is_skin_tone(next) ||
           (next == zero_width_joiner && is_joined_emoji(point_at(text, offset + 2)));
}

std::size_t emoji_end(const std::vector<Scalar> & text, std::size_t offset) {
    auto end = offset + 1;
    while (end < text.size()) {
        const auto value = point_at(text, end);
        if (is_emoji_decoration(value)) {
            ++end;
        } else if (value == zero_width_joiner) {
            ++end;
            if (!is_joined_emoji(point_at(text, end))) break;
            ++end;
        } else {
            break;
        }
    }
    return end;
}

bool is_whitespace(std::uint32_t value) {
    return value == ' ' || (value >= '\t' && value <= '\r') || value == 0x85 || value == 0xA0 ||
           value == 0x1680 || (value >= 0x2000 && value <= 0x200A) || value == 0x2028 ||
           value == 0x2029 || value == 0x202F || value == 0x205F || value == 0x3000;
}

bool closes_phrase(std::uint32_t value) {
    return value < 0x80 && phrase_closing_punctuation.find(static_cast<char>(value)) != std::string_view::npos;
}

bool is_punctuation_residue(std::uint32_t value) {
    return value == 0x2026 || (value < 0x80 && silent_punctuation.find(static_cast<char>(value)) != std::string_view::npos);
}

std::string clean_spacing(const std::string & text, bool discard_punctuation_residue) {
    std::string result;
    bool pending_space = false;
    bool only_punctuation = true;
    for (const auto & scalar : decode_text(text)) {
        if (is_whitespace(scalar.value)) {
            pending_space = !result.empty();
            continue;
        }
        if (pending_space && !closes_phrase(scalar.value)) result += ' ';
        pending_space = false;
        result.append(text, scalar.begin, scalar.width);
        only_punctuation = only_punctuation && is_punctuation_residue(scalar.value);
    }
    return discard_punctuation_residue && only_punctuation ? std::string{} : result;
}

bool is_numeric_power(const std::string & text, std::size_t begin, std::size_t end) {
    const auto is_digit = [](char value) { return value >= '0' && value <= '9'; };
    if (!begin || !is_digit(text[begin - 1])) return false;
    if (end < text.size() && (text[end] == '+' || text[end] == '-')) ++end;
    return end < text.size() && is_digit(text[end]);
}

std::string remove_bold_markers(const std::string & text) {
    constexpr char emphasis_marker = '*';
    constexpr std::size_t minimum_bold_markers = 2;
    std::string result;
    bool removed = false;
    for (std::size_t offset = 0; offset < text.size();) {
        if (text[offset] != emphasis_marker) {
            result += text[offset++];
            continue;
        }
        auto end = text.find_first_not_of(emphasis_marker, offset);
        if (end == std::string::npos) end = text.size();
        if (end - offset < minimum_bold_markers || is_numeric_power(text, offset, end)) {
            result.append(text, offset, end - offset);
        } else removed = true;
        offset = end;
    }
    return removed ? clean_spacing(result, true) : result;
}
} // namespace

std::string speech_text(const std::string & text) {
    const auto scalars = decode_text(text);
    std::string result;
    bool changed = false;
    bool removed_emoji = false;
    for (std::size_t offset = 0; offset < scalars.size();) {
        const auto & scalar = scalars[offset];
        const auto keycap = keycap_end(scalars, offset);
        const auto arithmetic = arithmetic_symbol(scalars, offset);
        if (arithmetic) {
            result += arithmetic;
            offset += point_at(scalars, offset + 1) == emoji_presentation ? 2 : 1;
            changed = true;
        } else if (!scalar.valid || starts_emoji(scalars, offset)) {
            removed_emoji = removed_emoji || scalar.valid;
            offset = scalar.valid ? emoji_end(scalars, offset) : offset + 1;
            result += ' ';
            changed = true;
        } else if (keycap != offset) {
            result.append(text, scalar.begin, scalar.width);
            result += ' ';
            offset = keycap;
            changed = true;
        } else {
            result.append(text, scalar.begin, scalar.width);
            ++offset;
        }
    }
    return remove_bold_markers(changed ? clean_spacing(result, removed_emoji) : text);
}
} // namespace qvac::conversation::detail
