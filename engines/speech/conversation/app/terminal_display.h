#pragma once

#include <cstddef>
#include <string>

namespace qvac::conversation::app {
namespace native_display_detail {
constexpr char hexadecimal[] = "0123456789abcdef";

inline void append_control_escape(std::string & result, unsigned char value) {
    result += "\\x";
    result += hexadecimal[value >> 4];
    result += hexadecimal[value & 0x0f];
}

inline std::size_t utf8_sequence_size(const std::string & text, std::size_t offset) {
    const auto lead = static_cast<unsigned char>(text[offset]);
    const std::size_t size = lead >= 0xc2 && lead <= 0xdf ? 2 :
        lead >= 0xe0 && lead <= 0xef ? 3 : lead >= 0xf0 && lead <= 0xf4 ? 4 : 0;
    if (!size || text.size() - offset < size) return 0;
    for (std::size_t index = 1; index < size; ++index) {
        if ((static_cast<unsigned char>(text[offset + index]) & 0xc0) != 0x80) return 0;
    }
    const auto second = static_cast<unsigned char>(text[offset + 1]);
    if ((lead == 0xe0 && second < 0xa0) || (lead == 0xed && second >= 0xa0) ||
        (lead == 0xf0 && second < 0x90) || (lead == 0xf4 && second >= 0x90)) return 0;
    return size;
}
}

inline std::string escape_terminal_text(const std::string & text) {
    std::string result;
    result.reserve(text.size());
    for (std::size_t index = 0; index < text.size();) {
        const auto value = static_cast<unsigned char>(text[index]);
        const auto sequence = native_display_detail::utf8_sequence_size(text, index);
        if (sequence) {
            const auto second = static_cast<unsigned char>(text[index + 1]);
            if (value == 0xc2 && second <= 0x9f) native_display_detail::append_control_escape(result, second);
            else result.append(text, index, sequence);
            index += sequence;
        } else {
            if ((value < 0x20 && value != '\n') || value == 0x7f || value >= 0x80) {
                native_display_detail::append_control_escape(result, value);
            } else result += static_cast<char>(value);
            ++index;
        }
    }
    return result;
}
} // namespace qvac::conversation::app
