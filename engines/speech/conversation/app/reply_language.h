#pragma once

#include <cstddef>
#include <stdexcept>
#include <string>
#include <utility>

namespace qvac::conversation::app {
inline constexpr std::size_t maximum_reply_language_length = 35;
inline constexpr std::size_t maximum_language_subtag_length = 8;

inline bool language_letter(char value) {
    return (value >= 'a' && value <= 'z') || (value >= 'A' && value <= 'Z');
}

inline std::string lowercase_language(std::string value) {
    for (char & character : value) {
        if (character >= 'A' && character <= 'Z') character += 'a' - 'A';
    }
    return value;
}

inline bool valid_reply_language_tag(const std::string & value) {
    if (value.empty() || value.size() > maximum_reply_language_length) return false;
    const auto separator = value.find('-');
    const auto primary_size = separator == std::string::npos ? value.size() : separator;
    if (primary_size < 2 || primary_size > 3) return false;
    for (std::size_t index = 0; index < primary_size; ++index) {
        if (!language_letter(value[index])) return false;
    }
    auto offset = primary_size;
    while (offset < value.size()) {
        const auto end = value.find('-', ++offset);
        const auto length = (end == std::string::npos ? value.size() : end) - offset;
        if (length < 2 || length > maximum_language_subtag_length) return false;
        for (std::size_t index = offset; index < offset + length; ++index) {
            const auto character = value[index];
            if (!language_letter(character) && !(character >= '0' && character <= '9')) return false;
        }
        offset += length;
    }
    return true;
}

inline std::string normalize_reply_language(const std::string & value) {
    if (value.size() > maximum_reply_language_length) throw std::invalid_argument("Reply language tag is too long");
    const auto normalized = lowercase_language(value);
    if (normalized != "speech" && normalized != "auto" && !valid_reply_language_tag(normalized)) {
        throw std::invalid_argument("Reply language must be speech, auto, or a language tag such as pt or pt-BR");
    }
    return normalized;
}

inline std::string effective_reply_language(const std::string & selection, const std::string & speech_language) {
    const auto normalized = normalize_reply_language(selection);
    if (normalized != "speech") return normalized;
    if (speech_language.size() > maximum_reply_language_length) throw std::invalid_argument("Speech language tag is too long");
    const auto speech = lowercase_language(speech_language);
    if (speech.empty() || speech == "auto" || speech == "na" || speech == "n/a") return "auto";
    if (!valid_reply_language_tag(speech)) throw std::invalid_argument("Speech language must be auto or a language tag such as pt");
    return speech;
}

inline std::string reply_language_name(const std::string & tag) {
    const auto primary = tag.substr(0, tag.find('-'));
    const std::pair<const char *, const char *> names[] = {
        {"en", "English"}, {"pt", "Portuguese"}, {"es", "Spanish"}, {"fr", "French"},
        {"de", "German"}, {"it", "Italian"}, {"zh", "Chinese"}, {"ja", "Japanese"},
        {"ko", "Korean"}, {"ru", "Russian"}, {"hi", "Hindi"}, {"ar", "Arabic"},
        {"nl", "Dutch"}, {"pl", "Polish"}, {"tr", "Turkish"}, {"uk", "Ukrainian"}
    };
    for (const auto & entry : names) {
        if (primary == entry.first) return std::string(entry.second) + " (" + tag + ")";
    }
    return "the language identified by tag " + tag;
}

inline std::string reply_language_policy(const std::string & selection, const std::string & speech_language) {
    const auto language = effective_reply_language(selection, speech_language);
    if (language == "auto") {
        return " Reply language: follow the latest user's message unless they explicitly request another language. "
               "Write the answer itself in that language, without an English preface about language abilities.";
    }
    const auto name = reply_language_name(language);
    return " Reply language: " + name + ". Write every answer in " + name +
           ", including follow-up turns, unless the user explicitly requests another language. "
           "Answer the actual question in the chosen language; do not merely say in English that you can speak it.";
}
} // namespace qvac::conversation::app
