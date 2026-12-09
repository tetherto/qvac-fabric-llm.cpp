#pragma once

#include <algorithm>
#include <cctype>
#include <string>

namespace qvac::conversation::detail {

inline constexpr auto active_interjection_acknowledgement =
    "Yes, I can join in with a thought, question, or perspective while you speak.";
inline constexpr const char * unsupported_speech_denials[] = {
    "i don't have the ability to interrupt your speech", "i do not have the ability to interrupt your speech",
    "i don't have the ability to interrupt you", "i do not have the ability to interrupt you",
    "i can't interrupt your speech", "i cannot interrupt your speech",
    "i can't interrupt you", "i cannot interrupt you",
    "i can't interrupt.", "i cannot interrupt.",
    "i can't interrupt while you", "i cannot interrupt while you",
    "i am unable to interrupt your speech", "i'm unable to interrupt your speech"
};
inline constexpr const char * historical_or_conditional_contexts[] = {
    "previously", "earlier", "i said", "if disabled", "when disabled", "but now", "now i can"
};

inline std::string normalize_capability_text(std::string text) {
    constexpr auto apostrophe = "\xe2\x80\x99";
    constexpr std::size_t apostrophe_bytes = 3;
    for (auto position = text.find(apostrophe); position != std::string::npos; position = text.find(apostrophe, position)) {
        text.replace(position, apostrophe_bytes, "'");
    }
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char c) { return std::tolower(c); });
    return text;
}

inline bool denies_active_interjection(const std::string & text) {
    const auto normalized = normalize_capability_text(text);
    if (normalized.find('"') != std::string::npos) return false;
    for (const auto * context : historical_or_conditional_contexts) {
        if (normalized.find(context) != std::string::npos) return false;
    }
    for (const auto * denial : unsupported_speech_denials) {
        const auto length = std::char_traits<char>::length(denial);
        for (auto position = normalized.find(denial); position != std::string::npos;
             position = normalized.find(denial, position + length)) {
            const auto end = position + length;
            const bool begins_word = position == 0 || !std::isalnum(static_cast<unsigned char>(normalized[position - 1]));
            const bool ends_word = end == normalized.size() || !std::isalnum(static_cast<unsigned char>(normalized[end]));
            if (begins_word && ends_word) return true;
        }
    }
    return false;
}

} // namespace qvac::conversation::detail
