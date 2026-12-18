#pragma once

#include "interjection_handoff.h"

#include <algorithm>
#include <cctype>
#include <string>

namespace qvac::conversation::detail {

inline std::string after_correction_instruction(const std::string & sentence) {
    const auto preference = sentence_preference(sentence);
    if (!preference) return sentence;
    if (preference->mode != InterjectionPreference::corrections_only) return {};
    const auto normalized = normalize_capability_text(sentence);
    auto end = std::string::npos;
    auto first_marker = std::string::npos;
    for (const auto * marker : {"wrong", "incorrect", "mistakes", "mistake", "errors", "error"}) {
        const auto position = normalized.find(marker);
        if (position != std::string::npos && (first_marker == std::string::npos || position < first_marker)) {
            first_marker = position;
            end = position + std::char_traits<char>::length(marker);
        }
    }
    if (end == std::string::npos) {
        constexpr auto request = "correct me";
        const auto position = normalized.find(request);
        if (position == std::string::npos) return {};
        end = position + std::char_traits<char>::length(request);
    }
    return normalized.substr(end);
}

inline bool contains_assertion_predicate(const std::string & sentence) {
    if (sentence.find('=') != std::string::npos) return true;
    const auto words = " " + preference_words(sentence) + " ";
    for (const auto * predicate : {" is ", " are ", " was ", " were ", " equals ", " means ", " has ", " have ",
                                  " exists ", " created ", " started ", " contains ", " causes ", " orbits "}) {
        if (words.find(predicate) != std::string::npos) return true;
    }
    return false;
}

inline std::string after_continuation_announcement(const std::string & sentence) {
    const auto normalized = normalize_capability_text(sentence);
    std::size_t end = std::string::npos;
    std::size_t last_announcement = 0;
    for (const auto * phrase : {"i'll start", "i will start", "let me start", "i'll continue", "i will continue", "let me continue"}) {
        const auto position = normalized.rfind(phrase);
        if (position != std::string::npos && (end == std::string::npos || position > last_announcement)) {
            last_announcement = position;
            end = position + std::char_traits<char>::length(phrase);
        }
    }
    if (end == std::string::npos) return sentence;
    const auto remainder = normalized.substr(end);
    return contains_assertion_predicate(remainder) ? remainder : std::string{};
}

inline std::string correction_sentence(const std::string & sentence) {
    auto result = after_continuation_announcement(after_correction_instruction(sentence));
    if (sentence_reply_intent(result) == ReplyIntent::request_reply) return {};
    const auto words = preference_words(result);
    for (const auto * acknowledgement : {"", "okay", "ok", "right", "all right", "alright", "hello", "hi", "hey",
                                       "while i am speaking", "while i m speaking", "while speaking", "during my explanation"}) {
        if (words == acknowledgement) return {};
    }
    return result;
}

inline std::string current_correction_material(const std::string & transcript) {
    std::string result;
    std::size_t begin = 0;
    for (std::size_t index = 0; index <= transcript.size(); ++index) {
        if (index < transcript.size() && transcript[index] != '.' && transcript[index] != '?' && transcript[index] != '!' && transcript[index] != '\n') continue;
        if (index && index + 1 < transcript.size() && transcript[index] == '.' &&
            std::isdigit(static_cast<unsigned char>(transcript[index - 1])) &&
            std::isdigit(static_cast<unsigned char>(transcript[index + 1]))) continue;
        const auto sentence = correction_sentence(transcript.substr(begin, index - begin));
        if (!sentence.empty()) { if (!result.empty()) result += ". "; result += sentence; }
        begin = index + 1;
    }
    return result;
}

} // namespace qvac::conversation::detail
