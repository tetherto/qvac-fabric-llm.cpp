#pragma once

#include "interjection_capability.h"
#include "conversation/interjection.h"

#include <optional>
#include <string>
#include <utility>

namespace qvac::conversation::detail {

using ::qvac::conversation::InterjectionPreference;

struct SpokenPreference {
    InterjectionPreference mode;
    std::string instruction;
};

inline bool contains_preference_phrase(const std::string & text, const char * phrase) {
    return text.find(phrase) != std::string::npos;
}

inline std::string preference_words(const std::string & text) {
    const auto normalized = normalize_capability_text(text);
    std::string words;
    for (const auto character : normalized) {
        if (std::isalnum(static_cast<unsigned char>(character))) words += character;
        else if (!words.empty() && words.back() != ' ') words += ' ';
    }
    if (!words.empty() && words.back() == ' ') words.pop_back();
    return words;
}

inline std::optional<SpokenPreference> sentence_preference(const std::string & sentence) {
    if (sentence.find('"') != std::string::npos) return {};
    const auto words = preference_words(sentence);
    for (const auto * context : {"earlier ", "previously ", "yesterday ", "i said ", "i asked ", "i am quoting "}) {
        if (contains_preference_phrase(words, context)) return {};
    }
    for (const auto * phrase : {"wait until i finish", "let me finish", "do not interrupt", "don t interrupt"}) {
        if (contains_preference_phrase(words, phrase)) return SpokenPreference{InterjectionPreference::finish_first, sentence};
    }
    bool addresses_assistant = false;
    for (const auto * action : {"interrupt me", "interrupt when", "interrupt if", "correct me", "you to interrupt", "you can jump in", "jump in whenever"}) {
        addresses_assistant = addresses_assistant || contains_preference_phrase(words, action);
    }
    if (!addresses_assistant) return {};
    const bool conditional = contains_preference_phrase(words, " when ") || contains_preference_phrase(words, " if ") ||
        contains_preference_phrase(words, " only ") || words.find("correct me") != std::string::npos;
    bool mistakes = false;
    for (const auto * error : {"wrong", "mistake", "incorrect", "error"}) mistakes = mistakes || contains_preference_phrase(words, error);
    const bool correction_request = contains_preference_phrase(words, "correct me");
    const bool general_request = words.find("interrupt me") == 0 || words.find("please interrupt") == 0 ||
        contains_preference_phrase(words, "i want you to interrupt") || contains_preference_phrase(words, "you can jump in") ||
        words.find("jump in whenever") == 0;
    if (!conditional && !correction_request && !general_request) return {};
    return SpokenPreference{(conditional && mistakes) || correction_request ? InterjectionPreference::corrections_only : InterjectionPreference::general, sentence};
}

inline std::optional<SpokenPreference> latest_spoken_preference(const std::string & text, bool include_finish = true) {
    std::optional<SpokenPreference> result;
    std::size_t begin = 0;
    bool quoted = false;
    for (std::size_t index = 0; index <= text.size(); ++index) {
        if (index < text.size() && text[index] == '"') quoted = !quoted;
        if (index < text.size() && (quoted || (text[index] != '.' && text[index] != '!' && text[index] != '?' && text[index] != '\n'))) continue;
        if (auto preference = sentence_preference(text.substr(begin, index - begin))) {
            if (include_finish || preference->mode != InterjectionPreference::finish_first) result = std::move(preference);
        }
        begin = index + 1;
    }
    return result;
}

} // namespace qvac::conversation::detail
