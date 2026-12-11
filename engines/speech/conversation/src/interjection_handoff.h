#pragma once

#include "interjection_preferences.h"

#include <algorithm>
#include <iterator>
#include <string>

namespace qvac::conversation::detail {

enum class ReplyIntent { none, continue_speaking, request_reply };

inline std::size_t last_intent_phrase(const std::string & words, const char * const * begin, const char * const * end) {
    std::size_t result = std::string::npos;
    const auto padded = " " + words + " ";
    for (auto phrase = begin; phrase != end; ++phrase) {
        const auto position = padded.rfind(std::string(" ") + *phrase + " ");
        if (position != std::string::npos && (result == std::string::npos || position > result)) result = position;
    }
    return result;
}

inline bool starts_reply_request(std::string words) {
    constexpr const char * preambles[] = {"hello ", "hey ", "all right ", "alright ", "please ", "okay ", "ok ", "so ", "well ", "now ", "and ", "but ", "wait ", "no ", "stop "};
    bool removed = true;
    while (removed) {
        removed = false;
        for (const auto * preamble : preambles) {
            if (words.find(preamble) == 0) { words.erase(0, std::char_traits<char>::length(preamble)); removed = true; break; }
        }
    }
    for (const auto * action : {"explain ", "tell me ", "help me ", "show me ", "answer ",
                              "how does ", "how do ", "how can i ", "how should i ", "what is ", "what are ", "why is ", "why are ",
                              "what s ", "how s "}) {
        if (words.find(action) == 0) return true;
    }
    return false;
}

inline ReplyIntent sentence_reply_intent(const std::string & sentence) {
    if (sentence.find('"') != std::string::npos) return ReplyIntent::none;
    const auto words = preference_words(sentence);
    for (const auto * condition : {"when i ", "if i ", "once i ", "until i "}) {
        if (words.find(condition) == 0) return ReplyIntent::none;
    }
    constexpr const char * requests[] = {
        "can you", "could you", "would you", "will you", "do you", "did you", "are you", "have you", "please repeat", "please answer",
        "what do you think", "what would you", "what did you", "why did you", "why do you", "do you know",
        "can you hear", "do you hear", "are you there", "your turn", "i am done", "i m done", "i have finished", "i ve finished"
    };
    constexpr const char * continuations[] = {
        "i will continue", "i ll continue", "let me continue", "i will start", "i ll start", "let me start",
        "i will keep talking", "i ll keep talking", "i am not done", "i m not done", "i have not finished", "let me finish"
    };
    auto reply = last_intent_phrase(words, std::begin(requests), std::end(requests));
    if (starts_reply_request(words)) reply = reply == std::string::npos ? 0 : reply;
    if (reply != std::string::npos) {
        const auto preference = sentence_preference(words.substr(reply));
        if (preference && preference->mode != InterjectionPreference::general) reply = std::string::npos;
    }
    const auto continuation = last_intent_phrase(words, std::begin(continuations), std::end(continuations));
    if (continuation != std::string::npos && (reply == std::string::npos || continuation >= reply)) return ReplyIntent::continue_speaking;
    return reply == std::string::npos ? ReplyIntent::none : ReplyIntent::request_reply;
}

inline bool requests_reply_transcript(const std::string & transcript) {
    auto intent = ReplyIntent::none;
    std::size_t begin = 0;
    bool quoted = false;
    for (std::size_t index = 0; index <= transcript.size(); ++index) {
        if (index < transcript.size() && transcript[index] == '"') quoted = !quoted;
        if (index < transcript.size() && (quoted || (transcript[index] != '.' && transcript[index] != '?' && transcript[index] != '!' && transcript[index] != '\n'))) continue;
        const auto next = sentence_reply_intent(transcript.substr(begin, index - begin));
        if (next != ReplyIntent::none) intent = next;
        begin = index + 1;
    }
    return intent == ReplyIntent::request_reply;
}

} // namespace qvac::conversation::detail
