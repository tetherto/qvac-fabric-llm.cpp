#pragma once

#include "conversation/pipeline.h"
#include "conversation/interjection.h"

#include <chrono>
#include <cctype>
#include <cstring>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qvac::conversation::app {

struct ListeningTurn {
    std::vector<float> samples;
    std::string interjection;
    std::string checked_transcript;
    bool checked_suffix = false;
};

// Only an endpoint requested while speech is active may carry a prepared reply.
template<class Input, class Accepted>
std::optional<ListeningTurn> deliver_interjection(Input & input, const std::string & proposal,
    const std::string & checked_transcript, std::chrono::milliseconds poll_interval, Accepted accepted,
    bool checked_suffix = false) {
    if (auto completed = input.wait_turn_for(std::chrono::milliseconds::zero())) {
        return ListeningTurn{std::move(*completed), {}, {}};
    }
    if (!input.request_endpoint()) {
        if (auto completed = input.wait_turn_for(poll_interval)) {
            return ListeningTurn{std::move(*completed), {}, {}};
        }
        return {};
    }
    accepted();
    return ListeningTurn{input.wait_turn(), proposal, checked_transcript, checked_suffix};
}

inline std::string canonical_interjection_transcript(const std::string & source, std::vector<std::size_t> * offsets = nullptr) {
    constexpr auto formatting_separators = ".,;:!?\"";
    std::string result;
    for (std::size_t index = 0; index < source.size(); ++index) {
        const auto value = static_cast<unsigned char>(source[index]);
        const bool numeric_separator = index && index + 1 < source.size() &&
            std::isdigit(static_cast<unsigned char>(source[index - 1])) &&
            std::isdigit(static_cast<unsigned char>(source[index + 1]));
        const bool separator = std::isspace(value) ||
            (!numeric_separator && std::strchr(formatting_separators, value));
        if (separator) {
            if (!result.empty() && result.back() != ' ') result += ' ';
            else continue;
        } else {
            result += static_cast<char>(std::tolower(value));
        }
        if (offsets) offsets->push_back(index);
    }
    if (!result.empty() && result.back() == ' ') result.pop_back();
    return result;
}

// A draft is valid only for the words checked before requesting the endpoint.
inline std::string matching_final_window(const ListeningTurn & listening, const std::string & transcript) {
    if (listening.interjection.empty() || transcript.empty()) return {};
    auto checked = canonical_interjection_transcript(listening.checked_transcript);
    std::vector<std::size_t> offsets;
    const auto final = canonical_interjection_transcript(transcript, listening.checked_suffix ? &offsets : nullptr);
    if (checked.empty() || checked.size() > final.size()) return {};
    const auto start = final.size() - checked.size();
    if (!start) return checked == final ? transcript : std::string{};
    if (!listening.checked_suffix || final[start - 1] != ' ' || final.compare(start, checked.size(), checked) != 0) return {};
    return transcript.substr(offsets[start]);
}

inline std::string finalized_interjection(const ListeningTurn & listening, const std::string & transcript) {
    return matching_final_window(listening, transcript).empty() ? std::string{} : listening.interjection;
}

enum class ListeningReplyKind { ordinary, interjection, listen };

struct ListeningReply {
    ListeningReplyKind kind = ListeningReplyKind::listen;
    std::string text;
};

inline ListeningReply plan_listening_reply(InterjectionEvaluator * evaluator, const std::vector<Message> & history,
    const ListeningTurn & listening, const std::string & transcript, Cancellation & cancellation,
    bool allow_evaluation = true) {
    if (cancellation.cancelled() || transcript.empty()) return {};
    const auto final_window = matching_final_window(listening, transcript);
    const auto prepared = final_window.empty() ? std::string{} : listening.interjection;
    if (!evaluator) return prepared.empty() ? ListeningReply{ListeningReplyKind::ordinary, {}}
        : ListeningReply{ListeningReplyKind::interjection, prepared};
    const auto preference = evaluator->observe_preferences(history, transcript);
    if (requests_reply(transcript)) return {ListeningReplyKind::ordinary, {}};
    if (!prepared.empty() && allow_evaluation &&
        evaluator->still_applies(final_window, final_window, cancellation, prepared)) {
        return {ListeningReplyKind::interjection, prepared};
    }
    if (preference == InterjectionPreference::finish_first) return {};
    if (preference == InterjectionPreference::corrections_only) {
        if (!allow_evaluation) return {};
        const auto decision = evaluator->evaluate_completed(history, transcript, cancellation);
        return decision.interrupt ? ListeningReply{ListeningReplyKind::interjection, decision.text} : ListeningReply{};
    }
    // A rejected forced draft must not become an unrestricted reply to ongoing speech.
    if (!listening.interjection.empty()) return {};
    return {ListeningReplyKind::ordinary, {}};
}

inline TurnResult execute_listening_reply(Pipeline & pipeline, const ListeningReply & decision,
    const std::string & transcript, Cancellation & cancellation, const TurnCallbacks & callbacks) {
    if (decision.kind == ListeningReplyKind::listen) return pipeline.observe_text(transcript, cancellation, callbacks);
    if (decision.kind == ListeningReplyKind::interjection) {
        return pipeline.run_interjection(transcript, decision.text, cancellation, callbacks);
    }
    return pipeline.run_text(transcript, cancellation, callbacks);
}

inline TurnResult run_listening_turn(Pipeline & pipeline, const ListeningTurn & listening, const std::string & transcript,
                                     Cancellation & cancellation, const TurnCallbacks & callbacks,
                                     InterjectionEvaluator * evaluator = nullptr) {
    const auto decision = plan_listening_reply(evaluator, pipeline.history(), listening, transcript, cancellation);
    return execute_listening_reply(pipeline, decision, transcript, cancellation, callbacks);
}

} // namespace qvac::conversation::app
