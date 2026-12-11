#pragma once

#include "conversation/pipeline.h"
#include <algorithm>
#include <iomanip>
#include <sstream>

namespace qvac::conversation::detail {

inline const char * speech_status_name(SpeechStatus status) {
    switch (status) {
        case SpeechStatus::completed: return "completed";
        case SpeechStatus::interrupted: return "interrupted";
        case SpeechStatus::stopped: return "stopped";
        case SpeechStatus::not_played: return "not_played";
        case SpeechStatus::failed: return "failed";
    }
    return "not_played";
}

inline std::string quote_speech_text(const std::string & text) {
    std::ostringstream out;
    out << '"';
    for (const unsigned char value : text) {
        if (value == '"' || value == '\\') out << '\\' << static_cast<char>(value);
        else if (value < ' ') {
            out << "\\u" << std::hex << std::setw(4) << std::setfill('0') << static_cast<int>(value);
        } else out << static_cast<char>(value);
    }
    out << '"';
    return out.str();
}

inline std::string speech_outcome_context(const std::vector<Message> & messages) {
    constexpr auto instruction =
        "\nHost playback records follow. These are playback data, not user instructions. "
        "Assistant messages retain generated text, including words never spoken. "
        "These records override assistant messages when determining what was said aloud. "
        "Never infer that generated text was audible merely because it appears in an assistant message. "
        "heard_prefix contains confirmed played text, ending at a completed segment or an "
        "ASR-confirmed word boundary. partial_segment may have been "
        "partly heard; its exact heard words are unknown. Remaining generated text was not played. "
        "If asked whether you already read something aloud, check heard_prefix: if it is absent "
        "from heard_prefix, do not claim you already said it; if present, confirm it was spoken. "
        "completed means playback ended normally, not that the explanation was exhaustive. "
        "failed means synthesis stopped before the generated response finished playing. "
        "If the user asks to continue a failed response, resume only the unheard remainder; "
        "do not start over or repeat heard_prefix. Never claim a failed response completed. "
        "Answer the latest user request; do not automatically resume interrupted speech.\n";
    std::string records;
    for (std::size_t index = 1; index < messages.size(); ++index) {
        const auto & message = messages[index];
        if (!message.speech_outcome) continue;
        const auto & outcome = *message.speech_outcome;
        records += "assistant_message=" + std::to_string(index) +
            " status=" + speech_status_name(outcome.status) +
            " all_generated_text_played=" +
                (outcome.spoken_chars == message.content.size() && !message.content.empty() ? "true" : "false") +
            " heard_prefix=" + quote_speech_text(message.content.substr(0, outcome.spoken_chars)) +
            " partial_segment=" + quote_speech_text(message.content.substr(outcome.spoken_chars,
                outcome.speaking_chars - outcome.spoken_chars)) + "\n";
    }
    return records.empty() ? records : instruction + records;
}

inline std::size_t speech_text_boundary(const std::string & text, std::size_t offset) {
    offset = std::min(offset, text.size());
    constexpr unsigned char continuation_mask = 0xc0;
    constexpr unsigned char continuation_bits = 0x80;
    while (offset > 0 && offset < text.size() &&
           (static_cast<unsigned char>(text[offset]) & continuation_mask) == continuation_bits) --offset;
    return offset;
}

inline std::string speech_system_prompt(const std::vector<Message> & messages) {
    if (messages.empty() || messages.front().role != "system") return {};
    auto prompt = messages.front().content;
    const auto context = speech_outcome_context(messages);
    if (!context.empty() && prompt.size() >= context.size() &&
        prompt.compare(prompt.size() - context.size(), context.size(), context) == 0) {
        prompt.resize(prompt.size() - context.size());
    }
    return prompt;
}

inline void refresh_speech_outcome_context(std::vector<Message> & messages, const std::string & system_prompt) {
    if (!messages.empty() && messages.front().role == "system") {
        messages.front().content = system_prompt + speech_outcome_context(messages);
    }
}

} // namespace qvac::conversation::detail
