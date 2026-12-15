#pragma once

#include "tool_registry.h"

#include <algorithm>

namespace qvac::conversation::detail {

constexpr std::size_t maximum_tool_reply_bytes = 20 * 1024;

inline void require_tool_support(const common_chat_templates * templates) {
    const auto caps = common_chat_templates_get_caps(templates);
    if (!caps.at("supports_tools").get<bool>() || !caps.at("supports_tool_calls").get<bool>()) {
        throw std::invalid_argument("Registered tools require a Jinja chat template that supports tool definitions and calls");
    }
}

class ChatOutput {
public:
    ChatOutput(common_chat_session & chat, const TokenCallback & callback, bool allow_tools)
        : chat_(chat), callback_(callback), allow_tools_(allow_tools), prefix_(chat.msg().content) {
        reply_.message.role = "assistant";
    }

    int visible_tokens() const { return visible_tokens_; }
    bool accepting() const { return reply_.status == ToolReplyStatus::text; }

    bool consume(const std::string & piece, llama_token token) {
        if (allow_tools_ && piece.size() > maximum_tool_reply_bytes - received_bytes_) {
            reject();
            return false;
        }
        received_bytes_ += piece.size();
        pending_.append(piece, token);
        std::size_t stop = std::string::npos;
        std::size_t partial = std::string::npos;
        for (const auto & marker : chat_.additional_stops()) {
            stop = std::min(stop, pending_.text.find(marker));
            partial = std::min(partial, string_find_partial_stop(pending_.text, marker));
        }
        if (stop != std::string::npos) {
            pending_.truncate(stop);
            return false;
        }
        const auto ready = pending_.substr(0, partial);
        pending_ = pending_.substr(ready.size());
        if (ready.empty()) return true;
        try {
            chat_.feed(ready);
        } catch (const std::runtime_error &) {
            reject();
            return false;
        }
        return emit(chat_.msg());
    }

    ToolReply finish(bool allow_dispatch, bool emit_tail = true) {
        if (!accepting()) return std::move(reply_);
        try {
            chat_.finish(pending_);
        } catch (const std::runtime_error &) {
            reject();
            return std::move(reply_);
        }
        const auto & message = chat_.msg();
        if (message.tool_calls.empty()) {
            if (allow_tools_ && message.content.empty()) reject();
            else if (emit_tail) emit(message);
        } else if (!allow_dispatch || !allow_tools_ || message.tool_calls.size() != 1 ||
                   message.tool_calls.front().arguments.size() > maximum_tool_reply_bytes) {
            reject();
        } else if (emit(message)) {
            reply_.message.reasoning_content = message.reasoning_content;
            reply_.message.tool_calls = message.tool_calls;
            reply_.status = ToolReplyStatus::call;
        }
        return std::move(reply_);
    }

private:
    bool emit(const common_chat_msg & message) {
        const auto offset = prefix_.size() + reply_.message.content.size();
        if (message.content.size() <= offset) return true;
        const auto suffix = message.content.substr(offset);
        reply_.message.content += suffix;
        ++visible_tokens_;
        if (callback_(suffix)) return true;
        reply_.status = ToolReplyStatus::stopped;
        return false;
    }

    void reject() {
        reply_.status = ToolReplyStatus::rejected;
        reply_.error = "The model returned an incomplete, invalid, or unexpected tool reply.";
    }

    common_chat_session & chat_;
    const TokenCallback & callback_;
    bool allow_tools_;
    std::string prefix_;
    common_chat_input pending_;
    ToolReply reply_;
    int visible_tokens_ = 0;
    std::size_t received_bytes_ = 0;
};

} // namespace qvac::conversation::detail
