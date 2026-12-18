#pragma once

#include "tool_registry.h"

#include <algorithm>
#include <limits>

namespace qvac::conversation::detail {

constexpr std::size_t maximum_tool_reply_bytes = 20 * 1024;

common_chat_templates_inputs make_chat_inputs(const std::vector<Message> & messages,
    const std::vector<common_chat_msg> & history, const std::vector<common_chat_tool> & definitions,
    std::string_view recovery, bool reasoning, const std::string & assistant_prefix = {});

inline void require_tool_support(const common_chat_templates * templates) {
    const auto caps = common_chat_templates_get_caps(templates);
    if (!caps.at("supports_tools").get<bool>() || !caps.at("supports_tool_calls").get<bool>()) {
        throw std::invalid_argument("Registered tools require a Jinja chat template that supports tool definitions and calls");
    }
}

class ChatOutput {
public:
    ChatOutput(common_chat_session & chat, const TokenCallback & callback, bool allow_tools,
               int visible_limit = std::numeric_limits<int>::max(), bool recovery = false)
        : chat_(chat), callback_(callback), allow_tools_(allow_tools), recovery_(recovery),
          visible_limit_(visible_limit), prefix_bytes_(chat.msg().content.size()) {
        reply_.message.role = "assistant";
    }

    int visible_tokens() const { return visible_tokens_; }
    bool accepting() const { return reply_.status == ToolReplyStatus::text; }
    bool full() const { return budget_exhausted_ || visible_tokens_ == visible_limit_; }

    bool consume(const std::string & piece, llama_token token) {
        if (allow_tools_ && piece.size() > maximum_tool_reply_bytes - received_bytes_) {
            reject();
            return false;
        }
        if (piece.empty()) return true;
        received_bytes_ += piece.size();
        sample_ends_.push_back(received_bytes_);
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

    ToolReply finish(bool allow_dispatch) {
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
            else emit(message);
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
        const auto & content = message.content;
        const auto start = prefix_bytes_ + reply_.message.content.size();
        if (content.size() <= start || full()) return true;
        auto end = content.size();
        bool unexpected_tool = false;
        if (recovery_) {
            // Templates can render tool syntax as ordinary content when no definitions are present.
            const std::string_view tail(content.data() + start, content.size() - start);
            for (const auto & marker : chat_.tool_markers()) {
                const auto found = tail.find(marker);
                unexpected_tool |= found != std::string::npos;
                const auto stop = std::min(found, string_find_partial_stop(tail, marker));
                if (stop != std::string::npos) end = std::min(end, start + stop);
            }
        }

        const auto & offsets = chat_.content_source();
        if (offsets.size() != content.size()) {
            reject();
            return false;
        }
        const auto allowed = visible_prefix(content, offsets, start, end);
        const auto suffix = content.substr(start, allowed - start);
        if (!suffix.empty()) {
            reply_.message.content += suffix;
            if (!callback_(suffix)) {
                reply_.status = ToolReplyStatus::stopped;
                return false;
            }
        }
        if (unexpected_tool) reject();
        return accepting() && !full();
    }

    std::size_t sample_at(std::size_t input_byte) const {
        const auto sample = std::lower_bound(sample_ends_.begin(), sample_ends_.end(), input_byte);
        return static_cast<std::size_t>(sample - sample_ends_.begin()) + 1;
    }

    std::size_t visible_prefix(std::string_view content, const std::vector<common_chat_content_source> & offsets,
                               std::size_t start, std::size_t end) {
        while (start < end) {
            auto next = start + 1;
            // Keep a code point intact when its bytes came from several tokens.
            while (next < end && (static_cast<unsigned char>(content[next]) & 0xc0) == 0x80) ++next;
            if (!charge_visible_tokens(offsets[start].first, offsets[next - 1].last)) break;
            start = next;
        }
        return start;
    }

    bool charge_visible_tokens(std::size_t first_byte, std::size_t last_byte) {
        if (last_byte == 0) return true;
        const auto last = sample_at(last_byte);
        if (last <= last_visible_sample_) return true;
        const auto first = sample_at(std::max<std::size_t>(1, first_byte));
        const auto count = last - std::max(last_visible_sample_, first - 1);
        if (count > static_cast<std::size_t>(visible_limit_ - visible_tokens_)) {
            budget_exhausted_ = true;
            return false;
        }
        last_visible_sample_ = last;
        visible_tokens_ += static_cast<int>(count);
        return true;
    }

    void reject() {
        reply_.status = ToolReplyStatus::rejected;
        reply_.error = "The model returned an incomplete, invalid, or unexpected tool reply.";
    }

    common_chat_session & chat_;
    const TokenCallback & callback_;
    bool allow_tools_;
    bool recovery_;
    int visible_limit_;
    std::size_t prefix_bytes_;
    common_chat_input pending_;
    ToolReply reply_;
    bool budget_exhausted_ = false;
    int visible_tokens_ = 0;
    std::size_t last_visible_sample_ = 0;
    std::size_t received_bytes_ = 0;
    std::vector<std::size_t> sample_ends_;
};

} // namespace qvac::conversation::detail
