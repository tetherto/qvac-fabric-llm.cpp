#pragma once

#include <algorithm>
#include <functional>
#include <iterator>
#include <string>
#include <string_view>

namespace qvac::conversation::detail {

// Keep private spans out of speech, including tags split across tokens.
class ResponseFilter {
public:
    enum class ToolFrame { none, complete, incomplete, oversized, malformed };

    explicit ResponseFilter(std::function<bool(const std::string &)> output, std::size_t maximum_tool_bytes = 0)
        : output_(std::move(output)), maximum_tool_bytes_(maximum_tool_bytes) {}

    int visible_tokens() const noexcept { return visible_tokens_; }
    bool reasoning_pending() const noexcept { return closing_ == think_end; }
    ToolFrame tool_frame() const noexcept { return tool_frame_; }
    const std::string & tool_payload() const noexcept { return tool_payload_; }

    bool consume(const std::string & text) {
        if (stopped_) return false;
        emitted_this_token_ = false;
        pending_ += text;
        while (!pending_.empty()) {
            if (!closing_.empty()) {
                const auto end = pending_.find(closing_);
                const auto tail = std::min(pending_.size(), closing_.size() - 1);
                if (!capture_tool(end == std::string::npos ? pending_.size() - tail : end)) return false;
                if (end == std::string::npos) {
                    pending_.erase(0, pending_.size() - tail);
                    return true;
                }
                pending_.erase(0, end + closing_.size());
                closing_ = {};
                if (tool_frame_ == ToolFrame::incomplete) {
                    return stop_tool(pending_.find_first_not_of(" \t\r\n") == std::string::npos ?
                        ToolFrame::complete : ToolFrame::malformed);
                }
                continue;
            }
            const auto start = pending_.find('<');
            if (start != 0) {
                const auto visible = pending_.substr(0, start);
                pending_.erase(0, visible.size());
                if (!emit(visible)) return false;
                continue;
            }
            bool matched = false;
            for (const auto tag : tags_) {
                if (pending_.compare(0, tag.size(), tag) == 0) {
                    pending_.erase(0, tag.size());
                    if (tag == think_start) closing_ = think_end;
                    if (tag == tool_start) {
                        closing_ = tool_end;
                        if (maximum_tool_bytes_) tool_frame_ = ToolFrame::incomplete;
                    }
                    if (tag == tool_end && maximum_tool_bytes_) return stop_tool(ToolFrame::malformed);
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            if (is_tag_prefix(tags_)) return true;
            if (maximum_tool_bytes_) {
                for (const auto tag : broken_tool_tags_) {
                    if (pending_.compare(0, tag.size(), tag) == 0) return stop_tool(ToolFrame::malformed);
                }
                if (is_tag_prefix(broken_tool_tags_)) return true;
            }
            pending_.erase(0, 1);
            if (!emit("<")) return false;
        }
        return true;
    }

    void finish() {
        if (maximum_tool_bytes_ && closing_.empty() && pending_.size() > 1 &&
            (is_tag_prefix(broken_tool_tags_) || is_tool_tag_prefix())) {
            tool_frame_ = ToolFrame::incomplete;
        }
        pending_.clear();
        closing_ = {};
    }

private:
    template <std::size_t N>
    bool is_tag_prefix(const std::string_view (&tags)[N]) const {
        return std::any_of(std::begin(tags), std::end(tags), [&](std::string_view tag) {
            return pending_.size() < tag.size() && tag.compare(0, pending_.size(), pending_) == 0;
        });
    }

    bool is_tool_tag_prefix() const {
        return tool_start.substr(0, pending_.size()) == pending_ || tool_end.substr(0, pending_.size()) == pending_;
    }

    bool stop_tool(ToolFrame frame) {
        tool_frame_ = frame;
        pending_.clear();
        stopped_ = true;
        return false;
    }

    bool capture_tool(std::size_t size) {
        if (tool_frame_ != ToolFrame::incomplete) return true;
        if (size > maximum_tool_bytes_ - tool_payload_.size()) return stop_tool(ToolFrame::oversized);
        tool_payload_.append(pending_, 0, size);
        return true;
    }

    bool emit(const std::string & text) {
        if (!emitted_this_token_) {
            ++visible_tokens_;
            emitted_this_token_ = true;
        }
        if (output_ && !output_(text)) stopped_ = true;
        return !stopped_;
    }

    static constexpr std::string_view think_start = "<think>";
    static constexpr std::string_view think_end = "</think>";
    static constexpr std::string_view tool_start = "<tool_call>";
    static constexpr std::string_view tool_end = "</tool_call>";
    static constexpr std::string_view tags_[] = {think_start, think_end, tool_start, tool_end};
    static constexpr std::string_view broken_tool_tags_[] = {
        "<tool_call", "</tool_call", "<function=", "</function>", "<parameter=", "</parameter>"
    };
    std::function<bool(const std::string &)> output_;
    std::size_t maximum_tool_bytes_;
    std::string pending_;
    std::string_view closing_;
    std::string tool_payload_;
    ToolFrame tool_frame_ = ToolFrame::none;
    bool stopped_ = false;
    bool emitted_this_token_ = false;
    int visible_tokens_ = 0;
};

} // namespace qvac::conversation::detail
