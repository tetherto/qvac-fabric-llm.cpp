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
    explicit ResponseFilter(std::function<bool(const std::string &)> output) : output_(std::move(output)) {}

    bool reasoning_pending() const noexcept { return closing_ == think_end; }

    bool consume(const std::string & text) {
        if (stopped_) return false;
        pending_ += text;
        while (!pending_.empty()) {
            if (!closing_.empty()) {
                const auto end = pending_.find(closing_);
                const auto tail = std::min(pending_.size(), closing_.size() - 1);
                if (end == std::string::npos) {
                    pending_.erase(0, pending_.size() - tail);
                    return true;
                }
                pending_.erase(0, end + closing_.size());
                closing_ = {};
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
                    if (tag == tool_start) closing_ = tool_end;
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            if (is_tag_prefix(tags_)) return true;
            pending_.erase(0, 1);
            if (!emit("<")) return false;
        }
        return true;
    }

    void finish() {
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

    bool emit(const std::string & text) {
        if (output_ && !output_(text)) stopped_ = true;
        return !stopped_;
    }

    static constexpr std::string_view think_start = "<think>";
    static constexpr std::string_view think_end = "</think>";
    static constexpr std::string_view tool_start = "<tool_call>";
    static constexpr std::string_view tool_end = "</tool_call>";
    static constexpr std::string_view tags_[] = {think_start, think_end, tool_start, tool_end};
    std::function<bool(const std::string &)> output_;
    std::string pending_;
    std::string_view closing_;
    bool stopped_ = false;
};

} // namespace qvac::conversation::detail
