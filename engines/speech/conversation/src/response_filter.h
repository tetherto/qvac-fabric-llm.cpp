#pragma once

#include <algorithm>
#include <functional>
#include <string>

namespace qvac::conversation::detail {

// Keep model reasoning and tool payloads out of spoken responses, including
// tags split across token boundaries. Hidden text uses only a closing-tag tail.
class ResponseFilter {
public:
    explicit ResponseFilter(std::function<bool(const std::string &)> output)
        : output_(std::move(output)) {}

    bool reasoning_pending() const noexcept { return closing_ == "</think>"; }

    bool consume(const std::string & text) {
        if (stopped_) return false;
        pending_ += text;
        while (!pending_.empty()) {
            if (!closing_.empty()) {
                const auto end = pending_.find(closing_);
                if (end == std::string::npos) {
                    const auto retained = std::min(pending_.size(), closing_.size() - 1);
                    pending_.erase(0, pending_.size() - retained);
                    return true;
                }
                pending_.erase(0, end + closing_.size());
                closing_.clear();
                continue;
            }
            const auto start = pending_.find('<');
            if (start != 0) {
                const auto count = start == std::string::npos ? pending_.size() : start;
                auto visible = pending_.substr(0, count);
                pending_.erase(0, count);
                if (!emit(visible)) return false;
                continue;
            }
            bool matched = false;
            for (const auto & tag : tags_) {
                if (pending_.compare(0, tag.size(), tag) == 0) {
                    pending_.erase(0, tag.size());
                    if (tag == "<think>") closing_ = "</think>";
                    if (tag == "<tool_call>") closing_ = "</tool_call>";
                    matched = true;
                    break;
                }
            }
            if (matched) continue;
            for (const auto & tag : tags_) {
                if (pending_.size() < tag.size() && tag.compare(0, pending_.size(), pending_) == 0) return true;
            }
            pending_.erase(0, 1);
            if (!emit("<")) return false;
        }
        return true;
    }

    void finish() {
        // A pending recognized-tag prefix or unfinished hidden span is omitted.
        pending_.clear();
        closing_.clear();
    }

private:
    bool emit(const std::string & text) {
        if (output_ && !output_(text)) stopped_ = true;
        return !stopped_;
    }

    const std::string tags_[4] = {"<think>", "</think>", "<tool_call>", "</tool_call>"};
    std::function<bool(const std::string &)> output_;
    std::string pending_;
    std::string closing_;
    bool stopped_ = false;
};
} // namespace qvac::conversation::detail
