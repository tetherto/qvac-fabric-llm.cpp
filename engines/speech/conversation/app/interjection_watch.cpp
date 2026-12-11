#include "interjection_watch.h"

#include <algorithm>
#include <cstring>
#include <cctype>
#include <vector>
#include <stdexcept>

namespace qvac::conversation::app {
namespace {
constexpr std::size_t minimum_stable_chars = 32;
// A capture is limited to two minutes; retain source alignment within a bounded safety budget.
constexpr std::size_t maximum_source_chars = 64 * 1024;
constexpr std::size_t minimum_new_chars = 24;
constexpr auto evaluation_interval = std::chrono::seconds(2);
constexpr auto interjection_cooldown = std::chrono::seconds(10);
constexpr auto formatting_separators = ".,;:!?\"";
constexpr auto word_boundaries = " \t\n.,;:!?";

bool has_word_boundary(const std::string & text, std::size_t position) {
    return position == text.size() || std::strchr(word_boundaries, text[position]) != nullptr;
}

struct ComparableText {
    std::string text;
    std::vector<std::size_t> ends;
};

ComparableText comparable(const std::string & source) {
    ComparableText result;
    for (std::size_t i = 0; i < source.size(); ++i) {
        const auto value = static_cast<unsigned char>(source[i]);
        const bool numeric_separator = i && i + 1 < source.size() &&
            std::isdigit(static_cast<unsigned char>(source[i - 1])) &&
            std::isdigit(static_cast<unsigned char>(source[i + 1]));
        const bool separator = std::isspace(value) ||
            (!numeric_separator && std::strchr(formatting_separators, value));
        if (separator && !result.text.empty() && result.text.back() == ' ') {
            result.ends.back() = i + 1;
            continue;
        }
        result.text += separator ? ' ' : static_cast<char>(std::tolower(value));
        result.ends.push_back(i + 1);
    }
    return result;
}

std::string stable_prefix(const std::string & previous, const std::string & latest) {
    const auto before = comparable(previous);
    const auto after = comparable(latest);
    const auto common = std::mismatch(before.text.begin(), before.text.end(), after.text.begin(), after.text.end());
    auto count = static_cast<std::size_t>(common.first - before.text.begin());
    if (!count) return {};
    if (!has_word_boundary(before.text, count) || !has_word_boundary(after.text, count)) {
        const auto boundary = before.text.find_last_of(word_boundaries, count - 1);
        if (boundary == std::string::npos) return {};
        count = boundary + 1;
    }
    return latest.substr(0, after.ends[count - 1]);
}

std::size_t window_start(const std::string & text, std::size_t budget) {
    if (text.size() <= budget) return 0;
    const auto boundary = text.find_first_of(word_boundaries, text.size() - budget);
    return boundary == std::string::npos ? text.size() : boundary + 1;
}

std::size_t source_start(const std::string & text, std::size_t offset) {
    const auto normalized = comparable(text);
    if (!offset) return 0;
    return offset <= normalized.ends.size() ? normalized.ends[offset - 1] : text.size();
}

bool contains_prefix(const std::string & source, std::size_t offset, const std::string & prefix) {
    const auto normalized = comparable(source).text;
    return offset <= normalized.size() &&
        normalized.compare(offset, comparable(prefix).text.size(), comparable(prefix).text) == 0;
}
}

InterjectionWatch::InterjectionWatch(std::size_t maximum_chars) : maximum_chars_(maximum_chars) {
    if (!maximum_chars) throw std::invalid_argument("Interjection input budget must be positive");
}

void InterjectionWatch::submit(int turn, const std::string & text) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (turn <= 0 || turn < turn_) return;
    if (turn == turn_ && text == latest_) return;
    ++revision_;
    if (turn != turn_ || text.empty() || text.size() > maximum_source_chars) {
        ++generation_;
        turn_ = turn;
        latest_.clear();
        stable_.clear();
        checked_.clear();
        if (text.empty() || text.size() > maximum_source_chars) return;
    }
    stable_ = stable_prefix(latest_, text);
    latest_ = text;
}

std::optional<InterjectionCandidate> InterjectionWatch::candidate(int turn, Clock::time_point now) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (turn != turn_ || stable_.size() < minimum_stable_chars ||
        (evaluated_ && now - *evaluated_ < evaluation_interval) ||
        (interjected_ && now - *interjected_ < interjection_cooldown)) return {};
    const auto comparable_stable = comparable(stable_).text;
    if (comparable_stable.compare(0, checked_.size(), checked_) == 0 &&
        comparable_stable.size() - checked_.size() < minimum_new_chars) return {};
    const auto start = window_start(latest_, maximum_chars_);
    if (stable_.size() <= start || stable_.size() - start < minimum_stable_chars) return {};
    checked_ = comparable_stable;
    evaluated_ = now;
    return InterjectionCandidate{stable_.substr(start), latest_.substr(start), generation_, revision_,
                                comparable(latest_.substr(0, start)).text.size()};
}

std::string InterjectionWatch::status(int turn) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return "watch_turn=" + std::to_string(turn_) + " revision=" + std::to_string(revision_) +
        " latest_bytes=" + std::to_string(latest_.size()) + " stable_bytes=" + std::to_string(stable_.size()) +
        " gate=" + (turn != turn_ ? "awaiting_turn" : stable_.size() < minimum_stable_chars ?
            "awaiting_stability" : "throttle_or_unchanged");
}

bool InterjectionWatch::current(int turn, const InterjectionCandidate & candidate) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return turn == turn_ && candidate.generation == generation_ && candidate.revision == revision_ &&
        contains_prefix(latest_, candidate.source_offset, candidate.text);
}

bool InterjectionWatch::compatible(int turn, const InterjectionCandidate & candidate) const {
    std::lock_guard<std::mutex> lock(mutex_);
    return turn == turn_ && candidate.generation == generation_ && !candidate.latest_text.empty() &&
        contains_prefix(latest_, candidate.source_offset, candidate.latest_text);
}

std::optional<InterjectionCandidate> InterjectionWatch::refresh(int turn, const InterjectionCandidate & candidate) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (turn != turn_ || candidate.generation != generation_ ||
        !contains_prefix(latest_, candidate.source_offset, candidate.text)) return {};
    const auto start = source_start(latest_, candidate.source_offset);
    if (latest_.size() - start > maximum_chars_) return {};
    const auto context = latest_.substr(start);
    const auto normalized = comparable(context);
    const auto stable_size = comparable(candidate.text).text.size();
    const auto stable_end = normalized.ends[stable_size - 1];
    return InterjectionCandidate{context.substr(0, stable_end), context, generation_, revision_, candidate.source_offset};
}

void InterjectionWatch::interjected(Clock::time_point now) {
    std::lock_guard<std::mutex> lock(mutex_);
    interjected_ = now;
}

} // namespace qvac::conversation::app
