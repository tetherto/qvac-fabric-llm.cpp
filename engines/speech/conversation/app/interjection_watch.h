#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>

namespace qvac::conversation::app {

struct InterjectionCandidate {
    std::string text;
    std::string latest_text;
    std::uint64_t generation = 0;
    std::uint64_t revision = 0;
    std::size_t source_offset = 0;
};

// Consistent words across ASR hypotheses gate conversational contributions. The
// latest draft supplies current context; revised source words invalidate a proposal.
class InterjectionWatch {
public:
    using Clock = std::chrono::steady_clock;
    explicit InterjectionWatch(std::size_t maximum_chars);
    void submit(int turn, const std::string & text);
    std::optional<InterjectionCandidate> candidate(int turn, Clock::time_point now = Clock::now());
    std::string status(int turn) const;
    bool current(int turn, const InterjectionCandidate &) const;
    // After semantic validation, permit appended words while preserving all context checked.
    bool compatible(int turn, const InterjectionCandidate &) const;
    std::optional<InterjectionCandidate> refresh(int turn, const InterjectionCandidate &) const;
    void interjected(Clock::time_point now = Clock::now());
private:
    std::size_t maximum_chars_;
    mutable std::mutex mutex_;
    int turn_ = 0;
    std::uint64_t generation_ = 0;
    std::uint64_t revision_ = 0;
    std::string latest_, stable_, checked_;
    std::optional<Clock::time_point> evaluated_, interjected_;
};

} // namespace qvac::conversation::app
