#pragma once

#include "conversation/amphionlive_barge_in.h"

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <utility>
#include <mutex>
#include <vector>

namespace qvac::conversation::detail {

class AmphionLiveQueue {
public:
    struct Frame {
        std::vector<float> samples;
        std::uint64_t generation = 0;
        bool active = false;
        bool discontinuity = false;
    };

    explicit AmphionLiveQueue(std::size_t capacity) : capacity_(capacity) {}

    AmphionLiveDecision push(const float * samples, std::size_t count, bool active) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (failure_) std::rethrow_exception(failure_);
        if (active != active_) {
            active_ = active;
            ++generation_;
            score_.reset();
            fallback_ = false;
        }
        if (resetting_ || fallback_) return {{}, active_};
        if (count > capacity_ - pending_samples_) {
            pending_.clear();
            pending_samples_ = 0;
            ++generation_;
            score_.reset();
            discontinuity_ = true;
            fallback_ = active_;
            return {{}, fallback_};
        }
        if (count) {
            if (!pending_.empty() && pending_.back().generation == generation_) {
                auto & pcm = pending_.back().samples;
                pcm.insert(pcm.end(), samples, samples + count);
            } else {
                pending_.push_back({std::vector<float>(samples, samples + count), generation_, active_, discontinuity_});
                discontinuity_ = false;
            }
            pending_samples_ += count;
            ready_.notify_one();
        }
        return {score_, false};
    }

    bool take(Frame & frame) {
        std::unique_lock<std::mutex> lock(mutex_);
        ready_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
        if (stopping_) return false;
        frame = std::move(pending_.front());
        pending_.pop_front();
        pending_samples_ -= frame.samples.size();
        if (frame.discontinuity) resetting_ = true;
        return true;
    }

    void resume_after_reset() {
        std::lock_guard<std::mutex> lock(mutex_);
        // Ignore audio captured during priming. Resume on fresh PCM.
        pending_.clear();
        pending_samples_ = 0;
        resetting_ = false;
    }

    void publish(std::uint64_t generation, float score) {
        std::lock_guard<std::mutex> lock(mutex_);
        if (generation == generation_) score_ = std::max(score_.value_or(0.0f), score);
    }

    void fail(std::exception_ptr failure) {
        std::lock_guard<std::mutex> lock(mutex_);
        failure_ = failure;
    }

    void stop() {
        std::lock_guard<std::mutex> lock(mutex_);
        stopping_ = true;
        ready_.notify_one();
    }

private:
    const std::size_t capacity_;
    std::size_t pending_samples_ = 0;
    std::uint64_t generation_ = 0;
    bool active_ = false;
    bool fallback_ = false;
    bool discontinuity_ = false;
    bool resetting_ = false;
    bool stopping_ = false;
    std::optional<float> score_;
    std::exception_ptr failure_;
    std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<Frame> pending_;
};

} // namespace qvac::conversation::detail
