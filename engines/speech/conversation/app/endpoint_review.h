#pragma once

#include "conversation/pipeline.h"
#include "duplex_capture.h"

#include <memory>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace qvac::conversation::app {

// Private checks never cancel the session. Endpoint reviews yield to new speech;
// speculative contributions also yield when the current utterance completes.
class EndpointReviews {
    static constexpr int first_capture_turn = 1;
    static constexpr int no_started_turn = 0;

    struct Review {
        int turn;
        Cancellation cancellation;
        bool speculative;
        Review(int index, const Cancellation & session, bool draft)
            : turn(index), cancellation(&session), speculative(draft) {}
    };

    struct State {
        std::mutex mutex;
        int next_capture_turn = first_capture_turn;
        int latest_started_turn = no_started_turn;
        std::shared_ptr<Review> active;
    };

public:
    class Guard {
    public:
        Guard(const Guard &) = delete;
        Guard & operator=(const Guard &) = delete;
        Guard(Guard &&) noexcept = default;
        Guard & operator=(Guard && other) noexcept {
            if (this == &other) return *this;
            clear_active();
            state_ = std::move(other.state_);
            review_ = std::move(other.review_);
            return *this;
        }
        ~Guard() { clear_active(); }

        Cancellation & cancellation() const {
            if (!review_) throw std::logic_error("Endpoint review guard has been moved");
            return review_->cancellation;
        }

        bool continued() const {
            if (!review_) return false;
            std::lock_guard<std::mutex> lock(state_->mutex);
            return state_->latest_started_turn > review_->turn;
        }

    private:
        friend class EndpointReviews;
        Guard(std::shared_ptr<State> state, std::shared_ptr<Review> review)
            : state_(std::move(state)), review_(std::move(review)) {}

        void clear_active() {
            if (!state_ || !review_) return;
            std::lock_guard<std::mutex> lock(state_->mutex);
            if (state_->active == review_) state_->active.reset();
        }

        std::shared_ptr<State> state_;
        std::shared_ptr<Review> review_;
    };

    EndpointReviews() : state_(std::make_shared<State>()) {}
    EndpointReviews(const EndpointReviews &) = delete;
    EndpointReviews & operator=(const EndpointReviews &) = delete;

    void observe(const CaptureUpdate & update) {
        if (update.discarded) return;
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (update.speech_started) {
            state_->latest_started_turn = state_->next_capture_turn;
            if (state_->active && state_->latest_started_turn > state_->active->turn) {
                state_->active->cancellation.cancel();
            }
        }
        if (update.completed && !update.samples.empty()) {
            if (state_->active && state_->active->speculative && state_->next_capture_turn >= state_->active->turn) {
                state_->active->cancellation.cancel();
            }
            ++state_->next_capture_turn;
        }
    }

    Guard review(int turn, const Cancellation & session) {
        return create_review(turn, session, false);
    }

    Guard speculate(int turn, const Cancellation & session) {
        return create_review(turn, session, true);
    }

private:
    Guard create_review(int turn, const Cancellation & session, bool speculative) {
        if (turn < first_capture_turn) throw std::invalid_argument("Endpoint review turn must be positive");
        auto review = std::make_shared<Review>(turn, session, speculative);
        std::lock_guard<std::mutex> lock(state_->mutex);
        if (state_->active) state_->active->cancellation.cancel();
        state_->active = review;
        if (state_->latest_started_turn > turn || (speculative && state_->next_capture_turn > turn)) review->cancellation.cancel();
        return Guard(state_, std::move(review));
    }

    std::shared_ptr<State> state_;
};
} // namespace qvac::conversation::app
