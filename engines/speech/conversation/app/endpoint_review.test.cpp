#include "endpoint_review.h"

#include <future>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <utility>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

CaptureUpdate speech_started() {
    CaptureUpdate update;
    update.speech_started = true;
    return update;
}

CaptureUpdate completed(bool with_audio = true) {
    CaptureUpdate update;
    update.completed = true;
    if (with_audio) update.samples = {0.1f};
    return update;
}

void test_current_speech_does_not_cancel_review() {
    EndpointReviews monitor;
    Cancellation session;
    auto review = monitor.review(1, session);
    monitor.observe(speech_started());
    monitor.observe(completed());
    require(!review.continued() && !review.cancellation().cancelled(),
            "The reviewed turn cancelled its own endpoint check");
    require(!session.cancelled(), "Endpoint review changed session cancellation");
}

void test_resumed_speech_cancels_only_review() {
    EndpointReviews monitor;
    Cancellation session;
    monitor.observe(speech_started());
    monitor.observe(completed());
    auto review = monitor.review(1, session);
    auto capture = std::async(std::launch::async, [&] { monitor.observe(speech_started()); });
    capture.get();
    require(review.continued() && review.cancellation().cancelled(),
            "Resumed speech did not stop the endpoint check");
    require(!session.cancelled() && !session.interrupted(), "Resumed speech cancelled the session");
}

void test_speech_before_review_is_detected() {
    EndpointReviews monitor;
    Cancellation session;
    monitor.observe(speech_started());
    monitor.observe(completed());
    monitor.observe(speech_started());
    auto review = monitor.review(1, session);
    require(review.continued() && review.cancellation().cancelled(),
            "Speech that resumed during transcription escaped endpoint review cancellation");
}

void test_discarded_and_empty_completions_keep_turn_numbering() {
    EndpointReviews monitor;
    Cancellation session;
    monitor.observe(speech_started());
    CaptureUpdate discarded;
    discarded.discarded = true;
    discarded.completed = true;
    discarded.samples = {0.1f};
    monitor.observe(discarded);
    monitor.observe(completed(false));
    auto first = monitor.review(1, session);
    monitor.observe(speech_started());
    require(!first.continued() && !first.cancellation().cancelled(),
            "A discarded capture or empty completion consumed a turn number");
    monitor.observe(completed());
    monitor.observe(speech_started());
    require(first.continued(), "The next nonempty captured turn was not recognized");
    auto second = monitor.review(2, session);
    monitor.observe(discarded);
    monitor.observe(speech_started());
    require(!second.continued() && !second.cancellation().cancelled(),
            "Discarding the next capture advanced its queued turn number");
    monitor.observe(completed());
    monitor.observe(speech_started());
    require(second.continued() && second.cancellation().cancelled(),
            "Capture numbering drifted after a discarded next turn");
}

void test_combined_capture_update_preserves_order() {
    EndpointReviews monitor;
    Cancellation session;
    auto update = completed();
    update.speech_started = true;
    monitor.observe(update);
    auto review = monitor.review(1, session);
    require(!review.continued(), "A combined capture update assigned speech to the next turn");
    monitor.observe(speech_started());
    require(review.continued(), "A combined capture update failed to advance the next turn");
}

void test_guard_cleanup_does_not_clear_new_review() {
    EndpointReviews monitor;
    Cancellation session;
    monitor.observe(completed());
    std::optional<EndpointReviews::Guard> old(monitor.review(1, session));
    auto current = monitor.review(1, session);
    require(old->cancellation().cancelled(), "A replaced endpoint check remained active");
    old.reset();
    monitor.observe(speech_started());
    require(current.cancellation().cancelled() && current.continued(),
            "Destroying an older guard removed the active newer endpoint review");
    monitor.observe(completed());
    auto fresh = monitor.review(2, session);
    require(!fresh.cancellation().cancelled() && !fresh.continued(),
            "A new endpoint check inherited stale cancellation");
}

void test_guard_move_and_monitor_lifetime() {
    Cancellation session;
    std::optional<EndpointReviews::Guard> retained;
    {
        EndpointReviews monitor;
        monitor.observe(completed());
        auto initial = monitor.review(1, session);
        retained.emplace(std::move(initial));
        monitor.observe(speech_started());
        require(retained->continued() && retained->cancellation().cancelled(),
                "Moving a guard detached it from capture observations");
    }
    require(retained->continued(), "Guard lost its capture state when its monitor was destroyed");
}

void test_parent_cancellation_propagates() {
    EndpointReviews monitor;
    Cancellation session;
    auto review = monitor.review(1, session);
    session.cancel();
    require(review.cancellation().cancelled(), "Session cancellation did not reach endpoint review");
    require(!review.continued(), "Session cancellation was confused with resumed user speech");
    auto later = monitor.review(1, session);
    require(later.cancellation().cancelled(), "A new review revived a cancelled session");
}

void test_guard_move_assignment_preserves_active_review() {
    EndpointReviews monitor;
    Cancellation session;
    monitor.observe(completed());
    auto first = monitor.review(1, session);
    auto replacement = monitor.review(2, session);
    first = std::move(replacement);
    monitor.observe(speech_started());
    require(!first.continued() && !first.cancellation().cancelled(),
            "Moving a newer review into an older guard inherited stale state");
    monitor.observe(completed());
    monitor.observe(speech_started());
    require(first.continued() && first.cancellation().cancelled(),
            "Move assignment detached the active review from new speech");
}
} // namespace

int main() {
    try {
        test_current_speech_does_not_cancel_review();
        test_resumed_speech_cancels_only_review();
        test_speech_before_review_is_detected();
        test_discarded_and_empty_completions_keep_turn_numbering();
        test_combined_capture_update_preserves_order();
        test_guard_cleanup_does_not_clear_new_review();
        test_guard_move_and_monitor_lifetime();
        test_parent_cancellation_propagates();
        test_guard_move_assignment_preserves_active_review();
        std::cout << "Endpoint review cancellation tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
