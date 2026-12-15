#include "live_input.h"

#include <stdexcept>
#include <utility>

namespace qvac::conversation::app {
namespace {
constexpr std::size_t maximum_pending_transcripts = 2;
}

LiveInputTranscription::LiveInputTranscription(Recognizer & recognizer, Cancellation & cancellation,
    LiveRecognition::PartialCallback partial, LiveRecognitionOptions options)
    : recognition_(recognizer, cancellation, std::move(partial), options) {}

bool LiveInputTranscription::observe(const CaptureUpdate & update) {
    if (update.discarded) {
        recognition_.discard(next_turn_);
        started_ = rejected_ = saturated_ = false;
        return true;
    }
    if (update.speech_started) {
        started_ = recognition_.try_start(next_turn_);
        saturated_ = !started_;
        rejected_ = false;
    }
    if (started_ && !update.live_samples.empty()) {
        if (!recognition_.push(next_turn_, update.live_samples.data(), update.live_samples.size())) {
            recognition_.discard(next_turn_);
            started_ = false;
            rejected_ = true;
        }
    }
    if (!update.completed) return true;
    if (saturated_) {
        saturated_ = false;
        return false;
    }
    if (!started_ && !rejected_) throw std::logic_error("Completed capture has no live transcription stream");
    const CaptureTiming timing{update.speech_end, AudioClock::now(), {}};
    std::promise<LiveTranscript> rejected;
    auto transcript = rejected_ ? rejected.get_future() : recognition_.finish(next_turn_, Audio{update.samples});
    if (rejected_) rejected.set_value({});
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (pending_.size() >= maximum_pending_transcripts) {
            throw std::runtime_error("Live transcription exceeded the pending turn limit");
        }
        pending_.emplace(next_turn_, PendingTranscript{std::move(transcript), timing});
    }
    ++next_turn_;
    started_ = rejected_ = false;
    return true;
}

std::string LiveInputTranscription::take(int turn, CaptureTiming * timing) {
    std::future<LiveTranscript> transcript;
    {
        std::lock_guard<std::mutex> lock(mutex_);
        auto found = pending_.find(turn);
        if (found == pending_.end()) throw std::logic_error("Captured turn has no finalized transcription");
        transcript = std::move(found->second.transcript);
        if (timing) *timing = found->second.timing;
        pending_.erase(found);
    }
    auto result = transcript.get();
    if (timing) timing->asr_ready = result.completed;
    return std::move(result.text);
}

void LiveInputTranscription::discard_unfinished() {
    if (started_) recognition_.discard(next_turn_);
    started_ = rejected_ = saturated_ = false;
}

} // namespace qvac::conversation::app
