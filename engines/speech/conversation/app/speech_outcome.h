#pragma once

#include "conversation/pipeline.h"
#include <algorithm>
#include <mutex>

namespace qvac::conversation::app {

// Keep the last audible segment even when interruption clears the UI highlight.
class SpeechOutcomeTracker {
public:
    void observe(std::size_t spoken, std::size_t speaking) {
        std::lock_guard<std::mutex> lock(mutex_);
        spoken_ = std::max(spoken_, spoken);
        speaking_ = std::max(speaking_, speaking);
    }

    SpeechOutcome finish(bool playback_enabled, const TurnResult & result) const {
        std::lock_guard<std::mutex> lock(mutex_);
        const auto status = result.interrupted ? SpeechStatus::interrupted :
            result.cancelled ? SpeechStatus::stopped : result.speech_failed ? SpeechStatus::failed :
            playback_enabled ? SpeechStatus::completed : SpeechStatus::not_played;
        if (!playback_enabled) return {result.speech_failed && !result.cancelled ?
            SpeechStatus::failed : SpeechStatus::not_played, 0, 0};
        return {status, spoken_, std::max(spoken_, speaking_)};
    }

private:
    mutable std::mutex mutex_;
    std::size_t spoken_ = 0;
    std::size_t speaking_ = 0;
};

inline void finalize_speech_outcome(Pipeline & pipeline, TurnResult & result,
                                   const Cancellation & cancellation,
                                   const SpeechOutcomeTracker & tracker, bool playback_enabled) {
    if (cancellation.interrupted()) pipeline.interrupt_reply(result);
    else if (cancellation.cancelled()) {
        result.cancelled = true;
        result.interrupted = false;
        result.speech_failed = false;
        result.speech_error.clear();
    }
    pipeline.record_speech_outcome(result, tracker.finish(playback_enabled, result));
}

} // namespace qvac::conversation::app
