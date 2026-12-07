#pragma once

#include "conversation/pipeline.h"
#include "played_speech.h"
#include "word_prefix.h"

#include <functional>
#include <optional>
#include <utility>

namespace qvac::conversation::app {

// Only interrupted/failed output needs refinement. The next user transcript
// is finalized first so optional reference ASR cannot race a live ASR stream.
class PlaybackFeedback {
public:
    using Recognize = std::function<std::string(Audio)>;
    using Confirmed = std::function<void(int, std::size_t)>;

    void remember(PlayedSpeechSnapshot played, const TurnResult & result, int turn) {
        pending_.reset();
        if ((!result.interrupted && !result.speech_failed) || !result.reply_id || !has_word_feedback_evidence(played.audio) ||
            played.text_begin >= played.text_end || played.text_end > result.reply.size()) return;
        pending_ = Pending{std::move(played), result, turn};
    }

    bool refine(Pipeline & pipeline, Cancellation & stop, const Recognize & recognize, const Confirmed & confirmed) {
        if (!pending_ || stop.cancelled()) { pending_.reset(); return false; }
        auto pending = std::move(*pending_);
        pending_.reset();
        const auto transcript = recognize(std::move(pending.played.audio));
        if (stop.cancelled() || transcript.empty()) return false;
        const auto segment = pending.result.reply.substr(pending.played.text_begin,
            pending.played.text_end - pending.played.text_begin);
        const auto words = confirmed_word_prefix(segment, transcript);
        if (!words) return false;
        const auto heard = pending.played.text_begin + words;
        if (!pipeline.refine_speech_outcome(pending.result, heard)) return false;
        if (confirmed) confirmed(pending.turn, heard);
        return true;
    }

private:
    struct Pending {
        PlayedSpeechSnapshot played;
        TurnResult result;
        int turn;
    };
    std::optional<Pending> pending_;
};

} // namespace qvac::conversation::app
