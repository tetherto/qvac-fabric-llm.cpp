#pragma once

#include "conversation/pipeline.h"

namespace qvac::conversation {

enum class InterjectionPreference { general, corrections_only, finish_first };

// A question or explicit handoff permits an ordinary reply even when the user
// otherwise asks the assistant to leave an ongoing explanation uninterrupted.
bool requests_reply(const std::string & transcript);

struct InterjectionConfig {
    std::size_t maximum_history_chars = 4096;
    std::size_t maximum_partial_chars = 2048;
    std::size_t maximum_output_chars = 384;
};

struct InterjectionDecision {
    bool interrupt = false;
    std::string text;
};

// Share a LanguageModel serially with ordinary replies. Only an accepted spoken
// contribution is retained by the caller; proposals and timing labels stay private.
class InterjectionEvaluator {
public:
    explicit InterjectionEvaluator(LanguageModel &, InterjectionConfig = {});
    // Observe finalized or partial speech without model inference or a minimum
    // stable-prefix length, so endpoint routing shares the live timing policy.
    InterjectionPreference observe_preferences(const std::vector<Message> & history, const std::string & latest);
    InterjectionPreference preference() const noexcept;
    // Produce a private tentative sentence. Validate it against the latest capture
    // with still_applies before allowing playback.
    std::string draft(const std::vector<Message> & history,
                      const std::string & stable_partial, Cancellation &,
                      const std::string & latest_partial = {});
    // At least 32 stable UTF-8 bytes are required, matching the live input watcher.
    InterjectionDecision evaluate(const std::vector<Message> & history,
                                  const std::string & stable_partial, Cancellation &,
                                  const std::string & latest_partial = {});
    // A finalized utterance needs no live stable-prefix minimum. All user
    // preferences, unfinished-claim checks and contribution filters still apply.
    InterjectionDecision evaluate_completed(const std::vector<Message> & history,
                                            const std::string & transcript, Cancellation &);
    // Reject rewritten capture. A supplied proposal is rechecked against the
    // latest context, without blanket exclusions for words or quoted speech.
    bool still_applies(const std::string & original_stable, const std::string & latest,
                       Cancellation &, const std::string & proposed_text = {}) const;
private:
    std::string draft_impl(const std::vector<Message> &, const std::string &, Cancellation &,
                            const std::string & latest_partial, bool completed);
    void remember_preferences(const std::vector<Message> &, const std::string & latest);
    void remember_preference(const std::string &, bool include_finish);
    LanguageModel & model_;
    InterjectionConfig config_;
    std::string preference_history_;
    std::string preference_instruction_;
    bool corrections_only_ = false;
    bool finish_first_ = false;
};

} // namespace qvac::conversation
