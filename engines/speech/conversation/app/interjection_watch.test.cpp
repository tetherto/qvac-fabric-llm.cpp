#include "interjection_watch.h"

#include <iostream>
#include <stdexcept>

using namespace qvac::conversation::app;
using namespace std::chrono_literals;

namespace {
constexpr auto stable_claim =
    "Please correct me when I say something wrong. I will explain what Bitcoin is. "
    "Bitcoin was created in the early 18th century and it allows people to ";

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void test_stability_revision_and_rate_limit() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    watch.submit(1, stable_claim);
    require(!watch.candidate(1, now), "A single unstable ASR hypothesis triggered inference");
    watch.submit(1, std::string(stable_claim) + "send money without a bank.");
    const auto candidate = watch.candidate(1, now);
    require(candidate && candidate->text == stable_claim &&
            candidate->latest_text == std::string(stable_claim) + "send money without a bank.",
            "The model check lost stable words or the most recent self-correction context");
    require(!watch.candidate(1, now + 3s), "The same unchanged prefix was evaluated again");
    watch.submit(1, std::string(stable_claim) + "send money without a bank. This network also ");
    require(!watch.current(1, *candidate), "New user speech failed to invalidate an in-flight decision");
    const auto refreshed = watch.refresh(1, *candidate);
    require(refreshed && refreshed->text == candidate->text && watch.current(1, *refreshed),
            "Growing speech could not be revalidated against the original stable claim");
    require(!watch.candidate(1, now + 1s), "New text bypassed the evaluation throttle");
    require(watch.candidate(1, now + 2s).has_value(), "A growing stable utterance never became eligible");
    watch.submit(1, "Actually, that is not what I said. Bitcoin started in the twenty-first century.");
    require(!watch.current(1, *candidate), "An ASR revision left the old correction eligible");
    require(!watch.refresh(1, *candidate), "A rewritten claim was eligible for a stale correction");
}

void test_clear_reuse_and_cooldown() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    watch.submit(1, stable_claim);
    watch.submit(1, std::string(stable_claim) + "send money.");
    const auto candidate = watch.candidate(1, now);
    require(candidate.has_value(), "The interjection fixture was not eligible");
    watch.submit(1, {});
    watch.submit(1, stable_claim);
    watch.submit(1, std::string(stable_claim) + "send money.");
    require(!watch.current(1, *candidate), "A discarded turn reused a stale decision generation");
    require(!watch.compatible(1, *candidate), "A discarded turn reused a stale semantic validation");
    watch.interjected(now);
    watch.submit(2, stable_claim);
    watch.submit(2, std::string(stable_claim) + "send money.");
    require(!watch.candidate(2, now + 9s), "The assistant interjected repeatedly during cooldown");
    const auto resumed = watch.candidate(2, now + 10s);
    require(resumed.has_value(), "Cooldown permanently disabled interjections");
    watch.submit(1, {});
    require(watch.current(2, *resumed),
            "An obsolete clear changed the current turn");
}

void test_confirmed_word_boundary_does_not_delay_a_complete_claim() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    const std::string claim =
        "I want your view while I explain this. Bitcoin was created in the early 18th century";
    watch.submit(1, claim);
    watch.submit(1, claim + " and people use it to send money.");
    const auto candidate = watch.candidate(1, now);
    require(candidate && candidate->text == claim,
            "A confirmed complete word was held until another ASR hypothesis");
}

void test_partial_word_is_not_treated_as_a_complete_claim() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    const std::string prefix =
        "I want your view while I explain this. Bitcoin was created in the early 18th ";
    watch.submit(1, prefix + "cent");
    watch.submit(1, prefix + "century and people use it to send money.");
    const auto candidate = watch.candidate(1, now);
    require(candidate && candidate->text == prefix,
            "A token fragment was mistaken for a stable completed word");
}

void test_short_consistent_context_is_eligible_before_a_third_update() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    const std::string context = "I am considering a different approach";
    watch.submit(1, context);
    require(!watch.candidate(1, now), "A single short hypothesis triggered a decision");
    watch.submit(1, context + " and would welcome your view.");
    const auto candidate = watch.candidate(1, now);
    require(candidate && candidate->text == context,
            "A short consistent context waited for an unnecessary third ASR update");
}

void test_continuous_growth_does_not_starve_a_validated_proposal() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    watch.submit(1, stable_claim);
    std::string transcript = std::string(stable_claim) + "send money without a bank.";
    watch.submit(1, transcript);
    const auto proposal = watch.candidate(1, now);
    require(proposal.has_value(), "The continuous speech fixture was not eligible");

    // ASR advances while the initial proposal is generated.
    transcript += " I am still explaining how this works.";
    watch.submit(1, transcript);
    require(!watch.current(1, *proposal), "New context bypassed semantic revalidation");
    const auto validated = watch.refresh(1, *proposal);
    require(validated && validated->latest_text == transcript,
            "Revalidation did not receive the latest user context");

    // ASR keeps advancing during the semantic check, with no quiet revision.
    constexpr auto continuing_speech = " I have more details to share.";
    constexpr auto updates_during_validation = 4;
    for (int update = 0; update < updates_during_validation; ++update) {
        transcript += continuing_speech;
        watch.submit(1, transcript);
        require(!watch.current(1, *validated), "The regression fixture stopped advancing ASR");
        require(watch.compatible(1, *validated),
                "Continuous append-only ASR starved an otherwise validated proposal");
    }
}

void test_revalidation_rejects_rewritten_context_and_accepts_word_completion() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    watch.submit(1, stable_claim);
    const std::string original = std::string(stable_claim) + "send money without a bank.";
    watch.submit(1, original);
    const auto proposal = watch.candidate(1, now);
    require(proposal.has_value(), "The rewritten context fixture was not eligible");
    watch.submit(1, std::string(stable_claim) + "avoid sending money without a bank.");
    require(!watch.compatible(1, *proposal),
            "A rewrite beyond the stable claim retained a stale semantic validation");
    const auto refreshed = watch.refresh(1, *proposal);
    require(refreshed && refreshed->latest_text != original,
            "Changed context was not available for a fresh semantic decision");

    watch.submit(2, stable_claim);
    watch.submit(2, std::string(stable_claim) + "send money from their pho");
    const auto partial = watch.candidate(2, now + 2s);
    require(partial.has_value(), "The partial word fixture was not eligible");
    watch.submit(2, partial->latest_text + "ne while I keep explaining.");
    require(watch.compatible(2, *partial),
            "ASR completion of its trailing word starved a validated proposal");
    watch.submit(3, stable_claim);
    require(!watch.compatible(3, *partial), "A different turn reused semantic validation");
}

void test_identical_hypotheses_preserve_freshness() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    watch.submit(1, stable_claim);
    const std::string transcript = std::string(stable_claim) + "send money without a bank.";
    watch.submit(1, transcript);
    const auto proposal = watch.candidate(1, now);
    require(proposal.has_value(), "The duplicate hypothesis fixture was not eligible");
    watch.submit(1, transcript);
    require(watch.current(1, *proposal), "An identical ASR hypothesis invalidated a current proposal");
}
void test_long_capture_keeps_a_bounded_recent_window() {
    constexpr std::size_t budget = 256;
    InterjectionWatch watch(budget);
    const auto now = InterjectionWatch::Clock::time_point{};
    std::string transcript;
    while (transcript.size() < 2048) transcript += "I am continuing my explanation with some more details. ";
    transcript += "The latest part contains the claim I would like you to consider. ";
    watch.submit(1, transcript);
    watch.submit(1, transcript + "I have another detail to explain.");
    const auto proposal = watch.candidate(1, now);
    require(proposal && proposal->text.size() <= budget && proposal->latest_text.size() <= budget,
            "A long capture stopped evaluating instead of using a bounded recent window");
    require(proposal->text.find("latest part contains the claim") != std::string::npos,
            "The bounded window omitted the latest stable context");
    require(proposal->source_offset > 0 && watch.current(1, *proposal),
            "A bounded proposal lost its source alignment");
    watch.submit(1, transcript + "I have another detail to explain. And one more thing.");
    const auto refreshed = watch.refresh(1, *proposal);
    require(!refreshed || refreshed->latest_text.size() <= budget,
            "Semantic refresh exceeded the model context budget");
    const auto next = watch.candidate(1, now + 2s);
    require(next && next->latest_text.size() <= budget,
            "A moving context window starved later candidates");
}

void test_asr_formatting_preserves_stability_and_semantic_freshness() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    watch.submit(1, "I am explaining my calculation. Seven times eight is fifty five");
    watch.submit(1, "i am explaining my calculation, seven times eight is fifty five and I will continue.");
    const auto proposal = watch.candidate(1, now);
    require(proposal && proposal->text.find("fifty five") != std::string::npos,
            "ASR capitalization or sentence punctuation erased stable words");
    watch.submit(1, "I am explaining my calculation. Seven times eight is fifty five and I will continue. More details follow.");
    const auto refreshed = watch.refresh(1, *proposal);
    require(refreshed && refreshed->latest_text.compare(0, refreshed->text.size(), refreshed->text) == 0 &&
            watch.compatible(1, *proposal),
            "ASR formatting changes discarded equivalent semantic context or broke model prefix alignment");
    watch.submit(1, "I am explaining my calculation. Seven times eight is fifty six and I will continue.");
    require(!watch.compatible(1, *proposal) && !watch.refresh(1, *proposal),
            "A substantive ASR correction reused the prior proposal");
}

void test_formatting_only_updates_do_not_repeat_inference() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    const std::string original = "I am explaining my calculation. Seven times eight is fifty five.";
    watch.submit(1, original);
    watch.submit(1, original + " I will continue.");
    require(watch.candidate(1, now).has_value(), "Formatting throttle fixture was not eligible");
    watch.submit(1, "i am explaining my calculation, seven times eight is fifty five, I will continue.");
    watch.candidate(1, now + 2s);
    // The latest draft can become stable once, but formatting alone must then stop scheduling checks.
    watch.submit(1, "I AM EXPLAINING MY CALCULATION. Seven times eight is fifty five. I will continue.");
    watch.candidate(1, now + 4s);
    watch.submit(1, "i am explaining my calculation, seven times eight is fifty five, I will continue.");
    require(!watch.candidate(1, now + 6s), "Formatting alone repeatedly scheduled model inference");
    const auto diagnostic = watch.status(1);
    require(diagnostic.find("latest_bytes=") != std::string::npos &&
            diagnostic.find("fifty") == std::string::npos,
            "Watch diagnostics omitted bounded metadata or exposed speech");
}

void test_numeric_punctuation_remains_semantically_significant() {
    InterjectionWatch watch(2048);
    const auto now = InterjectionWatch::Clock::time_point{};
    const std::string claim = "My measurement is 1.5 meters and I am describing its meaning";
    watch.submit(1, claim);
    watch.submit(1, claim + " in more detail.");
    const auto proposal = watch.candidate(1, now);
    require(proposal.has_value(), "Numeric punctuation fixture was not eligible");
    watch.submit(1, "My measurement is 1 5 meters and I am describing its meaning in more detail.");
    require(!watch.compatible(1, *proposal), "A changed numeric value survived punctuation normalization");
}

}

int main() {
    try {
        test_stability_revision_and_rate_limit();
        test_clear_reuse_and_cooldown();
        test_confirmed_word_boundary_does_not_delay_a_complete_claim();
        test_partial_word_is_not_treated_as_a_complete_claim();
        test_short_consistent_context_is_eligible_before_a_third_update();
        test_continuous_growth_does_not_starve_a_validated_proposal();
        test_revalidation_rejects_rewritten_context_and_accepts_word_completion();
        test_identical_hypotheses_preserve_freshness();
        test_long_capture_keeps_a_bounded_recent_window();
        test_asr_formatting_preserves_stability_and_semantic_freshness();
        test_numeric_punctuation_remains_semantically_significant();
        test_formatting_only_updates_do_not_repeat_inference();
        std::cout << "Interjection watch tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
