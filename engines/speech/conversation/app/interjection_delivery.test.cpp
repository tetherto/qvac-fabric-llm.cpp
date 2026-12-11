#include "interjection_delivery.h"

#include <algorithm>

#include <iostream>
#include <stdexcept>

using namespace qvac::conversation::app;
using namespace qvac::conversation;
using namespace std::chrono_literals;

namespace {
constexpr auto checked = "Bitcoin can be sent without a bank.";
constexpr auto proposal = "One thing I would consider is Bitcoin's volatility.";
constexpr auto changed = "Bitcoin can be sent without a bank. Wait, let's play a different game.";

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

struct FakeCapture {
    bool completed = false;
    bool race = false;
    bool forced = false;
    int endpoint_requests = 0;
    std::optional<std::vector<float>> wait_turn_for(std::chrono::milliseconds) {
        if (completed) return std::vector<float>{1.0f};
        return {};
    }
    bool request_endpoint() {
        ++endpoint_requests;
        if (race) completed = true;
        return forced;
    }
    std::vector<float> wait_turn() { return {1.0f}; }
};

struct FakeRecognizer : Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override { return {}; }
};

struct FakeModel : LanguageModel {
    int calls = 0;
    std::string expected_transcript = changed;
    void generate(const std::vector<Message> & messages, const TokenCallback & emit, Cancellation &) override {
        ++calls;
        require(messages.back().content == expected_transcript, "Ordinary generation lost the complete final request");
        emit("Let's play a different game.");
    }
};

struct FakeSynthesizer : Synthesizer {
    void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
        constexpr float sample = 0.1f;
        emit(&sample, 1, input_sample_rate);
    }
};

void require_ordinary_generation(const ListeningTurn & listening, const std::string & transcript = changed) {
    FakeRecognizer recognizer;
    FakeModel model;
    model.expected_transcript = transcript;
    FakeSynthesizer synthesizer;
    Cancellation cancellation;
    Pipeline pipeline(recognizer, model, synthesizer);
    const auto result = run_listening_turn(pipeline, listening, transcript, cancellation, {});
    require(model.calls == 1 && result.reply == "Let's play a different game.",
            "The completed user turn did not invoke ordinary generation");
    require(pipeline.history().back().content == result.reply,
            "A stale proposal entered conversation history");
}

void test_natural_and_raced_endpoints_discard_draft() {
    for (const bool race : {false, true}) {
        FakeCapture capture;
        capture.completed = !race;
        capture.race = race;
        bool accepted = false;
        const auto result = deliver_interjection(capture, proposal, checked, 100ms, [&] { accepted = true; });
        require(result && !result->samples.empty(), "Completed audio was lost");
        require(result->interjection.empty(), "Natural endpoint retained a partial-context reply");
        require(!accepted, "Natural endpoint announced an assistant interruption");
        require_ordinary_generation(*result);
        require(capture.endpoint_requests == (race ? 1 : 0), "Completed capture requested another endpoint");
        require(finalized_interjection(*result, changed).empty(), "Completed user turn bypassed ordinary generation");
    }
}

void test_forced_endpoint_reuses_only_unchanged_context() {
    FakeCapture capture;
    capture.forced = true;
    int accepted = 0;
    const auto result = deliver_interjection(capture, proposal, checked, 100ms, [&] { ++accepted; });
    require(result && result->interjection == proposal && accepted == 1,
            "An active assistant interruption was lost");
    require(finalized_interjection(*result, "  BITCOIN can be sent without a bank! ") == proposal,
            "Formatting-only final ASR discarded a checked contribution");
    FakeRecognizer recognizer;
    FakeModel model;
    FakeSynthesizer synthesizer;
    Cancellation cancellation;
    Pipeline pipeline(recognizer, model, synthesizer);
    const auto response = run_listening_turn(pipeline, *result, checked, cancellation, {});
    require(response.reply == proposal && model.calls == 0,
            "An unchanged checked snapshot regenerated an accepted interjection");
    require(finalized_interjection(*result, changed).empty(),
            "A late topic change reused a stale contribution");
    require_ordinary_generation(*result);
    require(finalized_interjection(*result, "").empty(),
            "Empty final recognition retained a draft");
}

void test_inactive_capture_discards_proposal() {
    FakeCapture capture;
    const auto result = deliver_interjection(capture, proposal, checked, 100ms, [] {
        throw std::runtime_error("Inactive capture announced an interruption");
    });
    require(!result && capture.endpoint_requests == 1,
            "An inactive capture manufactured a completed interjection turn");
}

void test_numeric_and_negation_changes_require_ordinary_generation() {
    for (const auto & pair : {std::pair{"The rate is 1.5 percent.", "The rate is 15 percent."},
                             std::pair{"Please interrupt.", "Please don't interrupt."}}) {
        ListeningTurn listening{{1.0f}, proposal, pair.first};
        require(finalized_interjection(listening, pair.second).empty(),
                "Meaningful final words retained a stale contribution");
        require_ordinary_generation(listening, pair.second);
    }
}
struct EndpointModel : LanguageModel {
    std::vector<std::string> replies = {"WAIT"};
    std::size_t calls = 0;
    void generate(const std::vector<Message> &, const TokenCallback & emit, Cancellation &) override {
        emit(replies.at(std::min(calls++, replies.size() - 1)));
    }
};

void test_forced_endpoint_revalidates_a_matching_suffix() {
    FakeCapture capture;
    capture.forced = true;
    const auto listening = deliver_interjection(capture, proposal, checked, 100ms, [] {}, true);
    require(bool(listening), "Forced endpoint did not retain its checked window");
    InterjectionConfig config;
    std::string prefix;
    while (prefix.size() <= config.maximum_partial_chars) prefix += "I am continuing my explanation. ";
    const auto transcript = prefix + "BITCOIN can be sent without a bank!";
    EndpointModel model;
    model.replies = {"SPEAK"};
    InterjectionEvaluator evaluator(model, config);
    Cancellation cancellation;
    const auto decision = plan_listening_reply(&evaluator, {}, *listening, transcript, cancellation);
    require(decision.kind == ListeningReplyKind::interjection && decision.text == proposal && model.calls == 1,
            "Matching final suffix was not accepted and revalidated within the interjection budget");
    require(finalized_interjection(*listening, transcript + " New topic.").empty(),
            "Extra words after the checked window did not invalidate the draft");
    require(finalized_interjection(*listening, prefix + "Altbitcoin can be sent without a bank!").empty(),
            "Checked text was incorrectly matched in the middle of a word");
}

constexpr auto correction_condition =
    "Hello, I want you to interrupt me only when you see that I am saying something that is wrong, okay? So I will start.";

void test_natural_endpoints_respect_correction_conditions() {
    EndpointModel model;
    FakeRecognizer recognizer;
    FakeSynthesizer synthesizer;
    Pipeline pipeline(recognizer, model, synthesizer);
    InterjectionEvaluator evaluator(model);
    Cancellation cancellation;
    const ListeningTurn natural{{1.0f}, {}, {}};
    for (const auto * input : {correction_condition,
             "Okay, I will continue my explanation. So the sky sometimes...",
             "The sky is usually blue because sunlight is scattered. At night there is no light that",
             "Let me continue talking about my sunlight explanation.",
             "The sky is usually blue during the day and usually dark at night."}) {
        const auto decision = plan_listening_reply(&evaluator, pipeline.history(), natural, input, cancellation);
        require(decision.kind == ListeningReplyKind::listen, "A VAD endpoint bypassed correction-only listening");
        const auto result = execute_listening_reply(pipeline, decision, input, cancellation, {});
        require(result.reply.empty() && pipeline.history().back().content == input,
                "Quiet endpoint lost user context or manufactured an acknowledgement");
    }
}

void test_endpoint_correction_and_explicit_question() {
    EndpointModel model;
    model.replies = {"ERROR", "Actually, one plus one equals two.", "SPEAK", "Here is the explanation."};
    FakeRecognizer recognizer;
    FakeSynthesizer synthesizer;
    Pipeline pipeline(recognizer, model, synthesizer);
    Cancellation cancellation;
    pipeline.observe_text(correction_condition, cancellation);
    InterjectionEvaluator evaluator(model);
    const ListeningTurn natural{{1.0f}, {}, {}};
    const std::string wrong = "One plus one equals three.";
    const auto correction = plan_listening_reply(&evaluator, pipeline.history(), natural, wrong, cancellation);
    require(correction.kind == ListeningReplyKind::interjection, "A real endpoint correction was suppressed");
    const auto result = execute_listening_reply(pipeline, correction, wrong, cancellation, {});
    require(result.reply == "Actually, one plus one equals two." && model.calls == 3,
            "A checked correction regenerated an unrestricted full reply");
    const std::string question = "Can you explain why the sky is blue?";
    const auto ordinary = plan_listening_reply(&evaluator, pipeline.history(), natural, question, cancellation);
    require(ordinary.kind == ListeningReplyKind::ordinary, "Correction-only mode swallowed an explicit question");
    require(execute_listening_reply(pipeline, ordinary, question, cancellation, {}).reply == "Here is the explanation.",
            "Explicit handoff failed to invoke normal dialogue");
}

void test_stale_forced_draft_does_not_fall_back_to_a_paragraph() {
    EndpointModel model;
    InterjectionEvaluator evaluator(model);
    Cancellation cancellation;
    const std::vector<Message> history = {{"user", correction_condition}};
    const ListeningTurn forced{{1.0f}, "Actually, the sky is not orange because of lava.", "The sky is orange because of lava."};
    const auto quiet = plan_listening_reply(&evaluator, history, forced,
        "I thought it was lava, but I will continue my explanation. The sky sometimes...", cancellation);
    require(quiet.kind == ListeningReplyKind::listen, "Invalidated forced draft became an unrestricted reply");
    const auto changed_question = plan_listening_reply(&evaluator, history, forced,
        "Wait, no, stop and explain what blockchain is.", cancellation);
    require(changed_question.kind == ListeningReplyKind::ordinary, "A new explicit request was lost after a stale draft");
    const auto disabled_check = plan_listening_reply(&evaluator, history, {}, "One plus one equals three.", cancellation, false);
    require(disabled_check.kind == ListeningReplyKind::listen, "Disabled inference relaxed the user's spoken condition");
}
}

int main() {
    try {
        test_natural_and_raced_endpoints_discard_draft();
        test_forced_endpoint_reuses_only_unchanged_context();
        test_inactive_capture_discards_proposal();
        test_forced_endpoint_revalidates_a_matching_suffix();
        test_numeric_and_negation_changes_require_ordinary_generation();
        test_natural_endpoints_respect_correction_conditions();
        test_endpoint_correction_and_explicit_question();
        test_stale_forced_draft_does_not_fall_back_to_a_paragraph();
        std::cout << "Interjection delivery tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
