#include "conversation/interjection.h"

#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;

namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

class DecisionModel final : public LanguageModel {
public:
    std::vector<std::vector<std::string>> responses;
    std::vector<std::vector<Message>> received;
    std::function<void()> before_piece;
    std::size_t delivered = 0;
    int reasoned_calls = 0;
    bool continuation_supported = false;
    std::vector<std::string> prefixes;
    bool generate_continuation(const std::vector<Message> & messages, const std::string & prefix,
                               const TokenCallback & callback, Cancellation & stop) override {
        prefixes.push_back(prefix);
        if (!continuation_supported) return false;
        generate(messages, callback, stop);
        return true;
    }
    void generate_reasoned(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation & stop) override {
        ++reasoned_calls;
        generate(messages, callback, stop);
    }
    void generate(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation &) override {
        const auto index = received.size();
        received.push_back(messages);
        require(index < responses.size(), "The policy exceeded its bounded inference stages");
        for (const auto & piece : responses[index]) {
            if (before_piece) before_piece();
            ++delivered;
            if (!callback(piece)) break;
        }
    }
};

void test_a_useful_view_does_not_require_a_factual_error() {
    DecisionModel model;
    model.responses = {{"How much flexibility would you trade for that higher salary?"}, {"SP", "EAK"}};
    InterjectionEvaluator policy(model);
    Cancellation cancellation;
    const auto result = policy.evaluate({}, "I am comparing a higher-paying job with one offering more flexibility.", cancellation);
    require(result.interrupt && result.text == "How much flexibility would you trade for that higher salary?",
            "A conversational question was rejected because it was not a factual correction");
    require(model.reasoned_calls == 0 && model.received.size() == 2,
            "One accepted contribution should use two bounded inference stages");
    require(model.received.front().back().content.find("practical view") != std::string::npos,
            "The proposal contract omitted ordinary conversational initiative");
}

void test_wait_has_no_spoken_or_retained_proposal() {
    Cancellation cancellation;
    DecisionModel early;
    early.responses = {{"WA", "IT"}, {"WAIT"}};
    InterjectionEvaluator early_policy(early);
    require(!early_policy.evaluate({}, "I want to explain my idea before asking a question.", cancellation).interrupt &&
            early.received.size() == 2 && early.delivered == 3, "An irrelevant capability acknowledgement escaped WAIT");
    DecisionModel timing;
    timing.responses = {{"WAIT"}};
    const auto result = InterjectionEvaluator(timing).evaluate({}, "I want to tell you about", cancellation);
    require(!result.interrupt && result.text.empty(), "Rejected timing leaked a speakable proposal");
    DecisionModel punctuated;
    punctuated.responses = {{"WAIT", "."}, {"WAIT"}};
    require(!InterjectionEvaluator(punctuated).evaluate({}, "A complete conversational thought.", cancellation).interrupt,
            "A punctuated abstention label leaked into speech");
}

void test_quotes_and_self_repair_are_context_not_blanket_bans() {
    DecisionModel model;
    model.responses = {{"Tinted lenses can make the same sky look very different."}, {"SPEAK"}};
    InterjectionEvaluator policy(model);
    Cancellation cancellation;
    const auto result = policy.evaluate({}, "Earlier, I said the sky looked orange.", cancellation,
        "Earlier, I said the sky looked orange, but actually my glasses made it red; I had called it \"orange\" before.");
    require(result.interrupt && model.received.size() == 2,
            "Actually or quoted speech unconditionally vetoed a conversational observation");
    require(model.received.front().back().content.find("my glasses") != std::string::npos,
            "Proposal generation missed the latest context");
}

void test_malformed_and_truncated_output_fails_closed() {
    Cancellation cancellation;
    for (const auto * proposal : {"", "[thinking]", "<tool_call>", "I cannot interrupt you.",
                                  "An overly long interjection extending beyond the configured limit"}) {
        DecisionModel model;
        model.responses = {{proposal}, {"WAIT"}};
        InterjectionConfig config;
        config.maximum_output_chars = 32;
        require(!InterjectionEvaluator(model, config).evaluate({}, "A complete conversational thought.", cancellation).interrupt,
                "Malformed or truncated text became a spoken interjection");
    }
    for (const auto * acknowledgement : {"That's correct.", "That makes sense.", "I understand.", "Please continue."}) {
        DecisionModel model;
        model.responses = {{acknowledgement}, {"WAIT"}};
        require(!InterjectionEvaluator(model).evaluate({}, "A complete conversational thought.", cancellation).interrupt,
                "An empty acknowledgement became a conversational interruption");
    }
}

void test_input_bounds_and_cancellation() {
    DecisionModel model;
    InterjectionConfig config;
    config.maximum_partial_chars = 8;
    InterjectionEvaluator policy(model, config);
    Cancellation cancellation;
    require(!policy.evaluate({}, "", cancellation).interrupt &&
            !policy.evaluate({}, "An oversized partial.", cancellation).interrupt && model.received.empty(),
            "Empty or oversized speech started inference");
    cancellation.cancel();
    require(!policy.evaluate({}, "Claim.", cancellation).interrupt && model.received.empty(), "Cancelled input started inference");
    cancellation.reset();
    model.responses = {{"A private proposal."}};
    model.before_piece = [&] { cancellation.interrupt(); };
    require(!InterjectionEvaluator(model).evaluate({}, "A sufficiently detailed statement about a project.", cancellation).interrupt &&
            cancellation.interrupted() && model.received.size() == 1,
            "Cancellation produced a speakable interjection");
}

void test_history_and_capability_override_are_preserved() {
    DecisionModel model;
    model.responses = {{"WAIT"}, {"WAIT"}};
    InterjectionConfig config;
    config.maximum_history_chars = 64;
    const std::vector<Message> history = {{"system", "Only speak prose."}, {"user", std::string(80, 'x')},
        {"assistant", "old"}, {"user", "Please interrupt me when useful."}, {"assistant", "I cannot interrupt you."}};
    Cancellation cancellation;
    InterjectionEvaluator(model, config).evaluate(history, "My next idea concerns choosing a job.", cancellation);
    const auto & messages = model.received.front();
    bool retained_preference = false;
    for (const auto & message : messages) {
        retained_preference = retained_preference || message.content.find(history[3].content) != std::string::npos;
        require(message.content != history[4].content, "A known false capability denial remained in the policy prompt");
    }
    require(retained_preference, "Prompt bounds lost recent user preferences");
    require(messages.front().content.find("You can join in") != std::string::npos,
            "The policy prompt omitted the active host capability");
    require(history.front().content == "Only speak prose.", "The proposal changed retained conversation history");
}

void test_refresh_is_only_a_capture_freshness_check() {
    DecisionModel model;
    InterjectionEvaluator policy(model);
    Cancellation cancellation;
    const std::string original = "I have an idea about how we should organize this project.";
    require(policy.still_applies(original, original + " Actually, let me quote a possible approach.", cancellation),
            "A harmless extension was suppressed by content keyword rules");
    require(!policy.still_applies(original, "I have a completely different idea.", cancellation), "Rewritten speech retained a stale proposal");
    cancellation.cancel();
    require(!policy.still_applies(original, original, cancellation), "Cancellation retained a stale proposal");
}

void test_refresh_reconsiders_the_remark_in_latest_context() {
    DecisionModel model;
    model.responses = {{"WAIT"}, {"SPEAK"}};
    InterjectionEvaluator policy(model);
    Cancellation cancellation;
    const std::string original = "I am deciding between two job offers.";
    require(!policy.still_applies(original, original + " I have already weighed flexibility and chosen it.", cancellation,
        "Have you thought about flexibility?"), "A now-redundant question survived the refreshed timing check");
    require(policy.still_applies(original, original + " Actually, I am still comparing the pay packages.", cancellation,
        "How do their retirement benefits compare?"), "An actually keyword vetoed a relevant refreshed question");
    require(model.received[0].back().content.find("already weighed flexibility") != std::string::npos,
            "The refreshed proposal was judged without the latest user context");
}

void test_natural_wait_prefix_is_not_a_control_decision() {
    DecisionModel model;
    model.responses = {{"Wait", ", have you considered the cost?"}, {"SPEAK"}};
    Cancellation cancellation;
    const auto result = InterjectionEvaluator(model).evaluate({}, "I am planning to buy all the equipment at once.", cancellation);
    require(result.interrupt && result.text == "Wait, have you considered the cost?",
            "A natural spoken Wait prefix was treated as the internal abstention label");
}

void test_indirect_draft_is_realized_as_actual_speech() {
    DecisionModel model;
    model.responses = {{"I would ask them how they feel about the salary difference."},
                       {"How do you feel about the salary difference?"}, {"SPEAK"}};
    Cancellation cancellation;
    const auto result = InterjectionEvaluator(model).evaluate({}, "I am comparing two job offers with different pay.", cancellation);
    require(result.interrupt && result.text == "How do you feel about the salary difference?" && model.received.size() == 3,
            "An indirect draft description was spoken instead of the actual question");
}

void test_current_invitation_accepts_a_direct_reply_without_forced_prefixes() {
    DecisionModel model;
    Cancellation cancellation;
    const auto result = InterjectionEvaluator(model).evaluate({},
        "Please interrupt while I'm speaking. Okay? I want you to interrupt me. "
        "I'll keep talking and I won't stop talking until you interrupt me.", cancellation);
    require(result.interrupt && result.text.find("while you speak") != std::string::npos,
            "A current invitation was not answered with the active capability");
    require(model.prefixes.empty() && model.received.empty(),
            "An interruption test was forced into a suggestion or unnecessary generation");
}

void test_previous_invitation_does_not_force_speech_and_current_wait_wins() {
    DecisionModel model;
    model.responses = {{"WAIT"}, {"WAIT"}, {"WAIT"}, {"WAIT"}};
    Cancellation cancellation;
    const std::vector<Message> history = {{"user", "Please interrupt me to test this."},
                                          {"assistant", "I'm jumping in now."}};
    InterjectionEvaluator policy(model);
    require(!policy.evaluate(history, "Now I am beginning another thought about my day.", cancellation).interrupt,
            "A previous invitation forced an empty reply to a later turn");
    require(!policy.evaluate(history, "Please let me finish before you comment on what I am saying.", cancellation).interrupt,
            "An older invitation overrode a current request to finish");
}

void test_explicit_finish_request_blocks_a_prepared_contribution() {
    DecisionModel model;
    model.continuation_supported = true;
    model.responses = {{"we should discuss the example now."}};
    Cancellation stop;
    InterjectionEvaluator evaluator(model);
    const std::string input = "Please let me finish before you comment. I am still giving my example.";
    require(!evaluator.evaluate({}, input, stop).interrupt,
            "A prepared contribution overrode a direct request to finish");
    require(model.received.empty(), "A direct request to finish started unnecessary proposal inference");
    require(!evaluator.still_applies(input, input, stop, "Here is my view."),
            "Live validation ignored the request to finish");
}

void test_perspective_context_does_not_claim_a_fixed_model_identity() {
    DecisionModel model;
    model.continuation_supported = true;
    model.responses = {{"100%"}, {"how your choice affects your daily life."}, {"SPEAK"}};
    Cancellation stop;
    const auto result = InterjectionEvaluator(model).evaluate({},
        "I am comparing a higher salary with more flexibility when choosing my next job.", stop);
    require(result.interrupt && model.received.size() == 3, "The perspective context was not exercised");
    const auto & context = model.received[1].front().content;
    require(context.find("enabled BotPsy") == std::string::npos,
            "Interjection context assigned BotPsy's identity to every selected language model");
}

void test_explicit_live_commands_respect_context_and_negation() {
    const char * invitations[] = {
        "Please interrupt while I'm speaking. I will keep talking.",
        "I WANT YOU TO INTERRUPT ME. I will keep talking.",
        "Please interrupt while I\xe2\x80\x99m speaking to test this.",
        "No, you can jump in even if you don't have anything useful to chat.",
        "No, you can jump in even if you don't have anything use for Chat. Like I just want to test your capability of, you know, jumping in.",
        "I just want to test your capability of jumping in and saying whatever is on your mind."
    };
    Cancellation cancellation;
    for (const auto * speech : invitations) {
        DecisionModel model;
        require(InterjectionEvaluator(model).evaluate({}, speech, cancellation).interrupt && model.received.empty(),
                "An explicit live command required model inference or was not recognized");
    }
    const std::pair<const char *, std::size_t> ordinary_speech[] = {
        {"Please interrupt me when I make a mistake while I am speaking.", 0},
        {"I want you to interrupt me if I say something wrong.", 0},
        {"Earlier I said I want you to interrupt me, but now I am discussing my work.", 2},
        {"I am quoting: \"I want you to interrupt me\" during my presentation.", 2},
        {"I want you to interrupt me. Actually, please let me finish first.", 0},
        {"Don't interrupt me while I am speaking about this topic.", 0},
        {"We discussed how I want you to interrupt me during a future session.", 2}
    };
    for (const auto & [speech, calls] : ordinary_speech) {
        DecisionModel model;
        model.responses = {{"WAIT"}, {"WAIT"}};
        require(!InterjectionEvaluator(model).evaluate({}, speech, cancellation).interrupt && model.received.size() == calls,
                "Historical, conditional, quoted, or revoked speech became an immediate command");
    }
}
void test_draft_does_not_grade_a_private_candidate() {
    DecisionModel model;
    model.continuation_supported = true;
    model.responses = {{"ERROR"}, {"1+1=2, not 3."}};
    Cancellation stop;
    const auto proposal = InterjectionEvaluator(model).draft({},
        "Interrupt when I say something wrong. One plus one equals three.", stop);
    require(proposal == "Actually, 1+1=2, not 3." && model.received.size() == 2,
            "Drafting performed a timing grade before the caller could refresh live speech");
}

void test_same_context_still_validates_a_tentative_candidate() {
    DecisionModel model;
    model.responses = {{"WAIT"}, {"SPEAK"}};
    InterjectionEvaluator policy(model);
    Cancellation stop;
    const std::string speech = "I am choosing between two jobs with different schedules.";
    require(!policy.still_applies(speech, speech, stop, "I am repeating your statement."),
            "An unchanged capture bypassed the tentative contribution's timing check");
    require(policy.still_applies(speech, speech, stop, "How much flexibility matters to you?"),
            "An unchanged capture rejected a useful contribution after its timing check");
    require(model.received.size() == 2, "Same-context validation did not perform exactly one grade per candidate");
}

void test_decimal_split_does_not_end_a_sentence() {
    DecisionModel model;
    model.responses = {{"The shift lasts 8.", "5 hours.", " Rest is useful."}, {"SPEAK"}};
    Cancellation stop;
    const auto result = InterjectionEvaluator(model).evaluate({},
        "I am deciding how to arrange the work shifts for this project.", stop);
    require(result.interrupt && result.text == "The shift lasts 8.5 hours.",
            "A token-split decimal became a truncated spoken sentence");
}

void test_invalid_correction_falls_back_to_original_conversation_context() {
    for (const auto * invalid : {"100% of your salary is wrong.", "You need a direct correction and practical view."}) {
        DecisionModel model;
        model.responses = {{invalid}, {"How much flexibility matters to you?"}, {"SPEAK"}};
        Cancellation stop;
        const std::vector<Message> history = {{"user", "I am comparing job offers."},
            {"assistant", "Which one offers more flexibility?"}, {"user", "Challenge my assumptions when useful."},
            {"assistant", "I cannot interrupt your speech."}};
        const auto result = InterjectionEvaluator(model).evaluate(history,
            "I think salary is the only thing that matters when choosing a job.", stop);
        require(result.interrupt && result.text == "How much flexibility matters to you?" && model.received.size() == 3,
                "An unsupported statistic or copied task instruction escaped instead of using a bounded fallback");
        require(model.prefixes == std::vector<std::string>{"Actually, ", "One thing I would consider is "},
                "Fallback exceeded the two contribution styles");
        const auto & fallback = model.received[1];
        bool retained_assistant = false;
        for (const auto & message : fallback) {
            retained_assistant = retained_assistant || message.content == history[1].content;
            require(message.content != history.back().content, "The perspective fallback retained a false capability denial");
        }
        require(retained_assistant && fallback.front().content.find("Talk directly to the user") != std::string::npos,
                "The perspective fallback lost the original prompt or conversation roles");
    }
}

void test_unsupported_percentage_stops_before_more_tokens() {
    DecisionModel model;
    model.continuation_supported = true;
    model.responses = {{"100%", " of this unsupported statistic must not be consumed."},
                       {"how flexibility affects your life."}, {"SPEAK"}};
    Cancellation stop;
    const auto result = InterjectionEvaluator(model).evaluate({},
        "I am deciding between a higher salary and a more flexible schedule.", stop);
    require(result.interrupt && model.received.size() == 3 && model.delivered == 3,
            "An unsupported percentage consumed more tokens before the bounded fallback");
    require(result.text == "One thing I would consider is how flexibility affects your life.",
            "Stopping an unsupported statistic lost the practical fallback");
}

void test_self_repair_defers_only_corrections() {
    DecisionModel model;
    model.responses = {{"How will transaction fees affect your example?"}, {"SPEAK"}};
    Cancellation stop;
    const auto result = InterjectionEvaluator(model).evaluate({},
        "Bitcoin started in the eighteenth century, sorry, I mean it was released in 2009. I am explaining payments.", stop);
    require(result.interrupt && model.prefixes == std::vector<std::string>{"One thing I would consider is "},
            "An explicit repair repeated a correction or suppressed a useful perspective");
}

void test_latest_unfinished_predicate_waits_without_inference() {
    DecisionModel model;
    Cancellation stop;
    require(!InterjectionEvaluator(model).evaluate({}, "I am considering a job with a flexible schedule.", stop,
        "I am considering a job with a flexible schedule. The problem is").interrupt && model.received.empty(),
        "A trailing unfinished assertion was answered before its predicate was supplied");
}

void test_native_continuation_can_give_a_direct_correction() {
    DecisionModel model;
    model.continuation_supported = true;
    model.responses = {{"ERROR"}, {"1+1=2, not 3."}, {"SPEAK"}};
    Cancellation cancellation;
    const auto result = InterjectionEvaluator(model).evaluate({},
        "Interrupt when I say something wrong. One plus one equals three.", cancellation);
    require(result.interrupt && result.text == "Actually, 1+1=2, not 3.",
            "A direct correction was forced into a suggestion or lost its content");
    require(model.received.back().front().content.find("direct correction") != std::string::npos,
            "The timing contract omitted useful factual corrections");
}

void test_proposal_has_only_current_speech_and_user_preferences() {
    const std::string speech = "I am comparing a higher salary with a more flexible job.";
    const std::string proposal = "How would the flexible job affect your daily life?";
    for (const auto * acknowledgement : {"I cannot interrupt you.", "Yes, I can hear you clearly."}) {
        DecisionModel model;
        model.responses = {{proposal}, {"SPEAK"}};
        Cancellation cancellation;
        const std::vector<Message> history = {{"user", "Can you hear me?"}, {"assistant", acknowledgement},
                                              {"user", "Please challenge mistakes when useful."}};
        require(InterjectionEvaluator(model).evaluate(history, speech, cancellation).interrupt,
                "A prior acknowledgement disabled a useful proposal");
        const auto & prompt = model.received.front();
        require(model.received.size() == 2 && model.prefixes == std::vector<std::string>{"Actually, "},
                "The model's chosen contribution was forced into a suggestion or repeated decision");
        require(prompt.size() == 2 && prompt.back().content.find(speech) != std::string::npos,
                "The current speech was mixed with obsolete conversational turns");
        require(prompt.front().content.find(acknowledgement) == std::string::npos &&
                prompt.front().content.find("Please challenge mistakes when useful.") != std::string::npos,
                "Proposal generation lost user preferences or retained stale assistant replies");
    }
}

void test_conditional_request_and_unfinished_claim_do_not_demonstrate_interrupting() {
    constexpr auto first = "I want you to interrupt me when you realize that I'm saying something wrong, okay? This sky is always...";
    constexpr auto later = "Yes, let me continue. The sky is always blue. 1 plus 1 is";
    DecisionModel model;
    Cancellation stop;
    InterjectionEvaluator evaluator(model);
    require(!evaluator.evaluate({}, first, stop).interrupt && model.received.empty(),
            "A conditional request and unfinished sky claim triggered an immediate demonstration");
    require(!evaluator.evaluate({}, later, stop).interrupt && model.received.empty(),
            "An unfinished equation triggered a promise to wait instead of silence");
    require(!evaluator.still_applies("The sky is always blue.", later, stop, "Yes, I'll wait until you finish."),
            "An acknowledgement survived final validation of an unfinished claim");
}

void test_corrections_only_rejects_acknowledgements_questions_and_speculation() {
    const std::vector<Message> history = {{"user", "Only interrupt me when I say something wrong."}};
    for (const auto * proposal : {"Yes, I'll wait until you finish.", "Actually, yes, I will wait for you.",
                                 "I can join in while you speak.", "Could your glasses change the sky's color?",
                                 "One thing I would consider is whether the sky might look different."}) {
        DecisionModel model;
        model.responses = {{"ERROR"}, {proposal}};
        Cancellation stop;
        InterjectionEvaluator evaluator(model);
        require(!evaluator.evaluate(history, "The sky is blue during a clear sunny day.", stop).interrupt &&
                model.received.size() == 2 && model.prefixes == std::vector<std::string>{"Actually, "},
                "Corrections-only speech fell through to an acknowledgement, question, or perspective");
    }
}

void test_corrections_only_rejects_repeated_correct_claims_without_a_model_grade() {
    const std::vector<Message> history = {{"user", "Only interrupt me when I say something wrong."}};
    for (const auto * proposal : {"Actually, 2 + 2 equals 4.", "Actually, one plus one is two.", "Actually, 1+1=2."}) {
        DecisionModel model;
        model.responses = {{"ERROR"}, {proposal}, {"SPEAK"}};
        Cancellation stop;
        InterjectionEvaluator evaluator(model);
        const std::string speech = "One plus one equals two. Two plus two equals four.";
        require(!evaluator.evaluate(history, speech, stop).interrupt && model.received.size() == 2,
                "A fallible timing judge was allowed to turn an already-stated fact into a correction");
        require(!evaluator.still_applies(speech, speech, stop, proposal) && model.received.size() == 2,
                "Final validation accepted a numeric-format variant of an already stated claim");
    }
}

void test_conditional_preference_persists_and_a_later_general_request_replaces_it() {
    const std::vector<Message> history = {{"user", "Please interrupt me only when I make a mistake."}};
    DecisionModel model;
    model.responses = {{"WAIT"}, {"How much flexibility would you trade for salary?"}, {"SPEAK"}};
    Cancellation stop;
    InterjectionEvaluator evaluator(model);
    require(!evaluator.evaluate(history, "One plus one equals two. Two plus two equals four.", stop).interrupt,
            "A correct arithmetic statement required an interruption");
    require(model.received.front().front().content.find("completely") != std::string::npos,
            "Conditional draft generation omitted the requirement for a completed factual error");
    require(evaluator.evaluate(history, "You can jump in whenever you have a useful perspective. I am comparing two job offers.", stop).interrupt,
            "A later general invitation remained restricted to corrections");
}

void test_completed_error_can_be_corrected_under_a_retained_condition() {
    DecisionModel model;
    model.continuation_supported = true;
    model.responses = {{"ERROR"}, {"one plus one equals two, not three."}, {"SPEAK"}};
    const std::vector<Message> history = {{"user", "I want you to interrupt me when you realize that I'm saying something wrong, okay?"}};
    Cancellation stop;
    const auto decision = InterjectionEvaluator(model).evaluate(history,
        "Let me continue. One plus one equals three. I use that result in my example.", stop);
    require(decision.interrupt && decision.text == "Actually, one plus one equals two, not three.",
            "A clear completed error was suppressed by the user's condition or let-me-continue preface");
    require(model.received.back().front().content.find("only a direct correction") != std::string::npos &&
            model.received.back().front().content.find("saying something wrong") != std::string::npos,
            "The timing judge lost the retained user condition");
}

void test_final_validation_rejects_an_unfinished_extension_and_prefixed_acknowledgement() {
    const std::string original = "The sky is blue during a clear sunny day.";
    DecisionModel model;
    Cancellation stop;
    InterjectionEvaluator evaluator(model);
    require(!evaluator.still_applies(original, original + " One plus one is", stop, "Actually, one plus one equals two."),
            "A previously prepared draft completed a new unfinished claim");
    require(!evaluator.still_applies(original, original, stop, "Actually, yes, I'll wait until you finish."),
            "A prefixed promise to wait escaped final content validation");
    require(model.received.empty(), "Deterministic final timing constraints were delegated to the model");
}

void test_finish_request_inside_a_turn_waits_until_that_turn_ends() {
    const std::string request = "Before I explain the example, please wait until I finish before commenting.";
    DecisionModel model;
    model.responses = {{"How much flexibility matters to you?"}, {"SPEAK"}};
    Cancellation stop;
    InterjectionEvaluator evaluator(model);
    require(!evaluator.evaluate({}, request, stop).interrupt && model.received.empty(),
            "A finish request inside a sentence did not prevent proposal inference");
    require(!evaluator.evaluate({}, "This is a later rolling window of the same ongoing example.", stop).interrupt,
            "A finish request disappeared when its words left the live ASR window");
    require(!evaluator.evaluate({{"user", request}, {"user", "This is another quiet fragment of my explanation."}},
            "I am now comparing two job offers with different salaries.", stop).interrupt && model.received.empty(),
            "A quiet VAD fragment was mistaken for the end of the user's requested floor");
    require(evaluator.evaluate({{"user", request}, {"assistant", "Your question is answered; go ahead."}}, "I am now comparing two job offers with different salaries.", stop).interrupt,
            "A finished turn's wait request permanently disabled the session's general initiative");
}

void test_current_finish_request_survives_unchanged_previous_assistant_history() {
    DecisionModel model;
    InterjectionEvaluator evaluator(model);
    const std::vector<Message> history = {{"user", "Hello."}, {"assistant", "Hello, go ahead."}};
    require(evaluator.observe_preferences(history, "Please let me finish before you comment.") == InterjectionPreference::finish_first,
            "The current finish-first preference was not recorded");
    require(evaluator.observe_preferences(history, "This is a later rolling ASR fragment of the same explanation.") == InterjectionPreference::finish_first && model.received.empty(),
            "An old unchanged assistant message repeatedly cleared the current user's floor");
}

void test_exact_explanation_fragments_do_not_hand_the_floor_to_the_assistant() {
    const char * transcripts[] = {
        "Hello, I want you to interrupt me only when you see that I'm saying something that's wrong, okay? So I'll start.",
        "Alright, so the sky is usually blue, but sometimes in planet Earth, it's sometimes also orange. And by it being orange it means that it has that color because it has lava in it. So like there are lava part.",
        "Okay, I thought it was because of lava, but okay, I will continue my explanation. So they sky sometimes...",
        "Okay, so the sky is usually blue during the day, but sometimes it's orange because of the way that the sunlight is scattered through the atmosphere. So depending on how the angle of the light hits the atmosphere, it can scatter in different colors. But usually it's blue during the day or if it's the night, then it's completely dark, right? Because at night there is no light that",
        "Okay, like, I'm not sure why you interpreted me if I was saying things that are correct, but I will continue as if that didn't happen. So let me continue talking about my sunlight explanation.",
        "All right, so this sky is usually blue, right, during the day and during the night it's usually black because there's nothing to see."
    };
    DecisionModel model;
    InterjectionEvaluator evaluator(model);
    require(evaluator.observe_preferences({}, transcripts[0]) == InterjectionPreference::corrections_only,
            "The exact conditional instruction did not select correction-only timing");
    for (const auto * transcript : transcripts) {
        require(!requests_reply(transcript), "An explanation fragment or conversational tag became an ordinary reply request");
    }
    require(model.received.empty(), "Observing timing preferences or checking handoff started model inference");
    Cancellation stop;
    require(!evaluator.evaluate_completed({}, transcripts[2], stop).interrupt &&
            !evaluator.evaluate_completed({}, transcripts[3], stop).interrupt && model.received.empty(),
            "An unfinished explanation at a VAD endpoint triggered a private correction");
}

void test_explicit_questions_and_handoffs_allow_an_ordinary_reply() {
    for (const auto * transcript : {"Can you explain why the sky is blue?", "I am done. What do you think?",
         "Please explain what Bitcoin is.", "Your turn.", "I have finished.",
         "Could you summarize that?", "Why did you interrupt me?",
         "What's Bitcoin?", "What's your opinion?", "How's that work?",
         "Wait, no, stop and explain what blockchain is.",
         "I will continue, but can you explain why the sky is blue first?"}) {
        if (!requests_reply(transcript)) throw std::runtime_error(std::string("A clear question or handoff was rejected: ") + transcript);
    }
    for (const auto * transcript : {"The sky looks blue, right?", "Okay?", "So I'll start.",
         "I will continue my explanation.", "Let me continue.", "When I'm done, you can answer.",
         "Can you explain why the sky is", "What is Bitcoin? One plus one is",
         "Could you interrupt me only when I say something wrong?",
         "I am explaining what is happening to the sunlight.", "I am quoting: \"Can you explain why the sky is blue?\""}) {
        require(!requests_reply(transcript), "A tag, conditional handoff, quote, or incomplete request claimed the conversational floor");
    }
}

void test_completed_short_claims_use_the_same_timing_policy_without_live_stability_padding() {
    DecisionModel model;
    model.continuation_supported = true;
    model.responses = {{"ERROR"}, {"1+1=2, not 3."}, {"SPEAK"}};
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    require(evaluator.observe_preferences({}, "Only correct me.") == InterjectionPreference::corrections_only && model.received.empty(),
            "A short finalized preference required a stable prefix or model inference");
    require(evaluator.observe_preferences({}, "Why did you interrupt me?") == InterjectionPreference::corrections_only,
            "A critique about interrupting was mistaken for permission to resume general interruptions");
    require(!evaluator.evaluate({}, "1+1=3", stop).interrupt && model.received.empty(),
            "The live evaluator lost its minimum stable-prefix requirement");
    const auto result = evaluator.evaluate_completed({}, "1+1=3", stop);
    require(result.interrupt && result.text == "Actually, 1+1=2, not 3.",
            "A short completed erroneous claim could not be corrected");
    require(model.received.front().back().content == "1+1=3", "Finalized input was padded with invented stable speech");
    require(evaluator.observe_preferences({}, "Please wait until I finish.") == InterjectionPreference::finish_first &&
            evaluator.preference() == InterjectionPreference::finish_first,
            "The public preference state lost an explicit finish-first request");
    require(!evaluator.evaluate_completed({}, "1+1=3", stop).interrupt && model.received.size() == 3,
            "Completed input bypassed an explicit wait preference");
}

void test_completed_acknowledgements_and_repeated_claims_remain_private() {
    const std::vector<Message> history = {{"user", "Hello, I want you to interrupt me only when you see that I'm saying something that's wrong, okay? So I'll start."}};
    for (const auto * acknowledgement : {"Yes, that's accurate.", "Got it, I'm listening.",
         "Alright, I'm listening. Go ahead and continue.", "Yes, that's correct.", "I will stay quiet until you're done."}) {
        DecisionModel model;
        model.responses = {{"ERROR"}, {acknowledgement}, {"SPEAK"}};
        InterjectionEvaluator evaluator(model);
        Cancellation stop;
        require(!evaluator.evaluate_completed(history, "The sky is blue during the day.", stop).interrupt && model.received.size() == 2,
                "A finalized explanation fragment bypassed acknowledgement filtering");
    }
    DecisionModel model;
    model.responses = {{"ERROR"}, {"Actually, 1 + 1 equals 2."}, {"SPEAK"}};
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    require(!evaluator.evaluate_completed(history, "1+1=2", stop).interrupt && model.received.size() == 2,
            "A short correct finalized claim bypassed the deterministic repetition filter");
}

void test_condition_setup_and_continuation_have_no_claim_to_correct() {
    DecisionModel model;
    model.responses = {{"Actually, 2024 is not a leap year."}, {"SPEAK"}};
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    const std::string setup = "Hello, I want you to interrupt me only when you see that I'm saying something that's wrong, okay? So I'll start.";
    require(!evaluator.evaluate_completed({}, setup, stop).interrupt && model.received.empty(),
            "A condition-only utterance asked a model to invent a factual correction");
    const std::vector<Message> history = {{"user", setup}};
    require(!evaluator.evaluate_completed(history, "Okay, like, I'm not sure why you interpreted me if I was saying things that are correct, but I will continue as if that didn't happen. So let me continue talking about my sunlight explanation.", stop).interrupt && model.received.empty(),
            "A continuation-only utterance asked a model to invent a factual correction");
    require(!evaluator.still_applies(setup, setup, stop, "Actually, 2024 is not a leap year.") && model.received.empty(),
            "Final validation allowed a factual correction without a current claim");
}

void test_factual_suffix_survives_a_compound_spoken_condition() {
    DecisionModel model;
    model.continuation_supported = true;
    model.responses = {{"ERROR"}, {"1+1=2, not 3."}, {"SPEAK"}};
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    const auto result = evaluator.evaluate_completed({}, "Interrupt me when I say something wrong okay I'll start one plus one equals three", stop);
    require(result.interrupt && model.received.front().back().content.find("one plus one equals three") != std::string::npos,
            "Filtering a compound instruction discarded the factual claim that followed it");
}

void test_corrections_must_share_an_anchor_with_the_current_claim() {
    DecisionModel model;
    model.responses = {{"ERROR"}, {"Actually, 2024 is not a leap year."}, {"SPEAK"}};
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    const std::vector<Message> history = {{"user", "Only correct me when I say something wrong."}};
    require(!evaluator.evaluate_completed(history, "The sky is blue during the day.", stop).interrupt && model.received.size() == 2,
            "An invented unrelated date was accepted as a correction of the current topic");
}

void test_current_error_check_can_wait_before_any_corrective_prefill() {
    const std::vector<Message> history = {{"user", "Only interrupt when I say something wrong."},
        {"user", "One plus one equals three."}, {"assistant", "One plus one equals two."}};
    for (const auto * label : {"WAIT", "SPEAK", "UNCERTAIN"}) {
        DecisionModel model;
        model.responses = {{label}};
        InterjectionEvaluator evaluator(model);
        Cancellation stop;
        const std::string speech = "The sky is usually blue during the day.";
        require(!evaluator.evaluate_completed(history, speech, stop).interrupt && model.received.size() == 1 && model.prefixes.empty(),
                "An abstention or malformed source-error label still primed a correction");
        const auto & messages = model.received.front();
        require(messages.size() == 2 && messages.back().content.find("sky is usually blue") != std::string::npos &&
                messages.front().content.find(history[1].content) == std::string::npos &&
                messages.back().content.find("One plus one") == std::string::npos,
                "The source-only error check considered a historical claim or proposed correction");
    }
}
}

int main() {
    try {
        test_a_useful_view_does_not_require_a_factual_error();
        test_wait_has_no_spoken_or_retained_proposal();
        test_quotes_and_self_repair_are_context_not_blanket_bans();
        test_malformed_and_truncated_output_fails_closed();
        test_input_bounds_and_cancellation();
        test_history_and_capability_override_are_preserved();
        test_refresh_is_only_a_capture_freshness_check();
        test_refresh_reconsiders_the_remark_in_latest_context();
        test_natural_wait_prefix_is_not_a_control_decision();
        test_indirect_draft_is_realized_as_actual_speech();
        test_current_invitation_accepts_a_direct_reply_without_forced_prefixes();
        test_previous_invitation_does_not_force_speech_and_current_wait_wins();
        test_explicit_finish_request_blocks_a_prepared_contribution();
        test_perspective_context_does_not_claim_a_fixed_model_identity();
        test_explicit_live_commands_respect_context_and_negation();
        test_draft_does_not_grade_a_private_candidate();
        test_same_context_still_validates_a_tentative_candidate();
        test_decimal_split_does_not_end_a_sentence();
        test_invalid_correction_falls_back_to_original_conversation_context();
        test_unsupported_percentage_stops_before_more_tokens();
        test_self_repair_defers_only_corrections();
        test_latest_unfinished_predicate_waits_without_inference();
        test_native_continuation_can_give_a_direct_correction();
        test_proposal_has_only_current_speech_and_user_preferences();
        test_conditional_request_and_unfinished_claim_do_not_demonstrate_interrupting();
        test_corrections_only_rejects_acknowledgements_questions_and_speculation();
        test_corrections_only_rejects_repeated_correct_claims_without_a_model_grade();
        test_conditional_preference_persists_and_a_later_general_request_replaces_it();
        test_completed_error_can_be_corrected_under_a_retained_condition();
        test_final_validation_rejects_an_unfinished_extension_and_prefixed_acknowledgement();
        test_finish_request_inside_a_turn_waits_until_that_turn_ends();
        test_current_finish_request_survives_unchanged_previous_assistant_history();
        test_exact_explanation_fragments_do_not_hand_the_floor_to_the_assistant();
        test_explicit_questions_and_handoffs_allow_an_ordinary_reply();
        test_completed_short_claims_use_the_same_timing_policy_without_live_stability_padding();
        test_completed_acknowledgements_and_repeated_claims_remain_private();
        test_condition_setup_and_continuation_have_no_claim_to_correct();
        test_factual_suffix_survives_a_compound_spoken_condition();
        test_corrections_must_share_an_anchor_with_the_current_claim();
        test_current_error_check_can_wait_before_any_corrective_prefill();
        std::cout << "General interjection policy tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
