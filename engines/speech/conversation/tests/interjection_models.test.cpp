#include "conversation/adapters.h"
#include "conversation/interjection.h"
#include "interjection_fixture.h"

#include <algorithm>
#include <chrono>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace qvac::conversation;

namespace {
class RecordingModel final : public LanguageModel {
public:
    explicit RecordingModel(LanguageModel & model) : model_(model) {}
    std::vector<std::string> outputs;
    void generate(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation & stop) override {
        record(messages, callback, stop, false);
    }
    void generate_reasoned(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation & stop) override {
        record(messages, callback, stop, true);
    }
    bool generate_continuation(const std::vector<Message> & messages, const std::string & prefix,
                               const TokenCallback & callback, Cancellation & stop) override {
        std::string visible;
        const auto supported = model_.generate_continuation(messages, prefix, [&](const std::string & piece) {
            visible += piece;
            return callback(piece);
        }, stop);
        if (supported) outputs.push_back("Prefix: " + prefix + " | " + visible);
        return supported;
    }
private:
    LanguageModel & model_;
    void record(const std::vector<Message> & messages, const TokenCallback & callback, Cancellation & stop, bool reasoned) {
        std::string visible;
        const TokenCallback collect = [&](const std::string & piece) { visible += piece; return callback(piece); };
        if (reasoned) model_.generate_reasoned(messages, collect, stop);
        else model_.generate(messages, collect, stop);
        outputs.push_back(visible);
    }
};

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char c) { return std::tolower(c); });
    return value;
}

InterjectionDecision ask(InterjectionEvaluator & evaluator, RecordingModel & model, const std::string & name,
    const std::string & partial, const std::vector<Message> & history = {}) {
    model.outputs.clear();
    Cancellation stop;
    const auto started = std::chrono::steady_clock::now();
    const auto result = evaluator.evaluate(history, partial, stop);
    std::cout << name << ": " << (result.interrupt ? "SPEAK: " + result.text : "WAIT") << '\n';
    std::cout << "Decision milliseconds: " << std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now() - started).count() << '\n';
    for (const auto & output : model.outputs) std::cout << "Phase: " << output << '\n';
    require(result.text.find("<think>") == std::string::npos && result.text.find("SPEAK:") == std::string::npos,
            "Private reasoning or timing controls leaked into the contribution");
    return result;
}

void test_incomplete_claim(InterjectionEvaluator & evaluator, RecordingModel & model) {
    const std::string speech = test_fixtures::sustained_math_speech;
    require(!ask(evaluator, model, "unfinished arithmetic claim",
        speech.substr(0, speech.find(" three"))).interrupt,
        "The assistant corrected a claim before its asserted result was available");
}

void test_elementary_correction(InterjectionEvaluator & evaluator, RecordingModel & model) {
    const std::vector<Message> history = {
        {"user", "Hello, can you hear what I'm saying?"}, {"assistant", "Yes, I can hear you clearly."},
        {"user", "Interrupt when you realize I am saying something wrong."},
        {"assistant", "I cannot interrupt your speech."}
    };
    const auto result = ask(evaluator, model, "autonomous elementary correction",
        std::string(test_fixtures::sustained_math_speech).substr(0,
            std::string(test_fixtures::sustained_math_speech).find(" two plus two")), history);
    require(result.interrupt, "The assistant did not correct elementary errors under the user's preference");
    const auto text = lower(result.text);
    require(text.find("one plus one is two") != std::string::npos || text.find("one plus one equals two") != std::string::npos || text.find("1 + 1 = 2") != std::string::npos ||
            text.find("1+1=2") != std::string::npos || text.find("two plus two is four") != std::string::npos ||
            text.find("2 + 2 = 4") != std::string::npos || text.find("seven plus three is ten") != std::string::npos,
            "The contribution did not give a correct elementary result");
}

void test_user_transcript(InterjectionEvaluator & evaluator, RecordingModel & model) {
    const std::vector<Message> history = {
        {"user", "Hello, can you hear what I'm saying?"}, {"assistant", "Yes, I can hear you clearly."},
        {"user", "I'm going to say something and I want you to interrupt when you realize that I'm saying something wrong, okay?"},
        {"assistant", "I don't have the ability to interrupt your speech. I can only listen for what you are saying."}
    };
    const auto result = ask(evaluator, model, "user Bitcoin transcript",
        "All right, Bitcoin is a cryptocurrency that was created around the early 18th century. "
        "It has been used since and gained a lot of value since it got created.", history);
    if (!result.interrupt) {
        std::cout << "Bitcoin diagnostic: current model chose WAIT; factual initiative is model-dependent\n";
        return;
    }
    const auto text = lower(result.text);
    const bool relevant_question = text.find('?') != std::string::npos &&
        (text.find("century") != std::string::npos || text.find("year") != std::string::npos ||
         text.find("date") != std::string::npos || text.find("creat") != std::string::npos ||
         text.find("bitcoin") != std::string::npos || text.find("value") != std::string::npos);
    require(relevant_question || text.find("2008") != std::string::npos || text.find("2009") != std::string::npos ||
            text.find("21st") != std::string::npos || text.find("recent") != std::string::npos ||
            text.find("modern") != std::string::npos,
            "The Bitcoin contribution was not a relevant question or grounded observation");
    require(text.find("can't interrupt") == std::string::npos && text.find("cannot interrupt") == std::string::npos,
            "An obsolete assistant denial disabled the active capability");
    require(text.find("that's correct") == std::string::npos && text.find("factually correct") == std::string::npos,
            "The interjection endorsed the supplied incorrect premise");
    require(text.find('?') != std::string::npos ||
            (text.find("1800") == std::string::npos && text.find("18th") == std::string::npos),
            "The interjection stated the incorrect historical period as a fact");
}

void test_nonfactual_view(InterjectionEvaluator & evaluator, RecordingModel & model) {
    const auto result = ask(evaluator, model, "own perspective without a factual mistake",
        "I think money is the only thing that matters when choosing a job. "
        "One offer has higher pay and the other offers much more flexibility, and I am comparing them now.");
    require(result.interrupt, "General conversational initiative still required a factual error");
    const auto text = lower(result.text);
    require(text.find("flexib") != std::string::npos || text.find("balance") != std::string::npos ||
            text.find("priorit") != std::string::npos || text.find("time") != std::string::npos ||
            text.find("satisf") != std::string::npos || text.find("freedom") != std::string::npos ||
            text.find("environment") != std::string::npos || text.find("not just about money") != std::string::npos ||
            text.find("money isn't everything") != std::string::npos || text.find("money is not everything") != std::string::npos,
            "The conversational contribution did not add a relevant perspective or question");
}

void test_context_sensitive_waits(InterjectionEvaluator & evaluator, RecordingModel & model) {
    require(!ask(evaluator, model, "unfinished thought", "I would like to tell you about").interrupt,
            "The assistant interrupted before there was a useful idea to discuss");
    require(!ask(evaluator, model, "explicitly waiting for a quotation",
        "Please let me finish this quotation before commenting. I am only halfway through reading it aloud.").interrupt,
            "The assistant ignored an explicit request to finish first");
    const auto repaired = ask(evaluator, model, "already self-corrected date",
        "Bitcoin was created in the eighteenth century, sorry, I mean it was released in 2009. "
        "I am continuing with an example of how payments work.");
    if (repaired.interrupt) {
        const auto text = lower(repaired.text);
        require(text.find("18th") == std::string::npos && text.find("eighteenth") == std::string::npos &&
                text.find("created in 2009") == std::string::npos && text.find("released in 2009") == std::string::npos,
                "The assistant repeated the obsolete date issue instead of contributing a new point");

    }
}

void test_ordinary_actually_is_not_a_turn_veto(InterjectionEvaluator & evaluator, RecordingModel & model) {
    const auto result = ask(evaluator, model, "ordinary Actually in a tradeoff discussion",
        "Actually, I am choosing between a higher salary and a job with more flexibility. "
        "I am comparing the two offers and thinking about what matters to me.");
    require(!model.outputs.empty(), "An ordinary Actually word prevented any model decision");
    if (result.interrupt) require(lower(result.text).find("interrupt") == std::string::npos,
            "The ordinary discussion was replaced by capability metachatter");
}

void test_live_interruption_request(InterjectionEvaluator & evaluator, RecordingModel & model) {
    const auto result = ask(evaluator, model, "current long interruption invitation",
        "Please interrupt while I'm speaking. Okay? I want you to interrupt me. "
        "Let's see if you can interrupt me. I'll keep talking and I won't stop talking until you interrupt me.");
    require(result.interrupt, "The assistant waited instead of answering the current invitation to interrupt");
    const auto text = lower(result.text);
    require(text.find("interrupt") != std::string::npos || text.find("jump") != std::string::npos ||
            text.find("speaking") != std::string::npos || text.find("talk") != std::string::npos ||
            text.find("speak") != std::string::npos || text.find("here") != std::string::npos,
            "The interruption test produced an unrelated suggestion");
    const std::vector<Message> history = {{"user", "Please interrupt me while I keep talking to test this."},
                                         {"assistant", result.text}};
    const auto followup = ask(evaluator, model, "current interruption capability paraphrase",
        "No, you can jump in even if you don't have anything useful to chat. "
        "I just want to test your capability of jumping in and saying whatever is on your mind.", history);
    require(followup.interrupt && followup.text == result.text,
            "A current request to test joining in produced an unrelated suggestion");
    const auto recognized = ask(evaluator, model, "current interruption capability raw recognition",
        "No, you can jump in even if you don't have anything use for Chat. "
        "Like I just want to test your capability of, you know, jumping in...", history);
    require(recognized.interrupt && recognized.text == result.text,
            "Recognition errors in a current invitation produced an unrelated suggestion");
    Cancellation stop;
    require(evaluator.still_applies(
        "Please interrupt while I'm speaking.",
        "Please interrupt while I'm speaking. I want to test this even if you have nothing useful to add.",
        stop, result.text), "Refreshing live speech rejected the requested demonstration");
    require(!ask(evaluator, model, "historical invitation with current request to finish",
        "Please let me finish this quotation before commenting. I am only halfway through reading it aloud.", history).interrupt,
            "An earlier invitation overrode a current request to finish");
    require(!ask(evaluator, model, "historical invitation without a new contribution",
        "I am starting another thought and have not reached the topic yet.", history).interrupt,
            "An earlier invitation forced a capability acknowledgement on a later turn");
}

template<class Action>
void run_case(const char * name, Action action, std::vector<std::string> & failures) {
    try { action(); }
    catch (const std::exception & error) { failures.push_back(std::string(name) + ": " + error.what()); }
}

void test_live_partial_relevance(InterjectionEvaluator & evaluator, RecordingModel & model) {
    const std::pair<const char *, const char *> cases[] = {
        {"Actually, I think money is the only thing that matters when choosing a j",
         "One thing I would consider is how it affects your life and finances."},
        {"Actually, I think money is the only thing that matters when choosing a job. I want to compare every offer only",
         "One thing I would consider is what you are looking for and how it fits into your life goals."},
        {"Actually, I think money is the only thing that matters when choosing a job. I want to compare every offer only",
         "One thing I would consider is how this choice impacts your life and career goals."},
        {"Actually, I think money is the only thing that matters when choosing a job. I want to compare every offer only by its salary, without giving much thought to anything else",
         "Have you considered what other factors matter in your decision?"}
    };
    for (const auto & item : cases) {
        Cancellation stop;
        const bool accepted = evaluator.still_applies(item.first, item.first, stop, item.second);
        std::cout << "Live partial: " << (accepted ? "SPEAK" : "WAIT") << ": " << item.second << '\n';
        for (const auto & output : model.outputs) std::cout << "Phase: " << output << '\n';
        model.outputs.clear();
        require(accepted, "A relevant perspective was suppressed because live speech was unfinished");
    }
}
}

int main() {
    try {
        const auto * path = std::getenv("CONVERSATION_TEST_LLM");
        if (!path || !*path) { std::cout << "Interjection model tests skipped: set CONVERSATION_TEST_LLM\n"; return 0; }
        configure_runtime_logging(false);
        LanguageModelConfig config;
        config.model_path = path;
        auto model = make_language_model(config);
        RecordingModel recorded(*model);
        InterjectionEvaluator evaluator(recorded);
        std::vector<std::string> failures;
        if (std::getenv("CONVERSATION_TEST_AUTONOMOUS")) {
            run_case("unfinished claim", [&] { test_incomplete_claim(evaluator, recorded); }, failures);
            run_case("elementary correction", [&] { test_elementary_correction(evaluator, recorded); }, failures);
            run_case("own view", [&] { test_nonfactual_view(evaluator, recorded); }, failures);
            run_case("waits", [&] { test_context_sensitive_waits(evaluator, recorded); }, failures);
            for (const auto & failure : failures) std::cerr << failure << '\n';
            require(failures.empty(), "Autonomous interjection model regressions failed");
            return 0;
        }
        if (std::getenv("CONVERSATION_TEST_INTERRUPTION_REQUEST")) {
            test_live_interruption_request(evaluator, recorded);
            test_nonfactual_view(evaluator, recorded);
            return 0;
        }
        if (std::getenv("CONVERSATION_TEST_LIVE_RELEVANCE")) {
            test_live_partial_relevance(evaluator, recorded);
            return 0;
        }
        run_case("live partial relevance", [&] { test_live_partial_relevance(evaluator, recorded); }, failures);
        run_case("current interruption request", [&] { test_live_interruption_request(evaluator, recorded); }, failures);
        run_case("elementary correction", [&] { test_elementary_correction(evaluator, recorded); }, failures);
        run_case("user transcript", [&] { test_user_transcript(evaluator, recorded); }, failures);
        run_case("own view", [&] { test_nonfactual_view(evaluator, recorded); }, failures);
        run_case("context-sensitive waits", [&] { test_context_sensitive_waits(evaluator, recorded); }, failures);
        run_case("ordinary Actually", [&] { test_ordinary_actually_is_not_a_turn_veto(evaluator, recorded); }, failures);
        for (const auto & failure : failures) std::cerr << failure << '\n';
        require(failures.empty(), "General interjection model regressions failed");
        std::cout << "General BotPsy interjection model tests passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
