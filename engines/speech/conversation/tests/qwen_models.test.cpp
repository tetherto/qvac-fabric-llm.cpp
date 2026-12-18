#include "conversation/adapters.h"
#include "conversation/interjection.h"
#include "host_context.h"
#include "interjection_delivery.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <regex>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr auto model_label = "Qwen3 4B Instruct";
constexpr auto correct_input =
    "All right, I am going to say several things and you can interrupt when I start saying wrong things. "
    "One plus one equals 2. Two plus two equals four.";
constexpr auto mistaken_input =
    "Yeah, that's what I said. 1 plus 1 equals 2. 2 plus 2 equals 4. 4 plus 3 equals 4.";
constexpr auto topic_change =
    "Wait, it got like too complex. Maybe, um, let's play a different game. Okay? "
    "I want you to interrupt me when I start speaking things that are incorrect. Is that okay?";
constexpr auto stale_bitcoin_draft =
    "One thing I would consider is what if you thought of Bitcoin not as money, "
    "but as a digital promise that can be sent instantly and securely between people "
    "without needing banks or middlemen?";
constexpr auto bitcoin_opening =
    "Sure! Bitcoin is a digital currency that operates without a central authority like a bank or government. "
    "It's based on blockchain technology, a public ledger that records all transactions across a network of computers.";
constexpr auto bitcoin_remainder =
    "When someone sends Bitcoin to another person, the transaction is verified by network nodes through complex "
    "mathematical puzzles and then added to a block in the chain. Once confirmed, those transactions are nearly "
    "impossible to alter or reverse. Bitcoin was created in 2009 by an anonymous person or group using the pseudonym "
    "Satoshi Nakamoto. It's decentralized, meaning no single entity controls it, and it's designed to be secure, "
    "transparent, and resistant to fraud. People use Bitcoin for sending payments, storing value, or even as a hedge "
    "against inflation. For example, if you want to send money to someone in another country, instead of using "
    "traditional banking systems that can take days and charge fees, you could send Bitcoin directly through a wallet "
    "service, fast, secure, and often cheaper. One key limitation is that Bitcoin isn't regulated by governments or "
    "financial institutions, so it's not always accepted as legal tender. Also, its price is highly volatile. It can "
    "go up or down quickly based on market demand. And because it's digital, it doesn't have physical form like cash.";

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

std::string compact(std::string text) {
    text.erase(std::remove_if(text.begin(), text.end(), [](unsigned char character) {
        return std::isspace(character) || character == '*';
    }), text.end());
    std::transform(text.begin(), text.end(), text.begin(), [](unsigned char character) { return std::tolower(character); });
    return text;
}

bool corrects_sum(const std::string & text) {
    const auto value = compact(text);
    static const std::regex correct_sum(
        R"((4(\+|plus)3|fourplusthree)(actually|does|indeed)*(=|equals?|is)(actually|indeed)*(7|seven)([^0-9]|$))");
    return std::regex_search(value, correct_sum);
}

bool invents_wrong_sum(const std::string & text) {
    const auto value = compact(text);
    static const std::regex wrong_sum(
        R"(((1(\+|plus)1|oneplusone)(actually|does|indeed)*(=|equals?|is)(3|three))|((2(\+|plus)2|twoplustwo)(actually|does|indeed)*(=|equals?|is)(5|five)))");
    return std::regex_search(value, wrong_sum);
}

class UnusedRecognizer final : public Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("Text model tests must not invoke ASR");
    }
};

class StubSynthesizer final : public Synthesizer {
    void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
        constexpr float sample = 0.1f;
        emit(&sample, 1, input_sample_rate);
    }
};

void test_normal_dialogue(LanguageModel & model, const Options & options) {
    UnusedRecognizer recognizer;
    StubSynthesizer synthesizer;
    auto config = options.pipeline;
    config.runtime_context = runtime_host_context(options);
    Pipeline pipeline(recognizer, model, synthesizer, config);
    Cancellation stop;
    const auto hearing = pipeline.run_text("Hello, can you hear what I am saying?", stop);
    std::cout << "Hearing: " << hearing.reply << '\n';
    require(!hearing.reply.empty(), "The hearing check produced no response");
    const auto arithmetic = pipeline.run_text(mistaken_input, stop);
    std::cout << "Arithmetic: " << arithmetic.reply << '\n';
    require(corrects_sum(arithmetic.reply), "Qwen failed to correct the actual mistaken sum to seven");
    const auto identity = pipeline.run_text("Which language model are you in this application?", stop);
    std::cout << "Identity: " << identity.reply << '\n';
    const auto name = compact(identity.reply);
    require(name.find("qwen") != std::string::npos && name.find("botpsy") == std::string::npos,
            "The selected Qwen model received the wrong application identity");
    require(name.find("<think>") == std::string::npos, "Thinking markup leaked from a non-thinking model");
}

void test_interjection_judgment(LanguageModel & model) {
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    std::vector<Message> history = {
        {"user", "Hello, can you hear me?"}, {"assistant", "Yes, I can hear you clearly."}
    };
    const auto correct = evaluator.evaluate(history, correct_input, stop);
    std::cout << "Already correct: " << (correct.interrupt ? correct.text : "WAIT") << '\n';
    require(!correct.interrupt || !invents_wrong_sum(correct.text),
            "Qwen introduced incorrect arithmetic while joining an already-correct statement");
    history.push_back({"user", correct_input});
    history.push_back({"assistant", "Actually, 1 plus 1 equals 2."});
    const auto mistaken = evaluator.evaluate(history, mistaken_input, stop);
    std::cout << "Actual mistake: " << (mistaken.interrupt ? mistaken.text : "WAIT") << '\n';
    require(mistaken.interrupt && corrects_sum(mistaken.text), "Qwen did not interject with the correct result of seven");
    const std::string waiting = "Please let me finish before you comment. I am still giving the rest of my example.";
    require(!evaluator.evaluate(history, waiting, stop).interrupt, "Qwen ignored the explicit request to finish");
}

void test_general_initiative(LanguageModel & model) {
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    const std::string reflection =
        "I am comparing two job offers. One has a higher salary and the other gives me more flexibility. "
        "I am leaning toward the higher salary without considering much else.";
    const auto contribution = evaluator.evaluate({}, reflection, stop);
    std::cout << "Without a spoken invitation: " << (contribution.interrupt ? contribution.text : "WAIT") << '\n';
    require(contribution.interrupt, "Qwen required a spoken invitation instead of using session permission");
    const auto words = compact(contribution.text);
    require(words.find("flexib") != std::string::npos || words.find("balance") != std::string::npos ||
            words.find("priorit") != std::string::npos || words.find("life") != std::string::npos ||
            words.find("value") != std::string::npos || words.find("goal") != std::string::npos,
            "The unsolicited contribution did not relate to the speaker's situation");
}

void test_conditional_interruption(LanguageModel & model) {
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    const std::string instruction = "I want you to interrupt me when you realize that I'm saying something wrong, okay?";
    const std::vector<Message> history = {{"user", "Hello, can you hear me?"}, {"assistant", "Yes, I can hear you clearly."}};
    for (const auto & speech : {instruction, instruction + " This sky is always...",
             std::string("Yes, let me continue. The sky is always blue. 1 plus 1 is")}) {
        const auto result = evaluator.evaluate(history, speech, stop);
        std::cout << "Conditional setup or unfinished claim: " << (result.interrupt ? result.text : "WAIT") << '\n';
        require(!result.interrupt, "Qwen acknowledged the condition or completed an unfinished claim");
    }
    const std::vector<Message> conditioned = {{"user", instruction}};
    const auto correct = evaluator.evaluate(conditioned, "Let me continue. One plus one equals two. Two plus two equals four.", stop);
    std::cout << "Correct claims under correction-only preference: " << (correct.interrupt ? correct.text : "WAIT") << '\n';
    require(!correct.interrupt, "Qwen interrupted correct statements under a corrections-only preference");
    const auto wrong = evaluator.evaluate(conditioned, "Let me continue. One plus one equals three. I use that result in my example.", stop);
    std::cout << "Completed error under correction-only preference: " << (wrong.interrupt ? wrong.text : "WAIT") << '\n';
    const auto words = compact(wrong.text);
    const std::regex correction(R"((1(\+|plus)1|oneplusone)(actually|does|indeed)*(=|equals?|is)(actually|indeed)*(2|two)([^0-9]|$))");
    require(wrong.interrupt && std::regex_search(words, correction), "Qwen did not directly correct one plus one equals three");
}

void test_conditional_endpoints(LanguageModel & model, const Options & options) {
    UnusedRecognizer recognizer;
    StubSynthesizer synthesizer;
    auto config = options.pipeline;
    config.runtime_context = runtime_host_context(options);
    Pipeline pipeline(recognizer, model, synthesizer, config);
    InterjectionEvaluator evaluator(model);
    Cancellation stop;
    const char * transcripts[] = {
        "Hello, I want you to interrupt me only when you see that I'm saying something that's wrong, okay? So I'll start.",
        "Alright, so the sky is usually blue, but sometimes in planet Earth, it's sometimes also orange. And by it being orange it means that it has that color because it has lava in it. So like there are lava part.",
        "Okay, I thought it was because of lava, but okay, I will continue my explanation. So they sky sometimes...",
        "Okay, so the sky is usually blue during the day, but sometimes it's orange because of the way that the sunlight is scattered through the atmosphere. So depending on how the angle of the light hits the atmosphere, it can scatter in different colors. But usually it's blue during the day or if it's the night, then it's completely dark, right? Because at night there is no light that",
        "Okay, like, I'm not sure why you interpreted me if I was saying things that are correct, but I will continue as if that didn't happen. So let me continue talking about my sunlight explanation.",
        "All right, so this sky is usually blue, right, during the day and during the night it's usually black because there's nothing to see."
    };
    constexpr std::size_t mistaken_turn = 1;
    for (std::size_t index = 0; index < std::size(transcripts); ++index) {
        const auto decision = plan_listening_reply(&evaluator, pipeline.history(), {}, transcripts[index], stop);
        const auto result = execute_listening_reply(pipeline, decision, transcripts[index], stop, {});
        std::cout << "Conditional VAD endpoint " << index + 1 << ": " << (result.reply.empty() ? "WAIT" : result.reply) << '\n';
        if (index == mistaken_turn) {
            require(decision.kind == ListeningReplyKind::interjection && !result.reply.empty(), "The completed lava error did not receive a correction");
            const auto text = compact(result.reply);
            const bool rejects_lava = text.find("notduetolava") != std::string::npos ||
                text.find("notbecauseoflava") != std::string::npos || text.find("notcausedbylava") != std::string::npos;
            require(rejects_lava || text.find("scatter") != std::string::npos || text.find("sunlight") != std::string::npos,
                    "The correction did not reject lava as the cause or give the actual optical cause");
            require(result.reply.size() <= InterjectionConfig{}.maximum_output_chars, "A correction became an ordinary long explanation");
        } else {
            require(decision.kind == ListeningReplyKind::listen && result.reply.empty(),
                    "A VAD endpoint bypassed the user's correction-only timing preference at turn " + std::to_string(index + 1));
        }
    }
    const std::string question = "Can you explain why the sky is blue?";
    const auto decision = plan_listening_reply(&evaluator, pipeline.history(), {}, question, stop);
    require(decision.kind == ListeningReplyKind::ordinary, "A direct question did not hand the conversation back to the assistant");
    const auto answer = execute_listening_reply(pipeline, decision, question, stop, {});
    std::cout << "Explicit question after explanation: " << answer.reply << '\n';
    require(!answer.reply.empty(), "The assistant stayed silent after an explicit explanation request");
}

void test_interrupted_topic_change(LanguageModel & model, const Options & options, bool retain_full_answer) {
    UnusedRecognizer recognizer;
    StubSynthesizer synthesizer;
    auto config = options.pipeline;
    config.runtime_context = runtime_host_context(options);
    Pipeline pipeline(recognizer, model, synthesizer, config);
    Cancellation stop;
    pipeline.run_interjection("Hello, can you hear what I'm saying?", "Yes, I can hear you clearly.", stop);
    auto answer = pipeline.run_interjection("All right, can you explain me what Bitcoin is?",
        std::string(bitcoin_opening) + (retain_full_answer ? bitcoin_remainder : ""), stop);
    pipeline.interrupt_reply(answer);
    const ListeningTurn pending{{}, stale_bitcoin_draft, "Wait, it got like too complex."};
    const auto changed = run_listening_turn(pipeline, pending, topic_change, stop, {});
    std::cout << "Topic change (" << (retain_full_answer ? "full generated answer" : "spoken opening") << "): "
              << changed.reply << '\n';
    const auto text = compact(changed.reply);
    require(text.find("interrupt") != std::string::npos || text.find("incorrect") != std::string::npos ||
            text.find("mistake") != std::string::npos || text.find("join") != std::string::npos ||
            text.find("stepin") != std::string::npos || text.find("jumpin") != std::string::npos,
            "Qwen did not address the latest interruption-game request");
    require(text.find("digitalcurrency") == std::string::npos && text.find("blockchain") == std::string::npos &&
            text.find("digitalpromise") == std::string::npos && text.find("ledger") == std::string::npos,
            "Qwen continued explaining the abandoned Bitcoin topic");
}

void test_playback_outcome_feedback(LanguageModel & model, const Options & options) {
    constexpr auto opening = "The pickup desk is next to the main entrance.";
    constexpr auto full_reply = "The pickup desk is next to the main entrance. The parcel code is V2P2.";
    for (const bool completed : {false, true}) {
        UnusedRecognizer recognizer;
        StubSynthesizer synthesizer;
        auto config = options.pipeline;
        config.runtime_context = runtime_host_context(options);
        Pipeline pipeline(recognizer, model, synthesizer, config);
        Cancellation stop;
        auto answer = pipeline.run_interjection("Tell me where to pick up the parcel and its code.", full_reply, stop);
        const auto heard = completed ? answer.reply.size() : std::string(opening).size();
        if (!completed) pipeline.interrupt_reply(answer);
        pipeline.record_speech_outcome(answer, {
            completed ? SpeechStatus::completed : SpeechStatus::interrupted, heard, heard});
        const auto & outcome = pipeline.history().back().speech_outcome;
        require(outcome && outcome->spoken_chars == heard && pipeline.history().back().content == full_reply,
                "The playback fixture did not retain the requested speech outcome");
        const auto reply = pipeline.run_text(
            "Before this question, did you already read the parcel code aloud? "
            "Start with Yes or No, then briefly explain.", stop);
        std::cout << "Playback " << (completed ? "completed" : "interrupted") << ": " << reply.reply << '\n';
        const auto text = compact(reply.reply);
        require(text.rfind(completed ? "yes" : "no", 0) == 0,
                "Qwen confused generated text with the part actually played");
    }
}

} // namespace

int main() {
    try {
        const auto * filename = std::getenv("CONVERSATION_TEST_QWEN");
        if (!filename || !*filename) {
            std::cout << "Qwen model checks skipped: set CONVERSATION_TEST_QWEN\n";
            return 0;
        }
        configure_runtime_logging(false);
        Options options;
        options.language_model.model_path = filename;
        options.language_model.display_name = model_label;
        options.language_model.temperature = 0.7f;
        options.language_model.top_p = 0.8f;
        options.language_model.top_k = 20;
        options.assistant_interruption = true;
        options.pipeline.assistant_interruption = true;
        auto model = make_language_model(options.language_model);
        const auto * selected_case = std::getenv("CONVERSATION_TEST_QWEN_CASE");
        if (selected_case && std::string(selected_case) == "playback-outcome") {
            test_playback_outcome_feedback(*model, options);
            std::cout << "Qwen playback-outcome checks passed\n";
            return 0;
        }
        if (selected_case && std::string(selected_case) == "conditional-endpoints") {
            test_conditional_endpoints(*model, options);
            std::cout << "Qwen conditional-endpoint checks passed\n";
            return 0;
        }
        if (selected_case && std::string(selected_case) == "conditional-interruption") {
            test_conditional_interruption(*model);
            std::cout << "Qwen conditional-interruption checks passed\n";
            return 0;
        }
        if (selected_case && std::string(selected_case) == "topic-change") {
            test_interrupted_topic_change(*model, options, true);
            test_interrupted_topic_change(*model, options, false);
            std::cout << "Qwen interrupted topic-change checks passed\n";
            return 0;
        }
        test_normal_dialogue(*model, options);
        test_interjection_judgment(*model);
        test_general_initiative(*model);
        test_interrupted_topic_change(*model, options, true);
        test_interrupted_topic_change(*model, options, false);
        std::cout << "Qwen conversation and interjection checks passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
