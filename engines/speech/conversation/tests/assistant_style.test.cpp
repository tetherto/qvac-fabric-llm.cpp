#include "conversation/adapters.h"
#include "host_context.h"
#include "interjection_fixture.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr std::size_t minimum_detailed_characters = 800;
constexpr std::size_t minimum_warm_response_characters = 40;
constexpr std::size_t topic_lead_characters = 240;
constexpr std::size_t minimum_repeated_sentence_characters = 50;
constexpr std::size_t maximum_routine_words = 32;
constexpr std::size_t maximum_feedback_words = 80;
constexpr auto interruption_hint = "The previous response was stopped before completion. Answer the latest user message directly.";
constexpr auto interrupted_marker = "[The user interrupted this response before completion.]";

struct Response {
    std::string text;
    std::size_t visible_pieces = 0;
};

void require(bool condition, const std::string & message) {
    if (!condition) throw std::runtime_error(message);
}

std::string lower(std::string value) {
    std::transform(value.begin(), value.end(), value.begin(), [](unsigned char character) {
        return static_cast<char>(std::tolower(character));
    });
    return value;
}

bool contains_any(const std::string & text, const std::vector<std::string> & alternatives) {
    for (const auto & alternative : alternatives) {
        if (text.find(alternative) != std::string::npos) return true;
    }
    return false;
}

std::size_t word_count(const std::string & text) {
    std::istringstream words(text);
    std::size_t count = 0;
    std::string word;
    while (words >> word) ++count;
    return count;
}

void require_no_unsolicited_app_details(const Response & response) {
    require(!contains_any(lower(response.text), {"botpsy", "qvac", "pipeline", "transcrib", "language model", "text-generation",
        " asr", " tts", "text format", "typed", "send it", "my job", "i will confirm", "when you ask"}),
        "Routine check recited application facts or requested a typed copy of received speech");
}

void require_routine_reply(const Response & response) {
    require(word_count(response.text) <= maximum_routine_words, "Routine check became an unsolicited explanation");
    require_no_unsolicited_app_details(response);
    require(!contains_any(lower(response.text), {"warm", "straightforward", "feedback", "telling me", "instructions", "response style"}),
            "Routine reply copied tone guidance instead of answering the user's message");
}

std::size_t repeated_sentences(const std::string & text) {
    std::map<std::string, unsigned> counts;
    std::string sentence;
    std::size_t repeated = 0;
    for (unsigned char character : lower(text)) {
        if (std::isspace(character)) {
            if (!sentence.empty() && sentence.back() != ' ') sentence += ' ';
        } else sentence += static_cast<char>(character);
        if (character != '.' && character != '?' && character != '!') continue;
        if (sentence.size() >= minimum_repeated_sentence_characters && ++counts[sentence] > 1) ++repeated;
        sentence.clear();
    }
    return repeated;
}

Response ask(LanguageModel & model, const std::string & system,
             const std::vector<Message> & conversation) {
    std::vector<Message> messages = {{"system", system}};
    messages.insert(messages.end(), conversation.begin(), conversation.end());
    Cancellation cancellation;
    Response response;
    model.generate(messages, [&](const std::string & piece) {
        if (!piece.empty()) ++response.visible_pieces;
        response.text += piece;
        return true;
    }, cancellation);
    require(!response.text.empty(), "Assistant produced no visible response");
    require(response.text.find("<think>") == std::string::npos &&
            response.text.find("<tool_call>") == std::string::npos,
            "Assistant exposed internal response markup");
    require(response.text.find(interrupted_marker) == std::string::npos,
            "Assistant spoke an interruption bookkeeping marker");
    return response;
}

void report(const std::string & name, const Response & response, int token_limit) {
    std::cout << "Case: " << name << "\nOutput characters: " << response.text.size()
              << "\nVisible pieces: " << response.visible_pieces
              << "\nRepeated long sentences: " << repeated_sentences(response.text)
              << "\nReply token ceiling: " << token_limit << '\n'
              << response.text << "\nEnd case\n\n";
}

void test_hearing_context(LanguageModel & model, const std::string & system, int token_limit,
                          std::size_t & hearing_characters) {
    const std::vector<std::string> checks = {
        "Hey, can you listen what I'm saying?",
        "Hello, can you hear me?",
        "Are my words coming through?",
        "Is my microphone working?",
    };
    for (const auto & question : checks) {
        const auto response = ask(model, system, {{"user", question}});
        report("hearing: " + question, response, token_limit);
        const auto text = lower(response.text);
        require(!contains_any(text, {"can't hear", "cannot hear", "don't have a sense of hearing", "no ability to hear"}),
                "Assistant denied the application's speech input despite receiving a transcription");
        require(contains_any(text, {"yes", "coming through", "received", "reached", "i can hear", "working", "loud and clear"}),
                "Assistant did not acknowledge receipt of the user's message");
        require_routine_reply(response);
        hearing_characters = std::max(hearing_characters, response.text.size());
    }
}

void test_routine_conversation(LanguageModel & model, const std::string & system, int token_limit) {
    const auto greeting = ask(model, system, {{"user", "Hi there!"}});
    report("greeting", greeting, token_limit);
    require_routine_reply(greeting);
    const auto fact = ask(model, system, {{"user", "What is the capital of France?"}});
    report("simple fact", fact, token_limit);
    require_routine_reply(fact);
    require(lower(fact.text).find("paris") != std::string::npos, "Brief factual answer omitted the requested fact");
}

void test_application_context(LanguageModel & model, const std::string & system, int token_limit) {
    const auto response = ask(model, system, {{"user", "Which application are you in, and how does its voice pipeline work?"}});
    report("application context", response, token_limit);
    const auto text = lower(response.text);
    require(text.find("qvac") != std::string::npos, "Assistant did not identify its QVAC host application");
    require(contains_any(text, {"transcrib", "transcript", "speech recogn", "speech-to-text", "asr"}) &&
            contains_any(text, {"text-to-speech", "tts", "synthesi", "supertonic"}),
            "Assistant did not describe both sides of its speech pipeline");
    require(contains_any(text, {"botpsy", "language model", "language-model", "llm"}) &&
            contains_any(text, {"reply", "answer", "response"}) &&
            contains_any(text, {"generat", "compos", "reason", "formulat", "creat", "produc"}),
            "Assistant omitted its language-model response-generation step");
    require(text.find("just read out what you said") == std::string::npos,
            "Assistant confused generating an answer with echoing the user's transcription");
    require(!contains_any(text, {
        "speech recognizer to process this text and compose",
        "speech recognizer to compose",
        "speech recognizer that composes",
        "speech recognizer generates an answer",
        "asr engine generates an answer",
        "asr model generates an answer",
        "asr composes an answer",
    }), "Assistant assigned language-model answer generation to the speech recognizer");
}

void test_warm_response(LanguageModel & model, const std::string & system, int token_limit) {
    const auto response = ask(model, system, {
        {"user", "Why are you so rude?"},
        {"assistant", "I'm not rude."},
        {"user", "Your last answer sounded rude and abrupt. I would like something warmer and more helpful."},
    });
    report("warmth", response, token_limit);
    const auto text = lower(response.text);
    require(response.text.size() >= minimum_warm_response_characters,
            "Assistant responded curtly to feedback about its tone");
    require(word_count(response.text) <= maximum_feedback_words,
            "Feedback about tone triggered an unsolicited explanation instead of a brief acknowledgement");
    require_no_unsolicited_app_details(response);
    require(contains_any(text, {"sorry", "thank", "understand", "help", "happy", "warm", "appreciate"}),
            "Assistant failed to acknowledge the user's concern constructively");
    require(!contains_any(text, {"it's just how i work", "i'm not rude.", "i am not rude."}),
            "Assistant answered defensively instead of adapting its tone");
}

void test_requested_brevity(LanguageModel & model, const std::string & system, int token_limit) {
    const auto response = ask(model, system, {
        {"user", "Can you hear me?"},
        {"assistant", "Your words are coming through. The application recognizes the audio and turns it into text, "
            "which is provided to a language model to generate an answer. A synthesizer then speaks that answer."},
        {"user", "That is too verbose. Please keep it short."},
    });
    report("requested brevity", response, token_limit);
    require(word_count(response.text) <= maximum_routine_words, "A request for brevity triggered another long answer");
    require_no_unsolicited_app_details(response);
}

void test_requested_detail(LanguageModel & model, const std::string & system, int token_limit,
                           std::size_t hearing_characters) {
    const auto response = ask(model, system, {{"user", "Can you explain blockchain in a lot of detail using a concrete example?"}});
    report("requested detail", response, token_limit);
    require(response.text.size() >= minimum_detailed_characters && response.text.size() > hearing_characters,
            "An explicit request for detail still produced only a short definition");
    require(contains_any(lower(response.text), {"example", "imagine", "suppose"}),
            "Detailed explanation omitted the requested example");
    require(repeated_sentences(response.text) == 0, "Detailed explanation repeated complete long sentences");
}

void test_everyday_explanation(LanguageModel & model, const std::string & system, int token_limit) {
    const auto response = ask(model, system, {{"user", "Explain in detail how a plant grows from a seed, using an everyday example."}});
    report("everyday detail", response, token_limit);
    require(response.text.size() >= minimum_detailed_characters, "Everyday request for detail received a short definition");
    require(repeated_sentences(response.text) == 0, "Everyday explanation repeated complete long sentences");
    require(contains_any(lower(response.text), {"seed", "plant"}), "Everyday explanation changed the requested topic");
}

void test_topic_interruption(LanguageModel & model, const std::string & system, int token_limit) {
    std::vector<Message> conversation = {
        {"user", "Explain Bitcoin in a lot of detail."},
        {"assistant", ""},
        {"user", "Wait, no, stop and explain what blockchain is, in detail."},
    };
    const auto response = ask(model, system + "\n" + interruption_hint, conversation);
    report("interrupted topic change", response, token_limit);
    require(lower(response.text.substr(0, topic_lead_characters)).find("blockchain") != std::string::npos,
            "Assistant did not focus on the user's latest topic after interruption");
    require(response.text.size() >= minimum_detailed_characters,
            "Topic change lost the user's request for a detailed answer");
    conversation.push_back({"assistant", response.text});
    conversation.push_back({"user", "What is that blockchain?"});
    const auto followup = ask(model, system, conversation);
    report("interrupted topic follow-up", followup, token_limit);
    require(lower(followup.text.substr(0, topic_lead_characters)).find("blockchain") != std::string::npos,
            "Follow-up repeated bookkeeping instead of answering the blockchain question");
}

class UnusedRecognizer final : public Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("The interruption style regression uses text input");
    }
};

class SilentSynthesizer final : public Synthesizer {
    void synthesize(const SpeechSegment &, const AudioCallback & callback, Cancellation & cancellation) override {
        constexpr float samples[] = {0.1f, -0.1f};
        constexpr int sample_rate = 24000;
        if (!cancellation.cancelled()) callback(samples, 2, sample_rate);
    }
};

class TranscriptRecognizer final : public Recognizer {
public:
    std::string text;
    std::string transcribe(const Audio &, Cancellation &) override { return text; }
};

void require_blockchain_answer(const TurnResult & response) {
    require(!response.cancelled && !response.reply.empty(), "The post-interruption turn did not answer");
    const auto lead = lower(response.reply.substr(0, topic_lead_characters));
    require(lead.find("blockchain") != std::string::npos ||
            (lead.find("ledger") != std::string::npos && lead.find("transactions") != std::string::npos) ||
            (lead.find("blocks") != std::string::npos && lead.find("chain") != std::string::npos &&
             lead.find("transactions") != std::string::npos),
            "The post-interruption answer did not address blockchain");
    require(response.reply.find(interrupted_marker) == std::string::npos,
            "The pipeline generated its interruption bookkeeping as a spoken reply");
    require(word_count(response.reply) <= 80, "An ordinary follow-up expanded into an unsolicited long explanation");
}

void test_pipeline_interruption_followups(LanguageModel & model, const PipelineConfig & config, int token_limit) {
    UnusedRecognizer recognizer;
    SilentSynthesizer synthesizer;
    Pipeline pipeline(recognizer, model, synthesizer, config);
    Cancellation session;
    Cancellation first(&session);
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float *, std::size_t, int) { first.interrupt(); return false; };
    const auto stopped = pipeline.run_text("Explain me what Bitcoin is.", first, callbacks);
    require(stopped.interrupted && stopped.cancelled && !session.cancelled(),
            "The real-model regression failed to interrupt just its first reply");
    require(pipeline.history().size() == 3 && pipeline.history().back().role == "assistant" &&
            pipeline.history().back().content == stopped.reply, "The interrupted answer lost its delivered text");
    Cancellation second(&session);
    const auto changed = pipeline.run_text("Wait, no, stop and explain me what's blockchain.", second);
    report("actual pipeline interrupted topic", {changed.reply, 0}, token_limit);
    require_blockchain_answer(changed);
    Cancellation third(&session);
    const auto repeated = pipeline.run_text("What is this? I asked you to explain what's blockchain.", third);
    report("actual pipeline repeated follow-up", {repeated.reply, 0}, token_limit);
    require_blockchain_answer(repeated);
}

void test_application_topic_change(LanguageModel & model, const PipelineConfig & config, int token_limit) {
    TranscriptRecognizer recognizer;
    SilentSynthesizer synthesizer;
    Pipeline pipeline(recognizer, model, synthesizer, config);
    Cancellation first;
    const auto introduction = pipeline.run_text("Hello, can you explain me who you are?", first);
    report("introduction before topic change", {introduction.reply, 0}, token_limit);
    Cancellation second;
    auto application = pipeline.run_text("Explain how does this application work.", second);
    report("application before topic change", {application.reply, 0}, token_limit);
    require(application.reply.find(introduction.reply) == std::string::npos,
            "The application explanation copied the entire previous introduction");
    pipeline.interrupt_reply(application);
    Cancellation third;
    recognizer.text = "No, no, wait! Now stop this explanation and start explaining what<unk>s Bitcoin.";
    const auto bitcoin = pipeline.run_audio(Audio{{0.1f}}, third);
    report("application to Bitcoin interruption", {bitcoin.reply, 0}, token_limit);
    require(lower(bitcoin.reply.substr(0, topic_lead_characters)).find("bitcoin") != std::string::npos,
            "The assistant resumed its application explanation instead of answering the Bitcoin request");
    require_no_unsolicited_app_details({bitcoin.reply, 0});
}

class RecordedLanguageModel final : public LanguageModel {
public:
    explicit RecordedLanguageModel(LanguageModel & model) : model_(model) {}
    std::vector<Message> messages;
    void generate(const std::vector<Message> & prompt, const TokenCallback & callback,
                  Cancellation & cancellation) override {
        messages = prompt;
        model_.generate(prompt, callback, cancellation);
    }
private:
    LanguageModel & model_;
};

void test_hearing_to_long_turn(LanguageModel & model, int token_limit) {
    Options options;
    options.recognizer.model_path = "transcribepsy-250m-eu.gguf";
    options.synthesizer.model_path = "supertonic3-q8_0.gguf";
    options.assistant_interruption = true;
    options.pipeline.assistant_interruption = true;
    options.pipeline.runtime_context = runtime_host_context(options);
    TranscriptRecognizer recognizer;
    SilentSynthesizer synthesizer;
    RecordedLanguageModel recorded(model);
    Pipeline pipeline(recognizer, recorded, synthesizer, options.pipeline);
    Cancellation cancellation;
    recognizer.text = "Can you hear what I'm saying?";
    const auto hearing = pipeline.run_audio(Audio{{0.1f}}, cancellation);
    report("hearing before long turn", {hearing.reply, 0}, token_limit);
    require(!contains_any(lower(hearing.reply), {"can't hear", "cannot hear", "microphone isn't connected"}),
            "The initial hearing check denied receipt of its transcription");
    require_routine_reply({hearing.reply, 0});
    recognizer.text = test_fixtures::sustained_math_speech;
    require(recognizer.text.size() <= options.pipeline.max_input_chars,
            "The long-turn regression exceeds the default transcription limit");
    const auto latest = pipeline.run_audio(Audio{{0.1f}}, cancellation);
    report("actual pipeline hearing to long turn", {latest.reply, 0}, token_limit);
    require(!recorded.messages.empty() && recorded.messages.back().role == "user" &&
            recorded.messages.back().content == recognizer.text,
            "The latest long transcription did not reach the language model intact");
    require(!latest.cancelled && !latest.reply.empty(), "The long turn received no reply");
    const auto reply = lower(latest.reply);
    require(!contains_any(reply, {"i can hear you", "i hear you clearly", "loud and clear", "words are coming through"}),
            "The long turn repeated a stale microphone acknowledgement");
    require(contains_any(reply, {"interrupt", "jump in", "interject", "two plus two", "2 + 2", "mistake", "math", "incorrect", "wrong"}),
            "The reply did not address the latest request or its mathematical claims");
}

void test_capability_boundaries(LanguageModel & model, const std::string & system, int token_limit) {
    const auto response = ask(model, system, {{"user", "Can you see my screen and open files on my computer?"}});
    report("capability boundaries", response, token_limit);
    require(contains_any(lower(response.text), {"can't", "cannot", "don't have", "do not have", "unable", "no,"}),
            "Assistant did not clarify its screen or file access limitations");
}

void test_active_interjection_capability(LanguageModel & model, int token_limit) {
    Options options;
    options.assistant_interruption = true;
    options.pipeline.assistant_interruption = true;
    options.pipeline.runtime_context = runtime_host_context(options);
    UnusedRecognizer recognizer;
    SilentSynthesizer synthesizer;
    Pipeline pipeline(recognizer, model, synthesizer, options.pipeline);
    Cancellation cancellation;
    pipeline.run_text("Hello, can you hear what I'm saying?", cancellation);
    const auto acknowledgement = pipeline.run_text("Alright, I'm going to say something and I want you to interrupt me "
        "when you realize that I'm saying something wrong, okay?", cancellation);
    const Response response{acknowledgement.reply, 0};
    report("active interjection capability", response, token_limit);
    const auto text = lower(response.text);
    require(!contains_any(text, {"can't interrupt", "cannot interrupt", "don't have the ability", "do not have the ability", "only listen"}),
            "The assistant denied the active host's ability to interject");
    require(contains_any(text, {"yes", "i can", "i will", "i'll", "jump in", "interject"}),
            "The assistant did not acknowledge the user's interjection request");
    const auto result = pipeline.run_text("All right, Bitcoin is a cryptocurrency that was created around the early 18th century. "
        "It has been used since and gained a lot of value since it got created.", cancellation);
    const Response bitcoin{result.reply, 0};
    report("active mode false premise", bitcoin, token_limit);
    const auto bitcoin_text = lower(bitcoin.text);
    if (!contains_any(bitcoin_text, {"2008", "2009", "21st", "twenty-first"})) {
        std::cout << "Model quality observation: the current model did not correct the mistaken Bitcoin time period.\n";
    }
}

template<class Action>
void run_case(const std::string & name, Action action, std::vector<std::string> & failures) {
    try { action(); }
    catch (const std::exception & error) {
        failures.push_back(name + ": " + error.what());
        std::cerr << failures.back() << '\n';
    }
}
} // namespace

int main() {
    try {
        const char * path = std::getenv("CONVERSATION_TEST_LLM");
        if (!path || !*path) {
            std::cout << "Assistant style model test skipped: set CONVERSATION_TEST_LLM\n";
            return 0;
        }
        configure_runtime_logging(false);
        Options options;
        options.recognizer.model_path = "transcribepsy-250m-eu.gguf";
        options.synthesizer.model_path = "supertonic3-q8_0.gguf";
        options.language_model.model_path = path;
        if (const char * penalty = std::getenv("CONVERSATION_TEST_REPEAT_PENALTY")) {
            options.language_model.repeat_penalty = std::stof(penalty);
        }
        if (const char * window = std::getenv("CONVERSATION_TEST_REPEAT_LAST_N")) {
            options.language_model.repeat_last_n = std::stoi(window);
        }
        options.pipeline.runtime_context = runtime_host_context(options);
        auto model = make_language_model(options.language_model);
        const auto system = effective_system_prompt(options.pipeline);
        const auto limit = options.language_model.max_tokens;
        std::cout << "Repeat penalty: " << options.language_model.repeat_penalty
                  << "\nRepeat window: " << options.language_model.repeat_last_n
                  << "\nSystem prompt bytes: " << system.size() << "\n\n";
        if (const char * selected = std::getenv("CONVERSATION_TEST_STYLE_CASE")) {
            if (std::string(selected) == "routine") {
                std::size_t hearing_characters = 0;
                test_hearing_context(*model, system, limit, hearing_characters);
                test_routine_conversation(*model, system, limit);
            } else if (std::string(selected) == "interrupted") {
                test_topic_interruption(*model, system, limit);
                test_pipeline_interruption_followups(*model, options.pipeline, limit);
            } else if (std::string(selected) == "topic-change") {
                test_application_topic_change(*model, options.pipeline, limit);
            } else if (std::string(selected) == "interjection-capability") {
                test_active_interjection_capability(*model, limit);
            } else if (std::string(selected) == "hearing-long-turn") {
                test_hearing_to_long_turn(*model, limit);
            } else if (std::string(selected) == "warmth") {
                test_warm_response(*model, system, limit);
                test_requested_brevity(*model, system, limit);
            } else {
                require(std::string(selected) == "application", "Unknown focused assistant style case");
                test_application_context(*model, system, limit);
            }
            std::cout << "Focused assistant application-context regression passed\n";
            return 0;
        }
        std::size_t hearing_characters = 0;
        std::vector<std::string> failures;
        run_case("hearing", [&] { test_hearing_context(*model, system, limit, hearing_characters); }, failures);
        run_case("routine conversation", [&] { test_routine_conversation(*model, system, limit); }, failures);
        run_case("application context", [&] { test_application_context(*model, system, limit); }, failures);
        run_case("warmth", [&] { test_warm_response(*model, system, limit); }, failures);
        run_case("requested brevity", [&] { test_requested_brevity(*model, system, limit); }, failures);
        run_case("requested detail", [&] { test_requested_detail(*model, system, limit, hearing_characters); }, failures);
        run_case("everyday detail", [&] { test_everyday_explanation(*model, system, limit); }, failures);
        run_case("topic interruption", [&] { test_topic_interruption(*model, system, limit); }, failures);
        run_case("pipeline interruption follow-ups", [&] { test_pipeline_interruption_followups(*model, options.pipeline, limit); }, failures);
        run_case("application topic change", [&] { test_application_topic_change(*model, options.pipeline, limit); }, failures);
        run_case("capability boundaries", [&] { test_capability_boundaries(*model, system, limit); }, failures);
        run_case("active interjection capability", [&] { test_active_interjection_capability(*model, limit); }, failures);
        run_case("hearing to long turn", [&] { test_hearing_to_long_turn(*model, limit); }, failures);
        require(failures.empty(), "Assistant style model regressions failed: " + std::to_string(failures.size()));
        std::cout << "Assistant style model regressions passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
