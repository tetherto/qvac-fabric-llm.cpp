#include "conversation/adapters.h"
#include "host_context.h"

#include <algorithm>
#include <cctype>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr int test_reply_tokens = 192;
constexpr std::size_t minimum_language_markers = 2;

class UnusedRecognizer final : public Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("Text dialogue must not invoke ASR");
    }
};

class StubSynthesizer final : public Synthesizer {
    void synthesize(const SpeechSegment &, const AudioCallback & emit, Cancellation &) override {
        constexpr float sample = 0.1f;
        emit(&sample, 1, input_sample_rate);
    }
};

std::string environment(const char * name) {
    const auto value = std::getenv(name);
    return value ? value : "";
}

float configured_real(const char * name, float fallback) {
    const auto value = environment(name);
    if (value.empty()) return fallback;
    std::size_t consumed = 0;
    const auto result = std::stof(value, &consumed);
    if (consumed != value.size()) throw std::invalid_argument(std::string(name) + " must be numeric");
    return result;
}

int configured_integer(const char * name, int fallback) {
    const auto value = environment(name);
    if (value.empty()) return fallback;
    std::size_t consumed = 0;
    const auto result = std::stoi(value, &consumed);
    if (consumed != value.size()) throw std::invalid_argument(std::string(name) + " must be an integer");
    return result;
}

void configure_sampling(LanguageModelConfig & config) {
    config.temperature = configured_real("CONVERSATION_TEST_REPLY_TEMPERATURE", config.temperature);
    config.top_p = configured_real("CONVERSATION_TEST_REPLY_TOP_P", config.top_p);
    config.top_k = configured_integer("CONVERSATION_TEST_REPLY_TOP_K", config.top_k);
    config.repeat_penalty = configured_real("CONVERSATION_TEST_REPLY_REPEAT_PENALTY", config.repeat_penalty);
}

std::set<std::string> words(std::string value) {
    for (auto & character : value) {
        const auto byte = static_cast<unsigned char>(character);
        character = byte < 128 && !std::isalnum(byte) ? ' ' : static_cast<char>(std::tolower(byte));
    }
    std::istringstream stream(value);
    return {std::istream_iterator<std::string>(stream), std::istream_iterator<std::string>()};
}

void verify_language(const TurnResult & result, const std::set<std::string> & markers) {
    if (result.reply.find("<think>") != std::string::npos || result.reply.find("</think>") != std::string::npos) {
        throw std::runtime_error("Private reasoning delimiters leaked into the spoken answer");
    }
    const auto actual = words(result.reply);
    std::size_t matches = 0;
    for (const auto & marker : markers) matches += actual.count(marker);
    if (actual.empty() || matches < std::min(minimum_language_markers, actual.size())) {
        throw std::runtime_error("Reply lacks the expected language markers");
    }
}

Options model_options(const std::string & model, const std::string & language) {
    Options options;
    options.text = "Language dialogue replay";
    options.language_model.model_path = model;
    options.language_model.max_tokens = test_reply_tokens;
    configure_sampling(options.language_model);
    options.synthesizer.language = language;
    const auto policy = environment("CONVERSATION_TEST_REPLY_POLICY");
    if (!policy.empty()) options.reply_language = policy;
    options.pipeline.runtime_context = runtime_host_context(options);
    return options;
}

void replay_dialogue(const std::string & model, const std::string & fixture) {
    std::ifstream input(fixture);
    std::string language, vocabulary;
    if (!std::getline(input, language) || !std::getline(input, vocabulary)) {
        throw std::runtime_error("Fixture requires a language code, marker vocabulary, and user turns");
    }
    const auto markers = words(vocabulary);
    if (markers.size() < minimum_language_markers) throw std::runtime_error("Insufficient language markers");
    const auto options = model_options(model, language);
    auto brain = make_language_model(options.language_model);
    UnusedRecognizer recognizer;
    StubSynthesizer synthesizer;
    Pipeline pipeline(recognizer, *brain, synthesizer, options.pipeline);
    std::string message;
    std::size_t turns = 0;
    while (std::getline(input, message)) {
        if (message.empty()) continue;
        Cancellation cancellation;
        const auto result = pipeline.run_text(message, cancellation);
        std::cout << "Turn " << ++turns << "\nUser: " << message << "\nAssistant: " << result.reply << '\n' << std::flush;
        verify_language(result, markers);
    }
    if (!turns) throw std::runtime_error("Fixture contained no dialogue turns");
    std::cout << "Reply-language dialogue passed " << turns << " turns\n";
}
} // namespace

int main() {
    const auto model = environment("CONVERSATION_TEST_LLM");
    const auto fixture = environment("CONVERSATION_TEST_REPLY_FIXTURE");
    if (model.empty() || fixture.empty()) {
        std::cout << "Set CONVERSATION_TEST_LLM and CONVERSATION_TEST_REPLY_FIXTURE to run\n";
        return 77;
    }
    try {
        configure_runtime_logging(false);
        replay_dialogue(model, fixture);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
