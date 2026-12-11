#include "conversation/adapters.h"

#include <chrono>
#include <cctype>
#include <cstdlib>
#include <future>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace qvac::conversation;

namespace {
void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

void test_forced_private_close(LanguageModelConfig config, int private_tokens) {
    config.reasoning_tokens = private_tokens;
    auto model = make_language_model(config);
    Cancellation stop;
    std::string answer;
    model->generate({{"system", "Give only the final answer. Do not discuss your reasoning."},
                     {"user", "What is 17 plus 25? Give only the number."}},
        [&](const auto & piece) { answer += piece; return true; }, stop);
    std::cout << "Answer with a " << private_tokens << "-token private budget: " << answer << '\n';
    std::string compact_answer;
    for (const unsigned char character : answer) {
        if (!std::isspace(character)) compact_answer += static_cast<char>(character);
    }
    require(compact_answer == "42",
            "A bounded private phase leaked delimiters or exhausted the final-answer budget");
}

void test_private_cancellation(LanguageModelConfig config) {
    config.reasoning_tokens = maximum_reasoning_tokens;
    auto model = make_language_model(config);
    Cancellation stop;
    std::size_t visible_pieces = 0;
    auto generation = std::async(std::launch::async, [&] {
        model->generate({{"system", "Work carefully before giving a final answer."},
                         {"user", "Prove whether every sufficiently large even integer can be expressed as a sum of two primes. "
                                  "Check the limitations of the claim before answering."}},
            [&](const auto &) { ++visible_pieces; return true; }, stop);
    });
    constexpr auto cancellation_delay = std::chrono::milliseconds(20);
    constexpr auto cancellation_deadline = std::chrono::seconds(10);
    std::this_thread::sleep_for(cancellation_delay);
    stop.interrupt();
    require(generation.wait_for(cancellation_deadline) == std::future_status::ready,
            "Private generation did not honor cancellation");
    generation.get();
    require(visible_pieces == 0, "Cancelled private reasoning was published to the answer callback");
}

void test_nonthinking_rejection(const LanguageModelConfig & config) {
    const auto * filename = std::getenv("CONVERSATION_TEST_NONTHINKING_MODEL");
    if (!filename || !*filename) return;
    auto unsupported = config;
    unsupported.model_path = filename;
    bool rejected = false;
    try { make_language_model(unsupported); }
    catch (const std::invalid_argument & error) {
        rejected = std::string(error.what()).find("thinking-capable") != std::string::npos;
    }
    require(rejected, "A nonthinking GGUF silently accepted private reasoning");
}
} // namespace

int main() {
    try {
        const auto * filename = std::getenv("CONVERSATION_TEST_REASONING_MODEL");
        if (!filename || !*filename) {
            std::cout << "Set CONVERSATION_TEST_REASONING_MODEL to a thinking-capable GGUF\n";
            return 77;
        }
        configure_runtime_logging(false);
        LanguageModelConfig config;
        config.model_path = filename;
        config.reasoning = true;
        config.max_tokens = 96;
        config.context_tokens = 2048;
        config.temperature = 0;
        config.gpu_layers = -1;
        test_forced_private_close(config, 1);
        test_forced_private_close(config, config.reasoning_tokens);
        test_private_cancellation(config);
        test_nonthinking_rejection(config);
        std::cout << "Private reasoning model checks passed\n";
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
