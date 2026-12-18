#include "conversation/adapters.h"

#include <cctype>
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace qvac::conversation;

namespace {
constexpr int skipped_test = 77;
constexpr int response_tokens = 96;
constexpr int speech_sample_rate = 24000;
constexpr auto heard_sentence = "The pickup desk is next to the main entrance.";
constexpr auto planned_response = "The pickup desk is next to the main entrance. The parcel code is V2P2.";

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

std::string compact(const std::string & text) {
    std::string result;
    for (const unsigned char value : text) {
        if (std::isalnum(value)) result += static_cast<char>(std::tolower(value));
    }
    return result;
}

class UnusedRecognizer final : public Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("Speech recovery test must not invoke input ASR");
    }
};

class CountingModel final : public LanguageModel {
public:
    explicit CountingModel(LanguageModel & model) : model_(model) {}
    void generate(const std::vector<Message> & messages, const TokenCallback & emit, Cancellation & stop) override {
        ++calls;
        model_.generate(messages, emit, stop);
    }
    int calls = 0;
private:
    LanguageModel & model_;
};

class RecoveringSynthesizer final : public Synthesizer {
public:
    void synthesize(const SpeechSegment & segment, const AudioCallback & emit, Cancellation & stop) override {
        requests.push_back(segment.text);
        constexpr float pcm[] = {0.1f, -0.1f};
        if (stop.cancelled() || !emit(pcm, 2, speech_sample_rate)) return;
        if (fail_second && requests.size() == 2) throw std::runtime_error("Injected partial synthesis failure");
    }
    bool fail_second = true;
    std::vector<std::string> requests;
};

void test_recovery(LanguageModel & native_model) {
    UnusedRecognizer recognizer;
    CountingModel model(native_model);
    RecoveringSynthesizer synthesizer;
    Pipeline pipeline(recognizer, model, synthesizer);
    Cancellation stop;
    std::size_t delivered_samples = 0;
    TurnCallbacks callbacks;
    callbacks.on_audio = [&](const float *, std::size_t count, int) { delivered_samples += count; return true; };
    const auto failed = pipeline.run_interjection("Where do I pick up my parcel, and what is its code?",
        planned_response, stop, callbacks);
    require(failed.speech_failed && !failed.cancelled && failed.synthesis_retries == 0 && delivered_samples == 4,
            "Partial synthesis failure was retried, cancelled, or discarded queued valid PCM");
    require(model.calls == 0 && synthesizer.requests.size() == 2 && failed.reply == planned_response,
            "Failure regenerated the answer, replayed a segment, or lost the planned response");
    pipeline.record_speech_outcome(failed, {SpeechStatus::failed, std::string(heard_sentence).size(), failed.reply.size()});
    require(pipeline.history().size() == 3 && pipeline.history().back().content == planned_response &&
            pipeline.history().back().speech_outcome->status == SpeechStatus::failed,
            "Failed playback was not retained in conversation history");
    synthesizer.fail_second = false;
    const auto resumed = pipeline.run_text("Continue only the part I did not hear.", stop);
    std::cout << "Recovery answer: " << resumed.reply << '\n';
    const auto answer = compact(resumed.reply);
    require(!resumed.speech_failed && !resumed.cancelled && model.calls == 1,
            "The next user request did not recover or triggered multiple language-model generations");
    require(answer.find("v2p2") != std::string::npos && answer.find("pickupdesk") == std::string::npos &&
            answer.find("mainentrance") == std::string::npos,
            "The model repeated already-heard speech or omitted the unheard parcel code");
}
} // namespace

int main() {
    const auto * filename = std::getenv("CONVERSATION_TEST_RECOVERY_MODEL");
    if (!filename || !*filename) {
        std::cout << "Speech recovery model test skipped: set CONVERSATION_TEST_RECOVERY_MODEL\n";
        return skipped_test;
    }
    try {
        configure_runtime_logging(false);
        LanguageModelConfig config;
        config.model_path = filename;
        config.gpu_layers = -1;
        config.max_tokens = response_tokens;
        config.temperature = 0;
        auto model = make_language_model(config);
        test_recovery(*model);
        std::cout << "Speech recovery model checks passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
