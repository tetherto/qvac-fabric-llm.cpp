#include "conversation/adapters.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace qvac::conversation;

namespace {
using Clock = std::chrono::steady_clock;
constexpr int skipped_test = 77;
constexpr int reply_token_limit = 512;
constexpr std::size_t reply_byte_limit = 4096;
constexpr std::size_t history_byte_limit = 16384;
constexpr std::size_t minimum_reply_segments = 3;
constexpr auto passage =
    "Bitcoin is a digital currency that lets people send payments directly to one another without asking a bank to process each transfer. "
    "A wallet keeps the private keys needed to authorize a payment, while the public network records the transfer for everyone to verify. "
    "The transaction history is grouped into blocks, and each new block refers back to the previous one so changes can be detected. "
    "Miners compete to add a block, and the network checks their work before accepting the updated history as part of the shared record. "
    "Bitcoin prices can change sharply, so understanding the technology does not remove the financial risk of buying or holding the currency. "
    "The practical idea is a public payment system in which participants can check the rules and the record without relying on one central operator.";

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}

std::string environment(const char * name) {
    const auto value = std::getenv(name);
    return value ? value : "";
}

struct Event {
    std::int64_t milliseconds;
    std::string kind;
    std::size_t index;
    std::size_t generated_bytes;
};

struct Trace {
    Clock::time_point start = Clock::now();
    std::atomic<std::size_t> generated_bytes{0};
    std::atomic<std::int64_t> generation_end{-1};
    std::atomic<std::int64_t> first_pcm{-1};
    std::atomic<std::size_t> generated_at_first_pcm{0};
    std::atomic<std::int64_t> second_synthesis{-1};
    std::atomic<std::size_t> played_samples{0};
    std::atomic<std::size_t> first_segment_samples{0};
    std::atomic<std::size_t> played_at_second_synthesis{0};
    std::vector<Event> events;
    std::mutex mutex;

    std::int64_t elapsed() const {
        return std::chrono::duration_cast<std::chrono::milliseconds>(Clock::now() - start).count();
    }

    void mark(const std::string & kind, std::size_t index = 0) {
        std::lock_guard<std::mutex> lock(mutex);
        events.push_back({elapsed(), kind, index, generated_bytes.load()});
    }
};

class UnusedRecognizer final : public Recognizer {
    std::string transcribe(const Audio &, Cancellation &) override {
        throw std::logic_error("Playback priority model test uses text input");
    }
};

class ObservedModel final : public LanguageModel {
public:
    ObservedModel(std::unique_ptr<LanguageModel> model, Trace & trace) : model_(std::move(model)), trace_(trace) {}

    void generate(const std::vector<Message> & messages, const TokenCallback & emit, Cancellation & stop) override {
        std::size_t token = 0;
        trace_.mark("generation_start");
        model_->generate(messages, [&](const std::string & text) {
            trace_.generated_bytes.fetch_add(text.size());
            trace_.mark("token", ++token);
            return emit(text);
        }, stop);
        trace_.generation_end.store(trace_.elapsed());
        trace_.mark("generation_end", token);
    }

private:
    std::unique_ptr<LanguageModel> model_;
    Trace & trace_;
};

class ObservedSynthesizer final : public Synthesizer {
public:
    ObservedSynthesizer(std::unique_ptr<Synthesizer> engine, Trace & trace) : engine_(std::move(engine)), trace_(trace) {}
    void release_thread_resources() noexcept override { engine_->release_thread_resources(); }

    void synthesize(const SpeechSegment & segment, const AudioCallback & emit, Cancellation & stop) override {
        const auto index = ++calls_;
        trace_.mark("synthesis_start", index);
        if (index == 2) {
            trace_.second_synthesis.store(trace_.elapsed());
            trace_.played_at_second_synthesis.store(trace_.played_samples.load());
        }
        engine_->synthesize(segment, [&](const float * pcm, std::size_t count, int rate) {
            if (index == 1) trace_.first_segment_samples.fetch_add(count);
            std::int64_t pending = -1;
            if (trace_.first_pcm.compare_exchange_strong(pending, trace_.elapsed())) {
                trace_.generated_at_first_pcm.store(trace_.generated_bytes.load());
            }
            trace_.mark("synthesis_pcm", index);
            return emit(pcm, count, rate);
        }, stop);
        trace_.mark("synthesis_end", index);
    }

    std::size_t calls() const { return calls_; }

private:
    std::unique_ptr<Synthesizer> engine_;
    Trace & trace_;
    std::size_t calls_ = 0;
};

struct Playback {
    Trace & trace;
    Clock::time_point previous_end{};
    double maximum_gap_ms = 0;
    double total_gap_ms = 0;
    double audio_seconds = 0;
    std::int64_t first_playback_end = -1;
    std::size_t text_events = 0;

    bool play(const float *, std::size_t count, int rate) {
        const auto now = Clock::now();
        if (previous_end != Clock::time_point{}) {
            const auto gap = std::chrono::duration<double, std::milli>(now - previous_end).count();
            maximum_gap_ms = std::max(maximum_gap_ms, gap);
            total_gap_ms += gap;
        } else {
            trace.mark("playback_start");
        }
        const auto seconds = static_cast<double>(count) / rate;
        audio_seconds += seconds;
        std::this_thread::sleep_for(std::chrono::duration<double>(seconds));
        trace.played_samples.fetch_add(count);
        previous_end = Clock::now();
        return true;
    }

    void boundary(std::size_t offset, bool finished) {
        trace.mark(finished ? "playback_segment_end" : "playback_segment_start", offset);
        if (finished && first_playback_end < 0) first_playback_end = trace.elapsed();
    }
};

void warm_models(LanguageModel & model, Synthesizer & synthesizer) {
    Cancellation stop;
    model.generate({{"system", "Reply briefly."}, {"user", "Say ready."}}, [](const std::string &) { return true; }, stop);
    synthesizer.synthesize({"Bitcoin is a digital currency that operates without a central bank."},
        [](const float *, std::size_t, int) { return true; }, stop);
    synthesizer.release_thread_resources();
}

void print_trace(const Trace & trace, const Playback & playback, const TurnResult & result) {
    for (const auto & event : trace.events) {
        std::cout << "TRACE " << event.milliseconds << " ms " << event.kind << " index=" << event.index
                  << " generated_bytes=" << event.generated_bytes << '\n';
    }
    std::cout << "SUMMARY first_pcm_ms=" << trace.first_pcm.load() << " generation_end_ms=" << trace.generation_end.load()
              << " generated_at_first_pcm=" << trace.generated_at_first_pcm.load() << " generated_total=" << trace.generated_bytes.load()
              << " second_synthesis_ms=" << trace.second_synthesis.load() << " first_playback_end_ms=" << playback.first_playback_end
              << " maximum_playback_gap_ms=" << playback.maximum_gap_ms << " total_playback_gap_ms=" << playback.total_gap_ms
              << " audio_seconds=" << playback.audio_seconds << '\n';
    std::cout << "Reply: " << result.reply << '\n';
}

void assert_priorities(const Trace & trace, const Playback & playback, const ObservedSynthesizer & synthesizer,
                       const TurnResult & result, bool baseline) {
    require(!result.cancelled && !result.output_limited, "Playback priority reply was cancelled or truncated");
    require(synthesizer.calls() >= minimum_reply_segments, "The model did not produce a sufficiently long multi-segment reply");
    require(trace.first_pcm.load() >= 0 && playback.audio_seconds > 0, "No audio was produced");
    if (baseline) return;
    require(trace.first_pcm.load() < trace.generation_end.load(), "Long language-model generation finished before the first speech audio");
    require(trace.generated_at_first_pcm.load() < trace.generated_bytes.load(), "The complete reply was generated before the first speech audio");
    require(trace.second_synthesis.load() < playback.first_playback_end, "The next segment was not synthesized while the first was playing");
    require(trace.played_at_second_synthesis.load() < trace.first_segment_samples.load(), "Lookahead synthesis waited for all first-segment samples");
}

void run_models(const std::string & llm, const std::filesystem::path & models) {
    LanguageModelConfig language;
    language.model_path = llm;
    language.gpu_layers = -1;
    language.max_tokens = reply_token_limit;
    language.temperature = 0.0f;
    SynthesizerConfig speech;
    speech.engine = "chatterbox";
    speech.model_path = (models / "chatterbox-t3-turbo.gguf").string();
    speech.chatterbox_s3gen_path = (models / "chatterbox-s3gen.gguf").string();
    speech.backend = "vulkan";
    speech.gpu_layers = 1;
    auto model = make_language_model(language);
    auto engine = make_synthesizer(speech);
    warm_models(*model, *engine);
    Trace trace;
    ObservedModel observed_model(std::move(model), trace);
    ObservedSynthesizer observed_speech(std::move(engine), trace);
    UnusedRecognizer recognizer;
    PipelineConfig config;
    config.system_prompt = "Copy the passage supplied by the user verbatim, without any introduction or additional text.";
    config.max_output_chars = reply_byte_limit;
    config.max_history_chars = history_byte_limit;
    Pipeline pipeline(recognizer, observed_model, observed_speech, config);
    Playback playback{trace};
    TurnCallbacks callbacks;
    callbacks.on_text = [&](const std::string &) { trace.mark("display_text", ++playback.text_events); };
    callbacks.on_audio = [&](const float * pcm, std::size_t count, int rate) { return playback.play(pcm, count, rate); };
    callbacks.on_speech_boundary = [&](std::size_t offset, bool finished) { playback.boundary(offset, finished); };
    Cancellation stop;
    trace.start = Clock::now();
    const auto result = pipeline.run_text(std::string("Repeat this passage exactly:\n") + passage, stop, callbacks);
    print_trace(trace, playback, result);
    assert_priorities(trace, playback, observed_speech, result, environment("CONVERSATION_TEST_PLAYBACK_BASELINE") == "1");
}
} // namespace

int main() {
    const auto llm = environment("CONVERSATION_TEST_PLAYBACK_LLM");
    const auto models = environment("CONVERSATION_TEST_PLAYBACK_MODELS");
    if (llm.empty() || models.empty()) {
        std::cout << "Set CONVERSATION_TEST_PLAYBACK_LLM and CONVERSATION_TEST_PLAYBACK_MODELS to test real GPU playback priority.\n";
        return skipped_test;
    }
    try {
        configure_runtime_logging(false);
        run_models(llm, models);
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "Playback priority model test: " << error.what() << '\n';
        return 1;
    }
}
