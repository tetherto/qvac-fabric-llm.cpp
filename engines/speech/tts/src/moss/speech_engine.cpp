#include "tts-cpp/moss/speech.h"

#include "moss/speech_codec.h"
#include "moss/speech_generation.h"
#include "moss/speech_lm.h"
#include "moss/speech_prompt.h"
#include "moss/speech_request.h"
#include "moss/speech_tokenizer.h"

#include "backend_selection.h"

#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace tts_cpp::moss {
namespace {

using detail::SpeechCodec;
using detail::SpeechLM;
using detail::SpeechRow;
using detail::SpeechTextTokenizer;
using detail::SpeechTurn;
using detail::SpeechTurnRole;

constexpr int MIN_NEW_TOKENS = 10;
constexpr int PREFILL_BATCH_TOKENS = 256;
constexpr size_t MAX_MESSAGES = 256;
constexpr size_t MAX_TEXT_BYTES = 16384;
constexpr int MIN_SAMPLE_RATE = 8000;
constexpr int MAX_SAMPLE_RATE = 192000;
constexpr double MAX_AUDIO_SECONDS = 600.0;
constexpr double MAX_VOICE_SECONDS = 60.0;
constexpr float MAX_TEMPERATURE = 10.0f;
constexpr float MAX_REPLY_SECONDS = 3600.0f;
// Reply length the resident decoder is sized for; its stage arenas grow with the reply.
constexpr float PLANNED_REPLY_SECONDS = 30.0f;
// KV cache and prefill/step graphs of a turn, on top of both weight sets.
constexpr uint64_t TURN_HEADROOM_BYTES = detail::SPEECH_COREML_TURN_HEADROOM_BYTES;

[[noreturn]] void fail(const std::string & message) {
    throw std::runtime_error("moss speech: " + message);
}

double elapsed_ms(std::chrono::steady_clock::time_point since) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - since).count();
}

SpeechTurnRole turn_role(SpeechRole role) {
    switch (role) {
        case SpeechRole::System:    return SpeechTurnRole::System;
        case SpeechRole::Assistant: return SpeechTurnRole::Assistant;
        case SpeechRole::User:      break;
    }
    return SpeechTurnRole::User;
}

void validate_audio(const std::vector<float> & audio, int sample_rate, double max_seconds, const char * what) {
    if (sample_rate < MIN_SAMPLE_RATE || sample_rate > MAX_SAMPLE_RATE) {
        fail(std::string(what) + " sample rate must be in [" + std::to_string(MIN_SAMPLE_RATE) + ", " +
             std::to_string(MAX_SAMPLE_RATE) + "] Hz");
    }
    if ((double) audio.size() / sample_rate > max_seconds) {
        fail(std::string(what) + " is longer than " + std::to_string((int) max_seconds) + " s");
    }
}

void validate_message(const SpeechMessage & message) {
    if (message.audio.empty() == message.text.empty()) {
        fail("each message carries exactly one of text or audio");
    }
    if (message.text.size() > MAX_TEXT_BYTES) {
        fail("message text must be at most " + std::to_string(MAX_TEXT_BYTES) + " bytes");
    }
    if (!message.audio.empty()) {
        validate_audio(message.audio, message.sample_rate, MAX_AUDIO_SECONDS, "message audio");
    }
}

void validate_messages(const std::vector<SpeechMessage> & messages) {
    if (messages.empty() || messages.size() > MAX_MESSAGES) {
        fail("a request needs 1.." + std::to_string(MAX_MESSAGES) + " messages");
    }
    for (const SpeechMessage & message : messages) {
        validate_message(message);
    }
    if (messages.back().role != SpeechRole::User) {
        fail("the last message must be the user's turn");
    }
}

void validate_sampling(const SpeechRequest & request) {
    if (!request.greedy && !(request.temperature > 0.0f && request.temperature <= MAX_TEMPERATURE)) {
        fail("temperature must be in (0, " + std::to_string((int) MAX_TEMPERATURE) + "]");
    }
    if (!(request.top_p > 0.0f && request.top_p <= 1.0f) || request.top_k < 0) {
        fail("top_p must be in (0, 1] and top_k must not be negative");
    }
    if (request.max_new_tokens < 0) {
        fail("max_new_tokens must not be negative");
    }
    if (!std::isfinite(request.max_reply_seconds) || request.max_reply_seconds < 0.0f ||
        request.max_reply_seconds > MAX_REPLY_SECONDS) {
        fail("max_reply_seconds must be in [0, " + std::to_string((int) MAX_REPLY_SECONDS) + "]");
    }
}

detail::SpeechSampling sampling_of(const SpeechRequest & request) {
    return {!request.greedy, request.temperature, request.top_p, request.top_k};
}

} // namespace

namespace detail {

void validate_speech_request(const SpeechRequest & request) {
    validate_messages(request.messages);
    validate_sampling(request);
    if (!request.voice.empty()) {
        validate_audio(request.voice, request.voice_sample_rate, MAX_VOICE_SECONDS, "voice prompt");
    }
}

void check_speech_context(size_t prompt_rows, int max_new_tokens, int n_ctx_train) {
    if ((int64_t) prompt_rows + max_new_tokens > n_ctx_train) {
        fail("the conversation and max_new_tokens exceed the model context");
    }
}

int speech_generation_budget(size_t prompt_rows, int requested_tokens, int n_ctx_train) {
    if (requested_tokens < 0) {
        fail("max_new_tokens must not be negative");
    }
    if (n_ctx_train <= 0 || prompt_rows >= (size_t) n_ctx_train) {
        fail("the conversation leaves no room for a reply in the model context");
    }
    const int budget = requested_tokens > 0 ? requested_tokens : n_ctx_train - (int) prompt_rows;
    check_speech_context(prompt_rows, budget, n_ctx_train);
    return budget;
}

bool speech_stages_fit(uint64_t device_free_bytes, uint64_t decoder_bytes) {
    return decoder_bytes <= device_free_bytes && device_free_bytes - decoder_bytes >= TURN_HEADROOM_BYTES;
}

bool speech_decode_within_plan(uint64_t planned_bytes, uint64_t decode_bytes) {
    return decode_bytes != std::numeric_limits<uint64_t>::max() && decode_bytes <= planned_bytes;
}

} // namespace detail

struct SpeechEngine::Impl {
    SpeechOptions options;
    std::unique_ptr<SpeechLM> lm;
    std::unique_ptr<SpeechCodec> codec;
    std::unique_ptr<SpeechTextTokenizer> tokenizer;
    bool stages_resident = false;
    uint64_t planned_decoder_bytes = 0;
    std::atomic<bool> cancel_requested{false};
    // Counts cancel() calls. A blocking coreml_wait() or coreml_prewarm()
    // ends when it moves past the value seen when the wait started.
    std::atomic<uint64_t> coreml_cancels{0};
    std::mutex respond_mutex;

    void load() {
        if (options.model_path.empty() || options.codec_path.empty()) {
            fail("model_path and codec_path are required");
        }
        if (!options.backends_dir.empty()) {
            ::tts_cpp::detail::set_backends_directory(options.backends_dir);
        }
        const detail::BackendRequest request = detail::backend_request(options);
        lm = std::make_unique<SpeechLM>(options.model_path, request, options.n_threads);
        codec = std::make_unique<SpeechCodec>(
            options.codec_path, request, options.n_threads, options.coreml,
            detail::speech_ggml_projection({options.model_path, options.codec_path}));
        codec->tokenizer().set_cancel(&cancel_requested);
        tokenizer = std::make_unique<SpeechTextTokenizer>(lm->tokenizer_tokens(), lm->tokenizer_merges(),
                lm->tokenizer_types());
        hold_stages_together();
    }

    size_t planned_reply_codes() const {
        return (size_t) std::ceil(PLANNED_REPLY_SECONDS * tokens_per_second());
    }

    // Reloading the LM before every prefill costs seconds per turn, so keep it
    // and the decoder resident together when the device holds both and a
    // turn. Upload the decoder now: uploading it beside an LM that has already
    // run measured ~50x slower on NVIDIA Vulkan.
    void hold_stages_together() {
        if (lm->runs_on_cpu() || !codec->decodes_on_gpu()) {
            return;
        }
        stages_resident = detail::try_hold_stages([this] {
            const uint64_t decoder = codec->decoder_device_bytes(planned_reply_codes(), codec->default_voice_size());
            if (decoder == 0 || !detail::speech_stages_fit(lm->free_device_bytes(), decoder)) {
                return false;
            }
            codec->hold_decoder();
            planned_decoder_bytes = decoder;
            return true;
        }, [this] { codec->release_decoder_hold(); });
    }

    // The plan covers the default voice up to planned_reply_codes(); a custom
    // voice's conditioning (up to 60 s) can need more even for a short reply.
    bool decode_within_plan(size_t n_codes, const SpeechRequest & request, const detail::SpeechVoice & voice) const {
        if (n_codes > planned_reply_codes()) {
            return false;
        }
        return request.voice.empty() ||
               detail::speech_decode_within_plan(planned_decoder_bytes, codec->decoder_device_bytes(n_codes, voice));
    }

    // Back to staging the LM and decoder turn by turn, for the rest of the
    // engine's life.
    void release_stages() {
        codec->release_decoder_hold();
        stages_resident = false;
    }

    float tokens_per_second() const {
        const detail::SpeechVqConfig & vq = codec->tokenizer().config();
        return (float) vq.sample_rate / (float) vq.samples_per_token();
    }

    bool cancelled() const {
        return cancel_requested.load();
    }

    detail::SpeechStop stop_signal() const {
        return [this] { return cancelled(); };
    }

    SpeechTurn turn_of(const SpeechMessage & message) {
        SpeechTurn turn{turn_role(message.role), message.text, {}, !message.audio.empty()};
        if (turn.is_audio) {
            turn.audio_codes = codec->encode(message.audio, message.sample_rate, stop_signal());
        }
        return turn;
    }

    std::vector<SpeechTurn> turns_of(const std::vector<SpeechMessage> & messages) {
        std::vector<SpeechTurn> turns;
        for (size_t i = 0; i < messages.size() && !cancelled(); ++i) {
            turns.push_back(turn_of(messages[i]));
        }
        return turns;
    }

    detail::SpeechLimits limits_of(const SpeechRequest & request, size_t prompt_rows) const {
        const int max_new = detail::speech_generation_budget(prompt_rows, request.max_new_tokens, lm->config().n_ctx_train);
        const int reply_codes = (int) std::ceil(request.max_reply_seconds * tokens_per_second());
        return {max_new, MIN_NEW_TOKENS, reply_codes};
    }

    bool keep_going(const SpeechProgress & progress, int generated, int limit) const {
        return !cancel_requested && (!progress || progress(generated, limit));
    }

    bool generate(detail::SpeechGenerationState & state, detail::SpeechLogits logits, const SpeechRequest & request,
                  const detail::SpeechLimits & limits, const SpeechProgress & progress) {
        return detail::run_speech_generation(*lm, state, std::move(logits), sampling_of(request), request.seed,
                [&](int generated) { return keep_going(progress, generated, limits.max_new_tokens); });
    }

    const detail::SpeechVoice & reply_voice(const SpeechRequest & request, detail::SpeechVoice & custom) {
        if (request.voice.empty()) {
            return codec->default_voice();
        }
        custom = codec->voice(request.voice, request.voice_sample_rate);
        return custom;
    }

    void speak(SpeechResult & result, const std::vector<int32_t> & codes, const detail::SpeechVoice & voice) {
        const auto decode_start = std::chrono::steady_clock::now();
        detail::SpeechDecodeOptions decode;
        decode.cancel = &cancel_requested;
        decode.release_decoder = !lm->runs_on_cpu();
        result.pcm = codec->decode(codes, voice, decode);
        result.decode_ms = elapsed_ms(decode_start);
        result.cancelled = cancel_requested.load();
    }

    std::vector<SpeechRow> encode_prompt(const SpeechRequest & request, SpeechResult & result) {
        const auto encode_start = std::chrono::steady_clock::now();
        std::vector<SpeechTurn> turns;
        try {
            turns = turns_of(request.messages);
        } catch (const detail::TokenizationCancelled &) {
            // run() returns the cancelled result.
        }
        result.encode_ms = elapsed_ms(encode_start);
        if (cancelled()) {
            return {};
        }
        return detail::speech_prompt(lm->config(), *tokenizer, turns, !request.text_reply);
    }

    detail::SpeechLogits prefill_prompt(const std::vector<SpeechRow> & prompt, const detail::SpeechLimits & limits,
                                        SpeechResult & result) {
        const auto prefill_start = std::chrono::steady_clock::now();
        const int n_ctx = result.prompt_tokens + limits.max_new_tokens;
        // A long conversation's KV cache or prefill graphs can need the
        // decoder's memory; begin() resets the KV cache for the retry.
        detail::SpeechLogits logits = detail::retry_after_releasing_stages(stages_resident,
                [&] {
                    lm->begin(n_ctx);
                    return lm->prefill(prompt, PREFILL_BATCH_TOKENS, stop_signal());
                },
                [this] { release_stages(); });
        result.prefill_ms = elapsed_ms(prefill_start);
        return logits;
    }

    static SpeechResult cancelled_result(SpeechResult result) {
        result.cancelled = true;
        return result;
    }

    SpeechResult run(const SpeechRequest & request, const SpeechProgress & progress) {
        SpeechResult result;
        result.sample_rate = codec->sample_rate();
        const std::vector<SpeechRow> prompt = encode_prompt(request, result);
        if (cancelled()) {
            return cancelled_result(result);
        }
        result.prompt_tokens = (int) prompt.size();
        const detail::SpeechLimits limits = limits_of(request, prompt.size());
        detail::SpeechLogits logits = prefill_prompt(prompt, limits, result);
        if (cancelled()) {
            return cancelled_result(result);
        }
        return reply(request, progress, prompt.back(), limits, std::move(logits), result);
    }

    SpeechResult reply(const SpeechRequest & request, const SpeechProgress & progress, const SpeechRow & last_prompt_row,
                       const detail::SpeechLimits & limits, detail::SpeechLogits logits, SpeechResult result) {
        const auto generate_start = std::chrono::steady_clock::now();
        detail::SpeechGenerationState state(lm->config().tokens, last_prompt_row, limits);
        result.cancelled = !generate(state, std::move(logits), request, limits, progress);
        result.generate_ms = elapsed_ms(generate_start);
        result.generated_tokens = (int) state.generated().size();
        result.truncated = state.truncated();
        result.text = detail::speech_reply_text(*tokenizer, state.generated(), lm->config().tokens);
        const std::vector<int32_t> codes = detail::speech_reply_codes(state.generated(), lm->config().tokens);
        result.reply_tokens = (int) codes.size();
        // Each request begins with a fresh prompt; the completed LM's KV and
        // prefill graph buffers are no longer needed during S3Gen/HiFT decode.
        lm->release_generation();
        if (result.cancelled || request.text_reply) {
            return result;
        }
        detail::SpeechVoice custom;
        const detail::SpeechVoice * conditioned = nullptr;
        try {
            conditioned = &reply_voice(request, custom);
        } catch (const detail::TokenizationCancelled &) {
            // The voice is discarded whole, and the default voice stays uncached.
            return cancelled_result(result);
        }
        const detail::SpeechVoice & voice = *conditioned;
        if (stages_resident && !decode_within_plan(codes.size(), request, voice)) {
            release_stages();
        }
        // Otherwise an LM on a GPU or the NPU and the S3Gen decoder exceed
        // smaller GPUs and 12 GB phones when resident together. Keep metadata
        // and backend identity, but reload LM weights at the next begin().
        if (!lm->runs_on_cpu() && !stages_resident) {
            lm->release_weights();
        }
        speak(result, codes, voice);
        return result;
    }

    SpeechResult respond(const SpeechRequest & request, const SpeechProgress & progress) {
        std::unique_lock<std::mutex> lock(respond_mutex, std::try_to_lock);
        if (!lock.owns_lock()) {
            fail("a response is already in progress on this instance");
        }
        cancel_requested = false;
        detail::validate_speech_request(request);
        codec->tokenizer().begin_run();
        SpeechResult result = run(request, progress);
        result.tokenizer_backend = codec->tokenizer().run_backend();
        result.coreml_pending = codec->tokenizer().run_pending();
        return result;
    }
};

SpeechEngine::SpeechEngine(const SpeechOptions & options) : impl_(new Impl) {
    impl_->options = options;
    impl_->load();
}

SpeechEngine::~SpeechEngine() = default;

SpeechResult SpeechEngine::respond(const SpeechRequest & request, const SpeechProgress & progress) {
    return impl_->respond(request, progress);
}

void SpeechEngine::cancel() noexcept {
    impl_->cancel_requested = true;
    impl_->coreml_cancels.fetch_add(1, std::memory_order_relaxed);
}

int SpeechEngine::sample_rate() const noexcept {
    return impl_->codec->sample_rate();
}

float SpeechEngine::tokens_per_second() const noexcept {
    return impl_->tokens_per_second();
}

const char * SpeechEngine::backend_name() const noexcept {
    return impl_->lm->backend_name();
}

bool SpeechEngine::tokenizer_on_coreml() const noexcept {
    return impl_->codec->tokenizer().on_coreml();
}

std::string SpeechEngine::coreml_status() const {
    return impl_->codec->tokenizer().coreml().status();
}

std::string SpeechEngine::coreml_construction_json() const {
    return impl_->codec->tokenizer().coreml().construction_json();
}

std::string SpeechEngine::coreml_prewarm(CoremlOptions::Prewarm scope, bool wait) {
    return impl_->codec->tokenizer().coreml().prewarm(scope, wait, impl_->coreml_cancels);
}

bool SpeechEngine::coreml_wait(int64_t timeout_ms) const {
    return impl_->codec->tokenizer().coreml().wait(timeout_ms, &impl_->coreml_cancels);
}

} // namespace tts_cpp::moss
