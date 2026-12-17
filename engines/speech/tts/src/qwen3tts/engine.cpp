#include "tts-cpp/qwen3tts/engine.h"

#include "../backend_selection.h"
#include "llama.h"
#if __has_include("mtmd-helper.h")
#include "mtmd-helper.h"
#else
#include "llama/mtmd/mtmd-helper.h"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace tts_cpp::qwen3tts {
namespace {

using Clock = std::chrono::steady_clock;
using Model = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
using Context = std::unique_ptr<llama_context, decltype(&llama_free)>;
using Sampler = std::unique_ptr<llama_sampler, decltype(&llama_sampler_free)>;

enum class RequestState { idle, active, cancelled };

class RequestGuard {
public:
    explicit RequestGuard(std::atomic<RequestState> & state) : state(state) {
        auto expected = RequestState::idle;
        if (!state.compare_exchange_strong(expected, RequestState::active)) {
            throw std::logic_error("A Qwen3-TTS request is already active");
        }
    }
    ~RequestGuard() {
        state.store(RequestState::idle);
    }
    RequestGuard(const RequestGuard &) = delete;
    RequestGuard & operator=(const RequestGuard &) = delete;

private:
    std::atomic<RequestState> & state;
};

double elapsed_ms(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

ggml_backend_dev_t select_device(const EngineOptions & options) {
    if (!options.backends_dir.empty()) {
        detail::set_backends_directory(options.backends_dir);
    }
    detail::ensure_backends_loaded();
    if (options.backend == "cpu" || options.backend == "CPU" || (options.backend.empty() && !options.use_gpu)) {
        return nullptr;
    }

    if (!options.backend.empty()) {
        auto * device = ggml_backend_dev_by_name(options.backend.c_str());
        if (device && ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            return device;
        }
        throw std::invalid_argument("Qwen3-TTS device unavailable: " + options.backend);
    }
    auto * device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!device) {
        device = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    }
    if (!device) {
        throw std::runtime_error("Qwen3-TTS requested a GPU, but no GPU is available");
    }
    return device;
}

void validate_request(const std::string & text, const SynthesisOptions & options) {
    if (text.empty() || text.size() > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("Qwen3-TTS requires nonempty, tokenizable text");
    }
    if (!options.voice.empty() && !options.reference_audio_path.empty()) {
        throw std::invalid_argument("Qwen3-TTS accepts one speaker source per request");
    }
    if (!options.reference_transcript.empty() && options.reference_audio_path.empty()) {
        throw std::invalid_argument("A Qwen3-TTS reference transcript requires reference audio");
    }
    if (options.max_reference_seconds == 0) {
        throw std::invalid_argument("Qwen3-TTS requires a positive reference duration limit");
    }
    if (options.max_frames <= 0 || options.top_k <= 0 || !std::isfinite(options.temperature) ||
            options.temperature < 0.0f || !(options.top_p > 0.0f && options.top_p <= 1.0f) ||
            !std::isfinite(options.repetition_penalty) || options.repetition_penalty < 1.0f) {
        throw std::invalid_argument("Invalid Qwen3-TTS generation settings");
    }
}

Sampler make_sampler(const llama_model * model, const SynthesisOptions & options, int max_frames) {
    Sampler sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()), llama_sampler_free);
    const llama_vocab * vocab = llama_model_get_vocab(model);
    const int32_t n_vocab = llama_vocab_n_tokens(vocab);
    int32_t n_suppress = 0;
    const auto * suppressed = llama_vocab_get_suppress_tokens(vocab, &n_suppress);
    std::vector<llama_logit_bias> biases;
    biases.reserve(n_suppress);
    for (int32_t i = 0; i < n_suppress; i++) {
        biases.push_back({suppressed[i], -std::numeric_limits<float>::infinity()});
    }
    if (!biases.empty()) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_logit_bias(n_vocab, biases.size(), biases.data()));
    }
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_penalties(
        n_vocab, max_frames, options.repetition_penalty, 0.0f, 0.0f));
    if (options.temperature == 0.0f) {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    } else {
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_k(options.top_k));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_temp(options.temperature));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_top_p(options.top_p, 1));
        llama_sampler_chain_add(sampler.get(), llama_sampler_init_dist(options.seed));
    }
    return sampler;
}

} // namespace

struct Engine::Impl {
    explicit Impl(const EngineOptions & options) {
        if (options.model_path.empty() || options.codec_path.empty() || options.n_threads <= 0 ||
                options.context == 0 || options.batch == 0) {
            throw std::invalid_argument("Qwen3-TTS requires model paths and positive thread, context, and batch sizes");
        }
        auto * device = select_device(options);
        llama_backend_init();
        ggml_backend_dev_t devices[] = {device, nullptr};
        backend = device ? ggml_backend_dev_name(device) : "CPU";

        auto model_params = llama_model_default_params();
        model_params.n_gpu_layers = device ? -1 : 0;
        model_params.devices = devices;
        model.reset(llama_model_load_from_file(options.model_path.c_str(), model_params));
        if (!model) {
            throw std::runtime_error("Failed to load the Qwen3-TTS talker");
        }

        auto ctx_params = llama_context_default_params();
        ctx_params.n_ctx = options.context;
        ctx_params.n_batch = std::min(options.batch, options.context);
        ctx_params.n_ubatch = ctx_params.n_batch;
        ctx_params.n_threads = options.n_threads;
        ctx_params.n_threads_batch = options.n_threads;
        ctx_params.embeddings = true;
        ctx_params.pooling_type = LLAMA_POOLING_TYPE_NONE;
        context.reset(llama_init_from_model(model.get(), ctx_params));
        if (!context) {
            throw std::runtime_error("Failed to initialize the Qwen3-TTS talker context");
        }

        auto codec_params = mtmd_context_params_default();
        codec_params.use_gpu = device != nullptr;
        codec_params.device = device;
        codec_params.backend_device = device ? backend.c_str() : nullptr;
        codec_params.n_threads = options.n_threads;
        codec_params.audio_code_predictor_coreml_model = options.coreml_model_path.c_str();
        codec_params.audio_code_predictor_coreml_required = options.coreml_required;
        codec_params.audio_speaker_coreml_model = options.speaker_coreml_model_path.c_str();
        codec_params.audio_decoder_coreml_model = options.decoder_coreml_model_path.c_str();
        codec.reset(mtmd_init_from_file(options.codec_path.c_str(), model.get(), codec_params));
        if (!codec || mtmd_gen_audio_get_info(codec.get()).type != MTMD_GEN_AUDIO_TYPE_QWEN3TTS) {
            throw std::runtime_error("Failed to load a matching Qwen3-TTS codec");
        }
        gen.init(context.get(), codec.get());
        if (!gen.valid()) {
            throw std::runtime_error("Failed to initialize the Qwen3-TTS generation pipeline");
        }
    }

    mtmd::bitmap_ptr load_speaker(const SynthesisOptions & options) const {
        if (!options.reference_audio_path.empty()) {
            auto decode_options = mtmd_helper_init_opt_default();
            const int sample_rate = mtmd_get_audio_sample_rate(codec.get());
            decode_options.max_audio_frames = (uint64_t) options.max_reference_seconds * sample_rate;
            if (!options.reference_transcript.empty()) {
                const auto codec_limit = mtmd_gen_audio_reference_max_samples(codec.get());
                if (codec_limit > 0) {
                    decode_options.max_audio_frames = std::min(decode_options.max_audio_frames, codec_limit);
                }
            }
            auto ref = mtmd_helper_bitmap_init_from_file(
                codec.get(), options.reference_audio_path.c_str(), false, decode_options);
            mtmd::bitmap_ptr bitmap(ref.bitmap);
            mtmd_helper::video_ptr video(ref.video_ctx);
            if (is_cancelled()) {
                return {};
            }
            if (ref.status == MTMD_HELPER_BITMAP_AUDIO_TOO_LONG) {
                const auto seconds = decode_options.max_audio_frames / sample_rate;
                throw std::invalid_argument("Qwen3-TTS reference audio exceeds the " + std::to_string(seconds) + " second limit");
            }
            if (!bitmap) {
                throw std::runtime_error("Failed to load Qwen3-TTS reference audio");
            }
            if (video || !mtmd_bitmap_is_audio(bitmap.get()) || mtmd_bitmap_get_n_bytes(bitmap.get()) == 0) {
                throw std::invalid_argument("Qwen3-TTS reference must be nonempty audio");
            }
            return bitmap;
        }
        if (!options.voice.empty()) {
            mtmd::bitmap_ptr voice(mtmd_gen_audio_get_voice(codec.get(), options.voice.c_str()));
            if (!voice) {
                throw std::invalid_argument("Unknown Qwen3-TTS voice: " + options.voice);
            }
            return voice;
        }
        return {};
    }

    bool prepare_prompt(const std::string & text, const SynthesisOptions & options, bool stream) {
        const auto speaker = load_speaker(options);
        if (is_cancelled()) {
            return false;
        }
        auto input = mtmd_helper_gen_audio_inp_default();
        input.prompt = text.data();
        input.prompt_len = text.size();
        input.lang = options.language.c_str();
        input.instructions = options.instructions.c_str();
        input.speaker_ref_text = options.reference_transcript.empty() ? nullptr : options.reference_transcript.c_str();
        input.interleave_text = options.interleave_text;
        input.speaker_ref = speaker.get();
        input.stream = stream;
        input.out_type = MTMD_HELPER_GEN_AUDIO_OUTTYPE_PCM;
        input.seed = options.seed;
        input.temp = options.temperature;
        input.top_k = options.temperature == 0.0f ? 1 : options.top_k;
        input.top_p = options.top_p;
        const int32_t prepared = gen.set_input_with_abort(&input, [](void * data) {
            return static_cast<const Impl *>(data)->is_cancelled();
        }, this);
        if (prepared == MTMD_HELPER_GEN_AUDIO_INPUT_CANCELLED) {
            return false;
        }
        if (prepared != 0) {
            throw std::runtime_error("Failed to prepare the Qwen3-TTS input");
        }
        while (!is_cancelled()) {
            const int32_t remaining = gen.step_prompt(llama_n_batch(context.get()));
            if (remaining == 0) {
                return true;
            }
            if (remaining < 0) {
                throw std::runtime_error("Failed to evaluate the Qwen3-TTS prompt");
            }
        }
        return false;
    }

    void deliver_audio(SynthesisResult & result, const AudioCallback & callback, Clock::time_point start) {
        const char * data = nullptr;
        size_t size = 0;
        int64_t n_samples = 0;
        if (gen.get_output(&result.sample_rate, &data, &size, &n_samples) != 0) {
            throw std::runtime_error("Failed to read Qwen3-TTS audio");
        }
        if (n_samples == 0) {
            return;
        }
        if (result.first_audio_ms == 0) {
            result.first_audio_ms = elapsed_ms(start);
        }
        const auto * pcm = reinterpret_cast<const float *>(data);
        if (callback) {
            if (!callback(pcm, (size_t) n_samples, result.sample_rate)) {
                cancel();
            }
        } else {
            result.pcm.assign(pcm, pcm + n_samples);
        }
    }

    void generate(const SynthesisOptions & options, const AudioCallback & callback,
                  SynthesisResult & result, Clock::time_point start) {
        const float * hidden = llama_get_embeddings_ith(context.get(), -1);
        const llama_pos prompt_end = llama_memory_seq_pos_max(llama_get_memory(context.get()), 0);
        const int max_frames = std::min(options.max_frames, (int) llama_n_ctx(context.get()) - prompt_end - 1);
        if (max_frames <= 0) {
            throw std::runtime_error("Qwen3-TTS prompt leaves no room for generation");
        }
        auto sampler = make_sampler(model.get(), options, max_frames);
        while (result.generated_frames < max_frames && !is_cancelled()) {
            const llama_token code = llama_sampler_sample(sampler.get(), context.get(), -1);
            const float * next = nullptr;
            bool stop = false;
            if (gen.step_gen(code, hidden, &next, &stop) != 0) {
                throw std::runtime_error("Failed to generate a Qwen3-TTS frame");
            }
            if (!next) {
                break;
            }
            hidden = next;
            result.generated_frames++;
            if (callback && !is_cancelled()) {
                deliver_audio(result, callback, start);
            }
            if (stop) {
                break;
            }
        }
    }

    SynthesisResult synthesize(const std::string & text, const SynthesisOptions & options, const AudioCallback & callback) {
        validate_request(text, options);
        RequestGuard request(request_state);
        const auto start = Clock::now();
        SynthesisResult result;
        result.sample_rate = mtmd_gen_audio_get_info(codec.get()).sample_rate;
        llama_memory_clear(llama_get_memory(context.get()), false);
        if (!is_cancelled() && prepare_prompt(text, options, (bool) callback)) {
            generate(options, callback, result, start);
            if (!is_cancelled()) {
                if (gen.flush() != 0) {
                    throw std::runtime_error("Failed to flush Qwen3-TTS audio");
                }
                deliver_audio(result, callback, start);
            }
        }
        result.cancelled = is_cancelled();
        result.generation_ms = elapsed_ms(start);
        return result;
    }

    Model model{nullptr, llama_model_free};
    Context context{nullptr, llama_free};
    mtmd::context_ptr codec;
    mtmd_helper::gen_audio gen;
    std::string backend;
    std::atomic<RequestState> request_state{RequestState::idle};

    bool is_cancelled() const noexcept {
        return request_state.load() == RequestState::cancelled;
    }

    void cancel() noexcept {
        auto expected = RequestState::active;
        request_state.compare_exchange_strong(expected, RequestState::cancelled);
    }
};

Engine::Engine(const EngineOptions & options) : impl_(std::make_unique<Impl>(options)) {}
Engine::~Engine() = default;

SynthesisResult Engine::synthesize(const std::string & text, const SynthesisOptions & options) {
    return impl_->synthesize(text, options, {});
}

SynthesisResult Engine::synthesize_stream(const std::string & text, const AudioCallback & callback,
                                          const SynthesisOptions & options) {
    if (!callback) {
        throw std::invalid_argument("Qwen3-TTS streaming requires an audio callback");
    }
    return impl_->synthesize(text, options, callback);
}

void Engine::cancel() noexcept {
    impl_->cancel();
}

int Engine::sample_rate() const noexcept {
    return mtmd_gen_audio_get_info(impl_->codec.get()).sample_rate;
}

const char * Engine::backend_name() const noexcept {
    return impl_->backend.c_str();
}

CoreMLStatus Engine::coreml_status() const noexcept {
    switch (mtmd_get_audio_code_predictor_coreml_status(impl_->codec.get())) {
        case MTMD_AUDIO_CODE_PREDICTOR_COREML_READY:    return CoreMLStatus::ready;
        case MTMD_AUDIO_CODE_PREDICTOR_COREML_ACTIVE:   return CoreMLStatus::active;
        case MTMD_AUDIO_CODE_PREDICTOR_COREML_FALLBACK: return CoreMLStatus::fallback;
        default:                                      return CoreMLStatus::off;
    }
}

bool Engine::wait_for_coreml_decoder() const {
    return mtmd_audio_decoder_wait_for_coreml(impl_->codec.get());
}

bool Engine::decoder_used_coreml() const noexcept {
    return mtmd_audio_decoder_used_coreml(impl_->codec.get());
}

bool Engine::speaker_used_coreml() const noexcept {
    return mtmd_audio_speaker_used_coreml(impl_->codec.get());
}

bool Engine::supports_instructions() const noexcept {
    return mtmd_gen_audio_supports_instructions(impl_->codec.get());
}

bool Engine::supports_reference_transcript() const noexcept {
    return mtmd_gen_audio_supports_reference_transcript(impl_->codec.get());
}

std::vector<std::string> Engine::voices() const {
    std::vector<std::string> result;
    for (int32_t i = 0; const char * name = mtmd_gen_audio_voice_name(impl_->codec.get(), i); i++) {
        result.emplace_back(name);
    }
    return result;
}

} // namespace tts_cpp::qwen3tts
