#include "llama.h"
#include "gguf.h"
#include "mtmd-helper-impl.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <cmath>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <string_view>
#include <vector>

template <typename T>
static std::vector<T> read_fixture(const char * path) {
    std::ifstream input(path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (size <= 0 || size % sizeof(T) != 0) {
        return {};
    }
    std::vector<T> data(size / sizeof(T));
    input.seekg(0);
    if (!input.read(reinterpret_cast<char *>(data.data()), size)) {
        return {};
    }
    return data;
}

static bool rejects_invalid_codebook_type(const char * mmproj_path, const llama_model * model, mtmd_context_params params) {
    std::unique_ptr<gguf_context, decltype(&gguf_free)> header(
        gguf_init_from_file(mmproj_path, {true, nullptr}), gguf_free);
    if (!header) {
        return false;
    }
    constexpr char codebook[] = "a.gen.enc.quant.rest.codebook.weight";
    const int64_t tensor = gguf_find_tensor(header.get(), codebook);
    if (tensor < 0 || gguf_get_tensor_type(header.get(), tensor) != GGML_TYPE_F32) {
        return false;
    }
    gguf_set_tensor_type(header.get(), codebook, GGML_TYPE_I32);
    const auto timestamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto path = std::filesystem::temp_directory_path() / ("qwen3tts-invalid-codebook-" + std::to_string(timestamp) + ".gguf");
    if (!gguf_write_to_file(header.get(), path.string().c_str(), true)) {
        return false;
    }
    std::filesystem::resize_file(path, std::filesystem::file_size(mmproj_path));
    mtmd::context_ptr invalid(mtmd_init_from_file(path.string().c_str(), model, params));
    std::filesystem::remove(path);
    return !invalid;
}

static bool test_concurrent_decode(mtmd_context * ctx, const mtmd_input_chunk * reference,
                                   const std::vector<int32_t> & baseline) {
    std::unique_ptr<mtmd_gen_state, decltype(&mtmd_gen_state_free)> state(
        mtmd_gen_state_init(ctx, mtmd_gen_state_params_default()), mtmd_gen_state_free);
    if (!state) {
        return false;
    }
    std::promise<void> start;
    auto ready = start.get_future();
    auto tokenizer = std::async(std::launch::async, [&] {
        ready.wait();
        std::vector<float> rows;
        std::vector<int32_t> codes;
        return mtmd_qwen3tts_encode_reference(ctx, reference, rows, codes) && codes == baseline;
    });
    auto input = mtmd_gen_inp_default(ctx);
    input.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    auto codes = baseline;
    input.codes = codes.data();
    input.n_codes = MTMD_QWEN3TTS_N_CODEBOOKS;
    mtmd_gen_out output{};
    start.set_value();
    const bool decoded = mtmd_gen_audio_process(ctx, state.get(), &input, &output) == 0 && output.n_samples > 0;
    return tokenizer.get() && decoded;
}

static bool test_decode_with_reference(mtmd_context * ctx, const std::vector<int32_t> & reference_codes) {
    constexpr size_t window_frames = 72;
    constexpr size_t samples_per_frame = 1920;
    constexpr double max_relative_rmse = 0.015;
    std::vector<int32_t> codes(window_frames * MTMD_QWEN3TTS_N_CODEBOOKS);
    for (size_t i = 0; i < codes.size(); ++i) {
        codes[i] = reference_codes[i % reference_codes.size()];
    }

    std::unique_ptr<mtmd_gen_state, decltype(&mtmd_gen_state_free)> state(
        mtmd_gen_state_init(ctx, mtmd_gen_state_params_default()), mtmd_gen_state_free);
    if (!state) {
        return false;
    }
    auto input = mtmd_gen_inp_default(ctx);
    input.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
    input.codes = codes.data();
    input.n_codes = codes.size();
    mtmd_gen_out output{};
    if (mtmd_gen_audio_process(ctx, state.get(), &input, &output) != 0 ||
            output.n_samples != window_frames * samples_per_frame) {
        return false;
    }
    const std::vector<float> unconditioned(output.audio, output.audio + output.n_samples);
    mtmd_gen_state_reset(state.get());
    if (mtmd_gen_state_set_ref(ctx, state.get()) != 0 ||
            mtmd_gen_audio_process(ctx, state.get(), &input, &output) != 0 ||
            output.n_samples != unconditioned.size() ||
            std::equal(unconditioned.begin(), unconditioned.end(), output.audio)) {
        return false;
    }
    const std::vector<float> conditioned(output.audio, output.audio + output.n_samples);

    mtmd_gen_state_reset(state.get());
    size_t offset = 0;
    double squared_error = 0.0;
    double signal_energy = 0.0;
    for (const size_t frames : {4, 20, 48}) {
        input.codes = codes.data() + offset * MTMD_QWEN3TTS_N_CODEBOOKS;
        input.n_codes = frames * MTMD_QWEN3TTS_N_CODEBOOKS;
        if (mtmd_gen_audio_process(ctx, state.get(), &input, &output) != 0 ||
                output.n_samples != frames * samples_per_frame) {
            return false;
        }
        for (size_t i = 0; i < output.n_samples; ++i) {
            const double expected = conditioned[offset * samples_per_frame + i];
            const double error = output.audio[i] - expected;
            squared_error += error * error;
            signal_energy += expected * expected;
        }
        offset += frames;
    }
    const double relative_rmse = std::sqrt(squared_error / signal_energy);
    std::fprintf(stderr, "Qwen3-TTS conditioned streaming relative RMSE: %.6g (limit %.6g)\n",
            relative_rmse, max_relative_rmse);
    return offset == window_frames && relative_rmse < max_relative_rmse;
}

struct preparation_trace {
    int codec_ops = 0;
    int abort_at = 0;
    bool rejected_for_context = false;

    explicit preparation_trace(int abort_at = 0) : abort_at(abort_at) {
        mtmd_helper_log_set([](ggml_log_level, const char * message, void * data) {
            auto & trace = *static_cast<preparation_trace *>(data);
            const std::string_view log(message);
            trace.codec_ops += log.find("tile(s), grid=") != std::string_view::npos;
            trace.rejected_for_context |= log.find("prompt does not fit in the context") != std::string_view::npos;
        }, this);
    }

    ~preparation_trace() { mtmd_helper_log_set(nullptr, nullptr); }

    void clear() {
        codec_ops = 0;
        rejected_for_context = false;
    }
};

static bool test_prompt_preparation(llama_model * model, mtmd_context * codec, const std::vector<float> & pcm) {
    constexpr int sample_rate = 24000;
    constexpr int reference_seconds = 7; // More than one 72-frame decoder warmup chunk.
    std::vector<float> extended(sample_rate * reference_seconds);
    for (size_t i = 0; i < extended.size(); i++) {
        extended[i] = pcm[i % pcm.size()];
    }
    mtmd::bitmap_ptr reference(mtmd_bitmap_init_from_audio(extended.size(), extended.data()));

    auto params = llama_context_default_params();
    params.n_ctx = 256;
    params.n_batch = params.n_ubatch = params.n_ctx;
    params.n_threads = params.n_threads_batch = 4;
    std::unique_ptr<llama_context, decltype(&llama_free)> context(llama_init_from_model(model, params), llama_free);
    if (!context || !reference) {
        return false;
    }
    mtmd_helper::gen_audio gen;
    gen.init(context.get(), codec);
    auto input = mtmd_helper_gen_audio_inp_default();
    input.speaker_ref = reference.get();
    std::string long_text;
    for (int i = 0; i < 100; i++) {
        long_text += " hello";
    }
    input.prompt = input.speaker_ref_text = long_text.c_str();
    input.prompt_len = long_text.size();

    preparation_trace trace;
    if (gen.set_input(&input) == 0 || !trace.rejected_for_context || trace.codec_ops != 0) {
        std::fprintf(stderr, "An over-context ICL prompt reached an encoder or failed for the wrong reason\n");
        return false;
    }

    const std::string short_text = "Hello there.";
    input.prompt = input.speaker_ref_text = short_text.c_str();
    input.prompt_len = short_text.size();
    trace.clear();
    constexpr int first_decoder_chunk = 3; // Speaker encoder, reference tokenizer, then decoder.
    if (gen.set_input(&input) != 0 || trace.codec_ops <= first_decoder_chunk) {
        std::fprintf(stderr, "Expected a reference requiring multiple decoder warmup chunks\n");
        return false;
    }
    trace.clear();
    trace.abort_at = first_decoder_chunk;
    const int32_t status = gen.set_input_with_abort(&input, [](void * data) {
        const auto & trace = *static_cast<const preparation_trace *>(data);
        return trace.codec_ops >= trace.abort_at;
    }, &trace);
    if (status != MTMD_HELPER_GEN_AUDIO_INPUT_CANCELLED || trace.codec_ops != first_decoder_chunk) {
        std::fprintf(stderr, "Cancellation allowed more decoder warmup work\n");
        return false;
    }
    return true;
}

static bool test_reference_budget(mtmd_context * codec) {
    constexpr int sample_rate = 24000;
    constexpr int within_budget_seconds = 30;
    constexpr int over_budget_seconds = 31;
    std::vector<float> silence(sample_rate * over_budget_seconds);
    mtmd::bitmap_ptr within_budget(mtmd_bitmap_init_from_audio(sample_rate * within_budget_seconds, silence.data()));
    mtmd::bitmap_ptr over_budget(mtmd_bitmap_init_from_audio(silence.size(), silence.data()));
    return mtmd_qwen3tts_reference_frames(codec, within_budget.get()) > 0 &&
           mtmd_qwen3tts_reference_frames(codec, over_budget.get()) == 0;
}

int main() {
    const char * model_path = std::getenv("QWEN3_TTS_TEST_MODEL");
    const char * mmproj_path = std::getenv("QWEN3_TTS_TEST_ICL_MMPROJ");
    const char * reference_path = std::getenv("QWEN3_TTS_TEST_REFERENCE_PCM");
    const char * codes_path = std::getenv("QWEN3_TTS_TEST_REFERENCE_CODES");
    if (!model_path || !mmproj_path || !reference_path || !codes_path) {
        std::fprintf(stderr, "Qwen3-TTS reference test needs a model, ICL projector, F32 PCM and I32 reference codes\n");
        return 77;
    }

    const auto pcm = read_fixture<float>(reference_path);
    const auto expected = read_fixture<int32_t>(codes_path);
    if (pcm.empty() || expected.empty()) {
        std::fprintf(stderr, "invalid reference PCM or code fixture\n");
        return 1;
    }

    llama_backend_init();
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, model_params), llama_model_free);
    if (!model) {
        return 1;
    }

    auto params = mtmd_context_params_default();
    params.use_gpu = std::getenv("QWEN3_TTS_TEST_GPU") != nullptr;
    params.n_threads = 4;
    mtmd::context_ptr context(mtmd_init_from_file(mmproj_path, model.get(), params));
    if (!context || !mtmd_gen_audio_supports_reference_transcript(context.get())) {
        std::fprintf(stderr, "expected a Qwen3-TTS projector with a reference audio tokenizer\n");
        return 1;
    }

    mtmd::bitmap_ptr audio(mtmd_bitmap_init_from_audio(pcm.size(), pcm.data()));
    const size_t frames = mtmd_qwen3tts_reference_frames(context.get(), audio.get());
    if (frames == 0 || frames * MTMD_QWEN3TTS_N_CODEBOOKS != expected.size()) {
        std::fprintf(stderr, "unexpected number of encoded reference frames: %zu\n", frames);
        return 1;
    }

    mtmd_bitmap_set_transcript(audio.get(), "Reference transcript.");
    const std::string marker = mtmd_get_marker(context.get());
    const mtmd_input_text input{marker.c_str(), marker.size(), false, true};
    std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    const auto * bitmap = audio.get();
    if (mtmd_tokenize(context.get(), chunks.get(), &input, &bitmap, 1) != 0) {
        return 1;
    }
    const mtmd_input_chunk * reference = nullptr;
    for (size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); i++) {
        const auto * chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            reference = chunk;
            break;
        }
    }
    std::vector<int32_t> codes;
    std::vector<float> embeddings;
    if (!reference || mtmd_input_chunk_get_n_tokens(reference) != frames + 1 ||
            !mtmd_qwen3tts_encode_reference(context.get(), reference, embeddings, codes) ||
            codes.size() != expected.size() || embeddings.size() != (frames + 1) * llama_model_n_embd_inp(model.get()) ||
            !std::all_of(embeddings.begin(), embeddings.end(), [](float x) { return std::isfinite(x); })) {
        std::fprintf(stderr, "Qwen3-TTS reference encoding failed\n");
        return 1;
    }
    if (mtmd_encode_chunk(context.get(), reference) != 0 ||
            !std::equal(embeddings.begin(), embeddings.end(), mtmd_get_output_embd(context.get()))) {
        std::fprintf(stderr, "The public reference encoding path produced different embeddings\n");
        return 1;
    }

    if (!test_decode_with_reference(context.get(), codes)) {
        std::fprintf(stderr, "The decoder did not apply the reference without emitting its PCM\n");
        return 1;
    }

    size_t matches = 0;
    for (size_t i = 0; i < codes.size(); i++) {
        matches += codes[i] == expected[i];
    }
    const double agreement = double(matches) / codes.size();
    constexpr double minimum_agreement = 0.97;
    std::fprintf(stderr, "Qwen3-TTS reference tokenizer code agreement: %.2f%% (%zu/%zu)\n",
                 100.0 * agreement, matches, codes.size());
    if (!test_concurrent_decode(context.get(), reference, codes) ||
            !rejects_invalid_codebook_type(mmproj_path, model.get(), params)) {
        std::fprintf(stderr, "Qwen3-TTS reference concurrency or codebook validation failed\n");
        return 1;
    }
    if (!test_reference_budget(context.get())) {
        std::fprintf(stderr, "Qwen3-TTS reference tokenizer did not enforce its attention budget\n");
        return 1;
    }
    return agreement >= minimum_agreement && test_prompt_preparation(model.get(), context.get(), pcm) ? 0 : 1;
}
