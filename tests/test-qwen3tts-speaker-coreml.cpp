#include "llama.h"
#include "llama-cpp.h"
#include "mtmd.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

static std::vector<float> encode(mtmd_context * ctx, size_t samples, int dim, bool coreml) {
    std::vector<float> pcm(samples);
    for (size_t i = 0; i < samples; ++i) {
        pcm[i] = 0.25f * std::sin(0.02 * i + std::sin(0.001 * i));
    }
    mtmd::bitmap_ptr audio(mtmd_bitmap_init_from_audio(samples, pcm.data()));
    const auto * bitmap = audio.get();
    const std::string marker = mtmd_get_marker(ctx);
    const mtmd_input_text input{marker.c_str(), marker.size(), false, true};
    mtmd::input_chunks chunks(mtmd_input_chunks_init());
    if (!audio || mtmd_tokenize(ctx, chunks.ptr.get(), &input, &bitmap, 1) != 0) {
        return {};
    }
    for (size_t i = 0; i < chunks.size(); ++i) {
        if (mtmd_input_chunk_get_type(chunks[i]) != MTMD_INPUT_CHUNK_TYPE_AUDIO) {
            continue;
        }
        if (mtmd_input_chunk_get_n_tokens(chunks[i]) != 1 || mtmd_encode_chunk(ctx, chunks[i]) != 0 ||
                mtmd_audio_speaker_used_coreml(ctx) != coreml) {
            return {};
        }
        const float * values = mtmd_get_output_embd(ctx);
        return {values, values + dim};
    }
    return {};
}

static bool run(const char * talker, const char * projector, const char * sidecar) {
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(talker, model_params));
    if (!model) {
        return false;
    }
    const int dim = llama_model_n_embd_inp(model.get());
    auto params = mtmd_context_params_default();
    params.use_gpu = true;
    params.warmup = false;
    params.audio_code_predictor_coreml_model = "";
    params.audio_speaker_coreml_model = "";
    mtmd::context_ptr native(mtmd_init_from_file(projector, model.get(), params));
    params.audio_speaker_coreml_model = sidecar;
    mtmd::context_ptr accelerated(mtmd_init_from_file(projector, model.get(), params));
    if (!native || !accelerated || mtmd_audio_speaker_used_coreml(accelerated.get())) {
        return false;
    }

    if (!encode(native.get(), 4 * 256, dim, false).empty() ||
            !encode(accelerated.get(), 4 * 256, dim, false).empty()) {
        std::fprintf(stderr, "References shorter than five mel frames must be rejected\n");
        return false;
    }

    // Include an out-of-range request between supported requests on the same context.
    for (size_t samples : {5 * 256, 56880, 384000, 720000, 744000, 24000}) {
        const bool supported = samples <= 720000;
        const auto a = encode(native.get(), samples, dim, false);
        const auto b = encode(accelerated.get(), samples, dim, supported);
        if (a.empty() || b.size() != a.size() || (!supported && a != b)) {
            std::fprintf(stderr, "Unexpected speaker route or buffer at %zu samples\n", samples);
            return false;
        }
        double diff = 0, norm = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            const double delta = a[i] - b[i];
            diff += delta * delta;
            norm += double(a[i]) * a[i];
        }
        const double relative_error = std::sqrt(diff / norm);
        if (!(relative_error < 0.005)) {
            std::fprintf(stderr, "Speaker error %.6f at %zu samples\n", relative_error, samples);
            return false;
        }
    }

    accelerated.reset();
    const std::string missing = std::string(sidecar) + "/missing.mlmodelc";
    params.audio_speaker_coreml_model = missing.c_str();
    mtmd::context_ptr fallback(mtmd_init_from_file(projector, model.get(), params));
    const auto expected = encode(native.get(), 24000, dim, false);
    return fallback && !expected.empty() && expected == encode(fallback.get(), 24000, dim, false);
}

int main() {
    const char * model = std::getenv("QWEN3_TTS_TEST_MODEL");
    const char * projector = std::getenv("QWEN3_TTS_TEST_MMPROJ");
    const char * speaker = std::getenv("QWEN3_TTS_TEST_COREML_SPEAKER");
    if (!model || !projector || !speaker) {
        std::fprintf(stderr, "Set QWEN3_TTS_TEST_MODEL, QWEN3_TTS_TEST_MMPROJ and QWEN3_TTS_TEST_COREML_SPEAKER\n");
        return 77;
    }
    llama_backend_init();
    const bool passed = run(model, projector, speaker);
    llama_backend_free();
    return passed ? 0 : 1;
}
