#include "llama-cpp.h"
#include "mtmd-qwen3tts-stream.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <string>
#include <vector>

static constexpr size_t samples_per_frame = 1920;

static bool check_stream(mtmd_context * ctx, size_t tail, int fail_at) {
    auto params = mtmd_gen_state_params_default();
    mtmd::gen_state_ptr native(mtmd_gen_state_init(ctx, params));
    mtmd::gen_state_ptr state(mtmd_gen_state_init(ctx, params));
    auto predict = mtmd_qwen3tts_get_decoder(ctx);
    if (!native || !state || !predict) {
        return false;
    }

    int calls = 0;
    mtmd_qwen3tts_stream stream(ctx, state.get(), [&](const auto & features, auto & history, auto & pcm, auto & error) {
        if (++calls == fail_at) {
            error = "injected decoder failure";
            return false;
        }
        return predict(features, history, pcm, error);
    });

    std::vector<float> expected, actual;
    size_t offset = 0;
    size_t recovered = 0;
    const std::vector<size_t> sizes = {2, 2, 4, 8, tail};
    for (size_t i = 0; i < sizes.size(); ++i) {
        if (i + 1 < sizes.size() && stream.chunk_frames() != sizes[i]) {
            return false;
        }
        std::vector<int32_t> codes(sizes[i] * MTMD_QWEN3TTS_N_CODEBOOKS);
        std::iota(codes.begin(), codes.end(), (int32_t) offset);
        offset += codes.size();
        auto input = mtmd_gen_inp_default(ctx);
        input.type = MTMD_GEN_PROCESS_TYPE_GEN_WAV;
        input.codes = codes.data();
        input.n_codes = codes.size();
        mtmd_gen_out out{};
        if (mtmd_gen_audio_process(ctx, native.get(), &input, &out) != 0 ||
                out.n_samples != sizes[i] * samples_per_frame) {
            return false;
        }
        if ((int) i + 1 == fail_at) {
            recovered = expected.size();
        }
        expected.insert(expected.end(), out.audio, out.audio + out.n_samples);
        if (!stream.push(codes, actual) || !stream.poll(false, actual) ||
                (i == 0 && actual.size() != expected.size())) {
            return false;
        }
    }
    if (!stream.poll(true, actual) || !stream.poll(true, actual) || actual.size() != expected.size() ||
            mtmd_audio_decoder_used_coreml(ctx) != (fail_at == 0)) {
        return false;
    }
    if (fail_at && (calls != fail_at || !std::equal(expected.begin() + recovered, expected.end(), actual.begin() + recovered))) {
        std::fprintf(stderr, "Recovered PCM differs from native decoder at or after the failed chunk\n");
        return false;
    }

    double energy = 0.0, error = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double delta = (double) actual[i] - expected[i];
        energy += (double) expected[i] * expected[i];
        error += delta * delta;
    }
    const double relative_rmse = std::sqrt(error / energy);
    std::fprintf(stderr, "tail=%zu failure=%d relative RMSE=%.6g\n", tail, fail_at, relative_rmse);
    return relative_rmse < 0.05;
}

static bool abandon_pending_packet(mtmd_context * ctx) {
    mtmd::gen_state_ptr state(mtmd_gen_state_init(ctx, mtmd_gen_state_params_default()));
    auto predict = mtmd_qwen3tts_get_decoder(ctx);
    if (!state || !predict) {
        return false;
    }
    std::vector<int32_t> codes(2 * MTMD_QWEN3TTS_N_CODEBOOKS, 1);
    std::vector<float> pcm;
    size_t predictions = 0;
    {
        mtmd_qwen3tts_stream stream(ctx, state.get(), [&](const auto & features, auto & history, auto & out, auto & error) {
            const bool ok = predict(features, history, out, error);
            predictions += ok;
            return ok;
        });
        if (!stream.push(codes, pcm) || !stream.push(codes, pcm)) {
            return false;
        }
        // Cancel before polling the second packet. Destruction joins the worker
        // without publishing its PCM to the caller.
    }
    return predictions == 2 && pcm.size() == 2 * samples_per_frame;
}

static bool run(const char * talker, const char * projector, const char * sidecar) {
    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(talker, model_params));
    if (!model) {
        return false;
    }
    auto params = mtmd_context_params_default();
    params.warmup = false;
    params.use_gpu = true;
    params.audio_code_predictor_coreml_model = "";
    params.audio_speaker_coreml_model = "";
    params.audio_decoder_coreml_model = sidecar;
    mtmd::context_ptr ctx(mtmd_init_from_file(projector, model.get(), params));
    if (!ctx || !mtmd_audio_decoder_wait_for_coreml(ctx.get()) || mtmd_audio_decoder_used_coreml(ctx.get())) {
        return false;
    }
    for (size_t tail = 1; tail <= 8; ++tail) {
        if (!check_stream(ctx.get(), tail, 0)) {
            return false;
        }
    }
    // The third prediction runs on the worker. The final prediction is drained by flush.
    if (!check_stream(ctx.get(), 7, 3) || !check_stream(ctx.get(), 1, 5) ||
            !abandon_pending_packet(ctx.get()) || !check_stream(ctx.get(), 3, 0)) {
        return false;
    }
    ctx.reset();
    const std::string missing = std::string(sidecar) + "/missing.mlmodelc";
    params.audio_decoder_coreml_model = missing.c_str();
    mtmd::context_ptr fallback(mtmd_init_from_file(projector, model.get(), params));
    return fallback && !mtmd_audio_decoder_wait_for_coreml(fallback.get()) && !mtmd_qwen3tts_get_decoder(fallback.get());
}

int main() {
    const char * model = std::getenv("QWEN3_TTS_TEST_MODEL");
    const char * projector = std::getenv("QWEN3_TTS_TEST_MMPROJ");
    const char * decoder = std::getenv("QWEN3_TTS_TEST_COREML_DECODER");
    if (!model || !projector || !decoder) {
        std::fprintf(stderr, "Set QWEN3_TTS_TEST_MODEL, QWEN3_TTS_TEST_MMPROJ and QWEN3_TTS_TEST_COREML_DECODER\n");
        return 77;
    }
    llama_backend_init();
    const bool passed = run(model, projector, decoder);
    llama_backend_free();
    return passed ? 0 : 1;
}
