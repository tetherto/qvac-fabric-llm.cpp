#include "llama.h"
#include "mtmd.h"

#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>

static bool expect(bool condition, const char * explanation) {
    if (!condition) {
        std::fprintf(stderr, "%s\n", explanation);
    }
    return condition;
}

static bool check_routing(const char * projector, const char * sidecar) {
    auto params = mtmd_context_params_default();
    params.use_gpu = false;
    params.warmup = false;
    params.skip_audio = true;

    const std::string missing = std::string(sidecar) + "/missing.mlmodelc";
    params.audio_code_predictor_coreml_model = missing.c_str();
    {
        mtmd::context_ptr ctx(mtmd_init_from_file(projector, nullptr, params));
        if (!expect(ctx && mtmd_get_audio_code_predictor_coreml_status(ctx.get()) == MTMD_AUDIO_CODE_PREDICTOR_COREML_FALLBACK,
                    "A missing optional Core ML sidecar must select GGML")) {
            return false;
        }
    }

    params.audio_code_predictor_coreml_required = true;
    {
        mtmd::context_ptr ctx(mtmd_init_from_file(projector, nullptr, params));
        if (!expect(!ctx, "A missing required Core ML sidecar must fail to load")) {
            return false;
        }
    }

    params.audio_code_predictor_coreml_model = sidecar;
    mtmd::context_ptr ctx(mtmd_init_from_file(projector, nullptr, params));
    if (!expect(ctx && mtmd_get_audio_code_predictor_coreml_status(ctx.get()) == MTMD_AUDIO_CODE_PREDICTOR_COREML_READY,
                "A matching Core ML sidecar must load before generation")) {
        return false;
    }

    std::unique_ptr<mtmd_gen_state, decltype(&mtmd_gen_state_free)> state(
        mtmd_gen_state_init(ctx.get(), mtmd_gen_state_params_default()), mtmd_gen_state_free);
    if (!expect(bool(state), "Qwen3-TTS code generation state creation failed")) {
        return false;
    }
    auto input = mtmd_gen_inp_default(ctx.get());
    input.temp = 0.0f;
    mtmd_gen_out output{};
    constexpr size_t codebooks = 16;
    return expect(mtmd_gen_audio_process(ctx.get(), state.get(), &input, &output) == 0 && output.n_codes == codebooks,
                  "Required Core ML prediction must return a complete frame") &&
           expect(mtmd_get_audio_code_predictor_coreml_status(ctx.get()) == MTMD_AUDIO_CODE_PREDICTOR_COREML_ACTIVE,
                  "Successful Core ML prediction must mark the sidecar active");
}

int main() {
    const char * projector = std::getenv("QWEN3_TTS_TEST_MMPROJ");
    const char * sidecar = std::getenv("QWEN3_TTS_TEST_COREML");
    if (!projector || !sidecar) {
        std::fprintf(stderr, "Set QWEN3_TTS_TEST_MMPROJ and QWEN3_TTS_TEST_COREML to test Core ML routing\n");
        return 77;
    }

    llama_backend_init();
    const bool passed = check_routing(projector, sidecar);
    llama_backend_free();
    return passed ? 0 : 1;
}
