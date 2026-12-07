#include "nmt.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <memory>
#include <string_view>

namespace {

struct translation_case {
    int beam_size;
    const char * input;
    std::string_view expected;
};

// Native outputs from translation-nmtcpp at aec5b666e before addon script conversion.
// Checkpoint SHA-256: d091bf149cc393689bc0cc50d2c3e38ea4fa11db327c8d26ac3316aa383c9a99.
constexpr std::array cases = {
    translation_case{1, "eng_Latn hin_Deva Hello, how are you today?", "हैलो , आज आप कैसे हैं ?"},
    translation_case{4, "eng_Latn hin_Deva Hello, how are you today?", "हैलो , आज आप कैसे हैं ?"},
    translation_case{4, "eng_Latn ben_Beng Please bring me a glass of water.", "दय़ा करे आमार जन्य एक ग्लास जल निय़े आसुन ।"},
    translation_case{4, "eng_Latn tam_Taml The children are playing in the park.", "कुऴन्तैकळ् पूङ्काविल् विळैयाटुकिऱार्कळ् ."},
    translation_case{4, "eng_Latn hin_Deva The train leaves at five in the morning.", "ट्रेन सुबह पाँच बजे निकलती है ।"},
};

struct log_capture {
    std::atomic<bool> saw_token_count{false};
    std::atomic<bool> saw_request_content{false};
};

void capture_log(ggml_log_level level, const char * text, void * user_data) {
    auto & capture = *static_cast<log_capture *>(user_data);
    const std::string_view message = text;
    if (message.find("[TOKENIZE] Token count:") != std::string_view::npos) {
        capture.saw_token_count = true;
    }
    if (message.find("[ENCODE] First encoder tokens:") != std::string_view::npos ||
            std::ranges::any_of(cases, [&](const translation_case & sample) {
                return message.find(sample.input) != std::string_view::npos;
            })) {
        capture.saw_request_content = true;
    }
    if (level == GGML_LOG_LEVEL_ERROR) {
        std::fputs(text, stderr);
    }
}

bool check_cpu_context(const nmt_context & ctx, const log_capture & capture) {
    ggml_log_callback callback;
    void * user_data;
    ggml_log_get(&callback, &user_data);
    if (callback != capture_log || user_data != &capture) {
        std::fprintf(stderr, "IndicTrans replaced the host log callback\n");
        return false;
    }
    if (ctx.state == nullptr || ctx.state->backends.size() != 1 ||
            ggml_backend_dev_type(ggml_backend_get_device(ctx.state->backends.front())) != GGML_BACKEND_DEVICE_TYPE_CPU) {
        std::fprintf(stderr, "IndicTrans did not select the CPU backend\n");
        return false;
    }
    return true;
}

bool check_translations(nmt_context & ctx) {
    for (const translation_case & sample : cases) {
        nmtResetState(&ctx);
        ctx.setBeamSize(sample.beam_size);
        if (nmt_full(&ctx, sample.input) != 0) {
            std::fprintf(stderr, "IndicTrans failed for beam %d and input %s\n", sample.beam_size, sample.input);
            return false;
        }
        const char * output = nmt_get_output(&ctx);
        if (sample.expected != output) {
            std::fprintf(stderr, "IndicTrans mismatch for beam %d and input %s\nexpected: %s\nactual: %s\n",
                    sample.beam_size, sample.input, sample.expected.data(), output);
            return false;
        }
    }
    return true;
}

bool check_log_capture(const log_capture & capture) {
    if (!capture.saw_token_count || capture.saw_request_content) {
        std::fprintf(stderr, "IndicTrans logs must include token counts without request content\n");
        return false;
    }
    return true;
}

bool rejects_empty_tokenization(nmt_context & ctx) {
    nmtResetState(&ctx);
    if (nmt_full(&ctx, "") == 0 || nmt_full(&ctx, "eng_Latn") == 0) {
        std::fprintf(stderr, "IndicTrans accepted input with no tokens\n");
        return false;
    }
    return true;
}

}

int main(int argc, char ** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "Usage: %s <ggml-indictrans2-en-indic-dist-200M-q4_0.bin>\n", argv[0]);
        return 2;
    }
    log_capture capture;
    ggml_log_set(capture_log, &capture);
    ggml_backend_load_all();

    auto params = nmt_context_default_params();
    params.use_gpu = false;
    const std::unique_ptr<nmt_context, decltype(&nmt_free)> ctx(nmtInitFromFileWithParams(argv[1], params), nmt_free);
    if (!ctx) {
        std::fprintf(stderr, "Could not load IndicTrans model %s\n", argv[1]);
        ggml_log_set(nullptr, nullptr);
        return 1;
    }

    const bool success = check_cpu_context(*ctx, capture) && check_translations(*ctx) &&
            check_log_capture(capture) && rejects_empty_tokenization(*ctx);
    ggml_log_set(nullptr, nullptr);
    return success ? 0 : 1;
}
