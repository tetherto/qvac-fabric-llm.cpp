#include "nmt.hpp"
#include "nmt_loader.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace {

struct translation_case {
    int beam_size;
    const char * input;
    std::string_view expected;
};

// Native outputs from translation-nmtcpp at c12c19622 before addon script conversion.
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

bool check_single_beam_top_k(nmt_context & ctx) {
    nmtResetState(&ctx);
    ctx.setBeamSize(1);
    ctx.setTopK(ctx.model.hparams.n_tgt_vocab);
    ctx.setTopK(1);
    const auto & sample = cases.front();
    const bool success = nmt_full(&ctx, sample.input) == 0 && sample.expected == nmt_get_output(&ctx);
    ctx.setTopK(0);
    if (!success) {
        std::fprintf(stderr, "IndicTrans single-beam top-k output did not match greedy decoding\n");
    }
    return success;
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

bool check_source_chunks(nmt_context & ctx) {
    const int chunk_size = ctx.model.hparams.n_encoder_ctx;
    const std::string_view text = " The children are playing in the park.";
    const std::array languages = {"eng_Latn hin_Deva", "eng_Latn tam_Taml"};
    std::array<std::string, languages.size()> expected_tails;
    ctx.setBeamSize(1);
    ctx.setMaxLength(24);

    for (size_t lang = 0; lang < languages.size(); ++lang) {
        std::string sentence = languages[lang];
        sentence += text;
        nmtResetState(&ctx);
        if (nmt_full(&ctx, sentence.c_str()) != 0) {
            return false;
        }
        expected_tails[lang] = nmt_get_output(&ctx);

        std::string input = languages[lang];
        for (int i = 0; i < chunk_size - 2; ++i) {
            input += " world";
        }
        input += text;
        const int sentence_tokens = nmtTokenCount(&ctx, sentence.c_str());
        if (nmtTokenCount(&ctx, input.c_str()) != chunk_size + sentence_tokens - 2) {
            std::fprintf(stderr, "IndicTrans source fixture must place the sentence in the second chunk\n");
            return false;
        }

        nmtResetState(&ctx);
        nmtResetRuntimeStats(&ctx);
        if (nmt_full(&ctx, input.c_str()) != 0 || ctx.state->n_encode != 2 ||
                ctx.state->text_tokens_begin != static_cast<size_t>(chunk_size) ||
                ctx.state->tokens_to_process != sentence_tokens || expected_tails[lang].empty() ||
                !std::string_view(nmt_get_output(&ctx)).ends_with(expected_tails[lang])) {
            std::fprintf(stderr, "IndicTrans second chunk did not translate in the requested language for %s\n", languages[lang]);
            return false;
        }
    }
    if (expected_tails[0] == expected_tails[1]) {
        std::fprintf(stderr, "IndicTrans returned the same output for both target languages\n");
        return false;
    }
    return true;
}

bool check_decoder_graph_failure(nmt_context & ctx) {
    nmtResetState(&ctx);
    nmtResetRuntimeStats(&ctx);
    ctx.setBeamSize(4);
    const auto backend = ctx.state->backends.front();
    const auto registry = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend));
    const auto set_abort = reinterpret_cast<ggml_backend_set_abort_callback_t>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_set_abort_callback"));
    if (!set_abort) {
        std::fprintf(stderr, "IndicTrans CPU backend has no graph abort callback\n");
        return false;
    }

    set_abort(backend, [](void * data) { return static_cast<const nmt_state *>(data)->n_encode != 0; }, ctx.state);
    const auto & sample = cases[1];
    const int status = nmt_full(&ctx, sample.input);
    set_abort(backend, nullptr, nullptr);
    if (status == 0 || ctx.state->n_encode != 1 || !std::string_view(nmt_get_output(&ctx)).empty()) {
        std::fprintf(stderr, "IndicTrans did not propagate a decoder graph failure\n");
        return false;
    }
    if (nmt_full(&ctx, sample.input) != 0 || sample.expected != nmt_get_output(&ctx)) {
        std::fprintf(stderr, "IndicTrans did not recover after the decoder graph failure\n");
        return false;
    }
    return true;
}

bool check_filtered_beams(nmt_context & ctx) {
    nmtResetState(&ctx);
    ctx.setBeamSize(4);
    ctx.setMaxLength(25);
    ctx.setTopK(0);
    ctx.setNoRepeatNgramSize(0);
    if (nmt_full(&ctx, "eng_Latn hin_Deva The children are playing in the park.") != 0) {
        return false;
    }
    const auto previous_tokens = ctx.state->decoder_inputs;
    const std::string previous_output = nmt_get_output(&ctx);

    ctx.setTopK(1);
    ctx.setNoRepeatNgramSize(1);
    if (nmt_full(&ctx, "eng_Latn hin_Deva Please come in.") != 0 ||
            ctx.state->decoder_inputs == previous_tokens || previous_output == nmt_get_output(&ctx)) {
        std::fprintf(stderr, "IndicTrans did not keep the current beam when filtering exhausted its candidates\n");
        return false;
    }
    return true;
}

struct interrupted_loader {
    std::ifstream input;
    size_t bytes_remaining;
    bool throw_on_read;
    bool throw_on_close;
    bool interrupted = false;
    int close_count = 0;
};

struct interrupted_read : std::runtime_error {
    interrupted_read() : std::runtime_error("simulated checkpoint read interruption") {}
};

struct failed_close : std::runtime_error {
    failed_close() : std::runtime_error("simulated checkpoint close error") {}
};

size_t read_interrupted(void * user_data, void * output, size_t size) {
    auto & reader = *static_cast<interrupted_loader *>(user_data);
    const size_t count = std::min(size, reader.bytes_remaining);
    reader.interrupted = count < size;
    if (reader.interrupted && reader.throw_on_read) {
        throw interrupted_read();
    }
    reader.input.read(static_cast<char *>(output), static_cast<std::streamsize>(count));
    const auto read = static_cast<size_t>(reader.input.gcount());
    reader.bytes_remaining -= read;
    return read;
}

bool check_interrupted_load(const char * path, const nmt_context_params & params, bool throw_on_read, bool throw_on_close) {
    const std::string_view model_path(path);
    const std::filesystem::path input_path(std::u8string(model_path.begin(), model_path.end()));
    std::ifstream input(input_path, std::ios::binary | std::ios::ate);
    const auto size = input.tellg();
    if (size <= 1 || !input.seekg(0)) {
        std::fprintf(stderr, "Could not read the IndicTrans checkpoint fixture\n");
        return false;
    }

    interrupted_loader reader{std::move(input), static_cast<size_t>(size) - 1, throw_on_read, throw_on_close};
    nmt_model_loader loader{
        &reader,
        read_interrupted,
        [](void * user_data) {
            const auto & state = *static_cast<interrupted_loader *>(user_data);
            return state.interrupted || state.input.eof();
        },
        [](void * user_data) {
            auto & state = *static_cast<interrupted_loader *>(user_data);
            state.input.close();
            ++state.close_count;
            if (state.throw_on_close) {
                throw failed_close();
            }
        },
    };

    bool rejected = false;
    try {
        const std::unique_ptr<nmt_context, decltype(&nmt_free)> ctx(nmtInitWithParamsNoState(&loader, params), nmt_free);
        rejected = !throw_on_read && !throw_on_close && !ctx;
    } catch (const interrupted_read &) {
        rejected = throw_on_read;
    } catch (const failed_close &) {
        rejected = !throw_on_read && throw_on_close;
    }
    if (!reader.interrupted || !rejected || reader.close_count != 1) {
        std::fprintf(stderr, "IndicTrans did not reject an interrupted model load and close its reader\n");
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
    if (!check_interrupted_load(argv[1], params, false, false) ||
            !check_interrupted_load(argv[1], params, false, true) || !check_interrupted_load(argv[1], params, true, true)) {
        ggml_log_set(nullptr, nullptr);
        return 1;
    }
    const std::unique_ptr<nmt_context, decltype(&nmt_free)> ctx(nmtInitFromFileWithParams(argv[1], params), nmt_free);
    if (!ctx) {
        std::fprintf(stderr, "Could not load IndicTrans model %s\n", argv[1]);
        ggml_log_set(nullptr, nullptr);
        return 1;
    }

    const bool success = check_cpu_context(*ctx, capture) && check_translations(*ctx) &&
            check_single_beam_top_k(*ctx) && check_log_capture(capture) && rejects_empty_tokenization(*ctx) &&
            check_source_chunks(*ctx) && check_decoder_graph_failure(*ctx) && check_filtered_beams(*ctx);
    ggml_log_set(nullptr, nullptr);
    return success ? 0 : 1;
}
