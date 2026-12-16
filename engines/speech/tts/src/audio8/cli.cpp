#include "audio8/cli.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

namespace tts_cpp::audio8::cli {

namespace {

// Flags that stand alone; everything else in apply_flag consumes the next
// argument.
bool apply_switch(options & opts, const std::string & flag) {
    if (flag == "--greedy") opts.greedy = true;
    else if (flag == "--stream") opts.stream = true;
    else if (flag == "--verbose") opts.verbose = true;
    else if (flag == "--coreml-require") opts.coreml_require = true;
    else if (flag == "--coreml-ignore-prebuilt") opts.coreml_ignore_prebuilt = true;
    else return false;
    return true;
}

bool one_of(const char * value, std::initializer_list<const char *> accepted) {
    for (const char * candidate : accepted) {
        if (std::strcmp(value, candidate) == 0) return true;
    }
    return false;
}

bool apply_flag(options & opts, const std::string & flag, const char * value) {
    if (flag == "--coreml-units") {
        if (!one_of(value, {"all", "cpu_and_ane", "cpu_and_gpu", "cpu_only"})) return false;
        opts.coreml_units = value;
        return true;
    }
    if (flag == "--coreml-wait") {
        if (!one_of(value, {"none", "construct", "call"})) return false;
        opts.coreml_wait = value;
        return true;
    }
    if (flag == "--coreml-prewarm") {
        if (!one_of(value, {"none", "minimal", "predicted", "all"})) return false;
        opts.coreml_prewarm = value;
        return true;
    }
    if (flag == "--lm") opts.lm = value;
    else if (flag == "--codec-decoder") opts.codec_decoder = value;
    else if (flag == "--codec-encoder") opts.codec_encoder = value;
    else if (flag == "--ref-audio") opts.ref_audio = value;
    else if (flag == "--ref-text") opts.ref_text = value;
    else if (flag == "--text") opts.text = value;
    else if (flag == "--out") opts.out = value;
    else if (flag == "--dump-codes") opts.codes_out = value;
    else if (flag == "--backends-dir") opts.backends_dir = value;
    else if (flag == "--backend") opts.backend = value;
    else if (flag == "--coreml-cache-dir") opts.coreml_cache_dir = value;
    else if (flag == "--coreml-status-json") opts.coreml_status_json = value;
    else if (flag == "--seed") opts.seed = std::atoi(value);
    else if (flag == "--threads" || flag == "-t") opts.threads = std::atoi(value);
    else if (flag == "--n-gpu-layers" || flag == "-ngl") opts.n_gpu_layers = std::atoi(value);
    else if (flag == "--max-frames") opts.max_frames = std::atoi(value);
    else if (flag == "--top-k") opts.top_k = std::atoi(value);
    else if (flag == "--output-sample-rate") opts.output_sample_rate = std::atoi(value);
    else if (flag == "--temperature") opts.temperature = static_cast<float>(std::atof(value));
    else if (flag == "--top-p") opts.top_p = static_cast<float>(std::atof(value));
    else return false;
    return true;
}

void write_frame(std::FILE * file, const int * frame, int books) {
    for (int book = 0; book < books; ++book) {
        std::fprintf(file, book == 0 ? "%d" : ",%d", frame[book]);
    }
    std::fputc('\n', file);
}

}  // namespace

void print_usage(const char * program) {
    std::fprintf(stderr,
                 "usage: %s --lm LM.gguf --codec-decoder DEC.gguf [--text ...] "
                 "[--out out.wav]\n"
                 "          [--codec-encoder ENC.gguf --ref-audio ref.wav --ref-text "
                 "\"...\"]\n"
                 "          [--seed N] [--greedy] [--temperature F] [--top-k N] "
                 "[--top-p F]\n"
                 "          [--max-frames N] [--threads N] [--output-sample-rate N]\n"
                 "          [--n-gpu-layers N] [--dump-codes codes.txt]\n"
                 "          [--backend NAME] [--backends-dir DIR] [--verbose] [--stream]\n"
                 "          [--coreml-cache-dir DIR] [--coreml-units UNITS] [--coreml-wait W]\n"
                 "          [--coreml-prewarm P] [--coreml-require] [--coreml-status-json FILE]\n"
                 "          [--coreml-ignore-prebuilt]\n"
                 "\n"
                 "  --backend NAME   explicit backend: auto (default), cpu,\n"
                 "                   hexagon (Snapdragon HTP0), xdna (AMD XDNA0),\n"
                 "                   or an exact ggml device name. Overrides\n"
                 "                   --n-gpu-layers when non-auto.\n"
                 "  --coreml-cache-dir DIR  where the codec sidecar is generated and warm\n"
                 "                   hints live (default: QVAC_COREML_CACHE_DIR, else\n"
                 "                   ~/Library/Application Support/qvac-speech/coreml).\n"
                 "  --coreml-units all|cpu_and_ane|cpu_and_gpu|cpu_only,\n"
                 "  --coreml-wait none|construct|call, --coreml-prewarm\n"
                 "                   none|minimal|predicted|all, --coreml-require: the\n"
                 "                   codec's Core ML policy (EngineOptions::coreml).\n"
                 "  --coreml-status-json FILE  write the Core ML status (route, state,\n"
                 "                   per-stage timings, bytes on disk) after synthesis.\n"
                 "  --coreml-ignore-prebuilt  development: plan as if no prebuilt\n"
                 "                   sidecar sat next to the decoder, so the run uses\n"
                 "                   the generated route.\n",
                 program);
}

bool parse_args(int argc, const char * const * argv, options & opts) {
    for (int index = 1; index < argc; ++index) {
        const std::string flag = argv[index];
        if (apply_switch(opts, flag)) continue;
        if (index + 1 >= argc) return false;
        if (!apply_flag(opts, flag, argv[++index])) return false;
    }
    if (opts.lm.empty() || opts.codec_decoder.empty()) return false;
    // The status file must never replace an input or another output.
    const std::string & status = opts.coreml_status_json;
    return status.empty() ||
           (status != opts.lm && status != opts.codec_decoder &&
            status != opts.codec_encoder && status != opts.ref_audio &&
            status != opts.out && status != opts.codes_out);
}

bool write_codes(const std::string & path, const std::vector<int> & codes, int frames) {
    if (frames <= 0) return false;
    const int books = static_cast<int>(codes.size()) / frames;
    std::FILE * file = std::fopen(path.c_str(), "w");
    if (!file) return false;
    for (int frame = 0; frame < frames; ++frame) {
        write_frame(file, codes.data() + static_cast<size_t>(frame) * books, books);
    }
    std::fclose(file);
    return true;
}

}  // namespace tts_cpp::audio8::cli
