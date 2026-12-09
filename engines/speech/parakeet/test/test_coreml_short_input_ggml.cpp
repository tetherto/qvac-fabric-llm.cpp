// A generated encoder without a valid-frame mask never changes the
// transcript of a short input.
//
// The CTC and Unified RNN-T 0.6B encoders generated from the GGUF alone take
// no mel_valid_mask: they zero-pad an input to their 15 s capacity, and on
// some inputs that changes the transcript or empties it. In automatic mode
// an input that leaves the capacity under-filled therefore runs on ggml. This
// gate transcribes one span of a recording (seconds <start> to
// <start> + <seconds>) in two child processes: one with the generated encoder
// ready (waited for at construction), one with Core ML disabled. It checks
// that the encoder was generated and active, that the call ran on ggml, and
// that both children return the same non-empty token stream. The children
// re-execute this binary (spawn_child.h) rather than continue after fork(),
// which cannot compile Metal pipelines.
//
// Skips (exit 0) only when no Core ML encoder is planned; a planned encoder
// that is not active fails.
//
// usage: test-coreml-short-input-ggml <gguf> <wav> <start-seconds> <seconds>
//        (internal: --child coreml|ggml <gguf> <wav> <start-seconds> <seconds>, payload on fd 3)

#include "coreml_test_options.h"
#include "parakeet/engine.h"
#include "spawn_child.h"
#include "test_utils.h"

#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
namespace {

struct ChildResult {
    bool parsed = false;
    bool coreml_available = false;
    bool coreml_planned = false;
    bool coreml_used = false;
    std::string text;
    std::vector<int32_t> tokens;
};

// Seconds [start, start + span) of `wav`; empty with `error` set when the
// file cannot be read or has no such span.
std::vector<float> load_span(const std::string & wav, double start_s, double span_s, int & sample_rate,
                             std::string & error) {
    std::vector<float> source;
    sample_rate = 0;
    if (!parakeet_test::load_wav_pcm16le_mono(wav, source, sample_rate) || sample_rate <= 0) {
        error = "cannot read " + wav;
        return {};
    }
    const size_t begin = static_cast<size_t>(start_s * sample_rate);
    const size_t count = static_cast<size_t>(span_s * sample_rate);
    if (span_s <= 0.0 || count == 0 || begin + count > source.size()) {
        error = wav + " has no " + std::to_string(span_s) + " s span at " + std::to_string(start_s) + " s";
        return {};
    }
    return std::vector<float>(source.begin() + static_cast<std::ptrdiff_t>(begin),
                              source.begin() + static_cast<std::ptrdiff_t>(begin + count));
}

// The child: one Engine transcribes the span; returns the payload.
std::string run_engine(const std::string & gguf, const std::string & wav, double start_s, double span_s,
                       bool disable_coreml) {
    if (disable_coreml) {
        setenv("PARAKEET_COREML_DISABLE", "1", 1);
    } else {
        unsetenv("PARAKEET_COREML_DISABLE");
    }
    int sample_rate = 0;
    std::string error;
    const std::vector<float> samples = load_span(wav, start_s, span_s, sample_rate, error);
    if (samples.empty()) throw std::runtime_error(error);
    parakeet::EngineOptions opts;
    opts.model_gguf_path = gguf;
    opts.n_gpu_layers = 999;
    if (!disable_coreml) opts.coreml = coreml_ready_options();
    parakeet::Engine engine(opts);
    const parakeet::EngineResult result =
        engine.transcribe_samples(samples.data(), static_cast<int>(samples.size()), sample_rate);
    std::string text = result.text;
    for (char & c : text) {
        if (c == '\n') c = ' ';
    }
    std::ostringstream payload;
    payload << "coreml_available=" << (engine.encoder_on_coreml() ? 1 : 0)
            << "\ncoreml_planned=" << (coreml_sidecar_planned(engine.coreml_status_json()) ? 1 : 0)
            << "\ncoreml_used=" << (result.encoder_used_coreml ? 1 : 0) << "\ntokens=";
    for (size_t i = 0; i < result.token_ids.size(); ++i) {
        if (i > 0) payload << ',';
        payload << result.token_ids[i];
    }
    payload << "\ntext=" << text << '\n';
    return payload.str();
}

// Runs this binary as `--child <mode> <gguf> <wav> <start> <seconds>` and
// returns its payload, or an empty string (reported) when the child failed.
std::string run_child(const char * self, const std::string & gguf, const std::string & wav, const char * start,
                      const char * seconds, bool disable_coreml) {
    const char * mode = disable_coreml ? "ggml" : "coreml";
    const parakeet_test::ChildRun run =
        parakeet_test::run_child_process({self, "--child", mode, gguf, wav, start, seconds});
    if (!run.exited_cleanly() || run.payload.rfind("error=", 0) == 0) {
        std::string error = run.payload.rfind("error=", 0) == 0 ? run.payload.substr(6) : std::string();
        while (!error.empty() && error.back() == '\n') error.pop_back();
        std::fprintf(stderr, "[coreml-short-input-ggml] child (%s) %s%s%s\n", mode, run.how().c_str(),
                     error.empty() ? "" : ": ", error.c_str());
        return {};
    }
    return run.payload;
}

bool parse_flag(const std::string & line, const char * key, bool & value) {
    const std::string prefix = std::string(key) + '=';
    if (line.rfind(prefix, 0) != 0) return false;
    value = line.substr(prefix.size()) == "1";
    return true;
}

ChildResult parse_result(const std::string & raw) {
    ChildResult r;
    std::istringstream input(raw);
    std::string line;
    if (!std::getline(input, line) || !parse_flag(line, "coreml_available", r.coreml_available)) return r;
    if (!std::getline(input, line) || !parse_flag(line, "coreml_planned", r.coreml_planned)) return r;
    if (!std::getline(input, line) || !parse_flag(line, "coreml_used", r.coreml_used)) return r;
    if (!std::getline(input, line) || line.rfind("tokens=", 0) != 0) return r;
    std::istringstream tokens(line.substr(7));
    std::string token;
    while (std::getline(tokens, token, ',')) {
        if (!token.empty()) r.tokens.push_back(std::atoi(token.c_str()));
    }
    if (!std::getline(input, line) || line.rfind("text=", 0) != 0) return r;
    r.text = line.substr(5);
    r.parsed = true;
    return r;
}

}  // namespace
#endif

int main(int argc, char ** argv) {
#ifdef _WIN32
    (void) argc;
    (void) argv;
    std::fprintf(stderr, "[coreml-short-input-ggml] SKIP: Core ML is Apple-only.\n");
    return 0;
#else
    if (argc == 7 && std::string(argv[1]) == "--child") {
        std::string payload;
        int rc = 0;
        try {
            payload = run_engine(argv[3], argv[4], std::atof(argv[5]), std::atof(argv[6]),
                                 std::string(argv[2]) == "ggml");
        } catch (const std::exception & e) {
            payload = std::string("error=") + e.what() + "\n";
            rc = 3;
        }
        parakeet_test::write_payload(payload);
        return rc;
    }
    if (argc != 5) {
        std::fprintf(stderr, "usage: %s <gguf> <wav> <start-seconds> <seconds>\n", argv[0]);
        return 2;
    }
    const std::string gguf = argv[1];
    const std::string wav = argv[2];
    const double span_s = std::atof(argv[4]);

    // The children read the span themselves; the parent checks it exists so
    // a bad fixture fails here, before any Engine loads.
    {
        int sample_rate = 0;
        std::string error;
        if (load_span(wav, std::atof(argv[3]), span_s, sample_rate, error).empty()) {
            std::fprintf(stderr, "[coreml-short-input-ggml] FAIL: %s\n", error.c_str());
            return 1;
        }
    }

    const ChildResult coreml =
        parse_result(run_child(argv[0], gguf, wav, argv[3], argv[4], /*disable_coreml=*/false));
    if (!coreml.parsed) {
        std::fprintf(stderr, "[coreml-short-input-ggml] FAIL: the Core ML child failed\n");
        return 1;
    }
    if (!coreml.coreml_available && coreml.coreml_planned) {
        std::fprintf(stderr,
                     "[coreml-short-input-ggml] FAIL: a Core ML encoder is planned but was not active after "
                     "waiting at construction\n");
        return 1;
    }
    if (!coreml.coreml_available) {
        std::fprintf(stderr, "[coreml-short-input-ggml] SKIP: no Core ML encoder is active.\n");
        return 0;
    }
    if (coreml.coreml_used) {
        std::fprintf(stderr,
                     "[coreml-short-input-ggml] FAIL: the %.2f s input ran on the Core ML encoder; an input "
                     "shorter than its capacity must run on ggml\n",
                     span_s);
        return 1;
    }

    const ChildResult ggml = parse_result(run_child(argv[0], gguf, wav, argv[3], argv[4], /*disable_coreml=*/true));
    if (!ggml.parsed || ggml.coreml_available || ggml.coreml_planned || ggml.coreml_used) {
        std::fprintf(stderr, "[coreml-short-input-ggml] FAIL: the forced-ggml reference routing is invalid\n");
        return 1;
    }
    std::printf("[coreml-short-input-ggml] Core ML engine: %s\n[coreml-short-input-ggml] ggml engine:    %s\n",
                coreml.text.c_str(), ggml.text.c_str());
    if (coreml.tokens.empty()) {
        std::fprintf(stderr, "[coreml-short-input-ggml] FAIL: the transcript is empty\n");
        return 1;
    }
    if (coreml.tokens != ggml.tokens) {
        std::fprintf(stderr, "[coreml-short-input-ggml] FAIL: the tokens differ from ggml's (%zu against %zu)\n",
                     coreml.tokens.size(), ggml.tokens.size());
        return 1;
    }
    std::printf("[coreml-short-input-ggml] PASS (%zu tokens, equal to ggml's)\n", coreml.tokens.size());
    return 0;
#endif
}
