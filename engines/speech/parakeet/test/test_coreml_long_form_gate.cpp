// Long-form token gate for a Core ML encoder: on an input of a minute or
// more, the transcript with the Core ML encoder ready must equal the ggml
// one token for token.
//
// A fixed-capacity Core ML encoder serves only inputs that fit its capacity;
// a longer input runs on the ggml plan (one pass), because short fixed
// windows make TDT drop whole sentences. This gate proves that rule for the
// engine's planned encoder (an adjacent bundle or a generated one): the same
// engine serves a short input on Core ML (so the encoder is really active)
// and the long input with the ggml transcript.
//
// The long input must run on ggml alone: a regression that tiled it into
// Core ML windows could give the same tokens, so the gate also checks that
// no encoder dispatch of the long input ran on Core ML.
//
// Each transcription runs in its own child process, so every Engine is the
// only one in its process. Child A loads with Core ML and waits for every
// sidecar at construction; child B loads with PARAKEET_COREML_DISABLE set.
// The children re-execute this binary (spawn_child.h) rather than continue
// after fork(), which cannot compile Metal pipelines. Fails (never skips) when
// no Core ML encoder is planned or the planned one is not active: a gate that
// cannot run must not pass.
//
// usage: test-parakeet-coreml-long-form-gate <model.gguf> <short.wav> <long.wav> [min_long_seconds]
//        (internal: --child coreml|ggml <model.gguf> <short.wav> <long.wav>, payload on fd 3)

#include "coreml_test_options.h"
#include "parakeet/engine.h"
#include "spawn_child.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <sstream>
#include <vector>

#ifndef _WIN32
namespace {

struct ChildResult {
    bool ok = false;
    bool coreml_active = false;
    bool coreml_planned = false;
    bool short_used_coreml = false;
    bool long_used_coreml = false;
    std::string long_backend;
    double long_seconds = 0.0;
    std::string long_tokens;
    std::string long_text;
};

std::string join_tokens(const std::vector<int32_t> & tokens) {
    std::ostringstream out;
    for (size_t i = 0; i < tokens.size(); ++i) out << (i ? "," : "") << tokens[i];
    return out.str();
}

size_t count_tokens(const std::string & joined) {
    if (joined.empty()) return 0;
    size_t n = 1;
    for (char c : joined) n += c == ',';
    return n;
}

// Payload lines: key=value, one per line; `text` last (it may hold anything but a newline).
std::string field(const std::string & raw, const std::string & key) {
    const std::string prefix = key + "=";
    size_t at = raw.rfind("\n" + prefix);
    if (at == std::string::npos) {
        if (raw.compare(0, prefix.size(), prefix) != 0) return std::string();
        at = 0;
    } else {
        at += 1;
    }
    const size_t nl = raw.find('\n', at);
    return raw.substr(at + prefix.size(), nl == std::string::npos ? std::string::npos : nl - at - prefix.size());
}

// The child: transcribes both inputs with one Engine and returns the payload.
std::string run_engine(const std::string & gguf, const std::string & short_wav, const std::string & long_wav,
                       bool disable) {
    if (disable) setenv("PARAKEET_COREML_DISABLE", "1", 1);
    parakeet::EngineOptions opts;
    opts.model_gguf_path = gguf;
    opts.n_gpu_layers = 999;
    if (!disable) opts.coreml = coreml_ready_options();
    parakeet::Engine engine(opts);
    const parakeet::EngineResult short_result = engine.transcribe(short_wav);
    const parakeet::EngineResult long_result = engine.transcribe(long_wav);
    std::string text = long_result.text;
    for (char & c : text) {
        if (c == '\n') c = ' ';
    }
    std::ostringstream body;
    body << "ok=1\n"
         << "coreml_active=" << (engine.encoder_on_coreml() ? 1 : 0) << "\n"
         << "coreml_planned=" << (coreml_sidecar_planned(engine.coreml_status_json()) ? 1 : 0) << "\n"
         << "short_used_coreml=" << (short_result.encoder_used_coreml ? 1 : 0) << "\n"
         << "long_used_coreml=" << (long_result.encoder_used_coreml ? 1 : 0) << "\n"
         << "long_backend=" << long_result.encoder_backend << "\n"
         << "long_seconds="
         << (long_result.sample_rate > 0 ? static_cast<double>(long_result.audio_samples) / long_result.sample_rate
                                         : 0.0)
         << "\n"
         << "long_tokens=" << join_tokens(long_result.token_ids) << "\n"
         << "text=" << text << "\n";
    return body.str();
}

// Runs this binary as `--child <mode> <gguf> <short.wav> <long.wav>` and reads its payload.
ChildResult run_child(const char * self, const std::string & gguf, const std::string & short_wav,
                      const std::string & long_wav, bool disable) {
    ChildResult r;
    const char * mode = disable ? "ggml" : "coreml";
    const parakeet_test::ChildRun run =
        parakeet_test::run_child_process({self, "--child", mode, gguf, short_wav, long_wav});
    const std::string & raw = run.payload;
    if (field(raw, "ok") != "1" || !run.exited_cleanly()) {
        const std::string error = field(raw, "error");
        std::fprintf(stderr, "[long-form-gate] child (%s) %s%s%s\n", mode, run.how().c_str(),
                     error.empty() ? "" : ": ", error.c_str());
        return r;
    }
    r.ok = true;
    r.coreml_active = field(raw, "coreml_active") == "1";
    r.coreml_planned = field(raw, "coreml_planned") == "1";
    r.short_used_coreml = field(raw, "short_used_coreml") == "1";
    r.long_used_coreml = field(raw, "long_used_coreml") == "1";
    r.long_backend = field(raw, "long_backend");
    r.long_seconds = std::atof(field(raw, "long_seconds").c_str());
    r.long_tokens = field(raw, "long_tokens");
    r.long_text = field(raw, "text");
    return r;
}

}  // namespace
#endif

int main(int argc, char ** argv) {
#ifdef _WIN32
    (void) argc;
    (void) argv;
    std::fprintf(stderr, "[long-form-gate] needs posix_spawn(); not supported on Windows\n");
    return 1;
#else
    if (argc == 6 && std::string(argv[1]) == "--child") {
        std::string payload;
        try {
            payload = run_engine(argv[3], argv[4], argv[5], std::string(argv[2]) == "ggml");
        } catch (const std::exception & e) {
            payload = std::string("ok=0\nerror=") + e.what() + "\n";
        }
        parakeet_test::write_payload(payload);
        return 0;
    }
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s <model.gguf> <short.wav> <long.wav> [min_long_seconds]\n", argv[0]);
        return 2;
    }
    const std::string gguf = argv[1], short_wav = argv[2], long_wav = argv[3];
    const double min_seconds = argc > 4 ? std::atof(argv[4]) : 60.0;

    const ChildResult coreml = run_child(argv[0], gguf, short_wav, long_wav, /*disable=*/false);
    const ChildResult ggml = run_child(argv[0], gguf, short_wav, long_wav, /*disable=*/true);
    if (!coreml.ok || !ggml.ok) return 1;
    int failures = 0;
    auto check = [&](bool ok, const char * what) {
        std::fprintf(stderr, "[long-form-gate] %s %s\n", ok ? "ok" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    check(coreml.coreml_planned, "a Core ML encoder is planned for this GGUF");
    check(coreml.coreml_active, "the planned Core ML encoder is active after waiting at construction");
    check(coreml.short_used_coreml, "the short input ran on the Core ML encoder");
    check(!ggml.coreml_active && !ggml.short_used_coreml, "PARAKEET_COREML_DISABLE keeps ggml");
    check(coreml.long_seconds >= min_seconds, "the long input is long enough for the gate");
    check(!coreml.long_used_coreml && coreml.long_backend == "ggml",
          "the long input (over the encoder's capacity) ran on the ggml encoder alone");
    const size_t got = count_tokens(coreml.long_tokens), want = count_tokens(ggml.long_tokens);
    std::fprintf(stderr, "[long-form-gate] long input %.1f s: Core ML engine %zu tokens (encoder %s), ggml %zu tokens\n",
                 coreml.long_seconds, got, coreml.long_backend.c_str(), want);
    check(want > 0, "the ggml transcript of the long input is not empty");
    check(coreml.long_tokens == ggml.long_tokens, "the long input's tokens equal ggml's");
    if (coreml.long_tokens != ggml.long_tokens) {
        std::fprintf(stderr, "[long-form-gate] coreml: %s\n[long-form-gate] ggml:   %s\n", coreml.long_text.c_str(),
                     ggml.long_text.c_str());
    }
    std::fprintf(stderr, "[long-form-gate] %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
#endif
}
