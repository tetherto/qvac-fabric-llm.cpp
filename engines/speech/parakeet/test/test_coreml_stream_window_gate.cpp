// Stream-window gate for a Core ML encoder whose capacity is the live
// stream window (EOU at its default window: 10 s left context, 1 s chunk,
// 2 s lookahead). A batch call never fills that exact shape, so the gate
// runs a StreamSession at the default options over an input of a minute or
// more and checks that:
//   - a Core ML encoder is planned and active once construction returns;
//   - every full window (its segment starts after the left context has
//     filled, and it is not the final flush) ran on the Core ML encoder;
//   - the tokens equal a ggml session's, and the end-of-utterance
//     boundaries are within one of its count. A boundary is a thresholded
//     decision that sits on the edge on some clips: on the 160 s sample,
//     ggml alone gives 4 boundaries from the q8_0 GGUF and 5 from the f16
//     one, with the same tokens.
//
// Each session runs in its own child process, so every Engine is the only one
// in its process. Child A loads with Core ML and waits for every sidecar at
// construction; child B loads with PARAKEET_COREML_DISABLE set. The children
// re-execute this binary rather than continue after fork(): the stream
// decoder compiles Metal pipelines at stream_start, and a forked child that
// was not exec'd fails to reach MTLCompilerService (seen on macOS 27.2.1). Fails (never skips) when no Core ML
// encoder is planned or the planned one is not active.
//
// usage: test-parakeet-coreml-stream-window-gate <model.gguf> <long.wav> [min_seconds]
//        (internal: --child coreml|ggml <model.gguf> <long.wav>, payload on stdout)

#include "coreml_test_options.h"
#include "mel_preprocess.h"
#include "parakeet/engine.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <string>
#include <vector>

#ifndef _WIN32
#include <spawn.h>
#include <sys/wait.h>
#include <unistd.h>

extern char ** environ;
#endif

#ifndef _WIN32
namespace {

struct ChildResult {
    bool        ok = false;
    bool        coreml_active = false;
    bool        coreml_planned = false;
    int         segments = 0;
    int         full_windows = 0;
    int         full_windows_coreml = 0;
    int         eou_boundaries = 0;
    double      seconds = 0.0;
    std::string tokens;
    std::string status;
    std::string text;
};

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

std::string run_session(const std::string & gguf, const std::string & wav, bool disable) {
    if (disable) setenv("PARAKEET_COREML_DISABLE", "1", 1);
    std::vector<float> pcm;
    int sr = 0;
    if (parakeet::load_wav_mono_f32(wav, pcm, sr) != 0 || pcm.empty()) return "ok=0\nerror=cannot read the wav\n";

    parakeet::EngineOptions opts;
    opts.model_gguf_path = gguf;
    opts.n_gpu_layers = 999;
    if (!disable) opts.coreml = coreml_ready_options();
    parakeet::Engine engine(opts);

    parakeet::StreamingOptions stream;  // the default window: the encoder's capacity
    stream.sample_rate = sr;
    const double left_context_s = stream.left_context_ms / 1000.0;
    std::vector<parakeet::StreamingSegment> segments;
    auto session = engine.stream_start(stream, [&](const parakeet::StreamingSegment & s) { segments.push_back(s); });
    // Feed in 100 ms pieces, as a live source would.
    const int piece = sr / 10;
    for (size_t at = 0; at < pcm.size(); at += static_cast<size_t>(piece)) {
        const int n = static_cast<int>(std::min<size_t>(static_cast<size_t>(piece), pcm.size() - at));
        session->feed_pcm_f32(pcm.data() + at, n);
    }
    session->finalize();

    int full = 0, full_coreml = 0, eou = 0;
    std::ostringstream tokens, text;
    bool first = true;
    for (size_t i = 0; i < segments.size(); ++i) {
        const parakeet::StreamingSegment & s = segments[i];
        // The last segment is the final flush (a shorter window); earlier ones
        // starting after the left context had filled are full windows.
        if (i + 1 < segments.size() && s.start_s + 1e-6 >= left_context_s) {
            ++full;
            full_coreml += s.encoder_used_coreml ? 1 : 0;
        }
        eou += s.is_eou_boundary ? 1 : 0;
        for (int32_t t : s.token_ids) {
            tokens << (first ? "" : ",") << t;
            first = false;
        }
        text << s.text;
    }
    std::string status = engine.coreml_status_json();
    for (char & c : status) {
        if (c == '\n') c = ' ';
    }
    std::ostringstream body;
    body << "ok=1\n"
         << "coreml_active=" << (engine.encoder_on_coreml() ? 1 : 0) << "\n"
         << "coreml_planned=" << (coreml_sidecar_planned(status) ? 1 : 0) << "\n"
         << "segments=" << segments.size() << "\n"
         << "full_windows=" << full << "\n"
         << "full_windows_coreml=" << full_coreml << "\n"
         << "eou_boundaries=" << eou << "\n"
         << "seconds=" << static_cast<double>(pcm.size()) / sr << "\n"
         << "tokens=" << tokens.str() << "\n"
         << "status=" << status << "\n"
         << "text=" << text.str() << "\n";
    return body.str();
}

// Runs this binary as `--child <mode> <gguf> <wav>` and reads its payload.
ChildResult run_child(const char * self, const std::string & gguf, const std::string & wav, bool disable) {
    ChildResult r;
    int fds[2];
    if (pipe(fds) != 0) return r;
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    posix_spawn_file_actions_addclose(&actions, fds[1]);
    const std::string mode = disable ? "ggml" : "coreml";
    char * child_argv[] = {const_cast<char *>(self), const_cast<char *>("--child"), const_cast<char *>(mode.c_str()),
                           const_cast<char *>(gguf.c_str()), const_cast<char *>(wav.c_str()), nullptr};
    pid_t pid = 0;
    const int spawned = posix_spawn(&pid, self, &actions, nullptr, child_argv, environ);
    posix_spawn_file_actions_destroy(&actions);
    close(fds[1]);
    std::string raw;
    if (spawned == 0) {
        char chunk[4096];
        ssize_t n;
        while ((n = read(fds[0], chunk, sizeof(chunk))) > 0) raw.append(chunk, static_cast<size_t>(n));
        int status = 0;
        waitpid(pid, &status, 0);
    }
    close(fds[0]);
    if (field(raw, "ok") != "1") {
        std::fprintf(stderr, "[stream-window-gate] child (%s) failed: %s\n", disable ? "ggml" : "coreml",
                     field(raw, "error").c_str());
        return r;
    }
    r.ok = true;
    r.coreml_active = field(raw, "coreml_active") == "1";
    r.coreml_planned = field(raw, "coreml_planned") == "1";
    r.segments = std::atoi(field(raw, "segments").c_str());
    r.full_windows = std::atoi(field(raw, "full_windows").c_str());
    r.full_windows_coreml = std::atoi(field(raw, "full_windows_coreml").c_str());
    r.eou_boundaries = std::atoi(field(raw, "eou_boundaries").c_str());
    r.seconds = std::atof(field(raw, "seconds").c_str());
    r.tokens = field(raw, "tokens");
    r.status = field(raw, "status");
    r.text = field(raw, "text");
    return r;
}

size_t count_tokens(const std::string & joined) {
    if (joined.empty()) return 0;
    size_t n = 1;
    for (char c : joined) n += c == ',';
    return n;
}

}  // namespace
#endif

int main(int argc, char ** argv) {
#ifdef _WIN32
    (void) argc;
    (void) argv;
    std::fprintf(stderr, "[stream-window-gate] needs posix_spawn(); not supported on Windows\n");
    return 1;
#else
    if (argc == 5 && std::string(argv[1]) == "--child") {
        std::string payload;
        try {
            payload = run_session(argv[3], argv[4], std::string(argv[2]) == "ggml");
        } catch (const std::exception & e) {
            payload = std::string("ok=0\nerror=") + e.what() + "\n";
        }
        std::fwrite(payload.data(), 1, payload.size(), stdout);
        std::fflush(stdout);
        return 0;
    }
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <long.wav> [min_seconds]\n", argv[0]);
        return 2;
    }
    const std::string gguf = argv[1], wav = argv[2];
    const double min_seconds = argc > 3 ? std::atof(argv[3]) : 60.0;

    const ChildResult coreml = run_child(argv[0], gguf, wav, /*disable=*/false);
    const ChildResult ggml = run_child(argv[0], gguf, wav, /*disable=*/true);
    if (!coreml.ok || !ggml.ok) return 1;
    int failures = 0;
    auto check = [&](bool ok, const char * what) {
        std::fprintf(stderr, "[stream-window-gate] %s %s\n", ok ? "ok" : "FAIL", what);
        failures += ok ? 0 : 1;
    };
    check(coreml.coreml_planned, "a Core ML encoder is planned for this GGUF");
    if (!coreml.coreml_planned) std::fprintf(stderr, "[stream-window-gate] status: %s\n", coreml.status.c_str());
    check(coreml.coreml_active, "the planned Core ML encoder is active after waiting at construction");
    check(!ggml.coreml_active && ggml.full_windows_coreml == 0, "PARAKEET_COREML_DISABLE keeps ggml");
    check(coreml.seconds >= min_seconds, "the input is long enough for the gate");
    std::fprintf(stderr, "[stream-window-gate] %.1f s: %d segments, %d full windows, %d on Core ML\n",
                 coreml.seconds, coreml.segments, coreml.full_windows, coreml.full_windows_coreml);
    check(coreml.full_windows > 0 && coreml.full_windows_coreml == coreml.full_windows,
          "every full window ran on the Core ML encoder");
    std::fprintf(stderr, "[stream-window-gate] tokens: Core ML %zu, ggml %zu; end-of-utterance boundaries: %d, %d\n",
                 count_tokens(coreml.tokens), count_tokens(ggml.tokens), coreml.eou_boundaries, ggml.eou_boundaries);
    check(!ggml.tokens.empty(), "the ggml transcript is not empty");
    check(coreml.tokens == ggml.tokens, "the tokens equal ggml's");
    check(std::abs(coreml.eou_boundaries - ggml.eou_boundaries) <= 1 &&
              (ggml.eou_boundaries == 0 || coreml.eou_boundaries > 0),
          "the end-of-utterance boundaries are within one of ggml's");
    if (coreml.tokens != ggml.tokens) {
        std::fprintf(stderr, "[stream-window-gate] coreml: %s\n[stream-window-gate] ggml:   %s\n", coreml.text.c_str(),
                     ggml.text.c_str());
    }
    std::fprintf(stderr, "[stream-window-gate] %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
#endif
}
