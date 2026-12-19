// Stream-window gate for a Core ML encoder whose capacity is the live
// stream window (EOU at its default window: 10 s left context, 1 s chunk,
// 2 s lookahead). A batch call never fills that exact shape, so the gate
// runs a StreamSession at the default options over an input long enough to
// fill the window during speech and checks that:
//   - a Core ML encoder is planned and active once construction returns
//     (with --require-generated, the encoder stage was generated from the
//     GGUF into the cache by this run, from the named template);
//   - every full window (its segment starts after the left context has
//     filled, and it is not the final flush) ran on the Core ML encoder;
//   - the tokens equal a ggml session's;
//   - the end-of-utterance boundaries fall on the same chunks as ggml's,
//     except at most one chunk on either side. A boundary is a thresholded
//     decision that sits on the edge on some clips: on the 160 s sample,
//     ggml alone gives 4 boundaries from the q8_0 GGUF and 5 from the f16
//     one, with the same tokens. The chunks that differ are printed;
//   - with --reference, the word error rate of each session against the
//     reference transcript (lower-cased, punctuation dropped) and the Core
//     ML one within 0.1 (absolute) of ggml's.
//
// --tile N plays the wav N times back to back, and the reference is repeated
// N times to match: the pinned WER clip (11 s) alone never fills a window.
//
// Each session runs in its own child process, so every Engine is the only one
// in its process. Child A loads with Core ML and waits for every sidecar at
// construction; child B loads with PARAKEET_COREML_DISABLE set. The children
// re-execute this binary rather than continue after fork(): the stream
// decoder compiles Metal pipelines at stream_start, and a forked child that
// was not exec'd fails to reach MTLCompilerService (seen on macOS 27.2.1).
// Fails (never skips) when no Core ML encoder is planned or the planned one
// is not active.
//
// usage: test-parakeet-coreml-stream-window-gate <model.gguf> <wav> [min_seconds]
//            [--tile N] [--reference transcript.txt] [--require-generated <template id>]
//        (internal: --child coreml|ggml <model.gguf> <wav> <tile>, payload on stdout)

#include "coreml_test_options.h"
#include "mel_preprocess.h"
#include "parakeet/engine.h"

#include "nlohmann/json.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <set>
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

constexpr double kMaxWerDelta = 0.1;

struct ChildResult {
    bool                ok = false;
    bool                coreml_active = false;
    bool                coreml_planned = false;
    int                 segments = 0;
    int                 full_windows = 0;
    int                 full_windows_coreml = 0;
    std::vector<int>    eou_chunks;  // chunk index of each end-of-utterance boundary
    std::vector<double> eou_times;   // its segment's start, seconds
    double              seconds = 0.0;
    std::string         tokens;
    std::string         status;
    std::string         text;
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

std::string run_session(const std::string & gguf, const std::string & wav, int tile, bool disable) {
    if (disable) setenv("PARAKEET_COREML_DISABLE", "1", 1);
    std::vector<float> clip;
    int sr = 0;
    if (parakeet::load_wav_mono_f32(wav, clip, sr) != 0 || clip.empty()) return "ok=0\nerror=cannot read the wav\n";
    std::vector<float> pcm;
    for (int i = 0; i < std::max(tile, 1); ++i) pcm.insert(pcm.end(), clip.begin(), clip.end());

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

    int full = 0, full_coreml = 0;
    std::ostringstream tokens, eou;
    std::string text;
    bool first = true, first_eou = true;
    for (size_t i = 0; i < segments.size(); ++i) {
        const parakeet::StreamingSegment & s = segments[i];
        // The last segment is the final flush (a shorter window); earlier ones
        // starting after the left context had filled are full windows.
        if (i + 1 < segments.size() && s.start_s + 1e-6 >= left_context_s) {
            ++full;
            full_coreml += s.encoder_used_coreml ? 1 : 0;
        }
        if (s.is_eou_boundary) {
            eou << (first_eou ? "" : ",") << s.chunk_index << ":" << s.start_s;
            first_eou = false;
        }
        for (int32_t t : s.token_ids) {
            tokens << (first ? "" : ",") << t;
            first = false;
        }
        // A segment that starts a word is separated from the text before it.
        if (s.starts_word && !text.empty()) text += ' ';
        text += s.text;
    }
    std::string status = engine.coreml_status_json();
    for (char & c : status) {
        if (c == '\n') c = ' ';
    }
    for (char & c : text) {
        if (c == '\n') c = ' ';
    }
    std::ostringstream body;
    body << "ok=1\n"
         << "coreml_active=" << (engine.encoder_on_coreml() ? 1 : 0) << "\n"
         << "coreml_planned=" << (coreml_sidecar_planned(status) ? 1 : 0) << "\n"
         << "segments=" << segments.size() << "\n"
         << "full_windows=" << full << "\n"
         << "full_windows_coreml=" << full_coreml << "\n"
         << "eou=" << eou.str() << "\n"
         << "seconds=" << static_cast<double>(pcm.size()) / sr << "\n"
         << "tokens=" << tokens.str() << "\n"
         << "status=" << status << "\n"
         << "text=" << text << "\n";
    return body.str();
}

// Runs this binary as `--child <mode> <gguf> <wav> <tile>` and reads its payload.
ChildResult run_child(const char * self, const std::string & gguf, const std::string & wav, int tile, bool disable) {
    ChildResult r;
    int fds[2];
    if (pipe(fds) != 0) return r;
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    posix_spawn_file_actions_adddup2(&actions, fds[1], STDOUT_FILENO);
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    posix_spawn_file_actions_addclose(&actions, fds[1]);
    const std::string mode = disable ? "ggml" : "coreml";
    const std::string tiles = std::to_string(tile);
    char * child_argv[] = {const_cast<char *>(self),         const_cast<char *>("--child"),
                           const_cast<char *>(mode.c_str()), const_cast<char *>(gguf.c_str()),
                           const_cast<char *>(wav.c_str()),  const_cast<char *>(tiles.c_str()),
                           nullptr};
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
    std::stringstream eou(field(raw, "eou"));
    for (std::string item; std::getline(eou, item, ',');) {
        const size_t colon = item.find(':');
        if (colon == std::string::npos) continue;
        r.eou_chunks.push_back(std::atoi(item.substr(0, colon).c_str()));
        r.eou_times.push_back(std::atof(item.substr(colon + 1).c_str()));
    }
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

// Lower-cased words; every character but letters, digits and apostrophes separates them.
std::vector<std::string> words(const std::string & text) {
    std::vector<std::string> out;
    std::string w;
    for (char c : text) {
        const unsigned char u = static_cast<unsigned char>(c);
        if (std::isalnum(u) || c == '\'') {
            w += static_cast<char>(std::tolower(u));
        } else if (!w.empty()) {
            out.push_back(w);
            w.clear();
        }
    }
    if (!w.empty()) out.push_back(w);
    return out;
}

// Word error rate of `hyp` against `ref`: the word-level edit distance over the reference's words.
double word_error_rate(const std::vector<std::string> & ref, const std::vector<std::string> & hyp) {
    if (ref.empty()) return hyp.empty() ? 0.0 : 1.0;
    std::vector<size_t> prev(hyp.size() + 1), cur(hyp.size() + 1);
    for (size_t j = 0; j <= hyp.size(); ++j) prev[j] = j;
    for (size_t i = 1; i <= ref.size(); ++i) {
        cur[0] = i;
        for (size_t j = 1; j <= hyp.size(); ++j) {
            cur[j] = std::min({prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ref[i - 1] == hyp[j - 1] ? 0 : 1)});
        }
        std::swap(prev, cur);
    }
    return static_cast<double>(prev[hyp.size()]) / static_cast<double>(ref.size());
}

// The encoder stage of a status JSON, or null.
nlohmann::json encoder_stage(const std::string & status) {
    const nlohmann::json j = nlohmann::json::parse(status, nullptr, false);
    if (j.is_discarded() || !j.contains("stages") || !j["stages"].is_array()) return nullptr;
    for (const nlohmann::json & s : j["stages"]) {
        if (s.is_object() && s.value("stage", std::string()) == "encoder") return s;
    }
    return nullptr;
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
    if (argc == 6 && std::string(argv[1]) == "--child") {
        std::string payload;
        try {
            payload = run_session(argv[3], argv[4], std::atoi(argv[5]), std::string(argv[2]) == "ggml");
        } catch (const std::exception & e) {
            payload = std::string("ok=0\nerror=") + e.what() + "\n";
        }
        std::fwrite(payload.data(), 1, payload.size(), stdout);
        std::fflush(stdout);
        return 0;
    }
    std::vector<std::string> positional;
    int tile = 1;
    bool usage_error = false;
    std::string reference_path, require_template;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--tile" && i + 1 < argc) {
            tile = std::atoi(argv[++i]);
        } else if (a == "--reference" && i + 1 < argc) {
            reference_path = argv[++i];
        } else if (a == "--require-generated" && i + 1 < argc) {
            require_template = argv[++i];
        } else if (a.rfind("--", 0) == 0) {
            usage_error = true;
        } else {
            positional.push_back(a);
        }
    }
    if (usage_error || positional.size() < 2 || positional.size() > 3 || tile < 1) {
        std::fprintf(stderr,
                     "usage: %s <model.gguf> <wav> [min_seconds] [--tile N] [--reference transcript.txt] "
                     "[--require-generated <template id>]\n",
                     argv[0]);
        return 2;
    }
    const std::string gguf = positional[0], wav = positional[1];
    const double min_seconds = positional.size() > 2 ? std::atof(positional[2].c_str()) : 60.0;
    std::string reference;
    if (!reference_path.empty()) {
        std::ifstream in(reference_path);
        std::stringstream ss;
        ss << in.rdbuf();
        if (!in || ss.str().empty()) {
            std::fprintf(stderr, "[stream-window-gate] cannot read the reference %s\n", reference_path.c_str());
            return 2;
        }
        for (int i = 0; i < tile; ++i) reference += ss.str() + " ";
    }

    const ChildResult coreml = run_child(argv[0], gguf, wav, tile, /*disable=*/false);
    const ChildResult ggml = run_child(argv[0], gguf, wav, tile, /*disable=*/true);
    if (!coreml.ok || !ggml.ok) return 1;
    int failures = 0;
    auto check = [&](bool ok, const std::string & what) {
        std::fprintf(stderr, "[stream-window-gate] %s %s\n", ok ? "ok" : "FAIL", what.c_str());
        failures += ok ? 0 : 1;
    };
    check(coreml.coreml_planned, "a Core ML encoder is planned for this GGUF");
    if (!coreml.coreml_planned) std::fprintf(stderr, "[stream-window-gate] status: %s\n", coreml.status.c_str());
    if (!require_template.empty()) {
        // The encoder stage itself was generated by this run from the named
        // template: not a bundle beside the GGUF, not an artifact a previous
        // run left in the cache.
        const nlohmann::json stage = encoder_stage(coreml.status);
        const std::string route = stage.is_object() ? stage.value("route", std::string()) : std::string();
        const std::string path = stage.is_object() && stage.contains("path") && stage["path"].is_string()
                                     ? stage["path"].get<std::string>()
                                     : std::string();
        check(route == "generated" && path.find("/" + require_template + ".") != std::string::npos,
              "the encoder stage was generated from " + require_template + " (route " +
                  (route.empty() ? std::string("none") : route) + ")");
    }
    check(coreml.coreml_active, "the planned Core ML encoder is active after waiting at construction");
    check(!ggml.coreml_active && ggml.full_windows_coreml == 0, "PARAKEET_COREML_DISABLE keeps ggml");
    check(coreml.seconds >= min_seconds, "the input is long enough for the gate");
    std::fprintf(stderr, "[stream-window-gate] %.1f s: %d segments, %d full windows, %d on Core ML\n",
                 coreml.seconds, coreml.segments, coreml.full_windows, coreml.full_windows_coreml);
    check(coreml.full_windows > 0 && coreml.full_windows_coreml == coreml.full_windows,
          "every full window ran on the Core ML encoder");
    std::fprintf(stderr, "[stream-window-gate] tokens: Core ML %zu, ggml %zu\n", count_tokens(coreml.tokens),
                 count_tokens(ggml.tokens));
    check(!ggml.tokens.empty(), "the ggml transcript is not empty");
    check(coreml.tokens == ggml.tokens, "the tokens equal ggml's");

    // End-of-utterance boundaries by chunk, and the chunks only one session has.
    auto list = [](const ChildResult & r) {
        std::string s;
        for (size_t i = 0; i < r.eou_chunks.size(); ++i) {
            char item[64];
            std::snprintf(item, sizeof(item), "%s%d (%.1f s)", i ? ", " : "", r.eou_chunks[i], r.eou_times[i]);
            s += item;
        }
        return s.empty() ? std::string("none") : s;
    };
    std::fprintf(stderr, "[stream-window-gate] end-of-utterance chunks: Core ML %s; ggml %s\n", list(coreml).c_str(),
                 list(ggml).c_str());
    const std::set<int> on_coreml(coreml.eou_chunks.begin(), coreml.eou_chunks.end());
    const std::set<int> on_ggml(ggml.eou_chunks.begin(), ggml.eou_chunks.end());
    std::vector<int> differing;
    std::set_symmetric_difference(on_coreml.begin(), on_coreml.end(), on_ggml.begin(), on_ggml.end(),
                                  std::back_inserter(differing));
    for (int k : differing) {
        std::fprintf(stderr, "[stream-window-gate] a boundary at chunk %d only on %s\n", k,
                     on_coreml.count(k) ? "Core ML" : "ggml");
    }
    check(differing.size() <= 1 && (on_ggml.empty() || !on_coreml.empty()),
          "the end-of-utterance boundaries fall on ggml's chunks, at most one differing");

    if (!reference.empty()) {
        const std::vector<std::string> ref = words(reference);
        const double wer_coreml = word_error_rate(ref, words(coreml.text));
        const double wer_ggml = word_error_rate(ref, words(ggml.text));
        std::fprintf(stderr, "[stream-window-gate] WER over %zu reference words: Core ML %.4f, ggml %.4f\n",
                     ref.size(), wer_coreml, wer_ggml);
        check(std::fabs(wer_coreml - wer_ggml) <= kMaxWerDelta, "the Core ML WER is within 0.1 of ggml's");
    }
    if (coreml.tokens != ggml.tokens || !reference.empty()) {
        std::fprintf(stderr, "[stream-window-gate] coreml: %s\n[stream-window-gate] ggml:   %s\n", coreml.text.c_str(),
                     ggml.text.c_str());
    }
    std::fprintf(stderr, "[stream-window-gate] %s\n", failures == 0 ? "PASS" : "FAIL");
    return failures == 0 ? 0 : 1;
#endif
}
