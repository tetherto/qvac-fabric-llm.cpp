// A generated encoder without a valid-frame mask never changes the
// transcript of a short input.
//
// The CTC and Unified RNN-T 0.6B encoders generated from the GGUF alone take
// no mel_valid_mask: they zero-pad an input to their 15 s capacity, and on
// some inputs that changes the transcript or empties it. In automatic mode
// an input that leaves the capacity under-filled therefore runs on ggml. Each
// mode transcribes one span of a recording (seconds <start> to
// <start> + <seconds>) in child processes and checks one side of that rule:
//
//   automatic    (default) one child with the generated encoder ready (waited
//                for at construction), one with Core ML disabled: the encoder
//                was generated and active, the call ran on ggml without
//                coreml_pending, and both return the same non-empty tokens. A
//                third child runs the parakeet CLI on the span with --stream
//                and with --stream-duplex: each line reports where the call
//                ran (ggml), not that the encoder is ready. On an empty WAV
//                (no segment) --stream-duplex --require-coreml exits 31.
//   require      use = require keeps the span on the generated encoder,
//                zero-padded: the call ran on Core ML (no token check).
//   padded-mel   the span's mel, zero-padded by the caller to the encoder's
//                1501 rows, through transcribe_mel: it runs on ggml with the
//                tokens of a Core ML-disabled engine on the same buffer. The
//                same child transcribes a full 15 s span from <start>, which
//                runs on Core ML.
//   pending      an empty cache of the child's own, so the encoder is still
//                being generated: with wait = none, the span runs on ggml
//                without coreml_pending and a 15 s span with it; with
//                wait = call, the span returns without waiting (the encoder
//                is still not ready after it) for an encoder it would not use.
//   push-stream  a push stream (stream_start, PCM fed in 4 KiB pieces,
//                finalize) with the default options and the encoder ready:
//                under use = require every segment ran on Core ML (its
//                windows padded); under automatic every segment ran on ggml.
//                With an empty cache of its own and wait = call, an automatic
//                stream does not wait for the encoder, which none of its
//                windows would use: it is still not ready after the stream,
//                and every segment ran on ggml.
//
// The children re-execute this binary (spawn_child.h) rather than continue
// after fork(), which cannot compile Metal pipelines. Every check of a mode
// is reported before the verdict.
//
// Skips (exit 0) only when no Core ML encoder is planned; a planned encoder
// that is not active fails.
//
// usage: test-coreml-short-input-ggml <gguf> <wav> <start-seconds> <seconds>
//            [automatic|require|padded-mel|pending|push-stream]
//        (internal: --child <kind> <gguf> <wav> <start-seconds> <seconds>, payload on fd 3)

#include "coreml_test_options.h"
#include "ggml.h"
#include "parakeet/cli.h"
#include "parakeet/engine.h"
#include "parakeet/log.h"
#include "parakeet/streaming.h"
#include "spawn_child.h"
#include "test_utils.h"

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

#ifndef _WIN32
#include <unistd.h>

namespace {

constexpr const char * kTag = "[coreml-short-input-ggml]";
// The generated encoders' capacity: 15 s, 1 + 240000 / 160 mel frames.
constexpr int kCapacityFrames = 1501;
constexpr double kFullSeconds = 15.0;

using Payload = std::map<std::string, std::string>;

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

std::vector<float> must_load_span(const std::string & wav, double start_s, double span_s, int & sample_rate) {
    std::string error;
    std::vector<float> samples = load_span(wav, start_s, span_s, sample_rate, error);
    if (samples.empty()) throw std::runtime_error(error);
    return samples;
}

// A new empty directory of this process under $TMPDIR (or /tmp).
std::string make_temp_dir(const char * name) {
    const char * tmp = std::getenv("TMPDIR");
    std::string pattern = std::string(tmp != nullptr && *tmp != '\0' ? tmp : "/tmp") + "/" + name + "-XXXXXX";
    std::vector<char> buffer(pattern.begin(), pattern.end());
    buffer.push_back('\0');
    if (mkdtemp(buffer.data()) == nullptr) throw std::runtime_error("cannot make a temporary directory");
    return buffer.data();
}

std::string join_tokens(const std::vector<int32_t> & ids) {
    std::ostringstream out;
    for (size_t i = 0; i < ids.size(); ++i) out << (i > 0 ? "," : "") << ids[i];
    return out.str();
}

std::string one_line(std::string text) {
    std::replace(text.begin(), text.end(), '\n', ' ');
    return text;
}

parakeet::EngineOptions engine_options(const std::string & gguf, bool coreml) {
    if (coreml) {
        unsetenv("PARAKEET_COREML_DISABLE");
    } else {
        setenv("PARAKEET_COREML_DISABLE", "1", 1);
    }
    parakeet::EngineOptions opts;
    opts.model_gguf_path = gguf;
    opts.n_gpu_layers = 999;
    if (coreml) opts.coreml = coreml_ready_options();
    return opts;
}

// The state of the encoder stage in a status JSON ("" when it has none). A
// stage's "state" key follows its "stage" key, sorted or in insertion order.
std::string encoder_state(const std::string & status_json) {
    const size_t stage = status_json.find("\"stage\":\"encoder\"");
    if (stage == std::string::npos) return {};
    const std::string key = "\"state\":\"";
    const size_t at = status_json.find(key, stage);
    if (at == std::string::npos || at > status_json.find("\"stage\":\"", stage + 1)) return {};
    const size_t begin = at + key.size();
    return status_json.substr(begin, status_json.find('"', begin) - begin);
}

void put_result(Payload & p, const std::string & prefix, const parakeet::EngineResult & r) {
    p[prefix + "used"] = r.encoder_used_coreml ? "1" : "0";
    p[prefix + "backend"] = r.encoder_backend;
    p[prefix + "pending"] = r.coreml_pending ? "1" : "0";
    p[prefix + "tokens"] = join_tokens(r.token_ids);
    p[prefix + "text"] = one_line(r.text);
}

void put_engine(Payload & p, const parakeet::Engine & engine) {
    p["available"] = engine.encoder_on_coreml() ? "1" : "0";
    p["planned"] = coreml_sidecar_planned(engine.coreml_status_json()) ? "1" : "0";
}

// ---- children ---------------------------------------------------------------

// The span through transcribe_samples: Core ML ready (with `use`), or disabled.
Payload child_span(const std::string & gguf, const std::string & wav, double start_s, double span_s, bool coreml,
                   parakeet::CoremlOptions::Use use) {
    int rate = 0;
    const std::vector<float> samples = must_load_span(wav, start_s, span_s, rate);
    parakeet::EngineOptions opts = engine_options(gguf, coreml);
    if (coreml) opts.coreml.use = use;
    parakeet::Engine engine(opts);
    Payload p;
    put_engine(p, engine);
    put_result(p, "", engine.transcribe_samples(samples.data(), static_cast<int>(samples.size()), rate));
    return p;
}

// The span's mel zero-padded by the caller to the capacity, through
// transcribe_mel; with Core ML, also a full 15 s span from the same start.
Payload child_padded_mel(const std::string & gguf, const std::string & wav, double start_s, double span_s,
                         bool coreml) {
    int rate = 0;
    const std::vector<float> samples = must_load_span(wav, start_s, span_s, rate);
    parakeet::Engine engine(engine_options(gguf, coreml));
    parakeet::PrecomputedMel mel = engine.compute_mel(samples.data(), static_cast<int>(samples.size()), rate);
    if (mel.empty() || mel.n_frames >= kCapacityFrames || !mel.eu_gate_mel.empty()) {
        throw std::runtime_error("the span's mel has " + std::to_string(mel.n_frames) + " frames, not fewer than " +
                                 std::to_string(kCapacityFrames));
    }
    Payload p;
    put_engine(p, engine);
    p["frames"] = std::to_string(mel.n_frames);
    mel.mel.resize(static_cast<size_t>(kCapacityFrames) * static_cast<size_t>(mel.n_mels), 0.0f);
    mel.n_frames = kCapacityFrames;
    put_result(p, "", engine.transcribe_mel(std::move(mel)));
    if (coreml) {
        const std::vector<float> full = must_load_span(wav, start_s, kFullSeconds, rate);
        const parakeet::EngineResult r = engine.transcribe_samples(full.data(), static_cast<int>(full.size()), rate);
        put_result(p, "full_", r);
        p["full_frames"] = std::to_string(r.mel_frames);
    }
    return p;
}

// An empty cache of its own, so the encoder is still being generated: one
// Engine with wait = none (the span, then a full 15 s span), then one with
// wait = call (the span).
Payload child_pending(const std::string & gguf, const std::string & wav, double start_s, double span_s) {
    int rate = 0;
    const std::vector<float> samples = must_load_span(wav, start_s, span_s, rate);
    const std::vector<float> full = must_load_span(wav, start_s, kFullSeconds, rate);
    const std::string root = make_temp_dir("parakeet-pending");
    Payload p;
    for (const parakeet::CoremlOptions::Wait wait :
         {parakeet::CoremlOptions::Wait::none, parakeet::CoremlOptions::Wait::call}) {
        const std::string prefix = wait == parakeet::CoremlOptions::Wait::none ? "none_" : "call_";
        parakeet::EngineOptions opts = engine_options(gguf, true);
        opts.coreml = parakeet::CoremlOptions{};
        opts.coreml.wait = wait;
        opts.coreml.generate = parakeet::CoremlOptions::Generate::background;
        opts.coreml.cache_dir = root + "/" + prefix + "cache";
        parakeet::Engine engine(opts);
        p[prefix + "state_before"] = encoder_state(engine.coreml_status_json());
        const auto started = std::chrono::steady_clock::now();
        put_result(p, prefix, engine.transcribe_samples(samples.data(), static_cast<int>(samples.size()), rate));
        p[prefix + "seconds"] =
            std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        p[prefix + "state_after"] = encoder_state(engine.coreml_status_json());
        if (wait == parakeet::CoremlOptions::Wait::none) {
            put_result(p, prefix + "full_",
                       engine.transcribe_samples(full.data(), static_cast<int>(full.size()), rate));
            p[prefix + "state_full"] = encoder_state(engine.coreml_status_json());
        }
    }
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    return p;
}

// A push stream with the default options and the encoder ready.
Payload child_push_stream(const std::string & gguf, const std::string & wav, double start_s, double span_s,
                          parakeet::CoremlOptions::Use use) {
    int rate = 0;
    const std::vector<float> samples = must_load_span(wav, start_s, span_s, rate);
    parakeet::EngineOptions opts = engine_options(gguf, true);
    opts.coreml.use = use;
    parakeet::Engine engine(opts);
    Payload p;
    put_engine(p, engine);
    int coreml_segments = 0;
    int ggml_segments = 0;
    std::string text;
    parakeet::StreamingOptions stream;
    stream.sample_rate = rate;
    std::unique_ptr<parakeet::StreamSession> session =
        engine.stream_start(stream, [&](const parakeet::StreamingSegment & seg) {
            ++(seg.encoder_used_coreml ? coreml_segments : ggml_segments);
            text += seg.text;
        });
    const size_t piece = 4096 / sizeof(float);
    for (size_t i = 0; i < samples.size(); i += piece) {
        session->feed_pcm_f32(samples.data() + i, static_cast<int>(std::min(piece, samples.size() - i)));
    }
    session->finalize();
    p["coreml_segments"] = std::to_string(coreml_segments);
    p["ggml_segments"] = std::to_string(ggml_segments);
    p["text"] = one_line(text);
    return p;
}

// An automatic push stream with wait = call while the encoder is generated
// into an empty cache of the child's own.
Payload child_push_pending(const std::string & gguf, const std::string & wav, double start_s, double span_s) {
    int rate = 0;
    const std::vector<float> samples = must_load_span(wav, start_s, span_s, rate);
    const std::string root = make_temp_dir("parakeet-push-pending");
    parakeet::EngineOptions opts = engine_options(gguf, true);
    opts.coreml = parakeet::CoremlOptions{};
    opts.coreml.wait = parakeet::CoremlOptions::Wait::call;
    opts.coreml.generate = parakeet::CoremlOptions::Generate::background;
    opts.coreml.cache_dir = root + "/cache";
    Payload p;
    {
        parakeet::Engine engine(opts);
        p["state_before"] = encoder_state(engine.coreml_status_json());
        int coreml_segments = 0;
        int ggml_segments = 0;
        parakeet::StreamingOptions stream;
        stream.sample_rate = rate;
        const auto started = std::chrono::steady_clock::now();
        std::unique_ptr<parakeet::StreamSession> session =
            engine.stream_start(stream, [&](const parakeet::StreamingSegment & seg) {
                ++(seg.encoder_used_coreml ? coreml_segments : ggml_segments);
            });
        const size_t piece = 4096 / sizeof(float);
        for (size_t i = 0; i < samples.size(); i += piece) {
            session->feed_pcm_f32(samples.data() + i, static_cast<int>(std::min(piece, samples.size() - i)));
        }
        session->finalize();
        p["seconds"] =
            std::to_string(std::chrono::duration<double>(std::chrono::steady_clock::now() - started).count());
        p["state_after"] = encoder_state(engine.coreml_status_json());
        p["coreml_segments"] = std::to_string(coreml_segments);
        p["ggml_segments"] = std::to_string(ggml_segments);
    }
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    return p;
}

// The parakeet CLI's backend lines for the span, with the encoder ready.
std::mutex g_log_mutex;
std::string g_log;

void capture_log(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    if (text == nullptr) return;
    std::lock_guard<std::mutex> lock(g_log_mutex);
    g_log += text;
}

std::string log_line(const std::string & log, const std::string & prefix) {
    const size_t at = log.find(prefix);
    if (at == std::string::npos) return {};
    return log.substr(at, log.find('\n', at) - at);
}

void write_wav(const std::string & path, const std::vector<float> & samples, int rate) {
    std::ofstream out(path, std::ios::binary);
    const auto put32 = [&](uint32_t v) { out.write(reinterpret_cast<const char *>(&v), 4); };
    const auto put16 = [&](uint16_t v) { out.write(reinterpret_cast<const char *>(&v), 2); };
    const auto data_bytes = static_cast<uint32_t>(samples.size() * 2);
    out.write("RIFF", 4);
    put32(36 + data_bytes);
    out.write("WAVEfmt ", 8);
    put32(16);
    put16(1);  // PCM
    put16(1);  // mono
    put32(static_cast<uint32_t>(rate));
    put32(static_cast<uint32_t>(rate) * 2);
    put16(2);
    put16(16);
    out.write("data", 4);
    put32(data_bytes);
    for (const float s : samples) {
        const float clamped = std::max(-1.0f, std::min(1.0f, s));
        put16(static_cast<uint16_t>(static_cast<int16_t>(clamped * 32767.0f)));
    }
}

Payload child_cli(const std::string & gguf, const std::string & wav, double start_s, double span_s) {
    int rate = 0;
    const std::vector<float> samples = must_load_span(wav, start_s, span_s, rate);
    unsetenv("PARAKEET_COREML_DISABLE");
    const std::string dir = make_temp_dir("parakeet-cli");
    const std::string span_wav = dir + "/span.wav";
    write_wav(span_wav, samples, rate);
    Payload p;
    for (const bool duplex : {false, true}) {
        const std::string key = duplex ? "duplex_" : "stream_";
        const std::string status_path = dir + "/" + key + "status.json";
        std::vector<std::string> args = {"parakeet", "--model", gguf, "--wav", span_wav, "--n-gpu-layers", "999",
                                         "--stream", "--coreml-wait", "construct", "--coreml-status-json",
                                         status_path};
        if (duplex) args.emplace_back("--stream-duplex");
        std::vector<char *> argv;
        argv.reserve(args.size());
        for (std::string & a : args) argv.push_back(a.data());
        {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            g_log.clear();
        }
        parakeet_log_set(&capture_log, nullptr);
        const int rc = parakeet_cli_main(static_cast<int>(argv.size()), argv.data());
        parakeet_log_set(nullptr, nullptr);
        std::ifstream in(status_path);
        const std::string status((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        std::lock_guard<std::mutex> lock(g_log_mutex);
        p[key + "rc"] = std::to_string(rc);
        p[key + "line"] = log_line(g_log, duplex ? "[stream-duplex] encoder_backend=" : "[stream] encoder_backend=");
        p[key + "state"] = encoder_state(status);
    }
    // No samples, so no segment: --require-coreml must not pass.
    const std::string empty_wav = dir + "/empty.wav";
    write_wav(empty_wav, {}, rate);
    {
        std::vector<std::string> args = {"parakeet", "--model", gguf, "--wav", empty_wav, "--n-gpu-layers", "999",
                                         "--stream", "--stream-duplex", "--coreml-wait", "construct",
                                         "--require-coreml", "--bench"};
        std::vector<char *> argv;
        argv.reserve(args.size());
        for (std::string & a : args) argv.push_back(a.data());
        {
            std::lock_guard<std::mutex> lock(g_log_mutex);
            g_log.clear();
        }
        parakeet_log_set(&capture_log, nullptr);
        const int rc = parakeet_cli_main(static_cast<int>(argv.size()), argv.data());
        parakeet_log_set(nullptr, nullptr);
        std::lock_guard<std::mutex> lock(g_log_mutex);
        p["empty_rc"] = std::to_string(rc);
        p["empty_line"] = log_line(g_log, "[stream-duplex] encoder_backend=");
    }
    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
    return p;
}

std::string serialize(const Payload & p) {
    std::ostringstream out;
    for (const auto & [k, v] : p) out << k << '=' << v << '\n';
    return out.str();
}

Payload parse(const std::string & raw) {
    Payload p;
    std::istringstream in(raw);
    std::string line;
    while (std::getline(in, line)) {
        const size_t eq = line.find('=');
        if (eq != std::string::npos) p[line.substr(0, eq)] = line.substr(eq + 1);
    }
    return p;
}

Payload run_child_kind(const std::string & kind, const std::string & gguf, const std::string & wav, double start_s,
                       double span_s) {
    using Use = parakeet::CoremlOptions::Use;
    if (kind == "coreml") return child_span(gguf, wav, start_s, span_s, true, Use::automatic);
    if (kind == "ggml") return child_span(gguf, wav, start_s, span_s, false, Use::automatic);
    if (kind == "require") return child_span(gguf, wav, start_s, span_s, true, Use::require);
    if (kind == "padded-coreml") return child_padded_mel(gguf, wav, start_s, span_s, true);
    if (kind == "padded-ggml") return child_padded_mel(gguf, wav, start_s, span_s, false);
    if (kind == "pending") return child_pending(gguf, wav, start_s, span_s);
    if (kind == "push-automatic") return child_push_stream(gguf, wav, start_s, span_s, Use::automatic);
    if (kind == "push-require") return child_push_stream(gguf, wav, start_s, span_s, Use::require);
    if (kind == "push-pending") return child_push_pending(gguf, wav, start_s, span_s);
    if (kind == "cli") return child_cli(gguf, wav, start_s, span_s);
    throw std::runtime_error("unknown child kind " + kind);
}

// ---- parent -----------------------------------------------------------------

struct Gate {
    const char * self;
    std::string gguf;
    std::string wav;
    const char * start;
    const char * seconds;
    int failures = 0;

    // Runs this binary as `--child <kind> <gguf> <wav> <start> <seconds>`;
    // `ok` is false (reported) when the child failed.
    Payload child(const std::string & kind, bool & ok) const {
        const parakeet_test::ChildRun run =
            parakeet_test::run_child_process({self, "--child", kind, gguf, wav, start, seconds});
        Payload p = parse(run.payload);
        ok = run.exited_cleanly() && p.count("error") == 0;
        if (!ok) {
            std::fprintf(stderr, "%s child (%s) %s%s%s\n", kTag, kind.c_str(), run.how().c_str(),
                         p.count("error") != 0 ? ": " : "", p.count("error") != 0 ? p["error"].c_str() : "");
        }
        return p;
    }

    // Reports one check; returns `pass`.
    bool expect(bool pass, const std::string & what) {
        std::fprintf(pass ? stdout : stderr, "%s %s: %s\n", kTag, pass ? "ok" : "FAIL", what.c_str());
        if (!pass) ++failures;
        return pass;
    }

    int verdict(const char * mode) const {
        if (failures > 0) {
            std::fprintf(stderr, "%s FAIL (%s): %d check(s) failed\n", kTag, mode, failures);
            return 1;
        }
        std::printf("%s PASS (%s)\n", kTag, mode);
        return 0;
    }
};

bool flag(const Payload & p, const std::string & key) {
    const auto it = p.find(key);
    return it != p.end() && it->second == "1";
}

std::string get(const Payload & p, const std::string & key) {
    const auto it = p.find(key);
    return it == p.end() ? std::string() : it->second;
}

// A Core ML child must have found its generated encoder active: 0 to go on,
// 1 when it is planned but not active (fail), -1 when no encoder is planned
// at all (skip).
int check_active(const Payload & p) {
    if (!flag(p, "available") && flag(p, "planned")) {
        std::fprintf(stderr, "%s FAIL: a Core ML encoder is planned but was not active after waiting at construction\n",
                     kTag);
        return 1;
    }
    if (!flag(p, "available")) {
        std::fprintf(stderr, "%s SKIP: no Core ML encoder is active.\n", kTag);
        return -1;
    }
    return 0;
}

int mode_automatic(Gate & g) {
    bool ok = false;
    const Payload coreml = g.child("coreml", ok);
    if (!ok) return g.expect(false, "the Core ML child ran"), g.verdict("automatic");
    if (const int rc = check_active(coreml); rc != 0) return rc < 0 ? 0 : rc;
    const Payload ggml = g.child("ggml", ok);
    g.expect(ok && !flag(ggml, "available") && !flag(ggml, "planned") && !flag(ggml, "used"),
             "the forced-ggml reference ran on ggml");
    std::printf("%s Core ML engine (%s): %s\n%s ggml engine:    %s\n", kTag, get(coreml, "backend").c_str(),
                get(coreml, "text").c_str(), kTag, get(ggml, "text").c_str());
    g.expect(!flag(coreml, "used"),
             "the " + std::string(g.seconds) + " s span ran on ggml, not the encoder (" + get(coreml, "backend") + ")");
    g.expect(!flag(coreml, "pending"), "with the encoder ready the short call does not report coreml_pending");
    g.expect(!get(coreml, "tokens").empty(), "the transcript is not empty");
    g.expect(get(coreml, "tokens") == get(ggml, "tokens"), "the tokens equal ggml's");

    // The CLI's stream lines report where the call ran, not readiness.
    const Payload cli = g.child("cli", ok);
    if (g.expect(ok, "the CLI child ran")) {
        std::printf("%s CLI --stream:        %s (encoder %s, rc %s)\n%s CLI --stream-duplex: %s (encoder %s, rc %s)\n",
                    kTag, get(cli, "stream_line").c_str(), get(cli, "stream_state").c_str(),
                    get(cli, "stream_rc").c_str(), kTag, get(cli, "duplex_line").c_str(),
                    get(cli, "duplex_state").c_str(), get(cli, "duplex_rc").c_str());
        g.expect(get(cli, "stream_rc") == "0" && get(cli, "duplex_rc") == "0", "the CLI runs exit 0");
        g.expect(get(cli, "stream_state") == "ready" && get(cli, "duplex_state") == "ready",
                 "the CLI's encoder was ready");
        g.expect(get(cli, "stream_line").rfind("[stream] encoder_backend=ggml ", 0) == 0,
                 "--stream reports ggml for a call that ran on ggml");
        g.expect(get(cli, "duplex_line").rfind("[stream-duplex] encoder_backend=ggml ", 0) == 0,
                 "--stream-duplex reports ggml for segments that ran on ggml");
        std::printf("%s CLI --stream-duplex --require-coreml, empty WAV: %s (rc %s)\n", kTag,
                    get(cli, "empty_line").c_str(), get(cli, "empty_rc").c_str());
        g.expect(get(cli, "empty_rc") == "31" &&
                     get(cli, "empty_line").rfind("[stream-duplex] encoder_backend=ggml ", 0) == 0,
                 "--require-coreml exits 31 when the stream emitted no segment, which the line reports as ggml");
    }
    return g.verdict("automatic");
}

int mode_require(Gate & g) {
    bool ok = false;
    const Payload coreml = g.child("require", ok);
    if (!ok) return g.expect(false, "the use = require child ran"), g.verdict("require");
    if (const int rc = check_active(coreml); rc != 0) return rc < 0 ? 0 : rc;
    std::printf("%s use = require (%s): %s\n", kTag, get(coreml, "backend").c_str(), get(coreml, "text").c_str());
    g.expect(flag(coreml, "used"), "use = require runs the short span on the Core ML encoder, padded");
    return g.verdict("require");
}

int mode_padded_mel(Gate & g) {
    bool ok = false;
    const Payload coreml = g.child("padded-coreml", ok);
    if (!ok) return g.expect(false, "the Core ML child ran"), g.verdict("padded-mel");
    if (const int rc = check_active(coreml); rc != 0) return rc < 0 ? 0 : rc;
    const Payload ggml = g.child("padded-ggml", ok);
    g.expect(ok && !flag(ggml, "available") && !flag(ggml, "planned") && !flag(ggml, "used"),
             "the forced-ggml reference ran on ggml");
    std::printf("%s span mel: %s frames, zero-padded by the caller to %d\n", kTag, get(coreml, "frames").c_str(),
                kCapacityFrames);
    std::printf("%s Core ML engine (%s): %s\n%s ggml engine:    %s\n", kTag, get(coreml, "backend").c_str(),
                get(coreml, "text").c_str(), kTag, get(ggml, "text").c_str());
    std::printf("%s tokens: %zu characters (Core ML engine) against %zu (ggml engine)\n", kTag,
                get(coreml, "tokens").size(), get(ggml, "tokens").size());
    g.expect(!flag(coreml, "used"),
             "the caller-padded short mel ran on ggml, not the encoder (" + get(coreml, "backend") + ")");
    g.expect(!get(coreml, "tokens").empty(), "the transcript is not empty");
    g.expect(get(coreml, "tokens") == get(ggml, "tokens"), "the tokens equal ggml's on the same buffer");
    std::printf("%s full span: %s mel frames on %s: %s\n", kTag, get(coreml, "full_frames").c_str(),
                get(coreml, "full_backend").c_str(), get(coreml, "full_text").c_str());
    g.expect(flag(coreml, "full_used"), "a full 15 s span (1500 valid of 1501 frames) runs on the Core ML encoder");
    return g.verdict("padded-mel");
}

int mode_pending(Gate & g) {
    bool ok = false;
    const Payload p = g.child("pending", ok);
    if (!ok) return g.expect(false, "the pending child ran"), g.verdict("pending");
    for (const char * w : {"none", "call"}) {
        const std::string k = std::string(w) + "_";
        std::printf("%s wait = %s: encoder %s before the call, %s after; the %s s call took %.1f s on %s, "
                    "coreml_pending=%s\n",
                    kTag, w, get(p, k + "state_before").c_str(), get(p, k + "state_after").c_str(), g.seconds,
                    std::atof(get(p, k + "seconds").c_str()), get(p, k + "backend").c_str(),
                    get(p, k + "pending").c_str());
        g.expect(!get(p, k + "state_before").empty() && get(p, k + "state_before") != "ready",
                 std::string("wait = ") + w + ": the encoder was being generated when the call started");
        g.expect(!flag(p, k + "used"), std::string("wait = ") + w + ": the short call ran on ggml");
        g.expect(!flag(p, k + "pending"),
                 std::string("wait = ") + w + ": the short call does not report coreml_pending (it runs on ggml "
                                              "whatever the encoder's state)");
        g.expect(!get(p, k + "tokens").empty(), std::string("wait = ") + w + ": the transcript is not empty");
    }
    g.expect(get(p, "call_state_after") != "ready",
             "wait = call: the short call did not wait for the encoder (it was still not ready after the call)");
    std::printf("%s wait = none: the 15 s call ran on %s, coreml_pending=%s (encoder %s after it)\n", kTag,
                get(p, "none_full_backend").c_str(), get(p, "none_full_pending").c_str(),
                get(p, "none_state_full").c_str());
    g.expect(get(p, "none_state_full") == "ready" || (flag(p, "none_full_pending") && !flag(p, "none_full_used")),
             "wait = none: a 15 s call during generation runs on ggml with coreml_pending");
    return g.verdict("pending");
}

int mode_push_stream(Gate & g) {
    bool ok = false;
    const Payload require = g.child("push-require", ok);
    if (!ok) return g.expect(false, "the use = require push-stream child ran"), g.verdict("push-stream");
    if (const int rc = check_active(require); rc != 0) return rc < 0 ? 0 : rc;
    std::printf("%s use = require: %s segments on Core ML, %s on ggml: %s\n", kTag,
                get(require, "coreml_segments").c_str(), get(require, "ggml_segments").c_str(),
                get(require, "text").c_str());
    g.expect(std::atoi(get(require, "coreml_segments").c_str()) > 0 && get(require, "ggml_segments") == "0",
             "use = require: every push-stream segment ran on the Core ML encoder");
    const Payload automatic = g.child("push-automatic", ok);
    if (g.expect(ok, "the automatic push-stream child ran")) {
        std::printf("%s automatic: %s segments on Core ML, %s on ggml: %s\n", kTag,
                    get(automatic, "coreml_segments").c_str(), get(automatic, "ggml_segments").c_str(),
                    get(automatic, "text").c_str());
        g.expect(std::atoi(get(automatic, "ggml_segments").c_str()) > 0 && get(automatic, "coreml_segments") == "0",
                 "automatic: every push-stream segment ran on ggml, as before");
    }
    const Payload pending = g.child("push-pending", ok);
    if (g.expect(ok, "the push-stream child with the encoder being generated ran")) {
        std::printf("%s wait = call, encoder being generated: %s before the stream, %s after; the stream took "
                    "%.1f s, %s segments on Core ML, %s on ggml\n",
                    kTag, get(pending, "state_before").c_str(), get(pending, "state_after").c_str(),
                    std::atof(get(pending, "seconds").c_str()), get(pending, "coreml_segments").c_str(),
                    get(pending, "ggml_segments").c_str());
        g.expect(!get(pending, "state_before").empty() && get(pending, "state_before") != "ready",
                 "wait = call: the encoder was being generated when the stream started");
        g.expect(get(pending, "state_after") != "ready",
                 "wait = call: the stream did not wait for the encoder (it was still not ready after the stream)");
        g.expect(std::atoi(get(pending, "ggml_segments").c_str()) > 0 && get(pending, "coreml_segments") == "0",
                 "wait = call: every segment ran on ggml");
    }
    return g.verdict("push-stream");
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
            payload = serialize(run_child_kind(argv[2], argv[3], argv[4], std::atof(argv[5]), std::atof(argv[6])));
        } catch (const std::exception & e) {
            payload = std::string("error=") + one_line(e.what()) + "\n";
            rc = 3;
        }
        parakeet_test::write_payload(payload);
        return rc;
    }
    if (argc != 5 && argc != 6) {
        std::fprintf(stderr,
                     "usage: %s <gguf> <wav> <start-seconds> <seconds> "
                     "[automatic|require|padded-mel|pending|push-stream]\n",
                     argv[0]);
        return 2;
    }
    Gate g{argv[0], argv[1], argv[2], argv[3], argv[4]};
    const double start_s = std::atof(argv[3]);
    const double span_s = std::atof(argv[4]);
    const std::string mode = argc == 6 ? argv[5] : "automatic";

    // The children read the spans themselves; the parent checks they exist so
    // a bad fixture fails here, before any Engine loads.
    {
        int sample_rate = 0;
        std::string error;
        const double longest = mode == "padded-mel" || mode == "pending" ? std::max(span_s, kFullSeconds) : span_s;
        if (load_span(g.wav, start_s, longest, sample_rate, error).empty()) {
            std::fprintf(stderr, "%s FAIL: %s\n", kTag, error.c_str());
            return 1;
        }
    }
    if (mode == "automatic") return mode_automatic(g);
    if (mode == "require") return mode_require(g);
    if (mode == "padded-mel") return mode_padded_mel(g);
    if (mode == "pending") return mode_pending(g);
    if (mode == "push-stream") return mode_push_stream(g);
    std::fprintf(stderr, "%s FAIL: unknown mode %s\n", kTag, mode.c_str());
    return 2;
#endif
}
