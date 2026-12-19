#include "moss/transcribe_audio.h"
#include "moss/transcribe_coreml.h"
#include "moss/transcribe_model.h"
#include "moss/transcribe_networks.h"
#include "transcribe_coreml_window.h"

#include "mel_preprocess.h"
#include "parakeet/moss_transcribe.h"
#include "parakeet/moss_transcribe_fit.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <string>
#include <thread>
#include <atomic>
#include <vector>

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#endif

using namespace parakeet::moss::detail;

namespace {

constexpr int SKIP = 77;
constexpr int BENCH_THREADS = 8;
constexpr int RUNS = 5;
constexpr double PARITY_COSINE = 0.999;
constexpr const char * MODEL_ENV = "MOSS_TRANSCRIBE_COREML_MODEL";
// Optional: a Core ML cache directory, so a GGUF with no bundle beside it is
// benchmarked on its generated encoder.
constexpr const char * CACHE_ENV = "MOSS_TRANSCRIBE_COREML_CACHE_DIR";

// First-call mode, one process and one engine each, ggml on the explicit
// Metal backend (construction fails when Metal cannot initialize, so no run
// measures a CPU fallback); run each in a host identity from
// scripts/coreml/fresh-host.sh:
//   metal     Core ML off; one transcription.
//   generate  default options with the empty cache directory in
//             MOSS_TRANSCRIBE_COREML_CACHE_DIR; one transcription, then
//             coreml_wait() and IN_MEMORY_RUNS more on the same engine.
//   ready     wait = construct, prewarm = all into that empty cache: the
//             construction group must report the encoder ready.
//   prime     the same into a cache that may already hold the encoder, so the
//             next processes of this identity start primed.
//   cached    default options with the primed cache of this identity; one
//             transcription.
constexpr const char * FIRST_CALL_ENV = "MOSS_TRANSCRIBE_BENCH_FIRST_CALL";
constexpr const char * GGML_BACKEND = "metal";
constexpr double FIT_SECONDS = 30.0;
constexpr int IN_MEMORY_RUNS = 5;
constexpr int DEFERRED_POLL_MS = 20;

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

uint64_t directory_bytes(const std::string & dir) {
    uint64_t total = 0;
    std::error_code ec;
    for (auto it = std::filesystem::recursive_directory_iterator(dir, ec);
         !ec && it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
        if (it->is_regular_file(ec)) total += (uint64_t) it->file_size(ec);
    }
    return total;
}

std::string json_escaped(const std::string & text) {
    std::string out;
    for (char c : text) {
        if (c == '"' || c == '\\') out += '\\';
        if ((unsigned char) c >= 0x20) out += c;
    }
    return out;
}

// This process's physical footprint now and at its peak, and its maximum
// resident set, in bytes.
struct Footprint {
    uint64_t now = 0;
    uint64_t peak = 0;
    uint64_t max_rss = 0;
};

Footprint footprint() {
    Footprint f;
#if defined(__APPLE__)
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &count) == KERN_SUCCESS) {
        f.now = info.phys_footprint;
        f.peak = info.ledger_phys_footprint_peak;
    }
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage) == 0) f.max_rss = (uint64_t) usage.ru_maxrss;  // bytes on macOS
#endif
    return f;
}

// The longest time the encoder reported deferred(memory), sampled from its
// status while the process runs.
class DeferredSampler {
public:
    explicit DeferredSampler(const parakeet::moss::TranscribeEngine & engine)
        : engine_(engine), thread_([this] { run(); }) {}
    ~DeferredSampler() { stop(); }
    double stop() {
        if (thread_.joinable()) {
            done_ = true;
            thread_.join();
        }
        return max_ms_;
    }

private:
    void run() {
        while (!done_) {
            const std::string status = engine_.coreml_status_json();
            const size_t at = status.find("\"deferred_ms\":");
            if (at != std::string::npos) max_ms_ = std::max(max_ms_, std::atof(status.c_str() + at + 14));
            std::this_thread::sleep_for(std::chrono::milliseconds(DEFERRED_POLL_MS));
        }
    }
    const parakeet::moss::TranscribeEngine & engine_;
    std::atomic<bool> done_{false};
    double max_ms_ = 0;
    std::thread thread_;
};

std::string ms_list(const std::vector<double> & values) {
    std::string out = "[";
    for (size_t i = 0; i < values.size(); ++i) {
        char buf[32];
        std::snprintf(buf, sizeof(buf), "%s%.1f", i ? "," : "", values[i]);
        out += buf;
    }
    return out + "]";
}

// One first call as an application sees it: construction, then the first
// transcription of the WAV. Prints one JSON line: construction, first-call
// and total times, the resolved ggml device, the encoder backend of that call
// and whether the encoder was pending, the time the encoder spent deferred
// for memory, the footprint, and for the Core ML modes the time until ready,
// the cache's size, the in-memory times and the status. The fit check runs
// after the measured call, so it never initializes a backend before the cold
// start. Fails unless "metal" ran on ggml and every other mode planned the
// generated route without memory-degrade and became ready.
int first_call(const std::string & mode, const std::string & model_path, const std::vector<float> & audio) {
    const bool metal = mode == "metal";
    const bool generate = mode == "generate";
    const bool construct_ready = mode == "ready" || mode == "prime";
    const bool cached = mode == "cached";
    if (!metal && !generate && !construct_ready && !cached) {
        std::fprintf(stderr, "%s must be metal, generate, ready, prime or cached\n", FIRST_CALL_ENV);
        return 2;
    }
    parakeet::moss::TranscribeOptions options;
    options.model_path = model_path;
    options.n_threads = BENCH_THREADS;
    options.use_gpu = true;
    options.backend = GGML_BACKEND;
    std::string cache;
    if (metal) {
        options.coreml.use = parakeet::CoremlOptions::Use::off;
    } else {
        const char * dir = std::getenv(CACHE_ENV);
        std::error_code ec;
        const bool empty = dir != nullptr && (!std::filesystem::exists(dir) || std::filesystem::is_empty(dir, ec));
        if (dir == nullptr || ((generate || mode == "ready") && !empty) || (cached && empty)) {
            std::fprintf(stderr, "%s must name an %s directory\n", CACHE_ENV, cached ? "primed" : "empty");
            return 2;
        }
        cache = dir;
        options.coreml.cache_dir = cache;
        if (construct_ready) {
            options.coreml.wait = parakeet::CoremlOptions::Wait::construct;
            options.coreml.prewarm = parakeet::CoremlOptions::Prewarm::all;
        }
    }
    const auto constructed = std::chrono::steady_clock::now();
    parakeet::moss::TranscribeEngine engine(options);
    const double construct_ms = elapsed_ms(constructed);
    DeferredSampler deferred(engine);
    const std::string device = engine.backend_name();
    std::string construction = "{}";
    double first_call_ms = 0;
    double ready_ms = -1;
    bool ready = false;
    std::vector<double> in_memory;
    parakeet::moss::TranscribeResult result;
    if (construct_ready) {
        construction = engine.coreml_construction_json();
        ready = engine.encoder_on_coreml();
        ready_ms = construct_ms;
    } else {
        const auto first = std::chrono::steady_clock::now();
        result = engine.transcribe(audio.data(), audio.size(), engine.sample_rate());
        first_call_ms = elapsed_ms(first);
        if (!metal) {
            ready = engine.coreml_wait(-1);
            ready_ms = elapsed_ms(constructed);
        }
        if (generate) {
            for (int i = 0; i < IN_MEMORY_RUNS; ++i) {
                const auto start = std::chrono::steady_clock::now();
                const parakeet::moss::TranscribeResult again =
                    engine.transcribe(audio.data(), audio.size(), engine.sample_rate());
                in_memory.push_back(elapsed_ms(start));
                if (again.encoder_backend.rfind("coreml", 0) != 0) ready = false;
            }
        }
    }
    const double deferred_ms = deferred.stop();
    const Footprint fp = footprint();
    const std::string status = metal ? std::string("{}") : engine.coreml_status_json();
    const parakeet::FitResult fit = parakeet::moss::fit_params(options, {}, FIT_SECONDS, 0);
    std::printf("{\"mode\":\"%s\",\"ggml_device\":\"%s\",\"construct_ms\":%.1f,\"first_call_ms\":%.1f,"
                "\"total_ms\":%.1f,\"encoder_backend\":\"%s\",\"coreml_pending\":%s,\"generated_tokens\":%d,"
                "\"ready_ms\":%.1f,\"in_memory_ms\":%s,\"deferred_ms\":%.1f,\"phys_footprint\":%llu,"
                "\"phys_footprint_peak\":%llu,\"max_rss\":%llu,\"cache_bytes\":%llu,\"fit_route\":\"%s\","
                "\"fit_coreml_bytes\":%llu,\"fit_disabled_reason\":\"%s\",\"construction\":%s,\"status\":%s}\n",
                mode.c_str(), json_escaped(device).c_str(), construct_ms, first_call_ms, construct_ms + first_call_ms,
                json_escaped(result.encoder_backend).c_str(), result.coreml_pending ? "true" : "false",
                result.generated_tokens, ready_ms, ms_list(in_memory).c_str(), deferred_ms,
                (unsigned long long) fp.now, (unsigned long long) fp.peak, (unsigned long long) fp.max_rss,
                (unsigned long long) (metal ? 0 : directory_bytes(cache)), json_escaped(fit.coreml.encoder_route).c_str(),
                (unsigned long long) fit.coreml.bytes, json_escaped(fit.coreml.disabled_reason).c_str(),
                construction.c_str(), status.c_str());
    if (metal) return result.encoder_backend == "ggml" ? 0 : 1;
    if (fit.coreml.encoder_route != "generate" || !fit.coreml.disabled_reason.empty()) {
        std::fprintf(stderr, "fit does not plan the generated encoder (route %s, disabled '%s')\n",
                     fit.coreml.encoder_route.c_str(), fit.coreml.disabled_reason.c_str());
        return 1;
    }
    const bool generated = status.find("\"route\":\"generated\"") != std::string::npos ||
                           status.find("\"route\":\"cached\"") != std::string::npos;
    const bool group_ready = !construct_ready || construction.find("\"success\":true") != std::string::npos;
    if (!ready || !generated || !group_ready) {
        std::fprintf(stderr, "the generated encoder did not become ready (ready %d, generated %d, group %d)\n",
                     (int) ready, (int) generated, (int) group_ready);
        return 1;
    }
    return 0;
}

double median_ms(const std::function<void()> & run) {
    run();
    std::vector<double> times;
    for (int i = 0; i < RUNS; ++i) {
        const auto start = std::chrono::steady_clock::now();
        run();
        times.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

double cosine(const std::vector<float> & a, const std::vector<float> & b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

std::vector<float> read_wav(const std::string & path) {
    std::vector<float> pcm;
    int rate = 0;
    parakeet::load_wav_mono_f32(path, pcm, rate);
    return pcm;
}

} // namespace

// Without MOSS_TRANSCRIBE_BENCH_FIRST_CALL: one warm 30 s window, ggml on the
// explicit Metal backend against the Core ML encoder (the adjacent bundle, or the encoder
// generated into MOSS_TRANSCRIBE_COREML_CACHE_DIR), median of 5 after a
// warm-up, as a markdown row.
int main(int argc, char ** argv) {
#ifndef PARAKEET_USE_COREML
    std::printf("SKIP: built without PARAKEET_COREML\n");
    return SKIP;
#endif
    const char * model_path = std::getenv(MODEL_ENV);
    if (model_path == nullptr || argc < 2) {
        std::printf("SKIP: set %s and pass a 16 kHz WAV\n", MODEL_ENV);
        return SKIP;
    }
    if (const char * mode = std::getenv(FIRST_CALL_ENV)) {
        try {
            return first_call(mode, model_path, read_wav(argv[1]));
        } catch (const std::exception & e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    TranscribeModel model(model_path, true, BENCH_THREADS, GGML_BACKEND);
    const TranscribeConfig & config = model.config();
    const char * cache_dir = std::getenv(CACHE_ENV);
    const auto sidecar = moss_transcribe_coreml::ready_encoder(model_path, config, cache_dir ? cache_dir : "");
    const parakeet::EncoderRoute route = sidecar->acquire();
    const std::vector<float> audio = read_wav(argv[1]);
    const size_t count = std::min(audio.size(), (size_t) config.audio.chunk_samples);
    const TranscribeMel mel(config.audio, read_mel_filters(model));
    const std::vector<float> window = mel.chunk(audio.data(), count);
    const int tokens = transcribe_chunk_tokens(config, count);
    std::vector<float> reference;
    std::vector<float> rows;
    const double ggml_ms = median_ms([&] { reference = encode_audio_chunk(model, window, tokens, false).embeddings; });
    bool predicted = true;
    const double coreml_ms = median_ms([&] {
        predicted = moss_transcribe_coreml::encode_window(route, config, window, rows) && predicted;
    });
    rows.resize(reference.size());
    const double agreement = predicted ? cosine(rows, reference) : 0.0;
    std::printf("| stage | workload | ggml device | ggml | Core ML | speedup | agreement | placement |\n");
    std::printf("|---|---|---|---:|---:|---:|---:|---|\n");
    std::printf("| MOSS-Transcribe encoder | one 30 s window | %s | %.1f ms | %.1f ms | %.2fx | %.6f | %s |\n",
                model.backend_name(), ggml_ms, coreml_ms, ggml_ms / coreml_ms, agreement,
                route.coreml_label().c_str());
    return agreement >= PARITY_COSINE ? 0 : 1;
}
