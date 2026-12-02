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
#include <vector>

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

// First-call mode: "metal" (Core ML off) or "generate" (default options with
// the empty cache in MOSS_TRANSCRIBE_COREML_CACHE_DIR). One process, one
// engine, one transcription of the WAV with the default request; run each
// in a fresh host identity (scripts/coreml/fresh-host.sh).
constexpr const char * FIRST_CALL_ENV = "MOSS_TRANSCRIBE_BENCH_FIRST_CALL";
constexpr double FIT_SECONDS = 30.0;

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

// The full first call as an application sees it: the engine is constructed
// with default options (wait = none, prewarm = predicted), then transcribes
// the WAV once. Prints one JSON line: construction and first-call times, the
// encoder backend of that call and whether the encoder was pending; for
// "generate" also the time until the encoder is ready, the cache's size and
// the status. Fails unless "metal" ran on ggml and "generate" planned the
// generated route without memory-degrade, became ready and wrote its cache.
int first_call(const std::string & mode, const std::string & model_path, const std::vector<float> & audio) {
    const bool generate = mode == "generate";
    if (!generate && mode != "metal") {
        std::fprintf(stderr, "%s must be metal or generate\n", FIRST_CALL_ENV);
        return 2;
    }
    parakeet::moss::TranscribeOptions options;
    options.model_path = model_path;
    options.n_threads = BENCH_THREADS;
    options.use_gpu = true;
    std::string cache;
    if (generate) {
        const char * dir = std::getenv(CACHE_ENV);
        std::error_code ec;
        if (dir == nullptr || (std::filesystem::exists(dir) && !std::filesystem::is_empty(dir, ec))) {
            std::fprintf(stderr, "%s must name an empty directory\n", CACHE_ENV);
            return 2;
        }
        cache = dir;
        options.coreml.cache_dir = cache;
    } else {
        options.coreml.use = parakeet::CoremlOptions::Use::off;
    }
    const parakeet::FitResult fit = parakeet::moss::fit_params(options, {}, FIT_SECONDS, 0);
    if (generate && (fit.coreml.encoder_route != "generate" || !fit.coreml.disabled_reason.empty())) {
        std::fprintf(stderr, "fit does not plan the generated encoder (route %s, disabled '%s')\n",
                     fit.coreml.encoder_route.c_str(), fit.coreml.disabled_reason.c_str());
        return 1;
    }
    const auto constructed = std::chrono::steady_clock::now();
    parakeet::moss::TranscribeEngine engine(options);
    const double construct_ms = elapsed_ms(constructed);
    const auto first = std::chrono::steady_clock::now();
    const parakeet::moss::TranscribeResult result = engine.transcribe(audio.data(), audio.size(), engine.sample_rate());
    const double first_call_ms = elapsed_ms(first);
    double ready_ms = -1;
    bool ready = false;
    if (generate) {
        ready = engine.coreml_wait(-1);
        ready_ms = elapsed_ms(constructed);
    }
    const std::string status = generate ? engine.coreml_status_json() : std::string("{}");
    std::printf("{\"mode\":\"%s\",\"construct_ms\":%.1f,\"first_call_ms\":%.1f,\"total_ms\":%.1f,"
                "\"encoder_backend\":\"%s\",\"coreml_pending\":%s,\"generated_tokens\":%d,\"ready_ms\":%.1f,"
                "\"cache_bytes\":%llu,\"fit_coreml_bytes\":%llu,\"fit_disabled_reason\":\"%s\",\"status\":%s}\n",
                mode.c_str(), construct_ms, first_call_ms, construct_ms + first_call_ms,
                json_escaped(result.encoder_backend).c_str(), result.coreml_pending ? "true" : "false",
                result.generated_tokens, ready_ms, (unsigned long long) (generate ? directory_bytes(cache) : 0),
                (unsigned long long) fit.coreml.bytes, json_escaped(fit.coreml.disabled_reason).c_str(),
                status.c_str());
    if (!generate) return result.encoder_backend == "ggml" ? 0 : 1;
    const bool generated = status.find("\"route\":\"generated\"") != std::string::npos;
    if (!ready || !generated) {
        std::fprintf(stderr, "the generated encoder did not become ready (ready %d, generated %d)\n", (int) ready,
                     (int) generated);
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
// GPU against the Core ML encoder (the adjacent bundle, or the encoder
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
    TranscribeModel model(model_path, true, BENCH_THREADS);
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
    std::printf("| stage | workload | ggml GPU | Core ML | speedup | agreement | placement |\n");
    std::printf("|---|---|---:|---:|---:|---:|---|\n");
    std::printf("| MOSS-Transcribe encoder | one 30 s window | %.1f ms | %.1f ms | %.2fx | %.6f | %s |\n", ggml_ms,
                coreml_ms, ggml_ms / coreml_ms, agreement, route.coreml_label().c_str());
    return agreement >= PARITY_COSINE ? 0 : 1;
}
