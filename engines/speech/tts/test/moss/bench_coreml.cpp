#include "moss/codec.h"
#include "moss/coreml_generation.h"
#include "moss/coreml_sidecar.h"
#include "moss/sfx_coreml.h"
#include "moss/sfx_model.h"
#include "moss/sfx_networks.h"
#include "moss/sfx_request.h"
#include "moss/sfx_sampler.h"
#include "moss/sfx_tokenizer.h"
#include "moss/speech_tokenizer.h"

#include "../test_env_portable.h"
#include "../../../coreml/third_party/nlohmann/json.hpp"

#if defined(__APPLE__)
#include <mach/mach.h>
#include <sys/resource.h>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

using namespace tts_cpp::moss::detail;

namespace {

constexpr int SKIP = 77;
constexpr int BENCH_THREADS = 8;
constexpr int RUNS = 5;
constexpr double PARITY_COSINE = 0.999;
constexpr uint32_t SEED = 7;
constexpr int VAE_FRAMES_KEPT = 1500;
constexpr int CODEC_FRAMES = 250;
constexpr int CODEC_CODEBOOK = 1024;
constexpr int CODEC_STREAM_CHUNK_FRAMES = 25;
constexpr float PROBE_SIGMA = 0.9f;
constexpr const char * SFX_PROMPT = "Heavy rain falling on a tin roof with distant thunder. duration: 10.0s";
constexpr const char * SPEECH_CODEC_ENV = "MOSS_SPEECH_COREML_CODEC";
constexpr const char * SFX_MODEL_ENV = "MOSS_SFX_COREML_MODEL";
constexpr const char * CODEC_DECODER_ENV = "MOSS_CODEC_COREML_DECODER";
constexpr const char * GENERATE_CACHE_ENV = "MOSS_BENCH_GENERATE_CACHE";
constexpr const char * GENERATED_LABEL = "coreml-gpu";

int failures = 0;

struct Row {
    std::string stage;
    std::string workload;
    double ggml_ms = 0;
    double coreml_ms = 0;
    double agreement = 0;
    std::string label;
};

std::vector<Row> rows;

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
    if (a.size() != b.size() || a.empty()) {
        return -2.0;
    }
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += (double) a[i] * b[i];
        na += (double) a[i] * a[i];
        nb += (double) b[i] * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

double code_agreement(const std::vector<int32_t> & a, const std::vector<int32_t> & b) {
    size_t same = 0;
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) {
        same += a[i] == b[i] ? 1 : 0;
    }
    return a.size() == b.size() && !a.empty() ? (double) same / (double) a.size() : 0.0;
}

void gate(const Row & row, double floor) {
    rows.push_back(row);
    if (row.agreement < floor) {
        std::fprintf(stderr, "FAIL: %s %s agreement %.6f below %.3f\n", row.stage.c_str(), row.workload.c_str(),
                     row.agreement, floor);
        failures++;
    }
}

void set_env(const char * name) {
    setenv(name, "1", 1);
}

void clear_env(const char * name) {
    unsetenv(name);
}

std::vector<float> speech_like(size_t samples) {
    std::mt19937 rng(SEED);
    std::normal_distribution<float> noise(0.0f, 0.05f);
    std::vector<float> pcm(samples);
    for (size_t i = 0; i < samples; ++i) {
        pcm[i] = 0.3f * std::sin(0.03f * (float) i) * std::sin(0.0004f * (float) i) + noise(rng);
    }
    return pcm;
}

void bench_tokenizer_segment(SpeechTokenizer & coreml, SpeechTokenizer & ggml, size_t samples,
                             const std::string & workload) {
    const std::vector<float> pcm = speech_like(samples);
    Row row{"speech tokenizer", workload};
    std::vector<int32_t> fast;
    std::vector<int32_t> reference;
    row.coreml_ms = median_ms([&] { fast = coreml.encode(pcm); });
    row.ggml_ms = median_ms([&] { reference = ggml.encode(pcm); });
    coreml.begin_run();
    coreml.encode(pcm);
    row.label = coreml.run_backend();
    row.agreement = code_agreement(fast, reference);
    rows.push_back(row);
}

void bench_tokenizer(const std::string & codec_path) {
    set_env(COREML_STRICT_ENV);
    SpeechTokenizer coreml(codec_path, {"", true}, BENCH_THREADS);
    clear_env(COREML_STRICT_ENV);
    set_env(COREML_DISABLE_ENV);
    SpeechTokenizer ggml(codec_path, {"", true}, BENCH_THREADS);
    clear_env(COREML_DISABLE_ENV);
    bench_tokenizer_segment(coreml, ggml, (size_t) coreml.config().chunk_samples, "30 s segment");
}

void bench_dit(SfxModel & model, const std::string & model_path) {
    auto sidecar = open_sfx_dit_sidecar(model_path, model.config(), {});
    if (!sidecar) {
        std::fprintf(stderr, "FAIL: no DiT sidecar\n");
        failures++;
        return;
    }
    const SfxConfig & config = model.config();
    const SfxTokenizer tokenizer(model);
    const std::vector<float> context = encode_text(model, tokenizer.encode(SFX_PROMPT));
    const std::vector<float> latents = gaussian_noise((size_t) config.latent_frames() * config.dit.in_channels, SEED);
    const float timestep = PROBE_SIGMA * (float) config.train_timesteps;
    const std::vector<float> sinusoid = timestep_sinusoid(timestep, config.dit.freq_dim);
    SfxDitSession session(model, config.latent_frames());
    Row row{"SoundEffect DiT", "one velocity, 30 s latent"};
    std::vector<float> fast;
    std::vector<float> reference;
    row.ggml_ms = median_ms([&] { reference = session.velocity(latents, timestep, context); });
    row.coreml_ms = median_ms([&] { sidecar->velocity(latents, sinusoid, context, fast); });
    row.label = sidecar->label();
    row.agreement = cosine(fast, reference);
    gate(row, PARITY_COSINE);
}

void bench_vae(SfxModel & model, const std::string & model_path) {
    auto sidecar = open_sfx_vae_sidecar(model_path, model.config(), {});
    if (!sidecar) {
        std::fprintf(stderr, "FAIL: no VAE sidecar\n");
        failures++;
        return;
    }
    const SfxConfig & config = model.config();
    const int frames = config.latent_frames();
    const std::vector<float> latents = gaussian_noise((size_t) frames * config.vae.latent_dim, SEED);
    Row row{"SoundEffect VAE", "decode 30 s"};
    std::vector<float> fast;
    std::vector<float> reference;
    row.ggml_ms = median_ms([&] {
        reference = decode_latents(model, latents, frames, VAE_FRAMES_KEPT, SFX_DECODE_WINDOW_FRAMES, {});
    });
    row.coreml_ms = median_ms([&] {
        decode_latents_on_sidecar(*sidecar, config.vae, latents, frames, VAE_FRAMES_KEPT, {}, fast);
    });
    row.label = sidecar->label();
    row.agreement = cosine(fast, reference);
    gate(row, PARITY_COSINE);
}

void bench_sound_effect(const std::string & model_path) {
    SfxModel model(model_path, {"", true}, BENCH_THREADS);
    bench_dit(model, model_path);
    bench_vae(model, model_path);
}

std::vector<int32_t> random_codes(int frames, int channels) {
    std::mt19937 rng(SEED);
    std::uniform_int_distribution<int32_t> draw(0, CODEC_CODEBOOK - 1);
    std::vector<int32_t> codes((size_t) frames * channels);
    for (int32_t & code : codes) {
        code = draw(rng);
    }
    return codes;
}

std::vector<float> stream_decode(Codec & codec, const std::vector<int32_t> & codes, int chunk_frames) {
    const int channels = codec.num_quantizers();
    const int frames = (int) (codes.size() / (size_t) channels);
    std::vector<float> pcm;
    codec.begin_decode_stream(0, chunk_frames);
    for (int first = 0; first < frames; first += chunk_frames) {
        const int count = std::min(chunk_frames, frames - first);
        const std::vector<float> piece = codec.decode_stream(std::vector<int32_t>(
                codes.begin() + (std::ptrdiff_t) first * channels, codes.begin() + (std::ptrdiff_t) (first + count) * channels));
        pcm.insert(pcm.end(), piece.begin(), piece.end());
    }
    return pcm;
}

void bench_codec_stream(Codec & coreml, Codec & ggml, const std::vector<int32_t> & codes) {
    Row row{"TTS codec decoder", "stream 20 s in 25-frame chunks"};
    std::vector<float> fast;
    std::vector<float> reference;
    row.coreml_ms = median_ms([&] { fast = stream_decode(coreml, codes, CODEC_STREAM_CHUNK_FRAMES); });
    row.ggml_ms = median_ms([&] { reference = stream_decode(ggml, codes, CODEC_STREAM_CHUNK_FRAMES); });
    coreml.begin_run();
    stream_decode(coreml, codes, CODEC_STREAM_CHUNK_FRAMES);
    row.label = coreml.run_backend();
    row.agreement = cosine(fast, reference);
    gate(row, PARITY_COSINE);
}

void bench_codec(const std::string & decoder_path) {
    set_env(COREML_STRICT_ENV);
    Codec coreml(decoder_path, {"", true}, BENCH_THREADS);
    clear_env(COREML_STRICT_ENV);
    set_env(COREML_DISABLE_ENV);
    Codec ggml(decoder_path, {"", true}, BENCH_THREADS);
    clear_env(COREML_DISABLE_ENV);
    bench_codec_stream(coreml, ggml, random_codes(CODEC_FRAMES, coreml.num_quantizers()));
}

// ---- generated route --------------------------------------------------------
//
// With MOSS_BENCH_GENERATE_CACHE set to an empty directory, each stage given
// also runs through the generated route the way an application sees it:
// default options with that cache, so the first call runs while the sidecar
// is generated, compiled, loaded and warmed in the background. Run it in a
// fresh host identity (scripts/coreml/fresh-host.sh) for a cold Neural Engine
// and GPU cache. Per stage it reports Metal (Core ML off; first and median
// sample), the cold first call, the time from construction until the stage is
// ready, and the warm Core ML median, and it fails unless the route is
// `generate`, fit keeps Core ML (no memory-degrade), the first call fell back
// to ggml while pending and the warm calls ran on the generated model.

struct GeneratedRow {
    std::string stage;
    double metal_first_ms = 0;
    double metal_ms = 0;
    double cold_first_ms = 0;
    double ready_ms = 0;
    double warm_ms = 0;
    double agreement = 0;
    std::string first_label;
    std::string warm_label;
};

std::vector<GeneratedRow> generated_rows;

double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
}

// The first (cold) sample and the median of RUNS further samples.
std::pair<double, double> first_and_median_ms(const std::function<void()> & run) {
    const auto start = std::chrono::steady_clock::now();
    run();
    const double first = elapsed_ms(start);
    std::vector<double> times;
    for (int i = 0; i < RUNS; ++i) {
        const auto t = std::chrono::steady_clock::now();
        run();
        times.push_back(elapsed_ms(t));
    }
    std::sort(times.begin(), times.end());
    return {first, times[times.size() / 2]};
}

void expect(bool condition, const std::string & what) {
    if (!condition) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        failures++;
    }
}

std::string stage_route(const CoremlStage & stage) {
    const auto status = nlohmann::json::parse(stage.status());
    return status.contains("stages") && !status["stages"].empty() ? status["stages"][0].value("route", "")
                                                                  : std::string();
}

tts_cpp::CoremlOptions generated_options(const std::string & cache) {
    tts_cpp::CoremlOptions options;
    options.cache_dir = cache;
    return options;
}

void bench_generated_tokenizer(const std::string & codec_path, const std::string & cache) {
    const auto options = generated_options(cache);
    const auto route = plan_generated_route(GeneratedStage::speech_tokenizer, codec_path, options);
    expect(route.route == "generate", "speech tokenizer: route " + route.route + " (" + route.state + ")");
    tts_cpp::CoremlOptions off;
    off.use = tts_cpp::CoremlOptions::Use::off;
    SpeechTokenizer ggml(codec_path, {"", true}, BENCH_THREADS, AttentionLayout::Automatic, off);
    const std::vector<float> pcm = speech_like((size_t) ggml.config().chunk_samples);
    GeneratedRow row{"speech tokenizer, 30 s segment"};
    std::vector<int32_t> reference;
    std::tie(row.metal_first_ms, row.metal_ms) = first_and_median_ms([&] { reference = ggml.encode(pcm); });

    const auto constructed = std::chrono::steady_clock::now();
    SpeechTokenizer generated(codec_path, {"", true}, BENCH_THREADS, AttentionLayout::Automatic, options);
    generated.begin_run();
    const auto first = std::chrono::steady_clock::now();
    generated.encode(pcm);
    row.cold_first_ms = elapsed_ms(first);
    row.first_label = generated.run_backend();
    expect(row.first_label == GGML_STAGE_BACKEND && generated.run_pending(),
           "speech tokenizer: the cold first call falls back to ggml while pending (" + row.first_label + ")");
    expect(generated.coreml().wait(-1, nullptr), "speech tokenizer: the generated stage becomes ready");
    row.ready_ms = elapsed_ms(constructed);
    expect(stage_route(generated.coreml()) == "generated", "speech tokenizer: the stage was generated");
    std::vector<int32_t> fast;
    std::tie(std::ignore, row.warm_ms) = first_and_median_ms([&] {
        generated.begin_run();
        fast = generated.encode(pcm);
    });
    row.warm_label = generated.run_backend();
    expect(row.warm_label == GENERATED_LABEL, "speech tokenizer: warm calls run on the generated model");
    row.agreement = code_agreement(fast, reference);
    generated_rows.push_back(row);
}

void bench_generated_vae(const std::string & model_path, const std::string & cache) {
    const tts_cpp::CoremlOptions options = generated_options(cache);
    // The VAE's fit decision as SoundEffect fit_params makes it (no memory
    // budget, room to spare); the stage GGUF alone has no DiT to estimate.
    const auto fit = sfx_vae_coreml_fit(model_path, options, 0, std::numeric_limits<uint64_t>::max() / 2, 0);
    expect(fit.route == "generate" && fit.validated && fit.fits && fit.disabled_reason.empty(),
           "SoundEffect VAE: fit plans generation without memory-degrade (route " + fit.route + ", '" +
               fit.disabled_reason + "')");

    SfxModel model(model_path, {"", true}, BENCH_THREADS);
    const SfxConfig & config = model.config();
    const int frames = config.latent_frames();
    const std::vector<float> latents = gaussian_noise((size_t) frames * config.vae.latent_dim, SEED);
    GeneratedRow row{"SoundEffect VAE, decode 30 s"};
    std::vector<float> reference;
    const auto decode = [&](const StageCall & call, std::string & label) {
        auto sidecar = sfx_vae_sidecar(call.model);
        StageBackends backends;
        auto pcm = decode_sfx_latents(model, sidecar, false, backends, latents, frames, VAE_FRAMES_KEPT,
                                      SFX_DECODE_WINDOW_FRAMES, {});
        label = backends.summary();
        return pcm;
    };
    std::string label;
    std::tie(row.metal_first_ms, row.metal_ms) = first_and_median_ms([&] { reference = decode({}, label); });

    // As SoundEffectEngine builds it: one acquisition per request, at entry.
    const auto constructed = std::chrono::steady_clock::now();
    const auto stage = make_coreml_stage(GeneratedStage::sfx_vae, model_path, GgufSample(model_path), options,
                                         {config.vae.latent_dim, config.vae.hop_length(), frames}, std::nullopt);
    const auto first = std::chrono::steady_clock::now();
    const StageCall cold = stage->acquire(nullptr, sfx_vae_acquire_budget(VAE_FRAMES_KEPT));
    decode(cold, row.first_label);
    row.cold_first_ms = elapsed_ms(first);
    expect(!cold.model && cold.pending,
           "SoundEffect VAE: the cold first request falls back to ggml while pending (" + row.first_label + ")");
    expect(stage->wait(-1, nullptr), "SoundEffect VAE: the generated stage becomes ready");
    row.ready_ms = elapsed_ms(constructed);
    expect(stage_route(*stage) == "generated", "SoundEffect VAE: the stage was generated");
    std::vector<float> fast;
    std::tie(std::ignore, row.warm_ms) =
        first_and_median_ms([&] {
            fast = decode(stage->acquire(nullptr, sfx_vae_acquire_budget(VAE_FRAMES_KEPT)), row.warm_label);
        });
    expect(row.warm_label == GENERATED_LABEL, "SoundEffect VAE: warm requests decode on the generated model");
    row.agreement = cosine(fast, reference);
    generated_rows.push_back(row);
}

// ---- one sample per process ------------------------------------------------
//
// MOSS_BENCH_SAMPLE=<config> with one stage's GGUF (MOSS_SPEECH_COREML_CODEC
// or MOSS_SFX_COREML_MODEL) and MOSS_BENCH_CACHE runs one configuration of
// the Core ML benchmark protocol in this process and prints one line,
// "sample: {json}". scripts/bench-moss-coreml.py runs each configuration in
// fresh processes (fresh host identities for the cold ones) and aggregates
// the samples. A unit is one full tokenizer segment, or one 30 s VAE decode
// acquired the way SoundEffectEngine acquires it (its estimated ggml time as
// the bounded wait's deadline). Configurations:
//   metal   Core ML off; the first unit.
//   cold    default options on an empty cache; the first unit (ggml while
//           the sidecar is generated).
//   ready   prewarm = all, wait = construct; construction time, and whether
//           the construction group reported the stage ready.
//   prime   as ready, on the cache the cached samples then use.
//   cached  default options on the primed cache; the first unit.
//   warm    default options on the primed cache, after coreml_wait(); RUNS
//           units (in-memory-ready).
//   bundle  as warm, on a bundle next to the GGUF (the exporter's fp16
//           export); RUNS units.

constexpr const char * SAMPLE_ENV = "MOSS_BENCH_SAMPLE";
constexpr const char * SAMPLE_CACHE_ENV = "MOSS_BENCH_CACHE";

struct Unit {
    std::string label;
    bool pending = false;
};

struct Sampled {
    nlohmann::json out = nlohmann::json::object();
    void time(const char * key, const std::function<void()> & run) {
        const auto start = std::chrono::steady_clock::now();
        run();
        out[key] = elapsed_ms(start);
    }
};

// This process's peak phys_footprint and maximum resident size in bytes; 0
// off macOS.
uint64_t peak_footprint() {
#if defined(__APPLE__)
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &info, &count) != KERN_SUCCESS) return 0;
    return info.ledger_phys_footprint_peak;
#else
    return 0;
#endif
}

uint64_t max_rss() {
#if defined(__APPLE__)
    struct rusage usage{};
    getrusage(RUSAGE_SELF, &usage);
    return (uint64_t) usage.ru_maxrss;  // bytes on macOS
#else
    return 0;
#endif
}

uint64_t directory_bytes(const std::string & dir) {
    namespace fs = std::filesystem;
    uint64_t total = 0;
    std::error_code ec;
    for (auto it = fs::recursive_directory_iterator(dir, ec); !ec && it != fs::recursive_directory_iterator();
         it.increment(ec)) {
        if (it->is_regular_file(ec)) total += it->file_size(ec);
    }
    return total;
}

tts_cpp::CoremlOptions sample_options(const std::string & config, const std::string & cache) {
    tts_cpp::CoremlOptions options;
    options.cache_dir = cache;
    if (config == "metal") options.use = tts_cpp::CoremlOptions::Use::off;
    if (config == "ready" || config == "prime") {
        options.prewarm = tts_cpp::CoremlOptions::Prewarm::all;
        options.wait = tts_cpp::CoremlOptions::Wait::construct;
    }
    return options;
}

// Records the stage's route, state and construction group, then the units
// the configuration runs.
template <class RunUnit>
void sample_stage(const std::string & config, Sampled & s, CoremlStage & stage, RunUnit run_unit) {
    const auto status = nlohmann::json::parse(stage.status());
    if (status.contains("stages") && !status["stages"].empty()) {
        s.out["route"] = status["stages"][0].value("route", "");
    }
    const auto group = nlohmann::json::parse(stage.construction_json());
    bool all_ready = group.value("success", false);
    for (const auto & slot : group.value("slots", nlohmann::json::array())) {
        all_ready = all_ready && slot.value("state", "") == "ready";
    }
    s.out["construction_ready"] = all_ready && stage.ready();
    if (config == "ready" || config == "prime") return;
    if (config == "warm" || config == "bundle") {
        s.out["waited_ready"] = stage.wait(-1, nullptr);
        std::vector<double> times;
        Unit unit;
        for (int i = 0; i <= RUNS; ++i) {
            const auto start = std::chrono::steady_clock::now();
            unit = run_unit();
            if (i > 0) times.push_back(elapsed_ms(start));  // the first warms the call path
        }
        s.out["samples_ms"] = times;
        s.out["label"] = unit.label;
        return;
    }
    Unit unit;
    s.time("first_ms", [&] { unit = run_unit(); });
    s.out["label"] = unit.label;
    s.out["pending"] = unit.pending;
}

void sample_tokenizer(const std::string & config, const std::string & path, const std::string & cache, Sampled & s) {
    s.out["stage"] = "speech tokenizer, 30 s segment";
    std::unique_ptr<SpeechTokenizer> tokenizer;
    s.time("construct_ms", [&] {
        tokenizer = std::make_unique<SpeechTokenizer>(path, BackendRequest{"", true}, BENCH_THREADS,
                                                      AttentionLayout::Automatic, sample_options(config, cache));
    });
    const std::vector<float> pcm = speech_like((size_t) tokenizer->config().chunk_samples);
    sample_stage(config, s, tokenizer->coreml(), [&] {
        tokenizer->begin_run();
        tokenizer->encode(pcm);
        return Unit{tokenizer->run_backend(), tokenizer->run_pending()};
    });
}

void sample_vae(const std::string & config, const std::string & path, const std::string & cache, Sampled & s) {
    s.out["stage"] = "SoundEffect VAE, decode 30 s";
    const auto options = sample_options(config, cache);
    const auto fit = sfx_vae_coreml_fit(path, options, 0, std::numeric_limits<uint64_t>::max() / 2, 0);
    s.out["fit_route"] = fit.route;
    s.out["fit_disabled_reason"] = fit.disabled_reason;
    SfxModel model(path, {"", true}, BENCH_THREADS);
    const SfxConfig & c = model.config();
    const int frames = c.latent_frames();
    const std::vector<float> latents = gaussian_noise((size_t) frames * c.vae.latent_dim, SEED);
    std::shared_ptr<CoremlStage> stage;
    s.time("construct_ms", [&] {
        stage = make_coreml_stage(GeneratedStage::sfx_vae, path, GgufSample(path), options,
                                  {c.vae.latent_dim, c.vae.hop_length(), frames}, std::nullopt);
    });
    sample_stage(config, s, *stage, [&] {
        const StageCall call = stage->acquire(nullptr, sfx_vae_acquire_budget(VAE_FRAMES_KEPT));
        auto sidecar = sfx_vae_sidecar(call.model);
        StageBackends backends;
        decode_sfx_latents(model, sidecar, false, backends, latents, frames, VAE_FRAMES_KEPT,
                           SFX_DECODE_WINDOW_FRAMES, {});
        return Unit{backends.summary(), call.pending};
    });
}

int run_sample(const std::string & config) {
    static const std::vector<std::string> configs = {"metal", "cold", "ready", "prime", "cached", "warm", "bundle"};
    if (std::find(configs.begin(), configs.end(), config) == configs.end()) {
        std::fprintf(stderr, "%s: unknown configuration %s\n", SAMPLE_ENV, config.c_str());
        return 2;
    }
    const char * cache = std::getenv(SAMPLE_CACHE_ENV);
    const char * tokenizer = std::getenv(SPEECH_CODEC_ENV);
    const char * vae = std::getenv(SFX_MODEL_ENV);
    if (cache == nullptr || (tokenizer == nullptr) == (vae == nullptr)) {
        std::fprintf(stderr, "set %s and exactly one of %s and %s\n", SAMPLE_CACHE_ENV, SPEECH_CODEC_ENV,
                     SFX_MODEL_ENV);
        return 2;
    }
    Sampled s;
    s.out["config"] = config;
    if (tokenizer) {
        sample_tokenizer(config, tokenizer, cache, s);
    } else {
        sample_vae(config, vae, cache, s);
    }
    s.out["peak_footprint"] = peak_footprint();
    s.out["max_rss"] = max_rss();
    s.out["cache_bytes"] = directory_bytes(cache);
    std::printf("sample: %s\n", s.out.dump().c_str());
    std::fflush(stdout);
    return 0;
}

void print_generated_table() {
    if (generated_rows.empty()) {
        return;
    }
    std::printf("\n| stage (generated route) | Metal first | Metal | cold first call | to ready | warm Core ML | "
                "warm speedup | agreement | first / warm |\n");
    std::printf("|---|---:|---:|---:|---:|---:|---:|---:|---|\n");
    for (const GeneratedRow & row : generated_rows) {
        std::printf("| %s | %.1f ms | %.1f ms | %.1f ms | %.1f ms | %.1f ms | %.2fx | %.6f | %s / %s |\n",
                    row.stage.c_str(), row.metal_first_ms, row.metal_ms, row.cold_first_ms, row.ready_ms,
                    row.warm_ms, row.metal_ms / row.warm_ms, row.agreement, row.first_label.c_str(),
                    row.warm_label.c_str());
    }
}

void print_table() {
    std::printf("| stage | workload | ggml GPU | Core ML | speedup | agreement | placement |\n");
    std::printf("|---|---|---:|---:|---:|---:|---|\n");
    for (const Row & row : rows) {
        std::printf("| %s | %s | %.1f ms | %.1f ms | %.2fx | %.6f | %s |\n", row.stage.c_str(), row.workload.c_str(),
                    row.ggml_ms, row.coreml_ms, row.ggml_ms / row.coreml_ms, row.agreement, row.label.c_str());
    }
}

bool run_stage(const char * env, const std::function<void(const std::string &)> & bench) {
    const char * path = std::getenv(env);
    if (path == nullptr) {
        return false;
    }
    bench(path);
    return true;
}

} // namespace

int main() {
#ifndef TTS_CPP_USE_COREML
    std::printf("SKIP: built without TTS_CPP_COREML\n");
    return SKIP;
#endif
    if (const char * config = std::getenv(SAMPLE_ENV)) {
        try {
            return run_sample(config);
        } catch (const std::exception & e) {
            std::fprintf(stderr, "%s\n", e.what());
            return 1;
        }
    }
    bool ran = false;
    try {
        if (const char * cache = std::getenv(GENERATE_CACHE_ENV)) {
            // The generated route only: the adjacent-bundle benches need
            // exported sidecars this mode does not use.
            namespace fs = std::filesystem;
            std::error_code ec;
            if (fs::exists(cache) && !fs::is_empty(cache, ec)) {
                std::fprintf(stderr, "%s must name an empty directory\n", GENERATE_CACHE_ENV);
                return 2;
            }
            ran = run_stage(SPEECH_CODEC_ENV, [&](const std::string & path) {
                      bench_generated_tokenizer(path, (fs::path(cache) / "tokenizer").string());
                  }) || ran;
            ran = run_stage(SFX_MODEL_ENV, [&](const std::string & path) {
                      bench_generated_vae(path, (fs::path(cache) / "vae").string());
                  }) || ran;
        } else {
            ran = run_stage(SPEECH_CODEC_ENV, bench_tokenizer) || ran;
            ran = run_stage(SFX_MODEL_ENV, bench_sound_effect) || ran;
            ran = run_stage(CODEC_DECODER_ENV, bench_codec) || ran;
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    if (!ran) {
        std::printf("SKIP: set %s, %s or %s\n", SPEECH_CODEC_ENV, SFX_MODEL_ENV, CODEC_DECODER_ENV);
        return SKIP;
    }
    print_table();
    print_generated_table();
    return failures == 0 ? 0 : 1;
}
