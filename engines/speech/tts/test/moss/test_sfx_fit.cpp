#include "sfx_fixtures.h"
#include "tts-cpp/moss/sound_effect_fit.h"
#include "moss/sfx_model.h"
#include "moss/sfx_networks.h"
#include "moss/sfx_dit_cache.h"
#include "moss/sfx_request.h"
#include "moss/coreml_sidecar.h"
#include "../test_env_portable.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace moss_sfx_fixtures;
using namespace tts_cpp;

namespace {
constexpr uint32_t MODEL_SEED = 47;
constexpr double SHORT_SECONDS = 0.1;
constexpr double LONG_SECONDS = 0.2;
constexpr int VAE_PEAK_DECODER_DIM = 128;
constexpr float VAE_PEAK_WEIGHT_SCALE = 0.01f;
constexpr int GUIDED_CONTEXTS = 2;
constexpr int REPEATED_REQUESTS = 2;
int failures = 0;

void check(bool condition, const char * label) {
    if (!condition) { std::fprintf(stderr, "FAIL: %s\n", label); ++failures; }
}

struct Model {
    explicit Model(int decoder_dim = DECODER_DIM, float vae_scale = 1.0f)
        : path(write_sfx_model(
              "sfx-fit", MODEL_SEED, [](gguf_context *) {}, {}, {}, 1, DIT_EMBD, DIT_HEADS, decoder_dim, vae_scale)) {}
    std::filesystem::path path;
    ~Model() { std::filesystem::remove(path); }
    moss::SoundEffectOptions options() const {
        moss::SoundEffectOptions options;
        options.model_path = path.string();
        options.n_threads = 1;
        return options;
    }
};

moss::SoundEffectRequest request(double seconds = SHORT_SECONDS) {
    moss::SoundEffectRequest result;
    result.prompt = "rain";
    result.seconds = seconds;
    return result;
}

void strip_weights(const std::filesystem::path & path) {
    ggml_context * metadata = nullptr;
    auto * file = gguf_init_from_file(path.string().c_str(), {true, &metadata});
    const auto bytes = gguf_get_meta_size(file);
    ggml_free(metadata);
    gguf_free(file);
    std::filesystem::resize_file(path, bytes);
}

void test_weightless() {
    Model model;
    const auto full = moss::fit_params(model.options(), request(), 0);
    check(full.status == FitStatus::Success, "small CPU projection fits");
    check(full.model_variant == "moss-sfx", "sound-effect variant");
    check(full.device_is_cpu && full.device_shares_host_memory, "CPU charges host memory");
    check(full.device.weights_bytes > 0 && full.device.lm_compute_bytes > 0, "weights and graphs measured");
    check(full.host_bytes >= ggml_graph_overhead_custom(16384, false), "graph descriptors counted");
    check(full.device.total_bytes == full.device.weights_bytes + full.device.state_bytes +
        full.device.lm_compute_bytes + full.device.codec_compute_bytes, "breakdown sums to total");
    strip_weights(model.path);
    const auto stub = moss::fit_params(model.options(), request(), 0);
    check(stub.status == full.status && stub.device.total_bytes == full.device.total_bytes,
          "metadata without a tensor payload produces the same device projection");
    check(stub.host_bytes == full.host_bytes, "weightless host projection is identical");
    check(moss::fit_params(model.options(), request(), UINT64_MAX).status == FitStatus::Failure,
          "overflowing margin cannot fit");
}

void test_workloads() {
    Model model;
    const auto short_fit = moss::fit_params(model.options(), request(), 0);
    const auto long_fit = moss::fit_params(model.options(), request(LONG_SECONDS), 0);
    check(long_fit.status == FitStatus::Success, "longer decode projects");
    check(long_fit.device.lm_compute_bytes == short_fit.device.lm_compute_bytes,
          "diffusion still covers the fixed model duration");
    check(long_fit.host_bytes >= short_fit.host_bytes, "longer output does not reduce host requirement");
    auto unguided = request();
    unguided.guidance = 1.0f;
    const auto single = moss::fit_params(model.options(), unguided, 0);
    check(single.status == FitStatus::Success && single.host_bytes <= short_fit.host_bytes,
          "unguided diffusion does not retain extra velocity copies");
    auto steps = request();
    steps.steps = STEPS + 1;
    check(moss::fit_params(model.options(), steps, 0).host_bytes >= short_fit.host_bytes,
          "step schedule is included");
}

bool same_ggml_verdict(const FitResult & a, const FitResult & b) {
    return a.status == b.status && a.fits == b.fits && a.device.total_bytes == b.device.total_bytes &&
           a.host_bytes == b.host_bytes && a.coreml.ggml_only_fits == b.coreml.ggml_only_fits &&
           b.coreml.bytes == 0;
}

// With generate = never or use = off and no prebuilt, fit is today's ggml
// verdict against free memory: a memory budget (which applies to a generated
// route only) does not change it. Runs with the kill switch cleared, so each
// policy is what decides.
void test_fit_with_generation_disabled() {
    Model model;
    const char * kill_switch = std::getenv("MOSS_COREML_DISABLE");
    const std::string saved = kill_switch ? kill_switch : "";
    unsetenv("MOSS_COREML_DISABLE");
    const auto baseline = moss::fit_params(model.options(), request(), 0);
    check(baseline.status == FitStatus::Success, "the default-options baseline fits");
    auto never = model.options();
    never.coreml.generate = CoremlOptions::Generate::never;
    never.coreml.memory_budget_bytes = 1;
    check(same_ggml_verdict(baseline, moss::fit_params(never, request(), 0)),
          "generate = never with a one-byte budget keeps the default ggml fit");
    auto off = model.options();
    off.coreml.use = CoremlOptions::Use::off;
    off.coreml.memory_budget_bytes = 1;
    check(same_ggml_verdict(baseline, moss::fit_params(off, request(), 0)),
          "use = off with a one-byte budget keeps the default ggml fit");
    auto budget = model.options();
    budget.coreml.memory_budget_bytes = 1;
    check(same_ggml_verdict(baseline, moss::fit_params(budget, request(), 0)),
          "a budget on a model with no generated route keeps the default ggml fit");
    if (kill_switch) setenv("MOSS_COREML_DISABLE", saved.c_str(), 1);
}

// The engine's memory-budget baseline is the worst-case projection with the
// options' margin, the same margin fit_params decides memory-degrade with.
void test_budget_baseline_carries_margin() {
    constexpr uint64_t MARGIN = 32ull << 20;
    Model model;
    auto options = model.options();
    options.fit_margin_bytes = 0;
    const auto bare = moss::detail::sfx_ggml_budget_baseline(options);
    options.fit_margin_bytes = MARGIN;
    const auto margined = moss::detail::sfx_ggml_budget_baseline(options);
    check(bare.ggml_bytes > 0 && margined.ggml_bytes == bare.ggml_bytes + MARGIN && margined.free_bytes > 0,
          "the budget baseline adds the options' margin to the worst case and reads free memory");
    const auto longest = moss::fit_params(options, request(LONG_SECONDS), MARGIN);
    const uint64_t required =
        longest.device.total_bytes + MARGIN + (longest.device_shares_host_memory ? longest.host_bytes : 0);
    check(margined.ggml_bytes >= required, "the worst case bounds a request's projection");
}

void test_errors() {
    Model model;
    auto invalid = request();
    invalid.seconds = std::numeric_limits<double>::quiet_NaN();
    check(moss::fit_params(model.options(), invalid, 0).reason == "invalid-arguments", "NaN duration rejected");
    invalid = request();
    invalid.seconds = LONG_SECONDS * 2;
    check(moss::fit_params(model.options(), invalid, 0).reason == "invalid-arguments", "runtime duration range reused");
    invalid = request();
    invalid.prompt = "  ";
    check(moss::fit_params(model.options(), invalid, 0).reason == "invalid-arguments", "empty cleaned prompt rejected");
    invalid = request();
    invalid.steps = -1;
    check(moss::fit_params(model.options(), invalid, 0).reason == "invalid-arguments", "negative steps rejected");
    invalid = request();
    invalid.guidance = 0.5f;
    check(moss::fit_params(model.options(), invalid, 0).reason == "invalid-arguments", "runtime guidance range reused");
    auto missing = model.options();
    missing.model_path = "/nonexistent/moss-sfx.gguf";
    check(moss::fit_params(missing, request(), 0).reason == "model-unreadable", "missing model is an error outcome");
}

void test_cache_memory() {
    Model fixture;
    strip_weights(fixture.path);
    moss::detail::SfxModel model(fixture.path.string(), {}, 1, true);
    moss::detail::SfxDitCache single(model, 1, true), guided(model, 2, true);
    const uint64_t branch = uint64_t(DIT_EMBD) * TEXT_TOKENS * 2 * sizeof(float);
    check(single.bytes() >= branch, "single-branch cache includes full-precision keys and values");
    check(guided.bytes() >= branch * 2, "guided cache includes both prompt branches");
    moss::detail::SfxDitSession one(model, FRAMES, true, 1);
    const auto first = one.measure();
    moss::detail::SfxDitSession two(model, FRAMES, true, 2);
    const auto second = two.measure();
    check(first.device_bytes > single.bytes(), "cache storage is added to graph scratch");
    check(second.device_bytes >= first.device_bytes + branch, "fit charges the second persistent branch");
    check(second.host_bytes > first.host_bytes, "fit charges retained context copies");
}

void test_explicit_backend() {
    Model model;
    auto options = model.options();
    options.backend = "cpu";
    const auto cpu = moss::fit_params(options, request(), 0);
    check(cpu.status == FitStatus::Success && cpu.device_is_cpu, "an explicit cpu backend projects on the CPU");
    options.backend = "no-such-device";
    const auto missing = moss::fit_params(options, request(), 0);
    check(missing.status == FitStatus::Error && missing.reason == "no-backend-device",
          "an unavailable explicit backend reports no-backend-device");
}

void test_generation_after_fit() {
    Model model;
    check(moss::fit_params(model.options(), request(), 0).status == FitStatus::Success, "fit before synthesis");
    moss::SoundEffectEngine engine(model.options());
    const auto audio = engine.generate(request());
    check(!audio.cancelled && audio.pcm.size() == size_t(SAMPLE_RATE * SHORT_SECONDS), "generation length unchanged");
    check(std::all_of(audio.pcm.begin(), audio.pcm.end(), [](float v) { return std::isfinite(v); }),
          "generation remains finite after metadata measurement");
}

void generate_repeated_requests(moss::SoundEffectEngine & engine) {
    for (int turn = 0; turn < REPEATED_REQUESTS; ++turn) {
        const auto audio = engine.generate(request());
        check(!audio.cancelled && audio.pcm.size() == size_t(SAMPLE_RATE * SHORT_SECONDS),
              "repeated generation preserves the requested length");
        check(std::all_of(audio.pcm.begin(), audio.pcm.end(), [](float v) { return std::isfinite(v); }),
              "repeated generation remains finite with retained VAE scratch");
    }
}

void test_retained_vae_memory() {
    Model fixture(VAE_PEAK_DECODER_DIM, VAE_PEAK_WEIGHT_SCALE);
    const auto projection = moss::fit_params(fixture.options(), request(), 0);
    check(projection.status == FitStatus::Success, "VAE-dominant workload projects");
    moss::detail::SfxModel model(fixture.path.string(), {}, 1, true);
    moss::detail::SfxDitCache cache(model, GUIDED_CONTEXTS, true);
    moss::detail::SfxDitSession session(model, FRAMES, true, GUIDED_CONTEXTS);
    const auto dit = session.measure();
    const int keep = (int(SAMPLE_RATE * SHORT_SECONDS) + HOP - 1) / HOP;
    const auto vae = moss::detail::measure_decode(model, FRAMES, keep, moss::detail::SFX_DECODE_WINDOW_FRAMES);
    check(vae.device_bytes > dit.device_bytes, "regression fixture has a larger VAE scratch peak");
    const auto compute = projection.device.lm_compute_bytes + projection.device.codec_compute_bytes;
    check(compute >= cache.bytes() + vae.device_bytes,
          "fit includes the next request's cache beside retained VAE scratch");
    moss::SoundEffectEngine engine(fixture.options());
    generate_repeated_requests(engine);
}

void test_real_model() {
    const char * path = std::getenv("MOSS_SFX_MODEL");
    if (!path || !*path) return;
    moss::SoundEffectOptions options;
    options.model_path = path;
    options.n_threads = 1;
    options.use_gpu = std::getenv("MOSS_SFX_GPU") != nullptr;
    const auto projection = moss::fit_params(options, request(8), 0);
    check(projection.status != FitStatus::Error, "real model graphs project");
    if (options.use_gpu) check(!projection.device_is_cpu, "real GPU projection uses a GPU");
    check(projection.device.weights_bytes > 0 && projection.host_bytes > 0, "real model memory measured");
    std::puts(projection.report.c_str());
}

#ifdef TTS_CPP_USE_COREML
void test_coreml_route() {
    Model model;
    const auto options = model.options();
    unsetenv("MOSS_COREML_DISABLE");
    const auto sidecar = moss::detail::sfx_dit_sidecar_path(options.model_path);
    const bool created = std::filesystem::create_directory(sidecar);
    check(moss::fit_params(options, request(), 0).reason == "coreml-memory-estimate-unavailable",
          "Core ML DiT cannot report a ggml-only fit");
    setenv("MOSS_COREML_DISABLE", "1", 1);
    check(moss::fit_params(options, request(), 0).status == FitStatus::Success,
          "disabled Core ML keeps the ggml fit verdict");
    if (created) std::filesystem::remove(sidecar);
    setenv("MOSS_COREML_DISABLE", "1", 1);
}
#endif
}

int main() {
    setenv("MOSS_COREML_DISABLE", "1", 1);
    test_weightless();
    test_workloads();
    test_fit_with_generation_disabled();
    test_budget_baseline_carries_margin();
    test_cache_memory();
    test_errors();
    test_explicit_backend();
    test_generation_after_fit();
    test_retained_vae_memory();
    test_real_model();
#ifdef TTS_CPP_USE_COREML
    test_coreml_route();
#endif
    if (!failures) std::puts("MOSS sound-effect fit tests passed");
    return failures ? 1 : 0;
}
