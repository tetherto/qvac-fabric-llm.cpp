// First, on a tiny model (every Core ML build): fit's charge for an adjacent
// sidecar and its verdicts at a memory budget, an unknown compute_units,
// coreml_prewarm after an empty construction group, and coreml_wait and
// coreml_prewarm after a cancel().
// Then the prebuilt Core ML encoder sidecar on the device: a GGUF with its
// -encoder.mlmodelc beside it (MOSS_TRANSCRIBE_COREML_MODEL), loaded through
// the engine's runtime path. Window parity against the ggml encoder, a
// transcription on the sidecar against the ggml one, use = require without a
// sidecar, and an invalid sidecar.

#include "moss/transcribe_coreml.h"
#include "moss/transcribe_fit.h"
#include "moss/transcribe_model.h"
#include "moss/transcribe_text.h"
#include "transcribe_coreml_window.h"

#include "parakeet/moss_transcribe.h"
#include "parakeet/moss_transcribe_fit.h"
#include "transcribe_fixtures.h"
#include "gguf.h"
#ifdef PARAKEET_USE_COREML
#include "coreml/parakeet-encoder.h"
#include "coreml/parakeet_coreml_sidecars.h"
#endif

#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace parakeet::moss::detail;
using namespace moss_transcribe_coreml;

namespace {

constexpr int SKIP = 77;
constexpr double WINDOW_COSINE = 0.999;
constexpr double TOKEN_COSINE = 0.99;
constexpr double TRANSCRIPT_AGREEMENT = 0.95;
constexpr int PARITY_THREADS = 8;
constexpr double SHORT_WINDOW_SECONDS = 3.0;
constexpr const char * MODEL_ENV = "MOSS_TRANSCRIBE_COREML_MODEL";
constexpr const char * GPU_ENV = "MOSS_TRANSCRIBE_GPU";
constexpr const char * STRICT_REFUSAL_PREFIX = "coreml: encoder/";
constexpr uint32_t TINY_SEED = 26493;
// How long a wait is probed while the encoder's load is held back, and when
// the hold is released during a blocking prewarm.
constexpr int64_t HELD_WAIT_MS = 300;
constexpr int64_t RELEASE_AFTER_MS = 300;
constexpr int LANE_START_POLLS = 500;

int failures = 0;

void check(bool condition, const std::string & label) {
    std::printf("%s: %s\n", condition ? "ok  " : "FAIL", label.c_str());
    if (!condition) {
        failures++;
    }
}

bool contains(const std::string & text, const std::string & needle) {
    return text.find(needle) != std::string::npos;
}

void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value);
#else
    setenv(name, value, 1);
#endif
}

void clear_env(const char * name) {
#ifdef _WIN32
    _putenv_s(name, "");
#else
    unsetenv(name);
#endif
}

std::filesystem::path scratch_dir(const char * tag) {
    const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
    const auto dir = std::filesystem::temp_directory_path() /
        ("moss-coreml-" + std::string(tag) + "-" + std::to_string(stamp));
    std::filesystem::create_directories(dir);
    return dir;
}

std::filesystem::path linked_model(const std::filesystem::path & dir, const std::string & model_path) {
    const auto link = dir / std::filesystem::path(model_path).filename();
    std::filesystem::create_symlink(std::filesystem::absolute(model_path), link);
    return link;
}

// Core ML waits for the sidecar at construction; nothing is generated.
parakeet::moss::TranscribeOptions engine_options(const std::string & model_path) {
    parakeet::moss::TranscribeOptions options;
    options.model_path = model_path;
    options.n_threads = PARITY_THREADS;
    options.use_gpu = std::getenv(GPU_ENV) != nullptr;
    options.coreml.wait = parakeet::CoremlOptions::Wait::construct;
    options.coreml.generate = parakeet::CoremlOptions::Generate::never;
    return options;
}

void check_window(TranscribeModel & model, const parakeet::EncoderRoute & route, const std::vector<float> & audio,
                  size_t samples, const std::string & label, int expected_tokens = 0) {
    const WindowParity parity = compare_window(model, route, audio, samples);
    check(parity.predicted, label + ": the sidecar predicts");
    if (expected_tokens > 0) {
        check(parity.tokens == expected_tokens,
              label + ": compares all " + std::to_string(expected_tokens) + " tokens of the window");
    }
    std::printf("%s: %d tokens, cosine %.6f, worst token %.6f\n", label.c_str(), parity.tokens, parity.whole,
                parity.worst);
    check(parity.whole >= WINDOW_COSINE, label + ": embeddings match the ggml encoder");
    check(parity.worst >= TOKEN_COSINE, label + ": every token matches the ggml encoder");
}

void test_windows(const std::string & model_path, const std::vector<float> & audio) {
    TranscribeModel model(model_path, std::getenv(GPU_ENV) != nullptr, PARITY_THREADS);
    const auto sidecar = ready_encoder(model_path, model.config());
    const parakeet::EncoderRoute route = sidecar->acquire();
    check(route.holds() && sidecar->status_json().find("\"route\":\"prebuilt\"") != std::string::npos,
          "the staged sidecar loads on the runtime and matches the model window");
    if (!route.holds()) {
        return;
    }
    const auto & audio_config = model.config().audio;
    // A whole window: the sample is repeated to 30 s, so all 375 tokens are
    // compared and none is padding.
    check_window(model, route, repeated_to(audio, (size_t) audio_config.chunk_samples),
                 (size_t) audio_config.chunk_samples, "first window", window_tokens(model.config()));
    check_window(model, route, audio, (size_t) (SHORT_WINDOW_SECONDS * audio_config.sample_rate),
                 "zero-padded window");
}

parakeet::moss::TranscribeResult transcribe(parakeet::moss::TranscribeEngine & engine,
                                            const std::vector<float> & audio) {
    return engine.transcribe(audio.data(), audio.size(), engine.sample_rate());
}

void test_transcripts(const std::string & model_path, const std::vector<float> & audio) {
    auto options = engine_options(model_path);
    options.coreml.use = parakeet::CoremlOptions::Use::require;
    parakeet::moss::TranscribeEngine coreml(options);
    const auto accelerated = transcribe(coreml, audio);
    set_env(COREML_DISABLE_ENV, "1");
    parakeet::moss::TranscribeEngine ggml(engine_options(model_path));
    const auto reference = transcribe(ggml, audio);
    clear_env(COREML_DISABLE_ENV);
    check(coreml.encoder_on_coreml() && accelerated.encoder_backend.rfind("coreml", 0) == 0 &&
              !accelerated.coreml_pending,
          "the engine encodes on the sidecar and reports its label (" + accelerated.encoder_backend + ")");
    check(!ggml.encoder_on_coreml() && reference.encoder_backend == GGML_ENCODER_BACKEND,
          "MOSS_COREML_DISABLE keeps the ggml encoder");
    std::printf("encode: Core ML %.0f ms, ggml %.0f ms\n", accelerated.encode_ms, reference.encode_ms);
    std::printf("transcript match: %s\n", accelerated.text == reference.text ? "exact" : "differs");
    TranscribeModel model(model_path, false, 1, "auto", true);
    const TranscribeTokenizer tokenizer(model);
    const double agreement = token_agreement(tokenizer.encode(accelerated.text), tokenizer.encode(reference.text));
    std::printf("greedy token prefix agreement: %.4f\n", agreement);
    check(agreement >= TRANSCRIPT_AGREEMENT, "the Core ML transcript follows the ggml one");
}

void test_strict_without_sidecar(const std::string & model_path, const std::vector<float> & audio) {
    const auto dir = scratch_dir("strict");
    const auto bare = linked_model(dir, model_path);
    set_env(COREML_STRICT_ENV, "1");
    std::string refusal;
    try {
        parakeet::moss::TranscribeEngine engine(engine_options(bare.string()));
        transcribe(engine, audio);
    } catch (const std::runtime_error & e) {
        std::printf("refused: %s\n", e.what());
        refusal = e.what();
    }
    clear_env(COREML_STRICT_ENV);
    // The runtime's refusal names the slot (stage/function) it could not
    // serve; a model or backend failure would not.
    check(contains(refusal, STRICT_REFUSAL_PREFIX),
          "MOSS_COREML_STRICT (use = require) fails a transcription without a sidecar, refused by the Core ML "
          "encoder slot");
    std::filesystem::remove_all(dir);
}

void test_invalid_sidecar(const std::string & model_path, const std::vector<float> & audio) {
    const auto dir = scratch_dir("invalid");
    const auto staged = linked_model(dir, model_path);
    std::filesystem::create_directories(transcribe_encoder_sidecar_path(staged.string()));
    parakeet::moss::TranscribeEngine engine(engine_options(staged.string()));
    check(!engine.encoder_on_coreml(), "a sidecar directory that is not a model is not attached");
    check(engine.coreml_status_json().find("\"state\":\"failed") != std::string::npos,
          "the status reports the sidecar failed");
    check(transcribe(engine, audio).encoder_backend == GGML_ENCODER_BACKEND,
          "an engine with an invalid sidecar transcribes on ggml");
    std::filesystem::remove_all(dir);
}

void test_fit_sidecar_route() {
    const auto model_path = moss_transcribe_fixtures::write_transcribe_model("moss-coreml-fit", 26493);
    ggml_context * metadata = nullptr;
    gguf_init_params gguf_params = {};
    gguf_params.no_alloc = true;
    gguf_params.ctx = &metadata;
    gguf_context * gguf = gguf_init_from_file(model_path.string().c_str(), gguf_params);
    check(gguf != nullptr && metadata != nullptr, "read MOSS fixture tensor metadata");
    uint64_t expected_encoder_params = 0;
    uint64_t adaptor_params = 0;
    if (metadata) {
        for (ggml_tensor * tensor = ggml_get_first_tensor(metadata); tensor;
             tensor = ggml_get_next_tensor(metadata, tensor)) {
            const char * name = ggml_get_name(tensor);
            if (std::strncmp(name, "enc.", 4) == 0 || std::strncmp(name, "adaptor.", 8) == 0) {
                expected_encoder_params += (uint64_t) ggml_nelements(tensor);
                if (std::strncmp(name, "adaptor.", 8) == 0) adaptor_params += (uint64_t) ggml_nelements(tensor);
            }
        }
    }
    if (gguf) gguf_free(gguf);
    if (metadata) ggml_free(metadata);
    TranscribeModel fixture_model(model_path.string(), false, 1, "auto", true);
    check(adaptor_params > 0 && fixture_model.encoder_parameters() == expected_encoder_params,
          "Core ML FP16 floor counts encoder and adaptor tensors");
    const auto sidecar = transcribe_encoder_sidecar_path(model_path.string());
    std::filesystem::create_directory(sidecar);
    parakeet::moss::TranscribeOptions options;
    options.model_path = model_path.string();
    const auto missing_weights = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(missing_weights.status == parakeet::FitStatus::Error &&
              missing_weights.reason == "coreml-memory-estimate-unavailable",
          "fit refuses a sidecar without measurable weights");
    set_env(COREML_DISABLE_ENV, "1");
    const auto plain = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(plain.status != parakeet::FitStatus::Error && plain.coreml.bytes == 0 &&
              plain.coreml.encoder_route == "none" && plain.coreml.fits == plain.fits &&
              plain.ggml_required_bytes > 0 && plain.ggml_only_fits == plain.fits,
          "disabled Core ML keeps the ggml fit verdict");
    clear_env(COREML_DISABLE_ENV);
    auto misspelled = options;
    misspelled.coreml.compute_units = "cpu_and_nae";
    const auto refused_units = parakeet::moss::fit_params(misspelled, {}, 0.02, 0);
    check(refused_units.status == parakeet::FitStatus::Error && refused_units.reason == "invalid-arguments" &&
              contains(refused_units.report, "compute_units"),
          "fit reports an unknown compute_units as invalid-arguments, naming the field");
    std::filesystem::create_directory(std::filesystem::path(sidecar) / "weights");
    {
        std::FILE * file = std::fopen((std::filesystem::path(sidecar) / "weights" / "weight.bin").string().c_str(), "wb");
        check(file != nullptr, "create Core ML weight fixture");
        if (file != nullptr) {
            const std::string weights(16, 'w');
            check(std::fwrite(weights.data(), 1, weights.size(), file) == weights.size(), "write Core ML weight fixture");
            std::fclose(file);
        }
    }
    const auto weight_path = std::filesystem::path(sidecar) / "weights" / "weight.bin";
    std::filesystem::permissions(weight_path, std::filesystem::perms::none);
    const auto unreadable = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(unreadable.status == parakeet::FitStatus::Error &&
              unreadable.reason == "coreml-memory-estimate-unavailable",
          "fit refuses a nonempty but unreadable Core ML weight file");
    std::filesystem::permissions(weight_path, std::filesystem::perms::owner_all);
    const auto routed = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(routed.status != parakeet::FitStatus::Error && routed.coreml.encoder_route == "prebuilt" &&
              routed.coreml.bytes > 0 && !routed.coreml.validated && expected_encoder_params * 2 > 16 &&
              routed.coreml.bytes >= expected_encoder_params * 2 &&
              routed.host_bytes >= plain.host_bytes + routed.coreml.bytes &&
              routed.ggml_required_bytes > 0 && routed.coreml.fits == routed.fits,
          "fit charges an adjacent Core ML encoder alongside ggml (" + routed.reason + ", " +
              routed.coreml.encoder_route + ")");
#ifdef PARAKEET_USE_COREML
    const auto metadata_path = std::filesystem::path(sidecar) / "metadata.json";
    {
        std::FILE * metadata_file = std::fopen(metadata_path.string().c_str(), "wb");
        check(metadata_file != nullptr, "create oversized Core ML metadata fixture");
        if (metadata_file != nullptr) {
            const std::string schema =
                R"({"inputSchema":[{"shape":"[1,2]","dataType":"Float32"}],"outputSchema":[{"shape":"[1,2]","dataType":"Float32"}]})";
            check(std::fwrite(schema.data(), 1, schema.size(), metadata_file) == schema.size(),
                  "write Core ML metadata schema");
            const std::string chunk(1024, ' ');
            size_t written = 0;
            for (int i = 0; i < 1025; ++i) written += std::fwrite(chunk.data(), 1, chunk.size(), metadata_file);
            check(written == 1025 * chunk.size(), "write oversized Core ML metadata padding");
            std::fclose(metadata_file);
        }
    }
    check(parakeet_coreml_declared_io_bytes(sidecar.c_str()) == 0,
          "oversized Core ML metadata is not parsed");
    const auto bounded = parakeet::moss::fit_params(options, {}, 0.02, 0);
    check(bounded.coreml.bytes == routed.coreml.bytes,
          "oversized metadata falls back to configuration-derived Core ML I/O");
    std::filesystem::remove(metadata_path);
#endif
    // A memory budget below the free memory is what both verdicts compare
    // with. At the Core ML-inclusive total both pass; one byte under, ggml
    // alone fits and the engine would run on it (memory-degrade), so the
    // effective verdict is ggml's; under the ggml-only total nothing fits.
    const uint64_t inclusive = routed.ggml_required_bytes + routed.coreml.bytes;
    auto budgeted_options = options;
    budgeted_options.coreml.memory_budget_bytes = (int64_t) inclusive;
    const auto at_budget = parakeet::moss::fit_params(budgeted_options, {}, 0.02, 0);
    check(at_budget.device_free_bytes == inclusive && at_budget.fits && at_budget.coreml.fits &&
              at_budget.ggml_only_fits && at_budget.coreml.disabled_reason.empty() &&
              at_budget.coreml.bytes == routed.coreml.bytes && at_budget.host_bytes == routed.host_bytes,
          "a budget of the Core ML-inclusive total: both verdicts pass and Core ML stays on");
    budgeted_options.coreml.memory_budget_bytes = (int64_t) inclusive - 1;
    const auto degraded = parakeet::moss::fit_params(budgeted_options, {}, 0.02, 0);
    check(degraded.device_free_bytes == inclusive - 1 && degraded.ggml_only_fits && !degraded.coreml.fits &&
              degraded.coreml.disabled_reason == "memory" && degraded.coreml.bytes == routed.coreml.bytes,
          "one byte under it: ggml-only passes, the Core ML verdict fails, Core ML is off for memory");
    check(degraded.fits && degraded.status == parakeet::FitStatus::Success &&
              degraded.host_bytes == routed.host_bytes - routed.coreml.bytes &&
              degraded.report.find("core ml: memory") != std::string::npos,
          "and the effective verdict is the ggml fallback, with no Core ML charge in host memory");
    budgeted_options.coreml.memory_budget_bytes = (int64_t) routed.ggml_required_bytes - 1;
    const auto refused = parakeet::moss::fit_params(budgeted_options, {}, 0.02, 0);
    check(!refused.fits && !refused.ggml_only_fits && !refused.coreml.fits &&
              refused.coreml.disabled_reason.empty() && refused.status == parakeet::FitStatus::Failure,
          "under the ggml-only total nothing fits and Core ML is not degraded");
    // The budget caps the device's free memory and never raises it: with a
    // budget far above the free memory and a margin twice that memory,
    // neither verdict fits.
    auto roomy = options;
    roomy.coreml.memory_budget_bytes = std::numeric_limits<int64_t>::max();
    const auto capped = parakeet::moss::fit_params(roomy, {}, 0.02, routed.device_free_bytes * 2);
    check(!capped.fits && !capped.ggml_only_fits && capped.coreml.disabled_reason.empty() &&
              capped.device_free_bytes < (uint64_t) *roomy.coreml.memory_budget_bytes,
          "a budget above the free memory does not raise it (" + capped.reason + ")");
    // Memory-degrade compares with the budget alone, as the engine does: at a
    // budget above the free memory, a margin that leaves ggml inside it and
    // the Core ML charge outside turns Core ML off, and the ggml verdict is
    // still judged against the free memory.
    const uint64_t over_free = routed.device_free_bytes * 4;
    auto over = options;
    over.coreml.memory_budget_bytes = (int64_t) over_free;
    const uint64_t to_budget = over_free - routed.ggml_required_bytes - routed.coreml.bytes / 2;
    const auto over_degraded = parakeet::moss::fit_params(over, {}, 0.02, to_budget);
    check(over_degraded.coreml.disabled_reason == "memory" && !over_degraded.fits &&
              over_degraded.device_free_bytes < over_free,
          "memory-degrade follows the budget; the verdict follows the free memory (" +
              over_degraded.coreml.disabled_reason + ", " + over_degraded.reason + ")");
    auto tight = routed;
    tight.device_free_bytes = routed.ggml_required_bytes + routed.coreml.bytes / 2;
    finish_coreml_fit(tight, plain.host_bytes, 0);
    check(tight.ggml_only_fits && !tight.coreml.fits && !tight.fits &&
              tight.status == parakeet::FitStatus::Failure,
          "Core ML charge changes the fit verdict at an intermediate capacity");
    parakeet::FitResult separate_pool;
    separate_pool.device_shares_host_memory = false;
    check(!charge_coreml_encoder(separate_pool, routed.coreml.bytes) &&
              separate_pool.status == parakeet::FitStatus::Error &&
              separate_pool.reason == "coreml-memory-estimate-unavailable",
          "measurable Core ML sidecar on a separate device pool has no fit verdict");
    const auto exhausted = parakeet::moss::fit_params(options, {}, 0.02, UINT64_MAX);
    check(exhausted.status == parakeet::FitStatus::Failure && !exhausted.fits,
          "Core ML fit refuses an exhausted memory budget");
    std::filesystem::remove_all(sidecar);
    std::filesystem::remove(model_path);
}

// prewarm = none issues an empty construction group; coreml_prewarm then
// requests the encoder (the minimal set) as its own group. The tiny model's
// bundle is a directory that is not a model, so the group finishes with the
// encoder failed: it was requested and loaded, not skipped.
void test_prewarm_after_empty_construction() {
    const auto model_path = moss_transcribe_fixtures::write_transcribe_model("moss-coreml-prewarm", 26493);
    const auto sidecar = transcribe_encoder_sidecar_path(model_path.string());
    std::filesystem::create_directories(sidecar);
    parakeet::moss::TranscribeOptions options;
    options.model_path = model_path.string();
    options.n_threads = 1;
    options.coreml.prewarm = parakeet::CoremlOptions::Prewarm::none;
    {
        parakeet::moss::TranscribeEngine engine(options);
        const std::string construction = engine.coreml_construction_json();
        check(contains(construction, "\"nothing_to_prepare\":true") && contains(construction, "\"slots\":[]") &&
                  engine.coreml_wait(0),
              "prewarm = none: the construction group is empty and finished");
        check(!contains(engine.coreml_status_json(), "\"state\":\"failed"),
              "prewarm = none: the encoder is not loaded at construction");
        const std::string none = engine.coreml_prewarm(parakeet::CoremlOptions::Prewarm::none, true);
        check(contains(none, "\"group\":\"prewarm\"") && contains(none, "\"nothing_to_prepare\":true"),
              "a prewarm group of scope none requests nothing");
        const std::string group = engine.coreml_prewarm(parakeet::CoremlOptions::Prewarm::minimal, true);
        std::printf("prewarm group: %s\n", group.c_str());
        check(contains(group, "\"group\":\"prewarm\"") && contains(group, "\"nothing_to_prepare\":false") &&
                  contains(group, "\"stage\":\"encoder\"") && contains(group, "\"state\":\"failed") &&
                  contains(group, "\"success\":false"),
              "coreml_prewarm(minimal, wait) requests the encoder and waits for its result");
        check(contains(engine.coreml_status_json(), "\"state\":\"failed"),
              "the status reports the encoder the prewarm group loaded");
    }
    std::filesystem::remove_all(sidecar);
    std::filesystem::remove(model_path);
}

#ifdef PARAKEET_USE_COREML
// The runtime loads one slot at a time. A slot whose load is held here keeps
// every later load queued until the hold is released.
std::mutex lane_mutex;
std::condition_variable lane_cv;
bool lane_open = false;

parakeet::pcm::LoadResult held_load(const parakeet::pcm::LoadRequest &) {
    std::unique_lock<std::mutex> lock(lane_mutex);
    lane_cv.wait(lock, [] { return lane_open; });
    parakeet::pcm::LoadResult result;
    result.model = std::make_shared<int>(0);
    return result;
}

void open_lane() {
    std::lock_guard<std::mutex> lock(lane_mutex);
    lane_open = true;
    lane_cv.notify_all();
}

// Released on every exit, so a failed check never leaves the lane held.
struct LaneHold {
    std::shared_ptr<parakeet::pcm::Slot> slot;
    explicit LaneHold(const std::filesystem::path & dir) {
        parakeet::pcm::SlotSpec spec;
        spec.engine = "moss-transcribe-test";
        spec.stage = "lane-hold";
        spec.units = parakeet::pcm::ComputeUnits::cpu_only;
        spec.route = parakeet::pcm::Route::prebuilt;
        spec.artifact_path = (dir / "lane-hold.mlmodelc").string();
        spec.load_fn = &held_load;
        slot = parakeet::pcm::Manager::instance()->make_slot(spec, parakeet::pcm::SlotPolicy{});
        slot->request(parakeet::pcm::Priority::minimal);
    }
    ~LaneHold() {
        open_lane();
        slot.reset();
    }
    bool loading() const {
        for (int i = 0; i < LANE_START_POLLS && slot->state() != parakeet::pcm::SlotState::loading; ++i) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        return slot->state() == parakeet::pcm::SlotState::loading;
    }
};

// cancel() stops a transcription; it does not end a later coreml_wait or a
// blocking coreml_prewarm. The encoder's load (a bundle directory that is
// not a model, so it fails) is queued behind a held slot: the wait runs to
// its timeout, and the prewarm returns once the encoder's load has failed.
void test_waits_after_cancel() {
    const auto model_path = moss_transcribe_fixtures::write_transcribe_model("moss-coreml-cancel", TINY_SEED);
    const auto sidecar = transcribe_encoder_sidecar_path(model_path.string());
    std::filesystem::create_directories(sidecar);
    parakeet::moss::TranscribeOptions options;
    options.model_path = model_path.string();
    options.n_threads = 1;
    {
        LaneHold hold(model_path.parent_path());
        check(hold.loading(), "the held slot occupies the load lane");
        parakeet::moss::TranscribeEngine engine(options);
        check(engine.encoder_coreml_pending() && !engine.encoder_on_coreml(),
              "an encoder whose load is queued is pending");
        engine.cancel();
        const auto start = std::chrono::steady_clock::now();
        const bool ready = engine.coreml_wait(HELD_WAIT_MS);
        const auto waited = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - start).count();
        check(!ready && waited >= HELD_WAIT_MS,
              "coreml_wait after cancel() waits for the queued encoder until its timeout (" +
                  std::to_string(waited) + " ms)");
        std::thread release([] {
            std::this_thread::sleep_for(std::chrono::milliseconds(RELEASE_AFTER_MS));
            open_lane();
        });
        const std::string group = engine.coreml_prewarm(parakeet::CoremlOptions::Prewarm::minimal, true);
        release.join();
        check(contains(group, "\"state\":\"failed") && contains(group, "\"success\":false"),
              "coreml_prewarm(wait) after cancel() returns once the encoder's load finished: " + group);
        check(!engine.encoder_coreml_pending(), "an encoder whose load failed is no longer pending");
    }
    std::filesystem::remove_all(sidecar);
    std::filesystem::remove(model_path);
}
#endif

} // namespace

int main(int argc, char ** argv) {
#ifndef PARAKEET_USE_COREML
    std::printf("SKIP: built without PARAKEET_COREML\n");
    return SKIP;
#endif
    test_fit_sidecar_route();
    test_prewarm_after_empty_construction();
#ifdef PARAKEET_USE_COREML
    test_waits_after_cancel();
#endif
    if (failures) return 1;
    const char * model_path = std::getenv(MODEL_ENV);
    if (!model_path || argc < 2) {
        std::printf("SKIP: set %s to a GGUF with its -encoder.mlmodelc beside it, and pass a 16 kHz WAV\n",
                    MODEL_ENV);
        return SKIP;
    }
    try {
        const std::vector<float> audio = read_wav(argv[1]);
        test_windows(model_path, audio);
        test_transcripts(model_path, audio);
        test_strict_without_sidecar(model_path, audio);
        test_invalid_sidecar(model_path, audio);
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
    if (failures == 0) {
        std::printf("moss transcribe Core ML parity: OK\n");
        return 0;
    }
    std::fprintf(stderr, "moss transcribe Core ML parity: %d failures\n", failures);
    return 1;
}
