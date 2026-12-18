// Parakeet's Core ML routing on the shared runtime. Hermetic: fake loaders and a fake encoder, no Core ML, no model.
// Built against the runtime's test copy (QVAC_COREML_NS=qvac_coreml_test) on
// Linux and macOS; it has no skip path.
//
//   null-route-plan       a null route gives exactly the ggml long-form plan,
//                         whatever capacity a sidecar has; a held route gives
//                         the fixed-shape plan (so the check can fail)
//   window-k-failure      a failure at window k retires the sidecar, windows
//                         k.. of the call run on ggml with the plan already
//                         chosen, and the call reports "mixed"
//   next-call-reverts     the next call acquires a null route: ggml plan,
//                         label "ggml"
//   cannot-serve          a capacity/shape miss (encode rc 1-4) runs that
//                         dispatch on ggml, leaves the slot ready and the
//                         next dispatch on Core ML; only rc 5-7 retire
//   owner-route           the synchronous owner route returns the error and
//                         never retires
//   strict-route          use = require: an input over the fixed capacity
//                         (long-form windowing disabled) throws CoremlError
//                         instead of running on ggml and leaves the slot
//                         ready; a cannot-serve code throws without retiring;
//                         a failed prediction retires and throws
//   pending-route         a slot still loading gives the ggml route marked
//                         pending; with wait = call the acquisition waits
//   sidecar-groups        construction group = the minimal set; prewarm all
//                         adds the rest; an absent sidecar is skipped
//   relative-paths        two bundles registered by the same relative name from
//                         different directories get distinct absolute paths:
//                         two shared models, each loaded from its own
//                         directory even after the process changes directory
//   cancel-wait           a unit acquisition waiting (wait = call) on a load
//                         that is still running returns, pending, once its
//                         cancel flag is set
//   strict-probe          a readiness probe on a strict slot whose load
//                         failed returns no model and does not throw (only
//                         the unit's own acquisition does)
//   loader-geometry       an encoder and a bypass encoder, or two diarizer
//                         capacities, registered at one bundle path load two
//                         models even while the first owner is alive
//   load-error-class      a framework load failure is transient and keeps its
//                         domain and code; a verified incompatibility is
//                         deterministic
//   options               public CoremlOptions -> runtime options, resolution
//   fit-envelope          the fit route helpers and envelope arithmetic never
//                         read the cache (identical with no hint, a warm hint
//                         and a stale hint). fit_params itself is checked on a
//                         real GGUF by test-parakeet-coreml-runtime (fit-stable).
//   generated-envelope    the generated-diarizer fit charge: capacities a
//                         range loads (prebuilt ones shape the selection),
//                         resident sum + one transient, largest margin;
//                         every generated capacity under prewarm = all
//   verdicts-validated    coreml.validated only when every charged byte is
//                         a generated envelope
//   generated-sidecar     a stage with no adjacent bundle and a matching
//                         template is generated into the cache (route
//                         generate, fake compile), loads under the artifact's
//                         lease and reports "generated", then "cached" in the
//                         next instance; a GGUF the template does not match,
//                         unvalidated units or no cache directory give no
//                         route, and the first two a status-only slot that
//                         status and the construction group report
//                         (no_template, unsupported(unvalidated_units),
//                         generation.reason unvalidated_units); the
//                         generated envelope and route are the same before
//                         and after generation (fit-stable); a
//                         memory-degraded instance has no generate route
//   generated-encoder     the encoder's template: the matching one of the
//                         probed encoder templates, else one the library has
//                         (no_template), else none (prebuilt only); the
//                         encoder request takes the template's default units
//                         only with no bundle beside the GGUF; the fit charge
//                         is the template's envelope split into its margined
//                         resident part and the rest, zero for a prebuilt,
//                         mismatching or unvalidated route, and the same
//                         before and after generation (fit-stable)
//   eou-window            the EOU template's capacity is the steady-state
//                         window of an EOU stream with the default options
//                         (left context + chunk + lookahead, as stream_start
//                         sizes it: 1 + samples / hop mel frames)
//   underfilled-capacity  an input that leaves a whole encoder frame of an
//                         unmasked fixed capacity as padding under-fills it
//                         (a generated CTC or Unified RNN-T encoder runs it
//                         on ggml in automatic mode); every long-form window
//                         fills it; a masked or flexible encoder never is
//   short-input-rule      the rule that keeps a short input of a generated
//                         CTC or Unified RNN-T encoder on ggml: automatic
//                         against require, generated against prebuilt, below
//                         the threshold, at it, a caller-padded mel (counted
//                         by its valid frames), a 15 s clip and every
//                         long-form window with its trailing zero frame (on
//                         Core ML); the same rule before acquisition (no wait);
//                         push-stream windows pad only under require or on
//                         an owner route, for CTC and RNN-T; the stream
//                         backend label comes from where the segments ran
//   encoder-slot-capacity the capacity each encoder template is traced at
//                         (its template.json `mel` input); a slot generates
//                         from it only on route generate: a bundle present
//                         when the slot is registered wins over a template
//                         the probe matched, and the slot is not generated
//   template-diagnostic   a CTC GGUF whose vocabulary is IndicConformer's
//                         (5633, not 1025) gets the CTC template's reason, and
//                         that metadata key reaches the status JSON and the
//                         error of a use = require acquisition
//   eou-full-window       a stream window whose last mel frame is zero is a
//                         full Core ML call only for an EOU model with
//                         causal downsampling whose valid prefix gives the
//                         same first subsampling stage (1300 of 1301 frames,
//                         not 1299)
//   diarizer-capacities   fit and discovery choose the same generated
//                         capacities; a capacity that is not generated keeps
//                         a status-only slot that never serves a pass, is
//                         listed by the construction group (every capacity
//                         when generation is off) and, under use = require,
//                         refuses a pass it covers, and a pass longer than
//                         every capacity (under automatic that one runs on ggml);
//                         adjacent encoder and bypass-encoder sidecars stay in
//                         the construction group unless a diarizer capacity
//                         serves
//   diarizer-loaded-source generated capacities prepare only from the
//                         identity the load passes (a file renamed over the
//                         path after the load: source_changed)
//   transcribe-encoder    MOSS-Transcribe's encoder slot: the MOSS_COREML_*
//                         environment (not PARAKEET_COREML_*) resolves its
//                         options; the request (adjacent bundle, loader kind
//                         and window as geometry, stage default units); the
//                         fit charge per route (disabled, none, prebuilt at
//                         the expanded fp16 floor with the 1.25 margin)

#include "coreml/parakeet_coreml_sidecars.h"
#include "coreml_fit.h"
#include "encoder_route.h"
#include "long_form.h"
#include "moss/transcribe_coreml_slot.h"
#include "parakeet/streaming.h"
#include "qvac_coreml/generation.h"
#include "streaming_defaults.h"

#include "nlohmann/json.hpp"

#if defined(QVAC_COREML_HAVE_GGML)
#include "ggml.h"
#include "gguf.h"
#include "nlohmann/json.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

namespace fs = std::filesystem;
using namespace parakeet;

namespace {

int g_failures = 0;
int g_checks = 0;

#define CHECK(cond, what)                                                          \
    do {                                                                           \
        ++g_checks;                                                                \
        if (!(cond)) {                                                             \
            ++g_failures;                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s (%s)\n", __FILE__, __LINE__, what, #cond); \
        }                                                                          \
    } while (0)

uint64_t big_memory() { return uint64_t(1) << 40; }
bool no_low_power() { return false; }

pcm::Config fast_config() {
    pcm::Config c;
    c.available_memory = &big_memory;
    c.low_power = &no_low_power;
    c.host_id = "parakeet-route-test";
    c.os_build = "TEST1";
    c.memory_recheck = std::chrono::milliseconds(20);
    c.backoff_initial = std::chrono::milliseconds(10);
    c.backoff_max = std::chrono::milliseconds(80);
    c.wait_poll = std::chrono::milliseconds(5);
    c.pin_image = false;
    return c;
}

fs::path make_temp_dir(const char * tag) {
    const fs::path base = fs::temp_directory_path() /
                          ("parakeet-coreml-route-" + std::string(tag) + "-" + std::to_string(::getpid()));
    fs::remove_all(base);
    fs::create_directories(base);
    return base;
}

// ---- fake encoder ---------------------------------------------------------

constexpr int kFixedMelFrames = 1504;  // 188 encoder frames at 8x subsampling
constexpr int kSeamContext = 16;
constexpr const char * kFakeLabel = "coreml-ane";

struct FakeEncoder {
    std::atomic<int> encodes{0};
    std::atomic<int> fail_at{-1};  // encode index that fails, -1 never
    std::atomic<int> fail_rc{7};   // the code it fails with (7: a failed prediction)
};

std::atomic<int> g_fake_loads{0};

pcm::LoadResult fake_load(const pcm::LoadRequest &) {
    ++g_fake_loads;
    pcm::LoadResult r;
    r.model = std::make_shared<FakeEncoder>();
    return r;
}

// A load that blocks until released (a slow cold ANE compile).
std::mutex g_gate_mu;
std::condition_variable g_gate_cv;
bool g_gate_open = false;

pcm::LoadResult gated_load(const pcm::LoadRequest & req) {
    std::unique_lock<std::mutex> lock(g_gate_mu);
    g_gate_cv.wait(lock, [] { return g_gate_open; });
    return fake_load(req);
}

void open_gate() {
    std::lock_guard<std::mutex> lock(g_gate_mu);
    g_gate_open = true;
    g_gate_cv.notify_all();
}

parakeet_coreml_context * fake_context(void * model) {
    return static_cast<parakeet_coreml_context *>(model);
}

EncoderRouteGeometry fake_describe(parakeet_coreml_context *, int n_mels) {
    EncoderRouteGeometry g;
    g.fixed_mel_frames = n_mels > 0 ? kFixedMelFrames : 0;
    g.seam_context_frames = kSeamContext;
    return g;
}

const char * fake_label(parakeet_coreml_context *) { return kFakeLabel; }

int fake_encode(void *, parakeet_coreml_context * ctx, int, int, int, const float *, int, int, float *) {
    auto * enc = reinterpret_cast<FakeEncoder *>(ctx);
    const int index = enc->encodes++;
    return index == enc->fail_at.load() ? enc->fail_rc.load() : 0;
}

const EncoderModelOps & fake_ops() {
    static const EncoderModelOps ops{&fake_context, &fake_describe, &fake_label, &fake_encode};
    return ops;
}

std::shared_ptr<pcm::Slot> make_encoder_slot(pcm::Manager & m, pcm::LoadFn load, pcm::Wait wait,
                                             const fs::path & dir) {
    pcm::SlotSpec spec;
    spec.engine = "parakeet";
    spec.stage = "encoder";
    spec.units = pcm::ComputeUnits::cpu_and_ane;
    spec.route = pcm::Route::prebuilt;
    spec.artifact_path = (dir / "model-encoder.mlmodelc").string();
    spec.load_fn = load;
    pcm::SlotPolicy policy;
    policy.wait = wait;
    return m.make_slot(spec, policy);
}

// A TDT-shaped plan input: 300 s of audio at 10 ms hops, 8x subsampling.
constexpr long long kLongMel = 30000;
constexpr int kPosEmbMaxLen = 5000;
constexpr int kSub = 8;

LongFormPlan ggml_plan(long long n_mel) {
    return resolve_long_form_plan_frames(0, 0, kPosEmbMaxLen, kSub, n_mel);
}

LongFormPlan routed_plan(const EncoderRoute & route, long long n_mel,
                         CoremlShapeKind kind = CoremlShapeKind::fixed, int opts_window = 0) {
    return choose_long_form_plan(ggml_plan(n_mel), opts_window, 0, kind, route.holds(),
                                 route.geometry().fixed_mel_frames,
                                 route.geometry().seam_context_frames, kSub, n_mel);
}

bool same_plan(const LongFormPlan & a, const LongFormPlan & b) {
    return a.enabled == b.enabled && a.window_frames == b.window_frames &&
           a.context_frames == b.context_frames && a.center_frames == b.center_frames &&
           a.sub == b.sub && a.left_context_frames == b.left_context_frames &&
           a.right_context_frames == b.right_context_frames &&
           a.exact_mel_frames == b.exact_mel_frames;
}

// One call over `windows` dispatches, as run_encoder_windowed drives them.
struct CallOutcome {
    std::vector<bool> on_coreml;
    int ggml_dispatches = 0;
    std::string label;
};

CallOutcome run_call(const EncoderRoute & route, int windows) {
    CallOutcome out;
    EncoderBackendTally tally;
    tally.add_route(route);
    for (int w = 0; w < windows; ++w) {
        bool used = false;
        const int rc = dispatch_on_route(
            route, EncoderEligibility::coreml,
            [&] { return route.encode(kFixedMelFrames, kFixedMelFrames, 128, nullptr, 188, 1024, nullptr); },
            [&] { ++out.ggml_dispatches; return 0; }, used);
        CHECK(rc == 0, "every window succeeds (Core ML or the ggml fallback)");
        out.on_coreml.push_back(used);
        tally.add(used, route.coreml_label());
    }
    out.label = tally.label();
    return out;
}

// ---- cases -----------------------------------------------------------------

void case_null_route_plan() {
    const EncoderRoute null_route = EncoderRoute::ggml(/*pending=*/true);
    CHECK(!null_route.holds(), "the ggml route holds no handle");
    CHECK(same_plan(routed_plan(null_route, kLongMel), ggml_plan(kLongMel)),
          "null route, long input: exactly the ggml plan");
    CHECK(same_plan(routed_plan(null_route, 1000), ggml_plan(1000)),
          "null route, short input: exactly the ggml plan");
    CHECK(same_plan(routed_plan(null_route, kLongMel, CoremlShapeKind::exact), ggml_plan(kLongMel)),
          "null route, EOU: the ggml plan");

    // A held route with the same capacity changes the plan: the check above
    // can fail.
    FakeEncoder enc;
    const EncoderRoute held = EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&enc),
                                                   fake_describe(nullptr, 128), kFakeLabel,
                                                   nullptr, EncoderRoute::Ops{}, false);
    const LongFormPlan coreml_plan = routed_plan(held, kLongMel);
    CHECK(coreml_plan.enabled && coreml_plan.window_frames == kFixedMelFrames / kSub,
          "a held route tiles the input at the sidecar capacity");
    CHECK(coreml_plan.left_context_frames == kSeamContext,
          "the sidecar's seam context applies when the caller left it automatic");
    CHECK(!same_plan(coreml_plan, ggml_plan(kLongMel)), "the Core ML plan differs from the ggml plan");
    CHECK(same_plan(routed_plan(held, kLongMel, CoremlShapeKind::fixed, -1), ggml_plan(kLongMel)),
          "a negative window request keeps the ggml plan even with a handle");
    CHECK(same_plan(routed_plan(held, kLongMel, CoremlShapeKind::exact), ggml_plan(kLongMel)),
          "oversized EOU input stays on the ggml plan");
}

// TDT tiles an oversized input into Core ML windows only when the handle
// reports a validated seam context. A standard TDT sidecar keeps the ggml
// plan, so its oversized dispatch is a capacity miss (ggml, or a refusal
// under use = require), never a short Core ML window.
void case_tdt_plan_needs_validated_seams() {
    FakeEncoder enc;
    const auto held = [&](int seam_context_frames) {
        EncoderRouteGeometry g = fake_describe(nullptr, 128);
        g.seam_context_frames = seam_context_frames;
        return EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&enc), g, kFakeLabel,
                                    nullptr, EncoderRoute::Ops{}, false);
    };
    const EncoderRoute standard = held(0);
    const EncoderRoute validated = held(kSeamContext);

    // The engine plans with the kind its model family maps to, so a change of
    // that mapping is caught here, not only by the fixture tests.
    const CoremlShapeKind kTdt = coreml_shape_kind_for(ParakeetModelType::TDT);
    CHECK(kTdt == CoremlShapeKind::fixed_validated_seams,
          "TDT plans fixed windows only with validated seams");
    CHECK(coreml_shape_kind_for(ParakeetModelType::CTC) == CoremlShapeKind::fixed &&
              coreml_shape_kind_for(ParakeetModelType::RNNT) == CoremlShapeKind::fixed,
          "CTC and RNN-T plan fixed windows");
    CHECK(coreml_shape_kind_for(ParakeetModelType::EOU) == CoremlShapeKind::exact,
          "EOU plans exact-shape calls only");
    CHECK(coreml_shape_kind_for(ParakeetModelType::NEMOTRON) == CoremlShapeKind::none &&
              coreml_shape_kind_for(ParakeetModelType::SORTFORMER) == CoremlShapeKind::none &&
              coreml_shape_kind_for(ParakeetModelType::NEMOTRON_DIARIZATION) ==
                  CoremlShapeKind::none,
          "Nemotron and the diarizers have no long-form Core ML plan");

    CHECK(same_plan(routed_plan(standard, kLongMel, kTdt), ggml_plan(kLongMel)),
          "standard TDT sidecar: an oversized input keeps the ggml plan");
    CHECK(routed_plan(standard, kLongMel, CoremlShapeKind::fixed).enabled &&
              !same_plan(routed_plan(standard, kLongMel, CoremlShapeKind::fixed), ggml_plan(kLongMel)),
          "the same handle tiles a CTC or RNN-T input at its capacity");
    CHECK(same_plan(routed_plan(standard, 1000, kTdt), ggml_plan(1000)),
          "standard TDT sidecar: an input within capacity keeps the single pass");
    CHECK(!route_fits_capacity(standard, (int) kLongMel),
          "a whole oversized TDT input does not fit the standard sidecar");

    const LongFormPlan tdt = routed_plan(validated, kLongMel, kTdt);
    CHECK(tdt.enabled && tdt.window_frames == kFixedMelFrames / kSub &&
              tdt.left_context_frames == kSeamContext,
          "validated TDT sidecar: tiles at its capacity with its seam context");
    CHECK(same_plan(tdt, routed_plan(validated, kLongMel, CoremlShapeKind::fixed)),
          "validated TDT sidecar: the same windows as CTC and RNN-T");
    CHECK(same_plan(routed_plan(validated, kLongMel, kTdt, -1), ggml_plan(kLongMel)),
          "a negative window request keeps the ggml plan for TDT too");
}

void case_window_k_failure_and_next_call() {
    const fs::path dir = make_temp_dir("windowk");
    auto m = pcm::Manager::create(fast_config());
    auto slot = make_encoder_slot(*m, &fake_load, pcm::Wait::call, dir);

    // Call 1: the slot is ready (wait = call), window 2 of 5 fails.
    EncoderRoute route = route_from_acquired(slot->acquire(pcm::Demand::now), fake_ops(), 128);
    CHECK(route.holds() && route.usable() && !route.pending(), "call 1 holds the encoder");
    CHECK(route.coreml_label() == kFakeLabel, "the route carries the handle's label");
    CHECK(route.geometry().fixed_mel_frames == kFixedMelFrames, "capacity comes from the handle");
    const LongFormPlan call1_plan = routed_plan(route, kLongMel);
    reinterpret_cast<FakeEncoder *>(route.context())->fail_at = 2;

    const CallOutcome call1 = run_call(route, 5);
    CHECK(call1.on_coreml.size() == 5, "five windows");
    CHECK(call1.on_coreml[0] && call1.on_coreml[1], "windows before k ran on Core ML");
    CHECK(!call1.on_coreml[2] && !call1.on_coreml[3] && !call1.on_coreml[4],
          "window k and the rest of the call ran on ggml");
    CHECK(call1.ggml_dispatches == 3, "three ggml dispatches");
    CHECK(call1.label == "mixed", "the call reports mixed");
    CHECK(route.failed() && route.holds(), "the route is spent but the plan stays the Core ML plan");
    CHECK(same_plan(routed_plan(route, kLongMel), call1_plan), "the plan chosen at the start is kept");
    CHECK(slot->state() == pcm::SlotState::retired, "the failure retired the slot");

    // Call 2: reverts to the ggml plan.
    const EncoderRoute next = route_from_acquired(slot->acquire(pcm::Demand::now), fake_ops(), 128);
    CHECK(!next.holds(), "the next call acquires a null route");
    CHECK(!next.pending(), "a retired slot is not pending");
    CHECK(same_plan(routed_plan(next, kLongMel), ggml_plan(kLongMel)), "the next call uses the ggml plan");
    CHECK(run_call(next, 3).label == "ggml", "the next call reports ggml");

    // A second, independent owner of the same artifact sees the retirement
    // too (process-wide per (artifact, function, units)).
    const int loads_before = g_fake_loads.load();
    auto other = make_encoder_slot(*m, &fake_load, pcm::Wait::call, dir);
    const EncoderRoute other_route = route_from_acquired(other->acquire(pcm::Demand::now), fake_ops(), 128);
    CHECK(!other_route.holds(), "another owner of the retired artifact gets the ggml route");
    CHECK(other->state() == pcm::SlotState::retired, "and its slot reports retired");
    CHECK(g_fake_loads.load() == loads_before, "a retired artifact is never loaded again");
    fs::remove_all(dir);
}

void case_cannot_serve_keeps_route() {
    const fs::path dir = make_temp_dir("cannotserve");
    auto m = pcm::Manager::create(fast_config());
    auto slot = make_encoder_slot(*m, &fake_load, pcm::Wait::call, dir);

    // Window 1 of 3 exceeds the handle's capacity: the sidecar returns 2
    // (parakeet_coreml_encode_valid's capacity / ANE-window code).
    EncoderRoute route = route_from_acquired(slot->acquire(pcm::Demand::now), fake_ops(), 128);
    CHECK(route.usable(), "the call holds the encoder");
    auto * enc = reinterpret_cast<FakeEncoder *>(route.context());
    enc->fail_rc = 2;
    enc->fail_at = 1;
    const CallOutcome call = run_call(route, 3);
    CHECK(call.on_coreml.size() == 3 && call.on_coreml[0] && !call.on_coreml[1] && call.on_coreml[2],
          "only the window the handle cannot serve ran on ggml; the next one ran on Core ML");
    CHECK(call.ggml_dispatches == 1, "one ggml dispatch");
    CHECK(route.usable() && !route.failed(), "a capacity miss leaves the route usable");
    CHECK(slot->state() == pcm::SlotState::ready, "a capacity miss does not retire the slot");

    const EncoderRoute next = route_from_acquired(slot->acquire(pcm::Demand::now), fake_ops(), 128);
    CHECK(next.holds(), "the next call still acquires the encoder");
    CHECK(run_call(next, 2).label == kFakeLabel, "the next call runs on Core ML");

    // Every cannot-serve code keeps the route; every prediction code retires.
    for (int rc = 1; rc <= 7; ++rc) {
        CHECK(encode_prediction_failed(rc) == (rc >= 5), "rc 1-4 cannot serve, rc 5-7 failed prediction");
    }
    CHECK(!encode_prediction_failed(0) && !encode_prediction_failed(101) &&
              !encode_prediction_failed(-10),
          "success, non-finite features and the engine's CTC-head codes are not sidecar failures");

    // A real prediction failure on the same slot still retires it.
    const EncoderRoute last = route_from_acquired(slot->acquire(pcm::Demand::now), fake_ops(), 128);
    auto * enc2 = reinterpret_cast<FakeEncoder *>(last.context());
    enc2->fail_rc = 5;
    enc2->fail_at = enc2->encodes.load() + 1;  // the second window
    CHECK(run_call(last, 2).label == "mixed", "a failed prediction makes the call mixed");
    CHECK(slot->state() == pcm::SlotState::retired, "a failed prediction retires the slot");
    fs::remove_all(dir);
}

// A call whose every dispatch ran on Core ML always names a program: the one
// the model picked for its dispatches (TranscribePsy EU picks per dispatch),
// else the held route's label, else "coreml".
void case_call_label() {
    FakeEncoder enc;
    const auto held = [&](const char * label) {
        return EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&enc),
                                    fake_describe(nullptr, 128), label, nullptr,
                                    EncoderRoute::Ops{}, false);
    };
    CHECK(coreml_call_label(held(kFakeLabel)) == kFakeLabel, "the held route's label");
    CHECK(coreml_call_label(held(kFakeLabel), "coreml-cpu") == "coreml-cpu",
          "the program that ran wins over the route's label");
    CHECK(coreml_call_label(held("")) == "coreml", "an unlabeled route reports coreml");
    CHECK(coreml_call_label(EncoderRoute::ggml(), "coreml-cpu-gpu") == "coreml-cpu-gpu",
          "a per-dispatch program without a held route is still reported");
    CHECK(coreml_call_label(EncoderRoute::ggml()) == "coreml", "the label is never empty");

    // One tally per call, every dispatch in it: a ggml language gate merged
    // with a Core ML main pass is mixed and not all Core ML.
    EncoderBackendTally gate;
    gate.add(false, "");
    EncoderBackendTally main_pass;
    main_pass.add(true, "coreml-ane");
    main_pass.add(true, "coreml-ane");
    main_pass.merge(gate);
    CHECK(main_pass.label() == "mixed" && !main_pass.all_coreml(),
          "a ggml gate with a Core ML main pass is mixed and not all Core ML");
    // A call whose dispatches all ran on Core ML, on two programs (the EU
    // gate's, then the main pass's), is all Core ML and names the last.
    EncoderBackendTally programs;
    programs.add(true, "coreml-ane");
    EncoderBackendTally precise;
    precise.add(true, "coreml-cpu-gpu");
    programs.merge(precise);
    CHECK(programs.all_coreml() && programs.label() == "coreml-cpu-gpu",
          "an all-Core ML call on two programs names the main pass's program");
    EncoderBackendTally one;
    one.add(true, "coreml-cpu-gpu");
    EncoderBackendTally empty_gate;
    one.merge(empty_gate);
    CHECK(one.label() == "coreml-cpu-gpu" && one.all_coreml(),
          "a call whose gate did not run reports its dispatch's program");
}

void case_owner_route() {
    FakeEncoder enc;
    enc.fail_at = 0;
    static std::atomic<int> retires{0};
    EncoderRoute::Ops ops;
    ops.encode = &fake_encode;
    ops.retire = [](void *, const char *) { ++retires; };
    const EncoderRoute owner = EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&enc),
                                                    fake_describe(nullptr, 128), kFakeLabel,
                                                    nullptr, ops, /*owner=*/true);
    bool used = true;
    int ggml_runs = 0;
    const int rc = dispatch_on_route(
        owner, EncoderEligibility::coreml, [&] { return owner.encode(1, 1, 128, nullptr, 1, 1, nullptr); },
        [&] { ++ggml_runs; return 0; }, used);
    CHECK(rc == 7, "an owner route returns the Core ML error");
    CHECK(ggml_runs == 0, "an owner route never falls back to ggml (no weights)");
    CHECK(!used, "the failed dispatch did not run on Core ML");
    CHECK(retires.load() == 0, "an owner route never retires");

    // Ineligible call shapes (per-stage captures, EOU mismatches) run on ggml
    // without touching the route.
    FakeEncoder ok;
    EncoderRoute::Ops ok_ops;
    ok_ops.encode = &fake_encode;
    const EncoderRoute held = EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&ok),
                                                   fake_describe(nullptr, 128), kFakeLabel, nullptr,
                                                   ok_ops, false);
    ggml_runs = 0;
    dispatch_on_route(held, EncoderEligibility::ggml, [&] { return 0; }, [&] { ++ggml_runs; return 0; }, used);
    CHECK(ggml_runs == 1 && !used && held.usable(), "an ineligible dispatch runs on ggml, route intact");

    FakeEncoder owned;
    const EncoderRoute strict_owner = EncoderRoute::coreml(
        reinterpret_cast<parakeet_coreml_context *>(&owned), fake_describe(nullptr, 128), kFakeLabel,
        nullptr, ok_ops, /*owner=*/true, /*strict=*/true);

    // Push streams on an owner route: a window over the fixed capacity can
    // run nowhere, so the stream is refused under every policy.
    const EncoderRoute lax_owner = EncoderRoute::coreml(
        reinterpret_cast<parakeet_coreml_context *>(&owned), fake_describe(nullptr, 128), kFakeLabel,
        nullptr, ok_ops, /*owner=*/true, /*strict=*/false);
    const std::string lax = strict_stream_window_refusal(lax_owner, EncoderEligibility::cannot_serve, 4201);
    CHECK(lax.find("no ggml encoder weights") != std::string::npos,
          "an owner route refuses a push stream whose windows exceed its capacity, without require");
    CHECK(!strict_stream_window_refusal(strict_owner, EncoderEligibility::cannot_serve, 4201).empty(),
          "a strict owner route refuses that push stream too");
    CHECK(strict_stream_window_refusal(lax_owner, EncoderEligibility::coreml, 1000).empty(),
          "an owner push stream whose windows fit starts");
    CHECK(strict_stream_window_refusal(held, EncoderEligibility::cannot_serve, 4201).empty(),
          "a non-owner route without require still starts (its windows run on ggml)");
}

// One dispatch of `n_mel` frames as run_encoder drives it: the capacity check
// first (coreml_encoder_eligibility), then the route.
struct StrictOutcome {
    bool threw = false;
    pcm::SlotState error_state = pcm::SlotState::idle;
    pcm::ErrorClass error_class = pcm::ErrorClass::none;
    int ggml_runs = 0;
    bool used = false;
};

StrictOutcome dispatch_strict(const EncoderRoute & route, int n_mel) {
    StrictOutcome out;
    const EncoderEligibility e = route_fits_capacity(route, n_mel) ? EncoderEligibility::coreml
                                                                   : EncoderEligibility::cannot_serve;
    try {
        dispatch_on_route(
            route, e, [&] { return route.encode(n_mel, n_mel, 128, nullptr, n_mel / kSub, 1024, nullptr); },
            [&] { ++out.ggml_runs; return 0; }, out.used);
    } catch (const pcm::CoremlError & err) {
        out.threw = true;
        out.error_state = err.state;
        out.error_class = err.cls;
    } catch (const std::runtime_error &) {
        out.threw = true;  // a route without the runtime's refusal (the synchronous owner)
    }
    return out;
}

void case_strict_route() {
    const fs::path dir = make_temp_dir("strict");
    auto m = pcm::Manager::create(fast_config());
    auto slot = make_encoder_slot(*m, &fake_load, pcm::Wait::call, dir);

    // Long-form windowing disabled (a negative window request): the plan is
    // one pass over the whole input, even with a held fixed-capacity route.
    EncoderRoute route = route_from_acquired(slot->acquire(pcm::Demand::now), fake_ops(), 128,
                                             /*strict=*/true);
    CHECK(route.usable() && route.strict(), "a strict acquisition gives a strict route");
    const LongFormPlan single = routed_plan(route, kLongMel, CoremlShapeKind::fixed, -1);
    CHECK(!single.enabled, "windowing disabled: one pass over the whole input");
    CHECK(!route_fits_capacity(route, (int) kLongMel), "the single pass exceeds the fixed capacity");

    const StrictOutcome over = dispatch_strict(route, (int) kLongMel);
    CHECK(over.threw, "strict: an over-capacity input throws instead of falling back");
    CHECK(over.ggml_runs == 0 && !over.used, "strict: nothing ran on ggml");
    CHECK(over.error_state == pcm::SlotState::ready && over.error_class == pcm::ErrorClass::deterministic,
          "strict: a capacity miss is a deterministic error on a ready slot");
    CHECK(route.usable() && slot->state() == pcm::SlotState::ready,
          "strict: a capacity miss does not retire the slot");

    // The same input on a non-strict route of the same slot runs on ggml.
    const EncoderRoute relaxed = route_from_acquired(slot->acquire(pcm::Demand::now), fake_ops(), 128);
    CHECK(!relaxed.strict(), "the default route is not strict");
    const StrictOutcome fallback = dispatch_strict(relaxed, (int) kLongMel);
    CHECK(!fallback.threw && fallback.ggml_runs == 1 && !fallback.used,
          "automatic: the over-capacity input runs on ggml");

    // An input that fits runs on Core ML.
    const StrictOutcome fits = dispatch_strict(route, kFixedMelFrames);
    CHECK(!fits.threw && fits.used && fits.ggml_runs == 0, "strict: an input that fits runs on Core ML");

    // The handle refuses the shape (rc 1-4): throws, the slot stays ready.
    auto * enc = reinterpret_cast<FakeEncoder *>(route.context());
    enc->fail_rc = 2;
    enc->fail_at = enc->encodes.load();
    const StrictOutcome refused = dispatch_strict(route, kFixedMelFrames);
    CHECK(refused.threw && refused.ggml_runs == 0, "strict: a cannot-serve code throws");
    CHECK(slot->state() == pcm::SlotState::ready, "strict: a cannot-serve code does not retire");

    // A failed prediction (rc 5-7): retires, then throws.
    enc->fail_rc = 6;
    enc->fail_at = enc->encodes.load();
    const StrictOutcome failed = dispatch_strict(route, kFixedMelFrames);
    CHECK(failed.threw && failed.ggml_runs == 0, "strict: a failed prediction throws");
    CHECK(failed.error_state == pcm::SlotState::retired && failed.error_class == pcm::ErrorClass::transient,
          "strict: the error reports the retirement");
    CHECK(slot->state() == pcm::SlotState::retired, "strict: a failed prediction retires the slot");

    // A strict owner route has no ggml weights to fall back to either, so
    // it refuses the over-capacity input like any strict route.
    FakeEncoder owned;
    EncoderRoute::Ops ops;
    ops.encode = &fake_encode;
    const EncoderRoute owner = EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&owned),
                                                    fake_describe(nullptr, 128), kFakeLabel, nullptr, ops,
                                                    /*owner=*/true, /*strict=*/true);
    const StrictOutcome owner_over = dispatch_strict(owner, (int) kLongMel);
    CHECK(owner_over.threw && owner_over.ggml_runs == 0,
          "a strict owner route throws for an over-capacity input instead of running the weightless ggml path");
    fs::remove_all(dir);
}

void case_pending_route() {
    const fs::path dir = make_temp_dir("pending");
    auto m = pcm::Manager::create(fast_config());
    auto slot = make_encoder_slot(*m, &gated_load, pcm::Wait::none, dir);
    slot->request(pcm::Priority::minimal);

    const EncoderRoute first = route_from_acquired(slot->acquire(pcm::Demand::now), fake_ops(), 128);
    CHECK(!first.holds(), "a slot still loading gives no handle (wait = none never blocks)");
    CHECK(first.pending(), "the call is marked coreml_pending");
    CHECK(same_plan(routed_plan(first, kLongMel), ggml_plan(kLongMel)), "pending -> the ggml plan");
    CHECK(run_call(first, 2).label == "ggml", "pending call reports ggml");

    open_gate();
    // A unit that asks to wait (wait = call) gets the handle once ready.
    auto waiting = make_encoder_slot(*m, &fake_load, pcm::Wait::call, dir);
    const EncoderRoute later = route_from_acquired(waiting->acquire(pcm::Demand::now), fake_ops(), 128);
    CHECK(later.holds() && !later.pending(), "wait = call returns the ready handle");
    fs::remove_all(dir);
}

void case_sidecar_groups() {
    const fs::path dir = make_temp_dir("groups");
    fs::create_directories(dir / "m-encoder.mlmodelc" / "weights");
    {
        std::ofstream(dir / "m-encoder.mlmodelc" / "weights" / "weight.bin") << std::string(1000, 'x');
    }
    auto m = pcm::Manager::create(fast_config());
    const bool routable = m->platform() != pcm::Platform::other;

    auto request = [&](const char * stage, const char * name, bool present, bool minimal) {
        SidecarRequest r;
        r.stage = stage;
        r.path = (dir / name).string();
        r.present = present;
        r.stage_default = pcm::ComputeUnits::cpu_and_ane;
        r.load_fn = &fake_load;
        r.minimal = minimal;
        return r;
    };

    CoremlOptions opts;
    opts.wait = CoremlOptions::Wait::construct;
    opts.prewarm = CoremlOptions::Prewarm::predicted;
    {
        CoremlSidecars sidecars(opts, m);
        auto enc = sidecars.add(request("encoder", "m-encoder.mlmodelc", true, true));
        auto d745 = sidecars.add(request("diarizer-745", "m-diarizer-745.mlmodelc", true, false));
        auto gone = sidecars.add(request("bypass-encoder", "m-missing.mlmodelc", false, true));
        CHECK(gone->spec().route == pcm::Route::none, "an absent sidecar has no route");
        CHECK(enc->spec().route == (routable ? pcm::Route::prebuilt : pcm::Route::none),
              "a present sidecar is prebuilt on Apple platforms");
        CHECK(enc->spec().ane_compile_reserve_bytes == (routable ? 1600u : 0u),
              "cold ANE loads reserve 1.6x the weights");
        sidecars.start();  // wait = construct: returns after the group finished
        CHECK(enc->state() == (routable ? pcm::SlotState::ready : pcm::SlotState::unsupported),
              "the minimal encoder is ready after construction");
        CHECK(d745->state() == (routable ? pcm::SlotState::idle : pcm::SlotState::unsupported),
              "a non-minimal capacity is not requested by the predicted scope");
        const std::string construction = sidecars.construction_json();
        CHECK(construction.find("\"skipped_route_none\"") != std::string::npos, "group JSON");
        CHECK(construction.find("bypass-encoder") != std::string::npos,
              "the absent sidecar is listed as skipped");
        // Off Apple platforms every route is none: an empty group, which counts
        // as success (nothing_to_prepare).
        CHECK(sidecars.wait_construction(1000), "the construction group succeeded");

        const pcm::PrewarmResult all = sidecars.prewarm(CoremlOptions::Prewarm::all, /*wait=*/true);
        CHECK(all.success && all.nothing_to_prepare == !routable, "prewarm all loads every routable sidecar");
        CHECK(d745->state() == (routable ? pcm::SlotState::ready : pcm::SlotState::unsupported),
              "prewarm all reaches the larger capacity");
        const std::string status = sidecars.status_json();
        CHECK(status.find("\"engine\":\"parakeet\"") != std::string::npos ||
                  status.find("\"engine\": \"parakeet\"") != std::string::npos,
              "status names the engine");
        CHECK(status.find("diarizer-745") != std::string::npos, "status lists every slot");
    }
    {
        CoremlOptions none = opts;
        none.prewarm = CoremlOptions::Prewarm::none;
        CoremlSidecars sidecars(none, m);
        auto enc = sidecars.add(request("encoder", "m-encoder.mlmodelc", true, true));
        sidecars.start();
        CHECK(sidecars.construction_json().find("\"nothing_to_prepare\":true") != std::string::npos ||
                  sidecars.construction_json().find("\"nothing_to_prepare\": true") != std::string::npos,
              "prewarm none with construct returns at once with an empty group");
    }
    {
        CoremlOptions off = opts;
        off.use = CoremlOptions::Use::off;
        CoremlSidecars sidecars(off, m);
        auto enc = sidecars.add(request("encoder", "m-encoder.mlmodelc", true, true));
        CHECK(enc->spec().route == pcm::Route::none, "use = off gives no route");
        CHECK(enc->state() == pcm::SlotState::disabled, "use = off reports disabled");
    }
    {
        // No group issued (nothing was planned): finished and successful.
        CoremlSidecars idle(opts, m);
        CHECK(idle.wait_construction(0), "an engine with no construction group waits successfully");
        const std::string json = idle.construction_json();
        CHECK((json.find("\"nothing_to_prepare\":true") != std::string::npos ||
               json.find("\"nothing_to_prepare\": true") != std::string::npos) &&
                  (json.find("\"success\":true") != std::string::npos ||
                   json.find("\"success\": true") != std::string::npos),
              "an engine with no construction group reports nothing_to_prepare and success");
    }
    {
        CoremlOptions budget = opts;
        budget.memory_budget_bytes = 1;
        CoremlSidecars sidecars(budget, m, /*memory_degraded=*/true);
        CHECK(!sidecars.resolved().enabled() && sidecars.resolved().disabled_reason == "memory",
              "memory-degrade resolves use = off with reason memory");
    }
    fs::remove_all(dir);
}

void write_text(const fs::path & p, const std::string & text) {
    fs::create_directories(p.parent_path());
    std::ofstream(p) << text;
}

std::mutex g_loaded_mu;
std::vector<std::string> g_loaded_paths;

pcm::LoadResult recording_load(const pcm::LoadRequest & req) {
    {
        std::lock_guard<std::mutex> lock(g_loaded_mu);
        g_loaded_paths.push_back(req.artifact_path);
    }
    return fake_load(req);
}

void case_relative_paths() {
    const fs::path root = make_temp_dir("relative");
    for (const char * sub : {"a", "b"}) {
        write_text(root / sub / "model-encoder.mlmodelc" / "weights" / "weight.bin", std::string(10, 'x'));
    }
    fs::create_directories(root / "elsewhere");
    const fs::path saved = fs::current_path();
    auto m = pcm::Manager::create(fast_config());
    const bool routable = m->platform() != pcm::Platform::other;

    CoremlOptions opts;
    opts.prewarm = CoremlOptions::Prewarm::none;
    opts.wait = CoremlOptions::Wait::call;
    auto request = [] {
        SidecarRequest r;
        r.stage = "encoder";
        r.path = "model-encoder.mlmodelc";  // relative, as a GGUF opened by a relative name gives
        r.present = true;
        r.stage_default = pcm::ComputeUnits::cpu_and_ane;
        r.load_fn = &recording_load;
        return r;
    };
    CoremlSidecars first(opts, m), second(opts, m);
    fs::current_path(root / "a");
    auto slot_a = first.add(request());
    fs::current_path(root / "b");
    auto slot_b = second.add(request());
    fs::current_path(root / "elsewhere");  // with prewarm none, the loads run after this

    const std::string path_a = slot_a->spec().artifact_path;
    const std::string path_b = slot_b->spec().artifact_path;
    CHECK(fs::path(path_a).is_absolute() && fs::path(path_b).is_absolute(),
          "relative-paths: the slot keeps an absolute bundle path");
    CHECK(path_a != path_b, "relative-paths: the same relative name in two directories gives two paths");
    std::error_code ec_a, ec_b;
    CHECK(fs::path(path_a).is_absolute() && fs::equivalent(path_a, root / "a" / "model-encoder.mlmodelc", ec_a) &&
              fs::path(path_b).is_absolute() && fs::equivalent(path_b, root / "b" / "model-encoder.mlmodelc", ec_b),
          "relative-paths: each path names the bundle next to its own model");
    if (routable) {
        const pcm::Acquired got_a = slot_a->acquire(pcm::Demand::now);
        const pcm::Acquired got_b = slot_b->acquire(pcm::Demand::now);
        CHECK(got_a.model && got_b.model && got_a.model->get() != got_b.model->get(),
              "relative-paths: two bundles load two models, not one shared");
        std::lock_guard<std::mutex> lock(g_loaded_mu);
        CHECK(g_loaded_paths.size() == 2 && g_loaded_paths[0] != g_loaded_paths[1] &&
                  fs::path(g_loaded_paths[0]).is_absolute() && fs::path(g_loaded_paths[1]).is_absolute(),
              "relative-paths: the loader opens each bundle by its absolute path after a chdir");
    }
    fs::current_path(saved);
    fs::remove_all(root);
}

std::atomic<int> g_typed_loads{0};

pcm::LoadResult typed_load(const pcm::LoadRequest & req) {
    ++g_typed_loads;
    pcm::LoadResult r;
    r.model = std::make_shared<std::vector<int64_t>>(req.geometry);  // what this loader validated
    return r;
}

pcm::LoadResult broken_load(const pcm::LoadRequest &) {
    pcm::LoadResult r;
    r.error = pcm::Error::transient("bundle unreadable", "com.apple.CoreML", 0);
    return r;
}

void case_cancel_wait() {
    const fs::path dir = make_temp_dir("cancel-wait");
    auto m = pcm::Manager::create(fast_config());
    if (m->platform() == pcm::Platform::other) {
        fs::remove_all(dir);
        return;
    }
    {
        std::lock_guard<std::mutex> lock(g_gate_mu);
        g_gate_open = false;
    }
    auto slot = make_encoder_slot(*m, &gated_load, pcm::Wait::call, dir);
    std::atomic<bool> cancel{false};
    std::thread canceller([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        cancel = true;
    });
    const auto t0 = std::chrono::steady_clock::now();
    const pcm::Acquired got = slot->acquire(pcm::Demand::now, std::nullopt, &cancel);
    const auto waited = std::chrono::steady_clock::now() - t0;
    canceller.join();
    CHECK(!got.model && got.pending && waited < std::chrono::seconds(2),
          "cancel-wait: a waiting acquisition returns pending once the call is cancelled");
    open_gate();
    fs::remove_all(dir);
}

void case_strict_probe() {
    const fs::path dir = make_temp_dir("strict-probe");
    auto m = pcm::Manager::create(fast_config());
    if (m->platform() == pcm::Platform::other) {
        fs::remove_all(dir);
        return;
    }
    pcm::SlotSpec spec;
    spec.engine = "parakeet";
    spec.stage = "encoder";
    spec.units = pcm::ComputeUnits::all;
    spec.route = pcm::Route::prebuilt;
    spec.artifact_path = (dir / "broken-encoder.mlmodelc").string();
    spec.load_fn = &broken_load;
    pcm::SlotPolicy policy;
    policy.wait = pcm::Wait::call;
    policy.strict = true;
    auto slot = m->make_slot(spec, policy);
    bool unit_threw = false;
    try {
        (void) slot->acquire(pcm::Demand::now);
    } catch (const pcm::CoremlError &) {
        unit_threw = true;
    }
    CHECK(unit_threw && slot->state() == pcm::SlotState::failed, "strict-probe: the unit's acquisition throws");
    bool probe_threw = false;
    pcm::Acquired probed;
    try {
        probed = acquire_if_ready(*slot);
    } catch (...) {
        probe_threw = true;
    }
    CHECK(!probe_threw && !probed.model, "strict-probe: a readiness probe returns no model without throwing");
    fs::remove_all(dir);
}

void case_loader_geometry() {
    const fs::path dir = make_temp_dir("loader-geometry");
    write_text(dir / "m.mlmodelc" / "weights" / "weight.bin", std::string(10, 'x'));
    auto m = pcm::Manager::create(fast_config());
    if (m->platform() == pcm::Platform::other) {
        fs::remove_all(dir);
        return;  // no routes off Apple platforms
    }
    CoremlOptions opts;
    opts.prewarm = CoremlOptions::Prewarm::none;
    opts.wait = CoremlOptions::Wait::call;
    auto request = [&](std::vector<int64_t> geometry) {
        SidecarRequest r;
        r.stage = "stage";
        r.path = (dir / "m.mlmodelc").string();
        r.present = true;
        r.stage_default = pcm::ComputeUnits::cpu_and_ane;
        r.load_fn = &typed_load;
        r.geometry = std::move(geometry);
        return r;
    };
    CoremlSidecars first(opts, m), second(opts, m);
    auto encoder = first.add(request(sidecar_geometry(SidecarLoader::encoder)));
    const pcm::Acquired held = encoder->acquire(pcm::Demand::now);  // the first owner stays alive
    auto bypass = second.add(request(sidecar_geometry(SidecarLoader::bypass_encoder)));
    const pcm::Acquired other = bypass->acquire(pcm::Demand::now);
    CHECK(held.model && other.model && held.model->get() != other.model->get() && g_typed_loads.load() == 2,
          "loader-geometry: an encoder and a bypass encoder at one path are two models");
    auto d358 = first.add(request(sidecar_geometry(SidecarLoader::diarizer, {358})));
    auto d745 = second.add(request(sidecar_geometry(SidecarLoader::diarizer, {745})));
    const pcm::Acquired a = d358->acquire(pcm::Demand::now);
    const pcm::Acquired b = d745->acquire(pcm::Demand::now);
    CHECK(a.model && b.model && a.model->get() != b.model->get() &&
              static_cast<std::vector<int64_t> *>(b.model->get())->back() == 745,
          "loader-geometry: a diarizer capacity alias of one bundle is loaded and validated for its own capacity");
    fs::remove_all(dir);
}

void case_load_error_class() {
    parakeet_coreml_load_error framework{};
    std::snprintf(framework.domain, sizeof(framework.domain), "%s", "com.apple.CoreML");
    framework.code = 3;
    std::snprintf(framework.message, sizeof(framework.message), "%s", "compile failed");
    const pcm::Error transient = sidecar_load_error("Core ML encoder", framework);
    CHECK(transient.cls == pcm::ErrorClass::transient && transient.domain == "com.apple.CoreML" &&
              transient.code == 3,
          "load-error-class: a framework load failure is transient with its domain and code");
    CHECK(transient.message.find("com.apple.CoreML 3") != std::string::npos &&
              transient.message.find("compile failed") != std::string::npos,
          "load-error-class: the message names the framework error");

    parakeet_coreml_load_error mismatch{};
    mismatch.incompatible = 1;
    std::snprintf(mismatch.message, sizeof(mismatch.message), "%s", "capacity 358, expected 745");
    const pcm::Error deterministic = sidecar_load_error("Core ML diarizer", mismatch);
    CHECK(deterministic.cls == pcm::ErrorClass::deterministic &&
              deterministic.message.find("capacity 358") != std::string::npos,
          "load-error-class: a verified incompatibility is deterministic");

    const pcm::Error unknown = sidecar_load_error("Core ML encoder", parakeet_coreml_load_error{});
    CHECK(unknown.cls == pcm::ErrorClass::transient,
          "load-error-class: a failure with no detail is not called deterministic");
}

void case_options() {
    CoremlOptions o;
    o.use = CoremlOptions::Use::require;
    o.generate = CoremlOptions::Generate::never;
    o.wait = CoremlOptions::Wait::call;
    o.prewarm = CoremlOptions::Prewarm::all;
    o.cache_dir = "/tmp/x";
    o.compute_units = "cpu_only";
    o.strict_wait_ms = 5;
    o.memory_budget_bytes = 9;
    const pcm::Options r = to_runtime_options(o);
    CHECK(r.use == pcm::Use::require && r.generate == pcm::Generate::never && r.wait == pcm::Wait::call &&
              r.prewarm == pcm::Prewarm::all,
          "enums map member for member");
    CHECK(r.cache_dir == o.cache_dir && r.compute_units == o.compute_units &&
              r.strict_wait_ms == o.strict_wait_ms && r.memory_budget_bytes == o.memory_budget_bytes,
          "optional fields copy through");
    const pcm::Resolved resolved = resolve_parakeet_coreml(o);
    CHECK(resolved.strict() && resolved.compute_units == pcm::ComputeUnits::cpu_only,
          "explicit fields resolve");
    CHECK(!resolve_parakeet_coreml(CoremlOptions{}).strict() || std::getenv("PARAKEET_COREML_STRICT"),
          "defaults resolve to automatic");

    // The synchronous loaders (TDT decoder, encoder owner) take the resolved
    // units as an argument: the explicit option over the environment, the
    // environment when nothing is set, null (the loader's stage default)
    // otherwise.
    const char * saved = std::getenv("PARAKEET_COREML_COMPUTE_UNITS");
    const std::string saved_value = saved ? saved : "";
    setenv("PARAKEET_COREML_COMPUTE_UNITS", "all", 1);
    CoremlOptions explicit_units;
    explicit_units.compute_units = "cpu_only";
    const char * arg = loader_units(resolve_parakeet_coreml(explicit_units));
    CHECK(arg != nullptr && std::string(arg) == "cpu_only", "the explicit option reaches the loader");
    arg = loader_units(resolve_parakeet_coreml(CoremlOptions{}));
    CHECK(arg != nullptr && std::string(arg) == "all", "the environment reaches the loader through resolution");
    unsetenv("PARAKEET_COREML_COMPUTE_UNITS");
    CHECK(loader_units(resolve_parakeet_coreml(CoremlOptions{})) == nullptr,
          "unset units leave the loader's own default");
    if (saved) setenv("PARAKEET_COREML_COMPUTE_UNITS", saved_value.c_str(), 1);
}

void case_fit_envelope() {
    const fs::path dir = make_temp_dir("fit");
    const fs::path sidecar = dir / "m-encoder.mlmodelc";
    write_text(sidecar / "weights" / "weight.bin", std::string(4096, 'w'));
    const fs::path cache = dir / "cache";

    auto project = [&](const CoremlOptions & o) {
        const pcm::Resolved resolved = resolve_parakeet_coreml(o);
        const CoremlEncoderFitRoute route = coreml_encoder_fit_route(sidecar.string(), resolved.enabled());
        CoremlEncoderEnvelopeInputs in;
        in.weight_file_bytes = route.weight_file_bytes;
        in.encoder_parameters = 3000;
        in.io_bytes = 100;
        in.units = CoremlFitUnits::cpu_and_ane;
        FitResult r;
        r.device_free_bytes = 15000;  // ggml-only (10000) fits; + Core ML (9080) does not
        r.device_shares_host_memory = true;
        r.coreml_bytes = 50;
        CoremlFitProgram program;
        program.weight_file_bytes = in.weight_file_bytes;
        program.runtime_floor_bytes = in.encoder_parameters * 2;
        program.io_bytes = in.io_bytes;
        program.units = in.units;
        apply_coreml_verdicts(r, /*required=*/10050, resolved.enabled(), resolved.disabled_reason,
                              CoremlCharge{50, 0}, route.prebuilt,
                              route.prebuilt ? coreml_programs_charge({program}) : CoremlCharge{});
        return r;
    };
    auto same = [](const FitResult & a, const FitResult & b) {
        return a.ggml_required_bytes == b.ggml_required_bytes && a.ggml_only_fits == b.ggml_only_fits &&
               a.coreml.fits == b.coreml.fits && a.coreml.bytes == b.coreml.bytes &&
               a.coreml.encoder_route == b.coreml.encoder_route &&
               a.coreml.disabled_reason == b.coreml.disabled_reason;
    };

    CoremlOptions o;
    o.cache_dir = cache.string();
    const FitResult no_hint = project(o);
    CHECK(no_hint.coreml.encoder_route == "prebuilt", "an adjacent sidecar gives the prebuilt route");
    // runtime weights max(4096, 2 x 3000) = 6000; I/O 2 x 100; transient 4096/4;
    // margin x1.25 -> (6000 + 200 + 1024) * 1.25 = 9030; plus the diarizers' 50.
    CHECK(no_hint.coreml.bytes == 9030 + 50, "envelope arithmetic (default factors)");
    CHECK(no_hint.ggml_required_bytes == 10000, "the ggml-only charge excludes the diarizer sidecars");
    CHECK(no_hint.ggml_only_fits && !no_hint.coreml.fits, "two verdicts");

    // Non-ANE units charge a 1.0x load transient (measured on TDT 0.6B fp16):
    // (6000 + 200 + 4096) * 1.25 = 12870 for all, cpu_and_gpu and cpu_only.
    for (CoremlFitUnits units : {CoremlFitUnits::all, CoremlFitUnits::cpu_and_gpu, CoremlFitUnits::cpu_only}) {
        CoremlEncoderEnvelopeInputs in;
        in.weight_file_bytes = 4096;
        in.encoder_parameters = 3000;
        in.io_bytes = 100;
        in.units = units;
        CHECK(coreml_encoder_envelope_bytes(in) == 12870, "non-ANE envelope charges 1.0x weight.bin");
    }
    // The fp16 TDT 0.6B case the update measured: weight.bin 1.2 GB, about
    // 1.2 GB resident + 1.08 GiB transient. The all-units envelope covers it.
    {
        CoremlEncoderEnvelopeInputs in;
        in.weight_file_bytes = 1200000000ull;
        in.units = CoremlFitUnits::all;
        const uint64_t measured = 1200000000ull + 1080ull * 1024 * 1024 * 1024 / 1000;
        CHECK(coreml_encoder_envelope_bytes(in) >= measured,
              "the all-units envelope is not below the measured fp16 peak");
    }

    // A real warm hint for this artifact, written by a completed load.
    {
        auto m = pcm::Manager::create(fast_config());
        pcm::SlotSpec spec;
        spec.engine = "parakeet";
        spec.stage = "encoder";
        spec.units = pcm::ComputeUnits::cpu_and_ane;
        spec.route = pcm::Route::prebuilt;
        spec.artifact_path = sidecar.string();
        spec.load_fn = &fake_load;
        pcm::SlotPolicy policy;
        policy.wait = pcm::Wait::call;
        policy.cache_dir = cache.string();
        auto slot = m->make_slot(spec, policy);
        CHECK(static_cast<bool>(slot->acquire(pcm::Demand::now).model), "the hinting load completes");
        CHECK(fs::exists(slot->hint_path()), "the load wrote its hint");
        const FitResult warm = project(o);
        CHECK(same(warm, no_hint), "fit with a non-stale hint equals fit with none");

        // Stale it: stale_until a day ahead.
        std::ifstream in(slot->hint_path());
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto pos = text.find("\"stale_until\"");
        CHECK(pos != std::string::npos, "hint record has stale_until");
        if (pos != std::string::npos) {
            const auto colon = text.find(':', pos);
            const auto end = text.find_first_of(",}", colon);
            text.replace(colon + 1, end - colon - 1, "\"2999-01-01T00:00:00Z\"");
            std::ofstream(slot->hint_path()) << text;
        }
        CHECK(slot->hint().has_value() && slot->hint()->stale, "the hint now reads as stale");
        CHECK(same(project(o), no_hint), "fit with a stale hint equals fit with none");
    }

    CoremlOptions off = o;
    off.use = CoremlOptions::Use::off;
    const FitResult disabled = project(off);
    CHECK(disabled.coreml.encoder_route == "none" && disabled.coreml.bytes == 0 &&
              disabled.coreml.disabled_reason == "use=off" && disabled.coreml.fits == disabled.ggml_only_fits,
          "use = off: no Core ML charge, the ggml verdict");
    fs::remove_all(dir);
}

// The generated-diarizer charge: which capacities a range loads (prebuilt
// ones included in the selection, never charged), resident sum, one
// transient, the largest margin among the charged ones. A selected capacity
// that fails hands its calls to the next larger capacity that has not failed,
// so each is charged at the largest generated capacity it can fall back to.
void case_generated_diarizer_envelope() {
    auto gen = [](int frames, uint64_t resident, uint64_t transient, double margin) {
        return CoremlDiarizerCharge{frames, true, resident, transient, margin};
    };
    const std::vector<CoremlDiarizerCharge> caps = {
        gen(1125, 300, 40, 1.5), CoremlDiarizerCharge{200}, gen(358, 100, 30, 1.25), gen(745, 200, 50, 1.25)};
    auto env = [&](std::vector<CoremlFrameRange> ranges) { return coreml_generated_diarizer_envelope(caps, ranges); };

    CHECK(env({}) == 0, "no ranges, no charge");
    // 358, 745, 1125 all selected, each its own: (100 + 200 + 300 + max(30, 50, 40)) x 1.5 = 975.
    CHECK(env({{300, 900}}) == 975, "resident sum, one transient, the largest margin");
    // Above every capacity: from the first covering capacity to the largest.
    CHECK(env({{400, 5000}}) == 825, "a range over the largest capacity loads every larger one");
    // A range only the uncharged 200 covers: if it fails to load, its calls go
    // to 358, 745 or 1125, one at a time; the worst set is 1125 alone:
    // (300 + 40) x 1.5 = 510 (358: 163; 745: 313).
    CHECK(env({{1, 150}}) == 510, "a failing capacity falls back to the generated ones, one at a time");
    // 200 (nothing generated below 358) and 358, which falls back to 745 or
    // 1125: the worst set is again 1125 alone, 510.
    CHECK(env({{1, 358}}) == 510, "the largest selected capacity is charged at its worst fallback");
    // 200 falls back below the next selected capacity only (358, 745), and
    // 1125 is charged on its own: (200 + 300 + 50) x 1.5 = 825.
    CHECK(env({{1, 150}, {1000, 1125}}) == 825, "a fallback stops at the next selected capacity");
    // Two ranges: 200 (-> 358) and 745 (-> 1125): the worst set is {358, 1125},
    // (100 + 300 + max(30, 40)) x 1.5 = 660 ({358, 745}: 438).
    CHECK(env({{1, 150}, {700, 745}}) == 660, "ranges are unioned; each selected capacity has its fallback");

    // Prebuilt and generated capacities in one list (the reachable resident
    // sets of both kinds), exact bytes. Prebuilt bundles: 2 x weights +
    // 160 MiB resident, load transient weights / 4 on cpu_and_ane; generated
    // capacities: the Nemotron templates' 137 MiB + 121 MiB, margin 1.0.
    constexpr uint64_t MiB = 1024ull * 1024;
    auto pre = [](int frames, uint64_t weights) {
        CoremlDiarizerCharge c{frames};
        c.prebuilt = true;
        c.weights_bytes = weights;
        return c;
    };
    const CoremlDiarizerCharge g358{358, true, 137 * MiB, 121 * MiB, 1.0};
    const CoremlDiarizerCharge g1125{1125, true, 137 * MiB, 121 * MiB, 1.0};
    auto mixed = [&](std::vector<CoremlDiarizerCharge> caps) {
        return coreml_diarizers_charge(caps, {{1, 300}}, CoremlDiarizerPrewarm::minimal, CoremlFitUnits::cpu_and_ane);
    };
    // A broken prebuilt 358 (no weights), a 200 MiB prebuilt 745 and a
    // generated 1125: 358 alone (160 MiB), 745 in its place (560 + 50) or
    // 1125 (258): 610 MiB, holding a prebuilt bundle.
    const CoremlDiarizersCharge l1 = mixed({pre(358, 0), pre(745, 200 * MiB), g1125});
    CHECK(l1.charge.resident == 560 * MiB && l1.charge.transient == 50 * MiB && l1.prebuilt,
          "broken prebuilt 358 + prebuilt 745 + generated 1125: the 745 fallback, 610 MiB");
    // A generated 358 and only a prebuilt 745: 358 (258) or 745 in its place
    // (610), never both: 610 MiB.
    const CoremlDiarizersCharge l2 = mixed({g358, pre(745, 200 * MiB)});
    CHECK(l2.charge.resident == 560 * MiB && l2.charge.transient == 50 * MiB && l2.prebuilt,
          "generated 358 + prebuilt 745: the larger of the two exclusive sets, 610 MiB");
    // Generated capacities alone: no prebuilt in the set (a validated envelope).
    const CoremlDiarizersCharge g = mixed({g358, g1125});
    CHECK(g.charge.resident == 137 * MiB && g.charge.transient == 121 * MiB && !g.prebuilt,
          "generated 358 and 1125: one capacity at a time, 258 MiB");
    // Generated templates of one size (the Nemotron case): falling back costs
    // nothing more than the capacity itself, 137 + 121 once.
    const std::vector<CoremlDiarizerCharge> alike = {gen(358, 137, 121, 1.0), gen(745, 137, 121, 1.0),
                                                     gen(1125, 137, 121, 1.0)};
    CHECK(coreml_generated_diarizer_envelope(alike, {{1, 300}}) == 258,
          "alike capacities: one resident, one transient");
    // An adjacent prebuilt 358 with generated 745 and 1125: a short workload
    // selects only the prebuilt bundle, but if it fails the runtime loads the
    // generated 745 (or 1125).
    const std::vector<CoremlDiarizerCharge> beside = {CoremlDiarizerCharge{358}, gen(745, 137, 121, 1.0),
                                                      gen(1125, 137, 121, 1.0)};
    CHECK(coreml_generated_diarizer_envelope(beside, {{1, 300}}) == 258,
          "a failing prebuilt 358 is charged at the generated capacity that replaces it");
    // Saturates instead of wrapping.
    const std::vector<CoremlDiarizerCharge> huge = {gen(358, UINT64_MAX - 1, UINT64_MAX - 1, 1.25)};
    CHECK(coreml_generated_diarizer_envelope(huge, {{1, 358}}) == UINT64_MAX, "saturating arithmetic");

    // prewarm = all loads every capacity at construction, whatever the calls
    // need: every generated capacity is charged, prebuilt ones never are.
    // (100 + 200 + 300 + max(30, 50, 40)) x 1.5 = 975.
    auto all = [&](std::vector<CoremlFrameRange> ranges) {
        return coreml_generated_diarizer_envelope(caps, ranges, /*every_capacity=*/true);
    };
    CHECK(all({{1, 358}}) == 975, "prewarm all: a short range still charges every generated capacity");
    CHECK(all({}) == 975, "prewarm all: no ranges, every generated capacity");
    CHECK(all({{1, 150}}) == 975, "prewarm all: a range only the prebuilt capacity covers");
    CHECK(coreml_generated_diarizer_envelope({CoremlDiarizerCharge{200}}, {}, true) == 0,
          "prewarm all: prebuilt capacities alone charge nothing");
}

// Sortformer v2.1: an AOSC stream's step slab grows from the first chunk to
// the full speaker cache and FIFO plus one chunk (409 frames by default), so
// every capacity up to it loads whatever the input's length. Prebuilt 128
// and 256 (220 MiB weights each) with the generated 410 (the template's
// 137 MiB resident, 121 MiB transient, margin 1.0), for a 5 s input (63
// encoder frames), exact bytes.
void case_sortformer_aosc_diarizer_charge() {
    constexpr uint64_t MiB = 1024ull * 1024;
    CHECK(sortformer_default_aosc_slab_frames(80) == 409, "the default AOSC slab is 409 encoder frames");
    const std::vector<CoremlFrameRange> offline = sortformer_diarizer_demand(63, 0);
    const std::vector<CoremlFrameRange> aosc = sortformer_diarizer_demand(63, sortformer_default_aosc_slab_frames(80));
    CHECK(offline.size() == 1 && offline[0].min_frames == 1 && offline[0].max_frames == 63,
          "without AOSC streaming the demand is every offline pass up to the input's length");
    CHECK(aosc.size() == 2 && aosc[1].min_frames == 1 && aosc[1].max_frames == 409,
          "with AOSC streaming the demand covers every slab from 1 to 409 frames");
    auto pre = [](int frames, uint64_t weights) {
        CoremlDiarizerCharge c{frames};
        c.prebuilt = true;
        c.weights_bytes = weights;
        return c;
    };
    const std::vector<CoremlDiarizerCharge> caps = {pre(128, 220 * MiB), pre(256, 220 * MiB),
                                                    CoremlDiarizerCharge{410, true, 137 * MiB, 121 * MiB, 1.0}};
    auto charge = [&](const std::vector<CoremlFrameRange> & demand) {
        return coreml_diarizers_charge(caps, demand, CoremlDiarizerPrewarm::minimal, CoremlFitUnits::cpu_and_ane);
    };
    // Offline only: 128 (construction and the pass), falling back to 256 or
    // 410 one at a time; the worst is one bundle, 2 x 220 + 160 = 600 MiB
    // resident and its 55 MiB load transient.
    const CoremlDiarizersCharge before = charge(offline);
    CHECK(before.charge.resident == 600 * MiB && before.charge.transient == 55 * MiB && before.prebuilt,
          "offline demand: one capacity at a time, 655 MiB");
    // AOSC: 128, 256 and 410 all stay resident: 2 x 440 + 160 + 137 =
    // 1177 MiB, plus the larger transient (the generated 121): 1298 MiB.
    const CoremlDiarizersCharge after = charge(aosc);
    CHECK(after.charge.resident == 1177 * MiB && after.charge.transient == 121 * MiB && after.prebuilt,
          "AOSC demand: every capacity up to the full slab resident, 1298 MiB");
    // A budget between the two: the offline charge fits, the stream's does not.
    auto fits = [](const CoremlDiarizersCharge & c) {
        FitResult r;
        r.device_shares_host_memory = true;
        r.device_free_bytes = 1000 * MiB + 1000 * MiB;
        apply_coreml_verdicts(r, 1000 * MiB, true, "", c.charge, false, CoremlCharge{});
        return r.coreml.fits;
    };
    CHECK(fits(before) && !fits(after), "a 1000 MiB Core ML budget: refused once the AOSC slabs are charged");

    // A generated 410 and an adjacent prebuilt 512 (220 MiB weights), prewarm
    // minimal, a 300 s projection (3750 frames, longer than both). The AOSC
    // slabs load 410; a shorter offline call of 500 frames loads 512 while
    // 410 stays resident. Charging the offline pass only at 3750 frames (no
    // capacity) left 410 alone, which falls back to 512 one at a time:
    // 600 + 55 = 655 MiB. Every offline length up to 3750 holds both:
    // 600 + 137 = 737 MiB resident plus the larger transient (121): 858 MiB.
    const std::vector<CoremlDiarizerCharge> mixed = {CoremlDiarizerCharge{410, true, 137 * MiB, 121 * MiB, 1.0},
                                                     pre(512, 220 * MiB)};
    const std::vector<CoremlFrameRange> long_input =
        sortformer_diarizer_demand(3750, sortformer_default_aosc_slab_frames(80));
    const CoremlDiarizersCharge reachable =
        coreml_diarizers_charge(mixed, long_input, CoremlDiarizerPrewarm::minimal, CoremlFitUnits::cpu_and_ane);
    CHECK(reachable.charge.resident == 737 * MiB && reachable.charge.transient == 121 * MiB && reachable.prebuilt,
          "a 3750-frame projection charges the 410 and the 512 a shorter offline call loads: 858 MiB");
    const CoremlDiarizersCharge single_length = coreml_diarizers_charge(
        mixed, {CoremlFrameRange{3750, 3750}, CoremlFrameRange{1, 409}}, CoremlDiarizerPrewarm::minimal,
        CoremlFitUnits::cpu_and_ane);
    CHECK(single_length.charge.resident == 600 * MiB && single_length.charge.transient == 55 * MiB,
          "the offline length alone reaches one capacity at a time: 655 MiB");
    // 700 MiB available for Core ML: the residents alone (737 MiB) exceed it.
    auto fits_in = [](const CoremlDiarizersCharge & c, uint64_t coreml_room) {
        FitResult r;
        r.device_shares_host_memory = true;
        r.device_free_bytes = 1000 * MiB + coreml_room;
        apply_coreml_verdicts(r, 1000 * MiB, true, "", c.charge, false, CoremlCharge{});
        return r.coreml.fits;
    };
    CHECK(fits_in(single_length, 700 * MiB) && !fits_in(reachable, 700 * MiB),
          "700 MiB for Core ML: refused once the shorter offline calls are charged");
}

// coreml.validated: true only when the charged bytes are all generated
// envelopes. A prebuilt diarizer or encoder charge in the bytes is today's
// unvalidated estimate.
void case_coreml_verdicts_validated() {
    auto verdict = [](uint64_t prebuilt_diarizers, bool encoder_prebuilt, uint64_t generated) {
        FitResult r;
        r.device_shares_host_memory = true;
        r.device_free_bytes = uint64_t(1) << 40;
        r.coreml_bytes = prebuilt_diarizers;
        apply_coreml_verdicts(r, 1000 + prebuilt_diarizers, true, "", CoremlCharge{prebuilt_diarizers, 0},
                              encoder_prebuilt, CoremlCharge{encoder_prebuilt ? 77u : 0u, 0}, CoremlCharge{generated, 0});
        return r;
    };
    const FitResult generated_only = verdict(0, false, 500);
    CHECK(generated_only.coreml.validated && generated_only.coreml.bytes == 500,
          "validated: only generated capacities are charged");
    const FitResult with_prebuilt = verdict(300, false, 500);
    CHECK(!with_prebuilt.coreml.validated && with_prebuilt.coreml.bytes == 800,
          "not validated: a prebuilt diarizer charge is in the bytes");
    const FitResult with_encoder = verdict(0, true, 500);
    CHECK(!with_encoder.coreml.validated && with_encoder.coreml.bytes == 577,
          "not validated: a prebuilt encoder envelope is in the bytes");
    CHECK(!verdict(0, false, 0).coreml.validated, "not validated: nothing generated is charged");
    // Residents add up; only the largest transient counts (one Core ML job at a time).
    FitResult r;
    r.device_shares_host_memory = true;
    r.device_free_bytes = uint64_t(1) << 40;
    apply_coreml_verdicts(r, 1000, true, "", CoremlCharge{}, true, CoremlCharge{77, 50}, CoremlCharge{400, 100});
    CHECK(r.coreml.bytes == 400 + 77 + 100 && !r.coreml.validated,
          "generated and encoder residents add up, the larger transient counts once");
    // A decoder sidecar is charged without an encoder route, and beside one.
    FitResult decoder_only;
    decoder_only.device_free_bytes = uint64_t(1) << 40;
    apply_coreml_verdicts(decoder_only, 1000, true, "", CoremlCharge{}, false, CoremlCharge{}, CoremlCharge{},
                          CoremlCharge{30, 8});
    CHECK(decoder_only.coreml.bytes == 30 + 8 && decoder_only.coreml.encoder_route == "none" &&
              !decoder_only.coreml.validated,
          "a decoder sidecar is charged with no encoder route, and is not a validated envelope");
    FitResult with_decoder;
    with_decoder.device_free_bytes = uint64_t(1) << 40;
    apply_coreml_verdicts(with_decoder, 1000, true, "", CoremlCharge{}, true, CoremlCharge{77, 50}, CoremlCharge{},
                          CoremlCharge{30, 8});
    CHECK(with_decoder.coreml.bytes == 77 + 30 + 50,
          "encoder and decoder residents add up, the larger transient counts once");
    FitResult disabled;
    disabled.device_free_bytes = uint64_t(1) << 40;
    apply_coreml_verdicts(disabled, 1000, false, "use=off", CoremlCharge{}, false, CoremlCharge{}, CoremlCharge{},
                          CoremlCharge{30, 8});
    CHECK(disabled.coreml.bytes == 0, "a decoder sidecar is not charged with Core ML off");
}

}  // namespace


#if defined(QVAC_COREML_HAVE_GGML)
// ---- generated sidecar ----------------------------------------------------------------

// The fake on-device compile: a "bundle" holding the package's weights.
std::string fake_compile(const std::string & pkg, const std::string & out) {
    std::error_code ec;
    fs::create_directories(fs::path(out) / "weights", ec);
    fs::copy_file(fs::path(pkg) / "Data/com.apple.CoreML/weights/weight.bin", fs::path(out) / "weights/weight.bin", ec);
    if (ec) return ec.message();
    write_text(fs::path(out) / "model.mil", "fake program");
    write_text(fs::path(out) / "coremldata.bin", "fake");
    return {};
}

std::atomic<int> g_generated_loads{0};
std::atomic<int> g_generated_leases{0};

// Loads like an engine's LoadFn: under the artifact's lease, and the
// "bundle" must hold the generated weights.
pcm::LoadResult generated_load(const pcm::LoadRequest & req) {
    pcm::LoadResult r;
    if (!pcm::generation::begin_load(req, r)) return r;
    if (r.lease_fd >= 0) ++g_generated_leases;
    if (fs::file_size(fs::path(req.artifact_path) / "weights/weight.bin") == 4064) {
        ++g_generated_loads;
        r.model = std::make_shared<FakeEncoder>();
    } else {
        r.error = pcm::Error::deterministic("not the generated bundle");
    }
    pcm::generation::end_load(req, r);
    return r;
}

// The toy-stateless template's GGUF: architecture qvac-toy, kind stateless.
void write_toy_gguf(const fs::path & path, const char * kind, float scale) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "qvac-toy");
    gguf_set_val_str(g, "qvac_toy.kind", kind);
    ggml_init_params p{ggml_tensor_overhead() * 8 + 64 * 1024, nullptr, false};
    ggml_context * ctx = ggml_init(p);
    auto add = [&](const char * name, int64_t ne0, int64_t ne1) {
        ggml_tensor * t = ne1 > 1 ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, ne1)
                                  : ggml_new_tensor_1d(ctx, GGML_TYPE_F32, ne0);
        ggml_set_name(t, name);
        float * d = static_cast<float *>(t->data);
        for (int64_t i = 0; i < ggml_nelements(t); ++i) d[i] = scale * static_cast<float>((i % 17) - 8) / 16.0f;
        gguf_add_tensor(g, t);
    };
    add("toy.w1", 8, 32);
    add("toy.b1", 32, 1);
    add("toy.w2", 48, 32);
    add("toy.b2", 48, 1);
    gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
}

void case_generated_sidecar() {
    const fs::path dir = make_temp_dir("generated");
    // The toy template, validated for cpu_and_ane, under a development template directory.
    const fs::path templates = dir / "templates";
    fs::create_directories(templates);
    fs::copy(fs::path(QVAC_COREML_TOY_TEMPLATES) / "toy-stateless", templates / "toy-stateless");
    {
        std::ifstream in(templates / "toy-stateless" / "template.json");
        std::string j((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string from = "\"validated_for\": []";
        const size_t at = j.find(from);
        CHECK(at != std::string::npos, "the toy template lists validated_for");
        if (at == std::string::npos) return;
        j.replace(at, from.size(), "\"validated_for\": [{\"units\": \"cpu_and_ane\", \"os\": \"test\", \"chip\": \"test\"}]");
        write_text(templates / "toy-stateless" / "template.json", j);
    }
    ::setenv("QVAC_COREML_TEMPLATE_DIR", templates.c_str(), 1);
    const fs::path gguf = dir / "m.gguf";
    write_toy_gguf(gguf, "stateless", 1.0f);
    const fs::path other = dir / "other.gguf";
    write_toy_gguf(other, "multi", 1.0f);
    pcm::generation::set_compile_override(&fake_compile);

    pcm::Config cfg = fast_config();
    cfg.platform = pcm::Platform::macos;
    cfg.os = pcm::OsVersion{15, 7, 0};
    auto m = pcm::Manager::create(cfg);

    CoremlOptions opts;
    opts.cache_dir = (dir / "cache").string();
    opts.wait = CoremlOptions::Wait::construct;
    opts.prewarm = CoremlOptions::Prewarm::all;

    auto request_for = [&](const pcm::generation::Candidate * c, const fs::path & model) {
        SidecarRequest r;
        r.stage = "diarizer-358";
        r.path = (dir / "m-diarizer-358.mlmodelc").string();  // absent: no prebuilt
        r.present = false;
        r.stage_default = pcm::ComputeUnits::cpu_and_ane;
        r.load_fn = &generated_load;
        r.geometry = sidecar_geometry(SidecarLoader::diarizer, {358});
        r.minimal = true;
        r.generated = c;
        pcm::generation::source_stat(model.string(), r.source);
        return r;
    };

    std::vector<pcm::generation::Candidate> probed;
    uint64_t envelope_before = 0;
    {
        CoremlSidecars sidecars(opts, m);
        CHECK(sidecars.generation_status().supported, "generation is supported with a cache directory on macOS 15");
        probed = pcm::generation::probe({"toy-stateless", "no-such-template"}, gguf.string(), sidecars.resolved());
        CHECK(probed.size() == 2 && probed[0].available && probed[0].matched, "the template matches its GGUF");
        CHECK(probed.size() == 2 && !probed[1].available, "an unknown template is unavailable");
        if (probed.size() != 2 || !probed[0].matched) return;
        CHECK(probed[0].memory.weight_bin_size == 4064 && probed[0].memory.validated_units.size() == 1,
              "the template's memory section is read");
        envelope_before = pcm::generation::envelope_bytes(probed[0].memory, pcm::ComputeUnits::cpu_and_ane);
        // resident 4064 + 2 x (8 + 48) x 4 = 4512; transient max(generation peak + 8 MiB + 2032, 1016); x1.25.
        const double transient = static_cast<double>(probed[0].memory.generation_peak_bytes) + 8388608.0 + 2032.0;
        CHECK(envelope_before == static_cast<uint64_t>(std::ceil((4512.0 + transient) * 1.25)),
              "envelope arithmetic (default factors)");
        auto slot = sidecars.add(request_for(&probed[0], gguf));
        CHECK(slot->spec().route == pcm::Route::generate, "no prebuilt and a matching template: route generate");
        CHECK(slot->spec().artifact_path.empty() && slot->spec().prepare_fn != nullptr, "the prepare job supplies the path");
        CHECK(slot->spec().ane_compile_reserve_bytes == static_cast<uint64_t>(std::ceil(4064 * 1.6)),
              "the cold-compile reserve comes from the template");
        sidecars.start();
        CHECK(slot->state() == pcm::SlotState::ready, "generated, compiled and loaded during construction");
        const pcm::SlotStatus st = slot->status();
        CHECK(st.route == pcm::StatusRoute::generated, "status route generated");
        CHECK(st.path.find("qvac-coreml-v1/artifacts/toy-stateless.") != std::string::npos, "the artifact is in the cache");
        CHECK(g_generated_loads == 1 && g_generated_leases == 1, "the load held the artifact's lease");
        CHECK(sidecars.status_json().find("\"generated\"") != std::string::npos, "status JSON");

        CHECK(sidecars.generation_status().supported, "a registered generated route keeps generation supported");

        // Unvalidated units and a mismatching GGUF give no route, and a
        // status-only slot that status and the construction group list.
        CoremlOptions gpu = opts;
        gpu.compute_units = "cpu_and_gpu";
        CoremlSidecars gpu_sidecars(gpu, m);
        CHECK(gpu_sidecars.plan(request_for(&probed[0], gguf)).route == pcm::Route::none &&
                  gpu_sidecars.plan(request_for(&probed[0], gguf)).reason == "unvalidated_units",
              "units the template was not validated for suppress generation");
        gpu_sidecars.add(request_for(&probed[0], gguf));
        CHECK(gpu_sidecars.slots().size() == 1 && gpu_sidecars.slots()[0]->spec().route == pcm::Route::none,
              "a suppressed route keeps a status-only slot");
        CHECK(!gpu_sidecars.generation_status().supported &&
                  gpu_sidecars.generation_status().reason == "unvalidated_units",
              "every generated route suppressed for the units: generation reason unvalidated_units");
        const std::string gpu_status = gpu_sidecars.status_json();
        CHECK(gpu_status.find("\"generation\":{\"reason\":\"unvalidated_units\",\"supported\":false}") !=
                  std::string::npos,
              "status JSON: generation.reason unvalidated_units");
        CHECK(gpu_status.find("\"stage\":\"diarizer-358\"") != std::string::npos &&
                  gpu_status.find("\"state\":\"unsupported(unvalidated_units)\"") != std::string::npos,
              "status JSON: the slot reports unsupported(unvalidated_units)");
        gpu_sidecars.start();
        const std::string gpu_group = gpu_sidecars.construction_json();
        CHECK(gpu_group.find("\"slots\":[]") != std::string::npos &&
                  gpu_group.find("\"skipped_route_none\":[{") != std::string::npos &&
                  gpu_group.find("unsupported(unvalidated_units)") != std::string::npos,
              "construction JSON: the suppressed slot is skipped, nothing is loaded");

        const std::vector<pcm::generation::Candidate> mismatch =
            pcm::generation::probe({"toy-stateless"}, other.string(), sidecars.resolved());
        CHECK(!mismatch.empty() && mismatch[0].available && !mismatch[0].matched, "another GGUF does not match");
        if (mismatch.empty()) return;
        CHECK(sidecars.plan(request_for(&mismatch[0], other)).none_state == pcm::SlotState::no_template,
              "a mismatching GGUF reports no_template");
        CoremlSidecars other_sidecars(opts, m);
        CHECK(other_sidecars.add(request_for(&mismatch[0], other))->spec().route == pcm::Route::none,
              "a mismatching GGUF gets a status-only slot");
        CHECK(other_sidecars.generation_status().supported && other_sidecars.generation_status().reason.empty(),
              "no_template is not a units suppression: generation stays supported");
        const std::string other_status = other_sidecars.status_json();
        CHECK(other_status.find("\"generation\":{\"reason\":null,\"supported\":true}") != std::string::npos &&
                  other_status.find("\"state\":\"no_template\"") != std::string::npos,
              "status JSON: the slot reports no_template");
        other_sidecars.start();
        const std::string other_group = other_sidecars.construction_json();
        CHECK(other_group.find("\"slots\":[]") != std::string::npos &&
                  other_group.find("\"skipped_route_none\":[{") != std::string::npos &&
                  other_group.find("no_template") != std::string::npos,
              "construction JSON: the no_template slot is skipped");
        CoremlOptions no_cache = opts;
        no_cache.cache_dir = "";
        CoremlSidecars no_cache_sidecars(no_cache, m);
        CHECK(!no_cache_sidecars.generation_status().supported &&
                  no_cache_sidecars.generation_status().reason == "no_cache_dir",
              "no cache directory, no generation");
        CHECK(no_cache_sidecars.plan(request_for(&probed[0], gguf)).route == pcm::Route::none, "and no route");

        // Near the budget: the ggml-only fit passes and the Core ML-inclusive
        // one does not, so the instance is memory-degraded (use = off).
        CoremlOptions budgeted = opts;
        budgeted.memory_budget_bytes = int64_t(1) << 30;
        CHECK(CoremlSidecars(budgeted, m).generation_status().supported, "a budget alone leaves generation on");
        CoremlSidecars degraded(budgeted, m, /*memory_degraded=*/true);
        CHECK(!degraded.generation_status().supported && degraded.generation_status().reason == "memory",
              "memory-degraded: generation is off, reason memory");
        CHECK(degraded.plan(request_for(&probed[0], gguf)).route == pcm::Route::none &&
                  degraded.plan(request_for(&probed[0], gguf)).none_state == pcm::SlotState::disabled,
              "memory-degraded: no generate route");

        // The fit's per-capacity charge equals the template's envelope when one capacity loads.
        const pcm::generation::TemplateMemory & mem = probed[0].memory;
        const std::vector<CoremlDiarizerCharge> one = {
            {358, true, pcm::generation::resident_bytes(mem),
             pcm::generation::transient_bytes(mem, pcm::ComputeUnits::cpu_and_ane), mem.margin}};
        CHECK(coreml_generated_diarizer_envelope(one, {{1, 358}}) == envelope_before,
              "the fit charge of one generated capacity is the template's envelope");
    }
    {
        // The next instance finds the artifact: route generate again (plan()
        // never reads the cache), status route cached, nothing compiled.
        CoremlSidecars sidecars(opts, m);
        const std::vector<pcm::generation::Candidate> again =
            pcm::generation::probe({"toy-stateless"}, gguf.string(), sidecars.resolved());
        CHECK(!again.empty() && again[0].matched, "the template still matches");
        if (again.empty()) return;
        CHECK(pcm::generation::envelope_bytes(again[0].memory, pcm::ComputeUnits::cpu_and_ane) == envelope_before,
              "fit-stable: the generated envelope is the same once the artifact exists");
        auto slot = sidecars.add(request_for(&again[0], gguf));
        CHECK(slot->spec().route == pcm::Route::generate, "fit-stable: the route is the same once the artifact exists");
        sidecars.start();
        CHECK(slot->state() == pcm::SlotState::ready && slot->status().route == pcm::StatusRoute::cached,
              "the second instance adopts the cached artifact");
        CHECK(g_generated_loads == 2, "loaded again from the cache");
    }
    pcm::generation::set_compile_override(nullptr);
    ::unsetenv("QVAC_COREML_TEMPLATE_DIR");
}

// The encoder's generate route: template choice, request and fit charge.
void case_generated_encoder() {
    const fs::path dir = make_temp_dir("generated-encoder");
    const fs::path templates = dir / "templates";
    fs::create_directories(templates);
    fs::copy(fs::path(QVAC_COREML_TOY_TEMPLATES) / "toy-stateless", templates / "toy-stateless");
    {
        // Validated for its own default units (all) only.
        std::ifstream in(templates / "toy-stateless" / "template.json");
        std::string j((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string from = "\"validated_for\": []";
        const size_t at = j.find(from);
        CHECK(at != std::string::npos, "the toy template lists validated_for");
        if (at == std::string::npos) return;
        j.replace(at, from.size(), "\"validated_for\": [{\"units\": \"all\", \"os\": \"test\", \"chip\": \"test\"}]");
        write_text(templates / "toy-stateless" / "template.json", j);
    }
    ::setenv("QVAC_COREML_TEMPLATE_DIR", templates.c_str(), 1);
    const fs::path gguf = dir / "m.gguf";
    write_toy_gguf(gguf, "stateless", 1.0f);
    const fs::path other = dir / "other.gguf";
    write_toy_gguf(other, "multi", 1.0f);
    pcm::generation::set_compile_override(&fake_compile);

    pcm::Config cfg = fast_config();
    cfg.platform = pcm::Platform::macos;
    cfg.os = pcm::OsVersion{15, 7, 0};
    auto m = pcm::Manager::create(cfg);
    CoremlOptions opts;
    opts.cache_dir = (dir / "cache").string();
    opts.wait = CoremlOptions::Wait::construct;

    // The library's encoder template ids are distinct.
    const std::vector<std::string> & ids = encoder_template_ids();
    CHECK(!ids.empty() && std::set<std::string>(ids.begin(), ids.end()).size() == ids.size(),
          "encoder template ids are distinct");

    const std::string bundle = (dir / "m-encoder.mlmodelc").string();  // absent
    auto request_for = [&](const pcm::generation::Candidate * c, const fs::path & model) {
        pcm::SourceStat source;
        pcm::generation::source_stat(model.string(), source);
        return encoder_request("encoder", bundle, false, false, true, &generated_load, c, source);
    };
    auto charge_sum = [](const CoremlCharge & c) { return c.resident + c.transient; };

    CoremlSidecars sidecars(opts, m);
    const std::vector<pcm::generation::Candidate> probed =
        pcm::generation::probe({"no-such-template", "toy-stateless"}, gguf.string(), sidecars.resolved());
    const std::vector<pcm::generation::Candidate> mismatch =
        pcm::generation::probe({"no-such-template", "toy-stateless"}, other.string(), sidecars.resolved());
    CHECK(probed.size() == 2 && mismatch.size() == 2, "probed both templates");
    if (probed.size() != 2 || mismatch.size() != 2) return;
    CHECK(pick_encoder_template(probed) == &probed[1], "the matching template is chosen");
    CHECK(pick_encoder_template(mismatch) == &mismatch[1] && !mismatch[1].matched,
          "with no match, a template the library has (its route reports no_template)");
    CHECK(pick_encoder_template({probed[0]}) == nullptr, "no template the library has: prebuilt only");
    CHECK(pick_encoder_template({}) == nullptr, "no probe: prebuilt only");

    // With no match, the no_template reason is the one of the template
    // traced from the GGUF's model type (an IndicConformer GGUF, model type
    // ctc, gets the CTC template's vocabulary reason, not the EOU one's).
    std::vector<pcm::generation::Candidate> none;
    for (const std::string & id : ids) {
        pcm::generation::Candidate c;
        c.template_id = id;
        c.available = true;
        c.reason = "refused by " + id;
        none.push_back(c);
    }
    for (const pcm::generation::Candidate & c : none) {
        const std::string type = encoder_template_model_type(c.template_id);
        CHECK(!type.empty() && pick_encoder_template(none, type) == &c,
              (c.template_id + ": a GGUF of its model type gets its reason").c_str());
    }
    CHECK(pick_encoder_template(none) == &none[0], "no model type: the first template the library has");
    CHECK(pick_encoder_template(none, "nemotron") == &none[0], "no template of that model type: the first");
    std::vector<pcm::generation::Candidate> ctc_missing = none;
    for (pcm::generation::Candidate & c : ctc_missing) {
        if (encoder_template_model_type(c.template_id) == "ctc") c.available = false;
    }
    CHECK(pick_encoder_template(ctc_missing, "ctc") == &ctc_missing[0],
          "the model type's template not in the library: the first one it has");
    std::vector<pcm::generation::Candidate> one_matches = none;
    one_matches[0].matched = true;
    CHECK(pick_encoder_template(one_matches, "ctc") == &one_matches[0], "a matching template always wins");
    CHECK(encoder_template_model_type("no-such-template").empty(), "an unlisted id has no model type");

    const SidecarRequest req = request_for(&probed[1], gguf);
    CHECK(req.stage == "encoder" && req.generated == &probed[1] && !req.present, "a generated request");
    CHECK(req.stage_default == pcm::ComputeUnits::all, "the template's default units are the stage default");
    CHECK(req.geometry == sidecar_geometry(SidecarLoader::encoder), "the encoder loader's geometry");
    const SidecarRequest prebuilt = encoder_request("encoder", bundle, true, true, true, &generated_load,
                                                    &probed[1], req.source);
    CHECK(prebuilt.generated == nullptr && prebuilt.stage_default == pcm::ComputeUnits::cpu_and_ane,
          "a bundle beside the GGUF wins and keeps its export's default units");
    CHECK(encoder_request("bypass-encoder", bundle, true, false, false, nullptr, nullptr, {}).geometry ==
              sidecar_geometry(SidecarLoader::bypass_encoder),
          "the bypass encoder keeps its loader");

    const pcm::generation::TemplateMemory & mem = probed[1].memory;
    const uint64_t envelope = pcm::generation::envelope_bytes(mem, pcm::ComputeUnits::all);
    const CoremlCharge charge = encoder_generated_charge(sidecars, req);
    CHECK(charge_sum(charge) == envelope, "the generated encoder charge is the template's envelope");
    CHECK(charge.resident ==
              static_cast<uint64_t>(std::ceil(static_cast<double>(pcm::generation::resident_bytes(mem)) * 1.25)),
          "its resident part is the margined resident bytes");
    CHECK(charge_sum(encoder_generated_charge(sidecars, prebuilt)) == 0, "a prebuilt bundle is not charged here");
    CHECK(charge_sum(encoder_generated_charge(sidecars, request_for(&mismatch[1], other))) == 0,
          "a mismatching GGUF is not charged");
    CoremlOptions gpu = opts;
    gpu.compute_units = "cpu_and_gpu";
    CoremlSidecars gpu_sidecars(gpu, m);
    CHECK(charge_sum(encoder_generated_charge(gpu_sidecars, req)) == 0, "unvalidated units are not charged");

    // The slot generates, then the charge is unchanged (plan() never reads the cache).
    auto slot = sidecars.add(req);
    CHECK(slot->spec().route == pcm::Route::generate, "route generate");
    sidecars.start();
    CHECK(slot->state() == pcm::SlotState::ready && slot->status().route == pcm::StatusRoute::generated,
          "generated and loaded");
    const std::vector<pcm::generation::Candidate> again =
        pcm::generation::probe({"toy-stateless"}, gguf.string(), sidecars.resolved());
    CHECK(!again.empty() && charge_sum(encoder_generated_charge(sidecars, request_for(&again[0], gguf))) == envelope,
          "fit-stable: the same charge once the artifact exists");

    pcm::generation::set_compile_override(nullptr);
    ::unsetenv("QVAC_COREML_TEMPLATE_DIR");
}

// The EOU encoder template is traced at the mel width of a default EOU
// stream's full window, so every steady-state window fits it exactly.
void case_eou_window() {
    const StreamingOptions defaults;
    const int chunk_ms = resolve_transcription_chunk_ms(defaults.chunk_ms, /*full_eu=*/false);
    const int sr = 16000, hop = 160;  // every EOU GGUF's preprocessor
    const int window_samples = sr * defaults.left_context_ms / 1000 + sr * chunk_ms / 1000 +
                               sr * defaults.right_lookahead_ms / 1000;
    const int window_mel = 1 + window_samples / hop;
    CHECK(window_mel == 1301, "the default EOU stream window is 1301 mel frames");
    const std::vector<std::string> & ids = encoder_template_ids();
    CHECK(std::find(ids.begin(), ids.end(), "parakeet-eou-120m-f" + std::to_string(window_mel)) != ids.end(),
          "the EOU encoder template is traced at that window");
}

// The offline encoder templates are traced at 15 s, the capacity the TDT
// route serves in one pass and the CTC and Unified RNN-T routes tile
// (1 + 240000 / 160 mel frames).
void case_offline_encoder_templates() {
    const int window_mel = 1 + 16000 * 15 / 160;
    CHECK(window_mel == 1501, "15 s is 1501 mel frames");
    const std::vector<std::string> & ids = encoder_template_ids();
    const std::string suffix = "-600m-f" + std::to_string(window_mel) + "-p6";
    CHECK(std::find(ids.begin(), ids.end(), "parakeet-tdt" + suffix) != ids.end(),
          "the TDT 0.6B template is traced at 15 s with 6-bit weights");
    CHECK(std::find(ids.begin(), ids.end(), "parakeet-ctc" + suffix) != ids.end(),
          "the CTC 0.6B template is traced at 15 s with 6-bit weights");
    CHECK(std::find(ids.begin(), ids.end(), "parakeet-unified" + suffix) != ids.end(),
          "the Unified RNN-T 0.6B template is traced at 15 s with 6-bit weights");

    // Each id's model type is the one its template.json matches.
    for (const std::string & id : ids) {
        std::ifstream in(std::string(PARAKEET_COREML_TEMPLATES) + "/" + id + "/template.json");
        const std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string key = "\"parakeet.model.type\": \"";
        const size_t at = text.find(key);
        const size_t end = at == std::string::npos ? at : text.find('"', at + key.size());
        const std::string matched = end == std::string::npos ? "" : text.substr(at + key.size(), end - at - key.size());
        CHECK(!matched.empty() && matched == encoder_template_model_type(id),
              (id + ": the model type its template.json matches (" + matched + ")").c_str());
    }
}

// Each encoder template's capacity is its traced `mel` input, and a slot is
// generated only when the route that registered it is generate.
void case_encoder_slot_capacity() {
    for (const std::string & id : encoder_template_ids()) {
        std::ifstream in(std::string(PARAKEET_COREML_TEMPLATES) + "/" + id + "/template.json");
        const nlohmann::json t = nlohmann::json::parse(in, nullptr, false);
        int traced = 0;
        if (t.is_object() && t.contains("functions")) {
            for (const auto & input : t["functions"][0]["inputs"]) {
                if (input.value("name", "") == "mel") traced = input["shape"].back().get<int>();
            }
        }
        CHECK(traced > 0 && traced == encoder_template_mel_frames(id),
              (id + ": the capacity is its traced mel input (" + std::to_string(traced) + ")").c_str());
    }
    CHECK(encoder_template_mel_frames("no-such-template") == 0, "an unlisted id has no capacity");

    pcm::generation::Candidate matched;
    matched.template_id = "parakeet-ctc-600m-f1501-p6";
    matched.available = true;
    matched.matched = true;
    const std::string bundle = "/nonexistent/m-encoder.mlmodelc";
    // The probe matched, but the bundle was published beside the GGUF before
    // the request was made: the request and the plan choose the prebuilt.
    const SidecarRequest prebuilt =
        encoder_request("encoder", bundle, /*present=*/true, false, true, nullptr, &matched, {});
    CHECK(prebuilt.generated == nullptr, "a present bundle drops the matched template from the request");
    CHECK(generated_encoder_mel_frames(prebuilt, pcm::Route::prebuilt) == 0,
          "a prebuilt bundle that won over a matching template: not generated");
    const SidecarRequest generated =
        encoder_request("encoder", bundle, /*present=*/false, false, true, nullptr, &matched, {});
    CHECK(generated_encoder_mel_frames(generated, pcm::Route::generate) == 1501,
          "no bundle and route generate: generated, with the template's 1501-frame capacity");
    CHECK(generated_encoder_mel_frames(generated, pcm::Route::none) == 0,
          "no route (no_template, disabled, unvalidated units): not generated");
}

// A GGUF of the CTC model type whose vocabulary the CTC template does not
// accept (IndicConformer's 5633 tokens, not 1025): its no_template reason
// names that metadata key in the status JSON and in a strict acquisition's
// error, the two diagnostics a caller sees.
void case_template_diagnostic() {
    const fs::path dir = make_temp_dir("template-diagnostic");
    const std::string id = "parakeet-ctc-600m-f1501-p6";
    const std::string key = "parakeet.ctc.vocab_size";
    std::ifstream manifest_in(std::string(PARAKEET_COREML_TEMPLATES) + "/" + id + "/reference-gguf.json");
    const nlohmann::json manifest = nlohmann::json::parse(manifest_in, nullptr, false);
    CHECK(manifest.is_object() && manifest.contains("metadata"), "the CTC template's reference GGUF manifest");
    if (!manifest.is_object() || !manifest.contains("metadata")) return;

    // The reference GGUF's scalar metadata (what the match reads) with the
    // vocabulary changed; no tensors, as the match refuses on metadata first.
    const fs::path twin = dir / "indic-vocab.gguf";
    {
        gguf_context * g = gguf_init_empty();
        bool vocab_set = false;
        for (const auto & e : manifest["metadata"]) {
            const std::string k = e["key"].get<std::string>();
            const char * kc = k.c_str();
            switch (e["gguf_type"].get<int>()) {
                case GGUF_TYPE_UINT32:
                    gguf_set_val_u32(g, kc, k == key ? 5633u : e["value"].get<uint32_t>());
                    vocab_set = vocab_set || k == key;
                    break;
                case GGUF_TYPE_INT32: gguf_set_val_i32(g, kc, e["value"].get<int32_t>()); break;
                case GGUF_TYPE_FLOAT32: gguf_set_val_f32(g, kc, e["value"].get<float>()); break;
                case GGUF_TYPE_BOOL: gguf_set_val_bool(g, kc, e["value"].get<bool>()); break;
                case GGUF_TYPE_STRING: gguf_set_val_str(g, kc, e["value"].get<std::string>().c_str()); break;
                default: break;  // arrays: the tokenizer, which the match does not read
            }
        }
        CHECK(vocab_set, "the reference records the CTC vocabulary as a uint32");
        gguf_write_to_file(g, twin.c_str(), false);
        gguf_free(g);
    }

    ::setenv("QVAC_COREML_TEMPLATE_DIR", PARAKEET_COREML_TEMPLATES, 1);
    pcm::Config cfg = fast_config();
    cfg.platform = pcm::Platform::macos;
    cfg.os = pcm::OsVersion{15, 7, 0};
    auto m = pcm::Manager::create(cfg);
    CoremlOptions opts;
    opts.cache_dir = (dir / "cache").string();
    const std::string bundle = (dir / "indic-vocab-encoder.mlmodelc").string();  // absent

    CoremlSidecars sidecars(opts, m);
    const std::vector<pcm::generation::Candidate> probed = probe_encoder_templates(sidecars, twin.string());
    const pcm::generation::Candidate * picked = pick_encoder_template(probed, "ctc");
    CHECK(picked != nullptr && picked->template_id == id && picked->available && !picked->matched,
          "the CTC template is picked and does not match");
    if (picked == nullptr || picked->matched) {
        ::unsetenv("QVAC_COREML_TEMPLATE_DIR");
        return;
    }
    std::printf("       template-diagnostic: probe reason: %s\n", picked->reason.c_str());
    CHECK(picked->reason.find(key) != std::string::npos, "the probe names the vocabulary key");
    const SidecarRequest request =
        encoder_request("encoder", bundle, false, false, true, &generated_load, picked, pcm::SourceStat{});
    const pcm::Plan plan = sidecars.plan(request);
    CHECK(plan.none_state == pcm::SlotState::no_template && plan.reason.find(key) != std::string::npos,
          "the plan's no_template reason names the vocabulary key");
    auto slot = sidecars.add(request);
    CHECK(slot->status().reason.find(key) != std::string::npos, "the slot keeps that reason");
    CHECK(generated_encoder_mel_frames(request, slot->spec().route) == 0, "a no_template slot is not generated");
    const std::string status = sidecars.status_json();
    std::printf("       template-diagnostic: status: %.400s\n", status.c_str());
    CHECK(status.find("\"state\":\"no_template\"") != std::string::npos && status.find(key) != std::string::npos,
          "the status JSON reports no_template and names the vocabulary key");

    CoremlOptions strict = opts;
    strict.use = CoremlOptions::Use::require;
    CoremlSidecars strict_sidecars(strict, m);
    auto strict_slot = strict_sidecars.add(request);
    std::string error;
    try {
        (void) strict_slot->acquire(pcm::Demand::now);
    } catch (const pcm::CoremlError & e) {
        error = e.what();
    }
    std::printf("       template-diagnostic: require: %s\n", error.c_str());
    CHECK(error.find("no_template") != std::string::npos && error.find(key) != std::string::npos,
          "use = require: the acquisition's error names the vocabulary key");
    ::unsetenv("QVAC_COREML_TEMPLATE_DIR");
    fs::remove_all(dir);
}

// An unmasked fixed-capacity encoder is under-filled by an input that leaves
// a whole encoder frame of its capacity as padding. The long-form plan's
// windows (whole encoder frames of the capacity) fill it; a masked encoder, a
// flexible capacity and the ggml route are never under-filled.
void case_underfilled_capacity() {
    FakeEncoder enc;
    const auto held = [&](int fixed_mel_frames, bool masked) {
        EncoderRouteGeometry g;
        g.fixed_mel_frames = fixed_mel_frames;
        g.masks_mel_padding = masked;
        return EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&enc), g, kFakeLabel, nullptr,
                                    EncoderRoute::Ops{}, false);
    };
    const int capacity = 1 + 16000 * 15 / 160;  // 1501 mel frames, 187 whole encoder frames
    const EncoderRoute unmasked = held(capacity, false);
    CHECK(route_underfills_capacity(unmasked, kSub, 1126), "a 11.25 s input under-fills the 15 s capacity");
    CHECK(route_underfills_capacity(unmasked, kSub, 1401), "a 14 s input under-fills it");
    CHECK(route_underfills_capacity(unmasked, kSub, 1495), "one mel frame short of 187 encoder frames under-fills it");
    CHECK(!route_underfills_capacity(unmasked, kSub, 1496), "187 whole encoder frames fill it");
    CHECK(!route_underfills_capacity(unmasked, kSub, capacity), "the capacity fills it");

    // Every window the long-form plan cuts from a longer input fills it.
    const LongFormPlan plan = routed_plan(unmasked, 6001);
    CHECK(plan.enabled && plan.window_frames == capacity / kSub, "a 60 s input is tiled at the capacity");
    const std::vector<LongFormWindow> windows = plan_long_form_windows_asymmetric(
        6001, plan.center_frames * kSub, plan.left_context_frames * kSub, plan.right_context_frames * kSub);
    CHECK(windows.size() > 1, "the 60 s input has several windows");
    for (const LongFormWindow & w : windows) {
        CHECK(!route_underfills_capacity(unmasked, kSub, w.window_len), "a long-form window fills the capacity");
    }

    CHECK(!route_underfills_capacity(held(capacity, true), kSub, 160), "a masked encoder is never under-filled");
    CHECK(!route_underfills_capacity(held(0, false), kSub, 160), "a flexible capacity is never under-filled");
    CHECK(!route_underfills_capacity(EncoderRoute::ggml(), kSub, 160), "the ggml route is never under-filled");
}

// A smaller long-form window, from the caller or a GGUF hint, never leaves a
// fixed-capacity encoder's windows under its capacity: the window resolves to
// at least kLongFormMinWindowFrames encoder frames, more than the 15 s
// capacity, so the Core ML plan is the smaller one and each of its windows
// fills the capacity.
void case_small_window_fills_capacity() {
    FakeEncoder enc;
    const int capacity = 1 + 16000 * 15 / 160;  // 1501 mel frames
    EncoderRouteGeometry g;
    g.fixed_mel_frames = capacity;
    const EncoderRoute unmasked = EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&enc), g,
                                                       kFakeLabel, nullptr, EncoderRoute::Ops{}, false);
    const long long n_mel = 6001;  // 60 s
    for (const int requested : {1, 100, capacity / kSub - 1, capacity / kSub, kLongFormMinWindowFrames, 750}) {
        const LongFormPlan normal = resolve_long_form_plan_frames(requested, 0, kPosEmbMaxLen, kSub, n_mel);
        const LongFormPlan plan = choose_long_form_plan(normal, requested, 0, CoremlShapeKind::fixed, true, capacity,
                                                        0, kSub, n_mel);
        const std::string label = "a requested window of " + std::to_string(requested) + " encoder frames";
        CHECK(normal.window_frames >= kLongFormMinWindowFrames,
              (label + " resolves to the window floor or more").c_str());
        CHECK(plan.enabled && plan.window_frames == capacity / kSub,
              (label + ": the input is tiled at the capacity").c_str());
        const std::vector<LongFormWindow> windows = plan_long_form_windows_asymmetric(
            n_mel, plan.center_frames * kSub, plan.left_context_frames * kSub, plan.right_context_frames * kSub);
        for (const LongFormWindow & w : windows) {
            CHECK(!route_underfills_capacity(unmasked, kSub, w.window_len),
                  (label + ": every window fills the capacity").c_str());
        }
    }
}

// The short-input rule of a generated CTC or Unified RNN-T encoder (no
// valid-frame mask) as run_encoder applies it, and before acquisition.
void case_short_input_rule() {
    FakeEncoder enc;
    const int capacity = 1 + 16000 * 15 / 160;  // 1501 mel frames
    const auto held = [&](bool strict, bool owner = false) {
        EncoderRouteGeometry g;
        g.fixed_mel_frames = capacity;
        EncoderRoute::Ops ops;
        ops.encode = &fake_encode;
        return EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&enc), g, kFakeLabel, nullptr, ops,
                                    owner, strict);
    };
    const EncoderRoute automatic = held(false);
    const EncoderRoute require = held(true);

    // The frames the rule counts: the valid ones and one trailing zero frame.
    CHECK(signal_mel_frames(1500, 1501) == 1501, "a 15 s clip (one zero frame) counts in full");
    CHECK(signal_mel_frames(1501, 1501) == 1501, "every frame valid counts in full");
    CHECK(signal_mel_frames(1400, 1501) == 1401, "a caller-padded mel counts up to its first padded row");
    CHECK(signal_mel_frames(0, 1501) == 1501, "no valid frame found: the stored rows (run_encoder's convention)");

    const auto on_ggml = [&](const EncoderRoute & r, bool generated, int mel_valid, int n_mel) {
        return generated_short_input_on_ggml(r, generated, /*unmasked_family=*/true, kSub, mel_valid, n_mel);
    };
    // automatic, generated
    CHECK(on_ggml(automatic, true, 1400, 1401), "automatic: a 14 s clip (1400 valid of 1401) runs on ggml");
    CHECK(on_ggml(automatic, true, 1400, capacity),
          "automatic: the same clip zero-padded by the caller to 1501 rows still runs on ggml");
    CHECK(on_ggml(automatic, true, 1400, 1496), "automatic: padded to the threshold, still on ggml");
    CHECK(on_ggml(automatic, true, 1494, 1495), "automatic: one frame below the threshold runs on ggml");
    CHECK(on_ggml(automatic, true, 1495, 1495), "automatic: 1495 valid frames, none zeroed, run on ggml");
    CHECK(!on_ggml(automatic, true, 1495, 1496),
          "automatic: at the threshold (1495 valid + its zero frame) on Core ML");
    CHECK(!on_ggml(automatic, true, 1496, 1496), "automatic: 1496 valid frames on Core ML");
    CHECK(!on_ggml(automatic, true, 1500, capacity), "automatic: a full 15 s engine clip (1500 of 1501) on Core ML");
    CHECK(!on_ggml(automatic, true, capacity, capacity), "automatic: the capacity, every frame valid, on Core ML");
    CHECK(on_ggml(automatic, true, 1300, capacity), "automatic: a 13 s clip padded to the capacity runs on ggml");
    // require (strict), generated: padded on Core ML
    CHECK(!on_ggml(require, true, 1400, 1401), "require: a 14 s clip stays on Core ML (padded)");
    CHECK(!on_ggml(require, true, 1400, capacity), "require: a caller-padded clip stays on Core ML");
    // prebuilt (not generated): keeps its padded calls in both modes
    CHECK(!on_ggml(automatic, false, 1400, 1401), "prebuilt, automatic: a 14 s clip keeps its padded call");
    CHECK(!on_ggml(require, false, 1400, capacity), "prebuilt, require: a caller-padded clip keeps its padded call");
    // other families, a masked encoder and the ggml route
    CHECK(!generated_short_input_on_ggml(automatic, true, /*unmasked_family=*/false, kSub, 1400, 1401),
          "TDT / EOU: never");
    EncoderRouteGeometry masked_g;
    masked_g.fixed_mel_frames = capacity;
    masked_g.masks_mel_padding = true;
    const EncoderRoute masked = EncoderRoute::coreml(reinterpret_cast<parakeet_coreml_context *>(&enc), masked_g,
                                                     kFakeLabel, nullptr, EncoderRoute::Ops{}, false);
    CHECK(!on_ggml(masked, true, 1400, 1401), "a masked encoder: never");
    CHECK(!on_ggml(EncoderRoute::ggml(), true, 1400, 1401), "the ggml route: never");

    // Every window the long-form plan cuts from 60 s, the last one with the
    // zero frame the preprocessing leaves at the end, stays on Core ML.
    const LongFormPlan plan = routed_plan(automatic, 6001);
    const std::vector<LongFormWindow> windows = plan_long_form_windows_asymmetric(
        6001, plan.center_frames * kSub, plan.left_context_frames * kSub, plan.right_context_frames * kSub);
    CHECK(windows.size() > 1, "a 60 s input has several windows");
    for (size_t i = 0; i < windows.size(); ++i) {
        const int len = windows[i].window_len;
        const int valid = i + 1 == windows.size() ? len - 1 : len;
        CHECK(!on_ggml(automatic, true, valid, len),
              ("long-form window " + std::to_string(i) + " (" + std::to_string(valid) + " valid of " +
               std::to_string(len) + ") stays on Core ML").c_str());
    }

    // Before acquisition: from the template's capacity and the policy.
    const auto skips = [&](int template_frames, bool strict, int mel_valid, int n_mel) {
        return short_input_skips_encoder_wait(template_frames, /*unmasked_family=*/true, strict, kSub, mel_valid,
                                              n_mel);
    };
    CHECK(skips(capacity, false, 1400, 1401), "a short automatic call does not wait for the generated encoder");
    CHECK(skips(capacity, false, 1400, capacity), "a caller-padded short call does not wait either");
    CHECK(!skips(capacity, false, 1500, capacity), "a 15 s call acquires (and waits under wait = call)");
    CHECK(!skips(capacity, true, 1400, 1401), "require: a short call acquires");
    CHECK(!skips(0, false, 1400, 1401), "a prebuilt bundle (no template capacity): a short call acquires");
    CHECK(!skips(capacity, false, 1400, 1601), "more rows than the capacity (a windowed plan): acquires");
    CHECK(!short_input_skips_encoder_wait(capacity, /*unmasked_family=*/false, false, kSub, 1400, 1401),
          "TDT / EOU: acquires");

    // Push-stream windows (1301 rows, the last zeroed) pad only where every
    // window must run on Core ML.
    CHECK(!stream_window_pads(automatic, true), "automatic: push windows are not padded (they run on ggml)");
    CHECK(stream_window_pads(require, true), "require: a CTC / RNN-T push window runs padded on Core ML");
    CHECK(stream_window_pads(held(false, /*owner=*/true), true),
          "an encoder Core ML owns: push windows run padded (there is no ggml encoder)");
    CHECK(!stream_window_pads(require, false),
          "require, TDT (all-valid windows, as before) / EOU / Nemotron (exact shape): never padded");
    CHECK(!stream_window_pads(EncoderRoute::ggml(), true), "the ggml route: never padded");
    const EncoderRoute failed = held(true);
    failed.fail("test");
    CHECK(!stream_window_pads(failed, true), "a failed route: never padded");
    // Before a window acquires: off require, it does not wait for the generated encoder.
    CHECK(stream_window_skips_encoder_wait(capacity, true, false),
          "automatic: a CTC / RNN-T push window does not wait for the generated encoder");
    CHECK(!stream_window_skips_encoder_wait(capacity, true, true), "require: a push window acquires (padded)");
    CHECK(!stream_window_skips_encoder_wait(0, true, false), "a prebuilt bundle: a push window acquires");
    CHECK(!stream_window_skips_encoder_wait(capacity, false, false), "TDT / EOU push windows acquire");
    // What run_encoder then decides for a 1301-row window, 1300 valid: the
    // shape check passes padded calls only, and the capacity fits.
    CHECK(!generated_short_input_on_ggml(require, true, true, kSub, 1300, 1301) && route_fits_capacity(require, 1301),
          "require: a default CTC push window of a generated encoder is served on Core ML");

    // The CLI's push-stream backend: where the segments ran.
    EncoderBackendTally segments;
    CHECK(stream_segments_backend(segments, "coreml-ane") == "ggml", "no segment: ggml");
    segments.add(false, "");
    segments.add(false, "");
    CHECK(stream_segments_backend(segments, "coreml-ane") == "ggml",
          "every segment on ggml with the sidecar ready: ggml, not the sidecar's label");
    segments.add(true, "");
    CHECK(stream_segments_backend(segments, "coreml-ane") == "mixed", "some on Core ML: mixed");
    EncoderBackendTally all;
    all.add(true, "");
    all.add(true, "");
    CHECK(stream_segments_backend(all, "coreml-ane") == "coreml-ane", "all on Core ML: the sidecar's label");
    CHECK(stream_segments_backend(all, "") == "coreml", "all on Core ML, no label: coreml");
}

// A stream window whose last mel frame is zero is a full Core ML call only
// where both backends give the same encoder output: an EOU model with causal
// downsampling, and a valid prefix with the same first-stage length as the
// whole window (1300 of 1301 frames). 1299 of 1301 gives the same final frame
// count (164) but a different first stage (650 outputs against 651), so it
// stays a padded call.
void case_eou_full_window() {
    CHECK(coreml_full_window(true, true, 1301, 1301), "every frame valid: full");
    CHECK(coreml_full_window(false, false, 1501, 1501), "every frame valid, any model: full");
    CHECK(coreml_full_window(true, true, 1300, 1301), "EOU window, the last frame zeroed: full");
    CHECK(!coreml_full_window(true, true, 1299, 1301), "two frames short: not full");
    CHECK(!coreml_full_window(true, true, 1290, 1301), "eleven frames short: not full");
    CHECK(!coreml_full_window(true, true, 1301, 1302) && !coreml_full_window(true, true, 1299, 1300),
          "an even window one frame short: not full");
    CHECK(!coreml_full_window(false, true, 1300, 1301), "not EOU: not full");
    CHECK(!coreml_full_window(true, false, 1300, 1301), "EOU without causal downsampling: not full");
}

// The diarizer capacities of a model: fit and discovery choose the same ones
// (diarizer_capacities + plan); a template capacity that is not generated
// keeps a status-only slot, which the construction group lists (every one of
// them when generation is off), which never serves a pass, and which under
// use = require refuses a pass it covers instead of letting it run on ggml.
void case_diarizer_capacities() {
    const fs::path dir = make_temp_dir("diarizers");
    const fs::path templates = dir / "templates";
    fs::create_directories(templates);
    fs::copy(fs::path(QVAC_COREML_TOY_TEMPLATES) / "toy-stateless", templates / "toy-stateless");
    {
        std::ifstream in(templates / "toy-stateless" / "template.json");
        std::string j((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string from = "\"validated_for\": []";
        const size_t at = j.find(from);
        CHECK(at != std::string::npos, "the toy template lists validated_for");
        if (at == std::string::npos) return;
        j.replace(at, from.size(), "\"validated_for\": [{\"units\": \"cpu_and_ane\", \"os\": \"test\", \"chip\": \"test\"}]");
        write_text(templates / "toy-stateless" / "template.json", j);
    }
    ::setenv("QVAC_COREML_TEMPLATE_DIR", templates.c_str(), 1);
    const fs::path gguf = dir / "m.gguf";
    write_toy_gguf(gguf, "stateless", 1.0f);
    const fs::path other = dir / "other.gguf";
    write_toy_gguf(other, "multi", 1.0f);
    pcm::generation::set_compile_override(&fake_compile);

    pcm::Config cfg = fast_config();
    cfg.platform = pcm::Platform::macos;
    cfg.os = pcm::OsVersion{15, 7, 0};
    auto m = pcm::Manager::create(cfg);

    CoremlOptions base;
    base.cache_dir = (dir / "cache").string();
    const std::vector<int> template_frames = {358, 745, 1125};
    const std::vector<std::string> ids(3, "toy-stateless");
    const std::vector<int> prebuilt = {745};

    struct Config {
        const char * name;
        CoremlOptions opts;
        fs::path model;
        std::vector<int> generated;  // capacities with route generate
    };
    std::vector<Config> configs;
    configs.push_back({"validated units", base, gguf, {358, 1125}});
    {
        CoremlOptions o = base;
        o.compute_units = "cpu_and_gpu";
        configs.push_back({"unvalidated units", o, gguf, {}});
    }
    {
        CoremlOptions o = base;
        o.cache_dir = "";
        configs.push_back({"no cache directory", o, gguf, {}});
    }
    {
        CoremlOptions o = base;
        o.generate = CoremlOptions::Generate::never;
        configs.push_back({"generate never", o, gguf, {}});
    }
    configs.push_back({"a GGUF the template does not match", base, other, {}});

    for (const Config & c : configs) {
        const std::string what = std::string(c.name) + ": ";
        CoremlSidecars fit_sidecars(c.opts, m);
        const std::vector<pcm::generation::Candidate> probed =
            probe_diarizer_templates(fit_sidecars, c.model.string(), ids);
        const std::vector<DiarizerCapacity> capacities = diarizer_capacities(prebuilt, template_frames, probed);
        CHECK(capacities.size() == 3 && capacities[1].prebuilt && !capacities[0].prebuilt && !capacities[2].prebuilt,
              (what + "one capacity per frame count, the prebuilt bundle wins").c_str());
        std::vector<int> charged;
        for (const CoremlDiarizerCharge & charge :
             diarizer_fit_charges(fit_sidecars, c.model.string(), capacities)) {
            if (charge.generated) charged.push_back(charge.frames);
        }
        CoremlSidecars sidecars(c.opts, m);
        const DiarizerSlots slots(c.model.string(), capacities, sidecars, &fake_load);
        std::vector<int> registered;
        for (const auto & slot : sidecars.slots()) {
            if (slot->spec().route == pcm::Route::generate) registered.push_back(slot->spec().geometry.at(1));
        }
        CHECK(charged == c.generated, (what + "fit charges the expected generated capacities").c_str());
        CHECK(registered == charged, (what + "discovery registers the capacities fit charges").c_str());
        std::vector<int> serving = c.generated;
        serving.push_back(745);
        std::sort(serving.begin(), serving.end());
        CHECK(slots.capacities() == serving, (what + "the serving capacities: prebuilt and generated").c_str());
        CHECK(sidecars.slots().size() == 3 && slots.status_only().size() == 3 - serving.size(),
              (what + "every other capacity keeps a status-only slot").c_str());
    }

    const auto predict_ok = [](int * seen) {
        return [seen](pcm::Handle &, int capacity) {
            *seen = capacity;
            return 0;
        };
    };
    const auto throws = [](const DiarizerSlots & slots, int frames, std::string * what) {
        try {
            slots.run(frames, nullptr, [](pcm::Handle &, int) { return 0; });
        } catch (const pcm::CoremlError & e) {
            if (what != nullptr) *what = e.what();
            return true;
        }
        return false;
    };

    // Unvalidated units: 358 and 1125 are status-only, 745 is prebuilt.
    {
        CoremlOptions o = base;
        o.compute_units = "cpu_and_gpu";
        CoremlSidecars probe_sidecars(o, m);
        const std::vector<pcm::generation::Candidate> probed =
            probe_diarizer_templates(probe_sidecars, gguf.string(), ids);
        const std::vector<DiarizerCapacity> capacities = diarizer_capacities(prebuilt, template_frames, probed);

        CoremlOptions require = o;
        require.use = CoremlOptions::Use::require;
        CoremlSidecars strict_sidecars(require, m);
        const DiarizerSlots strict_slots(gguf.string(), capacities, strict_sidecars, &fake_load);
        int seen = 0;
        DiarizerPass pass;
        bool threw = false;
        try {
            pass = strict_slots.run(300, nullptr, predict_ok(&seen));
        } catch (const pcm::CoremlError &) {
            threw = true;
        }
        CHECK(!threw && pass.status == 0 && seen == 745,
              "require: a status-only capacity gives way to the next covering one that serves");
        std::string what;
        CHECK(strict_slots.covers(800) && throws(strict_slots, 800, &what) &&
                  what.find("unsupported(unvalidated_units)") != std::string::npos,
              "require: a pass only a status-only capacity covers throws (unsupported(unvalidated_units))");
        seen = 0;
        threw = false;
        try {
            pass = strict_slots.run(2000, nullptr, predict_ok(&seen));
        } catch (const pcm::CoremlError &) {
            threw = true;
        }
        CHECK(threw && seen == 0, "require: a pass longer than every capacity throws instead of running on ggml");
        what.clear();
        CHECK(throws(strict_slots, 1126, &what) && what.find("longer than every") != std::string::npos,
              "require: the refusal names the largest capacity");

        CoremlSidecars auto_sidecars(o, m);
        const DiarizerSlots auto_slots(gguf.string(), capacities, auto_sidecars, &fake_load);
        CHECK(!auto_slots.covers(800), "auto: a status-only capacity covers nothing");
        threw = false;
        seen = 0;
        try {
            pass = auto_slots.run(800, nullptr, predict_ok(&seen));
        } catch (const pcm::CoremlError &) {
            threw = true;
        }
        CHECK(!threw && pass.status == kNoDiarizerSidecar && !pass.not_ready && seen == 0,
              "auto: a pass only a status-only capacity covers runs on ggml, not pending");
    }

    // A GGUF the template does not match, no prebuilt: require refuses every
    // pass a capacity covers (no_template).
    {
        CoremlOptions require = base;
        require.use = CoremlOptions::Use::require;
        CoremlSidecars sidecars(require, m);
        const std::vector<pcm::generation::Candidate> probed =
            probe_diarizer_templates(sidecars, other.string(), ids);
        const DiarizerSlots slots(other.string(), diarizer_capacities({}, template_frames, probed), sidecars,
                                  &fake_load);
        std::string what;
        CHECK(slots.capacities().empty() && throws(slots, 300, &what) &&
                  what.find("no_template") != std::string::npos,
              "require: no_template capacities refuse the pass");
    }

    // No adjacent bundle and no cache directory (the library's default):
    // under require every pass a template capacity covers throws, up to the
    // largest capacity, and so does a longer pass (longer than every capacity).
    {
        CoremlOptions require = base;
        require.use = CoremlOptions::Use::require;
        require.cache_dir = "";
        CoremlSidecars sidecars(require, m);
        const std::vector<pcm::generation::Candidate> probed =
            probe_diarizer_templates(sidecars, gguf.string(), ids);
        const DiarizerSlots slots(gguf.string(), diarizer_capacities({}, template_frames, probed), sidecars,
                                  &fake_load);
        std::string what;
        CHECK(throws(slots, 1, &what) && what.find("unsupported(no_cache_dir)") != std::string::npos &&
                  throws(slots, 1125, nullptr),
              "require, no cache directory: every pass up to the largest capacity throws (no_cache_dir)");
        int seen = 0;
        bool threw = false;
        DiarizerPass pass;
        try {
            pass = slots.run(1126, nullptr, predict_ok(&seen));
        } catch (const pcm::CoremlError &) {
            threw = true;
        }
        CHECK(threw && pass.status == kNoDiarizerSidecar && seen == 0,
              "require, no cache directory: a pass longer than every capacity throws too");
    }

    // Generation off for the whole instance (and Core ML off altogether):
    // every template capacity keeps a status-only slot, and the construction
    // group lists each one as skipped.
    for (const char * reason : {"no_cache_dir", "generate=never", "use=off"}) {
        CoremlOptions o = base;
        o.wait = CoremlOptions::Wait::construct;
        if (std::string(reason) == "no_cache_dir") {
            o.cache_dir = "";
        } else if (std::string(reason) == "generate=never") {
            o.generate = CoremlOptions::Generate::never;
        } else {
            o.use = CoremlOptions::Use::off;
        }
        CoremlSidecars sidecars(o, m);
        CHECK(!sidecars.generation_status().supported && sidecars.generation_status().reason == reason,
              "generation is off for the instance");
        const std::vector<pcm::generation::Candidate> probed =
            probe_diarizer_templates(sidecars, gguf.string(), ids);
        const DiarizerSlots slots(gguf.string(), diarizer_capacities({}, template_frames, probed), sidecars,
                                  &fake_load);
        sidecars.start();
        const std::string group = sidecars.construction_json();
        int listed = 0;
        for (const char * stage : {"diarizer-358", "diarizer-745", "diarizer-1125"}) {
            if (group.find(std::string("\"stage\":\"") + stage + "\"") != std::string::npos) ++listed;
        }
        CHECK(group.find("\"slots\":[]") != std::string::npos && listed == 3,
              (std::string(reason) + ": the construction group lists every capacity under skipped_route_none").c_str());
        CHECK(slots.status_only().size() == 3 && slots.status_only()[0]->status().reason == reason,
              (std::string(reason) + ": the status-only slots say why").c_str());
    }

    // The fit bytes of the generated capacities, by hand from the toy
    // template's memory: weight.bin 4064 bytes (runtime weights the same),
    // I/O (1 x 8 + 1 x 48) fp32 = 224 bytes, generation peak 12288 bytes,
    // the compile and load peaks at their defaults, margin 1.25:
    //   resident  = 4064 + 2 x 224 = 4512
    //   transient = max(12288 + 8 MiB + 4064 / 2, 4064 / 4) = 8402928
    // 358 and 1125 are generated; 745 is the prebuilt bundle, which this
    // envelope does not charge.
    {
        CoremlSidecars sidecars(base, m);
        const std::vector<pcm::generation::Candidate> probed =
            probe_diarizer_templates(sidecars, gguf.string(), ids);
        const std::vector<CoremlDiarizerCharge> charges =
            diarizer_fit_charges(sidecars, gguf.string(), diarizer_capacities(prebuilt, template_frames, probed));
        bool parts = charges.size() == 3;
        for (const CoremlDiarizerCharge & c : charges) {
            parts = parts && (c.frames == 745 ? !c.generated && c.resident_bytes == 0 && c.transient_bytes == 0
                                              : c.generated && c.resident_bytes == 4512 &&
                                                    c.transient_bytes == 8402928 && c.margin == 1.25);
        }
        CHECK(parts, "fit: each generated capacity carries its template's resident part, transient and margin");
        CHECK(coreml_generated_diarizer_envelope(charges, {}, /*every_capacity=*/true) == 10514940,
              "fit, prewarm all: ceil((2 x 4512 + 8402928) x 1.25) = 10514940 bytes");
        CHECK(coreml_generated_diarizer_envelope(charges, {{1, 358}}) == 10509300,
              "fit, calls up to 358 frames: ceil((4512 + 8402928) x 1.25) = 10509300 bytes");
    }

    // The smallest serving capacity is minimal even above a status-only one.
    {
        CoremlOptions o = base;
        o.compute_units = "cpu_and_gpu";
        o.wait = CoremlOptions::Wait::construct;
        CoremlSidecars sidecars(o, m);
        const std::vector<pcm::generation::Candidate> probed =
            probe_diarizer_templates(sidecars, gguf.string(), ids);
        const DiarizerSlots slots(gguf.string(), diarizer_capacities(prebuilt, template_frames, probed), sidecars,
                                  &fake_load);
        const int loads = g_fake_loads.load();
        sidecars.start();
        const std::string group = sidecars.construction_json();
        CHECK(g_fake_loads.load() == loads + 1 && group.find("\"stage\":\"diarizer-745\"") != std::string::npos,
              "the construction group loads the smallest prebuilt capacity above the status-only ones");
    }

    // A diarization model with one template capacity and adjacent prebuilt
    // encoder and bypass-encoder bundles. With the capacity status-only (no
    // cache directory, the library's default) the encoders stay in the
    // construction group as requests, so they load there as with no diarizer
    // at all; with a serving capacity the diarizer takes their place.
    {
        fs::create_directories(dir / "m-encoder.mlmodelc");
        fs::create_directories(dir / "m-bypass-encoder.mlmodelc");
        auto encoder_request = [&](const char * stage, const char * name, bool minimal) {
            SidecarRequest r;
            r.stage = stage;
            r.path = (dir / name).string();
            r.present = true;
            r.stage_default = pcm::ComputeUnits::cpu_and_ane;
            r.load_fn = &fake_load;
            r.minimal = minimal;
            return r;
        };
        // The group JSON lists `skipped_route_none` before `slots` (sorted
        // keys): a stage after `"slots":[` is a request of the group.
        auto requested = [](const std::string & group, const char * stage) {
            const size_t slots = group.find("\"slots\":[");
            const size_t at = group.find(std::string("\"stage\":\"") + stage + "\"");
            return slots != std::string::npos && at != std::string::npos && at > slots;
        };
        for (const bool serving : {false, true}) {
            const std::string what = serving ? "serving diarizer capacity: " : "status-only diarizer capacity: ";
            CoremlOptions o = base;
            o.wait = CoremlOptions::Wait::construct;
            o.prewarm = CoremlOptions::Prewarm::predicted;
            if (!serving) o.cache_dir = "";
            CoremlSidecars sidecars(o, m);
            const std::vector<pcm::generation::Candidate> probed =
                probe_diarizer_templates(sidecars, gguf.string(), {"toy-stateless"});
            const DiarizerSlots slots(gguf.string(), diarizer_capacities({}, {410}, probed), sidecars, &fake_load);
            CHECK(slots.capacities().size() == (serving ? 1u : 0u),
                  (what + "the template capacity serves only with a cache directory").c_str());
            const bool minimal = encoder_sidecars_minimal(slots.capacities());
            CHECK(minimal == !serving, (what + "the encoders are minimal only without a serving capacity").c_str());
            auto encoder = sidecars.add(encoder_request("encoder", "m-encoder.mlmodelc", minimal));
            auto bypass = sidecars.add(encoder_request("bypass-encoder", "m-bypass-encoder.mlmodelc", minimal));
            sidecars.start();
            const std::string group = sidecars.construction_json();
            CHECK(requested(group, "encoder") == !serving && requested(group, "bypass-encoder") == !serving,
                  (what + "the construction group requests the encoder and bypass encoder only "
                          "without a serving capacity").c_str());
            CHECK(requested(group, "diarizer-410") == serving,
                  (what + "the construction group requests the diarizer only when it serves").c_str());
            const pcm::SlotState encoders = serving ? pcm::SlotState::idle : pcm::SlotState::ready;
            CHECK(encoder->state() == encoders && bypass->state() == encoders,
                  (what + "wait = construct returns with the encoders loaded only when they are minimal").c_str());
        }
    }

    pcm::generation::set_compile_override(nullptr);
    ::unsetenv("QVAC_COREML_TEMPLATE_DIR");
}

// The diarizers generate only from the file whose weights the model loaded:
// a GGUF atomically replaced by a same-shape one after the load (here, before
// the slots are made) yields an identity marked changed, so the prepare job
// fails with source_changed and nothing is generated from the new file. The
// identity of an unchanged file generates as before.
void case_diarizer_loaded_source() {
    const fs::path dir = make_temp_dir("loaded-source");
    const fs::path templates = dir / "templates";
    fs::create_directories(templates);
    fs::copy(fs::path(QVAC_COREML_TOY_TEMPLATES) / "toy-stateless", templates / "toy-stateless");
    {
        std::ifstream in(templates / "toy-stateless" / "template.json");
        std::string j((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string from = "\"validated_for\": []";
        const size_t at = j.find(from);
        CHECK(at != std::string::npos, "the toy template lists validated_for");
        if (at == std::string::npos) return;
        j.replace(at, from.size(),
                  "\"validated_for\": [{\"units\": \"cpu_and_ane\", \"os\": \"test\", \"chip\": \"test\"}]");
        write_text(templates / "toy-stateless" / "template.json", j);
    }
    ::setenv("QVAC_COREML_TEMPLATE_DIR", templates.c_str(), 1);
    pcm::generation::set_compile_override(&fake_compile);
    pcm::Config cfg = fast_config();
    cfg.platform = pcm::Platform::macos;
    cfg.os = pcm::OsVersion{15, 7, 0};
    auto m = pcm::Manager::create(cfg);
    const std::vector<int> template_frames = {358};
    const std::vector<std::string> ids = {"toy-stateless"};

    const fs::path gguf = dir / "m.gguf";
    write_toy_gguf(gguf, "stateless", 1.0f);
    pcm::SourceStat loaded;
    CHECK(pcm::generation::source_stat(gguf.string(), loaded), "stat of the loaded GGUF");
    // The same shapes, other weights, renamed over the path.
    const fs::path replacement = dir / "m.gguf.new";
    write_toy_gguf(replacement, "stateless", 2.0f);
    fs::rename(replacement, gguf);
    pcm::SourceStat now;
    CHECK(pcm::generation::source_stat(gguf.string(), now), "stat of the replaced GGUF");

    auto run = [&](const pcm::SourceStat & source, const char * cache) {
        CoremlOptions o;
        o.cache_dir = (dir / cache).string();
        o.wait = CoremlOptions::Wait::construct;
        CoremlSidecars sidecars(o, m);
        const std::vector<pcm::generation::Candidate> probed =
            probe_diarizer_templates(sidecars, gguf.string(), ids);
        const DiarizerSlots slots(gguf.string(), diarizer_capacities({}, template_frames, probed), sidecars,
                                  &generated_load, source);
        sidecars.start();
        return sidecars.slots().empty() ? pcm::SlotStatus{} : sidecars.slots()[0]->status();
    };
    const pcm::SlotStatus replaced =
        run(pcm::generation::loaded_source(loaded, true, now, true, gguf.string()), "cache-replaced");
    CHECK(replaced.state == pcm::SlotState::failed && replaced.reason.find("source_changed") != std::string::npos,
          "a GGUF replaced after the load: the prepare job fails with source_changed");
    CHECK(!fs::exists(dir / "cache-replaced" / "qvac-coreml-v1" / "artifacts") ||
              fs::is_empty(dir / "cache-replaced" / "qvac-coreml-v1" / "artifacts"),
          "nothing is generated from the replacement");
    const pcm::SlotStatus same =
        run(pcm::generation::loaded_source(now, true, now, true, gguf.string()), "cache-same");
    CHECK(same.state == pcm::SlotState::ready && same.route == pcm::StatusRoute::generated,
          "the file the model loaded, unchanged: generated and loaded");

    pcm::generation::set_compile_override(nullptr);
    ::unsetenv("QVAC_COREML_TEMPLATE_DIR");
}

// MOSS-Transcribe's encoder on the generated route, through the slot glue:
// the toy template, installed under the encoder's template id and validated
// for `all`, stands in for the real one. The fit charge is the template's
// envelope with the margin applied once, and with no warm hint, with the
// hint a completed load writes, and with that hint made stale, the route,
// the validated charge and the verdicts fit_params' own calculation returns
// at the same budgets are the same.
void case_transcribe_encoder_generated() {
    namespace moss = parakeet::moss::detail;
    const fs::path dir = make_temp_dir("transcribe-generated");
    const fs::path templates = dir / "templates";
    const fs::path installed = templates / moss::TRANSCRIBE_ENCODER_TEMPLATE;
    fs::create_directories(templates);
    fs::copy(fs::path(QVAC_COREML_TOY_TEMPLATES) / "toy-stateless", installed);
    {
        std::ifstream in(installed / "template.json");
        std::string j((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const std::string id = "\"id\": \"toy-stateless\"";
        const std::string validated = "\"validated_for\": []";
        const size_t id_at = j.find(id);
        const size_t validated_at = j.find(validated);
        CHECK(id_at != std::string::npos && validated_at != std::string::npos,
              "the toy template lists its id and validated_for");
        if (id_at == std::string::npos || validated_at == std::string::npos) return;
        j.replace(validated_at, validated.size(),
                  "\"validated_for\": [{\"units\": \"all\", \"os\": \"test\", \"chip\": \"test\"}]");
        j.replace(id_at, id.size(), std::string("\"id\": \"") + moss::TRANSCRIBE_ENCODER_TEMPLATE + "\"");
        write_text(installed / "template.json", j);
        // The recipe names its template too.
        std::ifstream rin(installed / "recipe.txt");
        std::string r((std::istreambuf_iterator<char>(rin)), std::istreambuf_iterator<char>());
        const std::string named = "template toy-stateless";
        const size_t named_at = r.find(named);
        CHECK(named_at != std::string::npos, "the toy recipe names its template");
        if (named_at == std::string::npos) return;
        r.replace(named_at, named.size(), std::string("template ") + moss::TRANSCRIBE_ENCODER_TEMPLATE);
        write_text(installed / "recipe.txt", r);
    }
    ::setenv("QVAC_COREML_TEMPLATE_DIR", templates.c_str(), 1);
    const fs::path gguf = dir / "moss-transcribe-diarize-q8_0.gguf";
    write_toy_gguf(gguf, "stateless", 1.0f);
    pcm::generation::set_compile_override(&fake_compile);

    pcm::Config cfg = fast_config();
    cfg.platform = pcm::Platform::macos;
    cfg.os = pcm::OsVersion{15, 7, 0};
    auto m = pcm::Manager::create(cfg);
    CoremlOptions opts;
    opts.cache_dir = (dir / "cache").string();
    const moss::TranscribeEncoderWindow window{80, 3000, 375, 1024};
    const uint64_t parameters = 1000000;

    auto project = [&] {
        return moss::transcribe_encoder_fit(CoremlSidecars(opts, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX),
                                            gguf.string(), window, parameters);
    };
    const moss::TranscribeEncoderFit no_hint = project();
    const pcm::generation::Candidate probed = moss::probe_transcribe_encoder_template(
        CoremlSidecars(opts, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX), gguf.string());
    CHECK(probed.available && probed.matched, "the installed template matches the GGUF");
    if (!probed.matched) {
        std::fprintf(stderr, "  probe: %s\n", probed.reason.c_str());
        return;
    }
    const pcm::generation::TemplateMemory & memory = probed.memory;
    const uint64_t envelope = pcm::generation::envelope_bytes(memory, pcm::ComputeUnits::all);
    const uint64_t resident = static_cast<uint64_t>(
        std::ceil(static_cast<double>(pcm::generation::resident_bytes(memory)) * memory.margin));
    CHECK(no_hint.enabled && no_hint.route == pcm::Route::generate && no_hint.validated,
          "no bundle and a matching template validated for all: route generate, a validated charge");
    CHECK(no_hint.charge.resident == resident && no_hint.charge.resident + no_hint.charge.transient == envelope,
          "the generated charge is the template's envelope, the margin applied once");
    CHECK(no_hint.weight_file_bytes == 0, "the generated route reads no bundle's weight file");

    // The verdicts fit_params returns, through its own calculation
    // (apply_coreml_encoder, then finish_coreml_fit with a memory budget), for
    // each state's projected charge at budgets on both sides of the Core ML
    // boundary (the ggml total plus the no-hint charge) and of the ggml one.
    const uint64_t ggml_device = 1ull << 30;
    const uint64_t ggml_host = 64ull << 20;
    const uint64_t ggml_required = ggml_device + ggml_host;
    auto check_state = [&](const moss::TranscribeEncoderFit & fit, const std::string & state) {
        CHECK(fit.enabled && fit.route == no_hint.route && fit.validated == no_hint.validated &&
                  fit.charge.resident == no_hint.charge.resident && fit.charge.transient == no_hint.charge.transient,
              (state + ": the same route and validated charge as with no hint").c_str());
        const uint64_t at_charge = ggml_required + no_hint.charge.resident + no_hint.charge.transient;
        struct Boundary {
            uint64_t budget;
            bool ggml_only, coreml, effective;
            const char * reason;
        };
        const Boundary boundaries[] = {
            {at_charge, true, true, true, ""},
            {at_charge - 1, true, false, true, "memory"},
            {ggml_required, true, false, true, "memory"},
            {ggml_required - 1, false, false, false, ""},
        };
        for (const Boundary & b : boundaries) {
            parakeet::FitResult r;
            r.device_shares_host_memory = true;
            r.device.weights_bytes = ggml_device;
            r.host_bytes = ggml_host;
            r.device_free_bytes = b.budget;
            const bool charged = moss::apply_coreml_encoder(r, moss::transcribe_encoder_projection(fit));
            moss::finish_coreml_fit(r, ggml_host, 0, b.budget);
            const std::string what = state + " at " + std::to_string(b.budget) + " bytes: ";
            CHECK(charged && r.coreml.encoder_route == "generate" && r.coreml.validated &&
                      r.coreml.bytes == no_hint.charge.resident + no_hint.charge.transient,
                  (what + "the fit charges the validated generated encoder").c_str());
            CHECK(r.ggml_only_fits == b.ggml_only, (what + "the ggml-only verdict").c_str());
            CHECK(r.coreml.fits == b.coreml, (what + "the Core ML-inclusive verdict").c_str());
            CHECK(r.fits == b.effective && r.coreml.disabled_reason == b.reason,
                  (what + "the effective verdict and its memory-degrade").c_str());
        }
    };
    check_state(no_hint, "no hint");

    // A completed load of the generated encoder writes its warm hint.
    CoremlOptions load = opts;
    load.wait = CoremlOptions::Wait::construct;
    load.prewarm = CoremlOptions::Prewarm::all;
    CoremlSidecars loaded(load, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX);
    SidecarRequest request = moss::transcribe_encoder_request(gguf.string(), window, {}, &probed, &generated_load, {});
    pcm::generation::source_stat(gguf.string(), request.source);
    auto slot = loaded.add(request);
    CHECK(slot->spec().route == pcm::Route::generate, "the engine's request plans route generate");
    loaded.start();
    CHECK(slot->state() == pcm::SlotState::ready && slot->status().route == pcm::StatusRoute::generated,
          "the encoder is generated and loaded");
    const std::string hint_path = slot->hint_path();
    CHECK(fs::exists(hint_path) && slot->hint().has_value() && !slot->hint()->stale,
          "the load wrote a warm hint that is not stale");
    check_state(project(), "fresh hint");

    // Stale it: stale_until far ahead.
    {
        std::ifstream in(hint_path);
        std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const auto pos = text.find("\"stale_until\"");
        CHECK(pos != std::string::npos, "the hint record has stale_until");
        if (pos != std::string::npos) {
            const auto colon = text.find(':', pos);
            const auto end = text.find_first_of(",}", colon);
            text.replace(colon + 1, end - colon - 1, "\"2999-01-01T00:00:00Z\"");
            std::ofstream(hint_path, std::ios::trunc) << text;
        }
    }
    CHECK(slot->hint().has_value() && slot->hint()->stale, "the encoder's hint now reads as stale");
    check_state(project(), "stale hint");

    pcm::generation::set_compile_override(nullptr);
    ::unsetenv("QVAC_COREML_TEMPLATE_DIR");
    fs::remove_all(dir);
}
#endif

void case_transcribe_encoder() {
    namespace moss = parakeet::moss::detail;
    const fs::path dir = make_temp_dir("transcribe");
    const fs::path gguf = dir / "moss-transcribe-diarize-q8_0.gguf";
    write_text(gguf, "not a gguf");
    const moss::TranscribeEncoderWindow window{80, 3000, 375, 1024};

    moss::TranscribeEncoderWindow back;
    CHECK(moss::transcribe_encoder_window_of(moss::transcribe_encoder_geometry(window), back) &&
              back.n_mels == 80 && back.frames == 3000 && back.tokens == 375 && back.width == 1024,
          "the window round-trips through the slot geometry");
    CHECK(!moss::transcribe_encoder_window_of(sidecar_geometry(SidecarLoader::encoder, {80, 3000, 375, 1024}), back),
          "another loader's geometry is not a MOSS-Transcribe window");
    CHECK(moss::transcribe_encoder_io_bytes(window) == (80ull * 3000 + 375ull * 1024) * 4, "window I/O bytes");

    pcm::Config cfg = fast_config();
    cfg.platform = pcm::Platform::macos;
    cfg.os = pcm::OsVersion{15, 7, 0};
    auto m = pcm::Manager::create(cfg);
    CoremlOptions opts;

    ::setenv("PARAKEET_COREML_DISABLE", "1", 1);
    CHECK(CoremlSidecars(opts, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX).resolved().enabled(),
          "PARAKEET_COREML_DISABLE leaves MOSS-Transcribe's encoder enabled");
    ::unsetenv("PARAKEET_COREML_DISABLE");
    ::setenv("MOSS_COREML_DISABLE", "1", 1);
    {
        CoremlSidecars disabled(opts, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX);
        CHECK(!disabled.resolved().enabled() && disabled.resolved().disabled_reason == "MOSS_COREML_DISABLE",
              "MOSS_COREML_DISABLE turns MOSS-Transcribe's encoder off");
        const moss::TranscribeEncoderFit fit = moss::transcribe_encoder_fit(disabled, gguf.string(), window, 1000);
        CHECK(!fit.enabled && fit.disabled_reason == "MOSS_COREML_DISABLE" && fit.route == pcm::Route::none &&
                  fit.charge.resident == 0 && fit.charge.transient == 0,
              "a disabled encoder charges nothing and reports why");
        CHECK(!moss::probe_transcribe_encoder_template(disabled, gguf.string()).available,
              "a disabled instance probes no template");
    }
    ::unsetenv("MOSS_COREML_DISABLE");
    ::setenv("MOSS_COREML_STRICT", "1", 1);
    CHECK(CoremlSidecars(opts, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX).resolved().strict(),
          "MOSS_COREML_STRICT resolves use = require");
    ::unsetenv("MOSS_COREML_STRICT");
    ::setenv("MOSS_COREML_COMPUTE_UNITS", "cpu_and_gpu", 1);
    CHECK(CoremlSidecars(opts, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX)
                  .resolved()
                  .units_or(pcm::ComputeUnits::all) == pcm::ComputeUnits::cpu_and_gpu,
          "MOSS_COREML_COMPUTE_UNITS sets the compute units");
    ::unsetenv("MOSS_COREML_COMPUTE_UNITS");

    CoremlSidecars sidecars(opts, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX);
    const SidecarRequest absent = moss::transcribe_encoder_request(gguf.string(), window, {}, nullptr, nullptr, {});
    CHECK(absent.stage == "encoder" && !absent.present && absent.minimal &&
              absent.path == (dir / "moss-transcribe-diarize-encoder.mlmodelc").string() &&
              absent.stage_default == pcm::ComputeUnits::all &&
              absent.geometry == moss::transcribe_encoder_geometry(window),
          "the request: the adjacent bundle without the quantization tag, the window, default units all");
    pcm::generation::Candidate templated;
    templated.available = true;
    templated.matched = true;
    templated.default_units = pcm::ComputeUnits::cpu_and_ane;
    CHECK(moss::transcribe_encoder_request(gguf.string(), window, {}, &templated, nullptr, {}).stage_default ==
              pcm::ComputeUnits::cpu_and_ane,
          "with no bundle, the template's default units are the stage's");
    const moss::TranscribeEncoderFit none = moss::transcribe_encoder_fit(sidecars, gguf.string(), window, 1000);
    CHECK(none.enabled && none.route == pcm::Route::none && none.charge.resident == 0 && none.charge.transient == 0,
          "no bundle and no matching template: route none, nothing charged");

    const fs::path bundle = dir / "moss-transcribe-diarize-encoder.mlmodelc";
    const uint64_t weight_file = 4096;
    write_text(bundle / "weights" / "weight.bin", std::string(weight_file, 'w'));
    const SidecarRequest present = moss::transcribe_encoder_request(gguf.string(), window, {}, &templated, nullptr, {});
    CHECK(present.present && present.stage_default == pcm::ComputeUnits::all,
          "an adjacent bundle is present and keeps the default units all");
    CHECK(sidecars.plan(present).route == pcm::Route::prebuilt, "an adjacent bundle plans route prebuilt");
    const uint64_t parameters = 1000000;
    const moss::TranscribeEncoderFit prebuilt = moss::transcribe_encoder_fit(sidecars, gguf.string(), window, parameters);
    CoremlFitProgram program;
    program.weight_file_bytes = weight_file;
    program.runtime_floor_bytes = 2 * parameters;
    program.io_bytes = moss::transcribe_encoder_io_bytes(window);
    program.units = CoremlFitUnits::all;
    const CoremlCharge expected = coreml_programs_charge({program});
    CHECK(prebuilt.route == pcm::Route::prebuilt && !prebuilt.validated &&
              prebuilt.charge.resident == expected.resident && prebuilt.charge.transient == expected.transient,
          "a prebuilt bundle is charged at its expanded fp16 geometry with the 1.25 margin");
    CHECK(prebuilt.charge.resident == (2 * parameters + 2 * program.io_bytes) * 5 / 4,
          "the resident part: 2 bytes per encoder parameter and twice the I/O, x1.25");
    CHECK(prebuilt.weight_file_bytes == weight_file, "the fit reports the bundle's weight file");
    const moss::TranscribeEncoderFit declared = moss::transcribe_encoder_fit(
        sidecars, gguf.string(), window, parameters, [](const char *) -> uint64_t { return 64ull << 20; });
    program.io_bytes = 64ull << 20;
    CHECK(declared.charge.resident == coreml_programs_charge({program}).resident,
          "a bundle that declares more I/O than the window is charged its declared I/O");
    const moss::TranscribeEncoderFit smaller = moss::transcribe_encoder_fit(
        sidecars, gguf.string(), window, parameters, [](const char *) -> uint64_t { return 1; });
    CHECK(smaller.charge.resident == prebuilt.charge.resident,
          "a smaller declared I/O keeps the window's I/O");
    opts.compute_units = "cpu_and_ane";
    const moss::TranscribeEncoderFit ane =
        moss::transcribe_encoder_fit(CoremlSidecars(opts, m, false, moss::TRANSCRIBE_COREML_ENV_PREFIX),
                                     gguf.string(), window, parameters);
    CHECK(ane.route == pcm::Route::prebuilt && ane.charge.transient == prebuilt.charge.transient &&
              ane.charge.transient == weight_file * 5 / 4,
          "a prebuilt bundle is charged the all-units load transient whatever the units");
    opts.compute_units.reset();

    // Admission of a cold load of the prebuilt bundle: with the template
    // matched and validated for the units, the compiler reserve is the
    // template's measured one when it is the larger; otherwise the bundle's
    // default (1.6 x its weight file). At a memory reading between the two
    // the measured reserve defers the load and the default admits it.
    {
        const uint64_t default_reserve = static_cast<uint64_t>(1.6 * static_cast<double>(weight_file));
        const uint64_t measured = 1ull << 20;
        pcm::Config between = fast_config();
        between.platform = pcm::Platform::macos;
        between.os = pcm::OsVersion{15, 7, 0};
        between.available_memory = [] { return uint64_t(256) << 10; };  // 256 KiB: between the two reserves
        auto gated = pcm::Manager::create(between);
        pcm::generation::Candidate validated = templated;
        validated.memory.ane_compile_reserve_bytes = measured;
        validated.memory.validated_units = {pcm::ComputeUnits::all};
        pcm::generation::Candidate other_units = validated;
        other_units.memory.validated_units = {pcm::ComputeUnits::cpu_and_gpu};
        pcm::generation::Candidate smaller = validated;
        smaller.memory.ane_compile_reserve_bytes = 1024;
        auto reserve_of = [&](const pcm::generation::Candidate * c) {
            CoremlSidecars s(opts, gated, false, moss::TRANSCRIBE_COREML_ENV_PREFIX);
            return s.add(moss::transcribe_encoder_request(gguf.string(), window, {}, c, &fake_load, {}))
                ->spec()
                .ane_compile_reserve_bytes;
        };
        CHECK(reserve_of(nullptr) == default_reserve, "a bundle with no template keeps the default reserve");
        CHECK(reserve_of(&validated) == measured,
              "a bundle whose template matched and was validated for the units takes the measured reserve");
        CHECK(reserve_of(&other_units) == default_reserve,
              "units the template was not validated for keep the default reserve");
        CHECK(reserve_of(&smaller) == default_reserve, "the larger of the two reserves is kept");

        CoremlOptions load = opts;
        load.wait = CoremlOptions::Wait::none;
        CoremlSidecars deferred(load, gated, false, moss::TRANSCRIBE_COREML_ENV_PREFIX);
        auto held = deferred.add(moss::transcribe_encoder_request(gguf.string(), window, {}, &validated, &fake_load, {}));
        deferred.start();
        // Its own manager: the same bundle in one manager would share the model.
        CoremlSidecars admitted(load, pcm::Manager::create(between), false, moss::TRANSCRIBE_COREML_ENV_PREFIX);
        auto loaded = admitted.add(moss::transcribe_encoder_request(gguf.string(), window, {}, nullptr, &fake_load, {}));
        admitted.start();
        bool settled = false;
        for (int i = 0; i < 400 && !settled; ++i) {
            settled = held->state() == pcm::SlotState::deferred_memory && loaded->state() == pcm::SlotState::ready;
            if (!settled) std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(held->state() == pcm::SlotState::deferred_memory,
              "between the reserves, the measured reserve defers the cold load of the bundle");
        CHECK(loaded->state() == pcm::SlotState::ready, "and the default reserve alone admits it");
    }

    fs::remove(bundle / "weights" / "weight.bin");
    const moss::TranscribeEncoderFit unweighted = moss::transcribe_encoder_fit(sidecars, gguf.string(), window, parameters);
    CHECK(unweighted.route == pcm::Route::prebuilt && unweighted.weight_file_bytes == 0,
          "a bundle without a weight file reports none (the fit has no estimate for it)");
    fs::remove_all(dir);
}

// The template's measured memory gates a cold load of an adjacent prebuilt
// bundle of the template's network whether or not the library has the
// generator: with it, the probe returns the matched template; without it
// (no generator, iOS's default build), the probe returns an unavailable
// candidate, and the engine's request still carries the measured memory.
// The exporter's q8_0 bundle (weights/weight.bin 624,952,768 bytes, a 1.6x
// reserve of 999,924,428) at a reading of 1,100 MiB is deferred in both, as
// the measured reserve (1,586,495,488) requires.
void case_transcribe_encoder_measured_admission() {
    namespace moss = parakeet::moss::detail;
    const moss::TranscribeEncoderWindow window{80, 3000, 375, 1024};
    const moss::TranscribeEncoderShape shape{24, 1024, 4096, 16, 1500, 4, 1e-5f, 1e-6f};
    const pcm::generation::TemplateMemory * measured = moss::transcribe_encoder_measured_memory(window, shape);
    CHECK(measured != nullptr, "the template's network has measured memory");
    if (measured == nullptr) return;

    // The constants are the template's own.
    {
        std::ifstream in(std::string(PARAKEET_MOSS_TEMPLATE_DIR) + "/template.json");
        const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
        CHECK(!j.is_discarded() && j.contains("match") && j.contains("memory"), "template.json parses");
        if (j.is_discarded()) return;
        const nlohmann::json & md = j["match"]["metadata"];
        const nlohmann::json & mem = j["memory"];
        auto i = [&](const char * key) { return md.value(key, -1); };
        auto f = [&](const char * key) { return static_cast<float>(md.value(key, -1.0)); };
        CHECK(window.n_mels == i("moss-transcribe.audio.n_mels") &&
                  window.frames == i("moss-transcribe.audio.chunk_frames") &&
                  window.width == i("moss-transcribe.text.embedding_length") &&
                  shape.layers == i("moss-transcribe.encoder.block_count") &&
                  shape.embd == i("moss-transcribe.encoder.embedding_length") &&
                  shape.ff == i("moss-transcribe.encoder.feed_forward_length") &&
                  shape.heads == i("moss-transcribe.encoder.attention.head_count") &&
                  shape.ctx == i("moss-transcribe.encoder.context_length") &&
                  shape.merge == i("moss-transcribe.adaptor.merge_size") &&
                  window.tokens == shape.ctx / shape.merge &&
                  shape.eps == f("moss-transcribe.encoder.attention.layer_norm_epsilon") &&
                  shape.adaptor_eps == f("moss-transcribe.adaptor.layer_norm_epsilon"),
              "the measured network is the template's match");
        std::vector<pcm::ComputeUnits> units;
        for (const nlohmann::json & v : mem["validated_for"]) {
            const auto u = pcm::parse_compute_units(v.value("units", std::string()));
            if (u && std::find(units.begin(), units.end(), *u) == units.end()) units.push_back(*u);
        }
        CHECK(measured->ane_compile_reserve_bytes &&
                  *measured->ane_compile_reserve_bytes == mem.value("ane_compile_reserve_bytes", uint64_t(0)) &&
                  measured->runtime_weight_bytes == mem.value("runtime_weight_bytes", uint64_t(0)) &&
                  measured->validated_units == units,
              "the measured reserve, weights and validated units are template.json's");
    }
    moss::TranscribeEncoderShape other = shape;
    other.layers = 12;
    CHECK(moss::transcribe_encoder_measured_memory(window, other) == nullptr,
          "another encoder has no measured memory");

    const fs::path dir = make_temp_dir("transcribe-admission");
    const fs::path gguf = dir / "moss-transcribe-diarize-q8_0.gguf";
    write_text(gguf, "not a gguf");
    const fs::path weights = dir / "moss-transcribe-diarize-encoder.mlmodelc" / "weights" / "weight.bin";
    fs::create_directories(weights.parent_path());
    const uint64_t weight_file = 624952768;  // the exporter's q8_0 bundle, sparse here
    std::ofstream(weights).close();
    fs::resize_file(weights, weight_file);
    const uint64_t file_reserve = static_cast<uint64_t>(1.6 * static_cast<double>(weight_file));
    const uint64_t measured_reserve = *measured->ane_compile_reserve_bytes;
    CHECK(file_reserve == 999924428 && measured_reserve == 1862270976, "the two reserves of the q8_0 bundle");

    pcm::Config reading = fast_config();
    reading.platform = pcm::Platform::macos;
    reading.os = pcm::OsVersion{15, 7, 0};
    reading.available_memory = [] { return uint64_t(1100) << 20; };  // 1,100 MiB: between the two reserves
    CoremlOptions opts;
    opts.wait = CoremlOptions::Wait::none;

    pcm::generation::Candidate unprobed;  // what the probe returns without the generator
    unprobed.template_id = moss::TRANSCRIBE_ENCODER_TEMPLATE;
    pcm::generation::Candidate probed;    // and with it: the template matched
    probed.template_id = moss::TRANSCRIBE_ENCODER_TEMPLATE;
    probed.available = true;
    probed.matched = true;
    probed.memory = *measured;
    struct Case {
        const char * name;
        const pcm::generation::Candidate * candidate;
        moss::TranscribeEncoderShape shape;
        bool deferred;
    };
    const Case cases[] = {
        {"without the generator", &unprobed, shape, true},
        {"with the generator", &probed, shape, true},
        {"another encoder without the generator", &unprobed, other, false},
    };
    for (const Case & c : cases) {
        // Its own manager: the same bundle in one manager would share the model.
        CoremlSidecars sidecars(opts, pcm::Manager::create(reading), false, moss::TRANSCRIBE_COREML_ENV_PREFIX);
        const SidecarRequest request =
            moss::transcribe_encoder_request(gguf.string(), window, c.shape, c.candidate, &fake_load, {});
        CHECK(request.present && sidecars.plan(request).route == pcm::Route::prebuilt,
              (std::string(c.name) + ": the bundle plans route prebuilt").c_str());
        auto slot = sidecars.add(request);
        CHECK(slot->spec().ane_compile_reserve_bytes == (c.deferred ? measured_reserve : file_reserve),
              (std::string(c.name) + ": the cold load's reserve").c_str());
        sidecars.start();
        const pcm::SlotState want = c.deferred ? pcm::SlotState::deferred_memory : pcm::SlotState::ready;
        for (int n = 0; n < 400 && slot->state() != want; ++n) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        CHECK(slot->state() == want,
              (std::string(c.name) + (c.deferred ? ": deferred at 1,100 MiB" : ": admitted at 1,100 MiB")).c_str());
    }

    // A file-based reserve larger than the measured one is kept.
    fs::resize_file(weights, uint64_t(2) << 30);
    {
        CoremlSidecars sidecars(opts, pcm::Manager::create(reading), false, moss::TRANSCRIBE_COREML_ENV_PREFIX);
        auto slot = sidecars.add(moss::transcribe_encoder_request(gguf.string(), window, shape, &unprobed,
                                                                  &fake_load, {}));
        CHECK(slot->spec().ane_compile_reserve_bytes ==
                  static_cast<uint64_t>(1.6 * static_cast<double>(uint64_t(2) << 30)),
              "a larger file-based reserve is kept");
    }
    fs::remove_all(dir);
}

int main() {
    case_null_route_plan();
    case_tdt_plan_needs_validated_seams();
    case_window_k_failure_and_next_call();
    case_cannot_serve_keeps_route();
    case_call_label();
    case_owner_route();
    case_strict_route();
    case_pending_route();
    case_sidecar_groups();
    case_relative_paths();
    case_cancel_wait();
    case_strict_probe();
    case_loader_geometry();
    case_load_error_class();
    case_options();
    case_fit_envelope();
    case_generated_diarizer_envelope();
    case_sortformer_aosc_diarizer_charge();
    case_coreml_verdicts_validated();
    case_eou_full_window();
    case_underfilled_capacity();
    case_small_window_fills_capacity();
    case_short_input_rule();
    case_transcribe_encoder();
    case_transcribe_encoder_measured_admission();
#if defined(QVAC_COREML_HAVE_GGML)
    case_generated_sidecar();
    case_generated_encoder();
    case_eou_window();
    case_offline_encoder_templates();
    case_encoder_slot_capacity();
    case_template_diagnostic();
    case_diarizer_capacities();
    case_diarizer_loaded_source();
    case_transcribe_encoder_generated();
#endif
    std::printf("test-parakeet-coreml-route: %d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
