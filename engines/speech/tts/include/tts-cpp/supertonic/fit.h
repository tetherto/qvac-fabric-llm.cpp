#pragma once

// Supertonic memory-fit preflight: project whether the Supertonic GGUF (all
// four stages in one file) fits the device memory available right now,
// without reading any weight data.
//
// The projection mirrors one Engine load plus one synthesize() BY
// CONSTRUCTION: the same loader runs metadata-only (same backend policy and
// capability probes, the same per-tensor storage-type decisions --
// precision / f16-weights materialisation -- the same pre-baked F2/F6
// declarations and the GPU pre-transpose roster), and the same stage graph
// builders are priced through ggml's size-only APIs.  What is priced:
//
//   weights -- buffer_w (every tensor at its RESOLVED storage type, plus the
//              pre-baked audit tensors) and, on GPU, buffer_w_extra (the
//              pre-transposed copies of every 2-D matmul weight -- roughly a
//              second copy of the matmul set)
//   compute -- the resident per-stage graph-cache arenas, which all stay
//              alive across the whole synthesis and across calls, so they
//              SUM.  Each stage is priced through the builders of the route
//              the runtime dispatches, so the priced graphs are the executed
//              graphs by construction.  On the fused route: the one-graph
//              text encoder (embedding + convnext chain + relpos attn/ffn
//              stack + speech-prompted tail; its persistent L x L rel_band
//              makes it quadratic in the text length), the one-graph duration
//              sentence encoder, and the vector estimator's all-steps-in-one
//              [C, T] loop graph (the dominant arena; CFG batches cond |
//              uncond along time, roughly doubling it on supertonic3).  On
//              the CPU Accelerate/CBLAS pointwise route: the text encoder's
//              per-island caches, the duration hybrid's convnext + QKV graph,
//              and the vector estimator's per-step caches with their input
//              scratchpads.  On both, the vocoder graph (dual-path priced:
//              its CPU-fallback portion lands in host extras)
//
// Host extras cover the persistent host caches a load keeps (unicode
// indexer, RoPE theta, layer-norm/tanh_k pre-downloads, the ~5 MiB scalar
// weight cache) and the synthesis working set (text embedding, encoder
// scratch, latents, the vector estimator's per-step host vectors on the
// pointwise route, the waveform); the LOAD TRANSIENT -- gguf_init's full
// host copy of the tensor data plus the conversion staging, which often IS
// the process peak -- is projected separately and the verdict takes the
// larger of load-time and synth-time host pressure.
//
// COVERAGE / REFUSALS (honest partial coverage; a wrong FITS is never
// emitted):
//   * Every stage is priced on the route it dispatches to: the fused
//     one-graph caches on GPU backends and CPU builds without Accelerate/CBLAS
//     pointwise kernels, and the per-island and per-step multi-cache sets
//     (with their input scratchpads) when the resolved CPU backend uses those
//     kernels or the duration one-graph path is env-disabled. Off the
//     pointwise kernels, an env-disabled text-encoder one-graph
//     (SUPERTONIC_DISABLE_TEXT_ONE_GRAPH) or vector loop graph
//     (SUPERTONIC_DISABLE_LOOP_GRAPH / SUPERTONIC_DISABLE_ONE_GRAPH) is not
//     modelled, nor is a multi-cache set that would run through the
//     scheduler; fit_params returns Error / "compute-path-not-supported" for
//     those.
//   * The projection covers the batch path; streaming runs the same stages
//     per chunk at smaller shapes, so the batch projection at the same text
//     length bounds it.
//   * A latent length is a PREDICTION of the duration model at runtime; the
//     audio_seconds knob sets the projected utterance length explicitly.
//
// Core ML (FitResult::coreml): the vocoder's route, from `coreml` and the
// SUPERTONIC_COREML_* environment, decided without reading the cache.
//   - A generated sidecar (coreml.cache_dir set, template match, macOS 15, a
//     device class the template does not prefer ggml on) adds the template's
//     Core ML envelope to the projection; the verdict is the Core
//     ML-inclusive one. With coreml.memory_budget_bytes, a budget only the
//     ggml projection fits resolves use = off instead (memory-degrade:
//     coreml.disabled_reason "memory", the ggml verdict).
//   - A prebuilt vocoder sidecar next to the GGUF, and an active Core ML
//     encoder or vector-estimator sidecar, return Error with reason
//     "coreml-memory-estimate-unavailable" until their resident memory is
//     priced.
//
// See tts-cpp/fit.h for the status contract and result layout.

#include "tts-cpp/coreml_options.h"
#include "tts-cpp/export.h"
#include "tts-cpp/fit.h"

#include <cstdint>
#include <string>
#include <vector>

namespace tts_cpp {
namespace supertonic {

struct FitOptions {
    // Required; same role as EngineOptions::model_gguf_path.
    std::string model_gguf_path;

    // Same semantics as the EngineOptions fields of the same name (so
    // vulkan_device -1 selects the Vulkan adapter automatically, as the
    // loader does). The resolved dispatch must be a modelled route (see
    // coverage above): a validated GPU, or the CPU with or without the
    // Accelerate/CBLAS pointwise kernels.
    int         n_gpu_layers  = 0;
    int         vulkan_device = 0;
    std::string backend;
    // Mirrors the default Engine allocation policy by construction.
    std::string precision = "auto";
    // EngineOptions::f16_weights tri-state (-1 auto / 0 off / 1 on).
    int         f16_weights = -1;
    // Mirrors EngineOptions::f16_weights_deny_list: tensors it names keep
    // their native storage type, which the weight projection follows.
    std::vector<std::string> f16_weights_deny_list;
    std::string backends_dir;
    // Mirrors EngineOptions::coreml: the vocoder's route and, for a generated
    // sidecar, its Core ML envelope (FitResult::coreml).
    CoremlOptions coreml;

    // ── Workload ──────────────────────────────────────────────────────────
    // Text length in Supertonic text tokens (Unicode code points).  The text
    // encoder and duration graphs follow it; the relative-position caches
    // are quadratic in it.
    int text_tokens = 128;

    // Projected utterance length in seconds; sets the latent length
    // (ceil(seconds * sample_rate / (base_chunk_size *
    // ttl_chunk_compress_factor)) frames) the vector estimator and vocoder
    // are priced at.  At runtime this comes out of the duration predictor.
    float audio_seconds = 10.0f;

    // CFM steps; 0 = the GGUF's default_steps.  The loop graph's node budget
    // and arena scale with it.
    int steps = 0;

    // Free-memory headroom that must remain on the device for the projection
    // to count as fitting.
    uint64_t margin_bytes = 256ull * 1024 * 1024;
};

// Project the model + workload in `opts` against the device memory available
// right now.  Reads only GGUF metadata, never weight data; builds and
// measures graphs but never allocates or executes them.  Never throws for a
// "does not fit" outcome (a valid Failure result), an unreadable model
// (Error), or an unmodelled dispatch path (Error /
// "compute-path-not-supported"); see FitStatus in tts-cpp/fit.h.
TTS_CPP_API FitResult fit_params(const FitOptions & opts);

}  // namespace supertonic
}  // namespace tts_cpp

// CLI front-end over supertonic::fit_params (the supertonic-fit-params
// tool); lives in the library so hosts can link it directly.  Exit code ==
// fit status: 0 fits, 1 does not fit, 2 error.
extern "C" TTS_CPP_API int supertonic_fit_cli_main(int argc, char ** argv);
