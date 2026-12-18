#pragma once

// MOSS-Transcribe's audio encoder sidecar on the shared Core ML runtime: the
// slot request (an adjacent prebuilt bundle, or the embedded template
// generated from the GGUF when there is none) and its fit charge.
//
// Portable C++ against the runtime's namespace, like the rest of Parakeet's
// runtime glue: no Core ML here, so the routing and the fit are tested on
// every platform with fake loaders.

#include "coreml/parakeet_coreml_sidecars.h"
#include "coreml_fit.h"
#include "moss/transcribe_fit.h"

#include <cstdint>
#include <string>
#include <vector>

namespace parakeet::moss::detail {

namespace pcm = ::parakeet::pcm;

// The options resolve with MOSS_COREML_DISABLE, MOSS_COREML_STRICT and
// MOSS_COREML_COMPUTE_UNITS.
constexpr const char * TRANSCRIBE_COREML_ENV_PREFIX = "MOSS";
// The family of its template.
constexpr const char * TRANSCRIBE_COREML_FAMILY = "moss-transcribe";
// The embedded template of the encoder and adaptor: one 30 s window,
// 3000 mel frames in, 375 adaptor tokens out.
constexpr const char * TRANSCRIBE_ENCODER_TEMPLATE = "moss-transcribe-enc-f3000";
constexpr const char * TRANSCRIBE_ENCODER_STAGE = "encoder";

// The window one prediction takes and returns. The loader accepts a bundle
// only when its input and output are exactly this window.
struct TranscribeEncoderWindow {
    int n_mels = 0;  // mel bands
    int frames = 0;  // mel frames per window
    int tokens = 0;  // adaptor tokens per window
    int width = 0;   // embedding width
};

// The encoder's dimensions beyond its window, from the GGUF: with the window
// they say whether a bundle compiles the embedded template's network.
struct TranscribeEncoderShape {
    int layers = 0;     // encoder blocks
    int embd = 0;       // encoder width
    int ff = 0;         // encoder feed-forward width
    int heads = 0;      // encoder attention heads
    int ctx = 0;        // encoder positions per window
    int merge = 0;      // adaptor merge size
    float eps = 0.0f;   // encoder layer-norm epsilon
    float adaptor_eps = 0.0f;
};

// The template's measured memory (the compute units it was validated for
// and the cold compile's admission reserve) when the window and shape are the
// template's network; null for any other encoder. It is compiled into every
// Core ML build, with or without the generator, so a prebuilt bundle of that
// network is admitted against the measured reserve in both.
// test-parakeet-coreml-route checks these values against template.json.
const pcm::generation::TemplateMemory * transcribe_encoder_measured_memory(const TranscribeEncoderWindow & window,
                                                                         const TranscribeEncoderShape & shape);

// The slot's geometry: the loader kind, then the window. It is part of the
// runtime's sharing key, so only loaders that accept the same window share a
// model.
std::vector<int64_t> transcribe_encoder_geometry(const TranscribeEncoderWindow & window);
// The window a LoadRequest's geometry carries; false when it is not one.
bool transcribe_encoder_window_of(const std::vector<int64_t> & geometry, TranscribeEncoderWindow & window);

// Bytes of one window's input and output at f32 (the least I/O the fit
// charges for a prebuilt bundle).
uint64_t transcribe_encoder_io_bytes(const TranscribeEncoderWindow & window);

// The embedded template probed against `gguf_path`. Nothing is read, and the
// candidate is unavailable, when the build has no generator or Core ML is
// disabled for this instance.
pcm::generation::Candidate probe_transcribe_encoder_template(const CoremlSidecars & sidecars,
                                                             const std::string & gguf_path);

// The slot request: stage "encoder", the adjacent <stem>-encoder.mlmodelc,
// the window as the loader's geometry, the probed template (null: prebuilt
// only) and the identity of the GGUF the model loaded its weights from. The
// stage's default compute units are `all` (today's prebuilt default), or the
// template's default when only the template can serve the stage. With the
// bundle present, an encoder of the template's network carries its measured
// memory (transcribe_encoder_measured_memory) for the bundle's admission
// reserve, whether or not the template was probed.
SidecarRequest transcribe_encoder_request(const std::string & gguf_path, const TranscribeEncoderWindow & window,
                                          const TranscribeEncoderShape & shape,
                                          const pcm::generation::Candidate * generated, pcm::LoadFn load_fn,
                                          const pcm::SourceStat & source);

// The encoder's Core ML charge for fit, from the route plan() gives the
// request (never from the cache, so it is the same before and after the
// first load).
struct TranscribeEncoderFit {
    bool enabled = false;        // Core ML is enabled for this instance
    std::string disabled_reason; // why not ("build", "use=off", MOSS_COREML_DISABLE, "memory", ...)
    pcm::Route route = pcm::Route::none;
    // Resident and the one load transient, margin applied: a prebuilt bundle
    // at its expanded fp16 geometry, I/O the larger of the window's and what
    // the bundle declares, and the `all` units' load transient whatever the
    // resolved units (the largest of every class), with the 1.25 margin (the
    // defaults until its envelope is measured); a generated one from its
    // template's `memory` section.
    CoremlCharge charge;
    bool validated = false;      // a generated route: the template's measured envelope
    // A prebuilt bundle's weights/weight.bin size; 0 when it is missing,
    // empty or unreadable, and the bundle then has no estimate.
    uint64_t weight_file_bytes = 0;
};

// The I/O bytes a compiled bundle declares in its metadata (0 when unknown).
// Core ML builds pass parakeet_coreml_declared_io_bytes; null charges the
// window's I/O alone.
using DeclaredIoBytesFn = uint64_t (*)(const char * bundle_path);

TranscribeEncoderFit transcribe_encoder_fit(const CoremlSidecars & sidecars, const std::string & gguf_path,
                                            const TranscribeEncoderWindow & window, uint64_t encoder_parameters,
                                            DeclaredIoBytesFn declared_io_bytes = nullptr);

// What fit_params charges for the encoder (apply_coreml_encoder): the route,
// the charge with the margin (0 for a prebuilt bundle without a weight file,
// which has no estimate), whether it is validated and why Core ML is off.
CoremlEncoderProjection transcribe_encoder_projection(const TranscribeEncoderFit & fit);

}  // namespace parakeet::moss::detail
