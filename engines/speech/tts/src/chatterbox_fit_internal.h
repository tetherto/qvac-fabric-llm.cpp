#pragma once

// Library-internal S3Gen measurement surface for the chatterbox memory-fit
// preflight (include/tts-cpp/chatterbox/fit.h).  Implemented in
// chatterbox_tts.cpp next to the stage graph builders it prices; consumed by
// src/chatterbox_fit.cpp.

#include "tts-cpp/chatterbox/fit.h"

#include <cstdint>
#include <string>

namespace tts_cpp::chatterbox::detail {

struct s3gen_fit_measure {
    // Weight buffer of the whole S3Gen GGUF (flow encoder + CFM + HiFT +
    // s3tokenizer + campplus + built-in voice), sized metadata-only.
    uint64_t weights_bytes = 0;

    // Sum of the five per-stage graph arenas (encoder, CFM estimator, F0,
    // STFT, HiFT) at the projected shapes.  Every one of these caches stays
    // resident once its stage has run, so they add.  The HiFT stage is
    // priced through the same [backend, CPU-last] scheduler shape the
    // runtime falls back to when the backend cannot run conv_transpose_1d;
    // its CPU portion lands in host_compute_bytes.
    uint64_t device_compute_bytes = 0;
    uint64_t host_compute_bytes   = 0;

    // Per-stage device figures behind device_compute_bytes, for the parity
    // test's byte-for-byte comparison against a real synthesis' caches.
    uint64_t encoder_bytes     = 0;
    uint64_t cfm_bytes         = 0;
    uint64_t f0_bytes          = 0;
    uint64_t stft_bytes        = 0;
    uint64_t hift_device_bytes = 0;

    // Host graph-metadata arenas the caches keep resident (64+64+8+4+64 MB).
    uint64_t host_arena_bytes = 0;

    // Host-side working slabs of one synthesis at the projected shapes:
    // input_embed, the mu/cond/z/dxdt family (they coexist mid-CFM), the mel
    // slice, the f0/source/wav sample-rate buffers, the persistent F32 CPU
    // weight mirrors (flow/input_embedding, spk_embed_affine) and the cached
    // positional embeddings / window sums.
    uint64_t host_slab_bytes = 0;

    // Projected shapes, for the caller's host-slab arithmetic and report.
    int  n_prompt_token = 0;  // built-in voice prompt tokens (reference audio is capped to the same)
    int  mel_len1       = 0;  // built-in prompt_feat mel frames
    int  n_total        = 0;
    int  T_mu           = 0;
    int  T_mel          = 0;
    bool meanflow       = true;
    bool used_b2        = false;
    bool on_cpu         = true;   // the resolved backend is the CPU

    // The resolved backend's memory, as fit_params reads it from T3's.
    bool     shares_host_memory = true;
    uint64_t device_free_bytes  = 0;
    uint64_t device_total_bytes = 0;
};

// Conditioning lengths of a caller-supplied voice.  Negative fields use the
// GGUF's built-in voice tensors, which MOSS-Speech codecs do not carry.
struct s3gen_fit_prompt {
    int n_prompt_token     = -1;
    int prompt_feat_frames = -1;
};

// Project one s3gen_synthesize_to_wav of `n_speech_tokens` speech tokens
// (batch path: +3 lookahead-silence tokens, built-in-voice conditioning
// lengths unless `prompt` supplies them) against the S3Gen GGUF at
// `gguf_path`, without reading weight data.  Resolves the backend with the
// same policy a real load applies.  Returns false with `error` set when the
// model is unreadable or a graph cannot be priced.
bool s3gen_measure_fit(const std::string & gguf_path, int n_gpu_layers,
                       const std::string & backend,
                       int n_speech_tokens, s3gen_fit_measure & out,
                       std::string * error, const s3gen_fit_prompt & prompt = {});

// What fit's memory-degrade compares (coreml_memory_degrades): the ggml
// projection (with fit.margin_bytes), the generated route's Core ML envelope
// and the free device memory. `generate` false without a generated route
// (nothing else is projected); `assessed` false then, or when the
// projection failed.
struct coreml_memory_projection {
    bool     assessed     = false;
    bool     generate     = false;
    uint64_t ggml_bytes   = 0;
    uint64_t coreml_bytes = 0;
    uint64_t device_free  = 0;
};
coreml_memory_projection project_coreml_memory(const FitOptions & fit, int speech_tokens = -1);

// Fit's memory-degrade for a process about to run Chatterbox: true when
// `fit.coreml` sets a memory budget, the S3Gen route is generated, and only
// the ggml projection fits min(free memory, budget) (fit_params then reports
// coreml.disabled_reason "memory" and the caller resolves use = off). With a
// T3 GGUF the projection is fit_params' (T3 and S3Gen). Without one (tts-cli
// on speech tokens alone) it is the S3Gen call of `speech_tokens` tokens on
// the S3Gen GGUF's own backend: its weights, compute arenas and, on memory
// shared with the host, its host extras, plus fit.margin_bytes. Without a
// budget, a generated route or (no T3) positive `speech_tokens`, false.
bool coreml_memory_degrades(const FitOptions & fit, int speech_tokens = -1);

}  // namespace tts_cpp::chatterbox::detail
