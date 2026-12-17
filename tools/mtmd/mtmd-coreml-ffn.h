#pragma once

// Core ML sidecar for encoder FFNs: Metal runs part of the intermediate channels, a Core ML program on
// CPU + Neural Engine runs the rest. Supports Qwen3.5 vision and Cohere Transcribe 2.0 audio.
// The runtime follows src/llama-coreml-ffn.mm (events, start/finish ops, failure drain): change both together.

#include "ggml.h"
#include "ggml-backend.h"

#include <string>

struct mtmd_model;
struct mtmd_coreml_ffn;

#ifdef MTMD_USE_COREML_FFN
// nullptr with error set when the model or backend is not supported
mtmd_coreml_ffn * mtmd_coreml_ffn_load(const mtmd_model & model, ggml_backend_t backend, const std::string & mmproj_path,
        const std::string & cache_dir, std::string & error);
void mtmd_coreml_ffn_free(mtmd_coreml_ffn * runtime);
// call after the graph compute: false if a prediction failed, which fails that encode only
bool mtmd_coreml_ffn_check(mtmd_coreml_ffn * runtime);
// FFN output [n_embd, rows] incl. both biases for a contiguous input of n_embd columns, or nullptr to use the normal FFN
ggml_tensor * mtmd_coreml_ffn_build(mtmd_coreml_ffn * runtime, ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * input,
        ggml_tensor * up, ggml_tensor * up_b, ggml_tensor * down, ggml_tensor * down_b, int il,
        ggml_tensor * gate = nullptr, ggml_tensor * gate_b = nullptr);
// weight bytes the loaded programs keep in memory for this model, 0 if it is not supported; for memory estimates
size_t mtmd_coreml_ffn_resident_bytes(const mtmd_model & model);
#else
inline mtmd_coreml_ffn * mtmd_coreml_ffn_load(const mtmd_model &, ggml_backend_t, const std::string &, const std::string &,
        std::string & error) {
    error = "Core ML FFN is not built (enable -DLLAMA_COREML_FFN=ON)";
    return nullptr;
}
inline void mtmd_coreml_ffn_free(mtmd_coreml_ffn *) {}
inline bool mtmd_coreml_ffn_check(mtmd_coreml_ffn *) { return true; }
inline ggml_tensor * mtmd_coreml_ffn_build(mtmd_coreml_ffn *, ggml_context *, ggml_cgraph *, ggml_tensor *,
        ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, int,
        ggml_tensor * = nullptr, ggml_tensor * = nullptr) { return nullptr; }
inline size_t mtmd_coreml_ffn_resident_bytes(const mtmd_model &) { return 0; }
#endif
