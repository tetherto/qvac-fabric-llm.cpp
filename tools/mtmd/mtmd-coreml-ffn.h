#pragma once

// Core ML sidecar for the FFN of a vision encoder: Metal runs part of the intermediate channels, a Core ML program on
// CPU + Neural Engine runs the rest (same design as src/llama-coreml-ffn.mm). Supports the Qwen3.5 vision encoder.

#include "ggml.h"

#include <string>

struct mtmd_model;
struct mtmd_coreml_ffn;

#ifdef MTMD_USE_COREML_FFN
// nullptr with error set when the model or backend is not supported
mtmd_coreml_ffn * mtmd_coreml_ffn_load(const mtmd_model & model, const std::string & mmproj_path, const std::string & cache_dir, std::string & error);
void mtmd_coreml_ffn_free(mtmd_coreml_ffn * runtime);
// call after the graph compute: false if a prediction failed, which fails that encode only
bool mtmd_coreml_ffn_check(mtmd_coreml_ffn * runtime);
// FFN output incl. both biases for input [n_embd, n_tokens], or nullptr to use the normal FFN
ggml_tensor * mtmd_coreml_ffn_build(mtmd_coreml_ffn * runtime, ggml_context * ctx, ggml_cgraph * graph, ggml_tensor * input,
        ggml_tensor * up, ggml_tensor * up_b, ggml_tensor * down, ggml_tensor * down_b, int il);
#else
inline mtmd_coreml_ffn * mtmd_coreml_ffn_load(const mtmd_model &, const std::string &, const std::string &, std::string & error) {
    error = "Core ML FFN is not built (enable -DLLAMA_COREML_FFN=ON)";
    return nullptr;
}
inline void mtmd_coreml_ffn_free(mtmd_coreml_ffn *) {}
inline bool mtmd_coreml_ffn_check(mtmd_coreml_ffn *) { return true; }
inline ggml_tensor * mtmd_coreml_ffn_build(mtmd_coreml_ffn *, ggml_context *, ggml_cgraph *, ggml_tensor *,
        ggml_tensor *, ggml_tensor *, ggml_tensor *, ggml_tensor *, int) { return nullptr; }
#endif
