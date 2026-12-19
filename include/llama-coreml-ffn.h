#ifndef LLAMA_COREML_FFN_H
#define LLAMA_COREML_FFN_H

#include "llama.h"

#ifdef __cplusplus
extern "C" {
#endif

struct llama_coreml_ffn_params {
    // Writable application cache directory; templates are embedded in the library.
    const char * cache_dir;
    // Qwen3.5-0.8B uses 1024 channels; 2B supports 2048, 3072 or 4096; 4B supports 2560 or 3072; 9B uses 4096; all use one package.
    int32_t metal_channels;
    int32_t n_packages;
    // Smallest batch, 2 to 512 tokens, that uses the sidecar. The Qwen3.5 programs also take 64-row chunks, so batched
    // decode can use them: 32 suits 2B, 4B and 9B, and 64 suits 0.8B. 0.8B and 2B load the 64-row programs only at 128 or
    // less. The default, 256, suits Qwen3.8-27B, whose 512-row programs pad the rows after the last full chunk.
    int32_t min_tokens;
};

LLAMA_API struct llama_coreml_ffn_params llama_coreml_ffn_default_params(void);
LLAMA_API bool llama_supports_coreml_ffn(void);

// Optional Qwen3.5-0.8B/2B/4B/9B and Qwen3.8-27B FFN acceleration for prompt and batched-decode batches,
// built with LLAMA_COREML=ON (or LLAMA_COREML_FFN=ON).
// Requires a model loaded from an unchanged single-file GGUF on disk.
// Call after context creation, before inference. NULL params disables it.
// Configuration is context-owned; failure preserves the previous configuration.
// Active LoRA adapters, training and small batches use the normal FFN.
// The caller must serialize configuration and inference on the same context.
// A prediction failure fails that encode/decode only; discard that request's KV state, later calls use the sidecar again.
LLAMA_API bool llama_set_coreml_ffn(
        struct llama_context * ctx, const struct llama_coreml_ffn_params * params,
        char * error, size_t error_size);

// Upper estimate, in bytes, of the memory the sidecar keeps resident for the GGUF at path with these params: the int8
// Core ML weights once per loaded program plus a fixed overhead. It sits outside the Metal buffers a memory fit
// measures, so add it to the fit's margin for the Metal device. 0 for unsupported builds and models, and for splits
// outside the FFN.
LLAMA_API size_t llama_coreml_ffn_memory_estimate(const char * path, const struct llama_coreml_ffn_params * params);

#ifdef __cplusplus
}
#endif
#endif
