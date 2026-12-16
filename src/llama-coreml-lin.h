#pragma once

#include "ggml.h"

#include <cstdint>
#include <memory>

struct llama_coreml_lin;
std::shared_ptr<llama_coreml_lin> llama_coreml_lin_load(const char * directory);
struct ggml_backend;

void llama_coreml_after_router(struct ggml_backend * backend, int layer);

// The shared expert runs between the start and finish nodes.
struct llama_coreml_lin_pending {
    ggml_tensor * start = nullptr; // null when the projection has no program
    ggml_tensor * xin   = nullptr;
    int64_t       n_out = 0;
    int64_t       n_tok = 0;
    void *        entry = nullptr;
};

llama_coreml_lin_pending llama_coreml_lin_start(llama_coreml_lin * runtime, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * input, const char * tag, int il);

// the F32 output [n_out, n_tok]
ggml_tensor * llama_coreml_lin_finish(ggml_context * ctx, const llama_coreml_lin_pending & pending);
