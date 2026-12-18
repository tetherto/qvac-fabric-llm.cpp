#pragma once

#include "ggml-backend.h"

#include <cstdint>

struct llama_model;
struct llama_coreml_lin;

llama_coreml_lin * llama_coreml_lin_init(const llama_model & model, ggml_backend_dev_t dev, const char * dir);
void llama_coreml_lin_free(llama_coreml_lin * lin);
bool llama_coreml_lin_check(llama_coreml_lin * lin);

// Experimental: dense projections y = W x on the Neural Engine, overlapped with Metal work in the same graph.
// The programs come from an offline export (scripts/coreml-lin-export.py) in the directory LLAMA_COREML_LIN_DIR.
// start() hands the input to Core ML at that point of the graph, finish() waits for the output: the Metal work built
// between the two runs while the ANE computes.

struct llama_coreml_lin_pending {
    ggml_tensor * start = nullptr; // null when the projection has no program
    ggml_tensor * xin   = nullptr;
    int64_t       n_out = 0;
    int64_t       n_tok = 0;
    void *        entry = nullptr;
};

// A positive fixed_rows denotes the original single-manifest layout.
inline int llama_coreml_lin_rows(int64_t n_tokens, int fixed_rows, int resident_rows) {
    if (fixed_rows > 0) {
        if (n_tokens < 512 || n_tokens > 2LL*fixed_rows) { return 0; }
        if (fixed_rows == 1024 ? n_tokens < 1792 : n_tokens % 2 != 0) { return 0; }
        return fixed_rows;
    }

    // Each half runs at full program size even for a short tail.
    if (n_tokens < 1792 || n_tokens > 8192 || n_tokens < resident_rows) { return 0; }
    if (resident_rows) { return resident_rows; }
    if (n_tokens <= 2048) { return 1024; }
    if (n_tokens <= 4096) { return 2048; }
    return 4096;
}

bool llama_coreml_lin_select(llama_coreml_lin * lin, int64_t n_tokens);

// whether projection tag of layer il has a program for weight [n_in, n_out]
bool llama_coreml_lin_has(llama_coreml_lin * lin, const char * tag, int il, int64_t n_in, int64_t n_out);

// input: F32 [n_in, n_tok], processed in chunks of at most the selected row count
llama_coreml_lin_pending llama_coreml_lin_start(llama_coreml_lin * lin, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * input, const char * tag, int il);

// the F32 output [n_out, n_tok]
ggml_tensor * llama_coreml_lin_finish(ggml_context * ctx, const llama_coreml_lin_pending & pending);
