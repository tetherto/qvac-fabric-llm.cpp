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

// rows (tokens) of the loaded programs, 0 when LLAMA_COREML_LIN_DIR is unset or the programs failed to load
int llama_coreml_lin_rows(llama_coreml_lin * lin);

// whether projection tag of layer il has a program for weight [n_in, n_out]
bool llama_coreml_lin_has(llama_coreml_lin * lin, const char * tag, int il, int64_t n_in, int64_t n_out);

// input: F32 [n_in, n_tok] with n_tok <= llama_coreml_lin_rows()
llama_coreml_lin_pending llama_coreml_lin_start(llama_coreml_lin * lin, ggml_context * ctx, ggml_cgraph * graph,
        ggml_tensor * input, const char * tag, int il);

// the F32 output [n_out, n_tok]
ggml_tensor * llama_coreml_lin_finish(ggml_context * ctx, const llama_coreml_lin_pending & pending);
