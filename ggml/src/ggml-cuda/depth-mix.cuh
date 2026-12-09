#pragma once

#include "common.cuh"

// Depth mix of Inkling 2: softmax(scale * states^T queries) over the states, then the weighted sum of the states per query.
// The states are one tensor, or a stack and a last state that is read as is or RMS-normalized in the kernel.
struct ggml_cuda_depth_mix_match {
    const ggml_tensor * stack   = nullptr; // [n_embd, n_stack, n_tokens]
    const ggml_tensor * last    = nullptr; // [n_embd, 1, n_tokens], null when the stack holds every state
    const ggml_tensor * queries = nullptr; // [n_embd, n_queries]
    ggml_tensor *       dst     = nullptr; // [n_embd, n_queries, n_tokens]
    float scale     = 1.0f;
    float eps       = 0.0f;
    bool  norm_last = false;
    int   n_nodes   = 0; // nodes of the cgraph that the kernel replaces
};

bool ggml_cuda_depth_mix_starts_at(enum ggml_op op);

// matches the depth mix that starts at node i (the RMS_NORM, the CONCAT, the REPEAT or the first MUL_MAT)
bool ggml_cuda_match_depth_mix(const ggml_cgraph * cgraph, int i, ggml_cuda_depth_mix_match & m);

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_depth_mix_match & m);
