#pragma once

#include "common.cuh"

// Bias table of Inkling 2's attention: dst[b, h, q] = sum_r bins[r, b] * rows[r, h, q] - sinks[h, q],
// a MUL_MAT with a few rows followed by the SUB of one value per (h, q), written in one pass.
struct ggml_cuda_bias_table_match {
    const ggml_tensor * bins  = nullptr; // [n_rel, n_bins]
    const ggml_tensor * rows  = nullptr; // [n_rel, n_head, n_q]
    const ggml_tensor * sinks = nullptr; // [1, n_head, n_q]
    ggml_tensor *       dst   = nullptr; // [n_bins, n_head, n_q]
};

// index of the SUB that reads the MUL_MAT at node i and forms a bias table with it, or -1; reads no tensor data
int ggml_cuda_bias_table_find_sub(const ggml_cgraph * cgraph, int i);

// Whether a node between the MUL_MAT at i and its SUB at sub writes into the buffer of an input of the MUL_MAT (an
// in-place op on it or on a view of it). The MUL_MAT must then stay in front of that node.
bool ggml_cuda_bias_table_inputs_written(const ggml_cgraph * cgraph, int i, int sub);

// matches the MUL_MAT at node i with the SUB right after it
bool ggml_cuda_match_bias_table(const ggml_cgraph * cgraph, int i, ggml_cuda_bias_table_match & m);

void ggml_cuda_op_bias_table(ggml_backend_cuda_context & ctx, const ggml_cuda_bias_table_match & m);
