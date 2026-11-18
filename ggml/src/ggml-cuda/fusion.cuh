#pragma once

#include "common.cuh"
#include "ggml-backend-impl.h"

// whether a mat-vec node can use the fused MMVQ path
bool ggml_cuda_should_fuse_mul_mat_vec_q(
        const ggml_tensor * tensor,
        const ggml_tensor * gate = nullptr,
        const ggml_tensor * glu = nullptr);

bool ggml_cuda_should_fuse_mul_mat_cublas_bias(const ggml_tensor * mm, const ggml_tensor * add);

void ggml_cuda_mul_mat_cublas_f16_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                       const ggml_tensor * bias, const ggml_tensor * gelu_erf = nullptr);

// try and fuse nodes starting at node i and return the number of nodes to skip
int ggml_cuda_try_fuse(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, int i);

// add alloc deps for the fusions that need their inputs to stay alive (called from graph_optimize)
void ggml_cuda_fusion_add_alloc_deps(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, ggml_backend_graph_optimize_params * params);

// BF16 NVFP4 MLP prefill: {gate, up} MUL_MAT -> SWIGLU -> down MUL_MAT
struct ggml_cuda_mlp_bf16_match {
    ggml_tensor *       first_mm   = nullptr;
    ggml_tensor *       second_mm  = nullptr;
    ggml_tensor *       gate_mm    = nullptr;
    ggml_tensor *       up_mm      = nullptr;
    ggml_tensor *       glu        = nullptr;
    ggml_tensor *       down_mm    = nullptr;
    const ggml_tensor * input      = nullptr;
    const ggml_tensor * gate_scale = nullptr;
    const ggml_tensor * up_scale   = nullptr;
};

// match the MLP starting at node i; the GLU is node i + 2 and the down projection node i + 3
bool ggml_cuda_match_mlp_bf16(const ggml_cgraph * cgraph, int i, ggml_cuda_mlp_bf16_match & match);
