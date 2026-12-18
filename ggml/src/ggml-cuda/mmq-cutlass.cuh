#pragma once

#include "repack-cutlass-blockscaled.cuh"

bool ggml_cuda_cutlass_compiled();

bool ggml_cuda_repacked_mul_mat_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst);

struct ggml_cuda_cutlass_activation_layout {
    size_t size_values     = 0;
    size_t offset_scales   = 0;
    size_t size_scales     = 0;
    size_t offset_rows     = 0;
    size_t size_rows       = 0;
    size_t size_allocation = 0;

    int       m        = 0;
    int       k        = 0;
    int       k_padded = 0;
    ggml_type type     = GGML_TYPE_COUNT;

    float fp8_input_scale = 0.0f; // GGML_TYPE_F8_E4M3: static activation scale, 0 for a dynamic one
};

struct ggml_cuda_cutlass_activation {
    const uint8_t * values     = nullptr;
    const uint8_t * scales     = nullptr;
    const float *   row_scales = nullptr;

    int       m        = 0;
    int       k        = 0;
    int       k_padded = 0;
    ggml_type type     = GGML_TYPE_COUNT;

    // false when a fused producer skipped writing src1, so a matmul must not fall back to reading it
    bool src1_written = true;
};

bool ggml_cuda_cutlass_get_activation_layout(ggml_backend_cuda_context &           ctx,
                                             const ggml_tensor *                   src0,
                                             const ggml_tensor *                   src1,
                                             const ggml_tensor *                   dst,
                                             ggml_cuda_cutlass_activation_layout & layout);

bool ggml_cuda_cutlass_prepare_activation(ggml_backend_cuda_context &                 ctx,
                                          const ggml_tensor *                         src1,
                                          const ggml_cuda_cutlass_activation_layout & layout,
                                          void *                                      workspace,
                                          size_t                                      workspace_size,
                                          ggml_cuda_cutlass_activation &              activation);

enum class ggml_cuda_cutlass_result {
    success,
    fallback,
    failure,
};

constexpr bool ggml_cuda_cutlass_result_can_fallback(ggml_cuda_cutlass_result result) {
    return result == ggml_cuda_cutlass_result::fallback;
}

ggml_cuda_cutlass_result ggml_cuda_cutlass_mul_mat_prequantized(ggml_backend_cuda_context &          ctx,
                                                                const ggml_tensor *                  src0,
                                                                const ggml_tensor *                  src1,
                                                                ggml_tensor *                        dst,
                                                                const ggml_cuda_cutlass_activation & activation);

ggml_cuda_cutlass_result ggml_cuda_cutlass_mul_mat_prequantized_bf16(ggml_backend_cuda_context &          ctx,
                                                                     const ggml_tensor *                  src0,
                                                                     const ggml_tensor *                  src1,
                                                                     const ggml_tensor *                  dst,
                                                                     const ggml_cuda_cutlass_activation & activation,
                                                                     void *                               output);

ggml_cuda_cutlass_result ggml_cuda_cutlass_mul_mat(
        ggml_backend_cuda_context & ctx,
        const ggml_tensor * src0,
        const ggml_tensor * src1,
        ggml_tensor * dst);

// Sizes of the NVFP4 form of n_rows activation rows of k values: packed values, then block scales in the CUTLASS layout.
bool ggml_cuda_cutlass_nvfp4_rows_size(int64_t n_rows, int64_t k, size_t & size_values, size_t & size_scales);

// Bytes of block scales that 128 rows of k values take in the CUTLASS layout.
size_t ggml_cuda_cutlass_scale_tile_size(int64_t k);

// One group of a grouped NVFP4 GEMM: dst[m, n] = row_scales[m] * (activation[m, k] x weight[n, k]^T), rounded to BF16.
// The activation rows of a group start at a multiple of 128 rows of their buffers, as its block scales need.
struct ggml_cuda_cutlass_group {
    int             m                 = 0;
    const uint8_t * activation        = nullptr;
    const uint8_t * activation_scales = nullptr;
    const float *   row_scales        = nullptr;
    const char *    weight            = nullptr;
    const uint8_t * weight_scales     = nullptr;
    void *          dst               = nullptr; // BF16
};

// All groups in one kernel launch; n and k are shared, k a multiple of 128.
ggml_cuda_cutlass_result ggml_cuda_cutlass_grouped_gemm(
        ggml_backend_cuda_context & ctx, const std::vector<ggml_cuda_cutlass_group> & groups, int n, int k);
