#pragma once

#include "common.cuh"
#include "quantize.cuh"

// The expert block of Inkling 2 with NVFP4 experts on the block-scaled tensor cores:
//   gate_up = MUL_MAT_ID(x) * scale of the expert
//   h       = situ(gate, up)
//   down    = MUL_MAT_ID(h) * scale of the expert
//   dst     = sum over the experts of a token of down * router weight
// The rows stay sorted by expert from the first matmul to the sum. Each matmul is one grouped GEMM over all experts with
// NVFP4 activations: x is quantized once per token, h in the kernel that computes it. The GEMMs write BF16, which halves
// the memory the block moves; their 4 bit operands carry far less than its 8 bit mantissa.
//
// The expert weights are kept a second time in the layout of that GEMM (the canonical blocks stay for the other paths); the
// copies of both weights of a block are made together at its first use, are shared by the contexts that read the weights
// and live until their source is written or freed.
//
// The row counts per expert are read back from the device, so the block synchronizes the stream.

struct ggml_cuda_moe_grouped_match {
    const ggml_tensor *   gate_up       = nullptr; // MUL_MAT_ID
    const ggml_tensor *   gate_up_scale = nullptr; // one value per expert
    const ggml_tensor *   down          = nullptr; // MUL_MAT_ID
    const ggml_tensor *   down_scale    = nullptr; // one value per expert
    const ggml_tensor *   weights       = nullptr; // router weight per token and used expert
    ggml_tensor *         dst           = nullptr;
    ggml_cuda_situ_params situ          = {};
    int                   n_nodes       = 0;
};

// shapes, types and the device only, no tensor data is read
bool ggml_cuda_match_moe_grouped(const ggml_cgraph * cgraph, int node_idx, ggml_cuda_moe_grouped_match & match);

// false if the block cannot run here: dst is then untouched and the nodes run one by one
bool ggml_cuda_op_moe_grouped(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_grouped_match & match);

// drops the copies of the weights stored in [data, data + size): they were written or their buffer is freed
void ggml_cuda_moe_grouped_forget(const void * data, size_t size);

// whether this build and the device run the block at all (GGML_CUDA_CUTLASS, Blackwell, GGML_CUDA_MOE_GROUPED not 0)
bool ggml_cuda_moe_grouped_supported(int device);

// whether the weights stored at data have a copy in the layout of the grouped GEMM
bool ggml_cuda_moe_grouped_has_copy(const void * data);

// whether the writes to a buffer and its release reach ggml_cuda_moe_grouped_forget, as a copy of its weights needs
bool ggml_cuda_moe_grouped_buffer_tracked(ggml_backend_buffer_t buffer);

// free memory of a device as the backend reports it to the scheduler (system memory on unified-memory devices), 0 for a
// device that is not registered
size_t ggml_cuda_device_free_memory(int device);
