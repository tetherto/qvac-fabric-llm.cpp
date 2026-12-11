#include "common.cuh"

void ggml_cuda_op_ssm_conv(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * bias_add_node = nullptr, ggml_tensor * silu_dst = nullptr);

// GGML_OP_SSM_CONV_RAGGED
void ggml_cuda_op_ssm_conv_ragged(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// CONCAT(state, transpose(x)) -> SSM_CONV [-> SILU] reading state and x directly, see ggml_cuda_ssm_conv_direct_match
void ggml_cuda_op_ssm_conv_direct(ggml_backend_cuda_context & ctx, ggml_tensor * conv, ggml_tensor * silu_dst);

// writes the concat columns [tail_from, ne0) that the readers other than the direct conv need
void ggml_cuda_op_ssm_conv_concat_tail(ggml_backend_cuda_context & ctx, ggml_tensor * cc, int tail_from);
