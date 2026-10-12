#include "common-context.cuh"

void ggml_cuda_flash_attn_ext_back(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_back_supported(int device, const ggml_tensor * dst);
