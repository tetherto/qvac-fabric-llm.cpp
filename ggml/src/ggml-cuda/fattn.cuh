#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

// Node i_table is a bias table SUB(MUL_MAT(bins, rows), sinks) (ggml_cuda_match_bias_table).

// index of the attention that reads the table as its indexed bias, or -1
int ggml_cuda_flash_attn_ext_bias_table_reader(const ggml_cgraph * cgraph, int i_table);

// True if the one attention that reads the table multiplies the factors itself: the table is then not to be written, and
// the attention is told so. The factors must stay allocated and unchanged until that attention.
bool ggml_cuda_flash_attn_ext_folds_bias_table(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, int i_table);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);
