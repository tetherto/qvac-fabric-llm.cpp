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

// whether the device has attention kernels that read an indexed bias themselves
bool ggml_cuda_flash_attn_ext_kernel_bias_supported(int device);

// whether this build compacts the K/V view of sliding-window attention or trims causal prefixes at all; a build drives
// the devices of one vendor
bool ggml_cuda_flash_attn_ext_compact_supported();

// True if the attention scans its mask for the compact path or for causal prefixes: the scan reads counts back to the
// host, which a stream cannot do while it is captured, so a graph with such a node must not be captured as a CUDA graph.
bool ggml_cuda_flash_attn_ext_reads_back(const ggml_tensor * dst);

#ifdef GGML_CUDA_H3_FLASH_ATTN
bool ggml_cuda_try_h3_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
int ggml_cuda_try_h3_flash_attn_fusion(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i);
bool ggml_cuda_graph_uses_h3_flash_attn(const ggml_backend_cuda_context & ctx, const ggml_cgraph * graph);
void ggml_cuda_release_h3_flash_workspace(ggml_backend_cuda_context & ctx);
#endif
