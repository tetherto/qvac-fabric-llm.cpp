#include "common.cuh"

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst);

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst);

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
