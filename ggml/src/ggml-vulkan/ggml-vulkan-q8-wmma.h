#ifndef GGML_VULKAN_Q8_WMMA_H
#define GGML_VULKAN_Q8_WMMA_H

// Included by ggml-vulkan.cpp and mul_mm_q8_0_wmma.comp, so it holds preprocessor definitions only.
// The producer-wave Q8_0 WMMA tile multiplies on the waves covering this many B columns; wider B never takes it.
#define GGML_VK_Q8_0_WMMA_PW_COLS 64u
// Its wide variant multiplies on eight waves covering the whole 128-column tile and stages weights on four more.
#define GGML_VK_Q8_0_WMMA_PW_WIDE_COLS 128u

#endif
