// Values the flash-attention shaders and the Vulkan host must agree on. Preprocessor only, so C++ and GLSL include it.
#ifndef GGML_VK_FLASH_ATTN_SHARED_H
#define GGML_VK_FLASH_ATTN_SHARED_H

// sparse multi-row FA lists (flash_attn_mr_groups.comp): per workgroup, a 4-int header (the group count, padded to
// whole 16-key tiles) then the kept 4-key groups; FA_SHARED_FLAG_MR_GROUPS is the pipeline flag that reads them
#define FA_SHARED_MR_GROUP_KEYS      4
#define FA_SHARED_MR_GROUPS_PER_TILE 4
#define FA_SHARED_MR_GROUPS_HEADER   4
#define FA_SHARED_MR_LIST_ROWS       8 // mask rows per list: the tokens of a multi-row workgroup of eight heads
#define FA_SHARED_FLAG_MR_GROUPS     4194304
// with MR_GROUPS: binding 2 holds V rows, staged per tile into LDS (no V^T scratch)
#define FA_SHARED_FLAG_MR_VSTAGE     262144

#endif
