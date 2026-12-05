// Values the flash-attention shaders and the Vulkan host must agree on. Preprocessor only, so C++ and GLSL include it.
#ifndef GGML_VK_FLASH_ATTN_SHARED_H
#define GGML_VK_FLASH_ATTN_SHARED_H

// vk_fa_pipeline_state::flags bits the shaders read
#define FA_SHARED_FLAG_BIAS_FOLD 131072
#define FA_SHARED_FLAG_BIAS_OPT  262144

// flash_attn_mask_opt.comp packs a 2-bit state for each of 16 key blocks into one summary word
#define FA_SHARED_MASK_OPT_BLOCKS_PER_WORD 16
#define FA_SHARED_MASK_OPT_STATE_BITS      2

// sparse multi-row FA lists (flash_attn_mr_groups.comp): per workgroup, a 4-int header (the group count, padded to
// whole 16-key tiles) then the kept 4-key groups; FA_SHARED_FLAG_MR_GROUPS is the pipeline flag that reads them
#define FA_SHARED_MR_GROUP_KEYS      4
#define FA_SHARED_MR_GROUPS_PER_TILE 4
#define FA_SHARED_MR_GROUPS_HEADER   4
#define FA_SHARED_MR_LIST_ROWS       8 // mask rows per list: the tokens of a multi-row workgroup of eight heads
#define FA_SHARED_FLAG_MR_GROUPS     4194304

// K of the folded bias table's MUL_MAT: the width of its weight and input rows
#define FA_SHARED_BIAS_FOLD_K 16

// WPF: the WMMA tile, head size, K/V tile keys and LDS row padding (halves) that size its shared arrays
#define FA_SHARED_WPF_TILE    16
#define FA_SHARED_WPF_HS      128
#define FA_SHARED_WPF_KT      32
#define FA_SHARED_WPF_ROW_PAD 8
// bins in one wave's bias window: two WMMA results of FA_SHARED_WPF_TILE bins
#define FA_SHARED_WPF_WINDOW  (2 * FA_SHARED_WPF_TILE)
// the gated WPF module's gate buffer, bound after the 12 bindings every FA module shares
#define FA_SHARED_WPF_GATE_BINDING 12
// mask_n_head_log2 bit: WPF scores in-range, unmasked, single-bin key steps without its per-key path
#define FA_SHARED_WPF_FAR_STEP_BIT (1u << 25)

// coopmat_layout_probe.comp: one wave of this many lanes writes, per matrix and lane, its length and then one slot per
// tile element, UNUSED past the length
#define FA_SHARED_PROBE_TILE   16
#define FA_SHARED_PROBE_LANES  32
#define FA_SHARED_PROBE_UNUSED 0xffffffffu

#endif
