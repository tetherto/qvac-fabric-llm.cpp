#ifndef GGML_VULKAN_MMID_ROUTED_H
#define GGML_VULKAN_MMID_ROUTED_H

// Shared by ggml-vulkan.cpp and mul_mm_id_routed.comp.
#define MMID_ROUTED_F 16u
#define MMID_ROUTED_WAVES 8u
#define MMID_ROUTED_WG (MMID_ROUTED_WAVES * 32u)
#define MMID_ROUTED_BM (MMID_ROUTED_WAVES * MMID_ROUTED_F)
#define MMID_ROUTED_PAIR_BM (MMID_ROUTED_BM / 2u)
#define MMID_ROUTED_BN 128u
#define MMID_ROUTED_BK 64u
// the row pad keeps B fragment loads bank-conflict free; its LDS caps occupancy at 4 workgroups per WGP, so ACO may use
// 192 VGPRs
#define MMID_ROUTED_LDS_K (MMID_ROUTED_BK + 40u)
#define MMID_ROUTED_LDS_BYTES (MMID_ROUTED_BN * MMID_ROUTED_LDS_K * 2u + MMID_ROUTED_BN * 4u)

#endif
