// helper functions for ggml-metal that are too difficult to implement in Objective-C

#pragma once

#include "ggml.h"

#include <stdbool.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_tensor;
struct ggml_cgraph;

enum ggml_mem_range_type {
    MEM_RANGE_TYPE_SRC = 0,
    MEM_RANGE_TYPE_DST = 1,
};

// a helper object that can be used for reordering operations to improve concurrency
//
// the fundamental idea is that a set of tasks (either ggml ops, or something else) can run concurrently if they
//   don't write to a memory that is being read by another task or written to by another task in the set
//
// with this structure, we can add tasks to the set, setting memory constraints. we can also check if a new task
//   can be added to the set without violating the constraints (i.e. if it can be executed concurrently with the
//   tasks already in the set)
//
typedef struct ggml_mem_ranges * ggml_mem_ranges_t;

ggml_mem_ranges_t ggml_mem_ranges_init(int debug);
void ggml_mem_ranges_free(ggml_mem_ranges_t mrs);

// remove all ranges from the set
void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs);

// add src or dst ranges to track
bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);

// return false if:
// - new src range overlaps with any existing dst range
// - new dst range overlaps with any existing range (src or dst)
bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const struct ggml_tensor * tensor);

// reorder the nodes in the graph to improve concurrency, while respecting the fusions of a device with props
//
// note: this implementation is generic and not specific to metal
//       if it proves to work well, we can start using it for other backends in the future
void ggml_graph_optimize(struct ggml_cgraph * gf);

// mat-mat vs mat-vec dispatch; used by both supports_op and ggml_metal_op_mul_mat*
bool ggml_metal_op_mul_mat_use_fwht (const struct ggml_tensor * op, size_t max_tg_mem);
bool ggml_metal_op_mul_mat_use_mm   (const struct ggml_tensor * op, bool has_simdgroup_mm);
bool ggml_metal_op_mul_mat_id_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm);

// the device's has_tensor_mmid, set at device init (false once any Metal device lacks it): the grouped and sorted
// matrix-unit MUL_MAT_ID paths are taken only with it, so the fusion checks and the scratch sizes see what dispatch does
void ggml_metal_set_tensor_mmid(bool ok);
bool ggml_metal_has_tensor_mmid(void);
// true if kernel_mul_mm_id_map0 is instantiated for ne20 experts per token
bool ggml_metal_mmid_map0_ok(int64_t ne20);

// the chunked SIMD-group GDN prefill (kernel_gated_delta_net_mlx_c8p): 128-wide heads, scalar gates,
// one final-state snapshot and at least 16 tokens
bool ggml_metal_gdn_c8_ok(const struct ggml_tensor * op);

// the threads of a threadgroup of the sequential GDN prompt scan (kernel_gated_delta_net_scan), 0 when it is off
int ggml_metal_gdn_scan_nt(void);

// the c8 conditions, plus the scan's float4 loads, on devices with the tensor API: whether the scan takes the op instead
// of the chunked kernel
bool ggml_metal_gdn_scan_ok(const struct ggml_tensor * op, bool has_tensor);

// scratch of the c8 prepass: the state-independent part of every (seq, v head, 8-token chunk); 0 when the scan
// takes the op
size_t ggml_metal_gdn_c8_prep_size(const struct ggml_tensor * op, bool has_tensor);

bool ggml_metal_op_mul_mat_use_mma    (const struct ggml_tensor * op);
bool ggml_metal_op_mul_mat_id_use_mma (const struct ggml_tensor * op);
bool ggml_metal_op_mul_mat_id_use_grp (const struct ggml_tensor * op);

// true if the tensor lives in the REPACK buffer type: MUL_MAT_ID weights of the types of ggml_metal_r32_supported (q8_0,
// q4_K, q5_K, q6_K, iq4_xs) in tiles of 32 rows (GGML_METAL_R32_TILE_*)
bool ggml_metal_tensor_is_r32(const struct ggml_tensor * t);
// the r32 layout would apply in the REPACK buffer (type and shape only)
bool ggml_metal_tensor_can_r32(const struct ggml_tensor * t);
bool ggml_metal_mul_mat_r32_head(const struct ggml_tensor * t);
bool ggml_metal_mul_mv_id_q8_0_rows   (const struct ggml_tensor * op);
int  ggml_metal_mul_mv_id_kq_rg      (const struct ggml_tensor * op);
bool ggml_metal_op_mul_mat_id_use_srt (const struct ggml_tensor * op);
// kernel_moe_sp: a few-token gate/up MUL_MAT_ID that it takes, a fused gate/up/GLU/down group, and its sorted GLU rows
// after the half copy of the input (bytes, 0 = none)
bool   ggml_metal_op_moe_sp_gate_ok(const struct ggml_tensor * gate);
bool   ggml_metal_op_moe_sp_ok     (const struct ggml_tensor * glu, const struct ggml_tensor * down);
bool   ggml_metal_op_moe_sp_chain_ok(const struct ggml_tensor * gate, const struct ggml_tensor * down);
bool   ggml_metal_op_moe_sp_x_ok(const struct ggml_tensor * op);
bool   ggml_metal_op_moe_sp_x_supported(const struct ggml_tensor * op);
// tokens from which kernel_mul_mm_id_map's whole-GPU map runs instead of the one-threadgroup map0
// (GGML_METAL_MMID_MAP_GPU_MIN, 256)
int64_t ggml_metal_op_mmid_map_gpu_min(void);
size_t ggml_metal_op_moe_sp_extra  (const struct ggml_tensor * gate);
// the sorted GLU rows of kernel_moe_sp fit in the GLU node's own output (none after it)
bool   ggml_metal_op_moe_sp_rows_in_glu(const struct ggml_tensor * gate);
int  ggml_metal_mul_mv_mma_id_rt      (const struct ggml_tensor * op);
bool ggml_metal_op_mul_mat_may_use_mma(const struct ggml_tensor * op); // graph structure only

// true if the types and the hadamard hint of mat-mul op allow a mat-vec kernel that adds a residual in its store. it
// reads no shapes, like ggml_metal_op_mul_mat_may_use_mma
bool ggml_metal_mul_mat_mv_may_add(const struct ggml_tensor * op);
// true if mat-mul op runs on a mat-vec kernel that can add a residual in its store (one src1 row)
bool ggml_metal_mul_mat_mv_use_add(const struct ggml_tensor * op);

// the activation and the sign vector of the sign MUL of a signed FWHT: x has the shape of the MUL. with one row both
// operands do and x is src[0]; the FWHT then reads both at the same offsets, so their order does not change the product
struct ggml_metal_fwht_operands {
    const struct ggml_tensor * x;
    const struct ggml_tensor * signs;
};
struct ggml_metal_fwht_operands ggml_metal_fwht_signed_operands(const struct ggml_tensor * mul);

// the few-row MMA kernel for a src0 type and rt src1 tiles: per 32-weight block (q4_0, q8_0 with one tile), q5_K (also q4_K with one tile), q6_K, iq4_nl/iq4_xs, pq2_0, or the generic 64-weight chunk kernel
enum ggml_metal_mma_kind { GGML_METAL_MMA_KIND_BLK, GGML_METAL_MMA_KIND_Q5_K, GGML_METAL_MMA_KIND_Q4_K, GGML_METAL_MMA_KIND_Q6_K, GGML_METAL_MMA_KIND_IQ4, GGML_METAL_MMA_KIND_PQ2_0, GGML_METAL_MMA_KIND_GEN };
enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt);

// the src1 tiles of the few-row MMA kernels for mat-mul op: one 8-row tile, or two above 8 rows
int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op);

// the weights of K per simdgroup step of the few-row MMA kernel for a src0 type and rt src1 tiles, 0 if none takes the type
int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt);

#ifdef __cplusplus
}
#endif
