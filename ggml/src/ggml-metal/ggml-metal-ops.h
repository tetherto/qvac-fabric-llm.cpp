#pragma once

#include "ggml-metal-device.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef struct ggml_metal_op * ggml_metal_op_t;

struct ggml_metal_fusion; // forward decl (ggml-metal-device.h)

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        struct ggml_cgraph * gf,
        struct ggml_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph,
        struct ggml_metal_buffer_id gdn_cnt); // the zeroed counts of GGML_METAL_GDN_CNT_SLOTS, or a null buffer

void ggml_metal_op_free(ggml_metal_op_t ctx);

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx);

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx);

//
// available ops:
//

// tokens per expert
size_t ggml_metal_op_mul_mat_id_extra_tpe(const struct ggml_tensor * op);

// id map [n_tokens, n_expert]
size_t ggml_metal_op_mul_mat_id_extra_ids(const struct ggml_tensor * op);

// K slices of a tensor-path mat-mul with too few output tiles to fill the GPU (1 = no split)
int ggml_metal_op_mul_mat_splitk(const struct ggml_tensor * op, bool has_tensor);

// per-slice partial results of a split-K mat-mul, placed after dst
size_t ggml_metal_op_mul_mat_extra_splitk(const struct ggml_tensor * op, bool has_tensor);
// the partial sums of the skinny mat-mul's K slices after dst (kernel_mul_mm_sk), for any src1 row count up to 64
size_t ggml_metal_op_mul_mat_extra_sk(const struct ggml_tensor * op, bool has_tensor_mmid);
// the scratch after a MUL_MAT's dst for the partial sums of its K slices (the largest of the paths')
size_t ggml_metal_op_mul_mat_extra(const struct ggml_tensor * op, const struct ggml_metal_device_props * props);
// the half copy of an f32 src1 that the tensor-path kernels take, after that scratch (0 = none)
size_t ggml_metal_op_mul_mat_extra_f16(const struct ggml_tensor * op, bool has_tensor);
// the int8 copy of src1 of the dense int8 prompt mat-mul (kernel_mul_mm_i8_q8_0), in the same place as the half copy
size_t ggml_metal_op_mul_mat_extra_i8(const struct ggml_tensor * op, const struct ggml_metal_device_props * props);
// the half copy of a sorted MoE gate/up pass's src1 rows after the GLU output's tile list (GGML_METAL_FUSION_MOE_SRT)
size_t ggml_metal_op_mul_mat_id_extra_in_half(const struct ggml_tensor * op);

// return true if we should use the FA vector kernel for this op
bool ggml_metal_op_flash_attn_ext_use_vec(const struct ggml_tensor * op);

// return true if the op's kv_rows lists take the matrix-unit kernel (kernel_flash_attn_ext_rows_tensor)
bool ggml_metal_op_flash_attn_ext_use_rows_tensor(const struct ggml_tensor * op, bool has_tensor);

// return true if the op's kv_rows lists, shared by the 2, 4 or 8 query rows of a slice (any number with any_rows), take
// the simdgroup-matrix kernel of the GPUs without the tensor API (kernel_flash_attn_ext_rows_sg)
bool ggml_metal_op_flash_attn_ext_use_rows_sg(const struct ggml_tensor * op, const struct ggml_metal_device_props * props, bool any_rows);

// threadgroup memory of kernel_flash_attn_ext_rows_sg for nrt query rows of a slice and K/V heads of dk/dv
size_t ggml_metal_op_flash_attn_ext_rows_sg_smem(int32_t nrt, int64_t dk, int64_t dv);

size_t ggml_metal_op_flash_attn_ext_extra_pad(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_blk(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_tmp(const struct ggml_tensor * op, bool has_tensor);
size_t ggml_metal_op_flash_attn_ext_extra_kv_f16(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_idx(const struct ggml_tensor * op);
size_t ggml_metal_op_flash_attn_ext_extra_rows(const struct ggml_tensor * op);

size_t ggml_metal_op_argmax_extra(const struct ggml_tensor * op);

size_t ggml_metal_op_flash_attn_ext_back_extra_tmp(const struct ggml_tensor * op);

int ggml_metal_op_concat            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_repeat            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_acc               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_unary             (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_glu               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_sum               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_sum_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_cumsum            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_get_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_set_rows          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_diag              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_lightning_indexer (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_top_k_mask        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_top_k_rows        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_dsv4_hc           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_soft_max          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_conv          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_scan          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rwkv              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_gated_delta_net   (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_gated_delta_net_deferred(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_gdn_conv_deferred(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_solve_tri         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_set               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_cpy               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pool_1d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pool_2d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_fwht              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat_convrot   (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_convrot           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat_id        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat_id_x      (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_add_id            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_flash_attn_ext    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_flash_attn_ext_back(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_bin               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_silu_back         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_l2_norm           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_group_norm        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_norm              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rope              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rope_flux         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_im2col            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_im2col_3d         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_2d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_2d_dw        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_3d           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_transpose_1d (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_transpose_2d (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_col2im_1d         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_snake_fused       (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_upscale           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pad               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pad_reflect_1d    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_roll              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_arange            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_argmax            (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_farthest_point_sample(ggml_metal_op_t ctx, int idx);
int ggml_metal_op_spec_accept       (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_spec_tree         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_tree_walk         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ngram_hash        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_tree_mask         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_argsort           (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_top_k             (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_topk_moe          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_moe_reduce        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_tri               (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_opt_step_adamw    (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_opt_step_sgd      (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_count_equal       (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_out_prod          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_soft_max_back     (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_rms_norm_back     (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_gelu_back         (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_sigmoid_back      (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_l2_norm_back      (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat_id_back_a (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_mul_mat_id_back_b (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_conv_back_sx  (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_ssm_conv_back_c   (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_gated_delta_net_back(ggml_metal_op_t ctx, int idx);

int ggml_metal_op_snake                 (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_lstm_cell             (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_tdt_step              (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_conv_1d_dw_direct     (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_norm_channel          (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_scale_residual        (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_bias_gelu             (ggml_metal_op_t ctx, int idx);
int ggml_metal_op_pad_replicate_1d      (ggml_metal_op_t ctx, int idx);

#ifdef __cplusplus
}
#endif
