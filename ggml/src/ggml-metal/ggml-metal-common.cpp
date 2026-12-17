#include "ggml-metal-common.h"
#include "ggml-metal-impl.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-ops.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include <atomic>
#include <cstdlib>
#include <algorithm>
#include <vector>

// must stay in sync with the kernel_fwht_<type>_<N> templates in misc.metal. Widths up to
// 512 run on the simdgroup kernel and need no threadgroup memory. The wider ones allocate
// float[N] per threadgroup, so they are only available where that fits.
static bool ggml_metal_fwht_supported_size(int64_t n, size_t max_tg_mem) {
    if (n == 64 || n == 128 || n == 256 || n == 512) {
        return true;
    }

    if (n == 1024 || n == 2048 || n == 4096 || n == 8192) {
        return (size_t) n * sizeof(float) <= max_tg_mem;
    }

    return false;
}

// the FWHT kernels handle a Hadamard-hinted MUL_MAT only under these conditions. supports_op
// and the dispatch must ask the same question: an F16 src1 that is admitted but then falls
// through reaches the generic path, which has no F32 src0 by F16 src1 kernel.
bool ggml_metal_op_mul_mat_use_fwht(const struct ggml_tensor * op, size_t max_tg_mem) {
    return ggml_get_op_params_i32(op, 1) == GGML_HINT_SRC0_IS_HADAMARD && op->type == GGML_TYPE_F32 &&
           (op->src[1]->type == GGML_TYPE_F32 || op->src[1]->type == GGML_TYPE_F16) && ggml_is_contiguous(op->src[1]) &&
           ggml_is_contiguous(op) && ggml_are_same_shape(op->src[1], op) &&
           ggml_metal_fwht_supported_size(op->src[1]->ne[0], max_tg_mem);
}

struct ggml_metal_fwht_operands ggml_metal_fwht_signed_operands(const struct ggml_tensor * mul) {
    const bool x_first = ggml_are_same_shape(mul, mul->src[0]);
    return { x_first ? mul->src[0] : mul->src[1], x_first ? mul->src[1] : mul->src[0] };
}

bool ggml_metal_op_mul_mat_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne11 = op->src[1]->ne[1];

    const bool full_f32 = op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                          ggml_get_op_params_i32(op, 3) == GGML_PREC_F32;

    return !full_f32 &&
           !ggml_is_transposed(op->src[0]) &&
           !ggml_is_transposed(op->src[1]) &&
           has_simdgroup_mm && ne11 > 8 && ne00 >= 32;
}

// -1 until a device sets it, then 1 while every Metal device has has_tensor_mmid
static std::atomic<int> g_ggml_metal_tensor_mmid{-1};

void ggml_metal_set_tensor_mmid(bool ok) {
    if (!ok) {
        g_ggml_metal_tensor_mmid = 0;
        return;
    }
    int expected = -1;
    g_ggml_metal_tensor_mmid.compare_exchange_strong(expected, 1);
}

bool ggml_metal_has_tensor_mmid(void) {
    return g_ggml_metal_tensor_mmid.load() == 1;
}

bool ggml_metal_mmid_map0_ok(int64_t ne20) {
    // the instantiations of kernel_mul_mm_id_map0 in kernels/mul_mm.metal
    switch (ne20) {
        case 1: case 2: case 3: case 4: case 5: case 6: case 7: case 8: case 9: case 10: case 11: case 12:
        case 14: case 16: case 17: case 22: case 23:
            return true;
        default:
            return false;
    }
}

bool ggml_metal_gdn_c8_ok(const struct ggml_tensor * op) {
    return op->op == GGML_OP_GATED_DELTA_NET &&
        op->src[0]->type == GGML_TYPE_F32 &&
        op->src[1]->type == GGML_TYPE_F32 &&
        op->src[2]->type == GGML_TYPE_F32 &&
        op->src[3]->type == GGML_TYPE_F32 &&
        op->src[4]->type == GGML_TYPE_F32 &&
        op->src[5]->type == GGML_TYPE_F32 &&
        op->src[0]->ne[0] == 128 &&
        op->src[1]->ne[0] == 128 &&
        op->src[2]->ne[0] == 128 &&
        op->src[3]->ne[0] == 1 &&
        op->src[0]->ne[1] == op->src[1]->ne[1] &&
        op->src[0]->ne[2] == op->src[2]->ne[2] &&
        op->src[1]->ne[2] == op->src[2]->ne[2] &&
        op->src[0]->ne[3] == op->src[2]->ne[3] &&
        op->src[1]->ne[3] == op->src[2]->ne[3] &&
        op->src[3]->ne[1] == op->src[2]->ne[1] &&
        op->src[4]->ne[1] == op->src[2]->ne[1] &&
        op->src[3]->ne[2] == op->src[2]->ne[2] &&
        op->src[4]->ne[2] == op->src[2]->ne[2] &&
        op->src[3]->ne[3] == op->src[2]->ne[3] &&
        op->src[4]->ne[3] == op->src[2]->ne[3] &&
        op->src[2]->ne[1] * op->src[2]->ne[3] >= 8 &&
        op->src[2]->ne[2] >= GGML_METAL_GDN_C8_MIN_TOKENS &&
        ggml_get_op_params_i32(op, 0) == 1 &&
        ggml_is_contiguous(op->src[0]) &&
        ggml_is_contiguous(op->src[1]) &&
        op->src[2]->nb[0] == sizeof(float) &&
        op->src[2]->nb[1] == 128*sizeof(float) &&
        op->src[2]->nb[2] >= op->src[2]->ne[1]*op->src[2]->nb[1] &&
        op->src[2]->nb[3] >= op->src[2]->ne[2]*op->src[2]->nb[2] &&
        op->src[2]->nb[2] % sizeof(float) == 0 &&
        op->src[2]->nb[3] % sizeof(float) == 0 &&
        ggml_is_contiguous(op->src[3]) &&
        ggml_is_contiguous(op->src[4]) &&
        ggml_is_contiguous(op->src[5]);
}

int ggml_metal_gdn_scan_nt(void) {
    // GGML_METAL_GDN_SCAN=0 keeps the chunked kernel; GGML_METAL_GDN_SCAN_NT: threads of a threadgroup (128, 256, 512),
    // NT/8 state rows that share its staged keys
    static const bool use_scan = getenv("GGML_METAL_GDN_SCAN") == nullptr || atoi(getenv("GGML_METAL_GDN_SCAN")) != 0;
    static const int  scan_nt  = getenv("GGML_METAL_GDN_SCAN_NT") ? atoi(getenv("GGML_METAL_GDN_SCAN_NT")) : 128;

    return use_scan && (scan_nt == 128 || scan_nt == 256 || scan_nt == 512) ? scan_nt : 0;
}

// the base of a tensor's buffer is aligned to 32 bytes (the Metal buffer types' alignment), so a view's offset decides
// whether its first element is 16-byte aligned. unlike the data pointer, view_offs is set when the buffer sizes are
// planned, so get_alloc_size and the encoder take the same decision
static bool ggml_metal_view_offs_aligned16(const struct ggml_tensor * t) {
    return t->view_offs % 16 == 0;
}

bool ggml_metal_gdn_scan_ok(const struct ggml_tensor * op, bool has_tensor) {
    // devices with the tensor API (M5): on an M3 Ultra the chunked kernel is faster (Qwen4-35B-A3B Q8_0, llama-bench
    // pp2048: 2240 with the scan, 2285 without at ub 2048; 1835 and 1868 at ub 512); the M5 numbers are in
    // kernel_gated_delta_net_scan_impl's commit. The scan reads q, k and v as float4: the c8 conditions plus 16-byte
    // aligned starts and token/seq strides
    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * v = op->src[2];

    return has_tensor && ggml_metal_gdn_scan_nt() > 0 && op->src[6] == nullptr && ggml_metal_gdn_c8_ok(op) &&
        ggml_metal_view_offs_aligned16(q) && ggml_metal_view_offs_aligned16(k) && ggml_metal_view_offs_aligned16(v) &&
        v->nb[2] % 16 == 0 && v->nb[3] % 16 == 0;
}

size_t ggml_metal_gdn_c8_prep_size(const struct ggml_tensor * op, bool has_tensor) {
    // only the chunked kernel reads the prepass scratch: none when the scan takes the op
    if (op->src[6] != nullptr || !ggml_metal_gdn_c8_ok(op) || ggml_metal_gdn_scan_ok(op, has_tensor)) {
        return 0;
    }

    const int64_t Hv = op->src[2]->ne[1];
    const int64_t T  = op->src[2]->ne[2];
    const int64_t B  = op->src[2]->ne[3];

    // per chunk: W (8 x 128), T (8 x 8), masked Q K^T (8 x 8)
    return (size_t) B*Hv*((T + 7)/8)*(128*8 + 8*8 + 8*8)*sizeof(float);
}

bool ggml_metal_op_mul_mat_id_use_mm(const struct ggml_tensor * op, bool has_simdgroup_mm) {
    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne20 = op->src[2]->ne[0];
    const int64_t ne21 = op->src[2]->ne[1];

    // repacked weights: kernel_mul_mm_id decodes Q8_0 tiles only (the k-quant tiles run on the sorted kernel at any token
    // count, see ggml_metal_op_mul_mat_id_use_srt, else on the tile mat-vec)
    const bool r32_ok = !ggml_metal_tensor_is_r32(op->src[0]) || op->src[0]->type == GGML_TYPE_Q8_0;

    return has_simdgroup_mm && ne00 >= 64 && ne02 <= 1024 && ne21 >= 32 && ggml_metal_mmid_map0_ok(ne20) && r32_ok;
}

// fewest tokens of q8_0 experts on the few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_ID_Q8_0_MIN = 16;

// src1 rows per 8x8 simdgroup matrix tile of the few-row MMA kernels
static constexpr int64_t GGML_METAL_MMA_TILE_ROWS = 8;

// MUL_MAT_ID on the few-row MMA kernels: the most (token, slot) pairs the kernels group by expert (32*MMID_GRP_H in
// kernels/common.h)
static constexpr int64_t GGML_METAL_MMA_ID_PAIRS_MAX = 256;

// weights per K step of the q5_K, q6_K, pq2_0 and generic few-row MMA kernels, and of the iq4 kernel
static constexpr int64_t GGML_METAL_MMA_K_CHUNK = 64;
static constexpr int64_t GGML_METAL_MMA_K_IQ4   = 32;

enum ggml_metal_mma_kind ggml_metal_mul_mv_mma_kind(enum ggml_type type, int rt) {
    if (type == GGML_TYPE_Q4_0 || (type == GGML_TYPE_Q8_0 && rt == 1)) {
        return GGML_METAL_MMA_KIND_BLK;
    }
    if (type == GGML_TYPE_Q4_K && rt == 1) {
        return GGML_METAL_MMA_KIND_Q4_K;
    }
    if (type == GGML_TYPE_IQ4_NL || (type == GGML_TYPE_IQ4_XS && rt == 2)) {
        return GGML_METAL_MMA_KIND_IQ4;
    }
    switch (type) {
        case GGML_TYPE_Q5_K:  return GGML_METAL_MMA_KIND_Q5_K;
        case GGML_TYPE_Q6_K:  return GGML_METAL_MMA_KIND_Q6_K;
        case GGML_TYPE_PQ2_0: return GGML_METAL_MMA_KIND_PQ2_0;
        default:              return GGML_METAL_MMA_KIND_GEN;
    }
}

int ggml_metal_mul_mv_mma_rt(const struct ggml_tensor * op) {
    return op->src[1]->ne[1] > GGML_METAL_MMA_TILE_ROWS ? 2 : 1;
}

static bool ggml_metal_mul_mv_mma_type_supported(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_PQ2_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q1_0:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ2_XXS:
        case GGML_TYPE_IQ2_XS:
        case GGML_TYPE_IQ2_S:
        case GGML_TYPE_IQ3_XXS:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_IQ1_S:
        case GGML_TYPE_IQ1_M:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_IQ4_XS:
        case GGML_TYPE_TQ2_0:
            return true;
        default:
            return false;
    }
}

int64_t ggml_metal_mul_mv_mma_k_step(enum ggml_type type, int rt) {
    if (!ggml_metal_mul_mv_mma_type_supported(type)) {
        return 0;
    }
    switch (ggml_metal_mul_mv_mma_kind(type, rt)) {
        case GGML_METAL_MMA_KIND_BLK: return ggml_blck_size(type);
        case GGML_METAL_MMA_KIND_IQ4: return GGML_METAL_MMA_K_IQ4;
        default:                      return GGML_METAL_MMA_K_CHUNK;
    }
}

static bool ggml_metal_mul_mat_mma_type_ok(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const int64_t step = ggml_metal_mul_mv_mma_k_step(src0->type, ggml_metal_mul_mv_mma_rt(op));

    return step > 0 && src0->ne[0] % step == 0 && src0->nb[0] == ggml_type_size(src0->type);
}

// the fewest src1 rows at which the few-row MMA kernels beat the mat-vec kernels (measured on an M3 Ultra). F32 and BF16
// start at 2: their weights in quantized models are small (MoE routers, GDN alpha/beta, the DFlash fc), and there the
// mat-vec kernels are up to 3x slower at 2..5 rows
static int64_t ggml_metal_mul_mv_mma_rows_min(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_TQ2_0:
            return 5;
        case GGML_TYPE_F16:
        case GGML_TYPE_Q2_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q2_K:
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_MXFP4:
        case GGML_TYPE_NVFP4:
            return 3;
        default:
            return 2;
    }
}

// the most src1 rows of the few-row MMA kernels; rows past the 16 of one threadgroup run as more threadgroups. Measured on
// an M3 Ultra over the FFN mat-muls of Qwen3.8-27B (gate/up 17408x5120, down 5120x17408), where they beat mul_mm; Q6_K and
// the types not measured keep 16
// bf16: the narrow mat-muls of Qwen4-35B-A3B (hyper-connection mixers, GDN beta/alpha, attention gates) on an M5 Ultra at
// 24..48 rows, where mul_mm runs one or two threadgroups: [2048 x 64] 16.1 -> 5.6 us at 32 rows, [8192 x 260] 28.0 -> 23.2,
// [256 x 8192] 15.1 -> 10.7, [2048 x 512] 17.0 -> 8.0; at 64 rows the mixer shapes lose (29.8 -> 34.9, 17.0 -> 18.2)
static int64_t ggml_metal_mul_mv_mma_rows_max(enum ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_K:
            return 64;
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q5_K:
            return 48;
        default:
            return 16;
    }
}

bool ggml_metal_op_mul_mat_use_mma(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // the batch shape goes into int16 function constants
    const bool batch_ok = src1->ne[2] <= INT16_MAX && src1->ne[2]/src0->ne[2] <= INT16_MAX && src1->ne[3]/src0->ne[3] <= INT16_MAX;

    return ggml_metal_mul_mat_mma_type_ok(op) && batch_ok &&
        src1->type == GGML_TYPE_F32 && src1->ne[1] >= ggml_metal_mul_mv_mma_rows_min(src0->type) && src1->ne[1] <= ggml_metal_mul_mv_mma_rows_max(src0->type) &&
        !ggml_is_transposed(src0) && !ggml_is_transposed(src1) &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && src1->nb[3] % 16 == 0;
}

// groups of 8 pairs (one 8-column tile) at every batch size: the tokens of a batch rarely share an expert more than a few
// times (Inkling 2 Mini, 128 experts, 8 used: ~2 pairs an expert at 8 to 24 tokens), so 16-column groups were mostly
// padding. on an M5 Ultra 16-column groups ran a 12-token Inkling 2 Mini step in 43.3 ms against 34.1, a 24-token one in
// 55.5 against 45.4; an expert that more pairs selected runs as several groups
int ggml_metal_mul_mv_mma_id_rt(const struct ggml_tensor * op) {
    GGML_UNUSED(op);
    return 1;
}

// MUL_MAT_ID on the matrix units over the expert-sorted list of kernel_mul_mm_id_map0 (kernel_mul_mm_id_srt), on devices
// with has_tensor_mmid: only the active (expert, 16-pair)
// tiles are dispatched, where the grouped kernel runs a threadgroup per pair that scans all ids and mul_mm_id pads each
// expert to 32 tokens
// kernel_moe_sp (Splash's few-row expert tiles on the r32 k-quant tiles), on devices with the tensor MUL_MAT_ID
// kernels unless GGML_METAL_MOE_SP=0, from GGML_METAL_MOE_SP_MIN tokens (5; at 4 llama-bench steps lost 3%) to
// GGML_METAL_MOE_SP_MAX (256; the int8 tiles win from 384).
// ggml_metal_has_tensor_mmid: devices with the tensor API (on by default on M5/M6 and A19/A20, GGML_METAL_TENSOR_ENABLE
// elsewhere) whose tensor MUL_MAT_ID kernels compile

static bool ggml_metal_moe_sp_type(enum ggml_type t) {
    return t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K || t == GGML_TYPE_IQ4_XS;
}

// GGML_OP_MUL_MAT_ID_X on the expert tiles: the extra expert's weight a q8_0 matrix in rows (file layout), its rows' blocks
// read whole by a tile's lanes
bool ggml_metal_op_moe_sp_x_ok(const struct ggml_tensor * op) {
    const ggml_tensor * ax = op->src[3];
    return op->op == GGML_OP_MUL_MAT_ID_X && ax && ax->type == GGML_TYPE_Q8_0 && ggml_is_contiguous(ax) &&
        !ggml_metal_tensor_is_r32(ax) && ax->ne[0] % 64 == 0 && ax->ne[1] % 32 == 0 && ax->nb[1] % 2 == 0;
}

bool ggml_metal_op_moe_sp_gate_ok(const struct ggml_tensor * gate) {
    static const bool    on = getenv("GGML_METAL_MOE_SP") == nullptr || atoi(getenv("GGML_METAL_MOE_SP")) != 0;
    static const int64_t mn = getenv("GGML_METAL_MOE_SP_MIN") ? atoi(getenv("GGML_METAL_MOE_SP_MIN")) : 5;

    if (!on || !ggml_metal_has_tensor_mmid() || (gate->op != GGML_OP_MUL_MAT_ID && gate->op != GGML_OP_MUL_MAT_ID_X)) {
        return false;
    }
    if (gate->op == GGML_OP_MUL_MAT_ID_X && !ggml_metal_op_moe_sp_x_ok(gate)) {
        return false;
    }

    const ggml_tensor * w    = gate->src[0];
    const ggml_tensor * src1 = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];

    const int64_t ne21 = ids->ne[1];

    // the sort into tiles needs a kernel_mul_mm_id_map0 instance for ne20; kernel_mul_mm_id_in_half reads src1 in float4
    // loads (16-byte aligned rows, also for a view at an offset) into the GLU buffer's half copy, as for kernel_moe_i8
    return ne21 >= mn && ggml_metal_moe_sp_type(w->type) && ggml_metal_tensor_is_r32(w) &&
        w->ne[0] % 256 == 0 && w->ne[1] % 32 == 0 && w->ne[2] <= 1024 && ggml_metal_mmid_map0_ok(ids->ne[0]) &&
        src1->type == GGML_TYPE_F32 && src1->ne[0] == w->ne[0] && src1->ne[1] == 1 && src1->ne[2] == ne21 &&
        src1->nb[0] == sizeof(float) && src1->nb[2] % 16 == 0 && (uintptr_t) src1->data % 16 == 0 &&
        ggml_metal_op_mul_mat_id_extra_in_half(gate) > 0 && ids->nb[0] == sizeof(int32_t);
}

// supports_op of GGML_OP_MUL_MAT_ID_X: a gate/up (src1 one row a token) or down (src1 a row a pair) of the expert tiles
// with its few tokens; it runs only fused (ggml_metal_op_mul_mat_id_x)
bool ggml_metal_op_moe_sp_x_supported(const struct ggml_tensor * op) {
    static const bool    on = getenv("GGML_METAL_MOE_SP") == nullptr || atoi(getenv("GGML_METAL_MOE_SP")) != 0;
    static const int64_t mn = getenv("GGML_METAL_MOE_SP_MIN") ? atoi(getenv("GGML_METAL_MOE_SP_MIN")) : 5;
    static const int64_t mx = getenv("GGML_METAL_MOE_SP_MAX") ? atoi(getenv("GGML_METAL_MOE_SP_MAX")) : 256;

    const ggml_tensor * w    = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * ids  = op->src[2];

    // a weight not allocated yet (a caller that asks before it allocates, like test-backend-ops) passes on its type and
    // shape: the scheduler asks about model weights, which are in their buffers by then
    const bool w_r32 = ggml_metal_tensor_is_r32(w) || (w->buffer == nullptr && ggml_metal_tensor_can_r32(w));

    return on && ggml_metal_has_tensor_mmid() && ggml_metal_op_moe_sp_x_ok(op) && ggml_metal_moe_sp_type(w->type) &&
        w_r32 && ids->ne[1] >= mn && ids->ne[1] <= mx && src1->type == GGML_TYPE_F32 &&
        (src1->ne[1] == 1 || src1->ne[1] == ids->ne[0]) && op->type == GGML_TYPE_F32;
}

bool ggml_metal_op_moe_sp_ok(const struct ggml_tensor * glu, const struct ggml_tensor * down) {
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];

    if (!gate || !up || !ggml_metal_op_moe_sp_gate_ok(gate) || up->op != gate->op || down->op != gate->op) {
        return false;
    }
    // GGML_OP_MUL_MAT_ID_X: the same extra expert in the three
    if (gate->op == GGML_OP_MUL_MAT_ID_X &&
        (!ggml_metal_op_moe_sp_x_ok(up) || !ggml_metal_op_moe_sp_x_ok(down) ||
         ggml_get_op_params_i32(up, 1) != ggml_get_op_params_i32(gate, 1) ||
         ggml_get_op_params_i32(down, 1) != ggml_get_op_params_i32(gate, 1))) {
        return false;
    }

    const ggml_tensor * wg = gate->src[0];
    const ggml_tensor * wu = up->src[0];
    const ggml_tensor * wd = down->src[0];

    const int64_t nf = wg->ne[1];

    // past GGML_METAL_MOE_SP_MAX tokens only for a q6_K down projection, which has no int8 tiles: its half kernels
    // are slower (M5 Ultra, Qwen4-35B-A3B UD-Q4_K_M q5_K/q6_K layers at 2048 tokens 3.64 -> 2.78 ms)
    static const int64_t mx = getenv("GGML_METAL_MOE_SP_MAX") ? atoi(getenv("GGML_METAL_MOE_SP_MAX")) : 256;
    if (gate->src[2]->ne[1] > mx && wd->type != GGML_TYPE_Q6_K) {
        return false;
    }

    // the sorted GLU rows may go in the GLU node's own output (ggml_metal_op_moe_sp_rows_in_glu): f32, gate's shape
    if (glu->type != GGML_TYPE_F32 || !ggml_is_contiguous(glu) || !ggml_are_same_shape(glu, gate)) {
        return false;
    }

    return wu->type == wg->type && ggml_metal_tensor_is_r32(wu) && ggml_are_same_shape(wg, wu) && wg->nb[1] == wu->nb[1] &&
        wg->nb[2] == wu->nb[2] && up->src[1] == gate->src[1] && up->src[2] == gate->src[2] &&
        ggml_metal_moe_sp_type(wd->type) && ggml_metal_tensor_is_r32(wd) && wd->ne[0] == nf && nf % 256 == 0 &&
        wd->ne[1] % 64 == 0 && wd->ne[2] == wg->ne[2] &&
        down->type == GGML_TYPE_F32 && down->ne[0] == wd->ne[1] && down->ne[1] == gate->src[2]->ne[0] && ggml_is_contiguous(down);
}

// the half GLU rows by sorted entry (one padding entry an expert, 16 rows of slack): nf*(ne20*ne21 + ne02 + 16) halves
static size_t ggml_metal_op_moe_sp_rows_size_n(const struct ggml_tensor * gate, int64_t ne21) {
    const int64_t nf   = gate->src[0]->ne[1];
    const int64_t ne02 = gate->src[0]->ne[2];
    const int64_t ne20 = gate->src[2]->ne[0];

    return sizeof(uint16_t)*nf*(ne20*ne21 + ne02 + 16);
}

// the half rows of ne21 tokens fit in the GLU node's f32 output
static bool ggml_metal_op_moe_sp_rows_fit_n(const struct ggml_tensor * gate, int64_t ne21) {
    return ggml_metal_op_moe_sp_rows_size_n(gate, ne21) <= sizeof(float)*gate->src[0]->ne[1]*gate->src[2]->ne[0]*ne21;
}

bool ggml_metal_op_moe_sp_rows_in_glu(const struct ggml_tensor * gate) {
    // kernel_moe_sp never writes the GLU node's f32 output (nf x ne20 x ne21): the half rows go there when they fit, that
    // is from ne20*ne21 >= ne02 + 16 pairs (Qwen4-35B-A3B, 9 of 257 experts: from 31 tokens)
    return ggml_metal_op_moe_sp_rows_fit_n(gate, gate->src[2]->ne[1]);
}

int64_t ggml_metal_op_mmid_map_gpu_min(void) {
    static const int64_t mn = getenv("GGML_METAL_MMID_MAP_GPU_MIN") ? atoi(getenv("GGML_METAL_MMID_MAP_GPU_MIN")) : 256;
    return mn;
}

// kernel_moe_sp_ch (the two passes of kernel_moe_sp in one dispatch): steps of up to GGML_METAL_MOE_SP_CHAIN_MAX
// tokens (64) and below the whole-GPU map's minimum (its grid is written by the one-threadgroup map), and at most
// GGML_METAL_MOE_SP_CH_MAX_DN (64) down column tiles of 64 rows
static int64_t ggml_metal_moe_sp_chain_max(void) {
    static const int64_t mx = getenv("GGML_METAL_MOE_SP_CHAIN_MAX") ? atoi(getenv("GGML_METAL_MOE_SP_CHAIN_MAX")) : 64;
    return mx;
}

bool ggml_metal_op_moe_sp_chain_ok(const struct ggml_tensor * gate, const struct ggml_tensor * down) {
    const int64_t ne21 = gate->src[2]->ne[1];
    return ne21 <= ggml_metal_moe_sp_chain_max() && ne21 < ggml_metal_op_mmid_map_gpu_min() &&
        down->src[0]->ne[1] <= 64*GGML_METAL_MOE_SP_CH_MAX_DN;
}

size_t ggml_metal_op_moe_sp_extra(const struct ggml_tensor * gate) {
    if (!ggml_metal_op_moe_sp_gate_ok(gate)) {
        return 0;
    }

    const int64_t ne00 = gate->src[0]->ne[0];
    const int64_t ne02 = gate->src[0]->ne[2];
    const int64_t ne20 = gate->src[2]->ne[0];
    const int64_t ne21 = gate->src[2]->ne[1];

    // the extra must not shrink as the token count grows: the scheduler reserves the compute buffers with the largest
    // ubatch, and a smaller one must fit in that plan (GGML_SCHED_NO_REALLOC aborts otherwise). where the rows fit in the
    // GLU output, keep the extra of the largest token count whose rows did not (Qwen4-35B-A3B UD-Q4_K_M, 8 of 257
    // experts: 34 tokens, 0.53 MiB; without it a 26-token ubatch outgrew a 48-token reserve)
    int64_t ne21r = ne21;
    if (ggml_metal_op_moe_sp_rows_fit_n(gate, ne21r)) {
        ne21r = (ne02 + 16 + ne20 - 1)/ne20 - 1; // the first count that fits, less one
    }
    const size_t rows = ne21r >= 1 ? ggml_metal_op_moe_sp_rows_size_n(gate, ne21r) : 0;

    // then kernel_moe_sp_ch's counters: 1 + hidden/64 words a tile, at most a tile a sorted entry, sized for the largest
    // chained step up to this one so that they do not shrink either
    const int64_t ne21c = std::min<int64_t>(ne21, std::min<int64_t>(ggml_metal_moe_sp_chain_max(), ggml_metal_op_mmid_map_gpu_min() - 1));
    const size_t  cnt   = sizeof(uint32_t)*(ne20*ne21c + ne02)*(1 + ne00/64);

    // after the half input rows, 16-byte aligned
    return 32 + rows + cnt;
}

bool ggml_metal_op_mul_mat_id_use_srt(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * ids  = op->src[2];

    const int64_t ne21 = ids->ne[1]; // n_tokens

    const bool type_ok = src0->type == GGML_TYPE_IQ4_NL || src0->type == GGML_TYPE_Q8_0 ||
        ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
          src0->type == GGML_TYPE_IQ4_XS) && src0->ne[0] % 256 == 0);

    // M5 Ultra, Qwen4-35B-A3B UD-Q4_K_M (down: 512 inputs, q5_K/q6_K): an 8-token step 17.87 -> 16.95 ms, 6 tokens
    // 15.96 -> 15.70; from 4 tokens 4-token steps lose 2%. q8_0 (ggml-org Q8_0) with 8 simdgroups for its 2048-input
    // experts (see GGML_METAL_MM_ID_GRP_NSG_LONG_K): 14 tokens 22.3 -> 21.7 ms, 16 tokens 24.2 -> 23.5, ties at 12; from
    // 8 tokens it loses 4.6% at 8 and 1.5% at 10
    // GGML_METAL_MMID_SRT_MAX: the most tokens of the sorted path (8192; with 1024, an M3 Ultra's llama-bench pp2048 at ub 2048
    // drops from 2240 to 2217 t/s on Qwen4-35B-A3B Q8_0)
    static const int64_t srt_max = getenv("GGML_METAL_MMID_SRT_MAX") ? atoi(getenv("GGML_METAL_MMID_SRT_MAX")) : GGML_METAL_MMID_SRT_MAX;

    // GGML_METAL_MMID_SRT_MIN_KQ / _KQ_SHORT: the k-quant minimums (long and short rows)
    static const int64_t min_kq  = getenv("GGML_METAL_MMID_SRT_MIN_KQ")       ? atoi(getenv("GGML_METAL_MMID_SRT_MIN_KQ"))       : GGML_METAL_MMID_SRT_MIN;
    static const int64_t min_kqs = getenv("GGML_METAL_MMID_SRT_MIN_KQ_SHORT") ? atoi(getenv("GGML_METAL_MMID_SRT_MIN_KQ_SHORT")) : GGML_METAL_MMID_SRT_MIN_SHORT;

    const int64_t min_tokens =
        src0->type == GGML_TYPE_Q8_0 ? GGML_METAL_MMID_SRT_MIN_Q8_0 :
        src0->ne[0] <= GGML_METAL_MMID_SRT_SHORT_K ? min_kqs : min_kq;

    // k-quant tiles have no mul_mm_id kernel (it decodes Q8_0 tiles only): no upper bound for them
    const bool max_ok = ne21 <= srt_max || (ggml_metal_tensor_is_r32(src0) && src0->type != GGML_TYPE_Q8_0);

    return ggml_metal_has_tensor_mmid() && type_ok && ggml_metal_mmid_map0_ok(ids->ne[0]) &&
        src0->ne[0] % 32 == 0 && src0->ne[0] >= 64 && src0->nb[0] == ggml_type_size(src0->type) && src0->nb[1] % 2 == 0 && src0->nb[2] % 2 == 0 &&
        src0->ne[2] <= 1024 && ne21 >= min_tokens && max_ok &&
        ids->nb[0] == sizeof(int32_t) &&
        src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 &&
        op->ne[0] % 4 == 0 && op->nb[1] == op->ne[0]*sizeof(float) && op->nb[2] == op->ne[1]*op->nb[1];
}

// MUL_MAT_ID on the matrix units grouped by expert (kernel_mul_mm_id_grp), on devices with has_tensor_mmid: iq4_nl, the
// K-quants and iq4_xs, at most 256 (token, slot) pairs, fewer tokens than mul_mm_id takes
bool ggml_metal_op_mul_mat_id_use_grp(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * ids  = op->src[2];

    const int64_t ne20 = ids->ne[0]; // n_expert_used
    const int64_t ne21 = ids->ne[1]; // n_tokens

    // an expert costs the same for 1 to 16 pairs, so this pays once the tokens share experts, from the same sharing as the
    // grouped few-row MMA kernels (ggml_metal_op_mul_mat_id_use_mma): on an M5 Ultra with Inkling 2 Mini (128 experts, 8
    // used) from 6 tokens
    const bool shared = 8*ne20*ne21 >= 3*src0->ne[2];

    // iq4_nl, and the K-quants and iq4_xs (K steps of 32 inside 256-value super-blocks); q8_0 loads twice the quant bytes
    // per value of a lane, which on an M5 Ultra made its experts slower than on the few-row MMA kernels
    const bool type_ok = src0->type == GGML_TYPE_IQ4_NL ||
        ((src0->type == GGML_TYPE_Q4_K || src0->type == GGML_TYPE_Q5_K || src0->type == GGML_TYPE_Q6_K ||
          src0->type == GGML_TYPE_IQ4_XS) && src0->ne[0] % 256 == 0);

    return ggml_metal_has_tensor_mmid() && type_ok &&
        src0->ne[0] % 32 == 0 && src0->nb[0] == ggml_type_size(src0->type) && src0->nb[1] % 2 == 0 && src0->nb[2] % 2 == 0 &&
        ne21 >= 2 && shared && ne20*ne21 <= GGML_METAL_MMA_ID_PAIRS_MAX && !ggml_metal_op_mul_mat_id_use_mm(op, true) &&
        ids->nb[0] == sizeof(int32_t) &&
        src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 &&
        op->ne[0] % 4 == 0 && op->nb[1] == op->ne[0]*sizeof(float) && op->nb[2] == op->ne[1]*op->nb[1];
}

// q8_0 experts of short rows on kernel_mul_mv_q8_0_f32_rows_impl (a simdgroup per row group over all of K) instead of the
// K split over the simdgroups: on an M5 Ultra the 512-input down projections of Qwen4-35B-A3B ran at half the bandwidth
// of the 2048-input gate and up ones (4 tokens: 470 -> 710 GB/s, 1024 inputs 760 -> 880); from 1536 inputs it loses at 1
// and 2 tokens
bool ggml_metal_mul_mv_id_q8_0_rows(const struct ggml_tensor * op) {
    return op->src[0]->type == GGML_TYPE_Q8_0 && op->src[0]->ne[0] >= 128 && op->src[0]->ne[0] <= GGML_METAL_Q8_0_ROWS_MAX_K;
}

// k-quant experts of rows of 2 super-blocks (the 512-input down projections of Qwen4-35B-A3B): the mat-vec kernels
// split a row's super-blocks over 4 lane groups, so half of them idle; with 2 row groups a simdgroup each group of lanes
// takes its own rows (kernel_mul_mv_*_rg_impl). 1 = the plain kernel
int ggml_metal_mul_mv_id_kq_rg(const struct ggml_tensor * op) {
    static const bool rg_off = getenv("GGML_METAL_KQ_RG_OFF") != nullptr;
    if (rg_off) {
        return 1;
    }
    switch (op->src[0]->type) {
        case GGML_TYPE_Q5_K:
            return op->src[0]->ne[0] == 512 ? 2 : 1; // 2 super-blocks of 256
        default:
            return 1;
    }
}

bool ggml_metal_op_mul_mat_id_use_mma(const struct ggml_tensor * op) {
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];
    const ggml_tensor * ids  = op->src[2];

    const int64_t ne20 = ids->ne[0]; // n_expert_used
    const int64_t ne21 = ids->ne[1]; // n_tokens

    const int64_t step = ggml_metal_mul_mv_mma_k_step(src0->type, ggml_metal_mul_mv_mma_id_rt(op));

    // an expert costs the same whether one or eight tokens selected it, so this pays once the tokens share experts. on an
    // M3 Ultra with Inkling 2 Mini (128 experts, 8 used) it does from 6 tokens (48 pairs), where the 64 pairs of an
    // 8-token batch select ~30 experts; models with more experts per selected one need more tokens for the same sharing
    const bool shared = 8*ne20*ne21 >= 3*src0->ne[2];

    // q8_0 experts of fewer tokens are faster on the mat-vec kernels (kernel_mul_mv_q8_0_f32_rows_impl, the fused gate/up):
    // on an M5 Ultra with Qwen4-35B-A3B (256 experts, 8 used) a 12-token step 22.07 -> 21.56 ms, 14 tokens 23.05 -> 22.84
    if (src0->type == GGML_TYPE_Q8_0 && ne21 < GGML_METAL_MMA_ID_Q8_0_MIN) {
        return false;
    }

    return step > 0 && src0->ne[0] % step == 0 && src0->nb[0] == ggml_type_size(src0->type) &&
        ne21 >= 2 && shared && ne20*ne21 <= GGML_METAL_MMA_ID_PAIRS_MAX &&
        ids->nb[0] == sizeof(int32_t) &&
        src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 &&
        op->nb[1] == op->ne[0]*sizeof(float) && op->nb[2] == op->ne[1]*op->nb[1];
}

bool ggml_metal_op_mul_mat_may_use_mma(const struct ggml_tensor * op) {
    return ggml_metal_mul_mv_mma_type_supported(op->src[0]->type) && op->src[1]->type == GGML_TYPE_F32;
}

bool ggml_metal_mul_mat_mv_may_add(const struct ggml_tensor * op) {
    const ggml_type type = op->src[0]->type;

    return (type == GGML_TYPE_PQ2_0 || type == GGML_TYPE_Q4_0 || type == GGML_TYPE_MXFP4) && op->src[1]->type == GGML_TYPE_F32 &&
        ggml_get_op_params_i32(op, 1) != GGML_HINT_SRC0_IS_HADAMARD;
}

bool ggml_metal_mul_mat_mv_use_add(const struct ggml_tensor * op) {
    return ggml_metal_mul_mat_mv_may_add(op) && op->src[1]->ne[1] == 1;
}

// represents a memory range (i.e. an interval from a starting address p0 to an ending address p1 in a given buffer pb)
// the type indicates whether it is a source range (i.e. ops read data from it) or a destination range (i.e. ops write data to it)
struct ggml_mem_range {
    uint64_t pb; // buffer id

    uint64_t p0; // begin
    uint64_t p1; // end

    ggml_mem_range_type pt;
};

// the ranges are chained by buffer id in an open-addressing table, so a check visits only the ranges of its own buffer
// (two ranges in different buffers never intersect), and a source range none of whose buffer's ranges is a destination
// passes at once. A linear scan over all the ranges cost ~5 ms of host time each time a prefill graph of a new size was
// reordered (ggml_graph_optimize, Qwen4-35B-A3B on an M5 Ultra), and it also runs for the barriers of every graph
struct ggml_mem_ranges {
    std::vector<ggml_mem_range> ranges;
    std::vector<int32_t>        next; // the previous range of the same buffer, -1 for none

    // the table: slots live in the current generation only, so a reset clears it in O(1)
    std::vector<uint64_t> tkey;
    std::vector<int32_t>  thead;  // the last range of the buffer
    std::vector<int32_t>  tn_dst; // its destination ranges
    std::vector<uint32_t> tgen;
    uint32_t              gen = 1;

    int debug = 0;
};

// initial slots of the table: a power of two (the slot index is masked), twice the 256 ranges reserved below so a
// typical node set fits at half load; the table doubles when it gets more than half full
static constexpr size_t GGML_MEM_RANGES_SLOTS_INIT = 512;

static size_t ggml_mem_ranges_slot(const ggml_mem_ranges * mrs, uint64_t pb) {
    const size_t mask = mrs->tkey.size() - 1;
    // Fibonacci hashing: 2^64 / golden ratio, so nearby buffer pointers spread over the slots
    uint64_t x = pb * 0x9E3779B97F4A7C15ull;
    size_t   h = (size_t) (x ^ (x >> 32)) & mask;
    while (mrs->tgen[h] == mrs->gen && mrs->tkey[h] != pb) {
        h = (h + 1) & mask;
    }
    return h;
}

static void ggml_mem_ranges_table_insert(ggml_mem_ranges * mrs, int32_t i) {
    const ggml_mem_range & mr = mrs->ranges[i];
    const size_t h = ggml_mem_ranges_slot(mrs, mr.pb);
    if (mrs->tgen[h] != mrs->gen) {
        mrs->tgen  [h] = mrs->gen;
        mrs->tkey  [h] = mr.pb;
        mrs->thead [h] = -1;
        mrs->tn_dst[h] = 0;
    }
    mrs->next[i]   = mrs->thead[h];
    mrs->thead[h]  = i;
    mrs->tn_dst[h] += mr.pt == MEM_RANGE_TYPE_DST;
}

static void ggml_mem_ranges_table_resize(ggml_mem_ranges * mrs, size_t n_slots) {
    mrs->tkey  .assign(n_slots, 0);
    mrs->thead .assign(n_slots, -1);
    mrs->tn_dst.assign(n_slots, 0);
    mrs->tgen  .assign(n_slots, 0);
    mrs->gen = 1;
    for (int32_t i = 0; i < (int32_t) mrs->ranges.size(); ++i) {
        ggml_mem_ranges_table_insert(mrs, i);
    }
}

ggml_mem_ranges_t ggml_mem_ranges_init(int debug) {
    auto * res = new ggml_mem_ranges;

    res->ranges.reserve(256);
    res->next.reserve(256);
    res->debug = debug;

    ggml_mem_ranges_table_resize(res, GGML_MEM_RANGES_SLOTS_INIT);

    return res;
}

void ggml_mem_ranges_free(ggml_mem_ranges_t mrs) {
    delete mrs;
}

void ggml_mem_ranges_reset(ggml_mem_ranges_t mrs) {
    mrs->ranges.clear();
    mrs->next.clear();
    if (++mrs->gen == 0) {
        ggml_mem_ranges_table_resize(mrs, mrs->tkey.size());
    }
}

static bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    mrs->ranges.push_back(mr);
    mrs->next.push_back(-1);

    // at most half full (one slot per buffer at most, so the ranges bound the buffers)
    if (2*mrs->ranges.size() > mrs->tkey.size()) {
        ggml_mem_ranges_table_resize(mrs, 2*mrs->tkey.size());
    } else {
        ggml_mem_ranges_table_insert(mrs, (int32_t) mrs->ranges.size() - 1);
    }

    return true;
}

static ggml_mem_range ggml_mem_range_from_tensor(const ggml_tensor * tensor, ggml_mem_range_type pt) {
    // always use the base tensor
    tensor = tensor->view_src ? tensor->view_src : tensor;

    GGML_ASSERT(!tensor->view_src);

    ggml_mem_range mr;

    if (tensor->buffer) {
        // when the tensor is allocated, use the actual memory address range in the buffer
        //
        // take the actual allocated size with ggml_backend_buft_get_alloc_size()
        // this can be larger than the tensor size if the buffer type allocates extra memory
        // ref: https://github.com/ggml-org/llama.cpp/pull/15966
        mr = {
            /*.pb =*/ (uint64_t) tensor->buffer,
            /*.p0 =*/ (uint64_t) tensor->data,
            /*.p1 =*/ (uint64_t) tensor->data + ggml_backend_buft_get_alloc_size(tensor->buffer->buft, tensor),
            /*.pt =*/ pt,
        };
    } else {
        // otherwise, the pointer address is used as an unique id of the memory ranges
        //   that the tensor will be using when it is allocated
        mr = {
            /*.pb =*/ (uint64_t) tensor,
            /*.p0 =*/ 0,    //
            /*.p1 =*/ 1024, // [0, 1024) is a dummy range, not used
            /*.pt =*/ pt,
        };
    };

    return mr;
}

static ggml_mem_range ggml_mem_range_from_tensor_src(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_SRC);
}

static ggml_mem_range ggml_mem_range_from_tensor_dst(const ggml_tensor * tensor) {
    return ggml_mem_range_from_tensor(tensor, MEM_RANGE_TYPE_DST);
}

static bool ggml_mem_ranges_add_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add src range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

static bool ggml_mem_ranges_add_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    if (mrs->debug > 2) {
        GGML_LOG_DEBUG("%s: add dst range buf=%lld, [%lld, %lld)\n", __func__, mr.pb, mr.p0, mr.p1);
    }

    return ggml_mem_ranges_add(mrs, mr);
}

bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            ggml_mem_ranges_add_src(mrs, tensor->src[i]);
        }
    }

    return ggml_mem_ranges_add_dst(mrs, tensor);
}

static bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, ggml_mem_range mr) {
    // two memory ranges cannot intersect if they are in different buffers
    const size_t h = ggml_mem_ranges_slot(mrs, mr.pb);
    if (mrs->tgen[h] != mrs->gen) {
        return true;
    }

    // intersecting source ranges are allowed
    if (mr.pt == MEM_RANGE_TYPE_SRC && mrs->tn_dst[h] == 0) {
        return true;
    }

    for (int32_t i = mrs->thead[h]; i >= 0; i = mrs->next[i]) {
        const auto & cmp = mrs->ranges[i];

        // intersecting source ranges are allowed
        if (mr.pt == MEM_RANGE_TYPE_SRC && cmp.pt == MEM_RANGE_TYPE_SRC) {
            continue;
        }

        // the ranges are half-open: ranges that only touch do not intersect
        if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {
            if (mrs->debug > 2) {
                GGML_LOG_DEBUG("%s: the %s range buf=%lld, [%lld, %lld) overlaps with a previous %s range buf=%lld, [%lld, %lld)\n",
                        __func__,
                        mr.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        mr.pb, mr.p0, mr.p1,
                        cmp.pt == MEM_RANGE_TYPE_SRC ? "src" : "dst",
                        cmp.pb, cmp.p0, cmp.p1);
            }

            return false;
        }
    }

    return true;
}

static bool ggml_mem_ranges_check_src(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_src(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

static bool ggml_mem_ranges_check_dst(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    GGML_ASSERT(tensor);

    ggml_mem_range mr = ggml_mem_range_from_tensor_dst(tensor);

    const bool res = ggml_mem_ranges_check(mrs, mr);

    return res;
}

bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, const ggml_tensor * tensor) {
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (tensor->src[i]) {
            if (!ggml_mem_ranges_check_src(mrs, tensor->src[i])) {
                return false;
            }
        }
    }

    return ggml_mem_ranges_check_dst(mrs, tensor);
}

struct node_info {
    ggml_tensor * node;

    // position of node in the graph before the reorder; the fused tensors follow it
    int idx;

    std::vector<ggml_tensor *> fused;

    ggml_op op() const {
        return node->op;
    }

    const ggml_tensor * dst() const {
        return fused.empty() ? node : fused.back();
    }

    bool is_empty() const {
        return ggml_op_is_empty(node->op);
    }

    void add_fused(ggml_tensor * t) {
        fused.push_back(t);
    }

    bool is_output(const ggml_tensor * t) const {
        if (t == node) {
            return true;
        }
        for (const auto * f : fused) {
            if (t == f) {
                return true;
            }
        }
        return false;
    }
};

static int ggml_metal_graph_optimize_next_pending(const std::vector<node_info> & nodes, const std::vector<bool> & used, int i) {
    for (int j = i + 1; j < (int) nodes.size(); j++) {
        if (!used[j] && !nodes[j].is_empty()) {
            return j;
        }
    }
    return -1;
}

// appends the graph positions of the unit's non-empty nodes (a packed unit spans consecutive positions)
static int ggml_metal_graph_optimize_append_unit_idxs(const ggml_cgraph * gf, const node_info & unit, int * idxs, int n_idxs) {
    for (int k = 0; k <= (int) unit.fused.size() && n_idxs < GGML_METAL_FUSION_MAX; k++) {
        const int raw = unit.idx + k;
        if (!ggml_op_is_empty(gf->nodes[raw]->op)) {
            idxs[n_idxs++] = raw;
        }
    }
    return n_idxs;
}

// true if nodes[i] is a single node that fuses with the next pending unit: hoisting it would split the pair,
// because the partner reads it and so cannot join the same concurrent set
static bool ggml_metal_graph_optimize_has_pending_partner(
        const ggml_cgraph * gf, const std::vector<node_info> & nodes, const std::vector<bool> & used, int i) {
    if (!nodes[i].fused.empty() || nodes[i].is_empty()) {
        return false;
    }

    const int next = ggml_metal_graph_optimize_next_pending(nodes, used, i);
    if (next < 0) {
        return false;
    }

    int idxs[GGML_METAL_FUSION_MAX];
    idxs[0] = nodes[i].idx;
    const int n_idxs = ggml_metal_graph_optimize_append_unit_idxs(gf, nodes[next], idxs, 1);

    int len = 1;
    return ggml_metal_fusion_next(gf, idxs, n_idxs, 0, GGML_METAL_FUSION_STRUCTURAL, &len) != nullptr;
}

static std::vector<int> ggml_metal_graph_optimize_reorder(const ggml_cgraph * gf, const std::vector<node_info> & nodes) {
    const int n = nodes.size();

    // the memory ranges of each node, computed once (a node is checked against up to N_FORWARD windows): its external
    // sources (sources produced by the fused group are internal), then its destinations (all fused tensors are
    // produced by the fused kernel). Ranges of node i: [r_off[i], r_off[i] + r_nsrc[i]) sources, then up to r_off[i + 1]
    std::vector<ggml_mem_range> r_all;
    std::vector<int32_t>        r_off(n + 1, 0);
    std::vector<int32_t>        r_nsrc(n, 0);
    // a capacity hint only: a typical node has 2-3 sources and 1 destination, a fused group a few more
    constexpr int n_ranges_per_node_est = 6;
    r_all.reserve(n_ranges_per_node_est*n);
    for (int i = 0; i < n; i++) {
        const node_info & node = nodes[i];
        r_off[i] = (int32_t) r_all.size();
        for (int s = 0; s < GGML_MAX_SRC; s++) {
            const ggml_tensor * src = node.node->src[s];
            if (src && !node.is_output(src)) {
                r_all.push_back(ggml_mem_range_from_tensor_src(src));
            }
        }
        for (const auto * fused : node.fused) {
            for (int s = 0; s < GGML_MAX_SRC; s++) {
                const ggml_tensor * src = fused->src[s];
                if (src && !node.is_output(src)) {
                    r_all.push_back(ggml_mem_range_from_tensor_src(src));
                }
            }
        }
        r_nsrc[i] = (int32_t) r_all.size() - r_off[i];
        r_all.push_back(ggml_mem_range_from_tensor_dst(node.node));
        for (const auto * fused : node.fused) {
            r_all.push_back(ggml_mem_range_from_tensor_dst(fused));
        }
    }
    r_off[n] = (int32_t) r_all.size();

    // helper to add node src and dst ranges
    const auto & h_add = [&](ggml_mem_ranges_t mrs, int i) {
        for (int32_t r = r_off[i]; r < r_off[i + 1]; r++) {
            ggml_mem_ranges_add(mrs, r_all[r]);
        }
        return true;
    };

    // helper to check if a node can run concurrently with the existing set of nodes
    const auto & h_check = [&](ggml_mem_ranges_t mrs, int i) {
        for (int32_t r = r_off[i]; r < r_off[i + 1]; r++) {
            if (!ggml_mem_ranges_check(mrs, r_all[r])) {
                return false;
            }
        }
        return true;
    };

    // perform reorders only across these types of ops
    // can be expanded when needed
    const auto & h_safe = [](ggml_op op) {
        switch (op) {
            case GGML_OP_MUL_MAT:
            case GGML_OP_MUL_MAT_ID:
            case GGML_OP_ROPE:
            case GGML_OP_NORM:
            case GGML_OP_RMS_NORM:
            case GGML_OP_GROUP_NORM:
            case GGML_OP_L2_NORM:
            case GGML_OP_SUM_ROWS:
            case GGML_OP_SSM_CONV:
            case GGML_OP_SSM_SCAN:
            case GGML_OP_CLAMP:
            case GGML_OP_TRI:
            case GGML_OP_DIAG:
            case GGML_OP_MUL:
            case GGML_OP_ADD:
            case GGML_OP_SUB:
            case GGML_OP_DIV:
            case GGML_OP_GLU:
            case GGML_OP_SCALE:
            case GGML_OP_UNARY:
            case GGML_OP_GET_ROWS:
            case GGML_OP_SET_ROWS:
            case GGML_OP_SET:
            case GGML_OP_CPY:
            case GGML_OP_CONT:
            case GGML_OP_REPEAT:
            case GGML_OP_CONCAT:
            case GGML_OP_SOFT_MAX:
            case GGML_OP_PAD:
                return true;
            default:
                return ggml_op_is_empty(op);
        }
    };

    std::vector<int> res;
    res.reserve(n);

    std::vector<bool> used(n, false);

    // the memory ranges for the set of currently concurrent nodes
    ggml_mem_ranges_t mrs0 = ggml_mem_ranges_init(0);

    // the memory ranges for the set of nodes that haven't been processed yet, when looking forward for a node to reorder
    ggml_mem_ranges_t mrs1 = ggml_mem_ranges_init(0);

    for (int i0 = 0; i0 < n; i0++) {
        if (used[i0]) {
            continue;
        }

        const auto & node0 = nodes[i0];

        // the node is not concurrent with the existing concurrent set, so we have to "put a barrier" (i.e reset mrs0)
        // but before we do that, look forward for some other nodes that can be added to the concurrent set mrs0
        //
        // note: we can always add empty nodes to the concurrent set as they don't read nor write anything
        if (!node0.is_empty() && !h_check(mrs0, i0)) {
            // this will hold the set of memory ranges from the nodes that haven't been processed yet
            // if a node is not concurrent with this set, we cannot reorder it
            ggml_mem_ranges_reset(mrs1);

            // initialize it with the current node
            h_add(mrs1, i0);

            // that many nodes forward to search for a concurrent node
            constexpr int N_FORWARD = 64;

            for (int i1 = i0 + 1; i1 < i0 + N_FORWARD && i1 < n; i1++) {
                if (used[i1]) {
                    continue;
                }

                const auto & node1 = nodes[i1];

                // disallow reordering of certain ops
                if (!h_safe(node1.op())) {
                    break;
                }

                const bool is_empty = node1.is_empty();

                // to reorder a node and add it to the concurrent set, it has to be:
                //   + empty or concurrent with all nodes in the existing concurrent set (mrs0)
                //   + concurrent with all nodes prior to it that haven't been processed yet (mrs1)
                //   + not the head of a fusion with the next pending unit
                if ((is_empty || h_check(mrs0, i1)) && h_check(mrs1, i1) &&
                        !ggml_metal_graph_optimize_has_pending_partner(gf, nodes, used, i1)) {
                    // add the node to the existing concurrent set (i.e. reorder it for early execution)
                    h_add(mrs0, i1);
                    res.push_back(i1);

                    // mark as used, so we skip re-processing it later
                    used[i1] = true;
                } else {
                    // expand the set of nodes that haven't been processed yet
                    h_add(mrs1, i1);
                }
            }

            // finalize the concurrent set and begin a new one
            ggml_mem_ranges_reset(mrs0);
        }

        // expand the concurrent set with the current node
        {
            h_add(mrs0, i0);
            res.push_back(i0);
        }
    }

    ggml_mem_ranges_free(mrs0);
    ggml_mem_ranges_free(mrs1);

    return res;
}

void ggml_graph_optimize(ggml_cgraph * gf) {
    const int n = gf->n_nodes;

    std::vector<node_info> nodes;
    nodes.reserve(gf->n_nodes);

    // fuse nodes:
    // we don't want to make reorders that break fusing, so we first pack all fusable tensors
    //   and perform the reorder over the fused nodes. after the reorder is done, we unfuse
    //
    // the fusable sequences are declared in the fusion table (ggml-metal-fuse.cpp), so the
    // packing here is driven by the same patterns that the op encoders will later use
    for (int i = 0; i < n; i++) {
        node_info node = {
            /*.node  =*/ gf->nodes[i],
            /*.idx   =*/ i,
            /*.fused =*/ {},
        };

        const int f = ggml_metal_fusion_max(gf, i);

        // add the fused tensors into the node info so we can unfuse them later
        for (int k = 1; k < f; k++) {
            ++i;

            // the .dst() becomes the last fused tensor
            node.add_fused(gf->nodes[i]);
        }

        nodes.push_back(std::move(node));
    }

#if 1
    // reorder to improve concurrency
    const auto order = ggml_metal_graph_optimize_reorder(gf, nodes);
#else
    std::vector<int> order(nodes.size());
    for (size_t i = 0; i < nodes.size(); i++) {
        order[i] = i;
    }
#endif

    // unfuse
    {
        int j = 0;
        for (const auto i : order) {
            const auto & node = nodes[i];

            gf->nodes[j++] = node.node;

            for (auto * fused : node.fused) {
                gf->nodes[j++] = fused;
            }
        }
    }
}
