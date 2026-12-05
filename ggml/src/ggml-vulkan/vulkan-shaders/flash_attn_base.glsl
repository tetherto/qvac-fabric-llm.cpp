
layout(local_size_x_id = 0, local_size_y = 1, local_size_z = 1) in;

layout (constant_id =  0) const uint32_t WorkGroupSize = 128;
layout (constant_id =  1) const uint32_t Br = 1;
layout (constant_id =  2) const uint32_t Bc = 32;
layout (constant_id =  3) const uint32_t HSK = 32;
layout (constant_id =  4) const uint32_t HSV = 32;
layout (constant_id =  5) const uint32_t Clamp = 0;
layout (constant_id =  6) const uint32_t D_split = 16;
layout (constant_id =  7) const uint32_t row_split = 1;
layout (constant_id =  8) const uint32_t SubGroupSize = 32;
layout (constant_id =  9) const uint32_t SHMEM_STAGING = 0;
layout (constant_id = 10) const uint32_t Flags = 0;
layout (constant_id = 11) const uint32_t LIMIT_OCCUPANCY_SHMEM = 0;
#ifdef LLAMA_UPSTREAM_FA_MIXED_TYPES
// ggml_type enumerant for K/V
layout (constant_id = 12) const uint32_t FaTypeK = 0;
layout (constant_id = 13) const uint32_t FaTypeV = 0;
// sizeof(decode buffer): quants -> ggml block size; F32 -> 16 (decodeBufF32 vec4).
layout (constant_id = 14) const uint32_t FaBlockBytesK = 2;
layout (constant_id = 15) const uint32_t FaBlockBytesV = 2;
#endif
// Indexed bias: the table's bins (table->ne[0]), 0 = no bias
layout (constant_id = 16) const uint32_t BiasBins = 0;
const bool USE_MASK_OPT    = (Flags & 1) != 0;
const bool MASK_ENABLE     = (Flags & 2) != 0;
const bool LOGIT_SOFTCAP   = (Flags & 4) != 0;
const bool OLD_AMD_WINDOWS = (Flags & 8) != 0;
// Sparse: gather binding-7 indices instead of scanning [0,KV); p.split_kv = n_kv_max.
const bool USE_SPARSE      = (Flags & 16) != 0;
const bool Q_IN_REGS       = (Flags & 32) != 0;
// coopmat1: subgroups own Q rows, O in coopmat accumulators. K/V staged in LDS, or loaded from global memory with FLIP_DIRECT.
const bool FLIP            = (Flags & 64) != 0;
const bool FLIP_DIRECT     = (Flags & 128) != 0;
// V is supplied transposed per head ([HSV][v_stride] with KV contiguous, from dequant_f16_transpose_vt), so a
// coopmat1 P x V B-operand fragment is one contiguous 32-byte run per lane instead of 16 kv-strided halves.
// coopmat1 only, f16 V, aligned, no shmem staging (which stages V rows from the row-major layout).
const bool V_TRANSPOSED     = (Flags & 512) != 0;
// kv_rows: column c of slice iq3 reads K/V row data_sparse[iq3 * KV + c] (binding 7), negative rows are padding.
// The mask is indexed by the column like the dense mask. K/V are shared by all slices.
const bool USE_KV_ROWS      = (Flags & 16384) != 0;
// K/V rows are read through the index list of binding 7
const bool KV_GATHER        = USE_SPARSE || USE_KV_ROWS;
const bool USE_BIAS         = BiasBins != 0;
// the table is read minus binding 10's value of the same query and head (a SUB folded into the kernel)
const bool BIAS_SUB         = (Flags & 32768) != 0;

// Round up head sizes to a multiple of 16, for coopmat1/coopmat2 paths
const uint32_t HSK_pad = (HSK + 15) & ~15;
const uint32_t HSV_pad = (HSV + 15) & ~15;

const bool KV_bounds_check = Clamp != 0;

layout (push_constant) uniform parameter {
#ifdef FA_MERGED
    uint32_t tokens_per_wg;
#else
    uint32_t N;
#endif
    uint32_t KV;

    uint32_t ne1;
    uint32_t ne2;
    uint32_t ne3;

    uint32_t neq2;
    uint32_t neq3;
    uint32_t nek2;
    uint32_t nek3;
    uint32_t nev2;
    uint32_t nev3;
    uint32_t nem1;
    uint32_t nem2;
    uint32_t nem3;

    uint32_t nb01;
    uint32_t nb02;
    uint32_t nb03;
    uint32_t nb11;
    uint32_t nb12;
    uint32_t nb13;
    uint32_t nb21;
    uint32_t nb22;
    uint32_t nb23;

    float scale;
    float max_bias;
    float logit_softcap;

    uint32_t mask_n_head_log2;
    float m0;
    float m1;

    uint32_t gqa_ratio;
    uint32_t split_kv;
    uint32_t k_num;
} p;

#define SINK_ENABLE_BIT (1<<24)
#define N_LOG2_MASK 0xFFFF

layout (binding = 4) readonly buffer S {float data_s[];};

layout (binding = 5) writeonly buffer O {D_TYPE data_o[];};
layout (binding = 5) writeonly buffer OV4 {D_TYPEV4 data_ov4[];};

layout (binding = 6) readonly buffer MO {uint32_t data_mask_opt[];};

layout (binding = 7) readonly buffer SP {int32_t data_sparse[];};

// Use -FLT_MAX/2 rather than -inf to reduce the possibility of NaNs, e.g. when computing Mold-M.
#define NEG_FLT_MAX_OVER_2 uintBitsToFloat(0xFEFFFFFF)
// Lowest finite f16, mask value for inactive sparse KV slots
#define NEG_FLT16_MAX -65504.0

layout (binding = 8) readonly buffer BT {float data_bias_table[];};
layout (binding = 9) readonly buffer BI {int32_t data_bias_idx[];};
layout (binding = 10) readonly buffer BS {float data_bias_sub[];};

#define MASK_OPT_ALL_NEG_INF 1
// a mask value at or below this (f16 -inf, or the lowest finite f16 some mask writers use for it) hides the key
#define FA_MASK_DEAD (-65504.0)
#define MASK_OPT_ALL_ZERO 2

#define BINDING_IDX_K 0
#define BINDING_IDX_V 1
#ifdef LLAMA_UPSTREAM_FA_MIXED_TYPES

#include "fa_types.glsl"

// f32 output tile: BF16 has no bf16 accumulator, FA_O_F32 is the f32-accumulation coopmat1 variant
#if defined(BFLOAT16) || defined(FA_O_F32)
#define O_TYPE float
#define O_TYPEV4 vec4
#else
#define O_TYPE FLOAT_TYPE
#define O_TYPEV4 FLOAT_TYPEV4
#endif

// These can't be `const` globals because GLSL forbids function calls in global
// const initializers, even when the spec constants would let the driver fold
// them. Macros expand at the use site and fold after specialization.
#define BLOCK_SIZE_K fa_block_elems(FaTypeK)
#define BLOCK_SIZE_V fa_block_elems(FaTypeV)
// F16 reads f16 elements directly from the binding; everything else routes
// through dequantize4 / the MMQ helpers to unpack from the packed block layout.
#define USE_DECODE_K (FaTypeK != GGML_TYPE_F16)
#define USE_DECODE_V (FaTypeV != GGML_TYPE_F16)
// Vocabulary bridge: the FA shaders (shared with the TBQ compile-time path) use
// FA_BLOCK_BYTES_K/V; in the b9518 runtime model these are the spec constants.
#define FA_BLOCK_BYTES_K FaBlockBytesK
#define FA_BLOCK_BYTES_V FaBlockBytesV
#else
#include "turbo-quant/flash_attn_base.glsl"
#endif

#define CEIL_DIV(a, b) (((a) + (b) - 1) / (b))


#ifdef FA_MERGED
// Relative to the first token's base; a split partial strides over all splits of the token.
uint gqa_output_row(uint r, uint token_stride) {
    return p.tokens_per_wg == 1 ? r : (r / p.gqa_ratio) * token_stride + r % p.gqa_ratio;
}

#endif
// Store column zero. This is used to save per-row m and L values for split_k.
ACC_TYPE perElemOpStoreCol0(const in uint32_t r, const in uint32_t c, const in ACC_TYPE elem, const in uint32_t o_offset, const in uint32_t iq2, const in uint32_t N)
{
    if (r < N && c == 0) {
#ifdef FA_MERGED
        uint32_t offset = iq2 + gqa_output_row(r, 2 * p.ne1 * p.k_num);
#else
        uint32_t offset = iq2 + r;
#endif
        data_o[o_offset + offset] = D_TYPE(elem);
    }
    return elem;
}

// Load the slope matrix, indexed by Q's dimension 2.
ACC_TYPE perElemOpComputeSlope(const in uint32_t r, const in uint32_t c, const in ACC_TYPE elem, const in uint32_t iq2)
{
    const uint32_t h = iq2 + (r % p.gqa_ratio);

    uint32_t n_head_log2 = p.mask_n_head_log2 & N_LOG2_MASK;

    const ACC_TYPE base = ACC_TYPE(h < n_head_log2 ? p.m0 : p.m1);
    const int      exph = int(h < n_head_log2 ? h + 1 : 2*(h - n_head_log2) + 1);

    return ACC_TYPE(pow(base, ACC_TYPE(exph)));
}

// Load the sink value, indexed by Q's dimension 2.
ACC_TYPE perElemOpGetSink(const in uint32_t r, const in uint32_t c, const in ACC_TYPE elem, const in uint32_t iq2)
{
    const uint32_t h = iq2 + (r % p.gqa_ratio);

    return ACC_TYPE(data_s[h]);
}

uint32_t i, N, KV, split_k_index, Tr, start_j, end_j,
         gqa_iq1, iq2, iq3, rk2, rk3, rv2, rv3, ik2, ik3, iv2, iv3,
         q_stride, k_stride, v_stride, m_stride, sparse_base;

void init_indices()
{
#ifdef FA_MERGED
    N = p.ne2;
#else
    N = p.N;
#endif
    KV = p.KV;

    if (p.k_num > 1) {
        if (p.gqa_ratio > 1) {
            i = 0;
            // batch and split_k share gl_WorkGroupID.x
            gqa_iq1 = gl_WorkGroupID.x / p.k_num;
            split_k_index = gl_WorkGroupID.x % p.k_num;
        } else {
            gqa_iq1 = 0;
            split_k_index = gl_WorkGroupID.x % p.k_num;
            i = gl_WorkGroupID.x / p.k_num;
        }
    } else if (p.gqa_ratio > 1) {
        i = 0;
        gqa_iq1 = gl_WorkGroupID.x;
        split_k_index = 0;
    } else {
        i = gl_WorkGroupID.x;
        gqa_iq1 = 0;
        split_k_index = 0;
    }
#ifdef FA_MERGED
    if (p.gqa_ratio > 1) {
        gqa_iq1 *= p.tokens_per_wg;
        N = min(p.tokens_per_wg, p.ne2 - gqa_iq1) * p.gqa_ratio;
    }
#endif

    Tr = CEIL_DIV(N, Br);

    start_j = split_k_index * p.split_kv / Bc;
    end_j = CEIL_DIV(min(KV, (split_k_index + 1) * p.split_kv), Bc);

    // When not using grouped query attention, all rows share the same iq2, equal to gl_WorkGroupID.y.
    // When using grouped query attention, each workgroup does gqa_ratio consecutive values of iq2.
    iq2 = gl_WorkGroupID.y * p.gqa_ratio;
    iq3 = gl_WorkGroupID.z;

    // broadcast factors
    rk2 = p.neq2/p.nek2;
    rk3 = p.neq3/p.nek3;

    rv2 = p.neq2/p.nev2;
    rv3 = p.neq3/p.nev3;

    // k indices
    ik3 = iq3 / rk3;
    ik2 = iq2 / rk2;

    // v indices
    iv3 = iq3 / rv3;
    iv2 = iq2 / rv2;

    // nb?1 are already divided by the type size and are in units of elements.
    // When using grouped query attention, Q is indexed by iq2, so the stride
    // should be nb02 (which is in bytes).
    q_stride = p.gqa_ratio > 1 ? (p.nb02 / 4) : p.nb01;
    k_stride = p.nb11;
    v_stride = p.nb21;
#ifdef FA_MERGED
    // Legacy GQA broadcasts one mask; packed cm1 resolves its token stride per row.
#else
    // When using grouped query attention, all rows use the same mask (stride 0).
#endif
    // "p.gqa_ratio >> 16" is just a roundabout way of writing zero
    // that prevents the compiler from folding the "&" through the select
    // and breaking the alignment detection.
    m_stride = (p.gqa_ratio > 1) ? (p.gqa_ratio >> 16) : KV;

#ifdef FA_MERGED
    // First token's compact list; packed cm1 selects a list before each sparse pass.
#else
    // Sparse: the tile shares one mask row (gqa heads, or Br==1). split_k
    // partitions the n_kv_max blocks.
#endif
    if (USE_SPARSE) {
        uint32_t qrow = (p.gqa_ratio > 1) ? gqa_iq1 : (i * Br);
        sparse_base = (((iq3 % p.nem3) * p.nem2 + (iq2 % p.nem2)) * p.nem1 + qrow) * p.split_kv;

        uint32_t total_blocks = CEIL_DIV(p.split_kv, Bc);
        uint32_t per_blocks   = CEIL_DIV(total_blocks, p.k_num);
        start_j = min(split_k_index * per_blocks, total_blocks);
        end_j   = min((split_k_index + 1) * per_blocks, total_blocks);
    }

    if (USE_KV_ROWS) {
        sparse_base = iq3 * KV;
    }
}

// Resolve a linear KV slot to a real column; false for inactive (sparse padding/-1, kv_rows padding, or dense OOB).
bool fa_kv_index(uint lin, out uint kv_col) {
    if (USE_SPARSE) {
        if (lin >= p.split_kv) {
            kv_col = 0;
            return false;
        }
        int idx = data_sparse[sparse_base + lin];
        kv_col = idx >= 0 ? uint(idx) : 0;
        return idx >= 0;
    }
    if (USE_KV_ROWS) {
        if (KV_bounds_check && lin >= KV) {
            kv_col = 0;
            return false;
        }
        int idx = data_sparse[sparse_base + lin];
        kv_col = idx >= 0 ? uint(idx) : 0;
        return idx >= 0;
    }
    kv_col = lin;
    return !KV_bounds_check || lin < KV;
}

// kv_rows: KV block state set by fa_kv_rows_tile(), whether the rows of the block are consecutive in the cache from
// kv_tile_r0; such a block is read like the dense cache.
bool kv_tile_dense = false;
uint kv_tile_r0 = 0;

void fa_kv_rows_tile(uint j) {
    // binding 7 holds the lists [neq3][KV], then the first row of every KV block with consecutive rows or -1
    // [neq3][CEIL_DIV(KV, Bc)], written by flash_attn_kv_rows_blocks.comp
    const int r0 = data_sparse[p.neq3 * KV + iq3 * CEIL_DIV(KV, Bc) + j];
    kv_tile_dense = r0 >= 0;
    kv_tile_r0 = uint(max(r0, 0));
}

// Cache row of the first column of KV block j, for loads of whole consecutive blocks.
uint fa_kv_tile_row0(uint j) {
    return USE_KV_ROWS ? kv_tile_r0 : j * Bc;
}

// fa_kv_index for column c of KV block j, without the index load when the block's rows are consecutive.
bool fa_kv_index_tile(uint j, uint c, out uint kv_col) {
    if (USE_KV_ROWS && kv_tile_dense) {
        kv_col = kv_tile_r0 + c;
        return true;
    }
    return fa_kv_index(j * Bc + c, kv_col);
}

// Column c of KV block j: through the index lists when gather, otherwise from the first row of the block (the dense
// cache, or a kv_rows block with consecutive rows). gather is a constant in each compiled copy of the K/V loops.
bool fa_kv_index_block(const bool gather, uint j, uint c, out uint kv_col) {
    if (gather) {
        return fa_kv_index(j * Bc + c, kv_col);
    }
    kv_col = fa_kv_tile_row0(j) + c;
    return !KV_bounds_check || j * Bc + c < KV;
}

// Mask column of a linear KV slot: the gathered column for sparse, the slot itself otherwise (dense and kv_rows).
bool fa_mask_index(uint lin, out uint m_col) {
    if (USE_SPARSE) {
        return fa_kv_index(lin, m_col);
    }
    m_col = lin;
    return !KV_bounds_check || lin < KV;
}

// A bias index clamped into the table, as CUDA does: the contract excludes other values, but they must not read past it.
uint32_t fa_bias_bin(const int32_t idx) {
    return uint32_t(clamp(idx, 0, int32_t(BiasBins) - 1));
}

#ifdef FA_MERGED
// Indexed bias of a live (token, head) at mask column m_col.
#else
// Indexed bias of tile row r at mask column m_col, 0 for padding rows. With the GQA collapse the rows are Q heads.
#endif
float fa_bias(const uint32_t r, const uint32_t m_col) {
    const bool gqa = p.gqa_ratio > 1;
#ifdef FA_MERGED
    const uint32_t row = gqa ? gqa_iq1 + r / p.gqa_ratio : i * Br + r;
#else
    const uint32_t row = gqa ? gqa_iq1 : i * Br + r;
#endif
    if ((gqa ? r : row) >= N) {
        return 0.0;
    }
    const uint32_t query = iq3 * p.nem1 + row;
#ifdef FA_MERGED
    const uint32_t head  = gqa ? iq2 + r % p.gqa_ratio : iq2;
#else
    const uint32_t head  = gqa ? iq2 + r : iq2;
#endif
    const uint32_t bin   = fa_bias_bin(data_bias_idx[query * KV + m_col]);
    const float t = data_bias_table[(query * p.neq2 + head) * BiasBins + bin];
    if (!BIAS_SUB) {
        return t;
    }
    // the f32 subtraction of the SUB it replaces, kept apart from the caller's add
    precise float b = t - data_bias_sub[query * p.neq2 + head];
    return b;
}

const uint32_t F32_SIGN_BITS            = 0x80000000u;
const uint32_t F32_MAG_BITS             = 0x7FFFFFFFu;
const uint32_t F32_INF_BITS             = 0x7F800000u;
const uint32_t F32_MANTISSA_BITS        = 23u;
const uint32_t F32_MANTISSA_MASK        = 0x007FFFFFu;
const uint32_t F32_HIDDEN_BIT           = 0x00800000u;
const uint32_t F16_OVERFLOW_BITS        = 0x477FF000u;
const uint32_t F16_MIN_NORMAL_BITS      = 0x38800000u;
const uint32_t F16_DROPPED_BITS         = 13u;
const uint32_t F16_SUBNORMAL_SHIFT_BIAS = 126u;
const uint32_t F16_SUBNORMAL_MAX_SHIFT  = 24u;
const float    F16_SUBNORMAL_ULP        = 5.9604644775390625e-08;

uint32_t fa_round_shift_rte(const uint32_t v, const uint32_t shift) {
    return (v + (1u << (shift - 1u)) - 1u + ((v >> shift) & 1u)) >> shift;
}

// x rounded to the nearest f16 value, ties to even. Done on the bits because RADV folds an f32 -> f16 -> f32 round trip.
float fa_round_to_f16(const float x) {
    const uint32_t bits = floatBitsToUint(x);
    const uint32_t sign = bits & F32_SIGN_BITS;
    const uint32_t mag  = bits & F32_MAG_BITS;
    if (mag >= F32_INF_BITS) {
        return x;
    }
    if (mag >= F16_OVERFLOW_BITS) {
        return uintBitsToFloat(sign | F32_INF_BITS);
    }
    if (mag >= F16_MIN_NORMAL_BITS) {
        return uintBitsToFloat(sign | (fa_round_shift_rte(mag, F16_DROPPED_BITS) << F16_DROPPED_BITS));
    }
    const uint32_t shift = F16_SUBNORMAL_SHIFT_BIAS - (mag >> F32_MANTISSA_BITS);
    if (shift > F16_SUBNORMAL_MAX_SHIFT) {
        return uintBitsToFloat(sign);
    }
    const uint32_t k = fa_round_shift_rte((mag & F32_MANTISSA_MASK) | F32_HIDDEN_BIT, shift);
    return uintBitsToFloat(sign | floatBitsToUint(float(k) * F16_SUBNORMAL_ULP));
}

// Mask value m plus the indexed bias b, rounded to f16 as the fallback's F16 mask stores it.
float fa_add_bias_value(const float m, const float b) {
    precise float mb = m + b;
    return fa_round_to_f16(mb);
}

float fa_add_bias(const float m, const uint32_t r, const uint32_t m_col) {
    return fa_add_bias_value(m, fa_bias(r, m_col));
}

// Bias applied to softmax to stay in fp16 range.
// Based on ggml-cuda issue https://github.com/ggml-org/llama.cpp/issues/18606
const float FATTN_KQ_MAX_OFFSET = 3.0f*0.6931f;

// Store the output when doing grouped query attention.
#ifdef FA_MERGED
// The caller guards the tail; the base already includes the first token and split.
#else
// Rows index by Q's dimension 2, and the first N rows are valid.
#endif
void gqaStore(const in uint32_t r, const in uint32_t c, const in O_TYPEV4 elems, const in uint32_t o_offset, const in uint32_t iq2, const in uint32_t N)
{
#ifdef FA_MERGED
    uint32_t offset = (iq2 + gqa_output_row(r, p.ne1 * max(1u, p.k_num))) * HSV / 4 + c;
#else
    uint32_t offset = (iq2 + r) * HSV / 4 + c;
#endif
    data_ov4[o_offset + offset] = D_TYPEV4(elems);
}
