#ifndef GGML_METAL_IMPL
#define GGML_METAL_IMPL

// kernel parameters for mat-mat threadgroups
//
// TODO: become function constants

#define SZ_SIMDGROUP 16
#define N_MM_NK 2
#define N_MM_NK_TOTAL (SZ_SIMDGROUP * N_MM_NK)

#define N_MM_BLOCK_X 4
#define N_MM_BLOCK_Y 2
#define N_MM_SIMD_GROUP_X 2
#define N_MM_SIMD_GROUP_Y 2

#define N_ARGMAX_NPART_MAX 256
#define N_ARGMAX_CHUNK 4096

// kernel parameters for mat-vec threadgroups
//
// N_R0: number of src0 rows to process per simdgroup
// N_SG: number of simdgroups per threadgroup
//
// TODO: for optimal performance, become function of the device and work size

#define N_R0_Q1_0 8
#define N_SG_Q1_0 2

#define N_R0_Q2_0 8
#define N_SG_Q2_0 2

#define N_R0_PQ2_0 8
#define N_SG_PQ2_0 2
// glu holds 2 accs per row
#define N_R0_PQ2_0_GLU 2
#define N_R0_PTQ1_0 5
#define N_R0_PTQ1_0_R4 4
#define N_R0_PTQ1_0_ID 4
#define N_SG_PTQ1_0 1

#define N_R0_Q4_0 4
#define N_SG_Q4_0 2
// glu holds 2 accs per row, so use fewer rows per simdgroup
#define N_R0_Q4_0_GLU 1
#define N_R0_Q4_0_GLU_NORM 2 // the norm variant also reads the norm weight: more rows per simdgroup share both reads

#define N_R0_Q4_1 4
#define N_SG_Q4_1 2

#define N_R0_Q5_0 4
#define N_SG_Q5_0 2

#define N_R0_Q5_1 4
#define N_SG_Q5_1 2

#define N_R0_Q8_0 2
#define N_SG_Q8_0 4

// kernel_mul_mv_q8_0_f32_rows_impl (short rows): rows per simdgroup, values per lane, and the largest ne00 it takes
#define N_R0_Q8_0_ROWS 4
#define N_Q_Q8_0_ROWS  8
#define N_SG_Q8_0_ROWS 4
#define GGML_METAL_Q8_0_ROWS_MAX_K 1024

// Q8_0 MUL_MAT_ID weights repacked by the Metal REPACK buffer type: per 32 rows and block of 32 values a tile of 1088
// bytes (the same bytes as the 32 rows' blocks), first 32 bytes for each lane l of the matrix-unit layout of
// kernel_mul_mm_id_grp (the quant bytes 2*kb .. 2*kb + 7 of tile rows m0 + 8*t, t = 0..3 in order, where
// m0 = (l%8)/2 + 4*(l/16), kb = 4*(l%2) + 8*((l/8)%2)), then the 32 scales of the tile ordered (m0, t). The lane of
// (m0, kb) is 16*(m0/4) + 8*(kb/8) + 2*(m0%4) + (kb/4)%2
#define GGML_METAL_R32_TILE_Q8_0 1088
// q4_K and q5_K experts the same way, a tile per 32 rows and super-block of 256 values (the same bytes as the 32 rows'
// blocks): for each unit u of 64 values (sub-blocks 2*u and 2*u + 1, the low and high nibbles of quant bytes 32*u ..)
// 1024 bytes, 32 for each lane l (the quant bytes 2*kb .. 2*kb + 7 of the unit for its rows m0 + 8*t, t = 0..3 in order,
// m0 and kb as above), then for q5_K the high bits, 32 bytes a lane (qh bytes 2*kb .. 2*kb + 7 of its 4 rows), then the
// 16-byte heads of the 32 rows (d, dmin and the 12 scale bytes), row r at HEAD + 16*r
#define GGML_METAL_R32_TILE_Q4_K 4608
#define GGML_METAL_R32_TILE_Q5_K 5632
// the offsets in such a tile: a unit, a lane's bytes in a unit (and in the q5_K high bits), where the high bits start,
// a row's head and where the heads start (tile = heads + 32 heads)
#define GGML_METAL_R32_KQ_UNIT   1024 // the bytes of a 64-value unit (q4_K/q5_K) or a 32-byte ql/qh group (q6_K)
#define GGML_METAL_R32_KQ_LANE   32
#define GGML_METAL_R32_KQ_QH     4096 // q5_K: the high bits
#define GGML_METAL_R32_KQ_HEAD_SIZE 16
#define GGML_METAL_R32_Q4_K_HEAD 4096 // the 16-byte row heads
#define GGML_METAL_R32_Q5_K_HEAD 5120
// q6_K: for each of the 4 groups g of 32 ql bytes (ql bytes 32*g .., sub-blocks i and i + 2 of half g/2) 1024 bytes, 32
// a lane (bytes kb .. kb + 3 and 16 + kb .. 19 + kb of its 4 rows), then for each half the same of its 32 qh bytes, then
// the 16 scales of each row (row r at SC + 16*r) and the d of each (D + 2*r)
#define GGML_METAL_R32_TILE_Q6_K 6720
#define GGML_METAL_R32_Q6_K_QH   4096
#define GGML_METAL_R32_Q6_K_SC   6144
#define GGML_METAL_R32_Q6_K_D    6656
// iq4_xs: for each sub-block j 512 bytes, 16 a lane (qs bytes 16*j + kb .. kb + 3 of its 4 rows), then the 8-byte heads
// (d, scales_h, scales_l) of the rows, row r at HEAD + 8*r
#define GGML_METAL_R32_TILE_IQ4_XS 4352
#define GGML_METAL_R32_IQ4_XS_SUB  512
#define GGML_METAL_R32_IQ4_XS_HEAD 4096
#define GGML_METAL_R32_ROWS 32
// the most byte runs of a block that the CPU repack copies (q6_K: 48 of ql/qh, the scales and d)
#define GGML_METAL_R32_RUNS_MAX 72

// the int8 prompt kernels (kernel_moe_i8, kernel_mul_mm_i8_q8_0): tiles of up to NP tokens or (token, slot) pairs, a
// double-buffered stage of the tile's int8 activations [NP][32], the 4 simdgroups' int8 weights [4][32][32], the
// activation scales [NP] float and the weight scales [4][32] half. The gate/up pass parks the gate sums of its NP pairs x
// 64 columns in the same memory (float)
#define GGML_METAL_MOE_I8_NP       64
#define GGML_METAL_MOE_I8_BUF      (GGML_METAL_MOE_I8_NP*32 + 4*32*32 + GGML_METAL_MOE_I8_NP*4 + 4*32*2)
#define GGML_METAL_MOE_I8_SMEM     (2*GGML_METAL_MOE_I8_BUF)
// the k-quant tiles (q4_K/q5_K): two activation scale arrays (scale, int sum) and float2 weight scales/mins
#define GGML_METAL_MOE_I8_BUF_KQ   (GGML_METAL_MOE_I8_NP*32 + 4*32*32 + GGML_METAL_MOE_I8_NP*4*2 + 4*32*8)
#define GGML_METAL_MOE_I8_SMEM_KQ  (2*GGML_METAL_MOE_I8_BUF_KQ)
#define GGML_METAL_MOE_I8_SMEM_GU  (GGML_METAL_MOE_I8_SMEM_KQ > 2*GGML_METAL_MOE_I8_NP*32*4 ? GGML_METAL_MOE_I8_SMEM_KQ : 2*GGML_METAL_MOE_I8_NP*32*4)
// simdgroups of the tile mat-vec, which split K: M5 Ultra, Qwen4-35B-A3B Q8_0 (gate and up [2048 -> 512] fused with the GLU,
// down [512 -> 2048]), 8-token step 15.50 ms with 2 and 2, 15.35 with 8 and 4, 15.62 with 8 and 8
#define N_SG_Q8_0_R32     4
#define N_SG_Q8_0_R32_GLU 8
// the k-quant tile mat-vecs: simdgroups splitting the units of K (GGML_METAL_KQ_R32_NSG: a divisor of 32)
#define N_SG_KQ_R32     4
#define N_SG_KQ_R32_GLU 8

// kernel_shexp_gate_f32: the threads of a token's threadgroup, and its simdgroups of 32 threads (N_SIMDWIDTH), whose
// partial sums over K meet in threadgroup memory, one float per simdgroup
#define GGML_METAL_SHEXP_GATE_NTH 256
#define GGML_METAL_SHEXP_GATE_NSG (GGML_METAL_SHEXP_GATE_NTH/32)

#define N_R0_MXFP4 4
#define N_SG_MXFP4 2

#define N_R0_NVFP4 2
#define N_SG_NVFP4 2

#define N_R0_Q2_K 4
#define N_SG_Q2_K 2

#define N_R0_Q3_K 2
#define N_SG_Q3_K 2

#define N_R0_Q4_K 1
#define N_SG_Q4_K 2

#define N_R0_Q5_K 1
#define N_SG_Q5_K 2

#define N_R0_Q6_K 2
#define N_SG_Q6_K 2

#define N_R0_IQ1_S 4
#define N_SG_IQ1_S 2
#define N_R0_IQ1_S_SPLIT 8

#define N_R0_IQ1_M 4
#define N_SG_IQ1_M 2
#define N_R0_IQ1_M_SPLIT 8

#define N_R0_IQ2_XXS 4
#define N_SG_IQ2_XXS 2
#define N_R0_IQ2_XXS_SPLIT 8

#define N_R0_IQ2_XS 4
#define N_SG_IQ2_XS 2
#define N_R0_IQ2_XS_SPLIT 8

#define N_R0_IQ2_S 4
#define N_SG_IQ2_S 2
#define N_R0_IQ2_S_SPLIT 8

#define N_R0_IQ3_XXS 4
#define N_SG_IQ3_XXS 2
#define N_R0_IQ3_XXS_SPLIT 8

#define N_R0_IQ3_S 4
#define N_SG_IQ3_S 2
#define N_R0_IQ3_S_SPLIT 8

#define N_R0_IQ4_NL 2
// token range of the sorted grouped MUL_MAT_ID (ggml_metal_op_mul_mat_id_use_srt) and its entries per tile; experts with
// at most GGML_METAL_MMID_SRT_SHORT_K inputs (a down projection) from GGML_METAL_MMID_SRT_MIN_SHORT tokens, where the
// mat-vec of a pair has too few blocks per row to stream its weights
#define GGML_METAL_MMID_SRT_MIN   16
#define GGML_METAL_MMID_SRT_SHORT_K   512
#define GGML_METAL_MMID_SRT_MIN_SHORT 6
// up to 8192 tokens: at 2048 the sorted path (repacked q8_0, half src1 rows, gate+up+GLU+down fused) beat mul_mm_id by
// 4-5% of a prompt (Qwen4-35B-A3B Q8_0, M5 Ultra), with its entry map built by the whole GPU from 256 tokens
#define GGML_METAL_MMID_SRT_MAX   8192
// q8_0 experts from GGML_METAL_MMID_SRT_MIN_Q8_0 tokens at every K: below it kernel_mul_mv_q8_0_f32_rows_impl and the
// fused gate/up mat-vec are faster
#define GGML_METAL_MMID_SRT_MIN_Q8_0 12
#define GGML_METAL_MMID_SRT_NTILE 16
#define N_SG_IQ4_NL 2

#define N_R0_IQ4_XS 2
#define N_SG_IQ4_XS 2

// the MUL_MAT_ID mat-vec of k-quant experts in the file layout (kernel_mul_mv_id_*, also fused with the GLU): rows per
// simdgroup. M5 Ultra, Qwen4-35B-A3B UD-Q4_K_M (256 experts, 8 used): q5_K down [512 -> 2048] at 1/2/4 tokens 16.1/28.8/
// 54.2 -> 8.9/13.9/23.8 us, q6_K down 13.0/22.7/42.2 -> 9.1/14.9/26.4, q4_K gate [2048 -> 512] at 4 tokens 20.6 -> 16.2,
// iq4_xs 25.5 -> 17.6. The dense mat-vec keeps N_R0_* above
#define N_R0_Q4_K_ID   4
#define N_R0_Q5_K_ID   4
#define N_R0_Q6_K_ID   4
#define N_R0_IQ4_XS_ID 4

#define N_R0_TQ2_0 4
#define N_SG_TQ2_0 2

// function constants offsets
#define FC_FLASH_ATTN_EXT_PAD          100
#define FC_FLASH_ATTN_EXT_BLK          200
#define FC_FLASH_ATTN_EXT              300
#define FC_FLASH_ATTN_EXT_VEC          400
#define FC_FLASH_ATTN_EXT_VEC_REDUCE   500
#define FC_MUL_MV                      600
#define FC_MUL_MM                      700
#define FC_ROPE                        800
#define FC_SSM_CONV                    900
#define FC_SOLVE_TRI                   1000
#define FC_COUNT_EQUAL                 1100
#define FC_UNARY                       1200
#define FC_BIN                         1300
#define FC_SUM_ROWS                    1400
#define FC_UPSCALE                     1500
#define FC_GATED_DELTA_NET             1600

// tokens from which a gated delta net of 128-wide heads may run on the chunked kernel_gated_delta_net_mlx_c8; below it
// the sequential kernel runs, which also takes the raw gates (GGML_METAL_FUSION_GDN_GATES)
#define GGML_METAL_GDN_C8_MIN_TOKENS 16
#define FC_NORM                        1700
#define FC_TOPK_MOE                    1800
#define FC_MOE_REDUCE                  1900
#define FC_DSV4_HC                     2000
#define FC_PAD                         2100
#define FC_FLASH_ATTN_EXT_TENSOR       2200
#define FC_LIGHTNING_INDEXER           2200
#define FC_MUL_MV_MMA                  2300
#define FC_TOP_K_MASK                  2400
#define FC_GROUP_NORM                  2500
#define FC_GATED_DELTA_NET_DEFERRED    2600
#define FC_FLASH_ATTN_EXT_BACK_MMA     2700
#define FC_HC_PRE_MM                   2800
#define FC_TOP_K_ROWS                  2900
#define FC_LIGHTNING_INDEXER_ROWS      3000
#define FC_MUL_MM_SK                   3100
#define FC_HC_POST_NORM                3200
#define FC_MUL_MM_ID_GRP               3300
#define FC_FLASH_ATTN_EXT_ROWS_TENSOR  3400

// op-specific constants
#define OP_FLASH_ATTN_EXT_NQPSG 8
#define OP_FLASH_ATTN_EXT_NCPSG 64

#define OP_FLASH_ATTN_EXT_TENSOR_NQPSG       32
#define OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE 16
#define OP_FLASH_ATTN_EXT_TENSOR_NCPSG       64
#define OP_FLASH_ATTN_EXT_TENSOR_NSG         8

#define OP_FLASH_ATTN_EXT_VEC_NQPSG 1
#define OP_FLASH_ATTN_EXT_VEC_NCPSG 32
#define OP_FLASH_ATTN_EXT_VEC_NHPTG_MAX 4

#define OP_FLASH_ATTN_EXT_BACK_MMA_NSG 4
#define OP_FLASH_ATTN_EXT_BACK_MMA_BR  (8 * OP_FLASH_ATTN_EXT_BACK_MMA_NSG)  // outer rows per block
#define OP_FLASH_ATTN_EXT_BACK_MMA_BC  16                                    // inner columns per tile

#define OP_LIGHTNING_INDEXER_DK    128
#define OP_LIGHTNING_INDEXER_NHPTG   8
#define OP_LIGHTNING_INDEXER_NKPSG   8
#define OP_LIGHTNING_INDEXER_NSG     8
#define OP_LIGHTNING_INDEXER_NBPTG   8
// kernel_lightning_indexer_fh: keys of a threadgroup
#define OP_LIGHTNING_INDEXER_FH_NK  64
// kernel_lightning_indexer_fh: the fewest tokens of a batch it takes, the prompt-size ubatches of a QSA model (its
// decode-size ubatches have at most 64 tokens, qwen4exp's sel_group)
#define OP_LIGHTNING_INDEXER_FH_MIN_BATCH 64

#define OP_UNARY_NUM_SCALE      10
#define OP_UNARY_NUM_FILL       11
#define OP_UNARY_NUM_CLAMP      12
#define OP_UNARY_NUM_SQR        13
#define OP_UNARY_NUM_SQRT       14
#define OP_UNARY_NUM_SIN        15
#define OP_UNARY_NUM_COS        16
#define OP_UNARY_NUM_LOG        17
#define OP_UNARY_NUM_LEAKY_RELU 18

#define OP_UNARY_NUM_TANH        100
#define OP_UNARY_NUM_RELU        101
#define OP_UNARY_NUM_SIGMOID     102
#define OP_UNARY_NUM_GELU        103
#define OP_UNARY_NUM_GELU_ERF    104
#define OP_UNARY_NUM_GELU_QUICK  105
#define OP_UNARY_NUM_SILU        106
#define OP_UNARY_NUM_ELU         107
#define OP_UNARY_NUM_NEG         108
#define OP_UNARY_NUM_ABS         109
#define OP_UNARY_NUM_SGN         110
#define OP_UNARY_NUM_STEP        111
#define OP_UNARY_NUM_HARDSWISH   112
#define OP_UNARY_NUM_HARDSIGMOID 113
#define OP_UNARY_NUM_EXP         114
#define OP_UNARY_NUM_SOFTPLUS    115
#define OP_UNARY_NUM_EXPM1       116
#define OP_UNARY_NUM_FLOOR       117
#define OP_UNARY_NUM_CEIL        118
#define OP_UNARY_NUM_ROUND       119
#define OP_UNARY_NUM_TRUNC       120
#define OP_UNARY_NUM_XIELU       121

#define OP_SUM_ROWS_NUM_SUM_ROWS 10
#define OP_SUM_ROWS_NUM_MEAN     11

#define OP_SSM_SCAN_SSD_CS  64 // Metal-specific; Chunk Size; 64 is largest multiple of 8 (simdgroup tile) fitting into 32 KiB Metal threadgroup mem limit (~26.75 KiB shared mem; see smem layout comment in kernel_ssm_scan_ssd_mma_f32)
#define OP_SSM_SCAN_SSD_HD  64 // Metal-specific; Head Dim the MMA kernel is specialized for (Mamba-2); use_mma gates on d_inner == this
#define OP_SSM_SCAN_SSD_NSG 4  // Metal-specific; Number of SimdGroups per threadgroup; NSG*32 == threads dispatched per threadgroup

// kernel argument structs
//
// - element counters (e.g. ne00) typically use int32_t to reduce register usage
//   however, be careful from int overflows when using those in the kernel implementation
//
// - strides (e.g. nb00) use uint64_t

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  dim;
    int32_t  nc0;
} ggml_metal_kargs_concat;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    slope;
    float    scale;
    float    bias;
    float    val;
    float    min;
    float    max;
} ggml_metal_kargs_unary;

// situ(gate, up) = s1*tanh(s0*gate)*sigmoid(gate) * s3*tanh(s2*up): the scale and bias of the four SCALE nodes
typedef struct {
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    gate_in_scale;
    float    gate_in_bias;
    float    gate_out_scale;
    float    gate_out_bias;
    float    up_in_scale;
    float    up_in_bias;
    float    up_out_scale;
    float    up_out_bias;
} ggml_metal_kargs_situ;

// Inkling 2's loop controller: cur and msg [n, n_tokens], the down weight [2n, rank], gain and forget [rank, n]
typedef struct {
    int32_t n;
    int32_t rank;
    float   eps;
} ggml_metal_kargs_loop_ctrl;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    uint64_t offs;
    uint64_t o1[8];
} ggml_metal_kargs_bin;

typedef struct {
    int64_t ne0;
    int64_t ne1;
    size_t nb01;
    size_t nb02;
    size_t nb11;
    size_t nb21;
} ggml_metal_kargs_add_id;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_repeat;

typedef struct {
    int64_t  nk0;
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_cpy;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_out_prod;

typedef struct {
    int64_t  ne10;
    int64_t  ne11;
    int64_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    uint64_t offs;
    bool     inplace;
} ggml_metal_kargs_set;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  n_past;
    int32_t  n_dims;
    int32_t  n_offs;
    int32_t  n_ctx_orig;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    int32_t  sect_0;
    int32_t  sect_1;
    int32_t  sect_2;
    int32_t  sect_3;
    bool     src2;
    bool     inplace;
    float    sin_sign;
} ggml_metal_kargs_rope;

typedef struct {
    int32_t  d_head;
    int32_t  n_head;
    int32_t  L;
    int32_t  N;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t pe_nb0;
    uint64_t pe_nb1;
    uint64_t pe_nb2;
    uint64_t pe_nb3;
} ggml_metal_kargs_rope_flux;

// fused RMS_NORM + MUL + ROPE (+ SET_ROWS): the rows are normalized, weighted and rotated over their full width, or for
// the multi-section modes (kernel_rms_norm_rope_multi) over their first n_dims
typedef struct {
    int32_t  ne00;     // row width: the norm width and the RoPE dims
    int32_t  ne01;     // rows per token (heads)
    int32_t  ne02;     // tokens
    uint64_t nb01;     // src row stride
    uint64_t nb02;     // src token stride
    uint64_t nb1;      // dst row stride
    uint64_t nb2;      // dst token stride
    uint64_t nb_set;   // set_rows: dst stride per row index
    float    eps;
    int32_t  n_ctx_orig;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    bool     src2;     // RoPE frequency factors
    bool     set_rows; // write each token to the dst row given by the indices instead of its own row
    bool     idx_i32;  // the indices are i32, else i64
    int32_t  n_dims;   // the rotated width (multi-section modes)
    int32_t  sect_0;   // the multi-section sections
    int32_t  sect_1;
    int32_t  sect_2;
    int32_t  sect_3;
} ggml_metal_kargs_norm_rope;

// the k-pool indexer upkeep of qwen4exp (kernel_kpool_rope_multi): a pool's kpool member rows of the f16 key cache
// gathered and summed, RMS_NORM + MUL + multi-section ROPE, and the f16 result set into the pool's slot
typedef struct {
    int32_t  ne00;     // row width
    int32_t  n_pool;   // pools
    int32_t  kpool;    // members a pool
    uint64_t nb_g;     // key cache row stride
    uint64_t nb_set;   // pooled slot row stride
    int32_t  g_i32;    // member indices are I32 (else I64)
    int32_t  r_i32;    // slot indices are I32 (else I64)
    float    eps;
    int32_t  n_ctx_orig;
    float    freq_base;
    float    freq_scale;
    float    ext_factor;
    float    attn_factor;
    float    beta_fast;
    float    beta_slow;
    int32_t  src2;
    int32_t  n_dims;
    int32_t  sect_0;
    int32_t  sect_1;
    int32_t  sect_2;
    int32_t  sect_3;
} ggml_metal_kargs_kpool_rope;

typedef struct {
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  nblocks;
} ggml_metal_kargs_flash_attn_ext_kv_f16;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous F16 buffers
typedef struct {
    int32_t  ne11;      // number of rows per list (n_kv_rows)
    int32_t  ne_12_2;   // number of K/V heads
    int32_t  ne10;      // DK
    int32_t  ne20;      // DV, set to 0 to skip gathering V (V is a view of K)
    uint64_t v_off;     // byte offset of the gathered V region in dst
    uint64_t nb11;      // K source strides (ne13 = 1: the cache is shared by all streams)
    uint64_t nb12;
    uint64_t nb21;      // V source strides (ne23 = 1)
    uint64_t nb22;
} ggml_metal_kargs_flash_attn_ext_rows;

typedef struct {
    int32_t  ne11;
    int32_t  ne_12_2; // assume K and V are same shape
    int32_t  ne_12_3;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
} ggml_metal_kargs_flash_attn_ext_pad;

typedef struct {
    int32_t  ne01;
    int32_t  ne30;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
} ggml_metal_kargs_flash_attn_ext_blk;

typedef struct {
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne_12_2; // assume K and V are same shape
    int32_t  ne_12_3;
    int32_t  ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
    float    logit_softcap;
    int32_t  bias_n_bins;
    int32_t  bias_n_keys;
    int32_t  bias_query_stride;
} ggml_metal_kargs_flash_attn_ext;

typedef struct {
    int32_t target;    // ggml_flash_attn_ext_back_target
    int64_t D;         // head size, hsk == hsv
    int64_t n_q;       // q rows per head
    int64_t n_kv;      // kv rows per head
    int64_t n_head;
    int64_t n_head_kv; // q head h reads kv head h / (n_head/n_head_kv)
    int64_t ne3;
    // q [D, n_q, n_head, ne3], k and v [D, n_kv, n_head_kv, ne3]
    uint64_t nbq1;
    uint64_t nbq2;
    uint64_t nbq3;
    // k [D, n_kv, n_head_kv, ne3]
    uint64_t nbk1;
    uint64_t nbk2;
    uint64_t nbk3;
    // v [D, n_kv, n_head_kv, ne3] (same as k)
    uint64_t nbv1;
    uint64_t nbv2;
    uint64_t nbv3;
    // mask [n_kv, >= n_q, nem2, nem3] F16, broadcast over heads and ne3, zero when absent
    int64_t  nem2;
    int64_t  nem3;
    uint64_t nbm1;
    uint64_t nbm2;
    uint64_t nbm3;
    float   scale;
} ggml_metal_kargs_ext_back_kargs;

typedef struct {
    int64_t n; // floats of dK and dV, the temp buffer holds nsplit partials of them
    int32_t nsplit;
} ggml_metal_kargs_ext_back_sum_splits;

typedef struct {
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne_12_2; // assume K and V are same shape
    int32_t  ne_12_3;
    int32_t  ns10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ns20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
    float    logit_softcap;
    int32_t  n_kv_max_padded;
    int32_t  bias_n_bins;
    int32_t  bias_n_keys;
    int32_t  bias_query_stride;
} ggml_metal_kargs_flash_attn_ext_vec;

typedef struct {
    int32_t  ne30;
    int32_t  ne31;
    int32_t  ne32;
    int32_t  ne33;
    uint64_t nb31;
    uint64_t nb32;
    uint64_t nb33;
    int32_t  n_kv_max;
    int32_t  n_kv_max_padded;
} ggml_metal_kargs_flash_attn_ext_vec_idx;

typedef struct {
    int32_t  nrows;
    // the attention gate (FC_flash_attn_ext_vec_reduce_gate): output row r, head r % ne1 of token r / ne1, is also written
    // multiplied by sigmoid of its gate row at token*nbg2 + head*nbg1
    int32_t  ne1;
    uint64_t nbg1;
    uint64_t nbg2;
} ggml_metal_kargs_flash_attn_ext_vec_reduce;

// GGML_OP_FLASH_ATTN_EXT with kv_rows on the matrix units (kernel_flash_attn_ext_rows_tensor): a threadgroup takes the
// GQA query heads of one KV head for every query row of a list slice, the M = ne01*gqa fused rows of one tile, and a
// strided share of the list's steps of C cells; its partials go to kernel_flash_attn_ext_rows_reduce
#define OP_FLASH_ATTN_EXT_ROWS_TENSOR_C   32
#define OP_FLASH_ATTN_EXT_ROWS_TENSOR_NSG 4

typedef struct {
    int32_t  nrows; // output rows, ne01*ne02*ne03
    int32_t  ne01;  // query rows of a slice
    int32_t  ne02;  // query heads
    int32_t  gqa;   // query heads per KV head
    // the attention gate, as in ggml_metal_kargs_flash_attn_ext_vec_reduce
    uint64_t nbg1;
    uint64_t nbg2;
} ggml_metal_kargs_flash_attn_ext_rows_reduce;

// GGML_OP_FLASH_ATTN_EXT with kv_rows lists shared by the 2, 4 or 8 query rows of a slice on simdgroup matrices, for
// the GPUs without the tensor API (kernel_flash_attn_ext_rows_sg): a threadgroup takes the GQA query heads of one KV
// head for every query row of the slice and the whole list, in steps of C cells
#define OP_FLASH_ATTN_EXT_ROWS_SG_C   32
// the query heads of a KV head (the rows of one 8x8 simdgroup matrix) and the K/V head size the kernel is built for
#define OP_FLASH_ATTN_EXT_ROWS_SG_GQA 8
#define OP_FLASH_ATTN_EXT_ROWS_SG_DK  256

typedef struct {
    int32_t  ne01;  // query rows of a slice
    int32_t  ne02;  // query heads
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;  // list length
    int32_t  ne33;  // slices of the lists and the masks
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb31;
    uint64_t nb33;
    float    scale;
} ggml_metal_kargs_flash_attn_ext_rows_sg;

typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
    int16_t  nsplit; // K slices (the tensor-API kernel): an argument, not a function constant, so that a new split
                     // does not build a new pipeline (3-5 ms each, on the first prompt of a new length)
} ggml_metal_kargs_mul_mm;

typedef struct {
    int32_t  nsplit;
    int64_t  ne;
} ggml_metal_kargs_mul_mm_splitk_reduce;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  nr0;
    int16_t  r2;
    int16_t  r3;
    float    eps; // fused RMS_NORM (FC_mul_mv_norm)
} ggml_metal_kargs_mul_mv;

// native mode rotates the activations once before a tiled FP32 I8 matmul;
// the F16 compatibility mode reconstructs F16 weight tiles
typedef struct {
    int32_t  k;
    int32_t  out_features;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    int32_t  f16_compat;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb20;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_mul_mat_convrot;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    int32_t  group_size;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_convrot;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
    int32_t  nei0; // MUL_MAT_ID with the MMA kernels: the ids in src2
    int32_t  nei1;
    uint64_t nbi1;
} ggml_metal_kargs_mul_mv_ext;

// the skinny mat-mul on the matrix units (kernel_mul_mm_sk, see ggml_metal_op_mul_mat_sk): src0 [ne00, ne01] (bf16 or q8_0
// rows) times src1 [ne00, ne11] (f32 rows, ne11 <= 64) in K slices along the grid's y dimension
typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    uint64_t nb01;
    int32_t  ne11;
    uint64_t nb11;
    uint64_t nb1;  // dst: bytes between tokens
    int32_t  cnt;  // K slices: the first count of the dispatch's slot (GGML_METAL_SK_CNT_SLOTS)
    // the mixer epilogue (kernel_mul_mm_skh, FC_MUL_MM_SK + 6): dst is the SCALE output s_scale*r + s_bias, and the silu of
    // its first n_lo rows goes to half rows of ld_lo values
    float    s_scale;
    float    s_bias;
    int32_t  n_lo;
    int32_t  ld_lo;
    // r32 tiles (kernel_mul_mm_sk_q8_0_r32): threadgroup x reads tile r32_t0 + x, whose rows are dst rows 32 x - r32_sh ..
    // (a row view of the tiles from row 32 r32_t0 + r32_sh); the rows outside 0 .. ne01 are dropped
    int32_t  r32_t0;
    int32_t  r32_sh;
} ggml_metal_kargs_mul_mm_sk;

typedef struct {
    int32_t  ne10;
    int32_t  ne11;  // n_expert_used (bcast)
    uint64_t nb11;
    uint64_t nb12;
    int32_t  ne21; // n_tokens
    int32_t  ne20;  // n_expert_used
    uint64_t nb21;
    // the indirect grids of the sorted passes after the tile list (u32 index ig_off): {ig_x0, 1, tiles}, then
    // {ig_x1, 1, tiles} (0: not written)
    int32_t  ig_off;
    int32_t  ig_x0;
    int32_t  ig_x1;
    // kernel_moe_sp_ch: its grid {ig_ch*tiles, 1, 1} after the two (0: none), and its ch_words counters a tile zeroed
    // from u32 index ch_off of the tile list's buffer
    int32_t  ig_ch;
    int32_t  ch_off;
    int32_t  ch_words;
} ggml_metal_kargs_mul_mm_id_map0;

// the four passes of the whole-GPU entry map (kernel_mul_mm_id_map_*)
typedef struct {
    int32_t  ne02; // n_expert: ids outside [0, ne02) are not entries
    int32_t  ne20; // n_expert_used
    int32_t  ne21; // n_tokens
    uint64_t nb21;
    // the indirect grids of the sorted passes after the tile list, as in ggml_metal_kargs_mul_mm_id_map0
    int32_t  ig_off;
    int32_t  ig_x0;
    int32_t  ig_x1;
} ggml_metal_kargs_mul_mm_id_map;

// the half copy of a mat-mul's f32 src1 (kernel_mul_mm_cvt_f16)
typedef struct {
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
} ggml_metal_kargs_mul_mm_cvt_f16;

// kernel_mul_mm_id_in_half: rows of ne10 f32 values nb_src bytes apart as dense half rows
typedef struct {
    int32_t  ne10;
    uint64_t nb_src;
} ggml_metal_kargs_mul_mm_id_in_half;

// kernel_moe_i8_in: the f32 input rows (ne10 values, nb12 bytes apart) as int8 rows and a float scale per 32 values
typedef struct {
    int32_t  ne10;
    uint64_t nb12;
} ggml_metal_kargs_moe_i8_in;

// kernel_moe_i8: the expert weights (repacked q8_0 tiles, rows nb01 and experts nb02 bytes apart), ne00 inputs in nkb
// blocks of 32, output rows of ne0 values, ids of entries token*ne20 + slot
typedef struct {
    int32_t  ne00;
    int32_t  nkb;
    int32_t  ne0;
    int32_t  ne20;
    uint64_t nb01;
    uint64_t nb02;
} ggml_metal_kargs_moe_i8;

// kernel_moe_sp: ne00 inputs, ne0 outputs of the pass, ne20 slots, ne21 tokens, the weights' nb01/nb02 (r32 tiles)
typedef struct {
    int32_t  ne00;
    int32_t  ne0;
    int32_t  ne20;
    int32_t  ne21;
    int32_t  ncol;  // tiles of at most ncol pairs (at most 4) take the column tile
    int32_t  x_id;  // GGML_OP_MUL_MAT_ID_X: the expert whose tiles read the q8_0 rows (file layout) of srcx, xnb01 bytes a row; else -1
    uint64_t nb01;
    uint64_t nb02;
    uint64_t xnb01;
} ggml_metal_kargs_moe_sp;

// kernel_moe_sp_ch: at most this many down column tiles of 64 rows (the kernel's per-tile marks[], one a thread of its
// 128-thread threadgroup), so a down weight of at most 64*64 outputs
#define GGML_METAL_MOE_SP_CH_MAX_DN 64

// kernel_moe_sp_ch: the gate/up and down passes of kernel_moe_sp in one dispatch (Splash 1.8.1's chained passes):
// threadgroup i < ngu*tiles runs gate/up column tile i % ngu of tile i / ngu, the rest down column tile j % ndn of tile
// j / ndn (j = i - ngu*tiles); cnt is the u32 index of the tiles' counters (1 + ndn words a tile) in the tile list's
// buffer, polls the down threadgroups' loads of their word before they hand their tile to the last gate/up one
typedef struct {
    ggml_metal_kargs_moe_sp gu;
    ggml_metal_kargs_moe_sp dn;
    int32_t  ngu;
    int32_t  ndn;
    int32_t  cnt;
    int32_t  polls;
} ggml_metal_kargs_moe_sp_ch;

// kernel_mul_mm_i8_q8_0: q8_0 weights in the file layout (rows nb01 bytes apart), ne00 inputs in nkb blocks of 32, ne01
// rows, ne1 tokens, dst rows nb1 bytes apart
typedef struct {
    int32_t  ne00;
    int32_t  nkb;
    int32_t  ne01;
    int32_t  ne1;
    uint64_t nb01;
    uint64_t nb1;
} ggml_metal_kargs_mul_mm_i8;

typedef struct {
    int32_t  ne0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb21;
} ggml_metal_kargs_mul_mm_id_zero;

typedef struct {
    int32_t  ne00;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne20;
    int32_t  ne0;
    int32_t  ne1;
    int16_t  r2;
    int16_t  r3;
} ggml_metal_kargs_mul_mm_id;

typedef struct {
    int32_t  nei0;
    int32_t  nei1;
    uint64_t nbi1;
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    int32_t  ne0;
    int32_t  ne1;
    uint64_t nb1;
    int32_t  nr0;
    int32_t  scale_grouped;
    int32_t  nes0;
    int32_t  nes1;
    int32_t  nes2;
    uint64_t nbs0;
    uint64_t nbs1;
    uint64_t nbs2;
} ggml_metal_kargs_mul_mv_id;

// epilogues of the fused rms_norm kernel, with the arithmetic of the unfused kernels
#define GGML_METAL_NORM_EPI_NONE      0
#define GGML_METAL_NORM_EPI_SILU_GATE 1 // silu(g)*y (UNARY(SILU) + MUL)
#define GGML_METAL_NORM_EPI_SIGMOID_GATE 2 // sigmoid(g)*y (UNARY(SIGMOID) + MUL)

// NORM
// RMS_NORM
typedef struct {
    int32_t  ne00;
    int32_t  ne00_t;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    eps;
    int32_t  nef1[3];
    int32_t  nef2[3];
    int32_t  nef3[3];
    uint64_t nbf1[3];
    uint64_t nbf2[3];
    uint64_t nbf3[3];
    float    scale;
    float    bias;
} ggml_metal_kargs_norm;

typedef struct {
    int32_t  ne00;
    int32_t  ne00_4;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    eps;
} ggml_metal_kargs_rms_norm_back;

typedef struct {
    int32_t  ne00;
    int32_t  ne00_4;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    eps;
} ggml_metal_kargs_l2_norm_back;

typedef struct {
    int32_t  K;
    int32_t  N;
    int32_t  n_expert;
    int32_t  n_used;
    int32_t  n_tok;
    int32_t  b_ne1;
    uint64_t g_nb1;
    uint64_t g_nb2;
    uint64_t b_nb1;
    uint64_t b_nb2;
    uint64_t ids_nb1;
    uint64_t d_nb1;
    uint64_t d_nb2;
} ggml_metal_kargs_mul_mat_id_back_a;

typedef struct {
    int32_t  K;
    int32_t  N;
    int32_t  n_used;
    int32_t  n_tok;
    int32_t  n_expert;
    int32_t  dst_ne1;
    uint64_t as_nb1;
    uint64_t as_nb2;
    uint64_t g_nb1;
    uint64_t g_nb2;
    uint64_t ids_nb1;
    uint64_t d_nb1;
    uint64_t d_nb2;
} ggml_metal_kargs_mul_mat_id_back_b;

typedef struct {
    int32_t  nc;
    int32_t  ncs;
    int32_t  nr;
    int32_t  n_t;
    int32_t  n_s;
    uint64_t grad_nb0;
    uint64_t grad_nb1;
    uint64_t grad_nb2;
    uint64_t c_nb1;
    uint64_t dst_nb0;
    uint64_t dst_nb1;
    uint64_t dst_nb2;
} ggml_metal_kargs_ssm_conv_back_sx;

typedef struct {
    int32_t  nc;
    int32_t  ncs;
    int32_t  nr;
    int32_t  n_t;
    int32_t  n_s;
    uint64_t grad_nb0;
    uint64_t grad_nb1;
    uint64_t grad_nb2;
    uint64_t sx_nb0;
    uint64_t sx_nb1;
    uint64_t sx_nb2;
    uint64_t dst_nb1;
} ggml_metal_kargs_ssm_conv_back_c;

typedef struct {
    int32_t  H;
    int32_t  n_tokens;
    int32_t  n_seqs;
    int32_t  K;
    int32_t  neq1;
    int32_t  rq3;
    uint64_t s_off;
    uint64_t sq1, sq2, sq3;
    uint64_t sv1, sv2, sv3;
    uint64_t sb1, sb2, sb3;
    uint64_t off_dk;
    uint64_t off_dv;
    uint64_t off_dg;
    uint64_t off_db;
    uint64_t off_ds;
    uint64_t off_scratch;
    uint64_t wg_stride;
    float    scale;
} ggml_metal_kargs_gated_delta_net_back;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    eps;
} ggml_metal_kargs_l2_norm;

// the strides of x (nb0*), the weight (nb1*), the row factor (nb2*) and dst; the weight and the factor repeat over x
typedef struct {
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  ne00;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    int32_t  ne21;
    int32_t  ne22;
    int32_t  ne23;
    float    eps;   // of the L2_NORM
    float    scale; // of the SCALE
    float    bias;  // of the SCALE
} ggml_metal_kargs_l2_clip;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  ngrp;
    float    eps;
} ggml_metal_kargs_group_norm;

typedef struct {
    int32_t  IC;
    int32_t  IL;
    int32_t  K;
    int32_t  s0;
    uint64_t nb0;
    uint64_t nb1;
} ggml_metal_kargs_conv_transpose_1d;

typedef struct {
    int32_t  T_in;
    int32_t  T_out;
    int32_t  OC;
    int32_t  K;
    int32_t  K_OC;
    int32_t  s0;
    int32_t  p0;
} ggml_metal_kargs_col2im_1d;

typedef struct {
    int32_t T;
    int32_t C;
    int64_t ne; // T * C, kept 64-bit so a 2^31-element activation does not wrap
} ggml_metal_kargs_snake;

// the DFlash2 drafter's dynamic short conv of kernel 2 over the tokens of each block (see build_dflash2_conv)
typedef struct {
    int32_t  ne0;    // channels
    int32_t  ne1;    // tokens
    int32_t  block;  // tokens per block: the first token of a block has no previous token
    int32_t  gs;     // channels per coefficient group
    uint64_t nbx1;   // x: bytes between tokens
    uint64_t nbc1;   // coefficients: bytes between the two taps
    uint64_t nbc2;   // coefficients: bytes between tokens
    uint64_t nbb1;   // base weights: bytes between the two taps
    uint64_t nbd1;   // dst: bytes between tokens
    uint64_t nbr1;   // residual: bytes between tokens (GGML_METAL_FUSION_DFLASH2_CONV_ADD), 0 without one
    uint64_t nbn1;   // normed sum: bytes between tokens (GGML_METAL_FUSION_DFLASH2_CONV_NORM)
    float    eps;    // its RMS_NORM eps
} ggml_metal_kargs_dflash2_conv;

typedef struct {
    int32_t  IC;
    int32_t  IH;
    int32_t  IW;
    int32_t  KH;
    int32_t  KW;
    int32_t  OC;
    int32_t  s0;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_conv_transpose_2d;

typedef struct {
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  IW;
    int32_t  IH;
    int32_t  KW;
    int32_t  KH;
    int32_t  IC;
    int32_t  OC;
    int32_t  OW;
    int32_t  OH;
    int32_t  N;
    int32_t  s0;
    int32_t  s1;
    int32_t  p0;
    int32_t  p1;
    int32_t  d0;
    int32_t  d1;
} ggml_metal_kargs_conv_2d;

typedef struct {
    uint64_t nb00;  // kernel strides
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb10;  // input strides
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb0;   // output strides
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  IW;    // input width
    int32_t  IH;    // input height
    int32_t  KW;    // kernel width
    int32_t  KH;    // kernel height
    int32_t  C;     // channels (IC == OC for depthwise)
    int32_t  OW;    // output width
    int32_t  OH;    // output height
    int32_t  N;     // batch size
    int32_t  s0;    // stride x
    int32_t  s1;    // stride y
    int32_t  p0;    // padding x
    int32_t  p1;    // padding y
    int32_t  d0;    // dilation x
    int32_t  d1;    // dilation y
} ggml_metal_kargs_conv_2d_dw;

typedef struct {
    uint64_t  ofs0;
    uint64_t  ofs1;
    int32_t  IW;
    int32_t  IH;
    int32_t  CHW;
    int32_t  s0;
    int32_t  s1;
    int32_t  p0;
    int32_t  p1;
    int32_t  d0;
    int32_t  d1;
    int32_t  N;
    int32_t  KH;
    int32_t  KW;
    int32_t  KHW; // KH * KW, pre-computed on CPU to save GPU resources
} ggml_metal_kargs_im2col;

typedef struct {
    int32_t  s0;
    int32_t  s1;
    int32_t  s2;
    int32_t  p0;
    int32_t  p1;
    int32_t  p2;
    int32_t  d0;
    int32_t  d1;
    int32_t  d2;
    int32_t  IC;
    int64_t  ID;
    int64_t  IH;
    int64_t  IW;
    int64_t  KD;
    int64_t  KH;
    int64_t  KW;
    int64_t  OD;
    int64_t  OH;
    int64_t  ne0;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_im2col_3d;

typedef struct {
    int32_t  IW;
    int32_t  IH;
    int32_t  ID;
    int32_t  OW;
    int32_t  OH;
    int32_t  OD;
    int32_t  KW;
    int32_t  KH;
    int32_t  KD;
    int32_t  s0;
    int32_t  s1;
    int32_t  s2;
    int32_t  p0;
    int32_t  p1;
    int32_t  p2;
    int32_t  d0;
    int32_t  d1;
    int32_t  d2;
    int32_t  IC;
    int32_t  N;
    int32_t  OC;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_conv_3d;

typedef struct{
    int32_t  ne00;
    uint64_t nb01;
    int32_t  ne10;
    uint64_t nb11;
    int32_t  ne0;
    uint64_t nb1;
    int32_t  i00;
    int32_t  i10;
    float    alpha;
    float    limit;
} ggml_metal_kargs_glu;

typedef struct {
    uint64_t np;
} ggml_metal_kargs_sum;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_sum_rows;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  net0;
    int64_t  net1;
    int64_t  net2;
    int64_t  net3;
    uint64_t nbt0;
    uint64_t nbt1;
    uint64_t nbt2;
    uint64_t nbt3;
    bool     outb;
} ggml_metal_kargs_cumsum_blk;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  net0;
    int64_t  net1;
    int64_t  net2;
    int64_t  net3;
    uint64_t nbt0;
    uint64_t nbt1;
    uint64_t nbt2;
    uint64_t nbt3;
} ggml_metal_kargs_cumsum_add;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    scale;
    float    max_bias;
    float    m0;
    float    m1;
    int32_t  n_head_log2;
} ggml_metal_kargs_soft_max;

// the depth mix kernel keeps every (query, state) score in registers; the last state is absent, read, or RMS-normalized
#define GGML_METAL_DEPTH_MIX_MAX_STATES     8
#define GGML_METAL_DEPTH_MIX_MAX_QUERIES    4
#define GGML_METAL_DEPTH_MIX_MAX_SIMDGROUPS 32
#define GGML_METAL_DEPTH_MIX_LAST_NONE      0
#define GGML_METAL_DEPTH_MIX_LAST_READ      1
#define GGML_METAL_DEPTH_MIX_LAST_NORM      2

typedef struct {
    int32_t  n_embd4;   // float4 channels
    int32_t  n_stack;   // states read from the stack, before the last state
    int32_t  n_queries;
    float    scale;     // of the SOFT_MAX
    float    eps;       // of the RMS_NORM of the last state
    uint64_t nbs1;      // stack [n_embd, n_stack, n_tokens] strides
    uint64_t nbs2;
    uint64_t nbl2;      // last state [n_embd, 1, n_tokens] token stride
    uint64_t nbq1;      // queries [n_embd, n_queries] row stride
    uint64_t nbd1;      // dst [n_embd, n_queries, n_tokens] strides
    uint64_t nbd2;
} ggml_metal_kargs_depth_mix;

typedef struct {
    int32_t  ne00;
    int32_t  ne00_4;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    scale;
} ggml_metal_kargs_soft_max_back;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    int64_t  ne11;
    uint64_t nb10;
    uint64_t nb11;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
} ggml_metal_kargs_ssm_conv;

typedef struct {
    int32_t  C;     // channels
    uint64_t nb01;  // conv state [3, C, n_seqs] strides
    uint64_t nb02;
    uint64_t nb11;  // new input [1, C, n_seqs] strides
    uint64_t nb12;
    uint64_t nb2;   // dst [C, 1, n_seqs] seq stride
    uint64_t nbs1;  // new conv state [3*C, n_seqs] row stride
} ggml_metal_kargs_ssm_conv_state;

typedef struct {
    int32_t  C;     // channels
    int32_t  n_t;   // new columns (tokens) per sequence
    int32_t  kw;    // rollback windows written
    int32_t  off;   // first column of window 0 in the concat [3 state columns, n_t new ones]
    uint64_t nb01;  // conv state [3, C, n_seqs] strides
    uint64_t nb02;
    uint64_t nb10;  // new input [n_t, C, n_seqs] strides
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb1;   // dst [C, n_t, n_seqs] token and seq strides
    uint64_t nb2;
    uint64_t nbs1;  // rollback slots [3, K, C, n_seqs] slot, channel and seq strides
    uint64_t nbs2;
    uint64_t nbs3;
} ggml_metal_kargs_ssm_conv_verify;

typedef struct {
    int32_t  C;     // channels
    int32_t  T;     // new columns
    uint64_t nb01;  // conv state [3, C, n_seqs] strides
    uint64_t nb02;
    uint64_t nb10;  // new input [T, C, n_seqs] strides
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb1;   // dst [C, T, n_seqs] strides
    uint64_t nb2;
    uint64_t nbs1;  // new conv state [3*C, n_seqs] row stride
} ggml_metal_kargs_ssm_conv_state_prefill;

typedef struct {
    int32_t  hd;    // head size (channels per simdgroup), at most 128
    int32_t  n_q;   // leading heads L2-normalized into dst_q
    int32_t  n_k;   // next heads L2-normalized into dst_k
    float    eps;   // of the RMS_NORM
    float    scale; // of the SCALE
    float    bias;
    uint64_t nb01;  // conv state [3, C, n_seqs] strides
    uint64_t nb02;
    uint64_t nb11;  // new input [1, C, n_seqs] strides
    uint64_t nb12;
    uint64_t nb2;   // dst [C, 1, n_seqs] seq stride
    uint64_t nbs1;  // new conv state [3*C, n_seqs] row stride
    uint64_t nbq1;  // dst_q [hd, n_q, 1, n_seqs] strides
    uint64_t nbq3;
    uint64_t nbk1;  // dst_k [hd, n_k, 1, n_seqs] strides
    uint64_t nbk3;
} ggml_metal_kargs_ssm_conv_state_norm;

typedef struct {
    int32_t  C;     // channels
    float    scale; // of the SCALE
    float    bias;
    uint64_t nb01;  // conv state [3, C, n_seqs] strides
    uint64_t nb02;
    uint64_t nb11;  // new input [1, C, n_seqs] strides, also the residual
    uint64_t nb12;
    uint64_t nb2;   // dst [C, n_seqs] row stride
    uint64_t nbs1;  // new conv state [3*C, n_seqs] row stride
    uint64_t nbr;   // trailing residual [C, n_seqs] row stride
} ggml_metal_kargs_ssm_conv_state_resid;

typedef struct {
    int64_t  d_state;
    int64_t  d_inner;
    int64_t  n_head;
    int64_t  n_group;
    int64_t  n_seq_tokens;
    int64_t  n_seq_tokens_total;
    int64_t  token_offset;
    int64_t  n_seqs;
    int64_t  K;
    uint64_t s_off;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t ns12;
    uint64_t nb13;
    uint64_t nb20;
    uint64_t nb21;
    uint64_t ns21;
    uint64_t nb22;
    int64_t  ne30;
    uint64_t nb31;
    uint64_t nb41;
    uint64_t nb42;
    uint64_t ns42;
    uint64_t nb43;
    uint64_t nb51;
    uint64_t nb52;
    uint64_t ns52;
    uint64_t nb53;
    uint64_t nb0;
} ggml_metal_kargs_ssm_scan;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne20;
    int32_t  ne21;
    int32_t  ne22;
    int32_t  ne23;
    uint64_t nb20;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    int32_t  ns02;
    int32_t  ns12;
    int32_t  ns22;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    uint64_t nb_out; // 0 => snapshots are appended after the attn scores (unfused)
    int32_t  ng1;    // g: floats between the tokens, and between the sequences
    int32_t  ng2;
    int32_t  nbt1;   // b: floats between the tokens, and between the sequences
    int32_t  nbt2;
} ggml_metal_kargs_gated_delta_net;

typedef struct {
    int32_t  ne01; // q heads
    int32_t  ne11; // k heads
    int32_t  ne21; // v heads
    int32_t  ne22; // n_tokens
    int32_t  ne23; // n_seqs
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    uint64_t nb21;
    uint64_t nb22;
    uint64_t nb23;
    uint64_t nb31; // gate strides
    uint64_t nb32;
    uint64_t nb33;
    uint64_t nb41; // beta strides
    uint64_t nb42;
    uint64_t nb43;
    uint64_t nb51; // state strides
    uint64_t nb52;
    uint64_t nb53;
    uint64_t nb61; // record row stride
    int32_t  rec_v; // record offsets (floats)
    int32_t  rec_g;
    int32_t  rec_b;
    int32_t  fused; // 1 => the new base is written to dst_fuse (the recurrent cache)
    int32_t  gates; // 1 => g and beta are raw: g = softplus(g + dt) * a, beta = sigmoid(beta)
    int32_t  n_idx; // rec_idx row: 3, or 3 + 2*K with the replay path and the block's parents (tree verify), + 2 if ragged
    int32_t  ragged; // 1 => the row ends with {tok_off, n_tok}: the tokens of the seq in the one sequence axis of the inputs
    // FC_gdn_deferred_norm: the gated RMS norm of the output heads, sigmoid(z)*((y*scale)*w), made by the last threadgroup
    // of each head (see GGML_METAL_GDN_CNT_SLOTS)
    int32_t  norm_cnt; // the first count of the dispatch's slot
    float    norm_eps;
    uint64_t nbz1;     // z: bytes between heads and between tokens
    uint64_t nbz2;
    uint64_t nbo1;     // the normed output: bytes between heads and between tokens
    uint64_t nbo2;
    int32_t  tree_q;   // 1 => a tree block from the base takes each token's output from its query carried up its path
    // kernel_gated_delta_net_verify (nt_max <= GGML_METAL_GDN_VERIFY_NT_MAX)
    int32_t  nt_max;    // the tokens of a seq its threadgroup memory holds (seqs with more are left to the deferred kernel)
    int32_t  kp_max;    // the pending rows it stages in threadgroup memory (the rest are read from the record)
    // kernel_gated_delta_net_deferred: seqs of at most this many tokens are left to the verify kernel (0: none)
    int32_t  skip_ntok;
} ggml_metal_kargs_gated_delta_net_deferred;

// the most tokens of a seq that kernel_gated_delta_net_verify takes: a lane of a simdgroup keeps a token's path coefficient
#define GGML_METAL_GDN_VERIFY_NT_MAX 32

// the zeroed counts of the deferred GDN's gated norm (the last threadgroup of a head to finish makes it), owned by the
// context: GGML_METAL_GDN_CNT_SLOTS slots of GGML_METAL_GDN_CNT_PER_SLOT counts (seqs x heads), the slot of a dispatch
// its graph node modulo the slots. the last threadgroup zeroes its count again
#define GGML_METAL_GDN_CNT_SLOTS    16
#define GGML_METAL_GDN_CNT_PER_SLOT 4096

// the counts of the K slices of the skinny mat-muls (kernel_mul_mm_sk), one a 32-row tile, after the GDN counts in the
// same context buffer: a dispatch's slot is its graph node modulo the slots, the last threadgroup of a tile zeroes its count
#define GGML_METAL_SK_CNT_BASE     (GGML_METAL_GDN_CNT_SLOTS*GGML_METAL_GDN_CNT_PER_SLOT)
#define GGML_METAL_SK_CNT_SLOTS    32
#define GGML_METAL_SK_CNT_PER_SLOT 64
#define GGML_METAL_CNT_TOTAL       (GGML_METAL_SK_CNT_BASE + GGML_METAL_SK_CNT_SLOTS*GGML_METAL_SK_CNT_PER_SLOT)

// the skinny mixer path's half rows, in the same context buffer after the counts (bytes): the normed streams of a
// hyper-connection mixer (64 tokens of up to GGML_METAL_SK_XH_LD_MAX values), then the silu of its down rows (64 tokens of
// up to GGML_METAL_SK_LO_LD_MAX). Fragments of 16 tokens read whole rows past the last token, never past the region. One
// mixer at a time uses them: each depends on the one before
// (GGML_METAL_SK_XH_ROWS rows each: the token groups' fragments must end within them)
#define GGML_METAL_SK_XH_ROWS    64
#define GGML_METAL_SK_XH_OFFS    (((GGML_METAL_CNT_TOTAL*4 + 255)/256)*256)
#define GGML_METAL_SK_XH_LD_MAX  16384
#define GGML_METAL_SK_LO_OFFS    (GGML_METAL_SK_XH_OFFS + GGML_METAL_SK_XH_ROWS*GGML_METAL_SK_XH_LD_MAX*2)
#define GGML_METAL_SK_LO_LD_MAX  1024
#define GGML_METAL_CTX_BUF_BYTES (GGML_METAL_SK_LO_OFFS + GGML_METAL_SK_XH_ROWS*GGML_METAL_SK_LO_LD_MAX*2)

typedef struct {
    int32_t  C;        // channels
    int32_t  n_tokens;
    int32_t  K;        // history keeps K + 3 columns
    int32_t  n_norm;   // leading heads that get L2-normalized
    float    eps;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb1;      // dst
    uint64_t nb2;
    uint64_t nb_h1;    // history row stride
    int32_t  n_idx;    // rec_idx row: 3, or 3 + 2*K with the replay path and the block's parents (tree verify), + 2 if ragged
    int32_t  ragged;   // 1 => the row ends with {tok_off, n_tok}: the tokens of the seq in the one sequence axis of x
    int32_t  n_seqs;   // rec_idx rows
} ggml_metal_kargs_gdn_conv_deferred;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    int32_t  ne11;
    int32_t  ne12;
    int32_t  ne13;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_solve_tri;

typedef struct {
    int32_t  ne00t;
    int32_t  ne00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne10;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_get_rows;

typedef struct {
    int32_t  nk0;
    int32_t  ne01;
    int32_t  ne02;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne11;
    int32_t  ne12;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_set_rows;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_diag;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    float    sf0;
    float    sf1;
    float    sf2;
    float    sf3;
    float    poffs;
} ggml_metal_kargs_upscale;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  lp0;
    int32_t  lp1;
    int32_t  lp2;
    int32_t  lp3;
} ggml_metal_kargs_pad;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  p0;
    int32_t  p1;
} ggml_metal_kargs_pad_reflect_1d;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int64_t  ne0;
    int64_t  ne1;
    int64_t  ne2;
    int64_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    int32_t  s0;
    int32_t  s1;
    int32_t  s2;
    int32_t  s3;
} ggml_metal_kargs_roll;

typedef struct {
    uint64_t nb1;
    int      dim;
    int      max_period;
} ggml_metal_kargs_timestep_embedding;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    uint64_t nb0;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_tri;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    int32_t  top_k;
} ggml_metal_kargs_argsort;

typedef struct {
    int64_t  ne00;
    int64_t  ne01;
    int64_t  ne02;
    int64_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    int32_t  ne0;
    int32_t  ne1;
    int32_t  ne2;
    int32_t  ne3;
    int32_t  top_k;
    int32_t  len;
} ggml_metal_kargs_argsort_merge;

// Use one threadgroup per FWHT row for folded model widths.
#define GGML_METAL_FWHT_TG_MIN_N 512
#define GGML_METAL_FWHT_TG_NT    256
#define GGML_METAL_FWHT_TG_NT_FALLBACK 128

typedef struct {
    int32_t  ne00;   // number of columns (elements per row)
    int32_t  ne01;   // rows
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb01;   // row stride in src0
    uint64_t nb02;
    uint64_t nb03;
    int32_t  top_k;  // k
    int32_t  chunk;    // columns per chunk of the chunked top-k
    int32_t  n_chunks; // chunks per row of the chunked top-k
} ggml_metal_kargs_top_k;

// widths at or above this use the threadgroup FWHT kernel, one row per threadgroup
// with GGML_METAL_FWHT_TG_NT threads, instead of one row per simdgroup
#define GGML_METAL_FWHT_TG_MIN_N 512
#define GGML_METAL_FWHT_TG_NT    256

typedef struct {
    int32_t  ne01;      // n_tokens
    uint64_t nb01;      // logits row stride
    uint64_t nb1_ids;   // ids row stride
    float    clamp;
    float    bias;
    float    scale;
} ggml_metal_kargs_topk_moe;

typedef struct {
    int32_t  ne00; // n_embd
    int32_t  ne02; // n_tokens
    uint64_t nb02; // bytes between the tokens of the expert outputs (more than their slots when a slot after them is left out)
    int32_t  K;    // with the shared expert (FC_moe_reduce_shexp): the inputs of its gate
    uint64_t nbx1; // the gate input's row stride
    uint64_t nbs1; // the shared expert output's row stride
} ggml_metal_kargs_moe_reduce;

typedef struct {
    int32_t nrows;
    int32_t n_blk;
} ggml_metal_kargs_fwht;

typedef struct {
    int32_t ne00;       // row width
    int32_t n_blk;      // FWHT blocks per row
    float   eps;
    int32_t write_norm; // also store the weighted norm, which has other consumers
} ggml_metal_kargs_rms_norm_fwht;

typedef struct {
    int32_t  nrows;
    int32_t  n_blk;
    int32_t  ne0;   // shape of the CONT source view: CONT copies in source element order, whatever its own shape
    int32_t  ne1;
    int32_t  ne2;
    uint64_t nb0;   // byte strides of the CONT source view
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_fwht_gather;

typedef struct {
    int64_t  ne0;
    float    start;
    float    step;
} ggml_metal_kargs_arange;

typedef struct {
    int64_t val;
} ggml_metal_kargs_memset;

typedef struct {
    int32_t  n_kv;
    int32_t  n_batch;
    int32_t  mask_ne3;
    uint64_t nb1;
    uint64_t nb3;
    uint64_t nbq1;
    uint64_t nbq2;
    uint64_t nbq3;
    uint64_t nbk2;
    uint64_t nbk3;
    uint64_t nbw1;
    uint64_t nbw3;
    uint64_t nbm1;
    uint64_t nbm3;
} ggml_metal_kargs_lightning_indexer;

// GGML_OP_TOP_K_ROWS (ggml_top_k_rows): one threadgroup per group of n_group rows, the picks sorted in threadgroup memory
#define OP_TOP_K_ROWS_N_SORT_MAX 4096
// kernel_top_k_rows_sel: chunks of 1024 picks of a row (65536 picks)
#define OP_TOP_K_ROWS_SEL_CHUNKS 64

typedef struct {
    int32_t  n_kv;
    int32_t  n_group;
    int32_t  n_res;
    int32_t  n_top;
    int32_t  n_pick;
    int32_t  n_blk;
    int32_t  n_extra;
    int32_t  ne1;      // rows of top_k
    int32_t  n_sort;   // power of 2 >= n_group*n_top
    int32_t  out_type; // 0 i32 list, 1 f16 mask, 2 f32 mask
    uint64_t nbt1;     // top_k
    uint64_t nbt2;
    uint64_t nbt3;
    uint64_t nbs1;     // score (f32, contiguous rows)
    uint64_t nbs2;
    uint64_t nbs3;
    uint64_t nbb1;     // blocks (i32, contiguous rows)
    uint64_t nbe1;     // extra (i32, contiguous rows)
    uint64_t nbe2;
    uint64_t nbe3;
    uint64_t nb1;      // dst
    uint64_t nb2;
    uint64_t nb3;
} ggml_metal_kargs_top_k_rows;

typedef struct {
    int32_t  n_kv;
    int32_t  m1;
    int32_t  m2;
    int32_t  m3;
    int32_t  n_top;
    int32_t  n_pick;
    int32_t  n_blk;
    int32_t  n_extra;
    int64_t  n_elems;
    uint64_t nb1;
    uint64_t nb2;
    uint64_t nb3;
    uint64_t nbm1;
    uint64_t nbm2;
    uint64_t nbm3;
    uint64_t nbk0;
    uint64_t nbk1;
    uint64_t nbk2;
    uint64_t nbk3;
    uint64_t nbs0;
    uint64_t nbs1;
    uint64_t nbs2;
    uint64_t nbs3;
    uint64_t nbb0;
    uint64_t nbb1;
    uint64_t nbe0;
    uint64_t nbe1;
    uint64_t nbe2;
    uint64_t nbe3;
} ggml_metal_kargs_top_k_mask;

typedef struct {
    int32_t  n_tokens;
    int32_t  n_iter;
    uint64_t nb_m0;
    uint64_t nb_m1;
    uint64_t nb_s0;
    uint64_t nb_b0;
    uint64_t nb_d0;
    uint64_t nb_d1;
    uint64_t nb_d2;
    float    eps;
} ggml_metal_kargs_dsv4_hc_comb;

typedef struct {
    int32_t  n_embd;
    int32_t  n_tokens;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_x2;
    uint64_t nb_w0;
    uint64_t nb_w1;
    uint64_t nb_w2;
    uint64_t nb_d0;
    uint64_t nb_d1;
    float    scale;
} ggml_metal_kargs_dsv4_hc_pre;

// kernel_hc_pre_mm: columns of a threadgroup, its simdgroups, tokens a chunk keeps in registers, and the silu width
// (the up projection's inputs: a simdgroup's 32 lanes x 8)
#define GGML_METAL_HC_PRE_MM_E   16
#define GGML_METAL_HC_PRE_MM_NSG 8
#define GGML_METAL_HC_PRE_MM_TC  8
#define GGML_METAL_HC_PRE_MM_K   256

// SCALE + UNARY(silu) + MUL_MAT + DSV4_HC_PRE (gated), see GGML_METAL_FUSION_HC_PRE_MM
typedef struct {
    int32_t  n_embd;  // stream width
    int32_t  hc;      // streams
    int32_t  n_li;    // rows of the SCALE (the down rows, then the inject rows)
    float    s_scale; // SCALE
    float    s_bias;
    float    p_scale; // DSV4_HC_PRE
    uint64_t nb_r1;   // SCALE input token stride
    uint64_t nb_s1;   // SCALE output token stride
    uint64_t nb_w1;   // up weight row stride
    uint64_t nb_x1;   // hc_pre x [n_embd, hc, n_t] strides
    uint64_t nb_x2;
    uint64_t nb_d1;   // hc_pre output token stride
    int32_t  nt;      // tokens (kernel_hc_pre_mm_mma; the scalar kernel takes them as a function constant)
    int32_t  nsplit;  // kernel_hc_pre_mm_mma: the SCALE input is the sum of nsplit K slices of the down projection,
    uint64_t nb_rs;   // nb_rs bytes apart (GGML_METAL_FUSION_HC_MIX)
} ggml_metal_kargs_hc_pre_mm;

typedef struct {
    int32_t  n_embd;
    int32_t  n_tokens;
    uint64_t nb_x0;
    uint64_t nb_x1;
    uint64_t nb_r0;
    uint64_t nb_r1;
    uint64_t nb_r2;
    uint64_t nb_p0;
    uint64_t nb_p1;
    uint64_t nb_c0;
    uint64_t nb_c1;
    uint64_t nb_c2;
    uint64_t nb_d0;
    uint64_t nb_d1;
    uint64_t nb_d2;
    int32_t  act;    // 1: post holds the raw weights w, activated as ps*sigmoid(w) + pb (GGML_METAL_FUSION_HC_POST_GATE)
    float    ps;
    float    pb;
} ggml_metal_kargs_dsv4_hc_post;

typedef struct {
    int32_t  ne00;
    int32_t  ne01;
    int32_t  ne02;
    int32_t  ne03;
    uint64_t nb00;
    uint64_t nb01;
    uint64_t nb02;
    uint64_t nb03;
    uint64_t nb10;
    uint64_t nb11;
    uint64_t nb12;
    uint64_t nb13;
} ggml_metal_kargs_count_equal;

typedef struct {
    int32_t  k0;
    int32_t  k1;
    int32_t  s0;
    int32_t  s1;
    int32_t  p0;
    int32_t  p1;
    int64_t  IH;
    int64_t  IW;
    int64_t  OH;
    int64_t  OW;
    int64_t  np;
} ggml_metal_kargs_pool_2d;

typedef struct {
    int32_t  k0;
    int32_t  s0;
    int32_t  p0;
    int64_t  IW;
    int64_t  OW;
    int64_t  np;
} ggml_metal_kargs_pool_1d;

typedef struct {
    int64_t ne00;
    uint64_t nb01;
    int64_t npart;
    int64_t ne01;
} ggml_metal_kargs_argmax;

// GGML_OP_SPEC_TREE
#define GGML_METAL_SPEC_TREE_K_MAX     32
#define GGML_METAL_SPEC_TREE_NODES_MAX 31

typedef struct {
    int32_t  top_k;
    int32_t  n_nodes;
    int32_t  n_cal;
    int32_t  n_rows;
    int32_t  n_out;
    uint64_t nb1;     // lattice row stride
    uint64_t nb2;     // lattice sequence stride
    uint64_t nbd2;    // result sequence stride
    float    cal[12]; // GGML_SPEC_TREE_CAL_MAX
} ggml_metal_kargs_spec_tree;

// GGML_OP_TREE_WALK
#define GGML_METAL_TREE_ROWS_MAX 256

typedef struct {
    int32_t n_rows;
    int32_t n_steps;
    int32_t cnt_a;
    int32_t cnt_m;
    int32_t sentinel;
    int32_t off;
    int32_t s_row;
    int32_t s_step;
    int32_t H;
    int32_t has_tv;
    int32_t has_hv;
    int32_t has_base;
    int64_t n_base;   // elements of base
    int32_t step0;
    int32_t step_inc;
    int32_t d_mul;
    int32_t e_mul;
    int32_t tv_add;
    int32_t h_add;
    int32_t has_phase;
} ggml_metal_kargs_tree_walk;

// GGML_OP_TREE_MASK
typedef struct {
    int32_t n_rows;
    int32_t d_a;
    int32_t d_m;
    int32_t has_phase;
    int64_t n_cols;
    int64_t n_mask_rows; // ne1*ne2*ne3
} ggml_metal_kargs_tree_mask;

// GGML_OP_NGRAM_HASH
typedef struct {
    int32_t n_gram;
    int32_t n_heads;
    int32_t per_gram;
    int32_t eos;
    int64_t n_tokens;
} ggml_metal_kargs_ngram_hash;

// GGML_OP_SPEC_ACCEPT
#define GGML_METAL_SPEC_ACCEPT_K1_MAX 64

typedef struct {
    int32_t  mode;
    int32_t  k1;
    int32_t  nb;
    int32_t  mask_token;
    int32_t  n_seq;
    int32_t  n_sec;   // POS: position sections
    int32_t  has_d;   // MASK: over cell lists
    int32_t  n_tree;  // rows of the tree (the walk stays within them)
    int32_t  sliced;  // MASK: a slice a sequence (cell lists, or a KV stream a sequence)
    int32_t  n_cells; // MASK: cells a KV stream (0: one stream)
    int64_t  n_kv;    // MASK: mask columns
    int64_t  n_rows_a; // MASK: mask rows (ne[1])
    uint64_t nba0;    // MASK: mask strides
    uint64_t nba1;
    uint64_t nba3;
    uint64_t nbd0;    // MASK: cell list strides
    uint64_t nbd1;
} ggml_metal_kargs_spec_accept;

typedef struct {
    uint32_t points;
    uint32_t samples;
    uint32_t lanes;
    float minimum;
} ggml_metal_kargs_farthest_point_sample;

typedef struct {
    int64_t  np;
} ggml_metal_kargs_opt_step_adamw;

typedef struct {
    int64_t  np;
} ggml_metal_kargs_opt_step_sgd;

typedef struct {
    int64_t ne;
} ggml_metal_kargs_silu_back;

typedef struct {
    int32_t H;           // hidden size
    int32_t N;           // batch (columns)
    int32_t prev_row;    // elements per column of the previous state: H, or 2H when masked
    int32_t c_base;      // where c starts inside a previous-state column
    int32_t mask_stride; // 0 broadcasts a single mask entry over every column
} ggml_metal_kargs_lstm_cell;


typedef struct {
    int32_t n_dur;       // entries in the duration table
    int32_t blank_id;
    int32_t max_symbols; // symbols allowed at one encoder frame
    int32_t rnnt;        // 1 = no duration head, advance one frame
} ggml_metal_kargs_tdt_step;


typedef struct {
    int32_t L;
    int32_t C;
    int32_t B;
    int32_t K;
    int32_t dilation;
    int32_t has_bias;
    int32_t causal;   // 0 = symmetric edge-clamp (vector_estimator), 1 = causal-left (vocoder)
    int32_t seg_len;  // 0 = one segment of L, else clamp inside each seg_len window
    int32_t sxt;
    int32_t sxc;
    int32_t syt;
    int32_t syc;
} ggml_metal_kargs_conv_1d_dw_direct;


typedef struct {
    int32_t L;
    int32_t C;
    int32_t B;
    int32_t K;
    int32_t dilation;
    int32_t has_bias;
    int32_t causal;
    int32_t seg_len;
    int32_t sxt;
    int32_t sxc;
    int32_t syt;
    int32_t syc;
    float   eps;
} ggml_metal_kargs_conv_1d_dw_direct_norm_channel;


typedef struct {
    int32_t L;
    int32_t C;
    int32_t B;
    float   eps;
    // Per-axis element strides for x and y.  Lets the same kernel handle
    // both [T, C] (sxt=1, sxc=L) and [C, T] (sxt=C, sxc=1) layouts.
    int32_t sxt;  // x stride per time step (in elements)
    int32_t sxc;  // x stride per channel  (in elements)
    int32_t syt;  // y stride per time step (in elements)
    int32_t syc;  // y stride per channel  (in elements)
} ggml_metal_kargs_norm_channel;


typedef struct {
    int32_t L;
    int32_t C;
    int32_t B;
    int32_t sxt;
    int32_t sxc;
    int32_t syt;
    int32_t syc;
    int32_t srt;
    int32_t src;
} ggml_metal_kargs_scale_residual;


typedef struct {
    int32_t L;
    int32_t C;
    int32_t B;
    int32_t sxt;
    int32_t sxc;
    int32_t syt;
    int32_t syc;
} ggml_metal_kargs_bias_gelu;


typedef struct {
    int32_t L_in;
    int32_t L_out;
    int32_t C;
    int32_t pad_left;
    int32_t sxt;
    int32_t sxc;
    int32_t syt;
    int32_t syc;
} ggml_metal_kargs_pad_replicate_1d;


// GGML_METAL_FUSION_HC_POST_NORM: the norm of the combine rows, xn = d*rsqrt(mean(d^2) + eps)*w, besides the combine args
typedef struct {
    float    eps;
    uint64_t nb_w1; // stream stride of the [n_embd, hc] weight
    uint64_t nb_n0; // xn strides
    uint64_t nb_n1;
    uint64_t nb_n2;
    int32_t  xh_ld; // FC_HC_POST_NORM + 0: xn as half rows of xh_ld values a token (the skinny mixer down's input)
} ggml_metal_kargs_hc_post_norm;

// GGML_METAL_FUSION_SHEXP_GATE: dst = moe + sh*sigmoid(dot(w, x)) per token
typedef struct {
    int32_t  K;    // inputs of the gate
    int32_t  N;    // outputs of the shared expert
    uint64_t nbx1; // token strides of x, sh, moe and dst
    uint64_t nbs1;
    uint64_t nbm1;
    uint64_t nb1;
} ggml_metal_kargs_shexp_gate;

// Channels one thread holds in registers between the depthwise taps and the layer-norm reduction.
#define GGML_METAL_DW_LN_MAX_PER_THREAD 8
#define GGML_METAL_NORM_CHANNEL_MAX_SIMDGROUPS 8

#endif // GGML_METAL_IMPL
