#include "common.h"
#include "dequantize.h"
#include "fa_common.metal"

// TODO: this is quite ugly. in the future these types will be hardcoded in the kernel, but for now keep them as
//       template to be able to explore different combinations

#define FA_TYPES \
    half,   half4,     simdgroup_half8x8,  \
    half,   half4x4,   simdgroup_half8x8,  \
    half,   half4x4,   simdgroup_half8x8,  \
    float,             simdgroup_float8x8, \
    float,  float2,    simdgroup_float8x8, \
    float,  float4,    simdgroup_float8x8
    //half,   half4,     simdgroup_half8x8

#define FA_TYPES_BF \
    bfloat, bfloat4,   simdgroup_bfloat8x8, \
    bfloat, bfloat4x4, simdgroup_bfloat8x8, \
    bfloat, bfloat4x4, simdgroup_bfloat8x8, \
    float,             simdgroup_float8x8,  \
    float,  float2,    simdgroup_float8x8,  \
    half,   half4,     simdgroup_half8x8
    //float,  float4,    simdgroup_float8x8

#define FA_TYPES_F32 \
    half,   half4,     simdgroup_half8x8,  \
    float,  float4x4,  simdgroup_float8x8, \
    float,  float4x4,  simdgroup_float8x8, \
    float,             simdgroup_float8x8, \
    float,  float2,    simdgroup_float8x8, \
    float,  float4,    simdgroup_float8x8
    //half,   half4,     simdgroup_half8x8

typedef decltype(kernel_flash_attn_ext<FA_TYPES, half4x4, 1, dequantize_f16, half4x4, 1, dequantize_f16, 64, 64>) flash_attn_ext_t;

template [[host_name("kernel_flash_attn_ext_f16_dk32_dv32"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  32,  32>;
template [[host_name("kernel_flash_attn_ext_f16_dk40_dv40"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  40,  40>;
template [[host_name("kernel_flash_attn_ext_f16_dk48_dv48"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  48,  48>;
template [[host_name("kernel_flash_attn_ext_f16_dk64_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  64,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk72_dv72"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  72,  72>;
template [[host_name("kernel_flash_attn_ext_f16_dk80_dv80"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  80,  80>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv96"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  96>;
template [[host_name("kernel_flash_attn_ext_f16_dk96_dv64"  )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  96,  64>;
template [[host_name("kernel_flash_attn_ext_f16_dk112_dv112")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  112, 112>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk128_dv96" )]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  128, 96>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv192")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 192>;
template [[host_name("kernel_flash_attn_ext_f16_dk192_dv128")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  192, 128>;
template [[host_name("kernel_flash_attn_ext_f16_dk256_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  256, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk320_dv256")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  320, 256>;
template [[host_name("kernel_flash_attn_ext_f16_dk512_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  512, 512>;
template [[host_name("kernel_flash_attn_ext_f16_dk576_dv512")]]  kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES,    half4x4,    1, dequantize_f16,  half4x4,    1, dequantize_f16,  576, 512>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_flash_attn_ext_bf16_dk32_dv32"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 32,  32>;
template [[host_name("kernel_flash_attn_ext_bf16_dk40_dv40"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 40,  40>;
template [[host_name("kernel_flash_attn_ext_bf16_dk48_dv48"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 48,  48>;
template [[host_name("kernel_flash_attn_ext_bf16_dk64_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 64,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk72_dv72"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 72,  72>;
template [[host_name("kernel_flash_attn_ext_bf16_dk80_dv80"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 80,  80>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv96"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk96_dv64"  )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 96,  64>;
template [[host_name("kernel_flash_attn_ext_bf16_dk112_dv112")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 112, 112>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk128_dv96" )]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 128, 96>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv192")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 192>;
template [[host_name("kernel_flash_attn_ext_bf16_dk192_dv128")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 192, 128>;
template [[host_name("kernel_flash_attn_ext_bf16_dk256_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 256, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk320_dv256")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 320, 256>;
template [[host_name("kernel_flash_attn_ext_bf16_dk512_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 512, 512>;
template [[host_name("kernel_flash_attn_ext_bf16_dk576_dv512")]] kernel flash_attn_ext_t kernel_flash_attn_ext<FA_TYPES_BF, bfloat4x4,  1, dequantize_bf16, bfloat4x4,  1, dequantize_bf16, 576, 512>;
#endif

#undef FA_TYPES
#undef FA_TYPES_BF
#undef FA_TYPES_F32

// prefill flash attention with F16 K/V for long KV, laid out like mul_mm: a threadgroup of 8 simdgroups takes 32
// query rows. Per KV tile of BK rows each simdgroup computes a 16x16 block of S = Q*K^T (Q staged as half in
// threadgroup memory, K read from device memory), the online softmax runs on S in threadgroup memory (4 rows per
// simdgroup), then each simdgroup adds P*V into its own 32-row x D/8-column slice of O, kept in registers.
// Needs ne11 % BK == 0; no mask block skipping, sinks, ALiBi or softcap
template<short D, short BK>
kernel void kernel_flash_attn_ext_tb(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        threadgroup  half * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = 8;
    constexpr short BQ  = 32;
    constexpr short LQ  = D + 8;   // row stride of the staged Q (halfs)
    constexpr short LS  = BK + 4;  // row stride of S (floats)
    constexpr short D8  = D/8;
    constexpr short OC  = D/NSG;   // O columns per simdgroup
    constexpr short OC8 = OC/8;
    constexpr short BK8 = BK/8;
    constexpr short NCB = BK/16;   // 16-column S blocks
    constexpr short NRB = BQ/16;   // 16-row S blocks
    static_assert(NCB*NRB == NSG, "S blocks must match the simdgroups");

    const int   iq1 = tgpig[0]*BQ;
    const short iq2 = tgpig[1];
    const short iq3 = tgpig[2];

    const short ikv2 = iq2/(args.ne02/args.ne_12_2);
    const short ikv3 = iq3/(args.ne03/args.ne_12_3);

    device const half * pk = (device const half *) (k + ikv2*args.nb12 + ikv3*args.nb13);
    device const half * pv = (device const half *) (v + ikv2*args.nb22 + ikv3*args.nb23);

    threadgroup half  * sq   = shmem;
    threadgroup float * ss   = (threadgroup float *) (shmem + BQ*LQ);
    threadgroup float * sfac = ss + BQ*LS;

    const short tid = sgitg*32 + tiisg;

    const short qid = tiisg/4;
    const short fm  = (qid & 4) + ((tiisg/2) % 4);
    const short fn  = (qid & 2)*2 + (tiisg % 2)*2;

    for (short e = tid; e < BQ*D/4; e += 32*NSG) {
        const short r  = e/(D/4);
        const short c4 = e%(D/4);
        half4 x = 0;
        if (iq1 + r < args.ne01) {
            x = (half4) ((device const float4 *) (q + (iq1 + r)*args.nb01 + iq2*args.nb02 + iq3*args.nb03))[c4];
        }
        *((threadgroup half4 *) (sq + r*LQ) + c4) = x;
    }

    // S block of this simdgroup
    const short sr = 16*(sgitg/NCB);
    const short sc = 16*(sgitg%NCB);

    // softmax rows of this simdgroup
    constexpr short RS = BQ/NSG;
    float M[RS];
    float S[RS];
    FOR_UNROLL (short j = 0; j < RS; ++j) {
        M[j] = -FLT_MAX/2;
        S[j] = 0.0f;
    }

    // O slice of this simdgroup: all BQ rows, columns OC*sgitg ...
    simdgroup_float8x8 lo[BQ/8][OC8];
    FOR_UNROLL (short rb = 0; rb < BQ/8; ++rb) {
        FOR_UNROLL (short cb = 0; cb < OC8; ++cb) {
            lo[rb][cb] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    device const half * pmask = (device const half *) (mask + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int ic = 0; ic < args.ne11; ic += BK) {
        {
            // S = Q*K^T, 16x16 per simdgroup
            simdgroup_float8x8 ms[2][2];
            FOR_UNROLL (short a = 0; a < 2; ++a) {
                FOR_UNROLL (short b = 0; b < 2; ++b) {
                    ms[a][b] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }
            }
            device const half * pk0 = pk + (int64_t) (ic + sc)*args.ns10;
            FOR_UNROLL (short i = 0; i < D8; ++i) {
                simdgroup_half8x8 mk0, mk1;
                simdgroup_half8x8 mq0, mq1;
                simdgroup_load(mq0, sq + (sr + 0)*LQ + 8*i, LQ);
                simdgroup_load(mq1, sq + (sr + 8)*LQ + 8*i, LQ);
                simdgroup_load(mk0, pk0 + 8*i,                 args.ns10, 0, true);
                simdgroup_load(mk1, pk0 + 8*args.ns10 + 8*i,   args.ns10, 0, true);
                simdgroup_multiply_accumulate(ms[0][0], mq0, mk0, ms[0][0]);
                simdgroup_multiply_accumulate(ms[0][1], mq0, mk1, ms[0][1]);
                simdgroup_multiply_accumulate(ms[1][0], mq1, mk0, ms[1][0]);
                simdgroup_multiply_accumulate(ms[1][1], mq1, mk1, ms[1][1]);
            }
            FOR_UNROLL (short a = 0; a < 2; ++a) {
                FOR_UNROLL (short b = 0; b < 2; ++b) {
                    simdgroup_store(ms[a][b], ss + (sr + 8*a)*LS + sc + 8*b, LS);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax in base 2, RS rows per simdgroup, BK/32 columns per thread
        FOR_UNROLL (short j = 0; j < RS; ++j) {
            const short r = RS*sgitg + j;
            const int row = iq1 + r;
            float s[BK/32];
            float mmax = -FLT_MAX/2;
            FOR_UNROLL (short t = 0; t < BK/32; ++t) {
                const short c = 32*t + tiisg;
                const float mk = row < args.ne31 ? (float) pmask[(int64_t) row*(args.nb31/2) + ic + c] : 0.0f;
                s[t] = (ss[r*LS + c]*args.scale + mk)*M_LOG2E_F;
                mmax = max(mmax, s[t]);
            }
            mmax = simd_max(mmax);
            const float mnew = max(M[j], mmax);
            const float fac  = exp2(M[j] - mnew);
            float rsum = 0.0f;
            FOR_UNROLL (short t = 0; t < BK/32; ++t) {
                const float p = exp2(s[t] - mnew);
                ss[r*LS + 32*t + tiisg] = p;
                rsum += p;
            }
            rsum = simd_sum(rsum);
            S[j] = S[j]*fac + rsum;
            M[j] = mnew;
            if (tiisg == 0) {
                sfac[r] = fac;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = O*fac + P*V on this simdgroup's columns
        FOR_UNROLL (short rb = 0; rb < BQ/8; ++rb) {
            const float fac = sfac[8*rb + fm];
            FOR_UNROLL (short cb = 0; cb < OC8; ++cb) {
                thread auto & el = lo[rb][cb].thread_elements();
                el[0] *= fac;
                el[1] *= fac;
            }
        }

        device const half * pv0 = pv + (int64_t) ic*args.ns20 + OC*sgitg;
        FOR_UNROLL (short kb = 0; kb < BK8; ++kb) {
            simdgroup_float8x8 mp[BQ/8];
            FOR_UNROLL (short rb = 0; rb < BQ/8; ++rb) {
                simdgroup_load(mp[rb], ss + 8*rb*LS + 8*kb, LS);
            }
            FOR_UNROLL (short cb = 0; cb < OC8; ++cb) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, pv0 + (int64_t) 8*kb*args.ns20 + 8*cb, args.ns20);
                FOR_UNROLL (short rb = 0; rb < BQ/8; ++rb) {
                    simdgroup_multiply_accumulate(lo[rb][cb], mp[rb], mv, lo[rb][cb]);
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tiisg == 0) {
        FOR_UNROLL (short j = 0; j < RS; ++j) {
            sfac[RS*sgitg + j] = S[j] == 0.0f ? 0.0f : 1.0f/S[j];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short rb = 0; rb < BQ/8; ++rb) {
        const int row = iq1 + 8*rb + fm;
        if (row >= args.ne01) {
            continue;
        }
        const float inv = sfac[8*rb + fm];
        device float * d = (device float *) dst + ((int64_t) iq3*args.ne2*args.ne1 + iq2 + (int64_t) row*args.ne1)*D + OC*sgitg;
        FOR_UNROLL (short cb = 0; cb < OC8; ++cb) {
            thread auto & el = lo[rb][cb].thread_elements();
            *((device float2 *) (d + 8*cb + fn)) = float2(el[0], el[1])*inv;
        }
    }
}

typedef decltype(kernel_flash_attn_ext_tb<256, 64>) flash_attn_ext_tb_t;

template [[host_name("kernel_flash_attn_ext_tb_f16_dk256_bk64")]] kernel flash_attn_ext_tb_t kernel_flash_attn_ext_tb<256, 64>;

// FA over kv_rows lists shared by the NRT query rows of a slice (ggml_flash_attn_ext_rows with lists of ggml_top_k_rows
// for n_group > 1), on simdgroup matrices for the GPUs without the tensor API. a threadgroup takes the 8 query heads of
// one KV head for every query row of the slice: these M = NRT*8 fused rows (row j, head h at 8*j + h) share each K/V
// row of the list, which a step gathers once for all of them into threadgroup memory, the K rows for Q*K^T and then
// the V rows in their place for P*V (the vec kernel reads a list once per query row and head group). simdgroup s keeps
// the queries of fused rows 8s..8s+7 (query row s and its heads) in registers and runs their scores and softmax in
// registers, and holds the columns DV/NSG*s.. of O for all M rows. the steps whose cells are all padding (-1) are skipped:
// a list has its live entries first and the padding last, but entries of dead picks and cells out of range are -1 inside
// the live part too (ggml_top_k_rows). the output is normalized here
// grid: (1, KV heads, slices), NRT simdgroups
template<short DK, short DV, short NRT, short C>
kernel void kernel_flash_attn_ext_rows_sg(
        constant ggml_metal_kargs_flash_attn_ext_rows_sg & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * rows,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short GQA = OP_FLASH_ATTN_EXT_ROWS_SG_GQA;
    constexpr short M   = NRT*GQA;
    constexpr short NSG = NRT;           // a simdgroup per query row: its 8 heads are the rows of one 8x8 matrix
    constexpr short NT  = 32*NSG;
    constexpr short DS  = DK > DV ? DK : DV;
    constexpr short DK8 = DK/8;
    constexpr short C8  = C/8;
    constexpr short OC  = DV/NSG;        // O columns of a simdgroup
    constexpr short OC8 = OC/8;
    constexpr short NGK = C*(DK/8)/NT;   // 16-byte K loads of a thread a step
    constexpr short NGV = C*(DV/8)/NT;
    constexpr short NB  = 4;             // loads in flight per thread while gathering

    static_assert(C == 32, "a step has a cell per lane");
    static_assert(OC % 8 == 0, "the O columns split over the simdgroups in 8-column blocks");
    static_assert(C*(DK/8) % NT == 0 && C*(DV/8) % NT == 0, "a step's rows split evenly over the threads");
    static_assert(NGK % NB == 0 && NGV % NB == 0, "");

    const int ikv = tgpig[1];
    const int iq3 = tgpig[2];

    threadgroup half  * sk = (threadgroup half  *) shmem;        // [C, DS]  the step's K rows, then its V rows
    threadgroup half  * sp = sk + C*DS;                           // [M, C]   probabilities
    threadgroup half  * sm = sp + M*C;                            // [NRT, C] masks of the step
    threadgroup float * sr = (threadgroup float *) (sm + NRT*C);  // [M]      per-row scale of O, at the end 1/S
    threadgroup atomic_int * sf = (threadgroup atomic_int *) (sr + M); // [1] last step (ic0 + 1) that rescaled O

    // an 8x8 simdgroup matrix gives lane tiisg the elements (fm, fn) and (fm, fn + 1)
    const short fm = (tiisg/4 & 4) + (tiisg/2)%4;
    const short fn = (tiisg/4 & 2)*2 + (tiisg%2)*2;

    // the queries of query row sgitg for the heads of KV head ikv, the scale folded in
    simdgroup_half8x8 mq[DK8];
    {
        device const float * pq = (device const float *) (q + sgitg*args.nb01 + (ikv*GQA)*args.nb02 + iq3*args.nb03);

        FOR_UNROLL (short i = 0; i < DK8; ++i) {
            simdgroup_float8x8 t;
            simdgroup_load(t, pq + 8*i, args.nb02/sizeof(float));

            thread auto & et = t.thread_elements();
            thread auto & eq = mq[i].thread_elements();
            eq[0] = (half) (et[0]*args.scale);
            eq[1] = (half) (et[1]*args.scale);
        }
    }

    // the O columns of this simdgroup for all M rows (row block rb: query row rb)
    simdgroup_float8x8 lo[NRT][OC8];
    FOR_UNROLL (short rb = 0; rb < NRT; ++rb) {
        FOR_UNROLL (short cb = 0; cb < OC8; ++cb) {
            lo[rb][cb] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    // the softmax state of the fused row 8*sgitg + fm
    float Mr = -FLT_MAX/2;
    float Sr = 0.0f;

    if (tiitg == 0) {
        atomic_store_explicit(sf, 0, memory_order_relaxed);
    }

    device const int  * list = (device const int *) rows + (int64_t) (iq3%args.ne33)*args.ne11;
    device const char * pm   = mask + (iq3%args.ne33)*args.nb33;

    k += ikv*args.nb12;
    v += ikv*args.nb22;

    const int n_steps = args.ne11/C;

    for (int ic0 = 0; ic0 < n_steps; ++ic0) {
        // the readers of the previous step's masks, stage and probabilities are done
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // skip the steps of padding, 4 at a time (a lane reads 4 entries), and end at the list's end: every simdgroup
        // reads the same entries, so they all take the same steps
        {
            bool live = false;
            while (ic0 < n_steps) {
                const int  i = ic0*C + 4*tiisg;
                const int4 x = i < args.ne11 ? *((device const int4 *) (list + i)) : int4(-1);

                const uint bits = (uint) (simd_vote::vote_t) simd_ballot(any(x >= 0));
                if (bits != 0) {
                    ic0 += ctz(bits)/(C/4);
                    live = true;
                    break;
                }
                ic0 += 4;
            }
            if (!live) {
                break;
            }
        }

        const int ic = ic0*C;

        for (int i = tiitg; i < NRT*C; i += NT) {
            sm[i] = ((device const half *) (pm + (i/C)*args.nb31))[ic + i%C];
        }

        // the K rows, 16 bytes a thread, NB loads in flight; padding (-1) gathers zeros
        FOR_UNROLL (short g0 = 0; g0 < NGK; g0 += NB) {
            int   cg[NB];
            uint4 xg[NB];

            FOR_UNROLL (short g = 0; g < NB; ++g) {
                cg[g] = list[ic + ((g0 + g)*NT + tiitg)/(DK/8)];
            }
            FOR_UNROLL (short g = 0; g < NB; ++g) {
                xg[g] = cg[g] >= 0 ? ((device const uint4 *) (k + (uint64_t) cg[g]*args.nb11))[((g0 + g)*NT + tiitg)%(DK/8)] : uint4(0);
            }
            FOR_UNROLL (short g = 0; g < NB; ++g) {
                *((threadgroup uint4 *) (sk + (((g0 + g)*NT + tiitg)/(DK/8))*DS) + ((g0 + g)*NT + tiitg)%(DK/8)) = xg[g];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q*K^T for the 8 rows of this simdgroup and the C cells
        simdgroup_float8x8 ms[C8];
        FOR_UNROLL (short cb = 0; cb < C8; ++cb) {
            ms[cb] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }

        FOR_UNROLL (short i = 0; i < DK8; ++i) {
            FOR_UNROLL (short cb = 0; cb < C8; ++cb) {
                simdgroup_half8x8 mk;
                simdgroup_load(mk, sk + 8*cb*DS + 8*i, DS, 0, true);
                simdgroup_multiply_accumulate(ms[cb], mq[i], mk, ms[cb]);
            }
        }

        // online softmax of row fm: the 4 lanes of a row differ in bits 0 and 3 of tiisg
        {
            float s[2*C8];
            float m = Mr;

            FOR_UNROLL (short cb = 0; cb < C8; ++cb) {
                thread auto & es = ms[cb].thread_elements();
                const half2 mk = *((threadgroup const half2 *) (sm + sgitg*C + 8*cb + fn));

                s[2*cb + 0] = es[0] + (float) mk[0];
                s[2*cb + 1] = es[1] + (float) mk[1];

                m = max(m, max(s[2*cb + 0], s[2*cb + 1]));
            }

            m = max(m, simd_shuffle_xor(m, 1));
            m = max(m, simd_shuffle_xor(m, 8));

            // lazy rescaling, as in kernel_flash_attn_ext_rows_tensor
            float fac = 1.0f;
            if (m > Mr + 8.0f) {
                fac = exp(Mr - m);
                Mr  = m;
            }

            float sum = 0.0f;

            FOR_UNROLL (short cb = 0; cb < C8; ++cb) {
                // the sum uses the same rounded values as P*V
                const half2 p = half2(exp(s[2*cb + 0] - Mr), exp(s[2*cb + 1] - Mr));

                *((threadgroup half2 *) (sp + (8*sgitg + fm)*C + 8*cb + fn)) = p;

                sum += (float) p[0] + (float) p[1];
            }

            sum += simd_shuffle_xor(sum, 1);
            sum += simd_shuffle_xor(sum, 8);

            Sr = Sr*fac + sum;

            if ((tiisg & 9) == 0) {
                sr[8*sgitg + fm] = fac;
            }
            // every simdgroup that rescaled stores the same value
            if (simd_any(fac != 1.0f) && tiisg == 0) {
                atomic_store_explicit(sf, ic0 + 1, memory_order_relaxed);
            }
        }

        // every simdgroup is done with the K rows
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // the V rows in their place
        FOR_UNROLL (short g0 = 0; g0 < NGV; g0 += NB) {
            int   cg[NB];
            uint4 xg[NB];

            FOR_UNROLL (short g = 0; g < NB; ++g) {
                cg[g] = list[ic + ((g0 + g)*NT + tiitg)/(DV/8)];
            }
            FOR_UNROLL (short g = 0; g < NB; ++g) {
                xg[g] = cg[g] >= 0 ? ((device const uint4 *) (v + (uint64_t) cg[g]*args.nb21))[((g0 + g)*NT + tiitg)%(DV/8)] : uint4(0);
            }
            FOR_UNROLL (short g = 0; g < NB; ++g) {
                *((threadgroup uint4 *) (sk + (((g0 + g)*NT + tiitg)/(DV/8))*DS) + ((g0 + g)*NT + tiitg)%(DV/8)) = xg[g];
            }
        }

        // the probabilities, the row scales and the V rows are written
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = O*fac + P*V on the columns of this simdgroup
        if (atomic_load_explicit(sf, memory_order_relaxed) == ic0 + 1) {
            FOR_UNROLL (short rb = 0; rb < NRT; ++rb) {
                const float f = sr[8*rb + fm];

                FOR_UNROLL (short cb = 0; cb < OC8; ++cb) {
                    thread auto & el = lo[rb][cb].thread_elements();
                    el[0] *= f;
                    el[1] *= f;
                }
            }
        }

        FOR_UNROLL (short kb = 0; kb < C8; ++kb) {
            simdgroup_half8x8 mp[NRT];

            FOR_UNROLL (short rb = 0; rb < NRT; ++rb) {
                simdgroup_load(mp[rb], sp + 8*rb*C + 8*kb, C);
            }

            FOR_UNROLL (short cb = 0; cb < OC8; ++cb) {
                simdgroup_half8x8 mv;
                simdgroup_load(mv, sk + 8*kb*DS + OC*sgitg + 8*cb, DS);

                FOR_UNROLL (short rb = 0; rb < NRT; ++rb) {
                    simdgroup_multiply_accumulate(lo[rb][cb], mp[rb], mv, lo[rb][cb]);
                }
            }
        }
    }

    // 1/S of the rows of this simdgroup, for the stores of every simdgroup
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if ((tiisg & 9) == 0) {
        sr[8*sgitg + fm] = Sr == 0.0f ? 0.0f : 1.0f/Sr;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short rb = 0; rb < NRT; ++rb) {
        // fused row 8*rb + fm: query row rb, head ikv*GQA + fm
        const int64_t row = ((int64_t) iq3*args.ne01 + rb)*args.ne02 + ikv*GQA + fm;

        const float inv = sr[8*rb + fm];

        device float * pd = (device float *) dst + row*DV + OC*sgitg;

        FOR_UNROLL (short cb = 0; cb < OC8; ++cb) {
            thread auto & el = lo[rb][cb].thread_elements();

            *((device float2 *) (pd + 8*cb + fn)) = float2(el[0], el[1])*inv;
        }
    }
}

#define DK_SG OP_FLASH_ATTN_EXT_ROWS_SG_DK

static_assert(DK_SG == 256, "the host names of kernel_flash_attn_ext_rows_sg say dk256_dv256");

typedef decltype(kernel_flash_attn_ext_rows_sg<DK_SG, DK_SG, 8, OP_FLASH_ATTN_EXT_ROWS_SG_C>) flash_attn_ext_rows_sg_t;

template [[host_name("kernel_flash_attn_ext_rows_sg_f16_dk256_dv256_r2")]] kernel flash_attn_ext_rows_sg_t kernel_flash_attn_ext_rows_sg<DK_SG, DK_SG, 2, OP_FLASH_ATTN_EXT_ROWS_SG_C>;
template [[host_name("kernel_flash_attn_ext_rows_sg_f16_dk256_dv256_r4")]] kernel flash_attn_ext_rows_sg_t kernel_flash_attn_ext_rows_sg<DK_SG, DK_SG, 4, OP_FLASH_ATTN_EXT_ROWS_SG_C>;
template [[host_name("kernel_flash_attn_ext_rows_sg_f16_dk256_dv256_r8")]] kernel flash_attn_ext_rows_sg_t kernel_flash_attn_ext_rows_sg<DK_SG, DK_SG, 8, OP_FLASH_ATTN_EXT_ROWS_SG_C>;

#undef DK_SG
