#include "common.h"
#include "dequantize.h"

constant short FC_mul_mv_mma_nsg  [[function_constant(FC_MUL_MV_MMA + 0)]];
constant short FC_mul_mv_mma_ne12 [[function_constant(FC_MUL_MV_MMA + 1)]];
constant short FC_mul_mv_mma_r2   [[function_constant(FC_MUL_MV_MMA + 2)]];
constant short FC_mul_mv_mma_r3   [[function_constant(FC_MUL_MV_MMA + 3)]];
constant int   FC_mul_mv_mma_ne00 [[function_constant(FC_MUL_MV_MMA + 4)]];
constant bool  FC_mul_mv_mma_add  [[function_constant(FC_MUL_MV_MMA + 5)]];
constant bool  FC_mul_mv_mma_id   [[function_constant(FC_MUL_MV_MMA + 6)]];
// K slices over the grid z dimension (one batch only): slice z sums its share of the K steps into dst + z*ne0*ne1, see
// ggml_metal_op_mul_mat_mma_nsplit (the kernel_mul_mv_mma_blk and kernel_mul_mv_mma_gen kernels)
constant short FC_mul_mv_mma_nsplit [[function_constant(FC_MUL_MV_MMA + 7)]];
// SWIGLU of src1 (GGML_METAL_FUSION_GLU_MUL_MAT, kernel_mul_mv_mma_blk): a src1 row holds the gate values, then the up
// values ne00 on, and the kernel multiplies by silu(gate)*up, made as it loads them
constant bool  FC_mul_mv_mma_glu  [[function_constant(FC_MUL_MV_MMA + 8)]];

// the K steps [k0, k1) of the slice of this threadgroup out of nk, and its dst: the slices write their partial sums
// one after the other
inline int2 mul_mv_mma_split_range(int nk, uint3 tgpig, constant ggml_metal_kargs_mul_mv_ext & args, device char * thread & dst) {
    if (FC_mul_mv_mma_nsplit <= 1) {
        return int2(0, nk);
    }

    dst += (uint64_t) tgpig.z*args.ne0*args.ne1*sizeof(float);

    return int2((int) (tgpig.z*nk)/FC_mul_mv_mma_nsplit, (int) ((tgpig.z + 1)*nk)/FC_mul_mv_mma_nsplit);
}

// a lane of a few-row MMA tile: A fragment row fm, B fragment columns fn and fn + 1
// with FC_mul_mv_mma_id (MUL_MAT_ID) the src1 columns are the (token, slot) pairs of a group of one expert (see mmid_grp),
// and i11, i1m are the token and slot of the pair of the threadgroup
struct mul_mv_mma_tile {
    short    fm;
    short    fn;
    int      i01;
    int      i11;
    int      i1m;
    uint64_t offset0;
    uint64_t offset1;
    mmid_grp g;
};

// the A fragment row and the first B fragment column that lane l holds in an 8x8 simdgroup matrix
inline short mul_mv_mma_lane_fm(ushort l) { return ((l/4) & 4) + ((l/2) % 4); }
inline short mul_mv_mma_lane_fn(ushort l) { return ((l/4) & 2)*2 + (l % 2)*2; }

template<short NT, short RT>
inline mul_mv_mma_tile mul_mv_mma_tile_init(constant ggml_metal_kargs_mul_mv_ext & args, device const char * src2, uint3 tgpig, ushort tiisg) {
    mul_mv_mma_tile tile;
    tile.fm  = mul_mv_mma_lane_fm(tiisg);
    tile.fn  = mul_mv_mma_lane_fn(tiisg);
    tile.i01 = tgpig.x*(8*NT);

    if (FC_mul_mv_mma_id) {
        tile.g   = mmid_grp_init<8*RT>(src2, args.nbi1, args.nei0, args.nei1, tgpig.z, tiisg);
        tile.i11 = tgpig.z/args.nei0;
        tile.i1m = tgpig.z%args.nei0;

        tile.offset0 = (uint64_t) max(tile.g.ex, 0)*args.nb02;
        tile.offset1 = 0;

        return tile;
    }

    tile.i11 = tgpig.y*(8*RT);
    tile.i1m = FC_mul_mv_mma_nsplit > 1 ? 0 : tgpig.z;

    const int i12 = tile.i1m%FC_mul_mv_mma_ne12;
    const int i13 = tile.i1m/FC_mul_mv_mma_ne12;

    tile.offset0 = (i12/FC_mul_mv_mma_r2)*args.nb02 + (i13/FC_mul_mv_mma_r3)*args.nb03;
    tile.offset1 = i12*args.nb12 + i13*args.nb13;

    return tile;
}

// MUL_MAT_ID: the token and slot of src1 column j, clamped to the last column of the group
inline int2 mul_mv_mma_id_col(thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, short j) {
    const int p = mmid_grp_pair(tile.g, j);

    return int2(p/args.nei0, p%args.nei0);
}

// MUL_MAT_ID: true when the threadgroup has nothing to compute. a pair with id -1 writes zeros to its rows of the tile
template<short NT>
inline bool mul_mv_mma_id_exit(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src2,
        device char * dst, ushort tiisg, ushort sgitg) {
    if (!FC_mul_mv_mma_id || tile.g.first) {
        return false;
    }

    if (tile.g.ex < 0 && sgitg == 0) {
        device float * dst_f32 = (device float *) dst + ((uint64_t) tile.i11*args.ne1 + tile.i1m)*args.ne0;
        for (int r = tile.i01 + tiisg; r < min(tile.i01 + 8*NT, args.ne01); r += 32) {
            dst_f32[r] = 0.0f;
        }
    }

    return true;
}

// the src0 row of A fragment row fm in 8-row tile t, clamped to the last row
inline device const char * mul_mv_mma_src0_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src0, short t) {
    const int r = min(tile.i01 + 8*t + tile.fm, args.ne01 - 1);
    return src0 + tile.offset0 + (uint64_t) r*args.nb01;
}

// the src1 row of B fragment column fn + e in 8-row tile rt, clamped to the last row
inline device const float * mul_mv_mma_src1_row(
        thread const mul_mv_mma_tile & tile, constant ggml_metal_kargs_mul_mv_ext & args, device const char * src1, short rt, short e) {
    if (FC_mul_mv_mma_id) {
        const int2 c = mul_mv_mma_id_col(tile, args, 8*rt + tile.fn + e);
        return (device const float *) (src1 + (uint64_t) (c.y%args.ne11)*args.nb11 + (uint64_t) c.x*args.nb12);
    }

    const int r = min(tile.i11 + 8*rt + tile.fn + e, args.ne11 - 1);
    return (device const float *) (src1 + tile.offset1 + (uint64_t) r*args.nb11);
}

constexpr constant static ushort mma_f16_1024_bits = 0x6400;
constexpr constant static half   mma_f16_1024      = 1024.0h;

// the halves 1024 + q for integers q < 1024: exact normal values, unlike the subnormal q*2^-24 that Metal may flush to zero
inline half2 mul_mv_mma_1024_plus(ushort2 q) {
    return as_type<half2>(q | mma_f16_1024_bits);
}

// adds up the K slices of the NSG simdgroups for an 8*NT x 8*RT output tile and writes it, plus the residual in src2 if FC_mul_mv_mma_add
template<short NT, short RT>
inline void mul_mv_mma_store(
        thread float (&acc)[RT][NT][2],
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src2,
        device char * dst,
        threadgroup char * shmem,
        thread const mul_mv_mma_tile & tile, ushort tiisg, ushort sgitg) {
    const short NSG = FC_mul_mv_mma_nsg;

    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 0] = acc[rt][t][0];
            red[((sgitg*RT + rt)*NT + t)*64 + 2*tiisg + 1] = acc[rt][t][1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (FC_mul_mv_mma_id) {
        for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
            float sum = 0.0f;
            for (short sg = 0; sg < NSG; ++sg) {
                sum += red[sg*(RT*NT*64) + idx];
            }

            const short rt = idx/(NT*64);
            const short t  = (idx/64) % NT;
            const short l  = (idx % 64)/2;
            const short e  = idx % 2;

            const int   r0 = tile.i01 + 8*t + mul_mv_mma_lane_fm(l);
            const short j  = 8*rt + mul_mv_mma_lane_fn(l) + e;
            const int2  c  = mul_mv_mma_id_col(tile, args, j);

            if (r0 < args.ne01 && j < tile.g.nc) {
                ((device float *) dst)[((uint64_t) c.x*args.ne1 + c.y)*args.ne0 + r0] = sum;
            }
        }

        return;
    }

    device       float * dst_f32 = (device       float *) dst  + (uint64_t) tile.i1m*args.ne0*args.ne1;
    device const float * res_f32 = (device const float *) src2 + (uint64_t) tile.i1m*args.ne0*args.ne1;

    for (short idx = sgitg*32 + tiisg; idx < RT*NT*64; idx += NSG*32) {
        float sum = 0.0f;
        for (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + idx];
        }

        const short rt = idx/(NT*64);
        const short t  = (idx/64) % NT;
        const short l  = (idx % 64)/2;
        const short e  = idx % 2;

        const int r0 = tile.i01 + 8*t  + mul_mv_mma_lane_fm(l);
        const int r1 = tile.i11 + 8*rt + mul_mv_mma_lane_fn(l) + e;

        if (r0 < args.ne01 && r1 < args.ne11) {
            const uint64_t i = (uint64_t) r1*args.ne0 + r0;
            dst_f32[i] = FC_mul_mv_mma_add ? sum + res_f32[i] : sum;
        }
    }
}

// the per-type parts of kernel_mul_mv_mma_blk for 32-weight blocks. a src1 block splits into halves b0 and b1,
// and MMA step s uses half b1 when b1_step(s) and the .y value of a pair when y_step(s)
// q4_0: A lane (m, j) holds qs ushorts j and j + 1 (j even); a high nibble stays in place as 16*q, so b1 is divided by 16.
// B lane k = fm holds src1 values 2*k, 2*k + 1 (b0, low nibbles) and 2*k + 16, 2*k + 17 (b1, high nibbles) of a block
struct mul_mv_mma_q4_0 {
    typedef block_q4_0 block;
    typedef ushort2    quants;

    // weights per block, and the float2 offset of b1 in a src1 block
    enum { qk = QK4_0, b1 = QK4_0/4 };

    static short a_off(short fn) { return 1 + fn; }
    static short b_off(short fm) { return 2*fm; }

    static quants load(device const ushort * qs) { return ushort2(qs[0], qs[1]); }
    static quants prep(quants q) { return q; }
    static float2 prep_b1(float2 v) {
        constexpr float hi_scale = 1.0f/16;
        return v*hi_scale;
    }

    static bool b1_step(short s) { return s % 2 != 0; }
    static bool y_step (short s) { return s >= 2; }

    static half2 frag(quants q, short s) {
        constexpr ushort lo_mask = 0x000F;
        constexpr ushort hi_mask = 0x00F0;
        constexpr half   lo_zero = 8.0h;
        constexpr half   hi_zero = 16*lo_zero;

        const ushort2 qq = s < 2 ? q : q >> 8;
        return s % 2 == 0 ? mul_mv_mma_1024_plus(qq & lo_mask) - (mma_f16_1024 + lo_zero) : mul_mv_mma_1024_plus(qq & hi_mask) - (mma_f16_1024 + hi_zero);
    }
};

// q8_0: A lane (m, j) holds qs bytes 4*j .. 4*j + 7 (j even); flipping the sign bit of a quant byte gives the unsigned q + 128.
// B lane k = fm holds src1 values b, b + 1 (b0) and b + 4, b + 5 (b1) of a block, b = 8*(k/2) + 2*(k%2)
struct mul_mv_mma_q8_0 {
    typedef block_q8_0 block;
    typedef ushort4    quants;

    // weights per block, and the float2 offset of b1 in a src1 block
    enum { qk = QK8_0, b1 = 2 };

    static short a_off(short fn) { return 1 + 2*fn; }
    static short b_off(short fm) { return 8*(fm/2) + 2*(fm%2); }

    static quants load(device const ushort * qs) { return ushort4(qs[0], qs[1], qs[2], qs[3]); }
    static quants prep(quants q) {
        constexpr ushort sign_bits = 0x8080;
        return q ^ ushort4(sign_bits);
    }
    static float2 prep_b1(float2 v) { return v; }

    static bool b1_step(short s) { return s >= 2; }
    static bool y_step (short s) { return s % 2 != 0; }

    static half2 frag(quants q, short s) {
        constexpr ushort byte_mask = 0x00FF;
        constexpr half   q_bias    = mma_f16_1024 + 128.0h;

        const ushort2 w  = s < 2 ? q.xy : q.zw;
        const ushort2 qq = s % 2 == 0 ? w : w >> 8;
        return mul_mv_mma_1024_plus(qq & byte_mask) - q_bias;
    }
};

template<typename Q, short NT>
inline void load_mma_blk_a(device const ushort * const x[NT], int off, short fn, thread typename Q::quants * q, thread float * d) {
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + off;
        q[t] = Q::load(qs);
        d[t] = as_type<half>(*(qs - Q::a_off(fn)));
    }
}

// silu(gate)*up of a float2 of src1 with FC_mul_mv_mma_glu, the up values up float2 on
inline float2 mul_mv_mma_glu2(device const float2 * p, int up) {
    const float2 g = p[0];
    const float2 u = p[up];
    return g/(1.0f + exp(-g))*u;
}

template<typename Q, short RT>
inline void load_mma_blk_b(device const float2 * const y[RT][2], int ib, thread float2 (*b0)[2], thread float2 (*b1)[2], int up) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            if (FC_mul_mv_mma_glu) {
                b0[rt][e] = mul_mv_mma_glu2(y[rt][e] + ib*(Q::qk/2),         up);
                b1[rt][e] = mul_mv_mma_glu2(y[rt][e] + ib*(Q::qk/2) + Q::b1, up);
            } else {
                b0[rt][e] = y[rt][e][ib*(Q::qk/2)];
                b1[rt][e] = y[rt][e][ib*(Q::qk/2) + Q::b1];
            }
        }
    }
}

// few-row mat-mat (2..64 src1 rows, up to 16 per threadgroup) on 8x8 simdgroup matrices for 32-weight block types: a threadgroup reads each weight once
// for 8*NT src0 rows x 8*RT src1 rows, and its NSG simdgroups split K
template<short NT, short RT, typename Q>
kernel void kernel_mul_mv_mma_blk(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, src2, tgpig, tiisg);
    if (mul_mv_mma_id_exit<NT>(tile, args, src2, dst, tiisg, sgitg)) {
        return;
    }

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, t) + Q::a_off(tile.fn);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + Q::b_off(tile.fm));
        }
    }

    float acc[RT][NT][2] = {};

    const int2 kr = mul_mv_mma_split_range(FC_mul_mv_mma_ne00/Q::qk, tgpig, args, dst);
    const int  nb = kr.y;

    // a block is d, then the quants
    constexpr short us_blk = sizeof(typename Q::block)/2;

    typename Q::quants q[NT];
    float  d[NT];
    float2 b0[RT][2];
    float2 b1[RT][2];

    const int ib0 = min(kr.x + (int) sgitg, nb - 1);
    load_mma_blk_a<Q, NT>(x, ib0*us_blk, tile.fn, q, d);
    load_mma_blk_b<Q, RT>(y, ib0, b0, b1, FC_mul_mv_mma_ne00/2);

    for (int ib = kr.x + sgitg; ib < nb; ib += NSG) {
        typename Q::quants qc[NT];
        float  dc[NT];
        float2 b0c[RT][2];
        float2 b1c[RT][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = Q::prep(q[t]);
            dc[t] = d[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                b0c[rt][e] = b0[rt][e];
                b1c[rt][e] = Q::prep_b1(b1[rt][e]);
            }
        }

        const int ibn = min(ib + NSG, nb - 1);
        load_mma_blk_a<Q, NT>(x, ibn*us_blk, tile.fn, q, d);
        load_mma_blk_b<Q, RT>(y, ibn, b0, b1, FC_mul_mv_mma_ne00/2);

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 4; ++s) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                const float2 v0 = Q::b1_step(s) ? b1c[rt][0] : b0c[rt][0];
                const float2 v1 = Q::b1_step(s) ? b1c[rt][1] : b0c[rt][1];
                mb[rt].thread_elements()[0] = Q::y_step(s) ? v0.y : v0.x;
                mb[rt].thread_elements()[1] = Q::y_step(s) ? v1.y : v1.x;
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = Q::frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

typedef decltype(kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q4_0>) mul_mv_mma_t;

template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 2, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 2, mul_mv_mma_q4_0>;
template [[host_name("kernel_mul_mv_mma_q4_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 2, mul_mv_mma_q4_0>;

template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 1, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 1, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 1, mul_mv_mma_q8_0>;
// q8_0 with 9..16 src1 rows on APPLE10 and later (see ggml_metal_mul_mv_mma_kind_on)
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<1, 2, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<2, 2, mul_mv_mma_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_blk<4, 2, mul_mv_mma_q8_0>;

// q5_K scale and min of sub-block j from the 12 packed bytes, held as 3 words
inline float2 mul_mv_mma_q5_K_scale_min(thread const uint * w, short j) {
    if (j < 4) {
        return float2((w[0] >> 8*j) & 63, (w[1] >> 8*j) & 63);
    }
    const short k = 8*(j - 4);
    return float2(((w[2] >> k) & 0xF) | (((w[0] >> (k + 6)) & 3) << 4), ((w[2] >> (k + 4)) & 0xF) | (((w[1] >> (k + 6)) & 3) << 4));
}

// the A fragments of one qs/qh word: lo holds the 5-bit quants q of the low-nibble sub-block of a pair, hi holds 16*q of the high-nibble sub-block.
// step e0 takes bytes 0 and 2 of the word, step e1 takes bytes 1 and 3; hs holds the qh bits of the pair.
inline void mul_mv_mma_q5_K_frags(uint q, uint hs, thread half2 * lo, thread half2 * hi) {
    const ushort2 qw = as_type<ushort2>(q);
    const ushort2 hw = as_type<ushort2>(hs);

    lo[0] = mul_mv_mma_1024_plus((qw        & 0x000F) | ((hw << 4) & 0x0010)) - mma_f16_1024;
    lo[1] = mul_mv_mma_1024_plus(((qw >> 8) & 0x000F) | ((hw >> 4) & 0x0010)) - mma_f16_1024;
    hi[0] = mul_mv_mma_1024_plus((qw        & 0x00F0) | ((hw << 7) & 0x0100)) - mma_f16_1024;
    hi[1] = mul_mv_mma_1024_plus(((qw >> 8) & 0x00F0) | ((hw >> 1) & 0x0100)) - mma_f16_1024;
}

struct mul_mv_mma_q5_K_a {
    uint2 q;
    uint2 h;
    uint  sc[3];
    uint  dm;
};

// the qh bits of a pair: q4_K has none, so its quants are the low 4 bits of the q5_K fragments
inline uint2 mul_mv_mma_q5_K_qh(device const block_q5_K * xb, short fn) { return *((device const uint2 *) xb->qh + fn/2); }
inline uint2 mul_mv_mma_q5_K_qh(device const block_q4_K * xb, short fn) { return uint2(0); }

template<short NT, typename B>
inline void load_q5_K_mma_a(device const B * const x[NT], int ip, short fn, thread mul_mv_mma_q5_K_a * a) {
    constexpr short pairs = QK_K/64;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const B * xb = x[t] + ip/pairs;
        device const uint * sp = (device const uint *) xb->scales;

        a[t].q     = *((device const uint2 *) (xb->qs + 32*(ip%pairs)) + fn/2);
        a[t].h     = mul_mv_mma_q5_K_qh(xb, fn);
        a[t].sc[0] = sp[0];
        a[t].sc[1] = sp[1];
        a[t].sc[2] = sp[2];
        a[t].dm    = *((device const uint *) xb);
    }
}

// xs[rt][e][h]: src1 values of sub-block h of the pair, for the steps (b, b + 1) and (b + 4, b + 5)
template<short RT>
inline void load_q5_K_mma_b(device const float2 * const y[RT][2], int ip, thread float2 (*xs)[2][2][2]) {
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                xs[rt][e][h][0] = y[rt][e][ip*32 + h*16 + 0];
                xs[rt][e][h][1] = y[rt][e][ip*32 + h*16 + 2];
            }
        }
    }
}

// few-row mat-mat for q5_K and q4_K over pairs of 32-weight sub-blocks, laid out like mul_mv_mma_q4_0: A lane (m, j) holds qs and qh bytes 4*j .. 4*j + 7 of a pair (j even).
// the 1/16 of the in-place high nibbles and the sub-block scales go into the accumulation; the mins are removed with the src1 sums.
template<short NT, short RT, typename B>
kernel void kernel_mul_mv_mma_q5_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    constexpr float hi_scale = 1.0f/16;
    constexpr short pairs    = QK_K/64;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, src2, tgpig, tiisg);
    if (mul_mv_mma_id_exit<NT>(tile, args, src2, dst, tiisg, sgitg)) {
        return;
    }

    device const B * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const B *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane k = fm holds src1 values b, b + 1, b + 4, b + 5 of each sub-block, b = 8*(k/2) + 2*(k%2)
    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) (mul_mv_mma_src1_row(tile, args, src1, rt, e) + 8*(tile.fm/2) + 2*(tile.fm%2));
        }
    }

    float acc[RT][NT][2] = {};

    const int np = FC_mul_mv_mma_ne00/64;

    mul_mv_mma_q5_K_a an[NT];
    float2 xn[RT][2][2][2];

    const int ip0 = min((int) sgitg, np - 1);
    load_q5_K_mma_a<NT, B>(x, ip0, tile.fn, an);
    load_q5_K_mma_b<RT>(y, ip0, xn);

    for (int ip = sgitg; ip < np; ip += NSG) {
        const short p = ip%pairs;

        mul_mv_mma_q5_K_a ac[NT];
        float2 xs[RT][2][2][2];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            ac[t] = an[t];
        }
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    xs[rt][e][h][0] = xn[rt][e][h][0];
                    xs[rt][e][h][1] = xn[rt][e][h][1];
                }
            }
        }

        const int ipn = min(ip + NSG, np - 1);
        load_q5_K_mma_a<NT, B>(x, ipn, tile.fn, an);
        load_q5_K_mma_b<RT>(y, ipn, xn);

        float c[RT][2][2];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    float u = xs[rt][e][h][0].x + xs[rt][e][h][0].y + xs[rt][e][h][1].x + xs[rt][e][h][1].y;
                    u += simd_shuffle_xor(u, 2);
                    u += simd_shuffle_xor(u, 4);
                    u += simd_shuffle_xor(u, 16);
                    c[rt][e][h] = u;
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float2 dm  = float2(as_type<half2>(ac[t].dm));
            const float2 sm0 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 0);
            const float2 sm1 = mul_mv_mma_q5_K_scale_min(ac[t].sc, 2*p + 1);

            half2 a[2][2][2];
            mul_mv_mma_q5_K_frags(ac[t].q.x, ac[t].h.x >> 2*p, a[0][0], a[1][0]);
            mul_mv_mma_q5_K_frags(ac[t].q.y, ac[t].h.y >> 2*p, a[0][1], a[1][1]);

            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                simdgroup_float8x8 mp[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }

                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = a[hh][s/2][s%2].x;
                    ma.thread_elements()[1] = a[hh][s/2][s%2].y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = s % 2 == 0 ? xs[rt][0][hh][s/2].x : xs[rt][0][hh][s/2].y;
                        mb.thread_elements()[1] = s % 2 == 0 ? xs[rt][1][hh][s/2].x : xs[rt][1][hh][s/2].y;

                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                const float2 smh = hh == 0 ? sm0 : sm1;
                const float  dsc = dm.x*smh.x*(hh == 0 ? 1.0f : hi_scale);
                const float  dmn = dm.y*smh.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], fma(-dmn, c[rt][0][hh], acc[rt][t][0]));
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], fma(-dmn, c[rt][1][hh], acc[rt][t][1]));
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 1, block_q5_K>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 1, block_q5_K>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 1, block_q5_K>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 2, block_q5_K>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 2, block_q5_K>;
template [[host_name("kernel_mul_mv_mma_q5_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 2, block_q5_K>;

// q4_K with two src1 tiles keeps the generic kernel: on an M3 Ultra this one is up to 16% slower there
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<1, 1, block_q4_K>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<2, 1, block_q4_K>;
template [[host_name("kernel_mul_mv_mma_q4_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q5_K_f32<4, 1, block_q4_K>;

// a 64-weight q6_K group: the 16-weight sub-blocks at l .. l + 15 of the 4 planes of a 128-weight half. a lane holds
// ql bytes l .. l + 3 of planes 0/2 (ql) and 1/3 (qm), the qh bytes l .. l + 3 and the 8 scales of the half
struct mul_mv_mma_q6_K_a {
    uint   ql;
    uint   qm;
    uint   qh;
    ushort sc[4];
    half   d;
};

template<short NT>
inline void load_q6_K_mma_a(device const block_q6_K * const x[NT], int ig, short fn, thread mul_mv_mma_q6_K_a * a) {
    const short n = (ig/2) % 2;
    const short l = 16*(ig % 2) + 2*fn;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const block_q6_K * xb = x[t] + ig/4;

        // blocks are only 2-byte aligned
        device const ushort * ql = (device const ushort *) (xb->ql + 64*n + l);
        device const ushort * qm = (device const ushort *) (xb->ql + 64*n + 32 + l);
        device const ushort * qh = (device const ushort *) (xb->qh + 32*n + l);
        device const ushort * sc = (device const ushort *) (xb->scales + 8*n);

        a[t].ql = ql[0] | (uint) ql[1] << 16;
        a[t].qm = qm[0] | (uint) qm[1] << 16;
        a[t].qh = qh[0] | (uint) qh[1] << 16;
        FOR_UNROLL (short p = 0; p < 4; ++p) {
            a[t].sc[p] = sc[p];
        }
        a[t].d = xb->d;
    }
}

// xs[rt][e][p]: src1 values 2*fm, 2*fm + 1 of the group in plane p, for the steps h = 0 and 1
template<short RT>
inline void load_q6_K_mma_b(device const float2 * const y[RT][2], int ig, thread float2 (*xs)[2][4]) {
    const int off = (ig/4)*(QK_K/2) + ((ig/2) % 2)*(QK_K/4) + (ig % 2)*8;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            FOR_UNROLL (short p = 0; p < 4; ++p) {
                xs[rt][e][p] = y[rt][e][off + 16*p];
            }
        }
    }
}

// the A fragment of plane p at step h (bytes h and 2 + h of the words): the exact q - 32 for planes 0 and 1, and
// 16*(q - 32) for planes 2 and 3, whose high nibbles stay in place
inline half2 mul_mv_mma_q6_K_frag(thread const mul_mv_mma_q6_K_a & a, short p, short h) {
    const uint ql = (p % 2 == 0 ? a.ql : a.qm) >> 8*h;
    const uint qh = (a.qh >> 8*h) << (p % 2 == 0 ? 4 : 2);
    const uint q  = p < 2 ? (ql & 0x000F000F) | (qh & 0x00300030) : (ql & 0x00F000F0) | (qh & 0x03000300);

    constexpr half lo_zero = 32.0h;
    constexpr half hi_zero = 16*lo_zero;

    return mul_mv_mma_1024_plus(as_type<ushort2>(q)) - (mma_f16_1024 + (p < 2 ? lo_zero : hi_zero));
}

// few-row mat-mat for q6_K over 64-weight groups: each 16-weight sub-block runs its two MMA steps alone and its scale
// (1/16 for planes 2 and 3) goes into the accumulation
template<short NT, short RT>
kernel void kernel_mul_mv_mma_q6_K_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    constexpr float hi_scale = 1.0f/16;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, src2, tgpig, tiisg);
    if (mul_mv_mma_id_exit<NT>(tile, args, src2, dst, tiisg, sgitg)) {
        return;
    }

    device const block_q6_K * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q6_K *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane k = fm holds src1 values 2*k, 2*k + 1 of each sub-block
    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) mul_mv_mma_src1_row(tile, args, src1, rt, e) + tile.fm;
        }
    }

    float acc[RT][NT][2] = {};

    const int ng = FC_mul_mv_mma_ne00/64;

    for (int ig = sgitg; ig < ng; ig += NSG) {
        const short g = ig % 2;

        mul_mv_mma_q6_K_a ac[NT];
        float2 xs[RT][2][4];
        load_q6_K_mma_a<NT>(x, ig, tile.fn, ac);
        load_q6_K_mma_b<RT>(y, ig, xs);

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            const float d = ac[t].d;

            FOR_UNROLL (short p = 0; p < 4; ++p) {
                const float dsc = d*(char) (ac[t].sc[p] >> 8*g)*(p < 2 ? 1.0f : hi_scale);

                simdgroup_float8x8 mp[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    mp[rt] = make_filled_simdgroup_matrix<float, 8>(0.0f);
                }

                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    const half2 a = mul_mv_mma_q6_K_frag(ac[t], p, h);

                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = a.x;
                    ma.thread_elements()[1] = a.y;

                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_float8x8 mb;
                        mb.thread_elements()[0] = h == 0 ? xs[rt][0][p].x : xs[rt][0][p].y;
                        mb.thread_elements()[1] = h == 0 ? xs[rt][1][p].x : xs[rt][1][p].y;

                        simdgroup_multiply_accumulate(mp[rt], ma, mb, mp[rt]);
                    }
                }

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    acc[rt][t][0] = fma(dsc, mp[rt].thread_elements()[0], acc[rt][t][0]);
                    acc[rt][t][1] = fma(dsc, mp[rt].thread_elements()[1], acc[rt][t][1]);
                }
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_q6_K_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_q6_K_f32<4, 2>;

// iq4_nl and iq4_xs over 32-weight sub-blocks, laid out as in mul_mv_mma_q4_0: A lane (m, j) holds qs bytes 2*j .. 2*j + 3
// (j even), B lane k = fm holds src1 values 2*k, 2*k + 1 (low nibbles) and 2*k + 16, 2*k + 17 (high nibbles)
struct mul_mv_mma_iq4_nl {
    typedef block_iq4_nl block;
    enum { n_sub = 1 };

    static ushort2 load(device const block * xb, short sb, short fn) {
        device const ushort * qs = (device const ushort *) xb->qs + fn;
        return ushort2(qs[0], qs[1]);
    }
    static float scale(device const block * xb, short sb) {
        return xb->d;
    }
};

struct mul_mv_mma_iq4_xs {
    typedef block_iq4_xs block;
    enum { n_sub = QK_K/32 };

    static ushort2 load(device const block * xb, short sb, short fn) {
        device const ushort * qs = (device const ushort *) (xb->qs + 16*sb) + fn;
        return ushort2(qs[0], qs[1]);
    }
    static float scale(device const block * xb, short sb) {
        const int ls = ((xb->scales_l[sb/2] >> 4*(sb%2)) & 0xf) | (((xb->scales_h >> 2*sb) & 3) << 4);
        return (float) xb->d*(ls - 32);
    }
};

// few-row mat-mat for iq4_nl/iq4_xs: the MMAs take the exact LUT values of a threadgroup table indexed by quant byte,
// and the sub-block scale goes into the accumulation. the table shares shmem with the K-slice reduction
template<short NT, short RT, typename Q>
kernel void kernel_mul_mv_mma_iq4_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, src2, tgpig, tiisg);
    if (mul_mv_mma_id_exit<NT>(tile, args, src2, dst, tiisg, sgitg)) {
        return;
    }

    constexpr short n_lut = 256;

    threadgroup half2 * lut = (threadgroup half2 *) shmem;
    for (short i = sgitg*32 + tiisg; i < n_lut; i += NSG*32) {
        lut[i] = half2((half) kvalues_iq4nl_f[i & 0xF], (half) kvalues_iq4nl_f[i >> 4]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device const typename Q::block * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const typename Q::block *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    device const float2 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float2 *) mul_mv_mma_src1_row(tile, args, src1, rt, e) + tile.fm;
        }
    }

    float acc[RT][NT][2] = {};

    const int n_sb = FC_mul_mv_mma_ne00/32;

    for (int isb = sgitg; isb < n_sb; isb += NSG) {
        const int   ib = isb/Q::n_sub;
        const short sb = isb%Q::n_sub;

        ushort2 q[NT];
        float   d[NT];
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            q[t] = Q::load(x[t] + ib, sb, tile.fn);
            d[t] = Q::scale(x[t] + ib, sb);
        }

        float2 b0[RT][2];
        float2 b1[RT][2];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short e = 0; e < 2; ++e) {
                b0[rt][e] = y[rt][e][16*isb];
                b1[rt][e] = y[rt][e][16*isb + 8];
            }
        }

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        // step (hb, hi) takes byte hb of each ushort and its low (hi = 0) or high nibble: weight 2*k + hb + 16*hi
        FOR_UNROLL (short hb = 0; hb < 2; ++hb) {
            half2 lx[NT];
            half2 ly[NT];
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                lx[t] = lut[(q[t].x >> 8*hb) & 0xFF];
                ly[t] = lut[(q[t].y >> 8*hb) & 0xFF];
            }
            FOR_UNROLL (short hi = 0; hi < 2; ++hi) {
                simdgroup_float8x8 mb[RT];
                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    const float2 v0 = hi ? b1[rt][0] : b0[rt][0];
                    const float2 v1 = hi ? b1[rt][1] : b0[rt][1];
                    mb[rt].thread_elements()[0] = hb ? v0.y : v0.x;
                    mb[rt].thread_elements()[1] = hb ? v1.y : v1.x;
                }
                FOR_UNROLL (short t = 0; t < NT; ++t) {
                    simdgroup_half8x8 ma;
                    ma.thread_elements()[0] = hi ? lx[t].y : lx[t].x;
                    ma.thread_elements()[1] = hi ? ly[t].y : ly[t].x;
                    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                        simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                    }
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(d[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(d[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    // the reduction overwrites the table
    threadgroup_barrier(mem_flags::mem_threadgroup);

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_iq4_nl_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<1, 1, mul_mv_mma_iq4_nl>;
template [[host_name("kernel_mul_mv_mma_iq4_nl_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<2, 1, mul_mv_mma_iq4_nl>;
template [[host_name("kernel_mul_mv_mma_iq4_nl_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<4, 1, mul_mv_mma_iq4_nl>;
template [[host_name("kernel_mul_mv_mma_iq4_nl_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<1, 2, mul_mv_mma_iq4_nl>;
template [[host_name("kernel_mul_mv_mma_iq4_nl_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<2, 2, mul_mv_mma_iq4_nl>;
template [[host_name("kernel_mul_mv_mma_iq4_nl_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<4, 2, mul_mv_mma_iq4_nl>;

// iq4_xs with one src1 tile keeps the generic kernel: on an M3 Ultra this one is up to 2% slower there at 6144 rows or fewer
template [[host_name("kernel_mul_mv_mma_iq4_xs_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<1, 2, mul_mv_mma_iq4_xs>;
template [[host_name("kernel_mul_mv_mma_iq4_xs_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<2, 2, mul_mv_mma_iq4_xs>;
template [[host_name("kernel_mul_mv_mma_iq4_xs_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_iq4_f32<4, 2, mul_mv_mma_iq4_xs>;

// pq2_0 runs over 64-weight halves h of a block. A lane (m, j) holds qs bytes 16*h + 2*j .. 16*h + 2*j + 3 (j even) as a ushort2,
// and MMA step s takes field s%4 of the low (s < 4) or high byte of each ushort: the exact half q - 1.
inline half2 mul_mv_mma_pq2_0_frag(ushort2 q, short s) {
    constexpr ushort field_mask = 0x0003;
    constexpr half   q_bias     = mma_f16_1024 + 1.0h;

    const ushort2 qq = s < 4 ? q : q >> 8;
    return mul_mv_mma_1024_plus((qq >> (2*(s%4))) & field_mask) - q_bias;
}

template<short NT>
inline void load_mma_pq2_0_a(device const ushort * const x[NT], int ih, short fn, thread ushort2 * q, thread float * d) {
    // a block is d, then the quants of its two halves
    constexpr short us_blk  = sizeof(block_pq2_0)/2;
    constexpr short us_half = QK_PQ2_0/16;

    const int off = (ih/2)*us_blk + (ih%2)*us_half;

    FOR_UNROLL (short t = 0; t < NT; ++t) {
        device const ushort * qs = x[t] + off;
        q[t] = ushort2(qs[0], qs[1]);
        d[t] = as_type<half>(x[t][(ih/2)*us_blk - 1 - fn]);
    }
}

// B lane k = fm holds src1 values 8*k .. 8*k + 7 of a half
template<short RT>
inline void load_mma_pq2_0_b(device const float4 * const y[RT][2], int ih, thread float4 (*b)[2][2]) {
    constexpr short f4_half = QK_PQ2_0/8;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            b[rt][e][0] = y[rt][e][f4_half*ih + 0];
            b[rt][e][1] = y[rt][e][f4_half*ih + 1];
        }
    }
}

// few-row mat-mat for pq2_0: the MMAs take the exact q - 1 and the block scale goes into the accumulation, as in kernel_mul_mv_mma_blk
template<short NT, short RT>
kernel void kernel_mul_mv_mma_pq2_0_f32(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    // loading the src1 values of the next half during the MMAs pays only with one src1 tile and the widest src0 tile;
    // elsewhere the registers it holds cost more occupancy than it hides
    constexpr bool prefetch_b = RT == 1 && NT == 4;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, src2, tgpig, tiisg);
    if (mul_mv_mma_id_exit<NT>(tile, args, src2, dst, tiisg, sgitg)) {
        return;
    }

    device const ushort * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const ushort *) mul_mv_mma_src0_row(tile, args, src0, t) + 1 + tile.fn;
    }

    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float4 *) mul_mv_mma_src1_row(tile, args, src1, rt, e) + 2*tile.fm;
        }
    }

    float acc[RT][NT][2] = {};

    const int nh = FC_mul_mv_mma_ne00/(QK_PQ2_0/2);

    ushort2 q[NT];
    float   d[NT];
    float4  b[RT][2][2];

    const int ih0 = min((int) sgitg, nh - 1);
    load_mma_pq2_0_a<NT>(x, ih0, tile.fn, q, d);
    if (prefetch_b) {
        load_mma_pq2_0_b<RT>(y, ih0, b);
    }

    for (int ih = sgitg; ih < nh; ih += NSG) {
        ushort2 qc[NT];
        float   dc[NT];
        float4  bc[RT][2][2];

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            qc[t] = q[t];
            dc[t] = d[t];
        }
        if (prefetch_b) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                FOR_UNROLL (short e = 0; e < 2; ++e) {
                    bc[rt][e][0] = b[rt][e][0];
                    bc[rt][e][1] = b[rt][e][1];
                }
            }
        } else {
            load_mma_pq2_0_b<RT>(y, ih, bc);
        }

        const int ihn = min(ih + NSG, nh - 1);
        load_mma_pq2_0_a<NT>(x, ihn, tile.fn, q, d);
        if (prefetch_b) {
            load_mma_pq2_0_b<RT>(y, ihn, b);
        }

        simdgroup_float8x8 mp[RT][NT];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            FOR_UNROLL (short t = 0; t < NT; ++t) {
                mp[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
            }
        }

        FOR_UNROLL (short s = 0; s < 8; ++s) {
            simdgroup_float8x8 mb[RT];
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                mb[rt].thread_elements()[0] = bc[rt][0][s/4][s%4];
                mb[rt].thread_elements()[1] = bc[rt][1][s/4][s%4];
            }

            FOR_UNROLL (short t = 0; t < NT; ++t) {
                const half2 h = mul_mv_mma_pq2_0_frag(qc[t], s);

                simdgroup_half8x8 ma;
                ma.thread_elements()[0] = h.x;
                ma.thread_elements()[1] = h.y;

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mp[rt][t], ma, mb[rt], mp[rt][t]);
                }
            }
        }

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                acc[rt][t][0] = fma(dc[t], mp[rt][t].thread_elements()[0], acc[rt][t][0]);
                acc[rt][t][1] = fma(dc[t], mp[rt][t].thread_elements()[1], acc[rt][t][1]);
            }
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

template [[host_name("kernel_mul_mv_mma_pq2_0_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_pq2_0_f32<1, 1>;
template [[host_name("kernel_mul_mv_mma_pq2_0_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_pq2_0_f32<2, 1>;
template [[host_name("kernel_mul_mv_mma_pq2_0_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_pq2_0_f32<4, 1>;
template [[host_name("kernel_mul_mv_mma_pq2_0_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_pq2_0_f32<1, 2>;
template [[host_name("kernel_mul_mv_mma_pq2_0_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_pq2_0_f32<2, 2>;
template [[host_name("kernel_mul_mv_mma_pq2_0_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_pq2_0_f32<4, 2>;

// few-row mat-mat for any type with a 16-weight dequantizer: a lane dequantizes 16 consecutive weights of a 64-weight chunk once for all src1 rows.
// MMA step s at MMA-k index j reads chunk weight 16*(j/2) + 8*(j%2) + s.
template<short NT, short RT, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_mul_mv_mma_gen(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const short NSG = FC_mul_mv_mma_nsg;

    const mul_mv_mma_tile tile = mul_mv_mma_tile_init<NT, RT>(args, src2, tgpig, tiisg);
    if (mul_mv_mma_id_exit<NT>(tile, args, src2, dst, tiisg, sgitg)) {
        return;
    }

    device const block_q * x[NT];
    FOR_UNROLL (short t = 0; t < NT; ++t) {
        x[t] = (device const block_q *) mul_mv_mma_src0_row(tile, args, src0, t);
    }

    // B lane j = fm reads chunk values 16*(fm/2) + 8*(fm%2) .. +7
    device const float4 * y[RT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            y[rt][e] = (device const float4 *) mul_mv_mma_src1_row(tile, args, src1, rt, e) + 4*(tile.fm/2) + 2*(tile.fm%2);
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            mc[rt][t] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    const int2 kr = mul_mv_mma_split_range(args.ne00/64, tgpig, args, dst);

    for (int g = kr.x + sgitg; g < kr.y; g += NSG) {
        simdgroup_float8x8 mb[RT][8];
        FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
            const float4 a0 = y[rt][0][16*g + 0];
            const float4 a1 = y[rt][0][16*g + 1];
            const float4 b0 = y[rt][1][16*g + 0];
            const float4 b1 = y[rt][1][16*g + 1];
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                mb[rt][s    ].thread_elements()[0] = a0[s];
                mb[rt][s    ].thread_elements()[1] = b0[s];
                mb[rt][s + 4].thread_elements()[0] = a1[s];
                mb[rt][s + 4].thread_elements()[1] = b1[s];
            }
        }

        const int ci = 4*g + tile.fn/2;

        FOR_UNROLL (short t = 0; t < NT; ++t) {
            float4x4 w;
            dequantize_func(x[t] + ci/nl, ci%nl, w);

            FOR_UNROLL (short s = 0; s < 8; ++s) {
                simdgroup_float8x8 ma;
                ma.thread_elements()[0] = w[s/4    ][s%4];
                ma.thread_elements()[1] = w[s/4 + 2][s%4];

                FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                    simdgroup_multiply_accumulate(mc[rt][t], ma, mb[rt][s], mc[rt][t]);
                }
            }
        }
    }

    float acc[RT][NT][2];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short t = 0; t < NT; ++t) {
            acc[rt][t][0] = mc[rt][t].thread_elements()[0];
            acc[rt][t][1] = mc[rt][t].thread_elements()[1];
        }
    }

    mul_mv_mma_store<NT, RT>(acc, args, src2, dst, shmem, tile, tiisg, sgitg);
}

#define MUL_MV_MMA_GEN(tname, bq, nl, deq) \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 1, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, bq, nl, deq>; \
template [[host_name("kernel_mul_mv_mma_" tname "_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, bq, nl, deq>;

// q8_0 with 9..16 src1 rows before APPLE10: the per-block scaling above is slower than dequantizing to f32 (M3 Ultra)
template [[host_name("kernel_mul_mv_mma_q8_0_gen_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_gen_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_mul_mv_mma_q8_0_gen_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, block_q8_0, 2, dequantize_q8_0>;

MUL_MV_MMA_GEN("f32",  float4x4,   1,     dequantize_f32)
MUL_MV_MMA_GEN("f16",  half4x4,    1,     dequantize_f16)
MUL_MV_MMA_GEN("q4_1", block_q4_1, 2,     dequantize_q4_1)
MUL_MV_MMA_GEN("q5_0", block_q5_0, 2,     dequantize_q5_0)
MUL_MV_MMA_GEN("q5_1", block_q5_1, 2,     dequantize_q5_1)
template [[host_name("kernel_mul_mv_mma_q4_K_gen_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 1, block_q4_K, QK_NL, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_mma_q4_K_gen_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 1, block_q4_K, QK_NL, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_mma_q4_K_gen_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 1, block_q4_K, QK_NL, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_mma_q4_K_gen_f32_nt1_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 2, block_q4_K, QK_NL, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_mma_q4_K_gen_f32_nt2_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 2, block_q4_K, QK_NL, dequantize_q4_K>;
template [[host_name("kernel_mul_mv_mma_q4_K_gen_f32_nt4_rt2")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 2, block_q4_K, QK_NL, dequantize_q4_K>;

#if defined(GGML_METAL_HAS_BF16)
MUL_MV_MMA_GEN("bf16",    bfloat4x4,     1,     dequantize_bf16)
#endif
MUL_MV_MMA_GEN("q1_0",    block_q1_0,    8,     dequantize_q1_0)
MUL_MV_MMA_GEN("q2_0",    block_q2_0,    4,     dequantize_q2_0)
MUL_MV_MMA_GEN("mxfp4",   block_mxfp4,   2,     dequantize_mxfp4)
MUL_MV_MMA_GEN("nvfp4",   block_nvfp4,   4,     dequantize_nvfp4)
MUL_MV_MMA_GEN("q2_K",    block_q2_K,    QK_NL, dequantize_q2_K)
MUL_MV_MMA_GEN("q3_K",    block_q3_K,    QK_NL, dequantize_q3_K)
MUL_MV_MMA_GEN("iq2_xxs", block_iq2_xxs, QK_NL, dequantize_iq2_xxs)
MUL_MV_MMA_GEN("iq2_xs",  block_iq2_xs,  QK_NL, dequantize_iq2_xs)
MUL_MV_MMA_GEN("iq2_s",   block_iq2_s,   QK_NL, dequantize_iq2_s)
MUL_MV_MMA_GEN("iq3_xxs", block_iq3_xxs, QK_NL, dequantize_iq3_xxs)
MUL_MV_MMA_GEN("iq3_s",   block_iq3_s,   QK_NL, dequantize_iq3_s)
MUL_MV_MMA_GEN("iq1_s",   block_iq1_s,   QK_NL, dequantize_iq1_s)
MUL_MV_MMA_GEN("iq1_m",   block_iq1_m,   QK_NL, dequantize_iq1_m)
template [[host_name("kernel_mul_mv_mma_iq4_xs_gen_f32_nt1_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<1, 1, block_iq4_xs, QK_NL, dequantize_iq4_xs>;
template [[host_name("kernel_mul_mv_mma_iq4_xs_gen_f32_nt2_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<2, 1, block_iq4_xs, QK_NL, dequantize_iq4_xs>;
template [[host_name("kernel_mul_mv_mma_iq4_xs_gen_f32_nt4_rt1")]] kernel mul_mv_mma_t kernel_mul_mv_mma_gen<4, 1, block_iq4_xs, QK_NL, dequantize_iq4_xs>;
MUL_MV_MMA_GEN("tq2_0",   block_tq2_0,   QK_NL, dequantize_tq2_0)

#undef MUL_MV_MMA_GEN

// SCALE + UNARY(silu) + MUL_MAT + DSV4_HC_PRE (gated) of kernel_hc_pre_mm on 8x8 simdgroup matrices, for 1 to 32 tokens:
// a threadgroup computes the gates of the 8 columns e0 .. e0 + 7 of the NT streams (the W rows c*n_embd + e0 + m, one
// 8-row tile a stream) for 8*RT tokens, its HC_PRE_MMA_NSG simdgroups taking one 64-weight chunk of K = 256 each, laid out
// as kernel_mul_mv_mma_gen (MMA step s of a chunk reads weight 16*(j/2) + 8*(j%2) + s at MMA-k index j). the B values are
// the silu of the scaled down rows, made in registers. the K slices meet in threadgroup memory, where the gates are
// activated and the streams added up
#define HC_PRE_MMA_NSG 4

template<short NT, short RT, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread float4x4 &)>
kernel void kernel_hc_pre_mm_mma(
        constant ggml_metal_kargs_hc_pre_mm & args,
        device const char * src_r,
        device const char * src_w,
        device const char * src_x,
        device       char * dst_s,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint3  tgpg[[threadgroups_per_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NSG = HC_PRE_MMA_NSG;
    constexpr short nth = 32*NSG;
    // outputs (column, token) of a thread in the epilogue
    constexpr short NO  = (64*RT + nth - 1)/nth;

    const int nt = args.nt;
    const int e0 = tgpig.x*8;
    const int t0 = tgpig.y*(8*RT);

    // the SCALE output, a slice a threadgroup
    {
        const int tg = tgpig.y*tgpg.x + tgpig.x;
        const int ng = tgpg.x*tgpg.y;
        for (int i = tg*nth + tiitg; i < args.n_li*nt; i += ng*nth) {
            const int t = i / args.n_li;
            const int k = i % args.n_li;
            device const char * rp = src_r + k*sizeof(float) + t*args.nb_r1;
            float r = *(device const float *) rp;
            for (int ks = 1; ks < args.nsplit; ++ks) {
                r += *(device const float *) (rp + ks*args.nb_rs);
            }
            *(device float *) (dst_s + k*sizeof(float) + t*args.nb_s1) = args.s_scale * r + args.s_bias;
        }
    }

    // the epilogue inputs, loaded before the products
    float xv[NO][NT];
    FOR_UNROLL (short o = 0; o < NO; ++o) {
        const short i  = tiitg + o*nth;
        const int   el = i % 8;
        const int   t  = t0 + i/8;
        FOR_UNROLL (short c = 0; c < NT; ++c) {
            xv[o][c] = i < 64*RT && t < nt ? *(device const float *) (src_x + (e0 + el)*sizeof(float) + c*args.nb_x1 + t*args.nb_x2) : 0.0f;
        }
    }

    const short fm = mul_mv_mma_lane_fm(tiisg);
    const short fn = mul_mv_mma_lane_fn(tiisg);

    const short g  = sgitg; // the 64-weight chunk of this simdgroup
    const int   ci = 4*g + fn/2;

    // A: 16 weights of row fm of each stream tile
    float4x4 w[NT];
    FOR_UNROLL (short c = 0; c < NT; ++c) {
        device const block_q * x = (device const block_q *) (src_w + (uint64_t) (c*args.n_embd + e0 + fm)*args.nb_w1);
        dequantize_func(x + ci/nl, ci%nl, w[c]);
    }

    // B: chunk values 16*(fm/2) + 8*(fm%2) .. +7 of tokens fn and fn + 1 of each 8-token tile, scaled and through silu
    simdgroup_float8x8 mb[RT][8];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short e = 0; e < 2; ++e) {
            const int t = min(t0 + 8*rt + fn + e, nt - 1);
            device const float4 * y = (device const float4 *) (src_r + t*args.nb_r1) + 16*g + 4*(fm/2) + 2*(fm%2);
            float4 a0 = y[0];
            float4 a1 = y[1];
            for (int ks = 1; ks < args.nsplit; ++ks) {
                device const float4 * ys = (device const float4 *) ((device const char *) y + ks*args.nb_rs);
                a0 += ys[0];
                a1 += ys[1];
            }
            FOR_UNROLL (short s = 0; s < 4; ++s) {
                const float u0 = args.s_scale*a0[s] + args.s_bias;
                const float u1 = args.s_scale*a1[s] + args.s_bias;
                mb[rt][s    ].thread_elements()[e] = u0/(1 + exp(-u0));
                mb[rt][s + 4].thread_elements()[e] = u1/(1 + exp(-u1));
            }
        }
    }

    simdgroup_float8x8 mc[RT][NT];
    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short c = 0; c < NT; ++c) {
            mc[rt][c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        }
    }

    FOR_UNROLL (short c = 0; c < NT; ++c) {
        FOR_UNROLL (short s = 0; s < 8; ++s) {
            simdgroup_float8x8 ma;
            ma.thread_elements()[0] = w[c][s/4    ][s%4];
            ma.thread_elements()[1] = w[c][s/4 + 2][s%4];

            FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
                simdgroup_multiply_accumulate(mc[rt][c], ma, mb[rt][s], mc[rt][c]);
            }
        }
    }

    // the K slices of the simdgroups: red[sg][rt][c][64], then the activated gates gs[c][m][8*RT tokens]
    threadgroup float * red = (threadgroup float *) shmem;
    threadgroup float * gs  = red + NSG*RT*NT*64;

    FOR_UNROLL (short rt = 0; rt < RT; ++rt) {
        FOR_UNROLL (short c = 0; c < NT; ++c) {
            red[((sgitg*RT + rt)*NT + c)*64 + 2*tiisg + 0] = mc[rt][c].thread_elements()[0];
            red[((sgitg*RT + rt)*NT + c)*64 + 2*tiisg + 1] = mc[rt][c].thread_elements()[1];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short idx = tiitg; idx < RT*NT*64; idx += nth) {
        float sum = 0.0f;
        FOR_UNROLL (short sg = 0; sg < NSG; ++sg) {
            sum += red[sg*(RT*NT*64) + idx];
        }

        const short rt = idx/(NT*64);
        const short c  = (idx/64) % NT;
        const short l  = (idx % 64)/2;
        const short m  = mul_mv_mma_lane_fm(l);
        const short j  = 8*rt + mul_mv_mma_lane_fn(l) + idx % 2;

        gs[(c*8 + m)*(8*RT) + j] = 1.0f/(1.0f + exp(-sum));
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short o = 0; o < NO; ++o) {
        const short i  = tiitg + o*nth;
        const int   el = i % 8;
        const short j  = i / 8;
        const int   t  = t0 + j;

        if (i < 64*RT && t < nt) {
            float result = 0.0f;
            FOR_UNROLL (short c = 0; c < NT; ++c) {
                result = fma(xv[o][c], gs[(c*8 + el)*(8*RT) + j], result);
            }

            *(device float *) (dst + (e0 + el)*sizeof(float) + t*args.nb_d1) = args.p_scale*result;
        }
    }
}

typedef decltype(kernel_hc_pre_mm_mma<4, 1, block_q8_0, 2, dequantize_q8_0>) kernel_hc_pre_mm_mma_t;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_hc_pre_mm_mma_bf16_rt1")]] kernel kernel_hc_pre_mm_mma_t kernel_hc_pre_mm_mma<4, 1, bfloat4x4,  1, dequantize_bf16>;
template [[host_name("kernel_hc_pre_mm_mma_bf16_rt2")]] kernel kernel_hc_pre_mm_mma_t kernel_hc_pre_mm_mma<4, 2, bfloat4x4,  1, dequantize_bf16>;
template [[host_name("kernel_hc_pre_mm_mma_bf16_rt4")]] kernel kernel_hc_pre_mm_mma_t kernel_hc_pre_mm_mma<4, 4, bfloat4x4,  1, dequantize_bf16>;
#endif
template [[host_name("kernel_hc_pre_mm_mma_q8_0_rt1")]] kernel kernel_hc_pre_mm_mma_t kernel_hc_pre_mm_mma<4, 1, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_hc_pre_mm_mma_q8_0_rt2")]] kernel kernel_hc_pre_mm_mma_t kernel_hc_pre_mm_mma<4, 2, block_q8_0, 2, dequantize_q8_0>;
template [[host_name("kernel_hc_pre_mm_mma_q8_0_rt4")]] kernel kernel_hc_pre_mm_mma_t kernel_hc_pre_mm_mma<4, 4, block_q8_0, 2, dequantize_q8_0>;
