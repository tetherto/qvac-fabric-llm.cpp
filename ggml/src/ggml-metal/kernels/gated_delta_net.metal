#include "common.h"

constant short FC_gated_delta_net_ne20 [[function_constant(FC_GATED_DELTA_NET + 0)]];
constant short FC_gated_delta_net_ne30 [[function_constant(FC_GATED_DELTA_NET + 1)]];
constant short FC_gated_delta_net_K    [[function_constant(FC_GATED_DELTA_NET + 2)]];
constant short FC_gated_delta_net_nt   [[function_constant(FC_GATED_DELTA_NET + 3)]];
// raw gates (G == 1): g is the raw alpha and b the raw beta, activated as g = softplus(g + dt)*a and b = sigmoid(b),
// with the arithmetic of the ADD, SOFTPLUS + MUL and SIGMOID kernels they replace
constant bool  FC_gated_delta_net_raw  [[function_constant(FC_GATED_DELTA_NET + 4)]];
// tree (ggml_gated_delta_net_tree): token t continues the state after token par[t], which it reads back from that token's
// snapshot (every token has one, written by the same thread), or the initial state for par[t] < 0
constant bool  FC_gated_delta_net_tree [[function_constant(FC_GATED_DELTA_NET + 5)]];

static inline float gdn_dot(float  a, float  b) { return a * b; }
static inline float gdn_dot(float2 a, float2 b) { return dot(a, b); }
static inline float gdn_dot(float4 a, float4 b) { return dot(a, b); }

template<typename T, short NSG>
kernel void kernel_gated_delta_net_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        device const char * gdt,
        device const char * ga,
        device const int32_t * par,
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gated_delta_net_ne20
#define G   FC_gated_delta_net_ne30
#define K   FC_gated_delta_net_K

    static_assert(sizeof(T) == NSG * sizeof(float), "");

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    const uint i23 = tgpig.z; // B (n_seqs)
    const uint i21 = tgpig.y; // H (head)
    const uint i20 = tgpig.x * ntg.y + ty;

    if (i20 >= (uint) S_v) {
        return;
    }

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;
    const uint iq3 = i23 / (args.ne23 / args.ne03);
    const uint ik3 = i23 / (args.ne23 / args.ne13);

    const float scale = 1.0f / sqrt((float)S_v);

    // state is stored transposed: M[i20][is] = S[is][i20], so row i20 is contiguous
    const uint state_in_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;
    device const T * s_ptr = (device const T *) ((device const float *) (s) + state_in_base);

    T ls = s_ptr[tx];

    device float * dst_attn = (device float *) (dst) + (i23*args.ne22*args.ne21 + i21)*S_v + i20;

    device const float * q_ptr = (device const float *) (q + iq3*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + ik3*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21);

    // the gates of a head are adjacent; the tokens and sequences may be strided (raw gates are views of one matmul)
    device const float * b_ptr = (device const float *) (b) + i23*args.nbt2 + i21;
    device const float * g_ptr = (device const float *) (g) + i23*args.ng2  + i21*G;

    const uint attn_size = args.ne22 * args.ne21 * S_v * args.ne23;
    const uint state_size_per_snap = S_v * S_v * args.ne21 * args.ne23;
    const uint state_out_base = (i23*args.ne21 + i21)*S_v*S_v + i20*S_v;

    device float * state_base = args.nb_out > 0 ?
        (device float *) dst_fuse :
        (device float *) dst + attn_size;

    const short ntok = FC_gated_delta_net_nt > 0 ? FC_gated_delta_net_nt : args.ne22;

    for (short t = 0; t < ntok; t++) {
        if (FC_gated_delta_net_tree && t > 0) {
            const int p = par[t];
            if (p != t - 1) {
                const uint64_t ns_slot = args.nb_out > 0 ? args.nb_out : state_size_per_snap;
                ls = p < 0 ? s_ptr[tx] : ((device const T *) (state_base + (uint64_t) (ntok - 1 - p) * ns_slot + state_out_base))[tx];
            }
        }

        const T kt = ((device const T *) k_ptr)[tx];
        const T qt = ((device const T *) q_ptr)[tx];

        if (G == 1) {
            float gv = g_ptr[0];
            float bv = b_ptr[0];
            if (FC_gated_delta_net_raw) {
                const float t = g_ptr[0] + ((device const float *) gdt)[i21];
                gv = select(log(1 + exp(t)), t, t > 20) * ((device const float *) ga)[i21];
                bv = 1 / (1 + exp(-b_ptr[0]));
            }
            const float g_exp = exp(gv);
            const float s_k = simd_sum(gdn_dot(ls, kt));
            const float d = (v_ptr[i20] - g_exp * s_k) * bv;
            ls = ls * g_exp + kt * d;
        } else {
            const T ge = exp(((device const T *) g_ptr)[tx]);
            const float s_k = simd_sum(gdn_dot(ls * ge, kt));
            const float d = (v_ptr[i20] - s_k) * b_ptr[0];
            ls = ls * ge + kt * d;
        }

        const float y = simd_sum(gdn_dot(ls, qt));

        if (tx == 0) {
            dst_attn[t*args.ne21*S_v] = y*scale;
        }

        q_ptr += args.ns02;
        k_ptr += args.ns12;
        v_ptr += args.ns22;

        b_ptr += args.nbt1;
        g_ptr += args.ng1;

        if (K > 1) {
            const uint64_t ns_slot = args.nb_out > 0 ? args.nb_out : state_size_per_snap;
            const int target_slot = (int) ntok - 1 - (int) t;
            if (target_slot >= 0 && target_slot < (int) K) {
                device T * dst_state = (device T *) (state_base + (uint64_t) target_slot * ns_slot + state_out_base);
                dst_state[tx] = ls;
            }
        }
    }

    if (K == 1) {
        device T * dst_state = (device T *) (state_base + state_out_base);
        dst_state[tx] = ls;
    }

#undef S_v
#undef G
#undef K
}

typedef decltype(kernel_gated_delta_net_impl<float4, 4>) kernel_gated_delta_net_t;

template [[host_name("kernel_gated_delta_net_f32_1")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_f32_2")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<float4, 4>;

// prompt batches of the delta net (the c8 conditions: heads of 128, scalar gates, one final state) as a sequential scan
// with the state in registers, after Splash's prefill_gdn_scan: a threadgroup carries 16 rows (value dims) of a head's
// 128 x 128 state through all the tokens; a lane holds 16 key columns of one row, 8 lanes a row, so a dot product over
// the keys takes 3 shuffles. Blocks of 16 tokens of k, q, v and the gates are staged in threadgroup memory while the
// next block is loaded into registers, so the dependent per-token chain reads threadgroup memory only. The arithmetic
// is kernel_gated_delta_net_impl's with the decay applied before the dot with k
// grid: (128/ROWS row groups, H_v, n_seqs), NT threads: ROWS = NT/8 state rows a threadgroup, whose staged keys and
// queries serve them all
template<short NT>
kernel void kernel_gated_delta_net_scan_impl(
        constant ggml_metal_kargs_gated_delta_net & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * dst,
        device       char * dst_fuse,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short D    = 128;          // key and value dims of a head
    constexpr short NCOL = 16;           // key columns of a lane
    constexpr short LPR  = D/NCOL;       // lanes of a row
    constexpr short ROWS = (NT/32)*(32/LPR);
    constexpr short BLK  = 16;           // tokens of a staged block
    constexpr short NKQ  = BLK*D/(4*NT); // float4 of keys (and of queries) a thread stages a block

    static_assert(BLK*D % (4*NT) == 0, "the keys and queries of a block split evenly over the threads");
    static_assert(BLK*ROWS <= NT*4, "the values of a block take at most a float4 a thread");

    const int i23 = tgpig.z; // sequence
    const int i21 = tgpig.y; // value head
    const int rg  = tgpig.x; // row group

    const int row = sgitg*(32/LPR) + tiisg/LPR;
    const int col = (tiisg%LPR)*NCOL;
    const int i20 = rg*ROWS + row;

    const int i01 = i21 % args.ne01;
    const int i11 = i21 % args.ne11;
    const int iq3 = i23 / (args.ne23 / args.ne03);
    const int ik3 = i23 / (args.ne23 / args.ne13);

    const float scale = 1.0f/sqrt((float) D);

    threadgroup float * sk = (threadgroup float *) shmem; // [BLK, D]    keys
    threadgroup float * sq = sk + BLK*D;                   // [BLK, D]    queries
    threadgroup float * sv = sq + BLK*D;                   // [BLK, ROWS] values of the rows
    threadgroup float * sg = sv + BLK*ROWS;                // [BLK]       exp(g)
    threadgroup float * sb = sg + BLK;                     // [BLK]       beta

    // the state is stored transposed: M[i20][is] = S[is][i20], so a row is contiguous
    const uint64_t st_off = ((uint64_t) (i23*args.ne21 + i21)*D + i20)*D + col;

    float4 st[NCOL/4];
    FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
        st[c] = ((device const float4 *) ((device const float *) s + st_off))[c];
    }

    device const float * q_ptr = (device const float *) (q + iq3*args.nb03 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + ik3*args.nb13 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i23*args.nb23 + i21*args.nb21) + rg*ROWS;
    device const float * g_ptr = (device const float *) (g) + i23*args.ng2  + i21;
    device const float * b_ptr = (device const float *) (b) + i23*args.nbt2 + i21;

    const int T = args.ne22;

    float4 kf[NKQ];
    float4 qf[NKQ];
    float4 vf = 0.0f;
    float  gf = 0.0f;
    float  bf = 0.0f;

    // registers of tokens past T keep stale values: they are staged but never read
    auto fetch = [&](int t0) {
        FOR_UNROLL (short n = 0; n < NKQ; ++n) {
            const int e = (n*NT + tiitg)*4;
            const int t = t0 + e/D;
            if (t < T) {
                kf[n] = *((device const float4 *) (k_ptr + (int64_t) t*args.ns12 + e%D));
                qf[n] = *((device const float4 *) (q_ptr + (int64_t) t*args.ns02 + e%D));
            }
        }
        if (tiitg < BLK*ROWS/4) {
            const int e = tiitg*4;
            const int t = t0 + e/ROWS;
            if (t < T) {
                vf = *((device const float4 *) (v_ptr + (int64_t) t*args.ns22 + e%ROWS));
            }
        }
        if (tiitg < BLK) {
            const int t = t0 + tiitg;
            if (t < T) {
                gf = exp(g_ptr[(int64_t) t*args.ng1]);
                bf = b_ptr[(int64_t) t*args.nbt1];
            }
        }
    };

    auto stage = [&]() {
        FOR_UNROLL (short n = 0; n < NKQ; ++n) {
            const int e = (n*NT + tiitg)*4;
            *((threadgroup float4 *) (sk + e)) = kf[n];
            *((threadgroup float4 *) (sq + e)) = qf[n];
        }
        if (tiitg < BLK*ROWS/4) {
            *((threadgroup float4 *) (sv + tiitg*4)) = vf;
        }
        if (tiitg < BLK) {
            sg[tiitg] = gf;
            sb[tiitg] = bf;
        }
    };

    device float * dst_attn = (device float *) (dst) + ((int64_t) i23*args.ne22*args.ne21 + i21)*D + i20;

    fetch(0);
    stage();

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t0 = 0; t0 < T; t0 += BLK) {
        const bool more = t0 + BLK < T;
        if (more) {
            fetch(t0 + BLK);
        }

        const int cnt = min((int) BLK, T - t0);

        for (int t = 0; t < cnt; ++t) {
            const float gd = sg[t];
            const float bb = sb[t];

            threadgroup const float4 * kk = (threadgroup const float4 *) (sk + t*D + col);
            threadgroup const float4 * qq = (threadgroup const float4 *) (sq + t*D + col);

            float4 p = 0.0f;
            FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
                st[c] *= gd;
                p = fma(st[c], kk[c], p);
            }

            float m = (p.x + p.y) + (p.z + p.w);
            m += simd_shuffle_xor(m, 1);
            m += simd_shuffle_xor(m, 2);
            m += simd_shuffle_xor(m, 4);

            const float dl = (sv[t*ROWS + row] - m)*bb;

            p = 0.0f;
            FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
                st[c] = fma(kk[c], dl, st[c]);
                p = fma(st[c], qq[c], p);
            }

            float y = (p.x + p.y) + (p.z + p.w);
            y += simd_shuffle_xor(y, 1);
            y += simd_shuffle_xor(y, 2);
            y += simd_shuffle_xor(y, 4);

            if (tiisg % LPR == 0) {
                dst_attn[(int64_t) (t0 + t)*args.ne21*D] = y*scale;
            }
        }

        if (more) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            stage();
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint64_t attn_size = (uint64_t) args.ne22*args.ne21*D*args.ne23;

    device float * state_base = args.nb_out > 0 ? (device float *) dst_fuse : (device float *) dst + attn_size;

    FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
        ((device float4 *) (state_base + st_off))[c] = st[c];
    }
}

typedef decltype(kernel_gated_delta_net_scan_impl<128>) kernel_gated_delta_net_scan_t;

template [[host_name("kernel_gated_delta_net_scan_128")]] kernel kernel_gated_delta_net_scan_t kernel_gated_delta_net_scan_impl<128>;
template [[host_name("kernel_gated_delta_net_scan_256")]] kernel kernel_gated_delta_net_scan_t kernel_gated_delta_net_scan_impl<256>;
template [[host_name("kernel_gated_delta_net_scan_512")]] kernel kernel_gated_delta_net_scan_t kernel_gated_delta_net_scan_impl<512>;

constant short FC_gdn_deferred_S_v [[function_constant(FC_GATED_DELTA_NET_DEFERRED + 0)]];
constant short FC_gdn_deferred_G   [[function_constant(FC_GATED_DELTA_NET_DEFERRED + 1)]];
constant short FC_gdn_deferred_K   [[function_constant(FC_GATED_DELTA_NET_DEFERRED + 2)]];
constant short FC_gdn_deferred_RPS [[function_constant(FC_GATED_DELTA_NET_DEFERRED + 3)]];
// the gated RMS norm of the output heads after the scan, made by the last threadgroup of each head (see the norm_ args)
constant bool  FC_gdn_deferred_norm [[function_constant(FC_GATED_DELTA_NET_DEFERRED + 4)]];

#define GDN_DEFERRED_RPS_MAX 8
// the longest path of a tree verify block (K, see ggml_metal_device_supports_op)
#define GDN_DEFERRED_K_MAX 16

// one recurrence step on a state row, the same arithmetic as kernel_gated_delta_net_impl
template<typename T>
static inline void gdn_deferred_step_1(thread T & ls, T kt, float v, float g_exp, float beta) {
    const float s_k = simd_sum(gdn_dot(ls, kt));
    const float d = (v - g_exp * s_k) * beta;
    ls = ls * g_exp + kt * d;
}

template<typename T>
static inline void gdn_deferred_step_g(thread T & ls, T kt, float v, T ge, float beta) {
    const float s_k = simd_sum(gdn_dot(ls * ge, kt));
    const float d = (v - s_k) * beta;
    ls = ls * ge + kt * d;
}

// gated delta net with a deferred state commit, see ggml_gated_delta_net_deferred.
// each simdgroup owns RPS consecutive state rows, so one load of the k and q vectors serves RPS rows:
// replay the pending recorded rows into the base, then run the block, writing the new base when the
// block reaches it and recording the last R rows.
// the base may be written in place (fused into the cache cpy): each simdgroup reads its rows before
// writing them and no other simdgroup touches those rows.
template<typename T, short NSG>
kernel void kernel_gated_delta_net_deferred_impl(
        constant ggml_metal_kargs_gated_delta_net_deferred & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * rec,
        device const char * rec_idx,
        device       char * dst,
        device       char * dst_fuse,
        device const char * dt,
        device const char * a,
        device const char * zg,
        device const char * wn,
        device       char * nout,
        device atomic_uint * cnt,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tgpg [[threadgroups_per_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3   ntg[[threads_per_threadgroup]])  {
#define S_v FC_gdn_deferred_S_v
#define G   FC_gdn_deferred_G
#define K   FC_gdn_deferred_K
#define RPS FC_gdn_deferred_RPS

    static_assert(sizeof(T) == NSG * sizeof(float), "");

    const uint tx = tpitg.x;
    const uint ty = tpitg.y;

    // a ragged batch puts the seq first in the grid: the GPU hands each core a run of consecutive threadgroups, so
    // with the seq last the threadgroups of a long seq crowd a few cores (M5 Ultra, Qwen4-35B-A3B gdn, seqs of
    // 256 + 1 + 1 + 1 tokens: 538 us as the seq last, 256 tokens alone 148 us)
    const uint i23  = args.ragged ? tgpig.x : tgpig.z; // seq
    const uint i21  = args.ragged ? tgpig.z : tgpig.y; // v head
    const uint igr  = args.ragged ? tgpig.y : tgpig.x; // group of state rows
    const uint row0 = (igr * ntg.y + ty) * RPS; // first state row of this simdgroup

    if (row0 >= (uint) S_v) {
        return;
    }

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;
    const uint H   = args.ne21;

    const float scale = 1.0f / sqrt((float) S_v);

    device const char * s_rows = s + i23*args.nb53 + i21*args.nb52 + row0*args.nb51;

    // tree verify ((n_idx - 2*ragged) > 3): {pending, read_row, write_row, path[K], parents[K]}, then {tok_off, n_tok} if ragged
    device const int * idx = (device const int *) rec_idx + args.n_idx*i23;
    const bool tree    = args.n_idx - 2*args.ragged > 3;
    const int  pending = clamp(idx[0], 0, (int) K);

    // the input sequence and first token of this seq, and its token count
    const uint i3   = args.ragged ? 0 : i23;
    const int  tok0 = args.ragged ? idx[args.n_idx - 2] : 0;
    const int  ntok = args.ragged ? idx[args.n_idx - 1] : args.ne22;

    // the seqs kernel_gated_delta_net_verify takes in the same ragged batch
    if (ntok <= args.skip_ntok) {
        return;
    }

    T ls[GDN_DEFERRED_RPS_MAX];
    for (short r = 0; r < RPS; ++r) {
        ls[r] = ((device const T *) (s_rows + r*args.nb51))[tx];
    }

    device const float * rec_in  = (device const float *) (rec + (uint64_t) idx[1]*args.nb61);
    device       float * rec_out = (device       float *) (rec + (uint64_t) idx[2]*args.nb61);

    float vv[GDN_DEFERRED_RPS_MAX];

    for (int pp = 0; pp < pending; ++pp) {
        // the recorded row of replay step pp: the accepted path of a recorded tree
        const int p = tree ? idx[3 + pp] : pp;
        const T kt = ((device const T *) (rec_in + (p*args.ne11 + i11)*S_v))[tx];
        const float bb = rec_in[args.rec_b + p*H + i21];
        device const float * vp = rec_in + args.rec_v + (p*H + i21)*S_v + row0;
        for (short r = 0; r < RPS; ++r) {
            vv[r] = vp[r];
        }
        device const float * gp = rec_in + args.rec_g + (p*H + i21)*G;
        if (G == 1) {
            const float g_exp = exp(gp[0]);
            for (short r = 0; r < RPS; ++r) {
                gdn_deferred_step_1(ls[r], kt, vv[r], g_exp, bb);
            }
        } else {
            const T ge = exp(((device const T *) gp)[tx]);
            for (short r = 0; r < RPS; ++r) {
                gdn_deferred_step_g(ls[r], kt, vv[r], ge, bb);
            }
        }
    }

    // the state after the replay, which a tree token whose parent is not the previous token restarts from
    T ls_base[GDN_DEFERRED_RPS_MAX];
    if (tree) {
        for (short r = 0; r < RPS; ++r) {
            ls_base[r] = ls[r];
        }
    }

    const int R      = min(ntok, (int) K);
    const int t_base = ntok - R;

    const uint attn_size  = args.ne22 * H * S_v * args.ne23;
    const uint state_offs = (i23*H + i21)*S_v*S_v + row0*S_v;

    device float * base_out = (args.fused ? (device float *) dst_fuse : (device float *) dst + attn_size) + state_offs;

    device float * dst_attn = (device float *) dst + ((i3*args.ne22 + tok0)*H + i21)*S_v + row0;

    device const float * q_ptr = (device const float *) (q + i3*args.nb03 + (uint64_t) tok0*args.nb02 + i01*args.nb01);
    device const float * k_ptr = (device const float *) (k + i3*args.nb13 + (uint64_t) tok0*args.nb12 + i11*args.nb11);
    device const float * v_ptr = (device const float *) (v + i3*args.nb23 + (uint64_t) tok0*args.nb22 + i21*args.nb21) + row0;

    device const float * b_ptr = (device const float *) (b + i3*args.nb43 + (uint64_t) tok0*args.nb42 + i21*args.nb41);
    device const float * g_ptr = (device const float *) (g + i3*args.nb33 + (uint64_t) tok0*args.nb32 + i21*args.nb31);

    const float dt_h = args.gates ? ((device const float *) dt)[i21] : 0.0f;
    const float a_h  = args.gates ? ((device const float *) a)[i21]  : 0.0f;

    // the inputs of token 0 of the block, for the ancestors of a tree token
    device const char * k0 = (device const char *) k_ptr;
    device const char * v0 = (device const char *) v_ptr;
    device const char * b0 = (device const char *) b_ptr;
    device const char * g0 = (device const char *) g_ptr;

    // a tree block that starts at the base (a verify block, t_base == 0): each token's output from its query carried up
    // its path to the base, as Splash's tree verify does. A step S' = g S (I - beta k k^T) + beta v k^T gives
    // S' z = S (g (z - c k)) + c v with c = beta (k . z), so S_t q_t = S_base z + sum_u c_u v_u over the path's tokens u,
    // and the state is never advanced: no re-run of the ancestors' updates on every state row for each branch token.
    // Not bit-identical to the scan (args.tree_q = 0 keeps the scan)
    const bool tree_q = tree && args.tree_q && t_base == 0;

    for (int t = 0; t < ntok; t++) {
        if (t == t_base) {
            for (short r = 0; r < RPS; ++r) {
                ((device T *) (base_out + r*S_v))[tx] = ls[r];
            }
        }

        // a tree token whose parent is not the previous token: the base, then its ancestors from the root on. a block of
        // more than K tokens is a chain: its base is the state at t_base, which only a chain reaches
        const int par = tree && ntok <= (int) K ? idx[3 + K + t] : t - 1;
        if (par != t - 1 && !tree_q) {
            for (short r = 0; r < RPS; ++r) {
                ls[r] = ls_base[r];
            }
            int anc[GDN_DEFERRED_K_MAX];
            int n_anc = 0;
            for (int u = par; u >= 0 && n_anc < GDN_DEFERRED_K_MAX; u = idx[3 + K + u]) {
                anc[n_anc++] = u;
            }
            for (int i = n_anc - 1; i >= 0; --i) {
                const int u = anc[i];
                const T ku = *((device const T *) (k0 + (uint64_t) u*args.nb12) + tx);
                device const float * vu = (device const float *) (v0 + (uint64_t) u*args.nb22);
                for (short r = 0; r < RPS; ++r) {
                    vv[r] = vu[r];
                }
                device const float * gu = (device const float *) (g0 + (uint64_t) u*args.nb32);
                float gv = G == 1 ? gu[0] : 0.0f;
                float bv = *((device const float *) (b0 + (uint64_t) u*args.nb42));
                if (args.gates) {
                    const float x = gv + dt_h;
                    gv = ((x > 20.0f) ? x : log(1.0f + exp(x))) * a_h;
                    bv = 1.0f/(1.0f + exp(-bv));
                }
                if (G == 1) {
                    const float g_exp = exp(gv);
                    for (short r = 0; r < RPS; ++r) {
                        gdn_deferred_step_1(ls[r], ku, vv[r], g_exp, bv);
                    }
                } else {
                    const T ge = exp(((device const T *) gu)[tx]);
                    for (short r = 0; r < RPS; ++r) {
                        gdn_deferred_step_g(ls[r], ku, vv[r], ge, bv);
                    }
                }
            }
        }

        const T kt = ((device const T *) k_ptr)[tx];
        const T qt = ((device const T *) q_ptr)[tx];
        for (short r = 0; r < RPS; ++r) {
            vv[r] = v_ptr[r];
        }

        // the scalar gate (G == 1) and beta, activated here for raw gates
        float gv = G == 1 ? g_ptr[0] : 0.0f;
        float bv = b_ptr[0];
        if (args.gates) {
            const float x = gv + dt_h;
            gv = ((x > 20.0f) ? x : log(1.0f + exp(x))) * a_h;
            bv = 1.0f/(1.0f + exp(-bv));
        }

        if (t >= t_base) {
            const int rr = t - t_base;
            if (i21 < (uint) args.ne11 && row0 == 0) {
                ((device T *) (rec_out + (rr*args.ne11 + i21)*S_v))[tx] = kt;
            }
            if (tx == 0) {
                for (short r = 0; r < RPS; ++r) {
                    rec_out[args.rec_v + (rr*H + i21)*S_v + row0 + r] = vv[r];
                }
            }
            if (row0 == 0) {
                if (G == 1) {
                    if (tx == 0) {
                        rec_out[args.rec_g + rr*H + i21] = gv;
                    }
                } else {
                    ((device T *) (rec_out + args.rec_g + (rr*H + i21)*G))[tx] = ((device const T *) g_ptr)[tx];
                }
                if (tx == 0) {
                    rec_out[args.rec_b + rr*H + i21] = bv;
                }
            }
        }

        float y[GDN_DEFERRED_RPS_MAX];
        if (tree_q) {
            // the token's own step, then its ancestors' up to the root of the block
            T     z = qt;
            float acc[GDN_DEFERRED_RPS_MAX];
            {
                const float c = bv * simd_sum(gdn_dot(kt, z));
                for (short r = 0; r < RPS; ++r) {
                    acc[r] = c * vv[r];
                }
                if (G == 1) {
                    z = exp(gv) * (z - c * kt);
                } else {
                    z = exp(((device const T *) g_ptr)[tx]) * (z - c * kt);
                }
            }
            // as many ancestors as the scan replays at most (bad parents stop there instead of looping)
            int n_up = 0;
            for (int u = par; u >= 0 && n_up < GDN_DEFERRED_K_MAX; u = ntok <= (int) K ? idx[3 + K + u] : u - 1, ++n_up) {
                const T ku = *((device const T *) (k0 + (uint64_t) u*args.nb12) + tx);
                device const float * vu = (device const float *) (v0 + (uint64_t) u*args.nb22);
                device const float * gu = (device const float *) (g0 + (uint64_t) u*args.nb32);
                float gvu = G == 1 ? gu[0] : 0.0f;
                float bvu = *((device const float *) (b0 + (uint64_t) u*args.nb42));
                if (args.gates) {
                    const float x = gvu + dt_h;
                    gvu = ((x > 20.0f) ? x : log(1.0f + exp(x))) * a_h;
                    bvu = 1.0f/(1.0f + exp(-bvu));
                }
                const float c = bvu * simd_sum(gdn_dot(ku, z));
                for (short r = 0; r < RPS; ++r) {
                    acc[r] += c * vu[r];
                }
                if (G == 1) {
                    z = exp(gvu) * (z - c * ku);
                } else {
                    z = exp(((device const T *) gu)[tx]) * (z - c * ku);
                }
            }
            // the base: the rows after the replay, which this mode never advances
            for (short r = 0; r < RPS; ++r) {
                y[r] = simd_sum(gdn_dot(ls[r], z)) + acc[r];
            }
        } else {
            if (G == 1) {
                const float g_exp = exp(gv);
                for (short r = 0; r < RPS; ++r) {
                    gdn_deferred_step_1(ls[r], kt, vv[r], g_exp, bv);
                }
            } else {
                const T ge = exp(((device const T *) g_ptr)[tx]);
                for (short r = 0; r < RPS; ++r) {
                    gdn_deferred_step_g(ls[r], kt, vv[r], ge, bv);
                }
            }

            for (short r = 0; r < RPS; ++r) {
                y[r] = simd_sum(gdn_dot(ls[r], qt));
            }
        }

        if (tx == 0) {
            for (short r = 0; r < RPS; ++r) {
                if (FC_gdn_deferred_norm) {
                    // the last threadgroup of the head reads these back: an atomic store lands in the shared cache, not
                    // in this core's (the threadgroups of a head write different parts of the same lines)
                    atomic_store_explicit((device atomic_uint *) (dst_attn + t*H*S_v + r), as_type<uint>(y[r]*scale), memory_order_relaxed);
                } else {
                    dst_attn[t*H*S_v + r] = y[r]*scale;
                }
            }
        }

        q_ptr = (device const float *) ((device const char *) q_ptr + args.nb02);
        k_ptr = (device const float *) ((device const char *) k_ptr + args.nb12);
        v_ptr = (device const float *) ((device const char *) v_ptr + args.nb22);

        b_ptr = (device const float *) ((device const char *) b_ptr + args.nb42);
        g_ptr = (device const float *) ((device const char *) g_ptr + args.nb32);
    }

    if (FC_gdn_deferred_norm) {
        // the gated RMS norm of the head's outputs over its S_v rows, as GGML_METAL_FUSION_RMS_NORM_GATE makes it:
        // sigmoid(z)*((y*scale)*w). the last threadgroup of the head to finish its rows makes it for every row and token,
        // the other threadgroups' outputs read back from dst, and zeroes the count for the next dispatch.
        // both the atomic outputs and the fences are needed (M5 Ultra): without the fences the count can be seen before
        // the outputs (test-backend-ops fails), with plain stores and loads tree verify reads stale lines (DFlash2 accepts
        // 1.5 tokens a step instead of 2.2). the host merges the norm only where the kernels build as MSL 4.0
#if __METAL_VERSION__ >= 320
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif
        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

        threadgroup bool * last = (threadgroup bool *) shmem;
        device atomic_uint * c = cnt + args.norm_cnt + i23*H + i21;
        if (tx == 0 && ty == 0) {
            const uint n_grp = args.ragged ? tgpg.y : tgpg.x;
            const uint prev  = atomic_fetch_add_explicit(c, 1u, memory_order_relaxed);
            *last = prev == n_grp - 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!*last) {
            return;
        }
#if __METAL_VERSION__ >= 320
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
#endif

        const T wv = ((device const T *) wn)[tx];
        for (int t = ty; t < ntok; t += ntg.y) {
            const uint64_t gt = (uint64_t) i3*args.ne22 + tok0 + t; // the token in the batch

            // atomic loads: past this core's cache, which may hold stale copies of the lines the others wrote
            device atomic_uint * ap = (device atomic_uint *) ((device float *) dst + (gt*H + i21)*S_v) + tx*NSG;
            T av;
            thread float * avf = (thread float *) &av;
            for (short e = 0; e < NSG; ++e) {
                avf[e] = as_type<float>(atomic_load_explicit(ap + e, memory_order_relaxed));
            }

            const float mean  = simd_sum(gdn_dot(av, av))/S_v;
            const float scale = 1.0f/sqrt(mean + args.norm_eps);
            const T     zv    = ((device const T *) (zg + gt*args.nbz2 + i21*args.nbz1))[tx];

            ((device T *) (nout + gt*args.nbo2 + i21*args.nbo1))[tx] = (1/(1 + exp(-zv)))*((av*scale)*wv);
        }

        if (tx == 0 && ty == 0) {
            atomic_store_explicit(c, 0u, memory_order_relaxed);
        }
    }

#undef S_v
#undef G
#undef K
#undef RPS
}

typedef decltype(kernel_gated_delta_net_deferred_impl<float4, 4>) kernel_gated_delta_net_deferred_t;

template [[host_name("kernel_gated_delta_net_deferred_f32_1")]] kernel kernel_gated_delta_net_deferred_t kernel_gated_delta_net_deferred_impl<float,  1>;
template [[host_name("kernel_gated_delta_net_deferred_f32_2")]] kernel kernel_gated_delta_net_deferred_t kernel_gated_delta_net_deferred_impl<float2, 2>;
template [[host_name("kernel_gated_delta_net_deferred_f32_4")]] kernel kernel_gated_delta_net_deferred_t kernel_gated_delta_net_deferred_impl<float4, 4>;

#if __METAL_VERSION__ >= 320
// never dispatched: its presence tells the host that the kernels above were built with the device-scope fences of the
// gated norm (FC_gdn_deferred_norm), which a library built below MSL 3.2 lacks (ggml_metal_op_gated_delta_net_deferred)
kernel void kernel_gated_delta_net_deferred_fences() {}
#endif

// the gated RMS norm of the output heads in kernel_gated_delta_net_verify (its threadgroup holds a whole head)
constant bool FC_gdn_verify_norm [[function_constant(FC_GATED_DELTA_NET_DEFERRED + 5)]];

#define GDN_VERIFY_S 128

// a lane's partial dot product summed over the 8 lanes of its row
static inline float gdn_verify_sum8(float x) {
    x += simd_shuffle_xor(x, 1);
    x += simd_shuffle_xor(x, 2);
    x += simd_shuffle_xor(x, 4);
    return x;
}

// gated delta net with a deferred state commit (ggml_gated_delta_net_deferred) for verify blocks: seqs of at most
// args.nt_max <= K tokens, so each block starts at the base (t_base == 0); heads of 128 and scalar gates. A threadgroup is
// one v head of one seq and holds all 128 of its state rows (as Splash's verify kernel does):
// - prologue: the gates, the pending rows (up to args.kp_max staged, the rest read from the record), the head's v values
//   of the block (vv[row][token]) and the block's record, once a threadgroup
// - transform, one simdgroup a token: the token's query carried up its path to the base. A step S' = g S (I - beta k k^T) +
//   beta v k^T gives S' z = S (g (z - c k)) + c v with c = beta (k . z), so S_t q_t = S_base z + sum_u c_u v_u over the
//   tokens u of its path (the tree_q mode of kernel_gated_delta_net_deferred_impl). The state is never advanced through
//   the block: a token's output is one reduction a state row whatever its depth, and a tree re-runs no ancestors
// - scan: each simdgroup takes 4 state rows at a time, 8 lanes a row and 16 columns a lane (32i + 4j + e for lane j of
//   the row), with the next 4 rows loaded ahead. It folds the pending rows into them as the deferred kernel's replay does,
//   stores them as the new base (in place is fine: the simdgroup reads its rows before it writes them, and no other one
//   touches them), then makes every token's output, the lanes adding the path terms before the reduction
// - the gated RMS norm of the head's outputs (FC_gdn_verify_norm), read back from dst after a device barrier
// Not bit-identical to the deferred kernel: the outputs take the path form, and the reductions run in another order.
// grid: (seqs, v heads), 32*NSG threads; seqs of more than args.nt_max tokens are left to the deferred kernel
template<short NSG>
kernel void kernel_gated_delta_net_verify_impl(
        constant ggml_metal_kargs_gated_delta_net_deferred & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * rec,
        device const char * rec_idx,
        device       char * dst,
        device       char * dst_fuse,
        device const char * dt,
        device const char * a,
        device const char * zg,
        device const char * wn,
        device       char * nout,
        device atomic_uint * cnt,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
#define K FC_gdn_deferred_K
    constexpr short S   = GDN_VERIFY_S;
    constexpr short NTH = NSG*32;
    constexpr short NB  = S/(NSG*4); // batches of 4 rows a simdgroup
    constexpr short CS  = GGML_METAL_GDN_VERIFY_NT_MAX; // the path coefficients of a token: one a lane
    static_assert(NB*NSG*4 == S, "");
    static_assert(CS == N_SIMDWIDTH, "a token's path coefficients are one a lane of its simdgroup");

    const uint i23 = tgpig.x; // seq
    const uint i21 = tgpig.y; // v head

    device const int * idx = (device const int *) rec_idx + args.n_idx*i23;

    const uint i3   = args.ragged ? 0 : i23;
    const int  tok0 = args.ragged ? idx[args.n_idx - 2] : 0;
    const int  ntok = args.ragged ? idx[args.n_idx - 1] : args.ne22;

    // no tokens: the deferred kernel writes nothing either; more than nt_max: the deferred kernel's
    if (ntok <= 0 || ntok > args.nt_max) {
        return;
    }

    const short gq = tiisg/8; // the row of the lane among the batch's 4
    const short jl = tiisg%8; // its columns: 32i + 4jl + e

    // the first rows of the state, before anything else
    device const char * s_head = s + i23*args.nb53 + i21*args.nb52;

    float4 ls[4];
    for (short i = 0; i < 4; ++i) {
        ls[i] = ((device const float4 *) (s_head + (sgitg*4 + gq)*args.nb51))[8*i + jl];
    }

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;
    const uint H   = args.ne21;

    const bool tree    = args.n_idx - 2*args.ragged > 3;
    const int  pending = clamp(idx[0], 0, (int) K);
    const int  NT      = args.nt_max;
    const int  KP      = args.kp_max;
    const int  NV      = NT + KP;
    const int  np_tg   = min(pending, KP); // the pending rows staged

    // threadgroup memory (floats): zq [NT][128] the transformed queries, kp [KP][128] the pending keys, vv [128][NV] the v
    // values of the head (the block's tokens, then the pending rows), cf [NT][CS] the path coefficients, ge [NV] exp(g),
    // be [NV] beta
    threadgroup float * zq = (threadgroup float *) shmem;
    threadgroup float * kp = zq + NT*S;
    threadgroup float * vv = kp + KP*S;
    threadgroup float * cf = vv + S*NV;
    threadgroup float * ge = cf + NT*CS;
    threadgroup float * be = ge + NV;

    device const float * rec_in  = (device const float *) (rec + (uint64_t) idx[1]*args.nb61);
    device       float * rec_out = (device       float *) (rec + (uint64_t) idx[2]*args.nb61);

    const float dt_h = args.gates ? ((device const float *) dt)[i21] : 0.0f;
    const float a_h  = args.gates ? ((device const float *) a)[i21]  : 0.0f;

    device const char * q0 = q + i3*args.nb03 + (uint64_t) tok0*args.nb02 + i01*args.nb01;
    device const char * k0 = k + i3*args.nb13 + (uint64_t) tok0*args.nb12 + i11*args.nb11;
    device const char * v0 = v + i3*args.nb23 + (uint64_t) tok0*args.nb22 + i21*args.nb21;
    device const char * b0 = b + i3*args.nb43 + (uint64_t) tok0*args.nb42 + i21*args.nb41;
    device const char * g0 = g + i3*args.nb33 + (uint64_t) tok0*args.nb32 + i21*args.nb31;

    // prologue, with the record of the block: k once a k head (by v heads i21 < ne11, as the deferred kernel), v, g and b
    for (int j = tiitg; j < ntok; j += NTH) {
        float gv = *((device const float *) (g0 + (uint64_t) j*args.nb32));
        float bv = *((device const float *) (b0 + (uint64_t) j*args.nb42));
        if (args.gates) {
            const float x = gv + dt_h;
            gv = ((x > 20.0f) ? x : log(1.0f + exp(x))) * a_h;
            bv = 1.0f/(1.0f + exp(-bv));
        }
        ge[j] = exp(gv);
        be[j] = bv;
        rec_out[args.rec_g + j*H + i21] = gv;
        rec_out[args.rec_b + j*H + i21] = bv;
    }
    for (int j = tiitg; j < np_tg; j += NTH) {
        const int p = tree ? idx[3 + j] : j;
        ge[NT + j] = exp(rec_in[args.rec_g + p*H + i21]);
        be[NT + j] = rec_in[args.rec_b + p*H + i21];
    }
    for (int e = tiitg; e < np_tg*(S/4); e += NTH) {
        const int j = e/(S/4);
        const int p = tree ? idx[3 + j] : j;
        ((threadgroup float4 *) kp)[e] = ((device const float4 *) (rec_in + (p*args.ne11 + i11)*S))[e % (S/4)];
    }
    for (int e = tiitg; e < ntok*S; e += NTH) {
        const int t = e/S;
        const int r = e%S;
        const float x = ((device const float *) (v0 + (uint64_t) t*args.nb22))[r];
        vv[r*NV + t] = x;
        rec_out[args.rec_v + (t*H + i21)*S + r] = x;
    }
    for (int e = tiitg; e < np_tg*S; e += NTH) {
        const int j = e/S;
        const int r = e%S;
        const int p = tree ? idx[3 + j] : j;
        vv[r*NV + NT + j] = rec_in[args.rec_v + (p*H + i21)*S + r];
    }
    if (i21 < (uint) args.ne11) {
        for (int e = tiitg; e < ntok*(S/4); e += NTH) {
            const int t = e/(S/4);
            ((device float4 *) (rec_out + (t*args.ne11 + i21)*S))[e % (S/4)] =
                ((device const float4 *) (k0 + (uint64_t) t*args.nb12))[e % (S/4)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // transform: one simdgroup a token, its own step first, then its ancestors' up to the base
    for (int t = sgitg; t < ntok; t += NSG) {
        float  cl = 0.0f; // c of the token of this lane's index, if it is on the path
        float4 z  = ((device const float4 *) (q0 + (uint64_t) t*args.nb02))[tiisg];
        // (at most K + 1 steps, whatever the parents)
        for (int u = t, n = 0; u >= 0 && n <= (int) K; u = tree && ntok <= (int) K ? idx[3 + K + u] : u - 1, ++n) {
            const float4 ku = ((device const float4 *) (k0 + (uint64_t) u*args.nb12))[tiisg];
            const float  cu = be[u]*simd_sum(dot(ku, z));
            cl = tiisg == (ushort) u ? cu : cl;
            z  = ge[u]*(z - cu*ku);
        }
        ((threadgroup float4 *) (zq + t*S))[tiisg] = z;
        cf[t*CS + tiisg] = cl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float scale = 1.0f/sqrt((float) S);

    const uint attn_size  = args.ne22*H*S*args.ne23;
    const uint state_offs = (i23*H + i21)*S*S;

    device float * base_out = (args.fused ? (device float *) dst_fuse : (device float *) dst + attn_size) + state_offs;
    device float * dst_attn = (device float *) dst + ((i3*args.ne22 + tok0)*H + i21)*S;

    float4 nx[4];
    for (short bi = 0; bi < NB; ++bi) {
        const short r = (bi*NSG + sgitg)*4 + gq; // the lane's state row
        if (bi + 1 < NB) {
            for (short i = 0; i < 4; ++i) {
                nx[i] = ((device const float4 *) (s_head + (r + NSG*4)*args.nb51))[8*i + jl];
            }
        }

        // the pending rows, the arithmetic of the deferred kernel's replay
        for (int j = 0; j < pending; ++j) {
            float4 kj[4];
            float  gj;
            float  bj;
            float  vj;
            if (j < KP) {
                for (short i = 0; i < 4; ++i) {
                    kj[i] = ((threadgroup const float4 *) (kp + j*S))[8*i + jl];
                }
                gj = ge[NT + j];
                bj = be[NT + j];
                vj = vv[r*NV + NT + j];
            } else {
                const int p = tree ? idx[3 + j] : j;
                for (short i = 0; i < 4; ++i) {
                    kj[i] = ((device const float4 *) (rec_in + (p*args.ne11 + i11)*S))[8*i + jl];
                }
                gj = exp(rec_in[args.rec_g + p*H + i21]);
                bj = rec_in[args.rec_b + p*H + i21];
                vj = rec_in[args.rec_v + (p*H + i21)*S + r];
            }
            const float s_k = gdn_verify_sum8(dot(ls[0], kj[0]) + dot(ls[1], kj[1]) + dot(ls[2], kj[2]) + dot(ls[3], kj[3]));
            const float d   = (vj - gj*s_k)*bj;
            for (short i = 0; i < 4; ++i) {
                ls[i] = ls[i]*gj + kj[i]*d;
            }
        }

        for (short i = 0; i < 4; ++i) {
            ((device float4 *) (base_out + r*S))[8*i + jl] = ls[i];
        }

        for (int t = 0; t < ntok; ++t) {
            float x = 0.0f;
            for (short i = 0; i < 4; ++i) {
                x += dot(ls[i], ((threadgroup const float4 *) (zq + t*S))[8*i + jl]);
            }
            for (int u = jl; u < ntok; u += 8) {
                x += cf[t*CS + u]*vv[r*NV + u];
            }
            x = gdn_verify_sum8(x);
            if (jl == 0) {
                dst_attn[t*H*S + r] = x*scale;
            }
        }

        if (bi + 1 < NB) {
            for (short i = 0; i < 4; ++i) {
                ls[i] = nx[i];
            }
        }
    }

    if (FC_gdn_verify_norm) {
        // sigmoid(z)*((y*scale)*w) over the head's rows, as the deferred kernel's norm
        threadgroup_barrier(mem_flags::mem_device);
        const float4 wv = ((device const float4 *) wn)[tiisg];
        for (int t = sgitg; t < ntok; t += NSG) {
            const uint64_t gt = (uint64_t) i3*args.ne22 + tok0 + t; // the token in the batch
            const float4 av = ((device const float4 *) (dst_attn + t*H*S))[tiisg];
            const float  mean  = simd_sum(dot(av, av))/S;
            const float  scale = 1.0f/sqrt(mean + args.norm_eps);
            const float4 zv    = ((device const float4 *) (zg + gt*args.nbz2 + i21*args.nbz1))[tiisg];
            ((device float4 *) (nout + gt*args.nbo2 + i21*args.nbo1))[tiisg] = (1/(1 + exp(-zv)))*((av*scale)*wv);
        }
    }

    (void) cnt;
#undef K
}

typedef decltype(kernel_gated_delta_net_verify_impl<8>) kernel_gated_delta_net_verify_t;

template [[host_name("kernel_gated_delta_net_verify_8")]]  kernel kernel_gated_delta_net_verify_t kernel_gated_delta_net_verify_impl<8>;
template [[host_name("kernel_gated_delta_net_verify_16")]] kernel kernel_gated_delta_net_verify_t kernel_gated_delta_net_verify_impl<16>;

// prompt-size blocks of the deferred gated delta net (ggml_gated_delta_net_deferred): seqs of more than args.skip_ntok
// tokens, heads of 128, scalar gates, chain parents (a seq longer than K is never a tree block). kernel_gated_delta_net_scan's
// sequential scan with the state in registers (16 rows a threadgroup, 8 lanes a row, 16 key columns a lane, blocks of 16
// tokens staged in threadgroup memory while the next block loads), with the deferred commit of
// kernel_gated_delta_net_deferred_impl: the pending rows replayed first (its arithmetic), the state before token
// t_base = ntok - min(ntok, K) stored as the new base, the last min(ntok, K) tokens recorded, raw gates activated here.
// The steps take the scan's arithmetic (the decay before the dot with k); the state after the last token is not stored
// grid: (row groups, v heads, seqs), or (seqs, row groups, v heads) for a ragged batch; NT threads, NT/8 rows
template<short NT>
kernel void kernel_gated_delta_net_deferred_scan_impl(
        constant ggml_metal_kargs_gated_delta_net_deferred & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * g,
        device const char * b,
        device const char * s,
        device       char * rec,
        device const char * rec_idx,
        device       char * dst,
        device       char * dst_fuse,
        device const char * dt,
        device const char * a,
        device const char * zg,
        device const char * wn,
        device       char * nout,
        device atomic_uint * cnt,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
#define K FC_gdn_deferred_K
    constexpr short D    = 128;          // key and value dims of a head
    constexpr short NCOL = 16;           // key columns of a lane
    constexpr short LPR  = D/NCOL;       // lanes of a row
    constexpr short ROWS = (NT/32)*(32/LPR);
    constexpr short BLK  = 16;           // tokens of a staged block
    constexpr short NKQ  = BLK*D/(4*NT); // float4 of keys (and of queries) a thread stages a block

    static_assert(BLK*D % (4*NT) == 0, "the keys and queries of a block split evenly over the threads");
    static_assert(BLK*ROWS <= NT*4, "the values of a block take at most a float4 a thread");
    static_assert(NT >= D, "a thread a key value when the block's keys are recorded");

    const uint i23 = args.ragged ? tgpig.x : tgpig.z; // seq
    const uint i21 = args.ragged ? tgpig.z : tgpig.y; // v head
    const uint rg  = args.ragged ? tgpig.y : tgpig.x; // row group

    device const int * idx = (device const int *) rec_idx + args.n_idx*i23;

    const uint i3   = args.ragged ? 0 : i23;
    const int  tok0 = args.ragged ? idx[args.n_idx - 2] : 0;
    const int  ntok = args.ragged ? idx[args.n_idx - 1] : args.ne22;

    // the seqs kernel_gated_delta_net_verify takes in the same batch (and seqs without tokens, which write nothing)
    if (ntok <= args.skip_ntok) {
        return;
    }

    const bool tree    = args.n_idx - 2*args.ragged > 3;
    const int  pending = clamp(idx[0], 0, (int) K);
    const int  H       = args.ne21;

    const int row = sgitg*(32/LPR) + tiisg/LPR;
    const int col = (tiisg%LPR)*NCOL;
    const int i20 = rg*ROWS + row; // the state row (value dim) of the lane

    const uint i01 = i21 % args.ne01;
    const uint i11 = i21 % args.ne11;

    const float scale = 1.0f/sqrt((float) D);

    threadgroup float * sk  = (threadgroup float *) shmem; // [BLK, D]    keys
    threadgroup float * sq  = sk + BLK*D;                  // [BLK, D]    queries
    threadgroup float * sv  = sq + BLK*D;                  // [BLK, ROWS] values of the rows
    threadgroup float * sge = sv + BLK*ROWS;               // [BLK]       exp(g)
    threadgroup float * sgr = sge + BLK;                   // [BLK]       g, for the record
    threadgroup float * sb  = sgr + BLK;                   // [BLK]       beta

    float4 st[NCOL/4];
    {
        device const float4 * sp = (device const float4 *) ((device const float *) (s + i23*args.nb53 + i21*args.nb52 + i20*args.nb51) + col);
        FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
            st[c] = sp[c];
        }
    }

    device const float * rec_in  = (device const float *) (rec + (uint64_t) idx[1]*args.nb61);
    device       float * rec_out = (device       float *) (rec + (uint64_t) idx[2]*args.nb61);

    // the pending rows of the previous block (its accepted path for a recorded tree), the deferred kernel's replay
    for (int pp = 0; pp < pending; ++pp) {
        const int p = tree ? idx[3 + pp] : pp;
        device const float4 * kp = (device const float4 *) (rec_in + (p*args.ne11 + i11)*D + col);
        const float vp = rec_in[args.rec_v + (p*H + i21)*D + i20];
        const float ge = exp(rec_in[args.rec_g + p*H + i21]);
        const float bp = rec_in[args.rec_b + p*H + i21];

        float4 pr = 0.0f;
        FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
            pr = fma(st[c], kp[c], pr);
        }
        float m = (pr.x + pr.y) + (pr.z + pr.w);
        m += simd_shuffle_xor(m, 1);
        m += simd_shuffle_xor(m, 2);
        m += simd_shuffle_xor(m, 4);

        const float d = (vp - ge*m)*bp;
        FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
            st[c] = st[c]*ge + kp[c]*d;
        }
    }

    const int R      = min(ntok, (int) K);
    const int t_base = ntok - R;

    const uint64_t attn_size = (uint64_t) args.ne22*H*D*args.ne23;

    device float * base_out = (args.fused ? (device float *) dst_fuse : (device float *) dst + attn_size) +
        ((uint64_t) (i23*H + i21)*D + i20)*D + col;
    device float * dst_attn = (device float *) dst + ((uint64_t) (i3*args.ne22 + tok0)*H + i21)*D + i20;

    device const char * q_ptr = q + i3*args.nb03 + (uint64_t) tok0*args.nb02 + i01*args.nb01;
    device const char * k_ptr = k + i3*args.nb13 + (uint64_t) tok0*args.nb12 + i11*args.nb11;
    device const char * v_ptr = v + i3*args.nb23 + (uint64_t) tok0*args.nb22 + i21*args.nb21 + rg*ROWS*sizeof(float);
    device const char * g_ptr = g + i3*args.nb33 + (uint64_t) tok0*args.nb32 + i21*args.nb31;
    device const char * b_ptr = b + i3*args.nb43 + (uint64_t) tok0*args.nb42 + i21*args.nb41;

    const float dt_h = args.gates ? ((device const float *) dt)[i21] : 0.0f;
    const float a_h  = args.gates ? ((device const float *) a)[i21]  : 0.0f;

    const int T = ntok;

    float4 kf[NKQ];
    float4 qf[NKQ];
    float4 vf  = 0.0f;
    float  gef = 0.0f;
    float  grf = 0.0f;
    float  bf  = 0.0f;

    // registers of tokens past T keep stale values: they are staged but never read
    auto fetch = [&](int t0) {
        FOR_UNROLL (short n = 0; n < NKQ; ++n) {
            const int e = (n*NT + tiitg)*4;
            const int t = t0 + e/D;
            if (t < T) {
                kf[n] = *((device const float4 *) (k_ptr + (uint64_t) t*args.nb12) + (e%D)/4);
                qf[n] = *((device const float4 *) (q_ptr + (uint64_t) t*args.nb02) + (e%D)/4);
            }
        }
        if (tiitg < BLK*ROWS/4) {
            const int e = tiitg*4;
            const int t = t0 + e/ROWS;
            if (t < T) {
                vf = *((device const float4 *) (v_ptr + (uint64_t) t*args.nb22) + (e%ROWS)/4);
            }
        }
        if (tiitg < BLK) {
            const int t = t0 + tiitg;
            if (t < T) {
                float gv = *((device const float *) (g_ptr + (uint64_t) t*args.nb32));
                float bv = *((device const float *) (b_ptr + (uint64_t) t*args.nb42));
                if (args.gates) {
                    const float x = gv + dt_h;
                    gv = ((x > 20.0f) ? x : log(1.0f + exp(x))) * a_h;
                    bv = 1.0f/(1.0f + exp(-bv));
                }
                gef = exp(gv);
                grf = gv;
                bf  = bv;
            }
        }
    };

    auto stage = [&]() {
        FOR_UNROLL (short n = 0; n < NKQ; ++n) {
            const int e = (n*NT + tiitg)*4;
            *((threadgroup float4 *) (sk + e)) = kf[n];
            *((threadgroup float4 *) (sq + e)) = qf[n];
        }
        if (tiitg < BLK*ROWS/4) {
            *((threadgroup float4 *) (sv + tiitg*4)) = vf;
        }
        if (tiitg < BLK) {
            sge[tiitg] = gef;
            sgr[tiitg] = grf;
            sb [tiitg] = bf;
        }
    };

    fetch(0);
    stage();

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int t0 = 0; t0 < T; t0 += BLK) {
        const bool more = t0 + BLK < T;
        if (more) {
            fetch(t0 + BLK);
        }

        const int nb = min((int) BLK, T - t0);

        for (int t = 0; t < nb; ++t) {
            const int tt = t0 + t;

            if (tt == t_base) {
                FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
                    ((device float4 *) base_out)[c] = st[c];
                }
            }

            // the record of the last R tokens: k once a k head (by v heads i21 < ne11, as the deferred kernel), the values
            // of the threadgroup's rows, g and beta once a head
            if (tt >= t_base) {
                const int rr = tt - t_base;
                if (rg == 0 && i21 < (uint) args.ne11 && tiitg < D) {
                    rec_out[(rr*args.ne11 + i21)*D + tiitg] = sk[t*D + tiitg];
                }
                if (tiisg % LPR == 0) {
                    rec_out[args.rec_v + (rr*H + i21)*D + i20] = sv[t*ROWS + row];
                }
                if (rg == 0 && tiitg == 0) {
                    rec_out[args.rec_g + rr*H + i21] = sgr[t];
                    rec_out[args.rec_b + rr*H + i21] = sb[t];
                }
            }

            const float gd = sge[t];
            const float bb = sb[t];

            threadgroup const float4 * kk = (threadgroup const float4 *) (sk + t*D + col);
            threadgroup const float4 * qq = (threadgroup const float4 *) (sq + t*D + col);

            float4 p = 0.0f;
            FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
                st[c] *= gd;
                p = fma(st[c], kk[c], p);
            }

            float m = (p.x + p.y) + (p.z + p.w);
            m += simd_shuffle_xor(m, 1);
            m += simd_shuffle_xor(m, 2);
            m += simd_shuffle_xor(m, 4);

            const float dl = (sv[t*ROWS + row] - m)*bb;

            p = 0.0f;
            FOR_UNROLL (short c = 0; c < NCOL/4; ++c) {
                st[c] = fma(kk[c], dl, st[c]);
                p = fma(st[c], qq[c], p);
            }

            float y = (p.x + p.y) + (p.z + p.w);
            y += simd_shuffle_xor(y, 1);
            y += simd_shuffle_xor(y, 2);
            y += simd_shuffle_xor(y, 4);

            if (tiisg % LPR == 0) {
                dst_attn[(uint64_t) tt*H*D] = y*scale;
            }
        }

        if (more) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
            stage();
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    (void) zg;
    (void) wn;
    (void) nout;
    (void) cnt;
#undef K
}

typedef decltype(kernel_gated_delta_net_deferred_scan_impl<128>) kernel_gated_delta_net_deferred_scan_t;

template [[host_name("kernel_gated_delta_net_deferred_scan_128")]] kernel kernel_gated_delta_net_deferred_scan_t kernel_gated_delta_net_deferred_scan_impl<128>;

// Derived from MLX gated_delta_update.h (MIT License, Apple Inc.).
/*
MIT License

Copyright (c) 2023 Apple Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#define AT(TILE, IDX) TILE.thread_elements()[IDX]
#define SUB(TILE0, TILE1, TILE2)                \
  {                                             \
    AT(TILE0, 0) = AT(TILE1, 0) - AT(TILE2, 0); \
    AT(TILE0, 1) = AT(TILE1, 1) - AT(TILE2, 1); \
  }
#define ADD(TILE0, TILE1, TILE2)                \
  {                                             \
    AT(TILE0, 0) = AT(TILE1, 0) + AT(TILE2, 0); \
    AT(TILE0, 1) = AT(TILE1, 1) + AT(TILE2, 1); \
  }
#define FMA(TILE0, S, TILE1, TILE2)                 \
  {                                                 \
    AT(TILE0, 0) = S * AT(TILE1, 0) + AT(TILE2, 0); \
    AT(TILE0, 1) = S * AT(TILE1, 1) + AT(TILE2, 1); \
  }

#define SCALE(TILE0, S) \
  {                     \
    AT(TILE0, 0) *= S;  \
    AT(TILE0, 1) *= S;  \
  }
#define SCALE2(TILE0, S0, S1) \
  {                           \
    AT(TILE0, 0) *= S0;       \
    AT(TILE0, 1) *= S1;       \
  }
#define SCALE_TRI(TILE0, S0, S1)            \
  {                                         \
    AT(TILE0, 0) *= fn > fm ? 0.f : S0;     \
    AT(TILE0, 1) *= fn + 1 > fm ? 0.f : S1; \
  }
#define SCALE_TRIEQ(TILE0, S0, S1)           \
  {                                          \
    AT(TILE0, 0) *= fn >= fm ? 0.f : S0;     \
    AT(TILE0, 1) *= fn + 1 >= fm ? 0.f : S1; \
  }

// lambdas are not supported in metal 14 so porting to macros.

// non transposed
#define LOAD_M(M, SRC, LD, B)                                                  \
  if constexpr (B) {                                                           \
    AT(M, 0) =                                                                 \
        static_cast<float>((fm < valid_rows) ? ((SRC)[fm * (LD) + fn]) : 0.f); \
    AT(M, 1) = static_cast<float>(                                             \
        (fm < valid_rows) ? ((SRC)[fm * (LD) + fn + 1]) : 0.f);                \
  } else {                                                                     \
    AT(M, 0) = static_cast<float>((SRC)[fm * (LD) + fn]);                      \
    AT(M, 1) = static_cast<float>((SRC)[fm * (LD) + fn + 1]);                  \
  }

// transposed load: sequence is the column -> mask fn / fn+1
#define LOAD_MT(M, SRC, LD, B)                                                 \
  if constexpr (B) {                                                           \
    AT(M, 0) =                                                                 \
        static_cast<float>((fn < valid_rows) ? ((SRC)[fn * (LD) + fm]) : 0.f); \
    AT(M, 1) = static_cast<float>(                                             \
        (fn + 1 < valid_rows) ? ((SRC)[(fn + 1) * (LD) + fm]) : 0.f);          \
  } else {                                                                     \
    AT(M, 0) = static_cast<float>((SRC)[fn * (LD) + fm]);                      \
    AT(M, 1) = static_cast<float>((SRC)[(fn + 1) * (LD) + fm]);                \
  }

// chunked prefill in two passes (MLX's 8-token WY chunk form): the parts of a chunk that do not depend on
// the state (W = diag(e^gamma) T diag(beta) K, T and the masked Q K^T) are computed once per (chunk, v head)
// by kernel_gated_delta_net_c8_prep, fully in parallel, so the sequential pass only does the state products.
// beta is applied to V in the sequential pass, as in the single-pass form (folding it into T changes the
// rounding). layout per (seq, v head, chunk): [W: C x Dk][T: C x C][QK: C x C]

constant constexpr int GDN_C8_PREP = 128*8 + 8*8 + 8*8;

kernel void kernel_gated_delta_net_c8_prep(
    constant ggml_metal_kargs_gated_delta_net & args [[buffer(0)]],
    const device float* q [[buffer(1)]],
    const device float* k [[buffer(2)]],
    const device float* g [[buffer(3)]],
    const device float* beta [[buffer(4)]],
    device float* prep [[buffer(5)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
  constexpr int Dk = 128, C = 8;
  const int Hk = args.ne01;
  const int Hv = args.ne21;
  const int T = args.ne22;
  const int nc = (T + C - 1) / C;
  const int c = tgpig.x;
  const int hv_idx = tgpig.y;
  const int b_idx = tgpig.z;
  const int hk_idx = hv_idx % Hk;
  const int t0 = c * C;
  const short valid_rows = short(min(C, T - t0));

  const short qid = thread_index_in_simdgroup / 4;
  const short fm = (qid & 4) + ((thread_index_in_simdgroup / 2) % 4);
  const short fn = (qid & 2) * 2 + (thread_index_in_simdgroup % 2) * 2;

  auto g_ = g + ulong(b_idx) * ulong(T) * ulong(Hv) + ulong(t0) * ulong(Hv);
  auto beta_ = beta + ulong(b_idx) * ulong(T) * ulong(Hv) + ulong(t0) * ulong(Hv);
  auto q_ = q + ulong(b_idx) * (args.nb03 / sizeof(float)) + ulong(hk_idx) * (args.nb01 / sizeof(float)) + ulong(t0) * ulong(Hk * Dk);
  auto k_ = k + ulong(b_idx) * (args.nb13 / sizeof(float)) + ulong(hk_idx) * (args.nb11 / sizeof(float)) + ulong(t0) * ulong(Hk * Dk);

  device float* W_out = prep + ((ulong(b_idx) * ulong(Hv) + ulong(hv_idx)) * ulong(nc) + ulong(c)) * ulong(GDN_C8_PREP);
  device float* T_out = W_out + C * Dk;
  device float* Q_out = T_out + C * C;

  threadgroup float gamma[C];

  float g_val = (thread_index_in_simdgroup < (uint)valid_rows) ? g_[thread_index_in_simdgroup * Hv + hv_idx] : 0.0f;
  float gamma_val = simd_prefix_inclusive_sum(g_val);
  if (thread_index_in_simdgroup < C) {
    gamma[thread_index_in_simdgroup] = gamma_val;
  }
  simdgroup_barrier(mem_flags::mem_threadgroup);

  const float gamma_fm = metal::fast::exp(gamma[fm]);
  const float gamma_fmdfn = metal::fast::exp(gamma[fm] - gamma[fn]);
  const float gamma_fmdfn1 = metal::fast::exp(gamma[fm] - gamma[fn + 1]);

  const float beta_fm  = (fm     < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f;

  simdgroup_float8x8 K_tile, KT_tile, Q_tile, W_tile, KKt_tile, KKtK_tile, QKt_tile;

  simdgroup_float8x8 I_tile = make_filled_simdgroup_matrix<float, 8>(0.f);
  AT(I_tile, 0) = (fm == fn) ? 1.0f : 0.0f;
  AT(I_tile, 1) = (fm == fn + 1) ? 1.0f : 0.0f;

  KKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);
  QKt_tile = make_filled_simdgroup_matrix<float, 8>(0.f);
  _Pragma("clang loop unroll(full)")
  for (int kk = 0; kk < Dk; kk += 8) {
    LOAD_M(K_tile, k_ + kk, Dk * Hk, true)
    LOAD_MT(KT_tile, k_ + kk, Dk * Hk, true)
    LOAD_M(Q_tile, q_ + kk, Dk * Hk, true)
    simdgroup_multiply_accumulate(KKt_tile, K_tile, KT_tile, KKt_tile);
    simdgroup_multiply_accumulate(QKt_tile, Q_tile, KT_tile, QKt_tile);
  }

  KKtK_tile = KKt_tile;
  SCALE_TRIEQ(KKtK_tile, beta_fm, beta_fm)

  simdgroup_float8x8 Tinv, P;
  AT(P, 0) = AT(KKtK_tile, 0);
  AT(P, 1) = AT(KKtK_tile, 1);
  SUB(Tinv, I_tile, KKtK_tile)

  _Pragma("clang loop unroll(full)")
  for (int step = 1; (1 << step) < C; step++) {
    simdgroup_multiply(P, P, P);
    simdgroup_multiply_accumulate(Tinv, Tinv, P, Tinv);
  }

  _Pragma("clang loop unroll(full)")
  for (int kk = 0; kk < Dk; kk += 8) {
    LOAD_M(K_tile, k_ + kk, Dk * Hk, true)
    SCALE(K_tile, beta_fm)
    simdgroup_multiply(W_tile, Tinv, K_tile);
    SCALE(W_tile, gamma_fm)
    simdgroup_store(W_tile, W_out + kk, Dk, ulong2(0, 0), false);
  }

  SCALE_TRI(Tinv, gamma_fmdfn, gamma_fmdfn1)
  simdgroup_store(Tinv, T_out, C, ulong2(0, 0), false);

  SCALE_TRI(QKt_tile, gamma_fmdfn, gamma_fmdfn1)
  simdgroup_store(QKt_tile, Q_out, C, ulong2(0, 0), false);
}

#define PROCESS_CHUNK_SGP(B, S_tile, VALID)                                    \
  {                                                                            \
    const short valid_rows = (VALID);                                          \
    simdgroup_barrier(mem_flags::mem_threadgroup);                             \
                                                                               \
    float g_val = (thread_index_in_simdgroup < (uint)valid_rows)               \
        ? g_[thread_index_in_simdgroup * Hv + hv_idx]                          \
        : 0.0f;                                                                \
                                                                               \
    float gamma_val = simd_prefix_inclusive_sum(g_val);                        \
                                                                               \
    if (thread_index_in_simdgroup < C) {                                       \
      gamma[thread_index_in_simdgroup] = gamma_val;                            \
    }                                                                          \
    simdgroup_barrier(mem_flags::mem_threadgroup);                             \
                                                                               \
    float gamma_fm = metal::fast::exp(gamma[fm]);                              \
    float gamma_Cdfn = metal::fast::exp(gamma[C - 1] - gamma[fn]);             \
    float gamma_Cdfn1 = metal::fast::exp(gamma[C - 1] - gamma[fn + 1]);        \
    float gamma_C = metal::fast::exp(gamma[C - 1]);                            \
                                                                               \
    WS_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                     \
    _Pragma("clang loop unroll(full)")                                         \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      simdgroup_load(W_tile, p_ + kk, Dk, ulong2(0, 0), false);                \
      simdgroup_multiply_accumulate(WS_tile, W_tile, S_tile[kk / 8], WS_tile); \
    }                                                                          \
                                                                               \
    simdgroup_load(Tinv, p_ + C * Dk, C, ulong2(0, 0), false);                 \
    LOAD_M(V_tile, v_ + dv_idx, args.ns22, B)                                  \
    {                                                                          \
      const float beta_fm = (fm < valid_rows) ? beta_[fm * Hv + hv_idx] : 0.0f; \
      SCALE(V_tile, beta_fm)                                                   \
    }                                                                          \
    simdgroup_multiply(U_tile, Tinv, V_tile);                                  \
    SUB(delta_tile, U_tile, WS_tile)                                           \
                                                                               \
    tmp_tile = make_filled_simdgroup_matrix<float, 8>(0.f);                    \
    _Pragma("clang loop unroll(full)")                                         \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_M(Q_tile, q_ + kk, Hk * Dk, B)                                      \
      SCALE(Q_tile, gamma_fm)                                                  \
      simdgroup_multiply_accumulate(                                           \
          tmp_tile, Q_tile, S_tile[kk / 8], tmp_tile);                         \
    }                                                                          \
                                                                               \
    simdgroup_load(QKt_tile, p_ + C * Dk + C * C, C, ulong2(0, 0), false);     \
    simdgroup_multiply_accumulate(out_tile, QKt_tile, delta_tile, tmp_tile);   \
                                                                               \
    if (fm < valid_rows) {                                                     \
      y[ulong(fm) * ulong(Hv) * ulong(Dv) + ulong(dv_idx) + ulong(fn)] = AT(out_tile, 0) * (1.0f / sqrt(128.0f));       \
      y[ulong(fm) * ulong(Hv) * ulong(Dv) + ulong(dv_idx) + ulong(fn + 1)] = AT(out_tile, 1) * (1.0f / sqrt(128.0f));   \
    }                                                                          \
                                                                               \
    _Pragma("clang loop unroll(full)")                                         \
    for (int kk = 0; kk < Dk; kk += 8) {                                       \
      LOAD_MT(K_tile, k_ + kk, Hk * Dk, B)                                     \
      SCALE2(K_tile, gamma_Cdfn, gamma_Cdfn1)                                  \
      simdgroup_multiply(KD_tile, K_tile, delta_tile);                         \
      FMA(S_tile[kk / 8], gamma_C, S_tile[kk / 8], KD_tile)                    \
    }                                                                          \
  }

kernel void kernel_gated_delta_net_mlx_c8p(
    constant ggml_metal_kargs_gated_delta_net & args [[buffer(0)]],
    const device float* q [[buffer(1)]],
    const device float* k [[buffer(2)]],
    const device float* v [[buffer(3)]],
    const device float* g [[buffer(4)]],
    const device float* beta [[buffer(5)]],
    const device float* state_in [[buffer(6)]],
    device float* y [[buffer(7)]],
    device float* dst_fuse [[buffer(8)]],
    const device float* prep [[buffer(11)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint3 thread_position_in_threadgroup [[thread_position_in_threadgroup]],
    uint thread_index_in_simdgroup [[thread_index_in_simdgroup]]) {
  constexpr int Dk = 128, Dv = 128, C = 8;
  const int Hk = args.ne01;
  const int Hv = args.ne21;
  const int T = args.ne22;
  const int nc = (T + C - 1) / C;
  const ulong n = ulong(tgpig.z) * ulong(Hv) + ulong(tgpig.y);
  const int b_idx = tgpig.z;
  const int hv_idx = tgpig.y;
  const int hk_idx = hv_idx % Hk;

  const short qid = thread_index_in_simdgroup / 4;
  const short fm = (qid & 4) +
      ((thread_index_in_simdgroup / 2) % 4); // row coordinate of the held tile
  const short fn = (qid & 2) * 2 +
      (thread_index_in_simdgroup % 2) * 2; // column coordinate of the held tile

  auto dv_idx = tgpig.x * 32 + thread_position_in_threadgroup.y * 8;
  const short sg_id = thread_position_in_threadgroup.y; // 0..3

  auto g_ = g + ulong(b_idx) * ulong(T) * ulong(Hv);

  auto q_ = q + ulong(b_idx) * (args.nb03 / sizeof(float)) + ulong(hk_idx) * (args.nb01 / sizeof(float));
  auto k_ = k + ulong(b_idx) * (args.nb13 / sizeof(float)) + ulong(hk_idx) * (args.nb11 / sizeof(float));

  device float* out_base = y;
  y += ulong(b_idx) * ulong(T) * ulong(Hv) * ulong(Dv) + ulong(hv_idx) * ulong(Dv);
  auto v_ = v + ulong(b_idx) * (args.nb23 / sizeof(float)) + ulong(hv_idx) * (args.nb21 / sizeof(float));
  auto beta_ = beta + ulong(b_idx) * ulong(T) * ulong(Hv);

  // the precomputed chunks of this (seq, v head)
  auto p_ = prep + n * ulong(nc) * ulong(GDN_C8_PREP);

  auto i_state = state_in + (n * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);
  const ulong attn_size = ulong(T) * ulong(Hv) * ulong(Dv) * ulong(args.ne23);
  auto o_state = (args.nb_out > 0 ? dst_fuse : out_base + attn_size) + (n * ulong(Dv) + ulong(dv_idx)) * ulong(Dk);

  simdgroup_float8x8 S_tile[Dk / 8];

  simdgroup_float8x8 V_tile, K_tile, Q_tile;
  simdgroup_float8x8 W_tile, U_tile, Tinv;
  simdgroup_float8x8 WS_tile;
  simdgroup_float8x8 delta_tile;
  simdgroup_float8x8 tmp_tile;
  simdgroup_float8x8 QKt_tile;
  simdgroup_float8x8 out_tile;
  simdgroup_float8x8 KD_tile;

  threadgroup float gamma_all[C * 4];
  threadgroup float* gamma = gamma_all + sg_id * C;

  for (int kk = 0; kk < Dk; kk += 8) {
    simdgroup_load(S_tile[kk / 8], i_state + kk, Dk, ulong2(0, 0), true);
  }

  int t = 0;
  for (; t + C <= T; t += C) {
    PROCESS_CHUNK_SGP(false, S_tile, C);
    q_ += C * Hk * Dk;
    k_ += C * Hk * Dk;
    v_ += C * args.ns22;
    y += C * Hv * Dv;
    g_ += C * Hv;
    beta_ += C * Hv;
    p_ += GDN_C8_PREP;
  }
  if (t < T) {
    PROCESS_CHUNK_SGP(true, S_tile, short(T - t));
  }

  _Pragma("clang loop unroll(full)")
  for (int kk = 0; kk < Dk; kk += 8) {
    simdgroup_store(S_tile[kk / 8], o_state + kk, Dk, ulong2(0, 0), true);
  }
}

#undef PROCESS_CHUNK_SGP

#undef AT
#undef SUB
#undef ADD
#undef FMA
#undef SCALE
#undef SCALE2
#undef SCALE_TRI
#undef SCALE_TRIEQ
#undef LOAD_M
#undef LOAD_MT

// Backward of gated_delta_net.
constant short FC_gdn_back_S_v [[function_constant(FC_GATED_DELTA_NET + 10)]];
constant short FC_gdn_back_kda [[function_constant(FC_GATED_DELTA_NET + 11)]];
constant short FC_gdn_lanes_per_col [[function_constant(FC_GATED_DELTA_NET + 12)]];

template < const uint cluster_size, typename T  >
inline T simd_clustered_sum(T v) {
    static_assert((cluster_size & (cluster_size - 1)) == 0);
    FOR_UNROLL (uint offset = 1; offset < cluster_size; offset <<= 1) {
        v += simd_shuffle_xor(v, offset);
    }
    return v;
}

template < typename T >
inline T simd_clustered_sum(T v, const uint cluster) {
    switch (cluster) {
        case 2u:
            return simd_clustered_sum<2u>(v);
        case 4u:
            return simd_clustered_sum<4u>(v);
        case 8u:
            return simd_clustered_sum<8u>(v);
        case 16u:
            return simd_clustered_sum<16u>(v);
        case 32u:
            return simd_clustered_sum<32u>(v);
    }
    return v;
}

template < typename T >
inline T gdn_reduce_partial(T partial) {
    if (FC_gdn_lanes_per_col == 1)
        return partial;
    if (FC_gdn_lanes_per_col <= 32)
        return simd_clustered_sum(partial, FC_gdn_lanes_per_col);
    return simd_sum(partial);
}

template < typename T >
inline T gdn_reduce_token_block(T v,
                         const uint tid,
                         const uint rows_active,
                         const uint simdgroup_width,
                         const uint tiisg,
                         const uint sgitg,
                         threadgroup T * sh_sg) {

    if (rows_active < simdgroup_width) {
        return simd_clustered_sum(v, rows_active);
    }

    const T s = simd_sum(v);
    if (rows_active == simdgroup_width) {
        return s;
    }

    // block spans rows_active / simdgroup_width subgroups: combine via shared memory,
    // assuming the linear tid -> subgroup mapping guaranteed by the pipeline's required
    // subgroup size. The leading barrier orders re-use of sh_sg against the previous
    // call's readers.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0u) {
        sh_sg[sgitg] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_per_block = rows_active / simdgroup_width;
    const uint first = (tid / rows_active) * sg_per_block;
    T total = 0;
    FOR_UNROLL (uint k = 0u; k < sg_per_block; ++k) {
        total += sh_sg[first + k];
    }
    return total;
}

template < const uint rows_per_lane >
inline void gated_delta_net_back_impl(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device const float * data_q,
        device const float * data_k,
        device const float * data_v,
        device const float * data_g,
        device const float * data_beta,
        device const float * data_state,
        device const float * data_d,
        device       float * data_dst,
        threadgroup  float * sh_sg,
        uint3 tgpig,
        uint3 tpitg,
        uint3 threads_per_tg,
        uint  tid,
        uint  tiisg,
        uint  simdgroup_width,
        uint  simdgroups_per_tg,
        uint  sgitg) {

    const uint tg_size = threads_per_tg.x * threads_per_tg.y * threads_per_tg.z;

    const uint S_v = (uint) FC_gdn_back_S_v;
    const bool kda = FC_gdn_back_kda != 0;

    const uint lanes_per_col = FC_gdn_lanes_per_col;
    const uint cols_per_wg = simdgroup_width / lanes_per_col; // columns per simdgroup, across all subgroups
    const uint cols_per_step  = tg_size / lanes_per_col;      // columns advanced per wave, across all subgroups

    // Row-pass decomposition: lanes own contiguous rows; spare threads process extra tokens.
    // At most one of T_TILE / row_waves exceeds 1 (both are 1 when WG_SIZE == S_v).
    const uint rows_active = (tg_size < S_v) ? tg_size : S_v;  // rows in flight per token
    const uint t_tile      = tg_size / rows_active;            // tokens in flight
    const uint row_waves   = S_v / rows_active;                // row passes per token

    const uint iq1 = tgpig.x; // q/k head
    const uint iq3 = tgpig.y; // q/k seq

    // row-pass (phase B) thread mapping
    const uint i_lane = tid % rows_active;
    const uint t_sub  = tid / rows_active;

    const uint H        = args.H;
    const uint n_tokens = args.n_tokens;
    const uint K        = args.K;
    const uint neq1     = args.neq1;
    const uint rq3      = args.rq3;
    const uint group    = H / neq1;
    const float scale   = args.scale;

    const uint  state_size = S_v * S_v;
    const uint  wg_id      = iq1 + neq1 * iq3;
    const ulong sc_base    = args.off_scratch + (ulong) wg_id * args.wg_stride;
    const ulong sc_S       = sc_base;
    const ulong sc_A       = sc_S + (ulong) n_tokens * state_size;
    const ulong sc_u       = sc_A + (ulong) n_tokens * state_size;
    const ulong sc_sd      = sc_u + (ulong) n_tokens * S_v;

    const uint state_size_per_snap = state_size * H * args.n_seqs;

    for (uint gi = 0; gi < group; gi++) {
        const uint iv1 = iq1 + gi * neq1;       // v-head (iv1 % neq1 == iq1)
        for (uint sgi = 0; sgi < rq3; sgi++) {
            const uint iv3 = iq3 * rq3 + sgi;   // v-seq
            // state (the forward op's initial state) has layout [S_v, S_v, H, n_seqs] with no K factor.
            const uint state_in_base  = (iv3 * H + iv1) * state_size;
            const uint state_out_base = (iv3 * H + iv1) * state_size;

            // ---------- phase A1: forward replay, store S_hist / u ----------
            for (uint wave = 0; wave < S_v / cols_per_step; ++wave) {
                const uint which_col = tpitg.x / lanes_per_col;
                const uint lane      = tpitg.x % lanes_per_col;
                const uint j         = wave * cols_per_step + which_col;

                float s_shard[rows_per_lane];
                FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                    s_shard[r] = data_state[state_in_base + j * S_v + r * lanes_per_col + lane];
                }

                for (uint t = 0; t < n_tokens; ++t) {
                    const uint k_off  = iq3 * args.sq3 + t * args.sq2 + iq1 * args.sq1;
                    const uint v_off  = iv3 * args.sv3 + t * args.sv2 + iv1 * args.sv1;
                    const uint gb_off = iv3 * args.sb3 + t * args.sb2 + iv1 * args.sb1;
                    const float beta_val = data_beta[gb_off];

                    float k_reg[rows_per_lane];
                    FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                        const uint i = r * lanes_per_col + lane;
                        k_reg[r] = data_k[k_off + i];
                    }

                    float eq_reg[rows_per_lane];
                    if (kda) {
                        const uint g_base = gb_off * S_v;
                        FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                            const uint i = r * lanes_per_col + lane;
                            eq_reg[r] = exp(data_g[g_base + i]);
                        }
                    } else {
                        const float g_val = exp(data_g[gb_off]);
                        FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                            eq_reg[r] = g_val;
                        }
                    }

                    const float v_val = data_v[v_off + j];

                    float kv_shard = 0.0;
                    FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                        kv_shard = fma(eq_reg[r], s_shard[r] * k_reg[r], kv_shard);
                    }
                    const float kv_j = gdn_reduce_partial(kv_shard);

                    const float u_j     = v_val - kv_j;
                    const float delta_j = u_j * beta_val;

                    if (lane == 0u) {
                        data_dst[sc_u + (ulong) t * S_v + j] = u_j;
                    }

                    FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                        s_shard[r] = fma(eq_reg[r], s_shard[r], k_reg[r] * delta_j);
                        const uint i = r * lanes_per_col + lane;
                        data_dst[sc_S + (ulong) t * state_size + j * S_v + i] = s_shard[r];
                    }
                }
            }

            // No barrier between A1 and A2: A2 reads no scratch (u_hist and S_hist are
            // consumed by the row pass, after scratch_barrier).

            // ---------- phase A2: reverse scan, store A_hist / sd / d_v / d_state ----------
            for (uint wave = 0; wave < S_v / cols_per_step; ++wave) {
                const uint which_col = tpitg.x / lanes_per_col;
                const uint lane      = tpitg.x % lanes_per_col;
                const uint j         = wave * cols_per_step + which_col;

                float carry_shard[rows_per_lane];
                FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                    carry_shard[r] = 0.0;
                }

                for (int t = int(n_tokens) - 1; t >= 0; t--) {
                    const uint ut = uint(t);
                    const uint q_off  = iq3 * args.sq3 + ut * args.sq2 + iq1 * args.sq1;
                    const uint k_off  = q_off;
                    const uint gb_off = iv3 * args.sb3 + ut * args.sb2 + iv1 * args.sb1;
                    const float beta_val = data_beta[gb_off];

                    float k_reg[rows_per_lane];
                    float q_reg[rows_per_lane];
                    FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                        const uint i = r * lanes_per_col + lane;
                        k_reg[r] = data_k[k_off + i];
                        q_reg[r] = data_q[q_off + i];
                    }

                    // the scalar gate costs one register, so hoist it here where the token body
                    // covers its latency; the KDA gate is loaded at its use site below instead
                    const float g_val = kda ? 0.0f : exp(data_g[gb_off]);

                    const uint do_off = (iv3 * n_tokens * H + iv1) * S_v + ut * S_v * H;
                    const float do_j = data_d[do_off + j];

                    // A += scale * q (x) do ; plus state-output gradient seed (covers K=1 final
                    // state and K>1 snapshots via target_slot; matches the CPU kernel).
                    FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                        const uint i = r * lanes_per_col + lane;
                        carry_shard[r] += scale * q_reg[r] * do_j;
                    }
                    {
                        // matches the forward op's slot mapping: slot 0 = most recent state (t = n_tokens-1).
                        const int target_slot = int(n_tokens) - 1 - int(t);
                        if (target_slot >= 0 && target_slot < int(K)) {
                            const uint dss = args.s_off + uint(target_slot) * state_size_per_snap + state_out_base;
                            FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                                const uint i = r * lanes_per_col + lane;
                                carry_shard[r] += data_d[dss + j * S_v + i];
                            }
                        }
                    }

                    // store A_hist[t] (adjoint used by the row pass)
                    FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                        const uint i = r * lanes_per_col + lane;
                        data_dst[sc_A + (ulong) ut * state_size + j * S_v + i] = carry_shard[r];
                    }

                    // sd = (A^T k)_j ; w = beta * sd  (u/delta come from A1's replay)
                    float sd_shard = 0.0;
                    FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                        sd_shard = fma(carry_shard[r], k_reg[r], sd_shard);
                    }
                    const float sd  = gdn_reduce_partial(sd_shard);
                    const float w_j = beta_val * sd;

                    if (lane == 0u) {
                        data_dst[sc_sd + (ulong) ut * S_v + j] = sd;
                        data_dst[args.off_dv + (iv1 + H * (ut + n_tokens * iv3)) * S_v + j] = w_j;
                    }

                    // propagate A_{t-1} = diag(exp(g)) (A - k w^T)
                    if (kda) {
                        const uint g_base = gb_off * S_v;
                        FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                            const uint i = r * lanes_per_col + lane;
                            carry_shard[r] = fma(k_reg[r], -w_j, carry_shard[r]) * exp(data_g[g_base + i]);
                        }
                    } else {
                        FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                            carry_shard[r] = fma(k_reg[r], -w_j, carry_shard[r]) * g_val;
                        }
                    }
                }

                // initial-state gradient: layout [S_v, S_v, H, n_seqs] (no K factor, unlike the forward output).
                FOR_UNROLL (uint r = 0; r < rows_per_lane; ++r) {
                    const uint i = r * lanes_per_col + lane;
                    data_dst[args.off_ds + (iv3 * H + iv1) * state_size + j * S_v + i] = carry_shard[r];
                }
            }

            // A1/A2 scratch (S_hist / A_hist / u / sd) -> phase B handoff: phase B reads
            // these across all columns, i.e. across threads. This barrier is required.
            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

            // ---------- phase B: row pass for d_q / d_k / d_g / d_beta ----------
            // T_TILE tokens per iteration; tail threads (t >= n_tokens) run on clamped
            // addresses with discarded results so control flow stays uniform for the
            // barriers in reduce_token_block.
            for (uint tb = 0; tb < n_tokens; tb += t_tile) {
                const uint t    = tb + t_sub;
                const bool t_ok = (t < n_tokens);
                const uint tc   = t_ok ? t : (n_tokens - 1u);   // clamped for in-bounds addressing

                const uint k_off  = iq3 * args.sq3 + tc * args.sq2 + iq1 * args.sq1;
                const uint gb_off = iv3 * args.sb3 + tc * args.sb2 + iv1 * args.sb1;
                const uint do_off = (iv3 * n_tokens * H + iv1) * S_v + tc * S_v * H;
                const uint tv     = iv1 + H * (t + n_tokens * iv3);  // (v-head, token) output index
                const float beta_val = data_beta[gb_off];

                // this token's scratch
                const ulong st_base = sc_S  + (ulong) tc * state_size;
                const ulong a_base  = sc_A  + (ulong) tc * state_size;
                const ulong u_base  = sc_u  + (ulong) tc * S_v;
                const ulong sd_base = sc_sd + (ulong) tc * S_v;

                float dbeta  = 0.0;
                float dg_tot = 0.0;

                for (uint rw = 0; rw < row_waves; ++rw) {
                    const uint i = rw * rows_active + i_lane;
                    const float k_i = data_k[k_off + i];

                    float dq = 0.0, dk = 0.0, dg = 0.0;
                    dbeta = 0.0;   // every row wave recomputes the same per-token value
                    for (uint jj = 0; jj < S_v; ++jj) {
                        const float st_ij = data_dst[st_base + jj * S_v + i];
                        const float a_ij  = data_dst[a_base  + jj * S_v + i];
                        const float u_j   = data_dst[u_base  + jj];
                        const float sd_j  = data_dst[sd_base + jj];
                        const float do_j  = data_d[do_off + jj];

                        const float delta_j = beta_val * u_j;
                        const float w_j     = beta_val * sd_j;
                        // exp(g)*S_prev reconstructed from the forward update
                        const float sp_ij   = fma(-k_i, delta_j, st_ij);

                        dq    = fma(st_ij, do_j, dq);
                        dk   += fma(a_ij, delta_j, -sp_ij * w_j);
                        dg    = fma(fma(-k_i, w_j, a_ij), sp_ij, dg);
                        dbeta = fma(sd_j, u_j, dbeta);
                    }

                    // d_q/d_k accumulate over the v-head group (gi/sgi); the first iteration
                    // initialises instead of zeroing up front. Row (t, i)'s writer is the same
                    // thread every iteration, so no cross-thread ordering is needed.
                    if (t_ok) {
                        const uint row = (iq1 + neq1 * (t + n_tokens * iq3)) * S_v + i;
                        if (gi == 0u && sgi == 0u) {
                            data_dst[row]          = scale * dq;
                            data_dst[args.off_dk + row] = dk;
                        } else {
                            data_dst[row]          = fma(scale, dq, data_dst[row]);
                            data_dst[args.off_dk + row] += dk;
                        }
                        if (kda) {
                            data_dst[args.off_dg + tv * S_v + i] = dg;
                        }
                    }
                    if (!kda) {
                        // scalar d_g: sum over this token's rows
                        dg_tot += gdn_reduce_token_block(
                                    t_ok ? dg : 0.0,
                                    tid,
                                    rows_active,
                                    simdgroup_width,
                                    tiisg,
                                    sgitg,
                                    sh_sg);
                    }
                }

                // dbeta is identical across a token's rows (broadcast operands), so any
                // row wave's value is the full per-token sum.
                if (t_ok && i_lane == 0u) {
                    data_dst[args.off_db + tv] = dbeta;
                    if (!kda) {
                        data_dst[args.off_dg + tv] = dg_tot;
                    }
                }
            }

            // scratch is reused by the next group member; the last iteration needs no barrier
            if (gi + 1u < group || sgi + 1u < rq3) {
                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
            }
        }
    }
}

kernel void kernel_gated_delta_net_back(
        constant ggml_metal_kargs_gated_delta_net_back & args,
        device const float * data_q,
        device const float * data_k,
        device const float * data_v,
        device const float * data_g,
        device const float * data_beta,
        device const float * data_state,
        device const float * data_d,
        device       float * data_dst,
        threadgroup  float * sh_sg[[threadgroup(0)]],
        uint3 tgpig[[threadgroup_position_in_grid]],
        uint3 tpitg[[thread_position_in_threadgroup]],
        uint3 threads_per_tg[[threads_per_threadgroup]],
        uint  tid[[thread_index_in_threadgroup]],
        uint  tiisg[[thread_index_in_simdgroup]],
        uint  simdgroup_width[[threads_per_simdgroup]],
        uint  simdgroups_per_tg[[simdgroups_per_threadgroup]],
        uint  sgitg[[simdgroup_index_in_threadgroup]]) {

// the impl is templated only on S_v / lanes_per_col; the host restricts S_v to a power
// of two <= 256 and always picks a lanes_per_col that divides it, so the powers of two
// up to 256/8 cover every dispatchable (S_v, lanes_per_col) pair.
#define GDN_FOR_EACH_ROWS_PER_LANE(X) \
    X(1)                              \
    X(2)                              \
    X(4)                              \
    X(8)                              \
    X(16)                             \
    X(32)

#define GDN_BACK_IMPL(ROWS_PER_LANE)                                \
    if (FC_gdn_back_S_v == (ROWS_PER_LANE)*FC_gdn_lanes_per_col) {  \
        gated_delta_net_back_impl<                                  \
            (ROWS_PER_LANE)>(                                       \
            args,                                                   \
            data_q, data_k, data_v, data_g,                         \
            data_beta, data_state,                                  \
            data_d, data_dst, sh_sg,                                \
            tgpig, tpitg, threads_per_tg, tid, tiisg,               \
            simdgroup_width, simdgroups_per_tg, sgitg);             \
        return;                                                     \
    }

GDN_FOR_EACH_ROWS_PER_LANE(GDN_BACK_IMPL)

#undef GDN_BACK_IMPL
#undef GDN_FOR_EACH_ROWS_PER_LANE
}
