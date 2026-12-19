#include "common.h"
#include "dequantize.h"

// dequantize a quantized KV cache tensor to contiguous F16 before running the F16 flash attention kernels
// - one thread per block; dispatched separately for K and V
// - ref: https://github.com/ggml-org/llama.cpp/pull/27390
template <
    typename block_t,
    short QK,
    void (*deq_t4x4)(device const block_t *, short, thread float4x4 &)>
kernel void kernel_flash_attn_ext_kv_f16(
        constant ggml_metal_kargs_flash_attn_ext_kv_f16 & args,
        device const char * x,
        device       half * x_dst,
        uint gid [[thread_position_in_grid]]) {
    if (gid >= (uint) args.nblocks) {
        return;
    }

    const uint nb = args.ne0/QK;
    const uint i0 = gid%nb;
    uint ib       = gid/nb;
    const uint i1 = ib%args.ne1;
    ib /= args.ne1;
    const uint i2 = ib%args.ne2;
    const uint i3 = ib/args.ne2;

    const uint64_t offs = i0*args.nb0 + i1*args.nb1 + i2*args.nb2 + i3*args.nb3;

    device const block_t * src = (device const block_t *) (x + offs);
    device half4 * dst = (device half4 *) x_dst + (QK/4)*gid;

    for (short i = 0; i < QK/16; ++i) {
        float4x4 reg;
        deq_t4x4(src, i, reg);
        dst[4*i + 0] = (half4) reg[0];
        dst[4*i + 1] = (half4) reg[1];
        dst[4*i + 2] = (half4) reg[2];
        dst[4*i + 3] = (half4) reg[3];
    }
}

typedef decltype(kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>) kernel_flash_attn_ext_kv_f16_t;

template [[host_name("kernel_flash_attn_ext_kv_q4_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_0, 32, dequantize_q4_0>;
template [[host_name("kernel_flash_attn_ext_kv_q4_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q4_1, 32, dequantize_q4_1>;
template [[host_name("kernel_flash_attn_ext_kv_q5_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_0, 32, dequantize_q5_0>;
template [[host_name("kernel_flash_attn_ext_kv_q5_1_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q5_1, 32, dequantize_q5_1>;
template [[host_name("kernel_flash_attn_ext_kv_q8_0_f16")]] kernel kernel_flash_attn_ext_kv_f16_t kernel_flash_attn_ext_kv_f16<block_q8_0, 32, dequantize_q8_0>;

// gather the K/V cache rows referenced by the kv_rows lists into contiguous F16 buffers
// - one threadgroup per (row, stream); the attention is then run as a standard dense op over the
//   gathered rows, which avoids the per-tile K/V gather in the main kernels
// - negative rows are padding: filled with zeros, their mask entries are -INF so they contribute nothing
kernel void kernel_flash_attn_ext_rows(
        constant ggml_metal_kargs_flash_attn_ext_rows & args,
        device const char * k_src,
        device const char * v_src,
        device const int  * rows,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t i1 = tgpig[0]; // row index
    const int64_t i3 = tgpig[1]; // stream

    const int64_t row = rows[i1 + i3*args.ne11];

    // gathered layout: [DK, n_rows, n_head_kv, n_streams] and [DV, n_rows, n_head_kv, n_streams] F16
    device half4 * k_dst = (device half4 *) (dst + i3*args.ne_12_2*args.ne11*args.ne10*sizeof(half));
    device half4 * v_dst = (device half4 *) (dst + args.v_off + i3*args.ne_12_2*args.ne11*args.ne20*sizeof(half));

    // note: the K/V cache is shared by all streams (ne13 = ne23 = 1), the row list selects the rows
    // each thread copies up to 4 half4 values (32 bytes) to keep the memory transactions large
    // the chunks do not cross a head: with DK = 40 or 72 the half4 count per head is not a multiple of 4

    // K: all heads of this row
    {
        const int64_t per_head = args.ne10/4;
        const int64_t nc       = (per_head + 3)/4; // chunks per head

        for (int64_t i = tiitg; i < args.ne_12_2*nc; i += ntg.x) {
            const int64_t i2 = i/nc;
            const int64_t i0 = 4*(i%nc);
            const int      n  = (int) min((int64_t) 4, per_head - i0);

            device half4 * dst4 = k_dst + (i2*args.ne11 + i1)*per_head + i0;

            if (row >= 0) {
                device const half4 * src4 = (device const half4 *) (k_src + row*args.nb11 + i2*args.nb12) + i0;
                for (int j = 0; j < n; ++j) {
                    dst4[j] = src4[j];
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    dst4[j] = half4(0.0h);
                }
            }
        }
    }

    // V: all heads of this row
    {
        const int64_t per_head = args.ne20/4;
        const int64_t nc       = (per_head + 3)/4; // chunks per head

        for (int64_t i = tiitg; i < args.ne_12_2*nc; i += ntg.x) {
            const int64_t i2 = i/nc;
            const int64_t i0 = 4*(i%nc);
            const int      n  = (int) min((int64_t) 4, per_head - i0);

            device half4 * dst4 = v_dst + (i2*args.ne11 + i1)*per_head + i0;

            if (row >= 0) {
                device const half4 * src4 = (device const half4 *) (v_src + row*args.nb21 + i2*args.nb22) + i0;
                for (int j = 0; j < n; ++j) {
                    dst4[j] = src4[j];
                }
            } else {
                for (int j = 0; j < n; ++j) {
                    dst4[j] = half4(0.0h);
                }
            }
        }
    }
}

constant bool FC_flash_attn_ext_pad_has_mask [[function_constant(FC_FLASH_ATTN_EXT_PAD + 0)]];

constant int32_t FC_flash_attn_ext_pad_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_PAD + 25)]];

// pad the last chunk of C elements of k and v into a an extra pad buffer
kernel void kernel_flash_attn_ext_pad(
        constant ggml_metal_kargs_flash_attn_ext_pad & args,
        device const char * k,
        device const char * v,
        device const char * mask,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int32_t C = FC_flash_attn_ext_pad_ncpsg;

    device char * k_pad    = dst;
    device char * v_pad    = k_pad + args.nb11*C*args.ne_12_2*args.ne_12_3;
    device char * mask_pad = v_pad + args.nb21*C*args.ne_12_2*args.ne_12_3;

    const int32_t icp = args.ne11 % C;
    const int32_t ic0 = args.ne11 - icp;

    const int32_t i1 = tgpig[0];
    const int32_t i2 = tgpig[1];
    const int32_t i3 = tgpig[2];

    if (i2 < args.ne_12_2 && i3 < args.ne_12_3) {
        device const char * k_src = k + args.nb11*(ic0 + i1) + args.nb12*i2 + args.nb13*i3;
        device const char * v_src = v + args.nb21*(ic0 + i1) + args.nb22*i2 + args.nb23*i3;

        device char * k_dst = k_pad + args.nb11*i1 + args.nb11*C*i2 + args.nb11*C*args.ne_12_2*i3;
        device char * v_dst = v_pad + args.nb21*i1 + args.nb21*C*i2 + args.nb21*C*args.ne_12_2*i3;

        if (i1 >= icp) {
            // here it is not important the exact value that will be used as we rely on masking out the scores in the attention
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = 0;
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = 0;
            }
        } else {
            for (uint64_t i = tiitg; i < args.nb11; i += ntg.x) {
                k_dst[i] = k_src[i];
            }
            for (uint64_t i = tiitg; i < args.nb21; i += ntg.x) {
                v_dst[i] = v_src[i];
            }
        }
    }

    if (FC_flash_attn_ext_pad_has_mask) {
        if (i2 < args.ne32 && i3 < args.ne33) {
            for (int ib = i1; ib < args.ne31; ib += C) {
                device const half * mask_src = (device const half *)(mask      + args.nb31*ib + args.nb32*i2 + args.nb33*i3) + ic0;
                device       half * mask_dst = (device       half *)(mask_pad) + C*ib + C*args.ne31*i2 + C*args.ne31*args.ne32*i3;

                for (int i = tiitg; i < C; i += ntg.x) {
                    if (i >= icp) {
                        mask_dst[i] = -MAXHALF;
                    } else {
                        mask_dst[i] = mask_src[i];
                    }
                }
            }
        }
    }
}

constant bool    FC_flash_attn_ext_blk_has_rows [[function_constant(FC_FLASH_ATTN_EXT_BLK + 5)]];
constant int32_t FC_flash_attn_ext_blk_nqptg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 24)]];
constant int32_t FC_flash_attn_ext_blk_ncpsg [[function_constant(FC_FLASH_ATTN_EXT_BLK + 25)]];

// scan the blocks of the mask that are not masked
// 0 -     masked (i.e. full of -INF, skip)
// 1 - not masked (i.e. at least one element of the mask is not -INF)
// 2 - all zero
// with kv_rows (one list of cache rows per mask slice), 4 is added when the C list entries are consecutive cache rows
kernel void kernel_flash_attn_ext_blk(
        constant ggml_metal_kargs_flash_attn_ext_blk & args,
        device const char * mask,
        device       char * dst,
        device const int  * rows,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]]) {
    // block size C x Q
    const int32_t Q = FC_flash_attn_ext_blk_nqptg;
    const int32_t C = FC_flash_attn_ext_blk_ncpsg;

    constexpr short NW  = N_SIMDWIDTH;

    const int32_t i3 = tgpig[2]/args.ne32;
    const int32_t i2 = tgpig[2]%args.ne32;
    const int32_t i1 = tgpig[1];
    const int32_t i0 = tgpig[0];

    char res = i0*C + C > args.ne30 || i1*Q + Q > args.ne31 ? 1 : 0;

    device const half * mask_src = (device const half *) (mask + (i1*Q)*args.nb31 + i2*args.nb32 + i3*args.nb33) + i0*C + tiisg;

    // detailed check of the elements of the block
    if ((C > NW || Q > 1) && res == 0) {
        half mmin =  MAXHALF;
        half mmax = -MAXHALF;

        FOR_UNROLL (short j = 0; j < Q; ++j) {
            FOR_UNROLL (short ii = 0; ii < C/NW; ++ii) {
                mmin = min(mmin, mask_src[ii*NW]);
                mmax = max(mmax, mask_src[ii*NW]);
            }

            mask_src += args.nb31/2;
        }

        mmin = simd_min(mmin);
        mmax = simd_max(mmax);

        if (mmax > -MAXHALF) {
            if (mmin == 0.0 && mmax == 0.0) {
                res = 2;
            } else {
                res = 1;
            }
        }
    }

    if (FC_flash_attn_ext_blk_has_rows && res != 0) {
        device const int * list = rows + i3*args.ne30 + i0*C;

        const int r0 = list[0];

        bool seq = r0 >= 0;
        for (short i = tiisg; i < C; i += NW) {
            seq = seq && list[i] == r0 + i;
        }

        if (simd_all(seq)) {
            res |= 4;
        }
    }

    const int32_t nblk1 = ((args.ne01 + Q - 1)/Q);
    const int32_t nblk0 = ((args.ne30 + C - 1)/C);

    if (tiisg == 0) {
        dst[((i3*args.ne32 + i2)*nblk1 + i1)*nblk0 + i0] = res;
    }
}
// compress the finite entries of each KQ mask row into a list of KV indices (ascending order),
// padded with -1 up to n_kv_max_padded (a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG)
// one threadgroup per mask row; the mask remains the single source of truth for the values
kernel void kernel_flash_attn_ext_vec_idx(
        constant ggml_metal_kargs_flash_attn_ext_vec_idx & args,
        device const half * mask,
        device       int  * idx,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort3 ntg[[threads_per_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NLOCAL = 32; // max finite positions kept in registers per thread

    const int i1 = tgpig[0];
    const int i2 = tgpig[1];
    const int i3 = tgpig[2];

    device const half * pm  = (device const half *) ((device const char *) mask + i1*args.nb31 + i2*args.nb32 + i3*args.nb33);
    device int * pidx = idx + (((int64_t)i3*args.ne32 + i2)*args.ne31 + i1)*args.n_kv_max_padded;

    const int n  = args.ne30;
    const int q  = n/ntg.x;
    const int r  = n%ntg.x;

    // each thread handles a contiguous slice of the mask row
    const int r0 = q*tiitg + min((int) tiitg, r);
    const int r1 = r0 + q + (tiitg < r ? 1 : 0);

    // count the finite entries in the slice and keep their positions in registers (single mask read)
    int cnt = 0;  // total finite entries in the slice
    int nloc = 0; // finite entries kept in registers
    int local[NLOCAL];
    for (int i = r0; i < r1; ++i) {
        if (isfinite((float) pm[i])) {
            if (nloc < NLOCAL) {
                local[nloc] = i;
                nloc++;
            }
            cnt++;
        }
    }

    const short sgitg = tiitg/NW;
    const short tiisg = tiitg%NW;

    threadgroup int tcount[8];

    // simd_sum is a collective: all lanes must evaluate it
    const int sg_sum = simd_sum(cnt);
    if (tiisg == 0) {
        tcount[sgitg] = sg_sum;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    int total = 0;
    for (short s = 0; s < ntg.x/NW; ++s) {
        total += tcount[s];
    }

    // base offset of this thread's slice in the output list (exclusive scan within the simdgroup)
    int sg_base = 0;
    for (short s = 0; s < sgitg; ++s) {
        sg_base += tcount[s];
    }

    // exclusive prefix scan of the per-thread counts within the simdgroup
    int incl = cnt;
    for (int d = 1; d < NW; d <<= 1) {
        const int v = simd_shuffle_up(incl, d);
        if (tiisg >= d) {
            incl += v;
        }
    }
    const int base = sg_base + (incl - cnt);

    // write the finite positions in order; if the hint is violated, keep only the first n_kv_max entries
    int j = 0;
    for (; j < nloc && base + j < args.n_kv_max; ++j) {
        pidx[base + j] = local[j];
    }

    // a dense mask may have more than NLOCAL finite entries in a slice; re-read the mask to write the rest
    if (cnt > nloc && base + nloc < args.n_kv_max) {
        int j2 = 0;
        for (int i = r0; i < r1; ++i) {
            if (isfinite((float) pm[i])) {
                if (j2 >= nloc) {
                    pidx[base + j2] = i;
                }
                j2++;
                if (base + j2 >= args.n_kv_max) {
                    break;
                }
            }
        }
    }

    // pad the tail of the list with -1
    const int count = min(total, args.n_kv_max);
    for (int i = count + tiitg; i < args.n_kv_max_padded; i += ntg.x) {
        pidx[i] = -1;
    }
}

constant int32_t FC_flash_attn_ext_vec_reduce_DV  [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 0)]];
constant int32_t FC_flash_attn_ext_vec_reduce_NWG [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 1)]];
// the attention gate (qwen4exp's QSA): sigmoid(gate)*o into out too, as GGML_METAL_FUSION_UNARY_MUL makes it
constant bool    FC_flash_attn_ext_vec_reduce_gate [[function_constant(FC_FLASH_ATTN_EXT_VEC_REDUCE + 2)]];

kernel void kernel_flash_attn_ext_vec_reduce(
        constant ggml_metal_kargs_flash_attn_ext_vec_reduce & args,
        device  const char * htmp,
        device        char * dst,
        device  const char * gate,
        device        char * out,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
#define NWG (FC_flash_attn_ext_vec_reduce_NWG)
#define DV  (FC_flash_attn_ext_vec_reduce_DV)

    const uint64_t rid = tgpig;

    // one lane per workgroup: with fewer than 32 workgroups the other lanes hold nothing
    const short iwg = tiisg;
    const bool  act = iwg < NWG;

    device const float  * ss    = (device const float  *) htmp + (uint64_t)args.nrows*DV*NWG;

    float S = act ? ss[rid*(2*NWG) + 2*iwg + 0] : 0.0f;
    float M = act ? ss[rid*(2*NWG) + 2*iwg + 1] : -FLT_MAX/2;

    const float m  = simd_max(M);
    const float ms = act ? exp(M - m) : 0.0f;

    S = simd_sum(S*ms);
    S = S == 0.0f ? 0.0f : 1.0f/S;

    const short DV4 = DV/4;

    device const float4 * htmp4 = (device const float4 *) htmp + rid*DV4*NWG;
    device       float4 * dst4  = (device       float4 *) dst  + rid*DV4;

    device const float4 * gate4 = (device const float4 *) (gate + (rid/args.ne1)*args.nbg2 + (rid%args.ne1)*args.nbg1);
    device       float4 * out4  = (device       float4 *) out + rid*DV4;

    for (short i = sgitg; i < DV4; i += NWG) {
        const float4 v = simd_sum(act ? htmp4[i*NWG + iwg]*ms : 0.0f);

        if (iwg == 0) {
            const float4 o = v*S;
            dst4[i] = o;
            if (FC_flash_attn_ext_vec_reduce_gate) {
                // after dst: out may be dst itself (a MUL in place)
                out4[i] = (1/(1 + exp(-gate4[i])))*o;
            }
        }
    }

#undef NWG
#undef DV
}

constant short FC_lightning_indexer_nh [[function_constant(FC_LIGHTNING_INDEXER + 0)]];
// k_rows (ggml_lightning_indexer_rows): score i reads K row k_rows[i], one K storage for all the slices of q
constant bool  FC_lightning_indexer_rows [[function_constant(FC_LIGHTNING_INDEXER_ROWS + 0)]];

template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &)>
kernel void kernel_lightning_indexer(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const char * krows,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK    = OP_LIGHTNING_INDEXER_DK;
    const     short NH    = FC_lightning_indexer_nh;
    constexpr short NHPTG = OP_LIGHTNING_INDEXER_NHPTG;
    constexpr short NKPSG = OP_LIGHTNING_INDEXER_NKPSG;
    constexpr short NSG   = OP_LIGHTNING_INDEXER_NSG;
    constexpr short NBPTG = OP_LIGHTNING_INDEXER_NBPTG;

    constexpr short DK4  = DK/4;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;

    constexpr short NK  = NKPSG*NSG; // keys    per threadgroup
    constexpr short NTG = 32*NSG;    // threads per threadgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;            // first key of this threadgroup
    const int i_kv     = i_kv_0 + sgitg*NKPSG;  // first key of this simdgroup

    threadgroup half sk[NK * DK16 * 16];
    threadgroup half4x4 * sk4x4 = (threadgroup half4x4 *) sk;

    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            device const kd4x4_t * kr = FC_lightning_indexer_rows ?
                (device const kd4x4_t *) (k + (uint64_t) ((device const int32_t *) krows)[i_kv_0 + ik]*args.nbk2) :
                (device const kd4x4_t *) (k + (i_kv_0 + ik)*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        sk4x4[i] = tmp;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // K tile of this simdgroup, transposed to [DK, NKPSG]
    simdgroup_half8x8 mk[DK8];

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        simdgroup_load(mk[i], sk + sgitg*NKPSG*DK + 8*i, DK, 0, true);
    }

    threadgroup half4   sq4[NHPTG*DK4];
    threadgroup half  * sq = (threadgroup half *) sq4;

    threadgroup float sw [NHPTG];
    threadgroup float sqk[NSG*NHPTG*NKPSG];

    const int i_batch_0 = tgpig.y*NBPTG;
    const int n_batch   = min((int) NBPTG, args.n_batch - i_batch_0);

    for (short ib = 0; ib < n_batch; ++ib) {
        const int i_batch = i_batch_0 + ib;

        device const char * pq = q + i_batch*args.nbq2 + i_stream*args.nbq3;
        device const char * pw = w + i_batch*args.nbw1 + i_stream*args.nbw3;

        float score = 0.0f;

        FOR_UNROLL (short i_head = 0; i_head < NH; i_head += NHPTG) {
            // stage the Q tile [DK, NHPTG] and the (prescaled) head weights, heads past NH are zero
            for (short i = tiitg; i < NHPTG*DK4; i += NTG) {
                const short ih = i/DK4;
                const short i4 = i%DK4;

                if (i_head + ih < NH) {
                    device const float4 * q4 = (device const float4 *) (pq + (i_head + ih)*args.nbq1);

                    sq4[ih*DK4 + i4] = half4(q4[i4]);
                } else {
                    sq4[ih*DK4 + i4] = half4(0.0h);
                }
            }

            if (tiitg < NHPTG) {
                sw[tiitg] = i_head + tiitg < NH ? ((device const float *) pw)[i_head + tiitg] : 0.0f;
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);

            FOR_UNROLL (short i = 0; i < DK8; ++i) {
                simdgroup_half8x8 mq;

                simdgroup_load(mq, sq + 8*i, DK, 0, false);
                simdgroup_multiply_accumulate(mqk, mq, mk[i], mqk);
            }

            threadgroup float * pqk = sqk + sgitg*NHPTG*NKPSG;

            simdgroup_store(mqk, pqk, NKPSG, 0, false);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // one lane per key: ReLU, apply the head weight and accumulate over the head tile
            if (tiisg < NKPSG) {
                FOR_UNROLL (short ih = 0; ih < NHPTG; ++ih) {
                    score += max(pqk[ih*NKPSG + tiisg], 0.0f)*sw[ih];
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tiisg < NKPSG) {
            const int ik = i_kv + tiisg;
            if (ik < args.n_kv) {
                device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

                pd[ik] = score + (float) pm[ik];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer<half4x4, 1, dequantize_f16>) kernel_lightning_indexer_t;

template [[host_name("kernel_lightning_indexer_f32")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<float4x4, 1, dequantize_f32>;
template [[host_name("kernel_lightning_indexer_f16")]]  kernel kernel_lightning_indexer_t kernel_lightning_indexer<half4x4,  1, dequantize_f16>;

#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_lightning_indexer_bf16")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<bfloat4x4, 1, dequantize_bf16>;
#endif

template [[host_name("kernel_lightning_indexer_q4_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_0, 2, dequantize_q4_0>;
template [[host_name("kernel_lightning_indexer_q4_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q4_1, 2, dequantize_q4_1>;
template [[host_name("kernel_lightning_indexer_q5_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_0, 2, dequantize_q5_0>;
template [[host_name("kernel_lightning_indexer_q5_1")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q5_1, 2, dequantize_q5_1>;
template [[host_name("kernel_lightning_indexer_q8_0")]] kernel kernel_lightning_indexer_t kernel_lightning_indexer<block_q8_0, 2, dequantize_q8_0>;

// the lightning indexer of few heads (NH of 2, 4 or 8, Qwen4-35B-A3B's QSA has 4) for the prompt-size batches of GPUs
// without the tensor API. kernel_lightning_indexer pads a token's heads to a tile of 8 and stages each token's queries
// behind two barriers; here simdgroup s holds the queries of 8/NH tokens (8 rows: token j, head h at j*NH + h) in
// registers and scores them against the NK keys that the threadgroup stages once for its NSG simdgroups. the ReLU, the
// head weights and the sum over a token's heads run on the products in registers: the rows of a token are lanes that
// differ in bits 1, 2 and 4 of their index (fm % NH)
// grid: (keys/NK, tokens/(NSG*8/NH), streams), NSG simdgroups
template<
    typename kd4x4_t,
    short nl_k,
    void (*deq_k)(device const kd4x4_t *, short, thread half4x4 &),
    short NSG>
kernel void kernel_lightning_indexer_fh(
        constant ggml_metal_kargs_lightning_indexer & args,
        device const char * q,
        device const char * k,
        device const char * w,
        device const char * m,
        device       char * dst,
        device const char * krows,
        threadgroup  half * sk [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short DK   = OP_LIGHTNING_INDEXER_DK;
    constexpr short DK8  = DK/8;
    constexpr short DK16 = DK/16;
    constexpr short NK   = OP_LIGHTNING_INDEXER_FH_NK;
    constexpr short NTG  = 32*NSG;

    const short NH  = FC_lightning_indexer_nh;
    const short TPS = 8/NH; // tokens of a simdgroup

    const int i_stream = tgpig.z;
    const int i_kv_0   = tgpig.x*NK;

    // a threadgroup whose tokens see none of its keys (the mask is -inf for all: the pools of other sequences in a
    // step of several, the keys after a prompt token) writes -inf, what the scores would give, and skips the K tile
    // and the products. Qwen4-35B-A3B at 8 requests of 64K: 3 of 4 threadgroups of a decode step
    {
        threadgroup short * sany = (threadgroup short *) (sk + NK*DK16*16);

        const int i_batch_0 = tgpig.y*NSG*TPS;
        const int n_tok     = min((int) (NSG*TPS), args.n_batch - i_batch_0);
        const int n_key     = min((int) NK, args.n_kv - i_kv_0);

        bool any = false;
        for (int i = tiitg; i < n_tok*NK; i += NTG) {
            const int it = i/NK;
            const int ik = i%NK;
            if (ik < n_key) {
                device const half * pm = (device const half *) (m + (i_batch_0 + it)*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
                any = any || (float) pm[i_kv_0 + ik] > -INFINITY;
            }
        }
        any = simd_any(any);
        if (tiisg == 0) {
            sany[sgitg] = any ? 1 : 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_tg = false;
        for (short s = 0; s < NSG; ++s) {
            any_tg = any_tg || sany[s] != 0;
        }
        if (!any_tg) {
            for (int i = tiitg; i < n_tok*NK; i += NTG) {
                const int it = i/NK;
                const int ik = i%NK;
                if (ik < n_key) {
                    device float * pd = (device float *) (dst + (i_batch_0 + it)*args.nb1 + i_stream*args.nb3);
                    pd[i_kv_0 + ik] = -INFINITY;
                }
            }
            return;
        }
    }

    // the K tile [NK, DK], keys past n_kv are zero
    for (short i = tiitg; i < NK*DK16; i += NTG) {
        const short ik  = i/DK16;
        const short i16 = i%DK16;

        half4x4 tmp;

        if (i_kv_0 + ik < args.n_kv) {
            device const kd4x4_t * kr = FC_lightning_indexer_rows ?
                (device const kd4x4_t *) (k + (uint64_t) ((device const int32_t *) krows)[i_kv_0 + ik]*args.nbk2) :
                (device const kd4x4_t *) (k + (i_kv_0 + ik)*args.nbk2 + i_stream*args.nbk3);

            deq_k(kr + i16/nl_k, i16%nl_k, tmp);
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                tmp[j] = half4(0.0h);
            }
        }

        ((threadgroup half4x4 *) sk)[i] = tmp;
    }

    // an 8x8 simdgroup matrix gives lane tiisg the elements (fm, fn) and (fm, fn + 1)
    const short fm = (tiisg/4 & 4) + (tiisg/2)%4;
    const short fn = (tiisg/4 & 2)*2 + (tiisg%2)*2;

    // the queries of row fm: token i_batch, head fm % NH (zero past the batch)
    const int i_batch = (tgpig.y*NSG + sgitg)*TPS + fm/NH;

    simdgroup_half8x8 mq[DK8];
    {
        device const float * pq = (device const float *) (q + i_batch*args.nbq2 + (fm%NH)*args.nbq1 + i_stream*args.nbq3) + fn;

        FOR_UNROLL (short i = 0; i < DK8; ++i) {
            thread auto & eq = mq[i].thread_elements();

            const float2 x = i_batch < args.n_batch ? *((device const float2 *) (pq + 8*i)) : float2(0.0f);

            eq[0] = (half) x[0];
            eq[1] = (half) x[1];
        }
    }

    const float wh = i_batch < args.n_batch ? ((device const float *) (w + i_batch*args.nbw1 + i_stream*args.nbw3))[fm%NH] : 0.0f;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the products of the 8 rows and the NK keys
    simdgroup_float8x8 mqk[NK/8];

    FOR_UNROLL (short c = 0; c < NK/8; ++c) {
        mqk[c] = make_filled_simdgroup_matrix<float, 8>(0.0f);
    }

    FOR_UNROLL (short i = 0; i < DK8; ++i) {
        FOR_UNROLL (short c = 0; c < NK/8; ++c) {
            simdgroup_half8x8 mk;
            simdgroup_load(mk, sk + 8*c*DK + 8*i, DK, 0, true);
            simdgroup_multiply_accumulate(mqk[c], mq[i], mk, mqk[c]);
        }
    }

    device const half  * pm = (device const half  *) (m   + i_batch*args.nbm1 + (i_stream % args.mask_ne3)*args.nbm3);
    device       float * pd = (device       float *) (dst + i_batch*args.nb1  + i_stream*args.nb3);

    FOR_UNROLL (short c = 0; c < NK/8; ++c) {
        thread auto & e = mqk[c].thread_elements();

        float s0 = max(e[0], 0.0f)*wh;
        float s1 = max(e[1], 0.0f)*wh;

        if (NH >= 2) {
            s0 += simd_shuffle_xor(s0, 2);
            s1 += simd_shuffle_xor(s1, 2);
        }
        if (NH >= 4) {
            s0 += simd_shuffle_xor(s0, 4);
            s1 += simd_shuffle_xor(s1, 4);
        }
        if (NH >= 8) {
            s0 += simd_shuffle_xor(s0, 16);
            s1 += simd_shuffle_xor(s1, 16);
        }

        const int ik = i_kv_0 + 8*c + fn;

        if (fm%NH == 0 && i_batch < args.n_batch) {
            if (ik < args.n_kv) {
                pd[ik] = s0 + (float) pm[ik];
            }
            if (ik + 1 < args.n_kv) {
                pd[ik + 1] = s1 + (float) pm[ik + 1];
            }
        }
    }
}

typedef decltype(kernel_lightning_indexer_fh<half4x4, 1, dequantize_f16, 8>) kernel_lightning_indexer_fh_t;

#define LI_FH(name, kd, nl, deq) \
template [[host_name("kernel_lightning_indexer_fh_" name "_nsg8" )]] kernel kernel_lightning_indexer_fh_t kernel_lightning_indexer_fh<kd, nl, deq, 8>; \
template [[host_name("kernel_lightning_indexer_fh_" name "_nsg16")]] kernel kernel_lightning_indexer_fh_t kernel_lightning_indexer_fh<kd, nl, deq, 16>;

LI_FH("f32",  float4x4,   1, dequantize_f32)
LI_FH("f16",  half4x4,    1, dequantize_f16)
#if defined(GGML_METAL_HAS_BF16)
LI_FH("bf16", bfloat4x4,  1, dequantize_bf16)
#endif
LI_FH("q4_0", block_q4_0, 2, dequantize_q4_0)
LI_FH("q4_1", block_q4_1, 2, dequantize_q4_1)
LI_FH("q5_0", block_q5_0, 2, dequantize_q5_0)
LI_FH("q5_1", block_q5_1, 2, dequantize_q5_1)
LI_FH("q8_0", block_q8_0, 2, dequantize_q8_0)

#undef LI_FH
