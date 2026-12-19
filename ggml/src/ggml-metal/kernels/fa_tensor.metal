#include "common.h"

#ifdef GGML_METAL_HAS_TENSOR

constant bool FC_flash_attn_ext_tensor_has_mask  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 0)]];
constant bool FC_flash_attn_ext_tensor_has_sinks [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 1)]];
constant bool FC_flash_attn_ext_tensor_has_bias  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 2)]];
constant bool FC_flash_attn_ext_tensor_has_scap  [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 3)]];
constant bool FC_flash_attn_ext_tensor_has_indexed_bias [[function_constant(FC_FLASH_ATTN_EXT_TENSOR + 4)]];

// ref: https://arxiv.org/pdf/2307.08691.pdf
template<
    typename T,                                 // Q, K, V and P types
    typename T4,
    short DK,                                   // K head size
    short DV,                                   // V head size
    short Q   = OP_FLASH_ATTN_EXT_TENSOR_NQPSG, // queries per threadgroup
    short C   = OP_FLASH_ATTN_EXT_TENSOR_NCPSG, // cache items per threadgroup
    short NSG = OP_FLASH_ATTN_EXT_TENSOR_NSG>   // number of simd groups
kernel void kernel_flash_attn_ext_tensor(
        constant ggml_metal_kargs_flash_attn_ext & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * sinks,
        device const char * blk,
        device       char * dst,
        device const float * bias_table,
        device const int   * bias_indices,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = Q/NSG;
    constexpr short NC = C/NW; // columns per thread

    static_assert(DK % 4 == 0,  "DK must be divisible by 4");
    static_assert(Q % NSG == 0, "Q must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");

    const int iq3 = tgpig[2];
    const int iq2 = tgpig[1];
    const int iq1 = tgpig[0]*Q;

    const short tiitg = sgitg*NW + tiisg;

    threadgroup T     * sq = (threadgroup T     *) shmem;       // [Q, DK] queries
    threadgroup float * ss = (threadgroup float *) (sq + Q*DK); // [Q, C]  scores
    threadgroup T     * sp = (threadgroup T     *) (ss + Q*C);  // [Q, C]  probabilities
    threadgroup float * sr = (threadgroup float *) (sp + Q*C);  // [Q]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + Q);    // [1]     last iteration (ic0 + 1) that rescaled O

    q += iq1*args.nb01 + iq2*args.nb02 + iq3*args.nb03;

    {
        const int ikv2 = iq2/(args.ne02/args.ne_12_2);
        const int ikv3 = iq3/(args.ne03/args.ne_12_3);

        k += ikv2*args.nb12 + ikv3*args.nb13;
        v += ikv2*args.nb22 + ikv3*args.nb23;
    }

    // with softcap the scale is small (scale/softcap), so it is applied to the scores to keep the precision of Q
    const float qscale = FC_flash_attn_ext_tensor_has_scap ? 1.0f : args.scale;

    // load the queries, with the scale folded in
    for (int i = tiitg; i < Q*DK/4; i += NT) {
        const int j = i/(DK/4);

        float4 q4 = 0.0f;
        if (iq1 + j < args.ne01) {
            q4 = ((device const float4 *) (q + j*args.nb01))[i%(DK/4)];
        }

        ((threadgroup T4 *) sq)[i] = (T4) (q4*qscale);
    }

    device const half * pm[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        pm[jj] = (device const half *) (mask + (iq1 + j)*args.nb31 + (iq2%args.ne32)*args.nb32 + (iq3%args.ne33)*args.nb33);
    }

    {
        const int nblk1 = (args.ne01 + Q - 1)/Q;
        const int nblk0 = (args.ne11 + C - 1)/C;

        blk += (((iq3%args.ne33)*args.ne32 + (iq2%args.ne32))*nblk1 + iq1/Q)*nblk0;
    }

    float M[NQ];
    float S[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        M[jj] = -FLT_MAX/2;
        S[jj] = 0.0f;
    }

    float slope = 1.0f;

    // ALiBi
    if (FC_flash_attn_ext_tensor_has_bias) {
        const short h = iq2;

        const float base = h < args.n_head_log2 ? args.m0 : args.m1;
        const short exph = h < args.n_head_log2 ? h + 1 : 2*(h - args.n_head_log2) + 1;

        slope = pow(base, exph);
    }

    const int sk = args.ns10;
    const int sv = args.ns20;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, Q));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  Q));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  Q));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(Q, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    auto tv0 = tensor((device T *) v, dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv0), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    if (tiitg == 0) {
        sf[0] = 0;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the host guarantees ne11 % C == 0
    for (int ic0 = 0, ic = 0; ic < args.ne11; ++ic0, ic += C) {
        char blk_cur = 1;

        if (FC_flash_attn_ext_tensor_has_mask) {
            blk_cur = blk[ic0];

            if (blk_cur == 0) {
                continue;
            }
        }

        // Q*K^T
        {
            auto tk = tensor((device T *) (k + (uint64_t) ic*args.nb11), dextents<int32_t, 2>(DK, C), array<int, 2>({1, sk}));

            mm_qk.run(tq, tk, ts);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short j = jj*NSG + sgitg;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[j*C + ii*NW + tiisg];
            }

            if (FC_flash_attn_ext_tensor_has_scap) {
                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    s[ii] = args.logit_softcap*precise::tanh(s[ii]*args.scale);
                }
            }

            if (FC_flash_attn_ext_tensor_has_mask && (blk_cur != 2 || FC_flash_attn_ext_tensor_has_indexed_bias) && iq1 + j < args.ne31) {
                const int64_t flat_q = (int64_t) iq3*args.ne01 + (iq1 + j);

                FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                    const int key = ic + ii*NW + tiisg;

                    half m = blk_cur == 2 ? 0.0h : pm[jj][key];
                    if (FC_flash_attn_ext_tensor_has_indexed_bias && iq1 + j < args.ne01 && key < args.ne11) {
                        m = fa_add_indexed_bias(m, bias_table, bias_indices, flat_q, iq2, key, args.bias_n_bins, args.bias_n_keys, args.bias_query_stride);
                    }
                    s[ii] += slope*(float) m;
                }
            }

            float m = M[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling: move the running max only when it grows by more than 8 (e^8 fits in half)
            float ms = 1.0f;

            if (m > M[jj] + 8.0f) {
                ms    = exp(M[jj] - m);
                M[jj] = m;

                if (tiisg == 0) {
                    sf[0] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const T p = (T) exp(s[ii] - M[jj]);

                sp[j*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            S[jj] = S[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[j] = ms;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = diag(ms)*O + P*V
        if (sf[0] == ic0 + 1) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        {
            auto tv = tensor((device T *) (v + (uint64_t) ic*args.nb21), dextents<int32_t, 2>(DV, C), array<int, 2>({1, sv}));

            mm_pv.run(tp, tv, co);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short j = jj*NSG + sgitg;

        // the sink only adds to the denominator - its rescale of O is folded into the final scale
        float ms = 1.0f;

        if (FC_flash_attn_ext_tensor_has_sinks) {
            const float s = ((device const float *) sinks)[iq2];
            const float m = max(M[jj], s);

            ms = exp(M[jj] - m);

            S[jj] = S[jj]*ms + exp(s - m);
        }

        if (tiisg == 0) {
            sr[j] = S[jj] == 0.0f ? 0.0f : ms/S[jj];
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] *= sr[co.get_multidimensional_index(i)[1]];
        }
    }

    // store to global memory - rows past ne01 are clipped by the tensor extents
    device float * pdst = (device float *) dst + ((uint64_t) iq3*args.ne2*args.ne1 + iq2 + (uint64_t) iq1*args.ne1)*DV;

    auto td = tensor(pdst, dextents<int32_t, 2>(DV, args.ne01 - iq1), array<int, 2>({1, args.ne1*DV}));

    co.store(td);
}

typedef decltype(kernel_flash_attn_ext_tensor<half, half4, 64, 64>) flash_attn_ext_tensor_t;

template [[host_name("kernel_flash_attn_ext_tensor_f16_dk64_dv64"  )]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk128_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk192_dv128")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk256_dv256")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk512_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_f16_dk576_dv512")]]  kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<half, half4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk64_dv64"  )]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 64,  64>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk128_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 128, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk192_dv128")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 192, 128>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk256_dv256")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 256, 256>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk512_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 512, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;
template [[host_name("kernel_flash_attn_ext_tensor_bf16_dk576_dv512")]] kernel flash_attn_ext_tensor_t kernel_flash_attn_ext_tensor<bfloat, bfloat4, 576, 512, OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE>;

constant int32_t FC_flash_attn_ext_rows_tensor_nwg [[function_constant(FC_FLASH_ATTN_EXT_ROWS_TENSOR + 0)]];

// FA over kv_rows lists (ggml_flash_attn_ext_rows) on the matrix units. a threadgroup takes the GQA query heads of one
// KV head for NRT query rows of a list slice: these M = NRT*GQA fused rows (row j, head h at j*GQA + h) share every
// K/V row of the list, so a step gathers its C rows once into threadgroup memory, the K rows for Q*K^T, then the V rows
// in their place for P*V. workgroup iwg takes the steps iwg, iwg + NWG, ... so that the live part of a padded list
// spreads over all of them. each writes its unnormalized O and its S and M per fused row to the temp buffer; a
// workgroup that attended nothing writes S = 0 only (kernel_flash_attn_ext_rows_reduce)
// grid: (NWG, ne01/NRT row blocks * KV heads, slices)
template<
    short DK,
    short DV,
    short NRT, // query rows of a threadgroup
    short GQA, // query heads per KV head
    short C   = OP_FLASH_ATTN_EXT_ROWS_TENSOR_C,
    short NSG = OP_FLASH_ATTN_EXT_ROWS_TENSOR_NSG>
kernel void kernel_flash_attn_ext_rows_tensor(
        constant ggml_metal_kargs_flash_attn_ext_vec & args,
        device const char * q,
        device const char * k,
        device const char * v,
        device const char * mask,
        device const char * rows,
        device       char * tmp,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr short M  = NRT*GQA;
    constexpr short NW = N_SIMDWIDTH;
    constexpr short NT = NW*NSG;
    constexpr short NQ = M/NSG; // fused rows of a simdgroup in the softmax
    constexpr short NC = C/NW;  // columns of a thread in the softmax
    constexpr short DS = DK > DV ? DK : DV;
    constexpr short NGK = C*(DK/8)/NT; // 16-byte K loads of a thread a step
    constexpr short NGV = C*(DV/8)/NT;

    static_assert(C*(DK/8) % NT == 0 && C*(DV/8) % NT == 0, "a step's rows split evenly over the threads");
    static_assert(M % NSG == 0, "M must be divisible by NSG");
    static_assert(C % NW == 0,  "C must be divisible by NW");
    static_assert(DK % 8 == 0 && DV % 8 == 0, "rows are gathered 16 bytes at a time");

    const int NWG = FC_flash_attn_ext_rows_tensor_nwg;

    const int nrb = args.ne01/NRT;

    const int iwg = tgpig[0];
    const int ikv = tgpig[1]/nrb;
    const int irb = tgpig[1]%nrb;
    const int iq3 = tgpig[2];

    threadgroup half  * sq = (threadgroup half  *) shmem;       // [M, DK] queries
    threadgroup half  * sk = sq + M*DK;                          // [C, DS] the step's K rows, then its V rows
    threadgroup float * ss = (threadgroup float *) (sk + C*DS);  // [M, C]  scores
    threadgroup half  * sp = (threadgroup half  *) (ss + M*C);   // [M, C]  probabilities
    threadgroup half  * sm = sp + M*C;                           // [NRT, C] masks of the step
    threadgroup int   * si = (threadgroup int   *) (sm + NRT*C); // [C]     cells of the step
    threadgroup float * sr = (threadgroup float *) (si + C);     // [M]     per-row scale of O
    threadgroup int   * sf = (threadgroup int   *) (sr + M);     // [NSG]   last step (ic0 + 1) a simdgroup rescaled O

    static_assert(NSG*sizeof(int) <= 16, "the rescale flags fit the 16 bytes the host reserves");

    // the queries with the scale folded in
    for (int i = tiitg; i < M*DK/4; i += NT) {
        const int f = i/(DK/4);
        const int j = irb*NRT + f/GQA;

        const float4 q4 = ((device const float4 *) (q + j*args.nb01 + (ikv*GQA + f%GQA)*args.nb02 + iq3*args.nb03))[i%(DK/4)];

        ((threadgroup half4 *) sq)[i] = (half4) (q4*args.scale);
    }

    if (tiitg < NSG) {
        sf[tiitg] = 0;
    }

    device const int  * list = (device const int *) rows + (int64_t)(iq3%args.ne33)*args.ne11;
    device const char * pm   = mask + (irb*NRT)*args.nb31 + (iq3%args.ne33)*args.nb33;

    k += ikv*args.nb12;
    v += ikv*args.nb22;

    auto tq = tensor(sq, dextents<int32_t, 2>(DK, M));
    auto tk = tensor(sk, dextents<int32_t, 2>(DK, C));
    auto tv = tensor(sk, dextents<int32_t, 2>(DV, C));
    auto ts = tensor(ss, dextents<int32_t, 2>(C,  M));
    auto tp = tensor(sp, dextents<int32_t, 2>(C,  M));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, C, DK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroups<NSG>> mm_qk;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(M, DV, C, false, false, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<NSG>> mm_pv;

    // the O matrix from the paper
    auto co = mm_pv.template get_destination_cooperative_tensor<decltype(tp), decltype(tv), float>();

    FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
        if (co.is_valid_element(i)) {
            co[i] = 0.0f;
        }
    }

    float Mr[NQ];
    float Sr[NQ];

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        Mr[jj] = -FLT_MAX/2;
        Sr[jj] = 0.0f;
    }

    bool live = false; // a step of this workgroup was attended

    const int n_steps = args.ne11/C;

    for (int ic0 = iwg; ic0 < n_steps; ic0 += NWG) {
        const int ic = ic0*C;

        // the readers of the previous step's cells, masks and stage are done
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (int i = tiitg; i < C; i += NT) {
            si[i] = list[ic + i];
        }
        for (int i = tiitg; i < NRT*C; i += NT) {
            sm[i] = ((device const half *) (pm + (i/C)*args.nb31))[ic + i%C];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // skip a step that no row attends: each simdgroup reads all the masks, so they all skip together
        {
            bool any = false;
            for (int i = tiisg; i < NRT*C; i += NW) {
                any = any || sm[i] != -INFINITY;
            }
            if (!simd_any(any)) {
                continue;
            }
        }

        live = true;

        // the K rows, 16 bytes a thread; padding (-1) gathers zeros. all the cells, then all the loads, then all the
        // stores: a store to the stage between them would order each load after the previous one
        {
            int   cg[NGK];
            uint4 xg[NGK];

            FOR_UNROLL (short g = 0; g < NGK; ++g) {
                cg[g] = si[(g*NT + tiitg)/(DK/8)];
            }
            FOR_UNROLL (short g = 0; g < NGK; ++g) {
                xg[g] = cg[g] >= 0 ? ((device const uint4 *) (k + (uint64_t) cg[g]*args.nb11))[(g*NT + tiitg)%(DK/8)] : uint4(0);
            }
            FOR_UNROLL (short g = 0; g < NGK; ++g) {
                ((threadgroup uint4 *) sk)[g*NT + tiitg] = xg[g];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        mm_qk.run(tq, tk, ts);

        // the scores are written and the stage is free for the V rows
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // the V rows: loaded before the softmax, stored after it
        uint4 xv[NGV];
        {
            int cg[NGV];

            FOR_UNROLL (short g = 0; g < NGV; ++g) {
                cg[g] = si[(g*NT + tiitg)/(DV/8)];
            }
            FOR_UNROLL (short g = 0; g < NGV; ++g) {
                xv[g] = cg[g] >= 0 ? ((device const uint4 *) (v + (uint64_t) cg[g]*args.nb21))[(g*NT + tiitg)%(DV/8)] : uint4(0);
            }
        }

        // online softmax
        FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
            const short f = jj*NSG + sgitg;
            const short j = f/GQA;

            float s[NC];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                s[ii] = ss[f*C + ii*NW + tiisg] + (float) sm[j*C + ii*NW + tiisg];
            }

            float m = Mr[jj];

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                m = max(m, s[ii]);
            }

            m = simd_max(m);

            // lazy rescaling, as in kernel_flash_attn_ext_tensor
            float ms = 1.0f;

            if (m > Mr[jj] + 8.0f) {
                ms     = exp(Mr[jj] - m);
                Mr[jj] = m;

                // a flag per simdgroup, read by all of them after the barrier below
                if (tiisg == 0) {
                    sf[sgitg] = ic0 + 1;
                }
            }

            float sum = 0.0f;

            FOR_UNROLL (short ii = 0; ii < NC; ++ii) {
                // the sum uses the same rounded values as P*V
                const half p = (half) exp(s[ii] - Mr[jj]);

                sp[f*C + ii*NW + tiisg] = p;

                sum += (float) p;
            }

            Sr[jj] = Sr[jj]*ms + simd_sum(sum);

            if (tiisg == 0) {
                sr[f] = ms;
            }
        }

        FOR_UNROLL (short g = 0; g < NGV; ++g) {
            ((threadgroup uint4 *) sk)[g*NT + tiitg] = xv[g];
        }

        // the probabilities, the scales and the V rows are written
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool rescale = false;
        FOR_UNROLL (short i = 0; i < NSG; ++i) {
            rescale = rescale || sf[i] == ic0 + 1;
        }

        if (rescale) {
            FOR_UNROLL (short i = 0; i < co.get_capacity(); ++i) {
                if (co.is_valid_element(i)) {
                    co[i] *= sr[co.get_multidimensional_index(i)[1]];
                }
            }
        }

        mm_pv.run(tp, tv, co);
    }

    // the partials of the fused rows: O [nrows, NWG, DV], then S and M [nrows, NWG, 2]. fused row j*GQA + h of a slice
    // and KV head is at ((iq3*n_kv + ikv)*ne01*GQA + j*GQA + h
    const int64_t nrows = (int64_t) args.ne1*args.ne2*args.ne3;
    const int64_t prow0 = ((int64_t) iq3*args.ne_12_2 + ikv)*args.ne01*GQA + irb*M;

    device float * to = (device float *) tmp;
    device float * ts2 = (device float *) tmp + nrows*NWG*DV;

    FOR_UNROLL (short jj = 0; jj < NQ; ++jj) {
        const short f = jj*NSG + sgitg;

        if (tiisg == 0) {
            ts2[((prow0 + f)*NWG + iwg)*2 + 0] = Sr[jj];
            ts2[((prow0 + f)*NWG + iwg)*2 + 1] = Mr[jj];
        }
    }

    if (live) {
        auto td = tensor(to + (prow0*NWG + iwg)*DV, dextents<int32_t, 2>(DV, M), array<int, 2>({1, NWG*DV}));

        co.store(td);
    }
}

typedef decltype(kernel_flash_attn_ext_rows_tensor<256, 256, 1, 8>) flash_attn_ext_rows_tensor_t;

template [[host_name("kernel_flash_attn_ext_rows_tensor_f16_dk256_dv256_r1_g8")]] kernel flash_attn_ext_rows_tensor_t kernel_flash_attn_ext_rows_tensor<256, 256, 1, 8>;
template [[host_name("kernel_flash_attn_ext_rows_tensor_f16_dk256_dv256_r2_g8")]] kernel flash_attn_ext_rows_tensor_t kernel_flash_attn_ext_rows_tensor<256, 256, 2, 8>;
template [[host_name("kernel_flash_attn_ext_rows_tensor_f16_dk128_dv128_r1_g8")]] kernel flash_attn_ext_rows_tensor_t kernel_flash_attn_ext_rows_tensor<128, 128, 1, 8>;
template [[host_name("kernel_flash_attn_ext_rows_tensor_f16_dk128_dv128_r2_g8")]] kernel flash_attn_ext_rows_tensor_t kernel_flash_attn_ext_rows_tensor<128, 128, 2, 8>;

constant int32_t FC_flash_attn_ext_rows_reduce_dv   [[function_constant(FC_FLASH_ATTN_EXT_ROWS_TENSOR + 1)]];
constant int32_t FC_flash_attn_ext_rows_reduce_nwg  [[function_constant(FC_FLASH_ATTN_EXT_ROWS_TENSOR + 2)]];
// the attention gate, as in kernel_flash_attn_ext_vec_reduce
constant bool    FC_flash_attn_ext_rows_reduce_gate [[function_constant(FC_FLASH_ATTN_EXT_ROWS_TENSOR + 3)]];

// combines the workgroups of kernel_flash_attn_ext_rows_tensor: a threadgroup per output row, a thread per 4 values. a
// workgroup with S == 0 attended nothing of the row and may not have written its O
kernel void kernel_flash_attn_ext_rows_reduce(
        constant ggml_metal_kargs_flash_attn_ext_rows_reduce & args,
        device const char * htmp,
        device       char * dst,
        device const char * gate,
        device       char * out,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int DV  = FC_flash_attn_ext_rows_reduce_dv;
    const int NWG = FC_flash_attn_ext_rows_reduce_nwg;
    const int DV4 = DV/4;

    const int rid = tgpig;
    const int iq2 = rid % args.ne02;
    const int tok = rid / args.ne02;
    const int j   = tok % args.ne01;
    const int iq3 = tok / args.ne01;

    const int64_t prow = ((int64_t) iq3*(args.ne02/args.gqa) + iq2/args.gqa)*args.ne01*args.gqa + j*args.gqa + iq2%args.gqa;

    device const float  * st = (device const float  *) htmp + (int64_t) args.nrows*NWG*DV + prow*NWG*2;
    device const float4 * h4 = (device const float4 *) htmp + prow*NWG*DV4;

    float m = -FLT_MAX/2;
    for (int w = 0; w < NWG; ++w) {
        if (st[2*w + 0] > 0.0f) {
            m = max(m, st[2*w + 1]);
        }
    }

    float  S = 0.0f;
    float4 o = 0.0f;
    for (int w = 0; w < NWG; ++w) {
        const float sw = st[2*w + 0];
        if (sw > 0.0f) {
            const float ms = exp(st[2*w + 1] - m);

            S += sw*ms;
            o += h4[w*DV4 + tiitg]*ms;
        }
    }

    o *= S == 0.0f ? 0.0f : 1.0f/S;

    ((device float4 *) dst)[(int64_t) rid*DV4 + tiitg] = o;

    if (FC_flash_attn_ext_rows_reduce_gate) {
        // after dst: out may be dst itself (a MUL in place)
        device const float4 * gate4 = (device const float4 *) (gate + (rid/args.ne02)*args.nbg2 + (rid%args.ne02)*args.nbg1);

        ((device float4 *) out)[(int64_t) rid*DV4 + tiitg] = (1/(1 + exp(-gate4[tiitg])))*o;
    }
}

#endif // GGML_METAL_HAS_TENSOR
