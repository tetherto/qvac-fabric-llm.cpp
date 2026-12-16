#include "common.h"
#include "dequantize.h"

constant bool FC_mul_mm_bc_inp [[function_constant(FC_MUL_MM + 0)]];
constant bool FC_mul_mm_bc_out [[function_constant(FC_MUL_MM + 1)]];
constant short FC_mul_mm_ne12  [[function_constant(FC_MUL_MM + 2)]];
constant short FC_mul_mm_ne13  [[function_constant(FC_MUL_MM + 3)]];
constant short FC_mul_mm_r2    [[function_constant(FC_MUL_MM + 4)]];
constant short FC_mul_mm_r3    [[function_constant(FC_MUL_MM + 5)]];
constant int32_t FC_mul_mm_id_map0_ne02 [[function_constant(FC_MUL_MM + 7)]];

// kernel_mul_mm_id: the Q8_0 weights are repacked into tiles (GGML_METAL_R32_TILE_Q8_0)
constant bool FC_mul_mm_id_r32_v [[function_constant(FC_MUL_MM + 9)]];
constant bool FC_mul_mm_id_r32 = is_function_constant_defined(FC_mul_mm_id_r32_v) && FC_mul_mm_id_r32_v;

// kernel_mul_mm_id_map0: entries per tile of the list (32 for kernel_mul_mm_id, 16 for the sorted grouped kernel)
constant short FC_mul_mm_id_map0_ntile_v [[function_constant(FC_MUL_MM + 6)]];
constant short FC_mul_mm_id_map0_ntile = is_function_constant_defined(FC_mul_mm_id_map0_ntile_v) ? FC_mul_mm_id_map0_ntile_v : 32;

// each block_q contains 16*nl weights
#ifdef GGML_METAL_HAS_TENSOR
template<
    typename SA, typename SA_4x4, typename SA_8x8,
    typename SB, typename SB_2x4, typename SB_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread SA_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * srcA,
        device const char * srcB,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig [[threadgroup_position_in_grid]],
        ushort tiitg [[thread_index_in_threadgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    (void) sgitg;

    // Matrix dimensions: A(M,K) x B(K,N) -> C(M,N)
    const int K = args.ne00;
    const int M = args.ne0;
    const int N = args.ne1;

    // Batch dimension handling; with a split K, z also carries the K slice
    const int im = tgpig.z / args.nsplit;
    const int is = tgpig.z % args.nsplit;
    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    // Batch offsets for srcA and srcB
    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;

    // Tile dimensions
    constexpr int NRB = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;
    constexpr int NRA = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;

    // Tile offsets in output matrix
    const int ra = tgpig.y * NRA;
    const int rb = tgpig.x * NRB;

    // Threadgroup memory for dequantized A tile only
    threadgroup SA * sa = (threadgroup SA *)(shmem);

    // Work-item count for A loading
    constexpr int A_WORK_ITEMS = NRA * N_MM_NK;
    constexpr int NUM_THREADS = N_SIMDWIDTH * N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y;

    // tA wraps threadgroup memory
    auto tA = tensor(sa, dextents<int32_t, 2>(N_MM_NK_TOTAL, NRA));

    // tB wraps device memory directly
    device T1 * ptrB = (device T1 *)(srcB + args.nb12*i12 + args.nb13*i13);
    const int strideB = args.nb11 / sizeof(T1);
    auto tB = tensor(ptrB, dextents<int32_t, 2>(K, N), array<int, 2>({1, strideB}));

    // Configure matmul operation
    // note: K is dynamic_extent (clamped to the valid range in PHASE 2), since a static
    //       N_MM_NK_TOTAL K tile would read src1 out of bounds when K % N_MM_NK_TOTAL != 0
    // ref: https://github.com/ggml-org/llama.cpp/pull/27064
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(
            NRB, NRA, static_cast<int>(dynamic_extent), false, true, true,
            mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> mm;

    auto cT = mm.get_destination_cooperative_tensor<decltype(tB), decltype(tA), float>();

    const int k_steps = (K + N_MM_NK_TOTAL - 1)/N_MM_NK_TOTAL;
    const int k_per   = (k_steps + args.nsplit - 1)/args.nsplit;
    const int k_begin = is*k_per*N_MM_NK_TOTAL;
    const int k_end   = min(K, k_begin + k_per*N_MM_NK_TOTAL);

    // Accumulate partial results over this slice of the K dimension
    for (int loop_k = k_begin; loop_k < k_end; loop_k += N_MM_NK_TOTAL) {
        // === PHASE 1: Dequantization of A into threadgroup memory ===
        for (int work = tiitg; work < A_WORK_ITEMS; work += NUM_THREADS) {
            const int row = work / N_MM_NK;
            const int k_chunk = work % N_MM_NK;
            const int k_pos = loop_k + k_chunk * 16;
            const short k_base = k_chunk * 16;

            // Bounds check: skip device read if row is out of matrix bounds
            if (ra + row < M) {
                if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
                    // Element-wise reads when K is not aligned (nb01 not aligned for half4x4/float4x4).
                    // MSL spec Table 2.5: half4x4 requires 8-byte alignment. When K is odd,
                    // nb01 = K*2 is not 8-byte aligned, so odd-row pointers are misaligned.
                    // Mirrors the legacy kernel's existing guard.
                    device const T0 * row_ptr = (device const T0 *)(srcA + args.nb01 * (ra + row) + offset0);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        sa[row * N_MM_NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? (SA) row_ptr[k_pos + i] : (SA)0;
                    }
                } else {
                    const int block_idx = k_pos / (16 * nl);
                    const short il = (k_pos / 16) % nl;

                    device const block_q * row_ptr = (device const block_q *)(srcA + args.nb01 * (ra + row) + offset0);

                    SA_4x4 temp_a;
                    dequantize_func(row_ptr + block_idx, il, temp_a);

                    FOR_UNROLL (short i = 0; i < 16; i++) {
                        // Zero-pad A for K positions beyond valid range (handles partial K iterations)
                        sa[row * N_MM_NK_TOTAL + (k_base + i)] = (k_pos + i < K) ? temp_a[i/4][i%4] : (SA)0;
                    }
                }
            } else {
                // Zero-pad rows beyond matrix bounds
                FOR_UNROLL (short i = 0; i < 16; i++) {
                    sa[row * N_MM_NK_TOTAL + (k_base + i)] = (SA)0;
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // === PHASE 2: Tensor matmul ===
        // Clamp the K extent of both operand tensors to the remaining valid K range so
        // the dynamic-K op never reads past the K extent of src1 (or the staged A tile).
        const int kExt = min(N_MM_NK_TOTAL, K - loop_k);

        auto tAv = tensor(sa, dextents<int32_t, 2>(kExt, NRA), array<int, 2>({1, N_MM_NK_TOTAL}));
        auto tBv = tensor(ptrB + loop_k + rb * strideB, dextents<int32_t, 2>(kExt, N - rb), array<int, 2>({1, strideB}));

        mm.run(tBv, tAv, cT);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store result tile to output matrix (with batch offset; z = batch*nsplit + slice, a split K stores partials)
    // a slice is not used because its byte offset is int32 and wraps at 2 GiB
    // ref: https://github.com/ggml-org/llama.cpp/pull/28748
    const int tileM = min(NRA, M - ra);
    const int tileN = min(NRB, N - rb);

    device float * dstTile = (device float *)dst + (uint64_t) tgpig.z * N * M + (uint64_t) rb * M + ra;

    auto tD = tensor(dstTile, dextents<int32_t, 2>(tileM, tileN), array<int, 2>({1, M}));
    cT.store(tD);
}

#else

template<
    typename S0, typename S0_4x4, typename S0_8x8,
    typename S1, typename S1_2x4, typename S1_8x8,
    typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &),
    typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm(
        constant ggml_metal_kargs_mul_mm & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {

    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int im = tgpig.z;
    const int r0 = tgpig.y*NR0;
    const int r1 = tgpig.x*NR1;

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;
    const short nr1 = (args.ne1 - r1 < NR1) ? (args.ne1 - r1) : NR1;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63
    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    const short il0 = (tiitg % NL0);

    short il = il0;

    const int i12 = im % FC_mul_mm_ne12;
    const int i13 = im / FC_mul_mm_ne12;

    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;
    const short    offset1 = il0/nl;

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    const short iy = 8*(tiitg % NL1);

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*(r1 + lr1)
        + args.nb10*iy);

    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];

    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            dequantize_func(x, il, temp_a);

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // load matrices from threadgroup memory and conduct outer products
        threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
        threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

        FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
            }

            simdgroup_barrier(mem_flags::mem_none);

            FOR_UNROLL (short i = 0; i < 8; i++){
                simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
            }

            lsma += 8*64;
            lsmb += 4*64;
        }
    }

    if (!FC_mul_mm_bc_out || (r0 + NR0 <= args.ne0 && r1 + NR1 <= args.ne1)) {
        // if no bounds checks on the output are needed, we can directly write to device memory
        device float * C = (device float *) dst +
            (r0 + 32*(sgitg &  1)) + \
            (uint64_t) (r1 + 16*(sgitg >> 1))*args.ne0 + (uint64_t) im*args.ne1*args.ne0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8*(i%4) + (uint64_t) 8*args.ne0*(i/4), args.ne0, 0, false);
        }
    } else {
        // block is smaller than 64x32, we should avoid writing data outside of the matrix
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            for (int j = tiitg; j < nr1; j += NR1) {
                device float  * D  = (device float  *) dst + r0 + (uint64_t) (r1 + j)*args.ne0 + (uint64_t) im*args.ne1*args.ne0;
                device float4 * D4 = (device float4 *) D;

                threadgroup float  * C  = temp_str + (j*NR0);
                threadgroup float4 * C4 = (threadgroup float4 *) C;

                int i = 0;
                for (; i < nr0/4; i++) {
                    *(D4 + i) = *(C4 + i);
                }

                i *= 4;
                for (; i < nr0; i++) {
                    *(D + i) = *(C + i);
                }
            }
        }
    }
}

#endif // GGML_METAL_HAS_TENSOR

template<short ne20> // n_expert_used
kernel void kernel_mul_mm_id_map0(
        constant ggml_metal_kargs_mul_mm_id_map0 & args,
        device  const char * src2,
        device        char * htpe,
        device        char * hids,
        threadgroup   char * shmem [[threadgroup(0)]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort   ntg[[threads_per_threadgroup]]) {
    const short ide = tpitg; // expert id

    // per expert: entry count (pass 1), replaced by the base offset of the slice (pass 2)
    threadgroup uint32_t * cnt = (threadgroup uint32_t *) (shmem);
    threadgroup uint32_t * bas = cnt + FC_mul_mm_id_map0_ne02;

    // staging of the ids of ntg tokens
    threadgroup uint16_t * sids = (threadgroup uint16_t *) (bas + FC_mul_mm_id_map0_ne02);

    threadgroup uint32_t ntiles[1];

    // pass 1: count the entries of this expert - every occurrence of this expert within the
    // ids is an entry (duplicate ids produce multiple entries for the same token)
    uint32_t n_all = 0;

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            // 0xFFFF marks a skipped slot, it never matches an expert since ne02 fits in a threadgroup
            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const int32_t id = src2_i32[i20];
                sids[tpitg*ne20 + i20] = id == -1 ? 0xFFFF : (uint16_t) id;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*ne20;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                n_all += sids_t[i20] == ide;
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // exclusive prefix sums over the experts of the slice sizes and of the tile counts: the entries of this expert
    // start at bas[ide] - every slice is padded by one entry for the uniform dummy store of pass 2 - and its tiles
    // (expert, first entry, valid rows) of kernel_mul_mm_id at its tile offset, in expert order. cnt holds the totals
    // of the simdgroups
    {
        const uint32_t NTILE = FC_mul_mm_id_map0_ntile; // NR1 of kernel_mul_mm_id, or NC of the sorted grouped kernel

        const ushort nsgs = (ntg + 31)/32;
        const ushort sg   = tpitg/32;

        const uint32_t na = n_all + 1;
        const uint32_t nt = (n_all + NTILE - 1)/NTILE;

        const uint32_t pa = simd_prefix_exclusive_sum(na);
        const uint32_t pt = simd_prefix_exclusive_sum(nt);

        if (tpitg%32 == 31 || tpitg == ntg - 1) {
            cnt[sg]        = pa + na;
            cnt[nsgs + sg] = pt + nt;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint32_t base = pa;
        uint32_t tile = pt;

        for (ushort s = 0; s < sg; ++s) {
            base += cnt[s];
            tile += cnt[nsgs + s];
        }

        bas[ide] = base;

        device uint32_t * tpe_u32 = (device uint32_t *) (htpe);

        for (uint32_t k = 0; k < n_all; k += NTILE) {
            tpe_u32[1 + 3*tile    ] = ide;
            tpe_u32[1 + 3*tile + 1] = base + k;
            tpe_u32[1 + 3*tile + 2] = n_all - k < NTILE ? n_all - k : NTILE;

            tile++;
        }

        if (tpitg == ntg - 1) {
            tpe_u32[0] = tile;
            if (args.ig_x0 > 0) {
                tpe_u32[args.ig_off + 0] = args.ig_x0;
                tpe_u32[args.ig_off + 1] = 1;
                tpe_u32[args.ig_off + 2] = tile;
            }
            if (args.ig_x1 > 0) {
                tpe_u32[args.ig_off + 3] = args.ig_x1;
                tpe_u32[args.ig_off + 4] = 1;
                tpe_u32[args.ig_off + 5] = tile;
            }
            if (args.ig_ch > 0) {
                tpe_u32[args.ig_off + 6] = args.ig_ch*tile;
                tpe_u32[args.ig_off + 7] = 1;
                tpe_u32[args.ig_off + 8] = 1;
            }
            ntiles[0] = tile;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // kernel_moe_sp_ch's counters of the live tiles, zero
    if (args.ig_ch > 0) {
        device uint32_t * ch = (device uint32_t *) htpe + args.ch_off;
        const uint32_t n = ntiles[0]*(uint32_t) args.ch_words;
        for (uint32_t i = tpitg; i < n; i += ntg) {
            ch[i] = 0;
        }
    }

    // pass 2: write the entries of this expert into its slice of the compact list
    device int32_t * ids_i32 = (device int32_t *) (hids);

    uint32_t ient = bas[ide];

    for (int i21 = 0; i21 < args.ne21; i21 += ntg) { // n_tokens
        if (i21 + tpitg < args.ne21) {
            device const int32_t * src2_i32 = (device const int32_t *) (src2 + (i21 + tpitg)*args.nb21);

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                sids[tpitg*ne20 + i20] = src2_i32[i20];
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (short t = 0; t < ntg; t++) {
            if (i21 + t >= args.ne21) {
                break;
            }

            threadgroup const uint16_t * sids_t = sids + t*ne20;

            short first = -1;
            short n_ents = 0;

            FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                const short hit = sids_t[i20] == ide;

                first = hit && first < 0 ? i20 : first;
                n_ents += hit;
            }

            // one store per token for every thread, regardless of the match - conditional
            // stores of the divergent lanes are very slow - the dummy value of the tokens
            // without a match lands on the padding slot of this slice and is never read
            ids_i32[ient] = first >= 0 ? (i21 + t)*ne20 + first : 0;

            if (n_ents > 1) {
                // duplicate ids: the remaining matches of this token
                short j = 1;

                FOR_UNROLL (short i20 = 0; i20 < ne20; i20++) {
                    if (sids_t[i20] == ide && i20 != first) {
                        ids_i32[ient + j] = (i21 + t)*ne20 + i20;
                        j += 1;
                    }
                }
            }

            ient += n_ents;
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// the f32 src1 rows of a sorted MoE gate/up pass as half rows (GGML_METAL_FUSION_MOE_SRT), run beside the sort: 4 values a
// thread, threadgroup (x: 1024 values, y: row)
kernel void kernel_mul_mm_id_in_half(
        constant ggml_metal_kargs_mul_mm_id_in_half & args,
        device const char * src,
        device       half * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int i = (tgpig.x*256 + tiitg)*4;
    if (i >= args.ne10) {
        return;
    }
    const float4 v = *((device const float4 *) (src + (uint64_t) tgpig.y*args.nb_src) + i/4);
    *((device half4 *) (dst + (uint64_t) tgpig.y*args.ne10 + i)) = half4(v);
}

// the entry map of kernel_mul_mm_id for large batches, in four passes over the whole GPU (from qvac-fabric PR #685):
// zero the per-expert counters, rank every (token, slot) entry within its expert, scan the counts into the slice
// offsets and tile descriptors, then scatter the entries into their slices. kernel_mul_mm_id_map0 runs it in one
// threadgroup, which scans all the ids (~0.5 ms a call at 2048 tokens of 8 experts)

kernel void kernel_mul_mm_id_map_zero(
        constant ggml_metal_kargs_mul_mm_id_map & args,
        device uint32_t * cnt,
        ushort tpitg[[thread_position_in_threadgroup]]) {
    cnt[tpitg] = 0;
}

kernel void kernel_mul_mm_id_map_count(
        constant ggml_metal_kargs_mul_mm_id_map & args,
        device const char  * src2,
        device atomic_uint * cnt,
        device uint32_t    * rank,
        uint tpig[[thread_position_in_grid]]) {
    if (tpig >= (uint) args.ne20*(uint) args.ne21) {
        return;
    }

    const uint i21 = tpig / args.ne20;
    const uint i20 = tpig - i21*args.ne20;

    // -1 marks a skipped slot: it is not an entry
    const int32_t id = ((device const int32_t *) (src2 + (uint64_t) i21*args.nb21))[i20];

    rank[tpig] = id < 0 ? 0xFFFFFFFFu : atomic_fetch_add_explicit(&cnt[id], 1u, memory_order_relaxed);
}

// one threadgroup, one thread per expert: the counts become the slice offsets, each slice padded by one
// entry, and every expert writes the (expert, first entry, valid rows) descriptors of its tiles
kernel void kernel_mul_mm_id_map_tiles(
        constant ggml_metal_kargs_mul_mm_id_map & args,
        device uint32_t * cnt,
        device uint32_t * tpe,
        threadgroup uint32_t * shmem [[threadgroup(0)]],
        ushort tpitg[[thread_position_in_threadgroup]],
        ushort   ntg[[threads_per_threadgroup]]) {
    const uint32_t NTILE = FC_mul_mm_id_map0_ntile; // NR1 of kernel_mul_mm_id, or NC of the sorted grouped kernel

    const uint32_t n  = cnt[tpitg];
    const uint32_t nt = (n + NTILE - 1)/NTILE;

    threadgroup uint32_t * sn = shmem;
    threadgroup uint32_t * st = shmem + ntg;

    sn[tpitg] = n + 1;
    st[tpitg] = nt;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // inclusive scans of the padded counts and of the tile counts
    for (ushort off = 1; off < ntg; off <<= 1) {
        const uint32_t dn = tpitg >= off ? sn[tpitg - off] : 0;
        const uint32_t dt = tpitg >= off ? st[tpitg - off] : 0;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        sn[tpitg] += dn;
        st[tpitg] += dt;

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint32_t base = sn[tpitg] - (n + 1);
    const uint32_t t0   = st[tpitg] - nt;

    cnt[tpitg] = base;

    for (uint32_t k = 0; k < nt; ++k) {
        tpe[1 + 3*(t0 + k)    ] = tpitg;
        tpe[1 + 3*(t0 + k) + 1] = base + k*NTILE;
        tpe[1 + 3*(t0 + k) + 2] = n - k*NTILE < NTILE ? n - k*NTILE : NTILE;
    }

    if (tpitg == ntg - 1) {
        tpe[0] = st[tpitg];
        if (args.ig_x0 > 0) {
            tpe[args.ig_off + 0] = args.ig_x0;
            tpe[args.ig_off + 1] = 1;
            tpe[args.ig_off + 2] = st[tpitg];
        }
        if (args.ig_x1 > 0) {
            tpe[args.ig_off + 3] = args.ig_x1;
            tpe[args.ig_off + 4] = 1;
            tpe[args.ig_off + 5] = st[tpitg];
        }
    }
}

kernel void kernel_mul_mm_id_map_scatter(
        constant ggml_metal_kargs_mul_mm_id_map & args,
        device const char     * src2,
        device const uint32_t * base,
        device const uint32_t * rank,
        device       int32_t  * hids,
        uint tpig[[thread_position_in_grid]]) {
    if (tpig >= (uint) args.ne20*(uint) args.ne21) {
        return;
    }

    const uint i21 = tpig / args.ne20;
    const uint i20 = tpig - i21*args.ne20;

    const int32_t id = ((device const int32_t *) (src2 + (uint64_t) i21*args.nb21))[i20];
    if (id < 0) {
        return;
    }

    hids[base[id] + rank[tpig]] = (int32_t) (i21*args.ne20 + i20);
}

// the half copy of a mat-mul's f32 src1 rows that the tensor-path kernels take as their left operand
// (kernel_mul_mm_*_f16): a threadgroup a row, a thread 4 values a step
kernel void kernel_mul_mm_cvt_f16(
        constant ggml_metal_kargs_mul_mm_cvt_f16 & args,
        device const char  * src1,
        device       half4 * dst,
        uint3   tgpig [[threadgroup_position_in_grid]],
        ushort  tiitg [[thread_index_in_threadgroup]],
        ushort3 ntg   [[threads_per_threadgroup]]) {
    const int i11 = tgpig.x;
    const int i12 = tgpig.y;
    const int i13 = tgpig.z;

    device const float4 * src = (device const float4 *) (src1 + i11*args.nb11 + i12*args.nb12 + i13*args.nb13);
    device       half4  * d   = dst + (((int64_t) i13*args.ne12 + i12)*args.ne11 + i11)*(args.ne10/4);

    for (int i = tiitg; i < args.ne10/4; i += ntg.x) {
        d[i] = (half4) src[i];
    }
}

// kernel_mul_mm_id only writes the rows that an expert owns, so the skipped rows are zeroed here
kernel void kernel_mul_mm_id_zero(
        constant ggml_metal_kargs_mul_mm_id_zero & args,
        device const char * src2,
        device       char * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int i20 = tgpig.x; // slot
    const int i21 = tgpig.y; // token

    const int32_t id = ((device const int32_t *) (src2 + i21*args.nb21))[i20];

    if (id != -1) {
        return;
    }

    device float * dst_row = (device float *) (dst + i20*args.nb1 + i21*args.nb2);

    for (int i0 = tpitg.x; i0 < args.ne0; i0 += ntg.x) {
        dst_row[i0] = 0.0f;
    }
}

typedef decltype(kernel_mul_mm_id_map0<1>) kernel_mul_mm_id_map0_t;

template [[host_name("kernel_mul_mm_id_map0_ne20_1" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<1>;
template [[host_name("kernel_mul_mm_id_map0_ne20_2" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<2>;
template [[host_name("kernel_mul_mm_id_map0_ne20_3" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<3>;
template [[host_name("kernel_mul_mm_id_map0_ne20_4" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<4>;
template [[host_name("kernel_mul_mm_id_map0_ne20_5" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<5>;
template [[host_name("kernel_mul_mm_id_map0_ne20_6" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<6>;
template [[host_name("kernel_mul_mm_id_map0_ne20_8" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<8>;
template [[host_name("kernel_mul_mm_id_map0_ne20_9" )]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<9>;
template [[host_name("kernel_mul_mm_id_map0_ne20_10")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<10>;
template [[host_name("kernel_mul_mm_id_map0_ne20_16")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<16>;
template [[host_name("kernel_mul_mm_id_map0_ne20_22")]] kernel kernel_mul_mm_id_map0_t kernel_mul_mm_id_map0<22>;

// TODO: refactor into two seperate functions to avoid ifdef branching: with and without tensor support
template<typename S0, typename S0_4x4, typename S0_8x8, typename S1, typename S1_2x4, typename S1_8x8, typename block_q, short nl, void (*dequantize_func)(device const block_q *, short, thread S0_4x4 &), typename T0, typename T0_4x4, typename T1, typename T1_2x4>
kernel void kernel_mul_mm_id(
        constant ggml_metal_kargs_mul_mm_id & args,
        device const char * src0,
        device const char * src1,
        device const char * htpe,
        device const char * hids,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    threadgroup S0 * sa = (threadgroup S0 *)(shmem);
    threadgroup S1 * sb = (threadgroup S1 *)(shmem + 4096);

#ifdef GGML_METAL_HAS_TENSOR
    threadgroup float * sc = (threadgroup float *)(shmem);
#endif

    constexpr int NR0 = 64;
    constexpr int NR1 = 32;

    constexpr int NK  = 32;
    constexpr int NL0 = NK/16;
    constexpr int NL1 = NK/8;

    const int tile = tgpig.x; // entry tile, described by the prepass
    const int r0   = tgpig.y*NR0;

    device const uint32_t * tpe_u32 = (device const uint32_t *) (htpe);
    device const int32_t  * ids_i32 = (device const int32_t  *) (hids);

    // the prepass emits one (expert, first entry, valid rows) descriptor per tile that has
    // work - the grid is sized by a static upper bound, so the tail early exits
    if (tile >= (int) tpe_u32[0]) {
        return;
    }

    const int im  = tpe_u32[1 + 3*tile];     // expert
    const int idb = tpe_u32[1 + 3*tile + 1]; // first entry of this tile in hids

    // number of entries in this tile, always <= NR1
    const short nr1 = (short) ((tpe_u32[1 + 3*tile + 2] < NR1) ? tpe_u32[1 + 3*tile + 2] : NR1);

    // if this block is of 64x32 shape or smaller
    const short nr0 = (args.ne0 - r0 < NR0) ? (args.ne0 - r0) : NR0;

    // a thread shouldn't load data outside of the matrix
    const short lr0 = ((short)tiitg/NL0) < nr0 ? ((short)tiitg/NL0) : nr0 - 1; // 0 .. 63

    const short il0 = (tiitg % NL0);

    const short i13 = 0;

    const uint64_t offset0 = im*args.nb02 + i13*args.nb03;
    const short    offset1 = il0/nl;

    const short iy = 8*(tiitg % NL1);

    // skip the upper half of the token tile when the expert did not fill it
    constexpr short NR1H = NR1/2;

#ifndef GGML_METAL_HAS_TENSOR
    S0_8x8 ma[4];
    S1_8x8 mb[2];

    simdgroup_float8x8 mc[8];
#else
    auto tA  = tensor<threadgroup S0, dextents<int32_t, 2>, tensor_inline>(sa, dextents<int32_t, 2>(NK, NR0));

    // sb is [NR1][NK] row-major
    auto tB0 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb,             dextents<int32_t, 2>(NK, NR1H));
    auto tB1 = tensor<threadgroup S1, dextents<int32_t, 2>, tensor_inline>(sb + NR1H*NK,   dextents<int32_t, 2>(NK, NR1H));

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NR1H, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<4>> mm;

#endif

    const short lr1 = ((short)tiitg/NL1) < nr1 ? ((short)tiitg/NL1) : nr1 - 1; // 0 .. 31

    short il = il0;

    const int id = ids_i32[idb + lr1];

    const short i11 = (id % args.ne20) % args.ne11;
    const int   i12 = (id / args.ne20);

    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;

    device const T1 * y = (device const T1 *)(src1
        + args.nb13*i13
        + args.nb12*i12
        + args.nb11*i11
        + args.nb10*iy);

    const bool has_hi = nr1 > NR1H;

#ifndef GGML_METAL_HAS_TENSOR
    for (short i = 0; i < 8; i++){
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    // simdgroups 2,3 own rows NR1H..NR1-1
    const bool sg_active = has_hi || sgitg < 2;
#else
    auto cT0 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB0), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(tA), decltype(tB1), float>();
#endif

    for (int loop_k = 0; loop_k < args.ne00; loop_k += NK) {
#ifndef GGML_METAL_HAS_TENSOR
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                *(sa + 64*ib + 8*ly + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : (S0) 0;
            }
        } else {
            S0_4x4 temp_a;
            if (FC_mul_mm_id_r32) {
                device const char * tile = src0 + offset0 + (uint64_t) ((r0 + lr0)/GGML_METAL_R32_ROWS)*GGML_METAL_R32_ROWS*args.nb01 +
                    (uint64_t) (loop_k/NK)*GGML_METAL_R32_TILE_Q8_0;
                dequantize_q8_0_r32(tile, (r0 + lr0)%GGML_METAL_R32_ROWS, il, temp_a);
            } else {
                dequantize_func(x, il, temp_a);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

              //const short lx = i%8;
              //const short ly = (tiitg/NL0)%8;
                const short lx = (tiitg/NL0)%8;
                const short ly = i%8;

                const short ib = 8*sx + sy;

                // NOTE: this is massively slower.. WTF?
                //sa[64*ib + 8*ly + lx] = temp_a[i/4][i%4];

                *(sa + 64*ib + 8*ly + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
              //const short lx = (tiitg/NL1)%8;
              //const short ly = i;

                const short ib = 4*sx + sy;

                *(sb + 64*ib + 8*ly + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

          //const short dx = sx;
          //const short dy = sy;

            const short ly = (tiitg/NL1)%8;

            const short ib = 4*sx + sy;

            *(threadgroup S1_2x4 *)(sb + 64*ib + 8*ly) = (S1_2x4)(*((device T1_2x4 *) y));
        }
#else
        // load data and store to threadgroup memory
        if (is_same<T0_4x4, block_q>::value && FC_mul_mm_bc_inp) {
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // no need for dequantization
            for (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = loop_k + 16*il + i < args.ne00 ? (S0) *((device T0 *) x + i) : 0;
            }
        } else {
            S0_4x4 temp_a;
            if (FC_mul_mm_id_r32) {
                device const char * tile = src0 + offset0 + (uint64_t) ((r0 + lr0)/GGML_METAL_R32_ROWS)*GGML_METAL_R32_ROWS*args.nb01 +
                    (uint64_t) (loop_k/NK)*GGML_METAL_R32_TILE_Q8_0;
                dequantize_q8_0_r32(tile, (r0 + lr0)%GGML_METAL_R32_ROWS, il, temp_a);
            } else {
                dequantize_func(x, il, temp_a);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);

            FOR_UNROLL (short i = 0; i < 16; i++) {
                const short sx = 2*il0 + i/8;
                const short sy = (tiitg/NL0)/8;

                const short lx = i%8;
                const short ly = (tiitg/NL0)%8;
                //const short lx = (tiitg/NL0)%8;
                //const short ly = i%8;

                *(sa + NK*(8*sy + ly) + 8*sx + lx) = temp_a[i/4][i%4];
            }
        }

        if (FC_mul_mm_bc_inp) {
            for (short i = 0; i < 8; ++i) {
                const short sx = (tiitg%NL1);
                const short sy = (tiitg/NL1)/8;

                const short lx = i;
                const short ly = (tiitg/NL1)%8;
                //const short lx = (tiitg/NL1)%8;
                //const short ly = i;

                *(sb + NK*(8*sy + ly) + 8*sx + lx) = loop_k + iy + i < args.ne00 ? (S1) *((device T1 *) y + i) : 0;
            }
        } else {
            const short sx = (tiitg%NL1);
            const short sy = (tiitg/NL1)/8;

            //const short lx = i;
            const short ly = (tiitg/NL1)%8;
            //const short lx = (tiitg/NL1)%8;
            //const short ly = i;

            *(threadgroup S1_2x4 *)(sb + NK*(8*sy + ly) + 8*sx) = (S1_2x4)(*((device T1_2x4 *) y));
        }
#endif

        il = (il + 2 < nl) ? il + 2 : il % 2;
        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;

        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

#ifndef GGML_METAL_HAS_TENSOR
        if (sg_active) {
            // load matrices from threadgroup memory and conduct outer products
            threadgroup const S0 * lsma = (sa + 4*64*(sgitg%2));
            threadgroup const S1 * lsmb = (sb + 2*64*(sgitg/2));

            FOR_UNROLL (short ik = 0; ik < NK/8; ik++) {
                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 4; i++) {
                    simdgroup_load(ma[i], lsma + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 2; i++) {
                    simdgroup_load(mb[i], lsmb + 64*i, 8, 0, false);
                }

                simdgroup_barrier(mem_flags::mem_none);

                FOR_UNROLL (short i = 0; i < 8; i++){
                    simdgroup_multiply_accumulate(mc[i], mb[i/4], ma[i%4], mc[i]);
                }

                lsma += 8*64;
                lsmb += 4*64;
            }
        }
#else
        auto sA  = tA.slice(0, 0);
        auto sB0 = tB0.slice(0, 0);

        mm.run(sB0, sA, cT0);

        if (has_hi) {
            auto sB1 = tB1.slice(0, 0);

            mm.run(sB1, sA, cT1);
        }
#endif
    }

    // block is smaller than 64x32, we should avoid writing data outside of the matrix
    threadgroup_barrier(mem_flags::mem_threadgroup);

#ifdef GGML_METAL_HAS_TENSOR
    auto tC0 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc,             dextents<int32_t, 2>(NR0, NR1H));
    cT0.store(tC0);

    if (has_hi) {
        auto tC1 = tensor<threadgroup float, dextents<int32_t, 2>, tensor_inline>(sc + NR1H*NR0, dextents<int32_t, 2>(NR0, NR1H));
        cT1.store(tC1);
    }
#else
    if (sg_active) {
        threadgroup float * temp_str = ((threadgroup float *) shmem) + 32*(sgitg&1) + (16*(sgitg >> 1))*NR0;

        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp_str + 8*(i%4) + 8*NR0*(i/4), NR0, 0, false);
        }
    }
#endif

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int id = ids_i32[idb + j];

        const short ide = id % args.ne20;
        const int   idt = id / args.ne20;

        device float  * D  = (device float  *) dst + r0 + (uint64_t) ide*args.ne0 + (uint64_t) idt*args.ne1*args.ne0;
        device float4 * D4 = (device float4 *) D;

        threadgroup float  * C  = (threadgroup float  *) shmem + j*NR0;
        threadgroup float4 * C4 = (threadgroup float4 *) C;

        int i = tiisg;
        for (; i < nr0/4; i += 32) {
            *(D4 + i) = *(C4 + i);
        }

        i = (4*(nr0/4)) + tiisg;
        for (; i < nr0; i += 32) {
            *(D + i) = *(C + i);
        }
    }
}

// sums the K slices of a split-K mat-mul in slice order: partials [batch][nsplit][ne] -> dst [batch][ne]
float mul_mm_splitk_sum(device const float * part, int nsplit, int64_t ne) {
    float sum = 0.0f;

    for (int s = 0; s < nsplit; ++s) {
        sum += part[s*ne];
    }

    return sum;
}

// the prompt-size mixer (ggml_metal_op_hc_mix_big): a token's row of the down projection, the sum of its nsplit K slices
// (nb_rs bytes apart) in slice order, through the SCALE (all n_li rows, the inject rows last) and silu of the first 256 rows
// as half rows for the tail
kernel void kernel_hc_mix_lo(
        constant ggml_metal_kargs_hc_pre_mm & args,
        device const char * part,
        device       char * dst_s,
        device       half * dst_lo,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]]) {
    const int it = tgpig;

    device const float * p = (device const float *) (part + (uint64_t) it*args.nb_r1);
    device       float * s = (device       float *) (dst_s + (uint64_t) it*args.nb_s1);

    for (int r = tiitg; r < args.n_li; r += ntg) {
        const float v = mul_mm_splitk_sum(p + r, args.nsplit, args.nb_rs/sizeof(float))*args.s_scale + args.s_bias;
        s[r] = v;
        if (r < 256) {
            dst_lo[(uint64_t) it*256 + r] = (half) (v/(1.0f + exp(-v)));
        }
    }
}

kernel void kernel_mul_mm_splitk_reduce(
        constant ggml_metal_kargs_mul_mm_splitk_reduce & args,
        device const float * part,
        device       float * dst,
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint3  tpitg[[thread_position_in_threadgroup]],
        uint3  ntg  [[threads_per_threadgroup]]) {
    const int64_t i = (int64_t) tgpig.x*ntg.x + tpitg.x;

    if (i >= args.ne) {
        return;
    }

    dst[(uint64_t) tgpig.y*args.ne + i] = mul_mm_splitk_sum(part + (uint64_t) tgpig.y*args.nsplit*args.ne + i, args.nsplit, args.ne);
}

//
// matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_t;

template [[host_name("kernel_mul_mm_f32_f32")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_f16_f32")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_bf16_f32")]]    kernel mul_mm_t kernel_mul_mm<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float,  float2x4>;
template [[host_name("kernel_mul_mm_bf16_bf16")]]   kernel mul_mm_t kernel_mul_mm<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, bfloat, bfloat2x4>;
// bf16 weights staged as half against half activations (the prompt-size mixer's down projection, see ggml_metal_op_hc_mix_big)
template [[host_name("kernel_mul_mm_bf16_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, half,  half2x4>;
#endif
template [[host_name("kernel_mul_mm_q1_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q2_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_pq2_0_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0,   8,     dequantize_pq2_0,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_ptq1_0_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0,   8,     dequantize_ptq1_0,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_1_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q8_0_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_nvfp4_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q2_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q3_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q4_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q5_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_q6_K_f32")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f32")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_nl_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f32")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_tq2_0_f32")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_f32_f16")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_f16_f16")]]     kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_q1_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q2_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_pq2_0_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0,   8,     dequantize_pq2_0,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_ptq1_0_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0,   8,     dequantize_ptq1_0,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_1_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q8_0_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_mxfp4_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_nvfp4_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q2_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q3_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q4_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q5_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_q6_K_f16")]]    kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq3_xxs_f16")]] kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq3_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq2_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq1_s_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq1_m_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq4_nl_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_iq4_xs_f16")]]  kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_tq2_0_f16")]]   kernel mul_mm_t kernel_mul_mm<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  half, half2x4>;

//
// indirect matrix-matrix multiplication
//

typedef decltype(kernel_mul_mm_id<half, half4x4, simdgroup_half8x8, half, half2x4, simdgroup_half8x8, float4x4, 1, dequantize_f32, float, float4x4, float, float2x4>) mul_mm_id;

template [[host_name("kernel_mul_mm_id_f32_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_f16_f32")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_bf16_f32")]]    kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, bfloat4x4,     1,     dequantize_bf16,    bfloat, bfloat4x4, float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_id_q1_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q2_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_pq2_0_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0,   8,     dequantize_pq2_0,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_ptq1_0_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0,   8,     dequantize_ptq1_0,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_1_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q8_0_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  float, float2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, block_nvfp4,   4,     dequantize_nvfp4,   float,  float4x4,  float, float2x4>;
#else
template [[host_name("kernel_mul_mm_id_mxfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_nvfp4_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4,   float,  float4x4,  float, float2x4>;
#endif
template [[host_name("kernel_mul_mm_id_q2_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q3_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q5_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_q6_K_f32")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f32")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f32")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  float, float2x4>;
template [[host_name("kernel_mul_mm_id_tq2_0_f32")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  float, float2x4>;

template [[host_name("kernel_mul_mm_id_f32_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   float4x4,      1,     dequantize_f32,     float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_f16_f16")]]     kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   half4x4,       1,     dequantize_f16,     half,   half4x4,   half, half2x4>;
template [[host_name("kernel_mul_mm_id_q1_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q1_0,    8,     dequantize_q1_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q2_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_0,    4,     dequantize_q2_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_pq2_0_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_pq2_0,   8,     dequantize_pq2_0,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_ptq1_0_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_ptq1_0,   8,     dequantize_ptq1_0,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_0,    2,     dequantize_q4_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_1,    2,     dequantize_q4_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_0,    2,     dequantize_q5_0,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_1_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_1,    2,     dequantize_q5_1,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q8_0_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q8_0,    2,     dequantize_q8_0,    float,  float4x4,  half, half2x4>;
#if defined(GGML_METAL_HAS_BF16)
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_nvfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<bfloat, bfloat4x4, simdgroup_bfloat8x8, bfloat, bfloat2x4, simdgroup_bfloat8x8, block_nvfp4,   4,     dequantize_nvfp4,   float,  float4x4,  half, half2x4>;
#else
template [[host_name("kernel_mul_mm_id_mxfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_mxfp4,   2,     dequantize_mxfp4,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_nvfp4_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_nvfp4,   4,     dequantize_nvfp4,   float,  float4x4,  half, half2x4>;
#endif
template [[host_name("kernel_mul_mm_id_q2_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q2_K,    QK_NL, dequantize_q2_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q3_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q3_K,    QK_NL, dequantize_q3_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q4_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q4_K,    QK_NL, dequantize_q4_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q5_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q5_K,    QK_NL, dequantize_q5_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_q6_K_f16")]]    kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_q6_K,    QK_NL, dequantize_q6_K,    float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xxs, QK_NL, dequantize_iq2_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_xs,  QK_NL, dequantize_iq2_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_xxs_f16")]] kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_xxs, QK_NL, dequantize_iq3_xxs, float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq3_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq3_s,   QK_NL, dequantize_iq3_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq2_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq2_s,   QK_NL, dequantize_iq2_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_s_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_s,   QK_NL, dequantize_iq1_s,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq1_m_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq1_m,   QK_NL, dequantize_iq1_m,   float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_nl_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_nl,  2,     dequantize_iq4_nl,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_iq4_xs_f16")]]  kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_iq4_xs,  QK_NL, dequantize_iq4_xs,  float,  float4x4,  half, half2x4>;
template [[host_name("kernel_mul_mm_id_tq2_0_f16")]]   kernel mul_mm_id kernel_mul_mm_id<half,   half4x4,   simdgroup_half8x8,   half,   half2x4,   simdgroup_half8x8,   block_tq2_0,   QK_NL, dequantize_tq2_0,   float,  float4x4,  half, half2x4>;

#ifdef GGML_METAL_HAS_TENSOR
// MUL_MAT_ID of a few tokens on the matrix units, grouped by expert (see mmid_grp): the threadgroup of the first pair of
// a group computes 32 rows of the expert for the up to 16 pairs of the group with 16 x 32 x 32 simdgroup matmuls whose
// inputs are both cooperative tensors, so the weights are decoded into registers and never staged.
//
// such a matmul gives lane l the src1 columns m0 and m0 + 8 and the src0 rows m0 + 8*t (t = 0..3), each at the K offsets
// kb + 16*s + 0..3 (s = 0, 1), where m0 = (l%8)/2 + 4*(l/16) and kb = 4*(l%2) + 8*((l/8)%2), and the dst rows
// kb + 16*h + 0..3 (h = 0, 1) of columns m0 and m0 + 8 (the layout is implementation defined: the device checks it at init,
// see has_tensor_mmid). a K step is one block of 32. a sum over K does not depend on which K offset holds which of its
// values, as long as both operands agree: a lane's 4-value groups go in the order 0, 2, 1, 3 (so that 4 quant bytes
// become two half2 by masks), and with C8 the lane's offsets kb + 16*s + 0..3 hold the values 2*kb + 4*s + 0..3 (8
// consecutive values, one 8-byte load of the quants), otherwise the values kb + 16*s + 0..3.
// a unit of the K loop is NS blocks whose weights load together (one quant load for the low and high nibbles). the
// simdgroups of a threadgroup split the units and sum their parts at the end

// iq4_nl: the values kb + e and 16 + kb + e are the low and high nibbles of quant byte kb + e, one read of a byte-pair table.
// load reads the bytes of a lane (the scale and quant bytes kb .. kb + 3), decode turns them into values
struct mmid_mm_iq4_nl {
    enum { block_bytes = 18 };
    enum { lut = 1 };
    enum { NS = 1 }; // blocks per unit
    enum { C8 = 0 }; // 8 consecutive values per lane

    struct raw {
        half   d;
        ushort q0;
        ushort q1;
    };

    static raw load(device const uchar * row, int ib, short kb) {
        device const uchar * blk = row + 18*ib;
        raw r;
        r.d  = *((device const half   *) (blk));
        r.q0 = *((device const ushort *) (blk + 2 + kb));
        r.q1 = *((device const ushort *) (blk + 4 + kb));
        return r;
    }

    static void decode(thread const raw & r, threadgroup const half2 * tab, short s, thread half4 & lo, thread half4 & hi) {
        const half2 v0 = r.d*tab[r.q0 & 0xFF];
        const half2 v1 = r.d*tab[r.q0 >> 8];
        const half2 v2 = r.d*tab[r.q1 & 0xFF];
        const half2 v3 = r.d*tab[r.q1 >> 8];

        lo = half4(v0.x, v2.x, v1.x, v3.x);
        hi = half4(v0.y, v2.y, v1.y, v3.y);
    }
};

// the K-quants and iq4_xs: a block is the 32 values of sub-block j of a 256-value super-block. load gives a lane the
// scales of its values and their quants, one byte each, and decode turns them into halves: the quant bytes b0..b3 of a
// 32-bit word are the halves 1024 + (b0, b2, b1, b3) once 0x6400 is in their high bits, 1024 off exactly

static inline half4 mmid_mm_bytes_1024(uint q) {
    return as_type<half4>(uint2((q & 0x00FF00FF) | 0x64006400, ((q >> 8) & 0x00FF00FF) | 0x64006400));
}

// byte k of the 12 scale bytes of a K-quant super-block whose first 16 bytes (d, dmin, scales) are h
static inline uint mmid_mm_hb(uint4 h, short k) {
    return ((k < 4 ? h.y : k < 8 ? h.z : h.w) >> 8*(k%4)) & 0xFF;
}

static inline uint2 mmid_mm_scale_min_h(uint4 h, short j) {
    return j < 4 ? uint2(mmid_mm_hb(h, j) & 63, mmid_mm_hb(h, j + 4) & 63)
                 : uint2((mmid_mm_hb(h, j + 4) & 0xF) | ((mmid_mm_hb(h, j - 4) >> 6) << 4),
                         (mmid_mm_hb(h, j + 4) >> 4)  | ((mmid_mm_hb(h, j)     >> 6) << 4));
}

// q4_K: x = d*sc*q - dmin*m, sub-block j's 6-bit sc and m packed in scales[12]; its values are the nibbles j%2 of bytes
// 32*(j/2) .. 32*(j/2) + 31 of qs. the 16-byte header (d, dmin, scales) is one load
struct mmid_mm_q4_K {
    enum { lut = 0 };
    enum { NS = 2 };
    enum { C8 = 1 };

    // unit iu: sub-blocks 2*(iu%4) and 2*(iu%4) + 1 of super-block iu/4, the low and high nibbles of the 32 quant bytes
    // 32*(iu%4) ..; a lane's values 2*kb .. 2*kb + 7 of each are the bytes 2*kb .. 2*kb + 7
    struct raw {
        half2 dl;
        half2 ml;
        uint2 q;
    };

    static raw load(device const uchar * row, int iu, short kb) {
        device const uchar * blk = row + 144*(iu/4);
        const short jp = iu%4;
        const uint4 h = *((device const uint4 *) blk);
        const uint2 s0 = mmid_mm_scale_min_h(h, 2*jp);
        const uint2 s1 = mmid_mm_scale_min_h(h, 2*jp + 1);
        const float2 dd = (float2) as_type<half2>(h.x);
        raw r;
        r.dl = half2(dd.x*s0.x, dd.x*s1.x);
        r.ml = half2(dd.y*s0.y, dd.y*s1.y);
        r.q  = *((device const uint2 *) (blk + 16 + 32*jp + 2*kb));
        return r;
    }

    static void decode(thread const raw & r, threadgroup const half2 * tab, short s, thread half4 & lo, thread half4 & hi) {
        const uint a = (r.q.x >> 4*s) & 0x0F0F0F0F;
        const uint b = (r.q.y >> 4*s) & 0x0F0F0F0F;
        lo = fma(mmid_mm_bytes_1024(a) - 1024.0h, half4(r.dl[s]), half4(-r.ml[s]));
        hi = fma(mmid_mm_bytes_1024(b) - 1024.0h, half4(r.dl[s]), half4(-r.ml[s]));
    }
};

// q5_K: as q4_K with a fifth bit, bit j of qh[32] byte i for value i of sub-block j
struct mmid_mm_q5_K {
    enum { lut = 0 };
    enum { NS = 2 };
    enum { C8 = 1 };

    struct raw {
        half2 dl;
        half2 ml;
        uint2 q;
        uint2 qh;
    };

    static raw load(device const uchar * row, int iu, short kb) {
        device const uchar * blk = row + 176*(iu/4);
        const short jp = iu%4;
        const uint4 h = *((device const uint4 *) blk);
        const uint2 s0 = mmid_mm_scale_min_h(h, 2*jp);
        const uint2 s1 = mmid_mm_scale_min_h(h, 2*jp + 1);
        const float2 dd = (float2) as_type<half2>(h.x);
        raw r;
        r.dl = half2(dd.x*s0.x, dd.x*s1.x);
        r.ml = half2(dd.y*s0.y, dd.y*s1.y);
        r.q  = *((device const uint2 *) (blk + 48 + 32*jp + 2*kb));
        r.qh = *((device const uint2 *) (blk + 16 + 2*kb)) >> 2*jp;
        return r;
    }

    static void decode(thread const raw & r, threadgroup const half2 * tab, short s, thread half4 & lo, thread half4 & hi) {
        const uint a = ((r.q.x >> 4*s) & 0x0F0F0F0F) | (((r.qh.x >> s) & 0x01010101) << 4);
        const uint b = ((r.q.y >> 4*s) & 0x0F0F0F0F) | (((r.qh.y >> s) & 0x01010101) << 4);
        lo = fma(mmid_mm_bytes_1024(a) - 1024.0h, half4(r.dl[s]), half4(-r.ml[s]));
        hi = fma(mmid_mm_bytes_1024(b) - 1024.0h, half4(r.dl[s]), half4(-r.ml[s]));
    }
};

// q6_K: x = d*sc*(q - 32), 16 int8 scales of 16 values; sub-block j = 4*n + i (n the 128-value half) takes ql bytes
// 64*n + 32*(i%2) + l (nibble i/2), qh bytes 32*n + l (bits 2*i), and scales 8*n + 2*i (l < 16) and 8*n + 2*i + 1. A
// block is 210 bytes, so the loads are 2-byte ones
struct mmid_mm_q6_K {
    enum { lut = 0 };
    enum { NS = 1 };
    enum { C8 = 0 };

    struct raw {
        half dlo;
        half dhi;
        uint qlo;
        uint qhi;
    };

    static uint ld2x2(device const uchar * p) {
        return (uint) *((device const ushort *) p) | ((uint) *((device const ushort *) (p + 2)) << 16);
    }

    static raw load(device const uchar * row, int ib, short kb) {
        device const uchar * blk = row + 210*(ib/8);
        const short j = ib%8;
        const short n = j/4;
        const short i = j%4;
        device const uchar * ql = blk + 64*n + 32*(i%2);
        device const uchar * qh = blk + 128 + 32*n;
        device const char  * sc = (device const char *) (blk + 192 + 8*n + 2*i);
        const float d = (float) *((device const half *) (blk + 208));
        const short sl = 4*(i/2);
        const short sh = 2*i;
        raw r;
        r.dlo = (half) (d*sc[0]);
        r.dhi = (half) (d*sc[1]);
        r.qlo = ((ld2x2(ql + kb)      >> sl) & 0x0F0F0F0F) | (((ld2x2(qh + kb)      >> sh) & 0x03030303) << 4);
        r.qhi = ((ld2x2(ql + 16 + kb) >> sl) & 0x0F0F0F0F) | (((ld2x2(qh + 16 + kb) >> sh) & 0x03030303) << 4);
        return r;
    }

    static void decode(thread const raw & r, threadgroup const half2 * tab, short s, thread half4 & lo, thread half4 & hi) {
        lo = (mmid_mm_bytes_1024(r.qlo) - 1056.0h)*r.dlo;
        hi = (mmid_mm_bytes_1024(r.qhi) - 1056.0h)*r.dhi;
    }
};

// q8_0: x = d*q, the 32 int8 after the half d of a 34-byte block, so the loads are 2-byte ones. a lane's 8 consecutive
// values 2*kb .. 2*kb + 7 are quant bytes 2*kb .., which with their sign bits flipped are the halves 1024 + 128 + q
struct mmid_mm_q8_0 {
    enum { lut = 0 };
    enum { NS = 1 };
    enum { C8 = 1 };

    struct raw {
        half  d;
        uint2 q;
    };

    static raw load(device const uchar * row, int ib, short kb) {
        device const uchar * blk = row + 34*ib;
        raw r;
        r.d = *((device const half *) blk);
        r.q = uint2(mmid_mm_q6_K::ld2x2(blk + 2 + 2*kb), mmid_mm_q6_K::ld2x2(blk + 6 + 2*kb)) ^ 0x80808080;
        return r;
    }

    static void decode(thread const raw & r, threadgroup const half2 * tab, short s, thread half4 & lo, thread half4 & hi) {
        lo = (mmid_mm_bytes_1024(r.q.x) - 1152.0h)*r.d;
        hi = (mmid_mm_bytes_1024(r.q.y) - 1152.0h)*r.d;
    }
};

// the weights of a lane from a repacked tile (GGML_METAL_R32_TILE_Q8_0): its 32 quant bytes (8 for each of its rows
// m0 + 8*t, the values 2*kb .. 2*kb + 7) and the 4 scales, with three loads. The primary template is never called: the
// kernels without tiles read the file layout
template<typename Q, bool R32>
struct mmid_mm_r32 {
    static void load_u(device const char * tile0, int iu, ushort l, short m0, thread typename Q::raw * w) {}
};

template<>
struct mmid_mm_r32<mmid_mm_q8_0, true> {
    // unit iu of the row tile at tile0
    static void load_u(device const char * tile0, int iu, ushort l, short m0, thread mmid_mm_q8_0::raw * w) {
        load(tile0 + (uint64_t) iu*GGML_METAL_R32_TILE_Q8_0, l, m0, w);
    }

    static void load(device const char * tile, ushort l, short m0, thread mmid_mm_q8_0::raw * w) {
        const uint4 a = *((device const uint4 *) (tile + 32*l));
        const uint4 b = *((device const uint4 *) (tile + 32*l + 16));
        const half4 d = *((device const half4 *) (tile + 32*32 + 8*m0));
        w[0].d = d[0]; w[0].q = uint2(a.x, a.y) ^ 0x80808080;
        w[1].d = d[1]; w[1].q = uint2(a.z, a.w) ^ 0x80808080;
        w[2].d = d[2]; w[2].q = uint2(b.x, b.y) ^ 0x80808080;
        w[3].d = d[3]; w[3].q = uint2(b.z, b.w) ^ 0x80808080;
    }
};

// the weights of a lane from q4_K/q5_K tiles (GGML_METAL_R32_TILE_Q4_K/_Q5_K): unit iu (64 values) of super-block iu/4,
// its 32 quant bytes (8 for each of its rows m0 + 8*t) with two loads, q5_K's high bits with two more, and the heads of
// its 4 rows (shared by the 4 lanes of a row)
template<>
struct mmid_mm_r32<mmid_mm_q4_K, true> {
    static void load_u(device const char * tile0, int iu, ushort l, short m0, thread mmid_mm_q4_K::raw * w) {
        device const char * tile = tile0 + (uint64_t) (iu/4)*GGML_METAL_R32_TILE_Q4_K;
        const short jp = iu%4;
        const uint4 a = *((device const uint4 *) (tile + 1024*jp + 32*l));
        const uint4 b = *((device const uint4 *) (tile + 1024*jp + 32*l + 16));
        const uint2 q[4] = { a.xy, a.zw, b.xy, b.zw };
        FOR_UNROLL (short t = 0; t < 4; ++t) {
            const uint4 h = *((device const uint4 *) (tile + 4096 + 16*(m0 + 8*t)));
            const uint2 s0 = mmid_mm_scale_min_h(h, 2*jp);
            const uint2 s1 = mmid_mm_scale_min_h(h, 2*jp + 1);
            const float2 dd = (float2) as_type<half2>(h.x);
            w[t].dl = half2(dd.x*s0.x, dd.x*s1.x);
            w[t].ml = half2(dd.y*s0.y, dd.y*s1.y);
            w[t].q  = q[t];
        }
    }
};

template<>
struct mmid_mm_r32<mmid_mm_q5_K, true> {
    static void load_u(device const char * tile0, int iu, ushort l, short m0, thread mmid_mm_q5_K::raw * w) {
        device const char * tile = tile0 + (uint64_t) (iu/4)*GGML_METAL_R32_TILE_Q5_K;
        const short jp = iu%4;
        const uint4 a = *((device const uint4 *) (tile + 1024*jp + 32*l));
        const uint4 b = *((device const uint4 *) (tile + 1024*jp + 32*l + 16));
        const uint4 c = *((device const uint4 *) (tile + GGML_METAL_R32_KQ_QH + 32*l));
        const uint4 e = *((device const uint4 *) (tile + GGML_METAL_R32_KQ_QH + 32*l + 16));
        const uint2 q[4]  = { a.xy, a.zw, b.xy, b.zw };
        const uint2 qh[4] = { c.xy, c.zw, e.xy, e.zw };
        FOR_UNROLL (short t = 0; t < 4; ++t) {
            const uint4 h = *((device const uint4 *) (tile + 5120 + 16*(m0 + 8*t)));
            const uint2 s0 = mmid_mm_scale_min_h(h, 2*jp);
            const uint2 s1 = mmid_mm_scale_min_h(h, 2*jp + 1);
            const float2 dd = (float2) as_type<half2>(h.x);
            w[t].dl = half2(dd.x*s0.x, dd.x*s1.x);
            w[t].ml = half2(dd.y*s0.y, dd.y*s1.y);
            w[t].q  = q[t];
            w[t].qh = qh[t] >> 2*jp;
        }
    }
};

// iq4_xs: the iq4_nl values with the scale d*(ls - 32) of sub-block j (6 bits in scales_l and scales_h); value i and
// 16 + i of sub-block j are the low and high nibbles of qs byte 16*j + i
struct mmid_mm_iq4_xs {
    enum { lut = 1 };
    enum { NS = 1 };
    enum { C8 = 0 };

    using raw = mmid_mm_iq4_nl::raw;

    static raw load(device const uchar * row, int ib, short kb) {
        device const uchar * blk = row + 136*(ib/8);
        const short j = ib%8;
        const ushort sh = *((device const ushort *) (blk + 2));
        const int ls = ((blk[4 + j/2] >> 4*(j%2)) & 0xF) | (((sh >> 2*j) & 3) << 4);
        device const uchar * qs = blk + 8 + 16*j + kb;
        raw r;
        r.d  = (half) ((float) *((device const half *) (blk))*(ls - 32));
        r.q0 = *((device const ushort *) (qs));
        r.q1 = *((device const ushort *) (qs + 2));
        return r;
    }

    static void decode(thread const raw & r, threadgroup const half2 * tab, short s, thread half4 & lo, thread half4 & hi) {
        mmid_mm_iq4_nl::decode(r, tab, s, lo, hi);
    }
};

// the weights of a lane from q6_K tiles (GGML_METAL_R32_TILE_Q6_K): sub-block j = 4*n + i of super-block ib/8, the ql
// bytes of group 2*n + i%2 (nibble i/2) and the qh bytes of half n (bits 2*i) of its 4 rows, two loads each
template<>
struct mmid_mm_r32<mmid_mm_q6_K, true> {
    static void load_u(device const char * tile0, int ib, ushort l, short m0, thread mmid_mm_q6_K::raw * w) {
        device const char * tile = tile0 + (uint64_t) (ib/8)*GGML_METAL_R32_TILE_Q6_K;
        const short j = ib%8;
        const short n = j/4;
        const short i = j%4;
        const short sl = 4*(i/2);
        const short sh = 2*i;
        const uint4 a = *((device const uint4 *) (tile + 1024*(2*n + i%2) + 32*l));
        const uint4 b = *((device const uint4 *) (tile + 1024*(2*n + i%2) + 32*l + 16));
        const uint4 c = *((device const uint4 *) (tile + 4096 + 1024*n + 32*l));
        const uint4 e = *((device const uint4 *) (tile + 4096 + 1024*n + 32*l + 16));
        const uint2 ql[4] = { a.xy, a.zw, b.xy, b.zw };
        const uint2 qh[4] = { c.xy, c.zw, e.xy, e.zw };
        FOR_UNROLL (short t = 0; t < 4; ++t) {
            const short r = m0 + 8*t;
            device const char * sc = (device const char *) (tile + 6144 + 16*r + 8*n + 2*i);
            const float d = (float) *((device const half *) (tile + 6656 + 2*r));
            w[t].dlo = (half) (d*sc[0]);
            w[t].dhi = (half) (d*sc[1]);
            w[t].qlo = ((ql[t].x >> sl) & 0x0F0F0F0F) | (((qh[t].x >> sh) & 0x03030303) << 4);
            w[t].qhi = ((ql[t].y >> sl) & 0x0F0F0F0F) | (((qh[t].y >> sh) & 0x03030303) << 4);
        }
    }
};

// the weights of a lane from iq4_xs tiles (GGML_METAL_R32_TILE_IQ4_XS): sub-block ib%8 of super-block ib/8, its 4 quant
// bytes of each of its 4 rows with one load, and the rows' heads
template<>
struct mmid_mm_r32<mmid_mm_iq4_xs, true> {
    static void load_u(device const char * tile0, int ib, ushort l, short m0, thread mmid_mm_iq4_xs::raw * w) {
        device const char * tile = tile0 + (uint64_t) (ib/8)*GGML_METAL_R32_TILE_IQ4_XS;
        const short j = ib%8;
        const uint4 a = *((device const uint4 *) (tile + 512*j + 16*l));
        const uint q[4] = { a.x, a.y, a.z, a.w };
        FOR_UNROLL (short t = 0; t < 4; ++t) {
            const uint2 h = *((device const uint2 *) (tile + 4096 + 8*(m0 + 8*t)));
            const uint sh = h.x >> 16;
            const int ls = ((h.y >> 4*j) & 0xF) | (((sh >> 2*j) & 3) << 4);
            w[t].d  = (half) ((float) as_type<half2>(h.x).x*(ls - 32));
            w[t].q0 = (ushort) (q[t] & 0xFFFF);
            w[t].q1 = (ushort) (q[t] >> 16);
        }
    }
};

// R row tiles of 32 a threadgroup (grid x = the row tiles / R): simdgroup s takes row tile s % R and K part s / R of
// nsg/R, so the row tiles of a threadgroup share their pairs' activation loads
constant short FC_mul_mm_id_grp_r_v [[function_constant(FC_MUL_MM_ID_GRP + 1)]];
constant short FC_mul_mm_id_grp_r = is_function_constant_defined(FC_mul_mm_id_grp_r_v) ? FC_mul_mm_id_grp_r_v : 1;
// bit 1: the next block's activations loaded before the current block's are used (sorted, one block a unit)
constant short FC_mul_mm_id_grp_pf_v [[function_constant(FC_MUL_MM_ID_GRP + 2)]];
constant short FC_mul_mm_id_grp_pf = is_function_constant_defined(FC_mul_mm_id_grp_pf_v) ? FC_mul_mm_id_grp_pf_v : 0;
// half rows (GGML_METAL_FUSION_MOE_SRT): bit 0 the GLU pass writes its output as half, at the start of each f32 row; bit 1
// the pass reads its src1 rows as half (the gate/up pass: a half copy of its input, the down pass: the GLU output)
constant short FC_mul_mm_id_grp_h_v [[function_constant(FC_MUL_MM_ID_GRP + 3)]];
constant short FC_mul_mm_id_grp_h = is_function_constant_defined(FC_mul_mm_id_grp_h_v) ? FC_mul_mm_id_grp_h_v : 0;

// GLU: gate (src0) and up (src0b) experts of the same layout, dst = silu(gate)*up (GGML_METAL_FUSION_MUL_MV_GLU of a
// sorted MUL_MAT_ID pair): a threadgroup runs the same rows of both for its pairs, the src1 operand shared
template<typename Q, bool SORTED, bool R32 = false, bool GLU = false>
kernel void kernel_mul_mm_id_grp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        device const char * htpe,
        device const char * hids,
        device const char * src0b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    constexpr short NC  = 16; // pairs per group, the src1 columns of a matmul
    constexpr short NR0 = 32; // src0 rows per threadgroup
    constexpr short NK  = 32; // K per matmul, one block

    // SORTED: threadgroup z takes tile z of the kernel_mul_mm_id_map0 list (expert, first entry, up to NC entries); the
    // others scan the ids for the group of pair z
    mmid_grp g;
    uint ent0 = 0;
    device const int32_t * ents = (device const int32_t *) hids;
    if (SORTED) {
        device const uint32_t * tpe = (device const uint32_t *) htpe;
        if (tgpig.z >= tpe[0]) {
            return;
        }
        g.ex    = (int) tpe[1 + 3*tgpig.z];
        ent0    = tpe[1 + 3*tgpig.z + 1];
        g.nc    = (int) tpe[1 + 3*tgpig.z + 2];
        g.first = true;
    } else {
        g = mmid_grp_init<NC>(src2, args.nbi1, args.nei0, args.nei1, tgpig.z, tiisg);
    }

    const short R  = FC_mul_mm_id_grp_r;
    const short KS = nsg/R;      // K parts of a row tile
    const short rt = sgitg % R;  // the row tile of the simdgroup
    const short ks = sgitg / R;  // its K part

    const int r0 = (tgpig.x*R + rt)*NR0;

    if (!g.first) {
        // a pair with id -1 writes zeros to its rows
        if (g.ex < 0 && sgitg == 0) {
            device float * d = (device float *) dst + ((uint64_t) (tgpig.z/args.nei0)*args.ne1 + tgpig.z%args.nei0)*args.ne0;
            for (int r = r0 + tiisg; r < min(r0 + NR0, args.ne01); r += 32) {
                d[r] = 0.0f;
            }
        }
        return;
    }

    threadgroup half2 * tab = (threadgroup half2 *) shmem;
    if (Q::lut) {
        for (short i = tiitg; i < 256; i += 32*nsg) {
            tab[i] = half2((half) kvalues_iq4nl_f[i & 0xF], (half) kvalues_iq4nl_f[i >> 4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NC, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    auto cL = mm.get_left_input_cooperative_tensor<half, half, float>();
    auto cR = mm.get_right_input_cooperative_tensor<half, half, float>();
    auto cT = mm.get_destination_cooperative_tensor<decltype(cL), decltype(cR), float>();

    // GLU: the up rows
    auto cR2 = mm.get_right_input_cooperative_tensor<half, half, float>();
    auto cT2 = mm.get_destination_cooperative_tensor<decltype(cL), decltype(cR2), float>();

    FOR_UNROLL (int16_t i = 0; i < cT.get_capacity(); ++i) {
        cT[i] = 0.0f;
        if (GLU) {
            cT2[i] = 0.0f;
        }
    }

    const short m0 = (tiisg%8)/2 + 4*(tiisg/16);
    const short kb = 4*(tiisg%2) + 8*((tiisg/8)%2);

    // src1 columns m0 and m0 + 8 of the group, zeros past it
    bool bv[2];
    device const float4 * y[2];
    device const half4  * yh[2];
    FOR_UNROLL (short c = 0; c < 2; ++c) {
        bv[c] = m0 + 8*c < g.nc;
        const int p = SORTED ? ents[ent0 + min(m0 + 8*c, g.nc - 1)] : mmid_grp_pair(g, m0 + 8*c);
        device const char * row = src1 + (uint64_t) ((p%args.nei0)%args.ne11)*args.nb11 + (uint64_t) (p/args.nei0)*args.nb12;
        y[c]  = (device const float4 *) row + (Q::C8 ? 2*kb : kb)/4;
        yh[c] = (device const half4  *) row + (Q::C8 ? 2*kb : kb)/4;
    }

    // src1 values as half: from half rows (FC_mul_mm_id_grp_h & 2) or f32
    const bool hin = (FC_mul_mm_id_grp_h & 2) != 0;

    // src0 rows m0 + 8*t, clamped; R32: the tiles of rows r0 .. r0 + 31 (ne01 is a multiple of 32)
    device const uchar * x[4];
    device const uchar * x2[4];
    FOR_UNROLL (short t = 0; t < 4; ++t) {
        const int row = min(r0 + m0 + 8*t, args.ne01 - 1);
        x[t] = (device const uchar *) (src0 + (uint64_t) g.ex*args.nb02 + (uint64_t) row*args.nb01);
        if (GLU) {
            x2[t] = (device const uchar *) (src0b + (uint64_t) g.ex*args.nb02 + (uint64_t) row*args.nb01);
        }
    }
    device const char * tile0  = src0 + (uint64_t) g.ex*args.nb02 + (uint64_t) r0*args.nb01;
    device const char * tile0b = GLU ? src0b + (uint64_t) g.ex*args.nb02 + (uint64_t) r0*args.nb01 : tile0;

    typedef mmid_mm_r32<Q, R32> T;

    const int n_blk = args.ne00/(NK*Q::NS);

    // the weight bytes of the next unit of the simdgroup are loaded while the current unit is decoded and multiplied
    typename Q::raw w[4];
    typename Q::raw w2[4];
    if (ks < n_blk) {
        if (R32) {
            T::load_u(tile0, ks, tiisg, m0, w);
            if (GLU) {
                T::load_u(tile0b, ks, tiisg, m0, w2);
            }
        } else {
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                w[t] = Q::load(x[t], ks, kb);
                if (GLU) {
                    w2[t] = Q::load(x2[t], ks, kb);
                }
            }
        }
    }

    // PF bit 1 (NS = 1): the activations of the next block loaded before this block's are used (the weights of the block
    // after next too were slower)
    const bool pfa = Q::NS == 1 && (FC_mul_mm_id_grp_pf & 2);
    half4 ya[2][2];
    if (pfa && ks < n_blk) {
        FOR_UNROLL (short s2 = 0; s2 < 2; ++s2) {
            FOR_UNROLL (short c = 0; c < 2; ++c) {
                const int ix = (NK*ks)/4 + (Q::C8 ? s2 : 4*s2);
                ya[s2][c] = bv[c] ? (hin ? yh[c][ix] : half4(y[c][ix])) : half4(0.0h);
            }
        }
    }

    for (int ib = ks; ib < n_blk; ib += KS) {
        typename Q::raw wc[4];
        typename Q::raw wc2[4];
        FOR_UNROLL (short t = 0; t < 4; ++t) {
            wc[t] = w[t];
            if (GLU) {
                wc2[t] = w2[t];
            }
        }

        half4 yc[2][2];
        if (pfa) {
            FOR_UNROLL (short s2 = 0; s2 < 2; ++s2) {
                FOR_UNROLL (short c = 0; c < 2; ++c) {
                    yc[s2][c] = ya[s2][c];
                }
            }
            if (ib + KS < n_blk) {
                FOR_UNROLL (short s2 = 0; s2 < 2; ++s2) {
                    FOR_UNROLL (short c = 0; c < 2; ++c) {
                        const int ix = (NK*(ib + KS))/4 + (Q::C8 ? s2 : 4*s2);
                        ya[s2][c] = bv[c] ? (hin ? yh[c][ix] : half4(y[c][ix])) : half4(0.0h);
                    }
                }
            }
        }

        if (ib + KS < n_blk) {
            const int ibn = ib + KS;
            if (R32) {
                T::load_u(tile0, ibn, tiisg, m0, w);
                if (GLU) {
                    T::load_u(tile0b, ibn, tiisg, m0, w2);
                }
            } else {
                FOR_UNROLL (short t = 0; t < 4; ++t) {
                    w[t] = Q::load(x[t], ib + KS, kb);
                    if (GLU) {
                        w2[t] = Q::load(x2[t], ib + KS, kb);
                    }
                }
            }
        }

        FOR_UNROLL (short u = 0; u < Q::NS; ++u) {
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                half4 lo;
                half4 hi;
                Q::decode(wc[t], tab, u, lo, hi);

                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    cR[     4*t + e] = lo[e];
                    cR[16 + 4*t + e] = hi[e];
                }

                if (GLU) {
                    Q::decode(wc2[t], tab, u, lo, hi);

                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        cR2[     4*t + e] = lo[e];
                        cR2[16 + 4*t + e] = hi[e];
                    }
                }
            }

            FOR_UNROLL (short s = 0; s < 2; ++s) {
                FOR_UNROLL (short c = 0; c < 2; ++c) {
                    const int ixv = (NK*(Q::NS*ib + u))/4 + (Q::C8 ? s : 4*s);
                    const half4 v = pfa ? yc[s][c].xzyw : bv[c] ? (hin ? yh[c][ixv].xzyw : (half4) y[c][ixv].xzyw) : half4(0.0h);
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        cL[8*s + 4*c + e] = v[e];
                    }
                }
            }

            mm.run(cL, cR, cT);
            if (GLU) {
                mm.run(cL, cR2, cT2);
            }
        }
    }

    // simdgroup 0 sums the parts of K; the other parts reuse the table's threadgroup memory
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float * red  = (threadgroup float *) shmem;
    threadgroup float * red2 = red + (nsg - 1)*NC*NR0; // GLU: the up parts

    // the parts of K parts 1.. of each row tile: slot (ks - 1)*R + rt
    if (ks > 0) {
        FOR_UNROLL (short h = 0; h < 2; ++h) {
            FOR_UNROLL (short c = 0; c < 2; ++c) {
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    red[(((ks - 1)*R + rt)*NC + m0 + 8*c)*NR0 + kb + 16*h + e] = cT[8*h + 4*c + e];
                    if (GLU) {
                        red2[(((ks - 1)*R + rt)*NC + m0 + 8*c)*NR0 + kb + 16*h + e] = cT2[8*h + 4*c + e];
                    }
                }
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ks > 0) {
        return;
    }

    FOR_UNROLL (short c = 0; c < 2; ++c) {
        const short j = m0 + 8*c;
        if (j >= g.nc) {
            continue;
        }

        const int p = SORTED ? ents[ent0 + j] : mmid_grp_pair(g, j);
        device float * dj = (device float *) dst + ((uint64_t) (p/args.nei0)*args.ne1 + p%args.nei0)*args.ne0 + r0;
        // half output (FC_mul_mm_id_grp_h & 1): the row's values as half from the start of its f32 row
        device half  * dh = (device half *) ((device float *) dst + ((uint64_t) (p/args.nei0)*args.ne1 + p%args.nei0)*args.ne0) + r0;

        FOR_UNROLL (short h = 0; h < 2; ++h) {
            float4 v;
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                float sum = cT[8*h + 4*c + e];
                for (short q = 1; q < KS; ++q) {
                    sum += red[(((q - 1)*R + rt)*NC + j)*NR0 + kb + 16*h + e];
                }
                if (GLU) {
                    float up = cT2[8*h + 4*c + e];
                    for (short q = 1; q < KS; ++q) {
                        up += red2[(((q - 1)*R + rt)*NC + j)*NR0 + kb + 16*h + e];
                    }
                    sum = sum/(1.0f + exp(-sum))*up;
                }
                v[e] = sum;
            }

            const short r = kb + 16*h;
            if (GLU && (FC_mul_mm_id_grp_h & 1)) {
                if (r0 + r + 3 < args.ne01) {
                    *((device half4 *) (dh + r)) = half4(v);
                } else {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        if (r0 + r + e < args.ne01) {
                            dh[r + e] = (half) v[e];
                        }
                    }
                }
            } else if (r0 + r + 3 < args.ne01) {
                *((device float4 *) (dj + r)) = v;
            } else {
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    if (r0 + r + e < args.ne01) {
                        dj[r + e] = v[e];
                    }
                }
            }
        }
    }
}


// MUL_MAT_ID of a few tokens over expert tiles on the SIMD units (the sorted pass's tile list, kernel_mul_mm_id_map0): a
// threadgroup per 32 rows and tile reads the expert's weights once and dots them with each of the tile's tokens (up to 8
// at a time; a tile of more runs its K loop again). At 2-15 tokens an expert has 1-3 tokens and the matrix units' 16
// columns are mostly empty, while the per-pair mat-vec reads a shared expert once per pair. Same arguments, grid and
// threadgroup memory as kernel_mul_mm_id_grp with R = 1: simdgroup s takes blocks s, s + nsg, ..
// one pass of kernel_mul_mm_id_vsrt over MC entries (ncc of them live, the rest repeat the last), cc .. cc + ncc - 1
template<typename Q, bool GLU, short MC>
static inline void vsrt_pass(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src1,
        device       char * dst,
        device const int32_t * ents,
        uint ent0, short cc, short ncc,
        device const char * tile0,
        device const char * tile0b,
        threadgroup half2 * tab,
        threadgroup float * red,
        threadgroup float * red2,
        int r0, short m0, short kb, short ks, short KS, bool hin, ushort tiisg) {
    constexpr short NC  = 16;
    constexpr short NR0 = 32;
    constexpr short NK  = 32;

    typedef mmid_mm_r32<Q, true> T;

    const int n_blk = args.ne00/(NK*Q::NS);


        // the byte offsets of the entries' src1 rows (past the tile's entries: its last)
        uint yo[MC];
        FOR_UNROLL (short c = 0; c < MC; ++c) {
            const int p = ents[ent0 + cc + min(c, (short) (ncc - 1))];
            yo[c] = (uint) (((p%args.nei0)%args.ne11)*args.nb11 + (uint64_t) (p/args.nei0)*args.nb12);
        }
        const short yk = Q::C8 ? 2*kb : kb;

        float sum[MC][4];
        float sum2[MC][4];
        FOR_UNROLL (short c = 0; c < MC; ++c) {
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                sum[c][t]  = 0.0f;
                sum2[c][t] = 0.0f;
            }
        }

        typename Q::raw w[4];
        typename Q::raw w2[4];
        if (ks < n_blk) {
            T::load_u(tile0, ks, tiisg, m0, w);
            if (GLU) {
                T::load_u(tile0b, ks, tiisg, m0, w2);
            }
        }

        for (int ib = ks; ib < n_blk; ib += KS) {
            typename Q::raw wc[4];
            typename Q::raw wc2[4];
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                wc[t] = w[t];
                if (GLU) {
                    wc2[t] = w2[t];
                }
            }
            if (ib + KS < n_blk) {
                T::load_u(tile0, ib + KS, tiisg, m0, w);
                if (GLU) {
                    T::load_u(tile0b, ib + KS, tiisg, m0, w2);
                }
            }

            FOR_UNROLL (short u = 0; u < Q::NS; ++u) {
                const int ix = (NK*(Q::NS*ib + u))/4;

                float4 ylo[MC];
                float4 yhi[MC];
                FOR_UNROLL (short c = 0; c < MC; ++c) {
                    const int iv = 4*ix + yk;
                    const int ih = iv + (Q::C8 ? 4 : 16);
                    if (hin) {
                        device const half * yr = (device const half *) (src1 + yo[c]);
                        ylo[c] = float4((*((device const half4 *) (yr + iv))).xzyw);
                        yhi[c] = float4((*((device const half4 *) (yr + ih))).xzyw);
                    } else {
                        device const float * yr = (device const float *) (src1 + yo[c]);
                        ylo[c] = (*((device const float4 *) (yr + iv))).xzyw;
                        yhi[c] = (*((device const float4 *) (yr + ih))).xzyw;
                    }
                }

                FOR_UNROLL (short t = 0; t < 4; ++t) {
                    half4 lo;
                    half4 hi;
                    Q::decode(wc[t], tab, u, lo, hi);
                    FOR_UNROLL (short c = 0; c < MC; ++c) {
                        sum[c][t] += dot(float4(lo), ylo[c]) + dot(float4(hi), yhi[c]);
                    }
                    if (GLU) {
                        Q::decode(wc2[t], tab, u, lo, hi);
                        FOR_UNROLL (short c = 0; c < MC; ++c) {
                            sum2[c][t] += dot(float4(lo), ylo[c]) + dot(float4(hi), yhi[c]);
                        }
                    }
                }
            }
        }

        // the 4 lanes of a row (bits 0 and 3 of the lane: kb)
        FOR_UNROLL (short c = 0; c < MC; ++c) {
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                sum[c][t] += simd_shuffle_xor(sum[c][t], 1);
                sum[c][t] += simd_shuffle_xor(sum[c][t], 8);
                if (GLU) {
                    sum2[c][t] += simd_shuffle_xor(sum2[c][t], 1);
                    sum2[c][t] += simd_shuffle_xor(sum2[c][t], 8);
                }
            }
        }

        // simdgroups 1.. park their parts (the table is no longer read past this barrier)
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (ks > 0 && kb == 0) {
            FOR_UNROLL (short c = 0; c < MC; ++c) {
                FOR_UNROLL (short t = 0; t < 4; ++t) {
                    red[((ks - 1)*NC + c)*NR0 + m0 + 8*t] = sum[c][t];
                    if (GLU) {
                        red2[((ks - 1)*NC + c)*NR0 + m0 + 8*t] = sum2[c][t];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ks == 0 && kb == 0) {
            FOR_UNROLL (short c = 0; c < MC; ++c) {
                if (c >= ncc) {
                    continue;
                }
                const int p = ents[ent0 + cc + c];
                device float * dj = (device float *) dst + ((uint64_t) (p/args.nei0)*args.ne1 + p%args.nei0)*args.ne0 + r0;
                device half  * dh = (device half *) ((device float *) dst + ((uint64_t) (p/args.nei0)*args.ne1 + p%args.nei0)*args.ne0) + r0;
                FOR_UNROLL (short t = 0; t < 4; ++t) {
                    const short r = m0 + 8*t;
                    float v = sum[c][t];
                    for (short q = 1; q < KS; ++q) {
                        v += red[((q - 1)*NC + c)*NR0 + r];
                    }
                    if (GLU) {
                        // src0 = the gate experts, src0b = the up experts (as kernel_mul_mm_id_grp)
                        float up = sum2[c][t];
                        for (short q = 1; q < KS; ++q) {
                            up += red2[((q - 1)*NC + c)*NR0 + r];
                        }
                        v = v/(1.0f + exp(-v))*up;
                    }
                    if (r0 + r < args.ne01) {
                        if (GLU && (FC_mul_mm_id_grp_h & 1)) {
                            dh[r] = (half) v;
                        } else {
                            dj[r] = v;
                        }
                    }
                }
            }
        }
        // the parts of the next entries reuse the threadgroup memory
        threadgroup_barrier(mem_flags::mem_threadgroup);
}

template<typename Q, bool GLU, short MC, bool M1>
kernel void kernel_mul_mm_id_vsrt(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        device const char * htpe,
        device const char * hids,
        device const char * src0b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    constexpr short NC  = 16; // entries per tile
    constexpr short NR0 = 32;
    constexpr short NK  = 32;

    device const uint32_t * tpe  = (device const uint32_t *) htpe;
    device const int32_t  * ents = (device const int32_t  *) hids;
    if (tgpig.z >= tpe[0]) {
        return;
    }
    const int  ex   = (int) tpe[1 + 3*tgpig.z];
    const uint ent0 = tpe[1 + 3*tgpig.z + 1];
    const int  nc   = (int) tpe[1 + 3*tgpig.z + 2];

    const short KS = nsg;
    const short ks = sgitg;

    const int r0 = tgpig.x*NR0;

    threadgroup half2 * tab = (threadgroup half2 *) shmem;
    if (Q::lut) {
        for (short i = tiitg; i < 256; i += 32*nsg) {
            tab[i] = half2((half) kvalues_iq4nl_f[i & 0xF], (half) kvalues_iq4nl_f[i >> 4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short m0 = (tiisg%8)/2 + 4*(tiisg/16);
    const short kb = 4*(tiisg%2) + 8*((tiisg/8)%2);

    const bool hin = (FC_mul_mm_id_grp_h & 2) != 0;

    device const char * tile0  = src0 + (uint64_t) ex*args.nb02 + (uint64_t) r0*args.nb01;
    device const char * tile0b = GLU ? src0b + (uint64_t) ex*args.nb02 + (uint64_t) r0*args.nb01 : tile0;

    // the parts after the iq4_nl table (a tile of more than one pass reads the table again)
    threadgroup float * red  = (threadgroup float *) (shmem + (Q::lut ? 256*sizeof(half2) : 0));
    threadgroup float * red2 = red + (nsg - 1)*NC*NR0;

    // MC entries a pass (M1: a last odd entry takes a pass of one); the compiler sizes the registers for the widest pass
    // of the kernel, so wider passes for the tiles of many entries cost every tile occupancy
    for (short cc = 0; cc < nc; ) {
        const short rem = nc - cc;
        if (M1 && rem == 1) {
            vsrt_pass<Q, GLU, 1>(args, src1, dst, ents, ent0, cc, 1, tile0, tile0b, tab, red, red2, r0, m0, kb, ks, KS, hin, tiisg);
            cc += 1;
        } else {
            const short n = min(rem, MC);
            vsrt_pass<Q, GLU, MC>(args, src1, dst, ents, ent0, cc, n, tile0, tile0b, tab, red, red2, r0, m0, kb, ks, KS, hin, tiisg);
            cc += n;
        }
    }
}

typedef decltype(kernel_mul_mm_id_vsrt<mmid_mm_q4_K, false, 2, false>) mul_mm_id_vsrt_t;

template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_mc2")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q4_K, false, 2, false>;
template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_mc3")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q4_K, false, 3, false>;
template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_mc21")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q4_K, false, 2, true>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_mc2")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q5_K, false, 2, false>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_mc3")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q5_K, false, 3, false>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_mc21")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q5_K, false, 2, true>;
template [[host_name("kernel_mul_mm_id_vsrt_q6_K_r32_f32_mc2")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q6_K, false, 2, false>;
template [[host_name("kernel_mul_mm_id_vsrt_q6_K_r32_f32_mc3")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q6_K, false, 3, false>;
template [[host_name("kernel_mul_mm_id_vsrt_q6_K_r32_f32_mc21")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q6_K, false, 2, true>;
template [[host_name("kernel_mul_mm_id_vsrt_iq4_xs_r32_f32_mc2")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_iq4_xs, false, 2, false>;
template [[host_name("kernel_mul_mm_id_vsrt_iq4_xs_r32_f32_mc3")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_iq4_xs, false, 3, false>;
template [[host_name("kernel_mul_mm_id_vsrt_iq4_xs_r32_f32_mc21")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_iq4_xs, false, 2, true>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_mc2")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q4_K, true, 2, false>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_mc3")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q4_K, true, 3, false>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_mc21")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q4_K, true, 2, true>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_mc2")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q5_K, true, 2, false>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_mc3")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q5_K, true, 3, false>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_mc21")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q5_K, true, 2, true>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q6_K_r32_f32_mc2")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q6_K, true, 2, false>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q6_K_r32_f32_mc3")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q6_K, true, 3, false>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q6_K_r32_f32_mc21")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_q6_K, true, 2, true>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_iq4_xs_r32_f32_mc2")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_iq4_xs, true, 2, false>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_iq4_xs_r32_f32_mc3")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_iq4_xs, true, 3, false>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_iq4_xs_r32_f32_mc21")]] kernel mul_mm_id_vsrt_t kernel_mul_mm_id_vsrt<mmid_mm_iq4_xs, true, 2, true>;

// bytes 0..3 of w as half4 in the order 0, 2, 1, 3 (the 0x6400 exponent trick)
static inline half4 vcol_bytes_h(uint w) {
    return as_type<half4>(uint2((w & 0x00FF00FFu) | 0x64006400u, ((w >> 8) & 0x00FF00FFu) | 0x64006400u)) - half4(1024.0h);
}

// byte b (0..11) of the scale words y, z, w of a q4_K/q5_K head, without a thread array (a runtime index into one puts it
// in stack memory)
static inline uint vcol_sb(uint3 w, short b) {
    const uint v = b < 4 ? w.x : b < 8 ? w.y : w.z;
    return (v >> (8*(b%4))) & 0xFFu;
}

// q4_K/q5_K scale and min of sub-block j (get_scale_min_k4)
static inline void vcol_scale_min(uint3 w, short j, thread float & s, thread float & m) {
    if (j < 4) {
        s = vcol_sb(w, j) & 63;
        m = vcol_sb(w, j + 4) & 63;
    } else {
        s = (vcol_sb(w, j + 4) & 0xF) | ((vcol_sb(w, j - 4) >> 6) << 4);
        m = (vcol_sb(w, j + 4) >>  4) | ((vcol_sb(w, j    ) >> 6) << 4);
    }
}

// MUL_MAT_ID of a few tokens over q4_K/q5_K expert tiles, one row a lane (the column tile of Splash's MoE): lane r of a
// simdgroup takes row r of the tile and reads its 64 values of each unit (4 x 8 bytes, the 32 lanes together the unit's
// 1024 bytes once), decodes them to half weights once and dots them with each of the tile's tokens: no reduction across
// lanes, one dot per weight and token. Simdgroups: GLU: (gate, up) x K parts, else K parts; the parts are summed in
// threadgroup memory. Same arguments and grid as kernel_mul_mm_id_vsrt
template<bool Q5, bool GLU, short NC>
kernel void kernel_mul_mm_id_vcol(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        device const char * htpe,
        device const char * hids,
        device const char * src0b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    constexpr int   TB = Q5 ? GGML_METAL_R32_TILE_Q5_K : GGML_METAL_R32_TILE_Q4_K;
    constexpr int   HD = Q5 ? 5120 : 4096;

    device const uint32_t * tpe  = (device const uint32_t *) htpe;
    device const int32_t  * ents = (device const int32_t  *) hids;
    if (tgpig.z >= tpe[0]) {
        return;
    }
    const int  ex   = (int) tpe[1 + 3*tgpig.z];
    const uint ent0 = tpe[1 + 3*tgpig.z + 1];
    const int  nc   = (int) tpe[1 + 3*tgpig.z + 2];

    const short NR   = GLU ? 2 : 1;      // roles
    const short P    = nsg/NR;           // K parts
    const short role = sgitg % NR;       // GLU: 0 gate (src0), 1 up (src0b)
    const short part = sgitg / NR;

    const int r0 = tgpig.x*32;
    const short r = tiisg;

    device const char * tile0 = (role == 0 ? src0 : src0b) + (uint64_t) ex*args.nb02 + (uint64_t) r0*args.nb01;

    // the 4 octets of row r in a unit area (lanes (m0, kb = 4*o) of the matrix-unit layout)
    ushort oo[4];
    FOR_UNROLL (short o = 0; o < 4; ++o) {
        const short m0 = r%8;
        const short kb = 4*o;
        oo[o] = 32*(16*(m0/4) + 8*(kb/8) + 2*(m0%4) + (kb/4)%2) + 8*(r/8);
    }

    const bool hin = (FC_mul_mm_id_grp_h & 2) != 0;

    for (short cc = 0; cc < nc; cc += NC) {
    const short ncc = min((short) (nc - cc), NC);
    uint yo[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        const int p = ents[ent0 + cc + min(c, (short) (ncc - 1))];
        yo[c] = (uint) (((p%args.nei0)%args.ne11)*args.nb11 + (uint64_t) (p/args.nei0)*args.nb12);
    }

    float sum[NC];
    FOR_UNROLL (short c = 0; c < NC; ++c) {
        sum[c] = 0.0f;
    }

    const int nu = args.ne00/64;
    const int u0 = (nu*part)/P;
    const int u1 = (nu*(part + 1))/P;

    for (int u = u0; u < u1; ++u) {
        device const char * tile = tile0 + (uint64_t) (u/4)*TB;
        const short uu = u%4;

        const uint4 hv = *((device const uint4 *) (tile + HD + 16*r));
        const half2 dm = as_type<half2>(hv.x);
        const uint3 sc = hv.yzw;
        float s0, m0f, s1, m1f;
        vcol_scale_min(sc, 2*uu,     s0, m0f);
        vcol_scale_min(sc, 2*uu + 1, s1, m1f);
        const half a0 = (half) ((float) dm.x*s0), b0 = (half) ((float) dm.y*m0f);
        const half a1 = (half) ((float) dm.x*s1), b1 = (half) ((float) dm.y*m1f);

        uint q[8];
        uint qh[8];
        FOR_UNROLL (short o = 0; o < 4; ++o) {
            const uint2 v = *((device const uint2 *) (tile + 1024*uu + oo[o]));
            q[2*o] = v.x; q[2*o + 1] = v.y;
            if (Q5) {
                const uint2 h = *((device const uint2 *) (tile + GGML_METAL_R32_KQ_QH + oo[o]));
                qh[2*o] = h.x; qh[2*o + 1] = h.y;
            }
        }

        const int xb = 64*u;
        FOR_UNROLL (short wi = 0; wi < 8; ++wi) {
            uint lo = q[wi] & 0x0F0F0F0Fu;
            uint hi = (q[wi] >> 4) & 0x0F0F0F0Fu;
            if (Q5) {
                lo |= ((qh[wi] >> (2*uu))     & 0x01010101u) << 4;
                hi |= ((qh[wi] >> (2*uu + 1)) & 0x01010101u) << 4;
            }
            const float4 wl = float4(a0*vcol_bytes_h(lo) - b0);
            const float4 wh = float4(a1*vcol_bytes_h(hi) - b1);
            FOR_UNROLL (short c = 0; c < NC; ++c) {
                if (c >= ncc) {
                    break;
                }
                float4 xl, xh;
                if (hin) {
                    device const half * yr = (device const half *) (src1 + yo[c]) + xb + 4*wi;
                    xl = float4((*((device const half4 *) (yr))).xzyw);
                    xh = float4((*((device const half4 *) (yr + 32))).xzyw);
                } else {
                    device const float * yr = (device const float *) (src1 + yo[c]) + xb + 4*wi;
                    xl = (*((device const float4 *) (yr))).xzyw;
                    xh = (*((device const float4 *) (yr + 32))).xzyw;
                }
                sum[c] += dot(wl, xl) + dot(wh, xh);
            }
        }
    }

    threadgroup float * red = (threadgroup float *) shmem; // [nsg][NC][32]
    if (nsg > 1) {
        FOR_UNROLL (short c = 0; c < NC; ++c) {
            if (c >= ncc) {
                break;
            }
            red[(sgitg*NC + c)*32 + r] = sum[c];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (nsg == 1 || sgitg == 0) for (short c = 0; c < ncc; ++c) {
        float g = 0.0f;
        float up = 0.0f;
        if (nsg > 1) {
            for (short p = 0; p < P; ++p) {
                g += red[((p*NR + 0)*NC + c)*32 + r];
                if (GLU) {
                    up += red[((p*NR + 1)*NC + c)*32 + r];
                }
            }
        } else {
            g = sum[c];
        }
        const float v = GLU ? g/(1.0f + exp(-g))*up : g;
        const int p = ents[ent0 + cc + c];
        device float * dj = (device float *) dst + ((uint64_t) (p/args.nei0)*args.ne1 + p%args.nei0)*args.ne0 + r0;
        if (r0 + r < args.ne01) {
            if (GLU && (FC_mul_mm_id_grp_h & 1)) {
                ((device half *) ((device float *) dst + ((uint64_t) (p/args.nei0)*args.ne1 + p%args.nei0)*args.ne0))[r0 + r] = (half) v;
            } else {
                dj[r] = v;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

typedef decltype(kernel_mul_mm_id_vcol<false, false, 4>) mul_mm_id_vcol_t;

template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_col2")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<false, false, 2>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_col2")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<true, false, 2>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_col2")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<false, true, 2>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_col2")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<true, true, 2>;
template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_col4")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<false, false, 4>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_col4")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<true, false, 4>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_col4")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<false, true, 4>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_col4")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<true, true, 4>;
template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_col8")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<false, false, 8>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_col8")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<true, false, 8>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_col8")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<false, true, 8>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_col8")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<true, true, 8>;
template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_col16")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<false, false, 16>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_col16")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<true, false, 16>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_col16")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<false, true, 16>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_col16")]] kernel mul_mm_id_vcol_t kernel_mul_mm_id_vcol<true, true, 16>;

// the 6-bit scale and min of sub-block j of a k-quant head h (d, dmin, then the 12 scale bytes), as mul_mv.metal's
static inline uint2 vmv_scale_min_h(uint4 h, short j) {
    const uint s0 = h.y, s1 = h.z, s2 = h.w;
    if (j < 4) {
        return uint2((s0 >> 8*j) & 63, (s1 >> 8*j) & 63);
    }
    const short i = j - 4;
    return uint2(((s2 >> 8*i) & 0xF) | (((s0 >> 8*i) >> 6 & 3) << 4), ((s2 >> 8*i) >> 4 & 0xF) | (((s1 >> 8*i) >> 6 & 3) << 4));
}

// one pass of kernel_mul_mm_id_vmv over the MC entries cc .. cc + MC - 1 of a tile
template<bool Q5, bool GLU, short MC>
static inline void vmv_pass(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src1,
        device       char * dst,
        device const int32_t * ents,
        uint ent0, short cc,
        device const char * tile0g,
        device const char * tile0u,
        threadgroup float * part,
        int r0, short m0, short kb, ushort tiisg, ushort sgitg, ushort nsg, bool hin) {
    constexpr short NP   = GLU ? 2 : 1;
    constexpr int   TB   = Q5 ? GGML_METAL_R32_TILE_Q5_K : GGML_METAL_R32_TILE_Q4_K;
    constexpr int   HEAD = Q5 ? 5120 : 4096;

    device const char * tile0[NP];
    tile0[0] = tile0g;
    if (GLU) {
        tile0[1] = tile0u;
    }

    uint yo[MC];
    FOR_UNROLL (short c = 0; c < MC; ++c) {
        const int p = ents[ent0 + cc + c];
        yo[c] = (uint) (((p%args.nei0)%args.ne11)*args.nb11 + (uint64_t) (p/args.nei0)*args.nb12);
    }

    const int nu = args.ne00/64;
    const int u0 = (nu*sgitg)/nsg;
    const int u1 = (nu*(sgitg + 1))/nsg;

    float sum[MC][NP][4];
    FOR_UNROLL (short c = 0; c < MC; ++c) {
        FOR_UNROLL (short p = 0; p < NP; ++p) {
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                sum[c][p][t] = 0.0f;
            }
        }
    }

    uint4 qa[NP], qb[NP], ha[NP], hb[NP];
    if (u0 < u1) {
        FOR_UNROLL (short p = 0; p < NP; ++p) {
            device const char * tile = tile0[p] + (uint64_t) (u0/4)*TB;
            qa[p] = *((device const uint4 *) (tile + 1024*(u0%4) + 32*tiisg));
            qb[p] = *((device const uint4 *) (tile + 1024*(u0%4) + 32*tiisg + 16));
            if (Q5) {
                ha[p] = *((device const uint4 *) (tile + GGML_METAL_R32_KQ_QH + 32*tiisg));
                hb[p] = *((device const uint4 *) (tile + GGML_METAL_R32_KQ_QH + 32*tiisg + 16));
            }
        }
    }

    uint4 hd[NP][4];
    int sb_cur = -1;

    for (int iu = u0; iu < u1; ++iu) {
        uint4 ca[NP], cb[NP], cha[NP], chb[NP];
        FOR_UNROLL (short p = 0; p < NP; ++p) {
            ca[p] = qa[p];
            cb[p] = qb[p];
            if (Q5) {
                cha[p] = ha[p];
                chb[p] = hb[p];
            }
        }

        const int iun = iu + 1;
        if (iun < u1) {
            FOR_UNROLL (short p = 0; p < NP; ++p) {
                device const char * tile = tile0[p] + (uint64_t) (iun/4)*TB;
                qa[p] = *((device const uint4 *) (tile + 1024*(iun%4) + 32*tiisg));
                qb[p] = *((device const uint4 *) (tile + 1024*(iun%4) + 32*tiisg + 16));
                if (Q5 && iun/4 != iu/4) {
                    ha[p] = *((device const uint4 *) (tile + GGML_METAL_R32_KQ_QH + 32*tiisg));
                    hb[p] = *((device const uint4 *) (tile + GGML_METAL_R32_KQ_QH + 32*tiisg + 16));
                }
            }
        }

        if (iu/4 != sb_cur) {
            sb_cur = iu/4;
            FOR_UNROLL (short p = 0; p < NP; ++p) {
                device const char * tile = tile0[p] + (uint64_t) sb_cur*TB;
                FOR_UNROLL (short t = 0; t < 4; ++t) {
                    hd[p][t] = *((device const uint4 *) (tile + HEAD + 16*(m0 + 8*t)));
                }
            }
        }

        const short jp = iu%4;

        // the tokens' values 2*kb .. 2*kb + 7 of sub-blocks 2*jp (lo) and 2*jp + 1 (hi), as half in the bytes' order
        half4 hl0[MC], hl1[MC], hh0[MC], hh1[MC];
        float syl[MC], syh[MC];
        FOR_UNROLL (short c = 0; c < MC; ++c) {
            float4 yl0, yl1, yh0, yh1;
            if (hin) {
                device const half * yu = (device const half *) (src1 + yo[c]) + iu*64 + 2*kb;
                yl0 = float4(*((device const half4 *) (yu)));
                yl1 = float4(*((device const half4 *) (yu + 4)));
                yh0 = float4(*((device const half4 *) (yu + 32)));
                yh1 = float4(*((device const half4 *) (yu + 36)));
            } else {
                device const float * yu = (device const float *) (src1 + yo[c]) + iu*64 + 2*kb;
                yl0 = *((device const float4 *) (yu));
                yl1 = *((device const float4 *) (yu + 4));
                yh0 = *((device const float4 *) (yu + 32));
                yh1 = *((device const float4 *) (yu + 36));
            }
            syl[c] = dot(yl0 + yl1, float4(1.0f));
            syh[c] = dot(yh0 + yh1, float4(1.0f));
            hl0[c] = half4(yl0.xzyw); hl1[c] = half4(yl1.xzyw); hh0[c] = half4(yh0.xzyw); hh1[c] = half4(yh1.xzyw);
        }

        FOR_UNROLL (short p = 0; p < NP; ++p) {
            const uint q[8] = { ca[p].x, ca[p].y, ca[p].z, ca[p].w, cb[p].x, cb[p].y, cb[p].z, cb[p].w };
            uint qh[8];
            if (Q5) {
                const uint h[8] = { cha[p].x, cha[p].y, cha[p].z, cha[p].w, chb[p].x, chb[p].y, chb[p].z, chb[p].w };
                FOR_UNROLL (short i = 0; i < 8; ++i) {
                    qh[i] = h[i] >> 2*jp;
                }
            }
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                const uint2 s0 = vmv_scale_min_h(hd[p][t], 2*jp);
                const uint2 s1 = vmv_scale_min_h(hd[p][t], 2*jp + 1);
                const float2 dd = (float2) as_type<half2>(hd[p][t].x);

                uint a0 = q[2*t + 0] & 0x0F0F0F0F, a1 = q[2*t + 1] & 0x0F0F0F0F;
                uint b0 = (q[2*t + 0] >> 4) & 0x0F0F0F0F, b1 = (q[2*t + 1] >> 4) & 0x0F0F0F0F;
                if (Q5) {
                    a0 |= ( qh[2*t + 0]       & 0x01010101) << 4;
                    a1 |= ( qh[2*t + 1]       & 0x01010101) << 4;
                    b0 |= ((qh[2*t + 0] >> 1) & 0x01010101) << 4;
                    b1 |= ((qh[2*t + 1] >> 1) & 0x01010101) << 4;
                }
                // decoded once, used by every token of the pass
                const half4 wa0 = vcol_bytes_h(a0), wa1 = vcol_bytes_h(a1), wb0 = vcol_bytes_h(b0), wb1 = vcol_bytes_h(b1);
                const float sl = dd.x*(float) s0.x, sh = dd.x*(float) s1.x;
                const float ml = dd.y*(float) s0.y, mh = dd.y*(float) s1.y;
                FOR_UNROLL (short c = 0; c < MC; ++c) {
                    const float dl = (float) dot(wa0, hl0[c]) + (float) dot(wa1, hl1[c]);
                    const float dh = (float) dot(wb0, hh0[c]) + (float) dot(wb1, hh1[c]);
                    sum[c][p][t] += sl*dl + sh*dh - (ml*syl[c] + mh*syh[c]);
                }
            }
        }
    }

    FOR_UNROLL (short c = 0; c < MC; ++c) {
        FOR_UNROLL (short p = 0; p < NP; ++p) {
            FOR_UNROLL (short t = 0; t < 4; ++t) {
                sum[c][p][t] += simd_shuffle_xor(sum[c][p][t], 1);
                sum[c][p][t] += simd_shuffle_xor(sum[c][p][t], 8);
            }
        }
    }
    if (kb == 0) {
        FOR_UNROLL (short c = 0; c < MC; ++c) {
            FOR_UNROLL (short p = 0; p < NP; ++p) {
                FOR_UNROLL (short t = 0; t < 4; ++t) {
                    part[((c*NP + p)*nsg + sgitg)*32 + m0 + 8*t] = sum[c][p][t];
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // simdgroup s writes rows s*nr .. of every entry
    const short nr = 32/nsg;
    if (tiisg < nr) {
        const short r = sgitg*nr + tiisg;
        FOR_UNROLL (short c = 0; c < MC; ++c) {
            float v[NP];
            FOR_UNROLL (short p = 0; p < NP; ++p) {
                v[p] = 0.0f;
                for (short s = 0; s < nsg; ++s) {
                    v[p] += part[((c*NP + p)*nsg + s)*32 + r];
                }
            }
            const float o = GLU ? v[0]/(1.0f + exp(-v[0]))*v[1] : v[0];
            const int pe = ents[ent0 + cc + c];
            device float * drow = (device float *) dst + ((uint64_t) (pe/args.nei0)*args.ne1 + pe%args.nei0)*args.ne0;
            if (r0 + r < args.ne01) {
                if (GLU && (FC_mul_mm_id_grp_h & 1)) {
                    ((device half *) drow)[r0 + r] = (half) o;
                } else {
                    drow[r0 + r] = o;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
}

// MUL_MAT_ID of a few tokens over q4_K/q5_K expert tiles: the mat-vec's lanes and arithmetic
// (kernel_mul_mv_kq_r32_f32_impl: 4 rows x 8 quant bytes a lane, scales a sub-block, mins through the activation sums)
// with the tokens of a tile as an inner loop, so the weight loads and their decode serve all of them. A threadgroup per
// 32 rows and tile of the sorted list; passes of 2 entries, a last odd entry a pass of 1 (no padded dots). GLU: gate and
// up in the same lanes (src0 gate, src0b up). Same arguments and grid as kernel_mul_mm_id_vsrt
template<bool Q5, bool GLU, short MX>
kernel void kernel_mul_mm_id_vmv(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device const char * src2,
        device const char * htpe,
        device const char * hids,
        device const char * src0b,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    device const uint32_t * tpe  = (device const uint32_t *) htpe;
    device const int32_t  * ents = (device const int32_t  *) hids;
    if (tgpig.z >= tpe[0]) {
        return;
    }
    const int  ex   = (int) tpe[1 + 3*tgpig.z];
    const uint ent0 = tpe[1 + 3*tgpig.z + 1];
    const int  nc   = (int) tpe[1 + 3*tgpig.z + 2];

    const int r0 = tgpig.x*32;
    const short m0 = (tiisg%8)/2 + 4*(tiisg/16);
    const short kb = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const bool hin = (FC_mul_mm_id_grp_h & 2) != 0;

    device const char * tg = src0 + (uint64_t) ex*args.nb02 + (uint64_t) r0*args.nb01;
    device const char * tu = GLU ? src0b + (uint64_t) ex*args.nb02 + (uint64_t) r0*args.nb01 : tg;

    threadgroup float * part = (threadgroup float *) shmem;

    for (short cc = 0; cc < nc; ) {
        if (MX >= 8 && nc - cc >= 8) {
            vmv_pass<Q5, GLU, 8>(args, src1, dst, ents, ent0, cc, tg, tu, part, r0, m0, kb, tiisg, sgitg, nsg, hin);
            cc += 8;
        } else if (MX >= 4 && nc - cc >= 4) {
            vmv_pass<Q5, GLU, 4>(args, src1, dst, ents, ent0, cc, tg, tu, part, r0, m0, kb, tiisg, sgitg, nsg, hin);
            cc += 4;
        } else if (nc - cc >= 2) {
            vmv_pass<Q5, GLU, 2>(args, src1, dst, ents, ent0, cc, tg, tu, part, r0, m0, kb, tiisg, sgitg, nsg, hin);
            cc += 2;
        } else {
            vmv_pass<Q5, GLU, 1>(args, src1, dst, ents, ent0, cc, tg, tu, part, r0, m0, kb, tiisg, sgitg, nsg, hin);
            cc += 1;
        }
    }
}

typedef decltype(kernel_mul_mm_id_vmv<false, false, 2>) mul_mm_id_vmv_t;

template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_mv")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<false, false, 2>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_mv")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<true, false, 2>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_mv")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<false, true, 2>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_mv")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<true, true, 2>;
template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_mv4")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<false, false, 4>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_mv4")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<true, false, 4>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_mv4")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<false, true, 4>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_mv4")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<true, true, 4>;
template [[host_name("kernel_mul_mm_id_vsrt_q4_K_r32_f32_mv8")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<false, false, 8>;
template [[host_name("kernel_mul_mm_id_vsrt_q5_K_r32_f32_mv8")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<true, false, 8>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q4_K_r32_f32_mv8")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<false, true, 8>;
template [[host_name("kernel_mul_mm_id_vsrt_glu_q5_K_r32_f32_mv8")]] kernel mul_mm_id_vmv_t kernel_mul_mm_id_vmv<true, true, 8>;

// dense few-row mat-mul on the matrix units (ggml_metal_op_mul_mat_mpp): a threadgroup computes 32 src0 rows for 16*NCT src1 rows
// (tokens), its simdgroups splitting K; each K step's weights are decoded once in registers for all NCT token tiles, laid
// out as kernel_mul_mm_id_grp's tiles. The parts of K meet in threadgroup memory one token tile at a time
template<typename Q, short NCT>
kernel void kernel_mul_mm_mpp(
        constant ggml_metal_kargs_mul_mv_ext & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]],
        ushort nsg  [[simdgroups_per_threadgroup]]) {
    constexpr short NC  = 16; // tokens per tile, the src1 columns of a matmul
    constexpr short NR0 = 32; // src0 rows per threadgroup
    constexpr short NK  = 32; // K per matmul, one block

    const int r0 = tgpig.x*NR0;
    const int c0 = tgpig.y*(NC*NCT);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(NC, NR0, NK, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    auto cR  = mm.get_right_input_cooperative_tensor<half, half, float>();
    auto cL0 = mm.get_left_input_cooperative_tensor<half, half, float>();
    auto cL1 = mm.get_left_input_cooperative_tensor<half, half, float>();
    auto cL2 = mm.get_left_input_cooperative_tensor<half, half, float>();
    auto cL3 = mm.get_left_input_cooperative_tensor<half, half, float>();
    auto cT0 = mm.get_destination_cooperative_tensor<decltype(cL0), decltype(cR), float>();
    auto cT1 = mm.get_destination_cooperative_tensor<decltype(cL0), decltype(cR), float>();
    auto cT2 = mm.get_destination_cooperative_tensor<decltype(cL0), decltype(cR), float>();
    auto cT3 = mm.get_destination_cooperative_tensor<decltype(cL0), decltype(cR), float>();

    FOR_UNROLL (int16_t i = 0; i < cT0.get_capacity(); ++i) {
        cT0[i] = 0.0f;
        if (NCT > 1) { cT1[i] = 0.0f; }
        if (NCT > 2) { cT2[i] = 0.0f; cT3[i] = 0.0f; }
    }

    const short m0 = (tiisg%8)/2 + 4*(tiisg/16);
    const short kb = 4*(tiisg%2) + 8*((tiisg/8)%2);

    // src1 rows m0 and m0 + 8 of each token tile, zeros past the last token
    bool bv[4][2];
    device const float4 * y[4][2];
    FOR_UNROLL (short t = 0; t < NCT; ++t) {
        FOR_UNROLL (short c = 0; c < 2; ++c) {
            const int tok = c0 + NC*t + m0 + 8*c;
            bv[t][c] = tok < args.ne11;
            y[t][c] = (device const float4 *) (src1 + (uint64_t) min(tok, args.ne11 - 1)*args.nb11) + (Q::C8 ? 2*kb : kb)/4;
        }
    }

    device const uchar * x[4];
    FOR_UNROLL (short r = 0; r < 4; ++r) {
        const int row = min(r0 + m0 + 8*r, args.ne01 - 1);
        x[r] = (device const uchar *) (src0 + (uint64_t) row*args.nb01);
    }

    const int n_blk = args.ne00/(NK*Q::NS);

    typename Q::raw w[4];
    if (sgitg < n_blk) {
        FOR_UNROLL (short r = 0; r < 4; ++r) {
            w[r] = Q::load(x[r], sgitg, kb);
        }
    }

    for (int ib = sgitg; ib < n_blk; ib += nsg) {
        typename Q::raw wc[4];
        FOR_UNROLL (short r = 0; r < 4; ++r) {
            wc[r] = w[r];
        }
        if (ib + nsg < n_blk) {
            FOR_UNROLL (short r = 0; r < 4; ++r) {
                w[r] = Q::load(x[r], ib + nsg, kb);
            }
        }

        FOR_UNROLL (short u = 0; u < Q::NS; ++u) {
            FOR_UNROLL (short r = 0; r < 4; ++r) {
                half4 lo;
                half4 hi;
                Q::decode(wc[r], (threadgroup const half2 *) shmem, u, lo, hi);
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    cR[     4*r + e] = lo[e];
                    cR[16 + 4*r + e] = hi[e];
                }
            }

            FOR_UNROLL (short t = 0; t < NCT; ++t) {
                FOR_UNROLL (short s = 0; s < 2; ++s) {
                    FOR_UNROLL (short c = 0; c < 2; ++c) {
                        const half4 v = bv[t][c] ? (half4) y[t][c][(NK*(Q::NS*ib + u))/4 + (Q::C8 ? s : 4*s)].xzyw : half4(0.0h);
                        FOR_UNROLL (short e = 0; e < 4; ++e) {
                            if (t == 0) { cL0[8*s + 4*c + e] = v[e]; }
                            if (t == 1) { cL1[8*s + 4*c + e] = v[e]; }
                            if (t == 2) { cL2[8*s + 4*c + e] = v[e]; }
                            if (t == 3) { cL3[8*s + 4*c + e] = v[e]; }
                        }
                    }
                }
            }

            mm.run(cL0, cR, cT0);
            if (NCT > 1) { mm.run(cL1, cR, cT1); }
            if (NCT > 2) { mm.run(cL2, cR, cT2); mm.run(cL3, cR, cT3); }
        }
    }

    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short t = 0; t < NCT; ++t) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg > 0) {
            FOR_UNROLL (short h = 0; h < 2; ++h) {
                FOR_UNROLL (short c = 0; c < 2; ++c) {
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        const short i = 8*h + 4*c + e;
                        const float v = t == 0 ? cT0[i] : t == 1 ? cT1[i] : t == 2 ? cT2[i] : cT3[i];
                        red[((sgitg - 1)*NC + m0 + 8*c)*NR0 + kb + 16*h + e] = v;
                    }
                }
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sgitg == 0) {
            FOR_UNROLL (short c = 0; c < 2; ++c) {
                const int tok = c0 + NC*t + m0 + 8*c;
                if (tok >= args.ne11) {
                    continue;
                }
                device float * dj = (device float *) dst + (uint64_t) tok*args.ne0 + r0;

                FOR_UNROLL (short h = 0; h < 2; ++h) {
                    float4 v;
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        const short i = 8*h + 4*c + e;
                        float sum = t == 0 ? cT0[i] : t == 1 ? cT1[i] : t == 2 ? cT2[i] : cT3[i];
                        for (short sg = 1; sg < nsg; ++sg) {
                            sum += red[((sg - 1)*NC + m0 + 8*c)*NR0 + kb + 16*h + e];
                        }
                        v[e] = sum;
                    }

                    const short r = kb + 16*h;
                    if (r0 + r + 3 < args.ne01) {
                        *((device float4 *) (dj + r)) = v;
                    } else {
                        FOR_UNROLL (short e = 0; e < 4; ++e) {
                            if (r0 + r + e < args.ne01) {
                                dj[r + e] = v[e];
                            }
                        }
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_mul_mm_mpp<mmid_mm_q8_0, 1>) mul_mm_mpp_t;

template [[host_name("kernel_mul_mm_mpp_q8_0_f32_nct1")]] kernel mul_mm_mpp_t kernel_mul_mm_mpp<mmid_mm_q8_0, 1>;
template [[host_name("kernel_mul_mm_mpp_q8_0_f32_nct2")]] kernel mul_mm_mpp_t kernel_mul_mm_mpp<mmid_mm_q8_0, 2>;
template [[host_name("kernel_mul_mm_mpp_q8_0_f32_nct4")]] kernel mul_mm_mpp_t kernel_mul_mm_mpp<mmid_mm_q8_0, 4>;

typedef decltype(kernel_mul_mm_id_grp<mmid_mm_iq4_nl, false>) mul_mm_id_grp_t;

template [[host_name("kernel_mul_mm_id_grp_iq4_nl_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_iq4_nl, false>;
template [[host_name("kernel_mul_mm_id_srt_iq4_nl_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_iq4_nl, true >;
template [[host_name("kernel_mul_mm_id_grp_iq4_xs_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_iq4_xs, false>;
template [[host_name("kernel_mul_mm_id_srt_iq4_xs_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_iq4_xs, true >;
template [[host_name("kernel_mul_mm_id_grp_q4_K_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q4_K, false>;
template [[host_name("kernel_mul_mm_id_srt_q4_K_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q4_K, true >;
template [[host_name("kernel_mul_mm_id_grp_q5_K_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q5_K, false>;
template [[host_name("kernel_mul_mm_id_srt_q5_K_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q5_K, true >;
template [[host_name("kernel_mul_mm_id_grp_q4_K_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q4_K, false, true>;
template [[host_name("kernel_mul_mm_id_srt_q4_K_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q4_K, true,  true>;
template [[host_name("kernel_mul_mm_id_grp_q5_K_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q5_K, false, true>;
template [[host_name("kernel_mul_mm_id_srt_q5_K_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q5_K, true,  true>;
template [[host_name("kernel_mul_mm_id_srt_glu_q4_K_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q4_K, true, true, true>;
template [[host_name("kernel_mul_mm_id_srt_glu_q5_K_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q5_K, true, true, true>;
template [[host_name("kernel_mul_mm_id_grp_q6_K_r32_f32")]]     kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q6_K,   false, true>;
template [[host_name("kernel_mul_mm_id_srt_q6_K_r32_f32")]]     kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q6_K,   true,  true>;
template [[host_name("kernel_mul_mm_id_srt_glu_q6_K_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q6_K, true, true, true>;
template [[host_name("kernel_mul_mm_id_grp_iq4_xs_r32_f32")]]   kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_iq4_xs, false, true>;
template [[host_name("kernel_mul_mm_id_srt_iq4_xs_r32_f32")]]   kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_iq4_xs, true,  true>;
template [[host_name("kernel_mul_mm_id_srt_glu_iq4_xs_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_iq4_xs, true, true, true>;
template [[host_name("kernel_mul_mm_id_grp_q6_K_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q6_K, false>;
template [[host_name("kernel_mul_mm_id_srt_q6_K_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q6_K, true >;
template [[host_name("kernel_mul_mm_id_grp_q8_0_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q8_0, false>;
template [[host_name("kernel_mul_mm_id_srt_q8_0_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q8_0, true >;
template [[host_name("kernel_mul_mm_id_srt_q8_0_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q8_0, true, true>;
template [[host_name("kernel_mul_mm_id_srt_glu_q8_0_f32")]]     kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q8_0, true, false, true>;
template [[host_name("kernel_mul_mm_id_srt_glu_q8_0_r32_f32")]] kernel mul_mm_id_grp_t kernel_mul_mm_id_grp<mmid_mm_q8_0, true, true,  true>;

// skinny mat-mul on the matrix units (ggml_metal_op_mul_mat_sk): a threadgroup computes 32 src0 rows for all src1 rows
// (up to 64 tokens, in fragments of 16) over K slice tgpig.y of FC_mul_mm_sk_ns. The layout of Splash's matrix tile
// (gguf_matrix_tile.h): the simdgroups take interleaved 32-wide K groups and run matmul2d(16, 32, 32) per fragment, each
// lane decoding into registers the weights its right-operand elements hold, so the K loop has no stage and no barrier. The
// activations go through registers as half: with a device tensor of floats as the left operand the matrix units are not
// used (its cooperative layout is the 8x8 simdgroup one). The simdgroups' sums meet in threadgroup memory, the K slices in
// partial sums after dst, which the last threadgroup of a row tile to finish adds up in slice order

// a lane's values 4 c .. 4 c + 3 and 16 + 4 c .. 16 + 4 c + 3 of K group g of a row, as half
struct mm_sk_bf16 {
    static constant constexpr bool r32 = false;
    static void load(device const char * row, int g, short c, thread half4 & lo, thread half4 & hi) {
        device const uint2 * p = (device const uint2 *) (row + 64*g + 8*c);
        const uint2 a = p[0];
        const uint2 b = p[4];
        lo = half4(float4(as_type<float>(a.x << 16), as_type<float>(a.x & 0xFFFF0000u), as_type<float>(a.y << 16), as_type<float>(a.y & 0xFFFF0000u)));
        hi = half4(float4(as_type<float>(b.x << 16), as_type<float>(b.x & 0xFFFF0000u), as_type<float>(b.y << 16), as_type<float>(b.y & 0xFFFF0000u)));
    }
};

struct mm_sk_q8_0_r32 {
    static constant constexpr bool r32 = true;
    static void load(device const char * row, int g, short c, thread half4 & lo, thread half4 & hi) {}
};

struct mm_sk_q8_0 {
    static constant constexpr bool r32 = false;
    static void load(device const char * row, int g, short c, thread half4 & lo, thread half4 & hi) {
        device const uchar * blk = (device const uchar *) row + 34*g;
        const half d = *((device const half *) blk);
        lo = half4(as_type<char4>(mmid_mm_q6_K::ld2x2(blk +  2 + 4*c)))*d;
        hi = half4(as_type<char4>(mmid_mm_q6_K::ld2x2(blk + 18 + 4*c)))*d;
    }
};

#define MM_SK_NSG 8

constant short FC_mul_mm_sk_ns    [[function_constant(FC_MUL_MM_SK + 0)]]; // K slices (the grid's y)

// NSG simdgroups (MM_SK_NSG, or 4 for the large q8_0 projections at some shapes, see ggml_metal_op_mul_mat_sk)
template<typename W, short F, short NSG = MM_SK_NSG>
kernel void kernel_mul_mm_sk(
        constant ggml_metal_kargs_mul_mm_sk & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device       char * part,
        device       char * cnt,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    const int nt  = args.ne11;
    const int r0  = W::r32 ? (int) tgpig.x*32 - args.r32_sh : (int) tgpig.x*32;
    const int ns  = FC_mul_mm_sk_ns;
    const int ng  = args.ne00/32;
    const int gps = (ng + ns - 1)/ns;
    const int gb  = tgpig.y*gps;
    const int ge  = min(ng, gb + gps);

    auto cr  = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto cl0 = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto cl1 = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto cl2 = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto cl3 = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto d0  = mm.template get_destination_cooperative_tensor<decltype(cl0), decltype(cr), float>();
    auto d1  = mm.template get_destination_cooperative_tensor<decltype(cl0), decltype(cr), float>();
    auto d2  = mm.template get_destination_cooperative_tensor<decltype(cl0), decltype(cr), float>();
    auto d3  = mm.template get_destination_cooperative_tensor<decltype(cl0), decltype(cr), float>();

    FOR_UNROLL (short e = 0; e < d0.get_capacity(); ++e) {
        d0[e] = 0.0f;
        if (F > 1) { d1[e] = 0.0f; }
        if (F > 2) { d2[e] = 0.0f; }
        if (F > 3) { d3[e] = 0.0f; }
    }

    // the lane's K offset in a group (and of its weights) and its first token / src0 row (the layout checked at init,
    // see has_tensor_mmid): left element 8 s + 4 c + e is token ly + 8 c, K value lx + 16 s + e; right element 16 s + 4 j + e
    // is src0 row ly + 8 j, K value lx + 16 s + e; destination element 8 h + 4 c + e is token ly + 8 c, src0 row lx + 16 h + e
    const short lx = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const short ly = (tiisg%8)/2 + 4*(tiisg/16);

    device const char * w[4];
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        w[j] = src0 + (uint64_t) clamp(r0 + ly + 8*j, 0, args.ne01 - 1)*args.nb01;
    }

    // the activation rows of the lane: tokens ly and ly + 8 of each fragment (past the last token, the last token's row)
    device const float * xr[4][2];
    FOR_UNROLL (short f = 0; f < F; ++f) {
        FOR_UNROLL (short c = 0; c < 2; ++c) {
            xr[f][c] = (device const float *) (src1 + (uint64_t) min(16*f + ly + 8*c, nt - 1)*args.nb11) + (W::r32 ? 2*lx : lx);
        }
    }

    // the r32 tiles (GGML_METAL_R32_TILE_Q8_0 bytes a block of 32 rows): lane l holds quant bytes 2 lx .. 2 lx + 7 of rows
    // ly + 8 j, which stand in for its K values lx + 16 s + e (s = 0, 1); its activations are read at the same K
    device const char * tr = src0 + (uint64_t) (tgpig.x + (W::r32 ? args.r32_t0 : 0))*32*args.nb01;

    for (int g = gb + sgitg; g < ge; g += NSG) {
        if (W::r32) {
            device const char * tile = tr + (uint64_t) g*GGML_METAL_R32_TILE_Q8_0;
            const uint4 qa = *((device const uint4 *) (tile + 32*tiisg));
            const uint4 qb = *((device const uint4 *) (tile + 32*tiisg + 16));
            const half4 dd = *((device const half4 *) (tile + 1024 + 8*ly));
            const uint q[8] = { qa.x, qa.y, qa.z, qa.w, qb.x, qb.y, qb.z, qb.w };
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const half4 lo = half4(as_type<char4>(q[2*j + 0]))*dd[j];
                const half4 hi = half4(as_type<char4>(q[2*j + 1]))*dd[j];
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    cr[     4*j + i] = lo[i];
                    cr[16 + 4*j + i] = hi[i];
                }
            }
        } else {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                half4 lo;
                half4 hi;
                W::load(w[j], g, lx/4, lo, hi);
                FOR_UNROLL (short i = 0; i < 4; ++i) {
                    cr[     4*j + i] = lo[i];
                    cr[16 + 4*j + i] = hi[i];
                }
            }
        }

        FOR_UNROLL (short f = 0; f < F; ++f) {
            FOR_UNROLL (short s2 = 0; s2 < 2; ++s2) {
                FOR_UNROLL (short c = 0; c < 2; ++c) {
                    const half4 v = half4(*((device const float4 *) (xr[f][c] + 32*g + (W::r32 ? 4 : 16)*s2)));
                    FOR_UNROLL (short e = 0; e < 4; ++e) {
                        if (f == 0) { cl0[8*s2 + 4*c + e] = v[e]; }
                        if (f == 1) { cl1[8*s2 + 4*c + e] = v[e]; }
                        if (f == 2) { cl2[8*s2 + 4*c + e] = v[e]; }
                        if (f == 3) { cl3[8*s2 + 4*c + e] = v[e]; }
                    }
                }
            }
        }

        mm.run(cl0, cr, d0);
        if (F > 1) { mm.run(cl1, cr, d1); }
        if (F > 2) { mm.run(cl2, cr, d2); }
        if (F > 3) { mm.run(cl3, cr, d3); }
    }

    // the simdgroups' sums of a fragment, red[sg][16 tokens][32 rows], added up by all threads, two outputs each (8
    // simdgroups). With K slices they go to the partial sums of the slice, [row tile][slice][token][32 rows]
    constexpr short NO = 16*32/(32*NSG);

    threadgroup float * red     = (threadgroup float *) shmem;
    threadgroup uint  * arrival = (threadgroup uint  *) (red + NSG*16*32);

    device coherent(device) float * pp = (device coherent(device) float *) part + (uint64_t) tgpig.x*FC_mul_mm_sk_ns*nt*32;

    FOR_UNROLL (short f = 0; f < F; ++f) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short e = 0; e < 16; ++e) {
            const short t = ly + 8*((e >> 2) & 1);
            const short c = lx + 16*(e >> 3) + (e & 3);
            red[(sgitg*16 + t)*32 + c] = f == 0 ? d0[e] : f == 1 ? d1[e] : f == 2 ? d2[e] : d3[e];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short o = 0; o < NO; ++o) {
            const short i   = tiitg + o*32*NSG;
            const short t   = i/32;
            const short c   = i%32;
            const int   tok = 16*f + t;

            float sum = 0.0f;
            FOR_UNROLL (short sg = 0; sg < NSG; ++sg) {
                sum += red[(sg*16 + t)*32 + c];
            }

            if (tok < nt) {
                if (FC_mul_mm_sk_ns == 1) {
                    if (r0 + c >= 0 && r0 + c < args.ne01) {
                        *((device float *) (dst + (uint64_t) tok*args.nb1) + r0 + c) = sum;
                    }
                } else {
                    pp[((uint64_t) tgpig.y*nt + tok)*32 + c] = sum;
                }
            }
        }
    }

    if (FC_mul_mm_sk_ns == 1) {
        return;
    }

    // the last threadgroup of the row tile to arrive adds the K slices up in slice order (Splash's split_reduce.h): a
    // store reaches another threadgroup's load only between two device-scope fences, the storing thread's after it and
    // the loading thread's before it, through coherent(device) pointers. The loads of a thread's 4 outputs of all slices
    // are made before any is added
    device atomic_uint * counter = (device atomic_uint *) cnt + args.cnt + tgpig.x;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_none);
    if (tiitg == 0) {
        *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != (uint) (FC_mul_mm_sk_ns - 1)) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    device coherent(device) float4 * pp4 = (device coherent(device) float4 *) pp;

    for (int q = tiitg; q < nt*8; q += 32*NSG) {
        float4 v[16];
        FOR_UNROLL (short sl = 0; sl < 16; ++sl) {
            if (sl < FC_mul_mm_sk_ns) {
                v[sl] = pp4[(uint64_t) sl*nt*8 + q];
            }
        }
        float4 sum = v[0];
        FOR_UNROLL (short sl = 1; sl < 16; ++sl) {
            if (sl < FC_mul_mm_sk_ns) {
                sum += v[sl];
            }
        }

        const int tok = q/8;
        const int row = r0 + 4*(q%8);
        device float * dj = (device float *) (dst + (uint64_t) tok*args.nb1) + row;
        if (row + 3 < args.ne01) {
            dj[0] = sum[0]; dj[1] = sum[1]; dj[2] = sum[2]; dj[3] = sum[3];
        } else {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                if (row + e < args.ne01) {
                    dj[e] = sum[e];
                }
            }
        }
    }

    if (tiitg == 0) {
        atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
}

typedef decltype(kernel_mul_mm_sk<mm_sk_bf16, 1>) mul_mm_sk_t;

template [[host_name("kernel_mul_mm_sk_bf16_f1")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_bf16, 1>;
template [[host_name("kernel_mul_mm_sk_bf16_f2")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_bf16, 2>;
template [[host_name("kernel_mul_mm_sk_bf16_f3")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_bf16, 3>;
template [[host_name("kernel_mul_mm_sk_bf16_f4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_bf16, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_f1")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0, 1>;
template [[host_name("kernel_mul_mm_sk_q8_0_f2")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0, 2>;
template [[host_name("kernel_mul_mm_sk_q8_0_f3")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0, 3>;
template [[host_name("kernel_mul_mm_sk_q8_0_f4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_r32_f1")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0_r32, 1>;
template [[host_name("kernel_mul_mm_sk_q8_0_r32_f2")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0_r32, 2>;
template [[host_name("kernel_mul_mm_sk_q8_0_r32_f3")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0_r32, 3>;
template [[host_name("kernel_mul_mm_sk_q8_0_r32_f4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0_r32, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_f1_g4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0, 1, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_f2_g4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0, 2, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_f3_g4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0, 3, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_f4_g4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0, 4, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_r32_f1_g4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0_r32, 1, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_r32_f2_g4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0_r32, 2, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_r32_f3_g4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0_r32, 3, 4>;
template [[host_name("kernel_mul_mm_sk_q8_0_r32_f4_g4")]] kernel mul_mm_sk_t kernel_mul_mm_sk<mm_sk_q8_0_r32, 4, 4>;

// the tail of a hyper-connection mixer of 4 streams on the matrix units (ggml_metal_op_hc_pre_mm_encode): the SCALE output,
// silu of its first 256 rows, the up projection [256 -> 4*n_embd] and the gated mean of the streams. A threadgroup computes
// the gates of 8 columns of each stream (a 32-row tile of the up projection whose row 8 s + e is stream s, column e) for
// all tokens in fragments of 16, its 8 simdgroups one 32-wide K group each, the layout of kernel_mul_mm_sk; the silu
// inputs are made in registers as half. The epilogue adds the simdgroups up, gates the 4 streams and averages them
template<typename W, short F>
kernel void kernel_hc_pre_mm_sk(
        constant ggml_metal_kargs_hc_pre_mm & args,
        device const char * src_r,
        device const char * src_w,
        device const char * src_x,
        device       char * dst_s,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        uint3  tgpg [[threadgroups_per_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short nth = 32*MM_SK_NSG;

    const int nt = args.nt;
    const int c0 = tgpig.x*8;

    // the SCALE output, a slice a threadgroup
    for (int i = tgpig.x*nth + tiitg; i < args.n_li*nt; i += tgpg.x*nth) {
        const int t = i / args.n_li;
        const int k = i % args.n_li;
        const float r = *(device const float *) (src_r + k*sizeof(float) + t*args.nb_r1);
        *(device float *) (dst_s + k*sizeof(float) + t*args.nb_s1) = args.s_scale*r + args.s_bias;
    }

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    auto cr  = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto cl0 = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto cl1 = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto cl2 = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto cl3 = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto d0  = mm.template get_destination_cooperative_tensor<decltype(cl0), decltype(cr), float>();
    auto d1  = mm.template get_destination_cooperative_tensor<decltype(cl0), decltype(cr), float>();
    auto d2  = mm.template get_destination_cooperative_tensor<decltype(cl0), decltype(cr), float>();
    auto d3  = mm.template get_destination_cooperative_tensor<decltype(cl0), decltype(cr), float>();

    FOR_UNROLL (short e = 0; e < d0.get_capacity(); ++e) {
        d0[e] = 0.0f;
        if (F > 1) { d1[e] = 0.0f; }
        if (F > 2) { d2[e] = 0.0f; }
        if (F > 3) { d3[e] = 0.0f; }
    }

    const short lx = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const short ly = (tiisg%8)/2 + 4*(tiisg/16);
    const short g  = sgitg;

    // the weights of tile row ly + 8 j: stream j, column c0 + ly
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        half4 lo;
        half4 hi;
        W::load(src_w + (uint64_t) (j*args.n_embd + c0 + ly)*args.nb_w1, g, lx/4, lo, hi);
        FOR_UNROLL (short i = 0; i < 4; ++i) {
            cr[     4*j + i] = lo[i];
            cr[16 + 4*j + i] = hi[i];
        }
    }

    // the silu inputs of tokens ly and ly + 8 of each fragment (past the last token, the last token's)
    FOR_UNROLL (short f = 0; f < F; ++f) {
        FOR_UNROLL (short c = 0; c < 2; ++c) {
            device const float4 * y = (device const float4 *) (src_r + (uint64_t) min(16*f + ly + 8*c, nt - 1)*args.nb_r1) + (32*g + lx)/4;
            FOR_UNROLL (short s2 = 0; s2 < 2; ++s2) {
                const float4 u = args.s_scale*y[4*s2] + args.s_bias;
                const half4  v = half4(u/(1.0f + exp(-u)));
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    if (f == 0) { cl0[8*s2 + 4*c + e] = v[e]; }
                    if (f == 1) { cl1[8*s2 + 4*c + e] = v[e]; }
                    if (f == 2) { cl2[8*s2 + 4*c + e] = v[e]; }
                    if (f == 3) { cl3[8*s2 + 4*c + e] = v[e]; }
                }
            }
        }
    }

    mm.run(cl0, cr, d0);
    if (F > 1) { mm.run(cl1, cr, d1); }
    if (F > 2) { mm.run(cl2, cr, d2); }
    if (F > 3) { mm.run(cl3, cr, d3); }

    // the simdgroups' gates of a fragment, red[sg][16 tokens][32 tile rows]; 128 threads gate and average the 4 streams of
    // one (token, column) each
    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short f = 0; f < F; ++f) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short e = 0; e < 16; ++e) {
            const short t = ly + 8*((e >> 2) & 1);
            const short c = lx + 16*(e >> 3) + (e & 3);
            red[(sgitg*16 + t)*32 + c] = f == 0 ? d0[e] : f == 1 ? d1[e] : f == 2 ? d2[e] : d3[e];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tiitg < 128) {
            const short t   = tiitg/8;
            const short el  = tiitg%8;
            const int   tok = 16*f + t;
            if (tok < nt) {
                device const char * xp = src_x + (c0 + el)*sizeof(float) + (uint64_t) tok*args.nb_x2;

                float res = 0.0f;
                FOR_UNROLL (short s = 0; s < 4; ++s) {
                    float gate = 0.0f;
                    FOR_UNROLL (short sg = 0; sg < MM_SK_NSG; ++sg) {
                        gate += red[(sg*16 + t)*32 + 8*s + el];
                    }
                    res = fma(*(device const float *) (xp + s*args.nb_x1), 1.0f/(1.0f + exp(-gate)), res);
                }

                *(device float *) (dst + (c0 + el)*sizeof(float) + (uint64_t) tok*args.nb_d1) = args.p_scale*res;
            }
        }
    }
}

typedef decltype(kernel_hc_pre_mm_sk<mm_sk_bf16, 1>) hc_pre_mm_sk_t;

template [[host_name("kernel_hc_pre_mm_sk_bf16_f1")]] kernel hc_pre_mm_sk_t kernel_hc_pre_mm_sk<mm_sk_bf16, 1>;
template [[host_name("kernel_hc_pre_mm_sk_bf16_f2")]] kernel hc_pre_mm_sk_t kernel_hc_pre_mm_sk<mm_sk_bf16, 2>;
template [[host_name("kernel_hc_pre_mm_sk_bf16_f3")]] kernel hc_pre_mm_sk_t kernel_hc_pre_mm_sk<mm_sk_bf16, 3>;
template [[host_name("kernel_hc_pre_mm_sk_bf16_f4")]] kernel hc_pre_mm_sk_t kernel_hc_pre_mm_sk<mm_sk_bf16, 4>;
template [[host_name("kernel_hc_pre_mm_sk_q8_0_f1")]] kernel hc_pre_mm_sk_t kernel_hc_pre_mm_sk<mm_sk_q8_0, 1>;
template [[host_name("kernel_hc_pre_mm_sk_q8_0_f2")]] kernel hc_pre_mm_sk_t kernel_hc_pre_mm_sk<mm_sk_q8_0, 2>;
template [[host_name("kernel_hc_pre_mm_sk_q8_0_f3")]] kernel hc_pre_mm_sk_t kernel_hc_pre_mm_sk<mm_sk_q8_0, 3>;
template [[host_name("kernel_hc_pre_mm_sk_q8_0_f4")]] kernel hc_pre_mm_sk_t kernel_hc_pre_mm_sk<mm_sk_q8_0, 4>;

// the skinny mat-mul of kernel_mul_mm_sk reading half activations from device memory as the matmul's left operand
// (Splash's matrix tile), whole 16-row fragments of a buffer that holds them (the skinny mixer path's xh rows, see
// GGML_METAL_SK_XH_OFFS). FC_mul_mm_sk_epi: 0 dst = the products; 1 the mixer down projection's epilogue, dst = the SCALE
// output s_scale*r + s_bias and silu of its first n_lo rows as half rows of ld_lo values (lo, the tail's input)
constant short FC_mul_mm_sk_epi [[function_constant(FC_MUL_MM_SK + 6)]];

static inline void mm_skh_store(constant ggml_metal_kargs_mul_mm_sk & args, device char * dst, device half * lo, int tok, int row, float r) {
    if (FC_mul_mm_sk_epi == 1) {
        const float u = args.s_scale*r + args.s_bias;
        *((device float *) (dst + (uint64_t) tok*args.nb1) + row) = u;
        if (row < args.n_lo) {
            lo[(uint64_t) tok*args.ld_lo + row] = (half) (u/(1.0f + exp(-u)));
        }
    } else {
        *((device float *) (dst + (uint64_t) tok*args.nb1) + row) = r;
    }
}

constant bool FC_mul_mm_skh_fs [[function_constant(FC_MUL_MM_SK + 8)]]; // simdgroups split fragments x K parts

// kernel_mul_mm_skh with FC_mul_mm_skh_fs: simdgroup sgitg takes fragment sgitg % F4 (F rounded up to a power of two) and
// K part sgitg / F4 of 8/F4 of the slice's groups, so every fragment's parts meet in threadgroup memory at once (one
// barrier instead of two a fragment); each group's weights are decoded once a fragment instead of once
template<typename W, short F>
static void mul_mm_skh_fs(
        constant ggml_metal_kargs_mul_mm_sk & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device       char * part,
        device       char * cnt,
        device       char * lo_buf,
        threadgroup  char * shmem,
        uint3  tgpig,
        ushort tiitg,
        ushort tiisg,
        ushort sgitg) {
    constexpr short F4 = F == 3 ? 4 : F;
    constexpr short NP = 8/F4;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    const int nt  = args.ne11;
    const int r0  = tgpig.x*32;
    const int ns  = FC_mul_mm_sk_ns;
    const int ng  = args.ne00/32;
    const int gps = (ng + ns - 1)/ns;
    const int gb  = tgpig.y*gps;
    const int ge  = min(ng, gb + gps);

    const short f  = sgitg % F4;
    const short kp = sgitg / F4;

    device half * xh = (device half *) src1;
    device half * lo = (device half *) lo_buf;

    const array<int, 2> strides({1, args.ne00});
    auto a0 = tensor(xh, extents<int32_t, 32, 16>(), strides);

    auto cr = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto d  = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();

    FOR_UNROLL (short e = 0; e < d.get_capacity(); ++e) {
        d[e] = 0.0f;
    }

    const short lx = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const short ly = (tiisg%8)/2 + 4*(tiisg/16);

    device const char * w[4];
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        w[j] = src0 + (uint64_t) min(r0 + ly + 8*j, args.ne01 - 1)*args.nb01;
    }

    // a fragment past the last token (F = 3) reads padding rows of the half buffer and computes rows no one reads
    device half * xf = xh + (uint64_t) (16*f)*args.ne00;

    for (int g = gb + kp; g < ge; g += NP) {
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            half4 lw;
            half4 hw;
            W::load(w[j], g, lx/4, lw, hw);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                cr[     4*j + i] = lw[i];
                cr[16 + 4*j + i] = hw[i];
            }
        }

        auto a = tensor(xf + 32*g, extents<int32_t, 32, 16>(), strides);
        mm.run(a, cr, d);
    }

    // the parts: red[f][kp][16 tokens][32 rows]
    threadgroup float * red     = (threadgroup float *) shmem;
    threadgroup uint  * arrival = (threadgroup uint  *) (red + 8*16*32);

    FOR_UNROLL (short e = 0; e < 16; ++e) {
        const short t = ly + 8*((e >> 2) & 1);
        const short c = lx + 16*(e >> 3) + (e & 3);
        red[((f*NP + kp)*16 + t)*32 + c] = d[e];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    device coherent(device) float * pp = (device coherent(device) float *) part + (uint64_t) tgpig.x*ns*nt*32;

    for (short o = tiitg; o < F4*16*32; o += 256) {
        const short ff  = o/512;
        const short t   = (o%512)/32;
        const short c   = o%32;
        const int   tok = 16*ff + t;
        if (ff >= F || tok >= nt) {
            continue;
        }

        float sum = 0.0f;
        FOR_UNROLL (short p = 0; p < NP; ++p) {
            sum += red[((ff*NP + p)*16 + t)*32 + c];
        }

        if (ns == 1) {
            if (r0 + c < args.ne01) {
                mm_skh_store(args, dst, lo, tok, r0 + c, sum);
            }
        } else {
            pp[((uint64_t) tgpig.y*nt + tok)*32 + c] = sum;
        }
    }

    if (ns == 1) {
        return;
    }

    device atomic_uint * counter = (device atomic_uint *) cnt + args.cnt + tgpig.x;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_none);
    if (tiitg == 0) {
        *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != (uint) (ns - 1)) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    device coherent(device) float4 * pp4 = (device coherent(device) float4 *) pp;

    for (int q = tiitg; q < nt*8; q += 256) {
        float4 v[16];
        FOR_UNROLL (short sl = 0; sl < 16; ++sl) {
            if (sl < ns) {
                v[sl] = pp4[(uint64_t) sl*nt*8 + q];
            }
        }
        float4 sum = v[0];
        FOR_UNROLL (short sl = 1; sl < 16; ++sl) {
            if (sl < ns) {
                sum += v[sl];
            }
        }

        const int tok = q/8;
        const int row = r0 + 4*(q%8);
        FOR_UNROLL (short e = 0; e < 4; ++e) {
            if (row + e < args.ne01) {
                mm_skh_store(args, dst, lo, tok, row + e, sum[e]);
            }
        }
    }

    if (tiitg == 0) {
        atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
}

template<typename W, short F>
kernel void kernel_mul_mm_skh(
        constant ggml_metal_kargs_mul_mm_sk & args,
        device const char * src0,
        device const char * src1,
        device       char * dst,
        device       char * part,
        device       char * cnt,
        device       char * lo_buf,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    if (FC_mul_mm_skh_fs) {
        mul_mm_skh_fs<W, F>(args, src0, src1, dst, part, cnt, lo_buf, shmem, tgpig, tiitg, tiisg, sgitg);
        return;
    }

    constexpr short NSG = MM_SK_NSG;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    const int nt  = args.ne11;
    const int r0  = tgpig.x*32;
    const int ns  = FC_mul_mm_sk_ns;
    const int ng  = args.ne00/32;
    const int gps = (ng + ns - 1)/ns;
    const int gb  = tgpig.y*gps;
    const int ge  = min(ng, gb + gps);

    // the token group of the threadgroup: F fragments from token tok0 (the host may split the tokens over grid z, see
    // ggml_metal_op_mul_mat_skh_encode); a group's K slices meet at their own count
    const int tok0 = tgpig.z*16*F;
    const int ntg  = min(nt - tok0, 16*F);

    device half * xh = (device half *) src1;
    device half * lo = (device half *) lo_buf;

    const array<int, 2> strides({1, args.ne00});
    auto a0 = tensor(xh, extents<int32_t, 32, 16>(), strides);

    auto cr = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto d0 = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();
    auto d1 = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();
    auto d2 = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();
    auto d3 = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();

    FOR_UNROLL (short e = 0; e < d0.get_capacity(); ++e) {
        d0[e] = 0.0f;
        if (F > 1) { d1[e] = 0.0f; }
        if (F > 2) { d2[e] = 0.0f; }
        if (F > 3) { d3[e] = 0.0f; }
    }

    const short lx = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const short ly = (tiisg%8)/2 + 4*(tiisg/16);

    device const char * w[4];
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        w[j] = src0 + (uint64_t) min(r0 + ly + 8*j, args.ne01 - 1)*args.nb01;
    }

    for (int g = gb + sgitg; g < ge; g += NSG) {
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            half4 lw;
            half4 hw;
            W::load(w[j], g, lx/4, lw, hw);
            FOR_UNROLL (short i = 0; i < 4; ++i) {
                cr[     4*j + i] = lw[i];
                cr[16 + 4*j + i] = hw[i];
            }
        }

        FOR_UNROLL (short f = 0; f < F; ++f) {
            auto a = tensor(xh + 32*g + (uint64_t) (tok0 + 16*f)*args.ne00, extents<int32_t, 32, 16>(), strides);
            if (f == 0) { mm.run(a, cr, d0); }
            if (f == 1) { mm.run(a, cr, d1); }
            if (f == 2) { mm.run(a, cr, d2); }
            if (f == 3) { mm.run(a, cr, d3); }
        }
    }

    // the simdgroups' sums, then the K slices as kernel_mul_mm_sk
    constexpr short NO = 16*32/(32*NSG);

    threadgroup float * red     = (threadgroup float *) shmem;
    threadgroup uint  * arrival = (threadgroup uint  *) (red + NSG*16*32);

    device coherent(device) float * pp = (device coherent(device) float *) part + (uint64_t) tgpig.x*ns*nt*32;

    FOR_UNROLL (short f = 0; f < F; ++f) {
        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short e = 0; e < 16; ++e) {
            const short t = ly + 8*((e >> 2) & 1);
            const short c = lx + 16*(e >> 3) + (e & 3);
            red[(sgitg*16 + t)*32 + c] = f == 0 ? d0[e] : f == 1 ? d1[e] : f == 2 ? d2[e] : d3[e];
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        FOR_UNROLL (short o = 0; o < NO; ++o) {
            const short i   = tiitg + o*32*NSG;
            const short t   = i/32;
            const short c   = i%32;
            const int   tok = tok0 + 16*f + t;

            float sum = 0.0f;
            FOR_UNROLL (short sg = 0; sg < NSG; ++sg) {
                sum += red[(sg*16 + t)*32 + c];
            }

            if (tok < nt) {
                if (ns == 1) {
                    if (r0 + c < args.ne01) {
                        mm_skh_store(args, dst, lo, tok, r0 + c, sum);
                    }
                } else {
                    pp[((uint64_t) tgpig.y*nt + tok)*32 + c] = sum;
                }
            }
        }
    }

    if (ns == 1) {
        return;
    }

    device atomic_uint * counter = (device atomic_uint *) cnt + args.cnt + tgpig.z*((args.ne01 + 31)/32) + tgpig.x;

    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    threadgroup_barrier(mem_flags::mem_none);
    if (tiitg == 0) {
        *arrival = atomic_fetch_add_explicit(counter, 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (*arrival != (uint) (ns - 1)) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);

    device coherent(device) float4 * pp4 = (device coherent(device) float4 *) pp;

    for (int q = tiitg; q < ntg*8; q += 32*NSG) {
        float4 v[16];
        FOR_UNROLL (short sl = 0; sl < 16; ++sl) {
            if (sl < ns) {
                v[sl] = pp4[(uint64_t) sl*nt*8 + tok0*8 + q];
            }
        }
        float4 sum = v[0];
        FOR_UNROLL (short sl = 1; sl < 16; ++sl) {
            if (sl < ns) {
                sum += v[sl];
            }
        }

        const int tok = tok0 + q/8;
        const int row = r0 + 4*(q%8);
        FOR_UNROLL (short e = 0; e < 4; ++e) {
            if (row + e < args.ne01) {
                mm_skh_store(args, dst, lo, tok, row + e, sum[e]);
            }
        }
    }

    if (tiitg == 0) {
        atomic_store_explicit(counter, 0u, memory_order_relaxed);
    }
}

typedef decltype(kernel_mul_mm_skh<mm_sk_bf16, 1>) mul_mm_skh_t;

template [[host_name("kernel_mul_mm_skh_bf16_f1")]] kernel mul_mm_skh_t kernel_mul_mm_skh<mm_sk_bf16, 1>;
template [[host_name("kernel_mul_mm_skh_bf16_f2")]] kernel mul_mm_skh_t kernel_mul_mm_skh<mm_sk_bf16, 2>;
template [[host_name("kernel_mul_mm_skh_bf16_f3")]] kernel mul_mm_skh_t kernel_mul_mm_skh<mm_sk_bf16, 3>;
template [[host_name("kernel_mul_mm_skh_bf16_f4")]] kernel mul_mm_skh_t kernel_mul_mm_skh<mm_sk_bf16, 4>;
template [[host_name("kernel_mul_mm_skh_q8_0_f1")]] kernel mul_mm_skh_t kernel_mul_mm_skh<mm_sk_q8_0, 1>;
template [[host_name("kernel_mul_mm_skh_q8_0_f2")]] kernel mul_mm_skh_t kernel_mul_mm_skh<mm_sk_q8_0, 2>;
template [[host_name("kernel_mul_mm_skh_q8_0_f3")]] kernel mul_mm_skh_t kernel_mul_mm_skh<mm_sk_q8_0, 3>;
template [[host_name("kernel_mul_mm_skh_q8_0_f4")]] kernel mul_mm_skh_t kernel_mul_mm_skh<mm_sk_q8_0, 4>;

// the mixer tail of kernel_hc_pre_mm_sk reading silu(lo) as half rows of 256 values from device memory as the matmul's
// left operand (written by kernel_mul_mm_skh's mixer epilogue), whole 16-row fragments; the SCALE output is written there too
constant bool FC_hc_pre_mm_skh_xh [[function_constant(FC_MUL_MM_SK + 7)]]; // the streams to gate as half rows (xh) of 4*n_embd

template<typename W, short F>
kernel void kernel_hc_pre_mm_skh(
        constant ggml_metal_kargs_hc_pre_mm & args,
        device const char * src_lo,
        device const char * src_w,
        device const char * src_x,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    // the 8 simdgroups: fragment f = sgitg % F4 of F4 (F rounded up to a power of two), K part sgitg / F4 of 8/F4, each
    // part 8/(8/F4) = F4 of the 8 K groups; every fragment's parts meet in threadgroup memory at once
    constexpr short F4 = F == 3 ? 4 : F;
    constexpr short NP = 8/F4; // K parts a fragment

    const int nt = args.nt;
    const int c0 = tgpig.x*8;

    // the token group of the threadgroup: F fragments from token tok0 (the host may split the tokens over grid y, see
    // ggml_metal_op_hc_pre_mm_skh_encode)
    const int tok0 = tgpig.y*16*F;

    const short f  = sgitg % F4;
    const short kp = sgitg / F4;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    device half * lo = (device half *) src_lo;

    const array<int, 2> strides({1, 256});
    auto a0 = tensor(lo, extents<int32_t, 32, 16>(), strides);

    auto cr = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto d  = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();

    FOR_UNROLL (short e = 0; e < d.get_capacity(); ++e) {
        d[e] = 0.0f;
    }

    const short lx = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const short ly = (tiisg%8)/2 + 4*(tiisg/16);

    // a fragment past the last token (F = 3) only computes rows no one reads
    FOR_UNROLL (short i = 0; i < F4; ++i) {
        const short g = kp*F4 + i;
        FOR_UNROLL (short j = 0; j < 4; ++j) {
            half4 lw;
            half4 hw;
            W::load(src_w + (uint64_t) (j*args.n_embd + c0 + ly)*args.nb_w1, g, lx/4, lw, hw);
            FOR_UNROLL (short q = 0; q < 4; ++q) {
                cr[     4*j + q] = lw[q];
                cr[16 + 4*j + q] = hw[q];
            }
        }

        auto a = tensor(lo + 32*g + (uint64_t) (tok0 + 16*min((int) f, F - 1))*256, extents<int32_t, 32, 16>(), strides);
        mm.run(a, cr, d);
    }

    // the parts: red[f][kp][16 tokens][32 tile rows]
    threadgroup float * red = (threadgroup float *) shmem;

    FOR_UNROLL (short e = 0; e < 16; ++e) {
        const short t = ly + 8*((e >> 2) & 1);
        const short c = lx + 16*(e >> 3) + (e & 3);
        red[((f*NP + kp)*16 + t)*32 + c] = d[e];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    // F4*16 tokens x 8 columns, two a thread at F4 = 4
    for (short o = tiitg; o < F4*16*8; o += 256) {
        const short ff  = o/128;
        const short t   = (o%128)/8;
        const short el  = o%8;
        const int   tok = tok0 + 16*ff + t;
        if (ff >= F || tok >= nt) {
            continue;
        }

        device const char * xp = src_x + (c0 + el)*sizeof(float) + (uint64_t) tok*args.nb_x2;
        device const half * xq = (device const half *) src_x + (uint64_t) tok*4*args.n_embd + c0 + el;

        float res = 0.0f;
        FOR_UNROLL (short s = 0; s < 4; ++s) {
            float gate = 0.0f;
            FOR_UNROLL (short p = 0; p < NP; ++p) {
                gate += red[((ff*NP + p)*16 + t)*32 + 8*s + el];
            }
            const float xv = FC_hc_pre_mm_skh_xh ? (float) xq[s*args.n_embd] : *(device const float *) (xp + s*args.nb_x1);
            res = fma(xv, 1.0f/(1.0f + exp(-gate)), res);
        }

        *(device float *) (dst + (c0 + el)*sizeof(float) + (uint64_t) tok*args.nb_d1) = args.p_scale*res;
    }
}

typedef decltype(kernel_hc_pre_mm_skh<mm_sk_bf16, 1>) hc_pre_mm_skh_t;

template [[host_name("kernel_hc_pre_mm_skh_bf16_f1")]] kernel hc_pre_mm_skh_t kernel_hc_pre_mm_skh<mm_sk_bf16, 1>;
template [[host_name("kernel_hc_pre_mm_skh_bf16_f2")]] kernel hc_pre_mm_skh_t kernel_hc_pre_mm_skh<mm_sk_bf16, 2>;
template [[host_name("kernel_hc_pre_mm_skh_bf16_f3")]] kernel hc_pre_mm_skh_t kernel_hc_pre_mm_skh<mm_sk_bf16, 3>;
template [[host_name("kernel_hc_pre_mm_skh_bf16_f4")]] kernel hc_pre_mm_skh_t kernel_hc_pre_mm_skh<mm_sk_bf16, 4>;
template [[host_name("kernel_hc_pre_mm_skh_q8_0_f1")]] kernel hc_pre_mm_skh_t kernel_hc_pre_mm_skh<mm_sk_q8_0, 1>;
template [[host_name("kernel_hc_pre_mm_skh_q8_0_f2")]] kernel hc_pre_mm_skh_t kernel_hc_pre_mm_skh<mm_sk_q8_0, 2>;
template [[host_name("kernel_hc_pre_mm_skh_q8_0_f3")]] kernel hc_pre_mm_skh_t kernel_hc_pre_mm_skh<mm_sk_q8_0, 3>;
template [[host_name("kernel_hc_pre_mm_skh_q8_0_f4")]] kernel hc_pre_mm_skh_t kernel_hc_pre_mm_skh<mm_sk_q8_0, 4>;

// the prompt-size tail (ggml_metal_op_hc_mix_big_encode): a threadgroup takes 8 columns of the mixer output (the up
// projection's 8 x 4 rows, decoded once into threadgroup memory as half) for 8*F fragments of 16 tokens, a simdgroup F of
// them over the whole K = 256 on the skinny layout (kernel_mul_mm_sk): the destination element 8 h + 4 c + e is token
// ly + 8 c, tile row lx + 16 h + e, i.e. stream lx/8 + 2 h of column lx%8 + e, and lane ^ 8 holds the other two streams
// of the same columns and tokens, so the gated stream mean takes one shuffle and no threadgroup memory
struct hc_big_bf16 {
    static void stage(device const char * row, short g, threadgroup half * out) {
        device const uint2 * p = (device const uint2 *) (row + 64*g);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            const uint2 a = p[i];
            *(threadgroup half4 *) (out + 4*i) = half4(float4(as_type<float>(a.x << 16), as_type<float>(a.x & 0xFFFF0000u),
                                                              as_type<float>(a.y << 16), as_type<float>(a.y & 0xFFFF0000u)));
        }
    }
};

struct hc_big_q8_0 {
    static void stage(device const char * row, short g, threadgroup half * out) {
        device const uchar * blk = (device const uchar *) row + 34*g;
        const half d = *((device const half *) blk);
        FOR_UNROLL (short i = 0; i < 8; ++i) {
            *(threadgroup half4 *) (out + 4*i) = half4(as_type<char4>(mmid_mm_q6_K::ld2x2(blk + 2 + 4*i)))*d;
        }
    }
};

#define HC_BIG_LD (256 + 8)

template<typename WB, short F>
kernel void kernel_hc_pre_mm_big(
        constant ggml_metal_kargs_hc_pre_mm & args,
        device const char * src_lo,
        device const char * src_w,
        device const char * src_x,
        device       char * dst,
        threadgroup  char * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    const int nt     = args.nt;
    const int n_embd = args.n_embd;
    const int c0     = tgpig.x*8;

    threadgroup half * ws = (threadgroup half *) shmem;

    // tile row r: stream r/8, column c0 + r%8; a thread decodes K group tiitg%8 of row tiitg/8
    {
        const short r = tiitg/8;
        const short g = tiitg%8;
        WB::stage(src_w + (uint64_t) ((r/8)*n_embd + c0 + r%8)*args.nb_w1, g, ws + r*HC_BIG_LD + 32*g);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroup> mm;

    device half * lo = (device half *) src_lo;

    const array<int, 2> strides({1, 256});
    auto a0 = tensor(lo, extents<int32_t, 32, 16>(), strides);

    auto cr = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto d0 = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();
    auto d1 = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();
    auto d2 = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();
    auto d3 = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(cr), float>();

    FOR_UNROLL (short e = 0; e < d0.get_capacity(); ++e) {
        d0[e] = 0.0f;
        if (F > 1) { d1[e] = 0.0f; }
        if (F > 2) { d2[e] = 0.0f; }
        if (F > 3) { d3[e] = 0.0f; }
    }

    const short lx = 4*(tiisg%2) + 8*((tiisg/8)%2);
    const short ly = (tiisg%8)/2 + 4*(tiisg/16);

    // the fragments' first tokens: a fragment past the last token is clamped to the last 16 (nt >= 16), and writes only
    // the tokens from its own first one
    int tb[4];
    int ta[4];
    FOR_UNROLL (short f = 0; f < F; ++f) {
        tb[f] = tgpig.y*(8*F*16) + 16*(sgitg*F + f);
        ta[f] = min(tb[f], nt - 16);
    }

    FOR_UNROLL (short g = 0; g < 8; ++g) {
        // right element 16 s + 4 j + e: tile row ly + 8 j, K value lx + 16 s + e
        FOR_UNROLL (short s = 0; s < 2; ++s) {
            FOR_UNROLL (short j = 0; j < 4; ++j) {
                const half4 v = *(threadgroup const half4 *) (ws + (ly + 8*j)*HC_BIG_LD + 32*g + lx + 16*s);
                FOR_UNROLL (short e = 0; e < 4; ++e) {
                    cr[16*s + 4*j + e] = v[e];
                }
            }
        }

        auto a_0 = tensor(lo + 32*g + (uint64_t) ta[0]*256, extents<int32_t, 32, 16>(), strides);
        mm.run(a_0, cr, d0);
        if (F > 1) {
            auto a_1 = tensor(lo + 32*g + (uint64_t) ta[1]*256, extents<int32_t, 32, 16>(), strides);
            mm.run(a_1, cr, d1);
        }
        if (F > 2) {
            auto a_2 = tensor(lo + 32*g + (uint64_t) ta[2]*256, extents<int32_t, 32, 16>(), strides);
            mm.run(a_2, cr, d2);
        }
        if (F > 3) {
            auto a_3 = tensor(lo + 32*g + (uint64_t) ta[3]*256, extents<int32_t, 32, 16>(), strides);
            mm.run(a_3, cr, d3);
        }
    }

    const short s0 = lx/8;   // the lane's streams: s0 and s0 + 2
    const short cl = lx%8;   // its 4 columns from c0 + cl
    const short cw = lx/8;   // the token row it writes: ly + 8 cw (lane ^ 8 writes the other)

    FOR_UNROLL (short f = 0; f < F; ++f) {
        thread auto & d = f == 0 ? d0 : f == 1 ? d1 : f == 2 ? d2 : d3;

        float4 part[2];
        FOR_UNROLL (short c = 0; c < 2; ++c) {
            const int tok = ta[f] + ly + 8*c;
            device const half * xq = (device const half *) src_x + (uint64_t) tok*4*n_embd + c0 + cl;
            const float4 x0 = float4(*(device const half4 *) (xq + (s0    )*n_embd));
            const float4 x2 = float4(*(device const half4 *) (xq + (s0 + 2)*n_embd));
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                const float g0 = d[     4*c + e];
                const float g2 = d[8 + 4*c + e];
                part[c][e] = x0[e]/(1.0f + exp(-g0)) + x2[e]/(1.0f + exp(-g2));
            }
        }

        float4 tot[2];
        FOR_UNROLL (short c = 0; c < 2; ++c) {
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                tot[c][e] = part[c][e] + simd_shuffle_xor(part[c][e], 8);
            }
        }

        const int tok = ta[f] + ly + 8*cw;
        if (tok >= tb[f] && tok < nt) {
            *(device float4 *) (dst + (c0 + cl)*sizeof(float) + (uint64_t) tok*args.nb_d1) = args.p_scale*tot[cw];
        }
    }
}

typedef decltype(kernel_hc_pre_mm_big<hc_big_bf16, 1>) hc_pre_mm_big_t;

template [[host_name("kernel_hc_pre_mm_big_bf16_f1")]] kernel hc_pre_mm_big_t kernel_hc_pre_mm_big<hc_big_bf16, 1>;
template [[host_name("kernel_hc_pre_mm_big_bf16_f2")]] kernel hc_pre_mm_big_t kernel_hc_pre_mm_big<hc_big_bf16, 2>;
template [[host_name("kernel_hc_pre_mm_big_bf16_f4")]] kernel hc_pre_mm_big_t kernel_hc_pre_mm_big<hc_big_bf16, 4>;
template [[host_name("kernel_hc_pre_mm_big_q8_0_f1")]] kernel hc_pre_mm_big_t kernel_hc_pre_mm_big<hc_big_q8_0, 1>;
template [[host_name("kernel_hc_pre_mm_big_q8_0_f2")]] kernel hc_pre_mm_big_t kernel_hc_pre_mm_big<hc_big_q8_0, 2>;
template [[host_name("kernel_hc_pre_mm_big_q8_0_f4")]] kernel hc_pre_mm_big_t kernel_hc_pre_mm_big<hc_big_q8_0, 4>;

// the MoE experts of a prompt ubatch on the int8 matrix units (GGML_METAL_FUSION_MOE_SRT, ggml_metal_op_moe_i8):
// kernel_moe_i8_in quantizes the tokens' input rows per 32 values (int8 + a float scale), kernel_moe_i8<true> runs gate,
// up and silu(gate)*up over tiles of up to MOE_I8_NP expert-sorted (token, slot) pairs, 64 GLU columns a threadgroup,
// and writes the GLU rows quantized the same way in sorted order (the down pass's scratch), then kernel_moe_i8<false>
// the down projection, 128 columns a threadgroup, into the pairs' dst rows. Each 32-K block is an int32 matmul of
// 16x32x32 whose sums are scaled into float accumulators. The weights are repacked q8_0 tiles (GGML_METAL_R32_TILE_Q8_0):
// int8 values, a half scale per row and block. M5 Ultra, Qwen4-35B-A3B (2048 -> 2x512 -> 2048, 9 of 257 experts),
// 2048 tokens: gate/up 0.83-0.88 ms and down 0.47 ms where the half kernels (activations half, weights dequantized to half
// in threadgroup memory) take 1.03-1.09 and 0.63-0.66 ms
#define MOE_I8_NP 64

constant constexpr short MOE_I8_ACT = MOE_I8_NP*32; // activations [64][32] int8
constant constexpr short MOE_I8_W   = 4*32*32;      // weights [4 simdgroups][32 rows][32] int8
constant constexpr short MOE_I8_SA  = MOE_I8_NP*4;  // activation scales [64] float
constant constexpr short MOE_I8_SW  = 4*32*2;       // weight scales [4][32] half
constant constexpr short MOE_I8_BUF = MOE_I8_ACT + MOE_I8_W + MOE_I8_SA + MOE_I8_SW;

// the weight types of kernel_moe_i8: repacked q8_0, q4_K, q5_K and iq4_xs tiles (GGML_METAL_R32_TILE_*). The k-quants
// go to the matrix units as their int8 values per 32-K block (q4_K/q5_K 0..31, iq4_xs the iq4_nl table), with a float
// scale and min per row and block (iq4_xs no min); the min term takes the int sums of the activation blocks
#define MOE_I8_Q8_0   0
#define MOE_I8_Q4_K   1
#define MOE_I8_Q5_K   2
#define MOE_I8_IQ4_XS 3

constant char moe_i8_kv_iq4[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

// the 6-bit scale and min of sub-block j of a k-quant head h (half2 d/dmin, then the 12 scale bytes), times d/dmin
static inline float2 moe_i8_scale_min(uint4 h, short j) {
    const float2 dd = (float2) as_type<half2>(h.x);
    uint sc, mn;
    if (j < 4) {
        sc = (h.y >> 8*j) & 63;
        mn = (h.z >> 8*j) & 63;
    } else {
        const short i = j - 4;
        sc = ((h.w >> 8*i) & 0xF) | (((h.y >> 8*i) >> 6 & 3) << 4);
        mn = ((h.w >> 8*i) >> 4 & 0xF) | (((h.z >> 8*i) >> 6 & 3) << 4);
    }
    return float2(dd.x*(float) sc, dd.y*(float) mn);
}

// 4 iq4_xs quant bytes as the int8 values of their low and high nibbles
static inline uint2 moe_i8_iq4(uint b) {
    uint lo = 0, hi = 0;
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        const uint v = (b >> 8*i) & 0xFF;
        lo |= ((uint) (uchar) moe_i8_kv_iq4[v & 0xF]) << 8*i;
        hi |= ((uint) (uchar) moe_i8_kv_iq4[v >> 4])  << 8*i;
    }
    return uint2(lo, hi);
}

// 8 values a thread, the 4 threads of a 32-value block next to each other; threadgroup (x: 2048 values, y: token)
kernel void kernel_moe_i8_in(
        constant ggml_metal_kargs_moe_i8_in & args,
        device const char  * src1,
        device       char  * dq,
        device       float * ds,
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]]) {
    const int i = (tgpig.x*256 + tiitg)*8;
    if (i >= args.ne10) {
        return;
    }

    device const float4 * s = (device const float4 *) (src1 + (uint64_t) tgpig.y*args.nb12) + i/4;
    const float4 a = s[0];
    const float4 b = s[1];

    float amax = max(max(fabs(a.x), fabs(a.y)), max(fabs(a.z), fabs(a.w)));
    amax = max(amax, max(max(fabs(b.x), fabs(b.y)), max(fabs(b.z), fabs(b.w))));
    amax = max(amax, simd_shuffle_xor(amax, 1));
    amax = max(amax, simd_shuffle_xor(amax, 2));

    const float d  = amax/127.0f;
    const float id = d > 0.0f ? 1.0f/d : 0.0f;

    device char * q = dq + (uint64_t) tgpig.y*args.ne10 + i;
    *((device char4 *) (q))     = char4(rint(a*id));
    *((device char4 *) (q + 4)) = char4(rint(b*id));
    if (tiitg % 4 == 0) {
        ds[(uint64_t) tgpig.y*(args.ne10/32) + i/32] = d;
    }
}

// GU: gate (src0) + up (src0b) + GLU, simdgroups 0-1 the gate rows of the threadgroup's 64 columns, 2-3 the up rows, the
// input rows by token (int8 [token][ne00], scales [token][nkb]); otherwise the down pass, simdgroup s columns 32 s of
// 128, the input rows by sorted entry. Threadgroup z takes tile z of the map's list (expert, first entry, entries).
// Operands go through threadgroup memory, double-buffered, the next block's loads issued before this block's matmuls
template<bool GU, short WT>
kernel void kernel_moe_i8(
        constant ggml_metal_kargs_moe_i8 & args,
        device const char  * htpe,
        device const char  * hids,
        device const char  * act,
        device const float * act_s,
        device const char  * src0,
        device const char  * src0b,
        device       char  * dst,
        device       float * dst_s,
        threadgroup  char  * smem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NP = MOE_I8_NP;

    constexpr bool KQ   = WT != MOE_I8_Q8_0;
    constexpr bool MIN  = WT == MOE_I8_Q4_K || WT == MOE_I8_Q5_K;
    constexpr int  TB   = WT == MOE_I8_Q4_K ? GGML_METAL_R32_TILE_Q4_K : WT == MOE_I8_Q5_K ? GGML_METAL_R32_TILE_Q5_K :
                          WT == MOE_I8_IQ4_XS ? GGML_METAL_R32_TILE_IQ4_XS : GGML_METAL_R32_TILE_Q8_0;
    constexpr int  HEAD = WT == MOE_I8_Q5_K ? 5120 : 4096;
    // activation scales [64] float, then (min types) the activation blocks' int sums [64] float; weight scales [4][32]
    // half, or (scale, min) float2 for the k-quants
    constexpr short SA  = MOE_I8_NP*4*(MIN ? 2 : 1);
    constexpr short SW  = KQ ? 4*32*8 : 4*32*2;
    constexpr short BUF = MOE_I8_ACT + MOE_I8_W + SA + SW;

    device const uint32_t * tpe = (device const uint32_t *) htpe;
    if (tgpig.z >= tpe[0]) {
        return;
    }

    const int ex    = (int) tpe[1 + 3*tgpig.z];
    const int first = (int) tpe[1 + 3*tgpig.z + 1];
    const int np    = (int) tpe[1 + 3*tgpig.z + 2];
    const int nf    = (np + 15)/16;

    device const int32_t * ents = (device const int32_t *) hids;

    const short tid  = tiitg;
    const short lane = tiisg;
    const short sg   = sgitg;

    // staging: activation row tid/2, 16 bytes at (tid % 2)*16, and the scale of row tid < NP (gate/up: the pair's token,
    // down: the sorted entry, clamped); the simdgroup's weight tile, 32 bytes a lane
    const short ar    = tid/2;
    const bool  alive = ar < np;
    const int   arow  = GU ? (alive ? ents[first + ar]/args.ne20 : 0) : first + min((int) ar, np - 1);
    const int   srow  = GU ? (tid < np ? ents[first + tid]/args.ne20 : 0) : first + min((int) tid, np - 1);

    device const char  * pa = act + (uint64_t) arow*args.ne00 + (tid % 2)*16;
    device const float * ps = act_s + (uint64_t) srow*args.nkb;

    const int rg = GU ? tgpig.x*2 + (sg & 1) : tgpig.x*4 + sg;
    device const char * w0 = (GU && sg >= 2 ? src0b : src0) + (uint64_t) ex*args.nb02 + (uint64_t) rg*32*args.nb01;
    device const char * wt = w0 + 32*lane;
    // the scale of tile row `lane`: half 4*(lane % 8) + lane/8 after the 1024 value bytes
    device const half * wts = (device const half *) (w0 + 32*32) + 4*(lane % 8) + lane/8;

    // a lane's 32 tile bytes: bytes 8 kc .. 8 kc + 7 of the rows m0, m0 + 8, m0 + 16 and m0 + 24
    const short m0 = (lane % 8)/2 + 4*(lane/16);
    const short kc = (lane % 2) + 2*((lane/8) % 2);

    uint4 ra = 0;
    uint4 rw0;
    uint4 rw1 = 0;
    uint4 rh0 = 0;
    uint4 rh1 = 0;
    uint4 rhd = 0;
    float rsa = 0.0f;
    half  rsw = 0.0h;
    short rj  = 0;

    auto load = [&](int kb) {
        if (alive) {
            ra = *((device const uint4 *) (pa + kb*32));
        }
        if (KQ) {
            // sub-block rj of super-block kb/8
            device const char * tl = w0 + (uint64_t) (kb/8)*TB;
            rj = kb % 8;
            if (WT == MOE_I8_IQ4_XS) {
                rw0 = *((device const uint4 *) (tl + 512*rj + 16*lane));
                rhd = uint4(*((device const uint2 *) (tl + 4096 + 8*lane)), 0, 0);
            } else {
                rw0 = *((device const uint4 *) (tl + 1024*(rj/2) + 32*lane));
                rw1 = *((device const uint4 *) (tl + 1024*(rj/2) + 32*lane + 16));
                if (WT == MOE_I8_Q5_K) {
                    rh0 = *((device const uint4 *) (tl + GGML_METAL_R32_KQ_QH + 32*lane));
                    rh1 = *((device const uint4 *) (tl + GGML_METAL_R32_KQ_QH + 32*lane + 16));
                }
                rhd = *((device const uint4 *) (tl + HEAD + 16*lane));
            }
        } else {
            device const char * t = wt + (uint64_t) kb*GGML_METAL_R32_TILE_Q8_0;
            rw0 = *((device const uint4 *) (t));
            rw1 = *((device const uint4 *) (t + 16));
            rsw = wts[(uint64_t) kb*(GGML_METAL_R32_TILE_Q8_0/2)];
        }
        if (tid < NP) {
            rsa = tid < np ? ps[kb] : 0.0f;
        }
    };

    // the weights as [32 rows][32] int8
    auto store = [&](threadgroup char * b) {
        *((threadgroup uint4 *) (b + ar*32 + (tid % 2)*16)) = ra;
        if (MIN) {
            // the int sum of the activation row's block, its halves in lanes tid and tid ^ 1
            const char4 c0 = as_type<char4>(ra.x), c1 = as_type<char4>(ra.y), c2 = as_type<char4>(ra.z), c3 = as_type<char4>(ra.w);
            int sm = (int) c0.x + c0.y + c0.z + c0.w + c1.x + c1.y + c1.z + c1.w + c2.x + c2.y + c2.z + c2.w + c3.x + c3.y + c3.z + c3.w;
            sm += simd_shuffle_xor(sm, 1);
            if (tid % 2 == 0) {
                ((threadgroup float *) (b + MOE_I8_ACT + MOE_I8_W) + NP)[ar] = (float) sm;
            }
        }
        if (WT == MOE_I8_IQ4_XS) {
            // a lane's 4 bytes of each of its rows: values 4 kc .. 4 kc + 3 (low nibbles) and 16 + 4 kc .. (high)
            threadgroup char * bw = b + MOE_I8_ACT + sg*1024 + 4*kc;
            const uint2 v0 = moe_i8_iq4(rw0.x), v1 = moe_i8_iq4(rw0.y), v2 = moe_i8_iq4(rw0.z), v3 = moe_i8_iq4(rw0.w);
            *((threadgroup uint *) (bw + (m0     )*32)) = v0.x; *((threadgroup uint *) (bw + (m0     )*32 + 16)) = v0.y;
            *((threadgroup uint *) (bw + (m0 +  8)*32)) = v1.x; *((threadgroup uint *) (bw + (m0 +  8)*32 + 16)) = v1.y;
            *((threadgroup uint *) (bw + (m0 + 16)*32)) = v2.x; *((threadgroup uint *) (bw + (m0 + 16)*32 + 16)) = v2.y;
            *((threadgroup uint *) (bw + (m0 + 24)*32)) = v3.x; *((threadgroup uint *) (bw + (m0 + 24)*32 + 16)) = v3.y;
        } else {
            uint4 q0 = rw0, q1 = rw1;
            if (KQ) {
                // the nibbles of sub-block rj (even: low, odd: high), and q5_K's bit rj
                const uint sh = 4*(rj % 2);
                q0 = (q0 >> sh) & 0x0F0F0F0F;
                q1 = (q1 >> sh) & 0x0F0F0F0F;
                if (WT == MOE_I8_Q5_K) {
                    q0 |= ((rh0 >> (uint) rj) & 0x01010101) << 4;
                    q1 |= ((rh1 >> (uint) rj) & 0x01010101) << 4;
                }
            }
            threadgroup char * bw = b + MOE_I8_ACT + sg*1024 + 8*kc;
            *((threadgroup uint2 *) (bw + (m0     )*32)) = q0.xy;
            *((threadgroup uint2 *) (bw + (m0 +  8)*32)) = q0.zw;
            *((threadgroup uint2 *) (bw + (m0 + 16)*32)) = q1.xy;
            *((threadgroup uint2 *) (bw + (m0 + 24)*32)) = q1.zw;
        }
        if (KQ) {
            float2 sw;
            if (WT == MOE_I8_IQ4_XS) {
                const float d  = (float) as_type<half2>(rhd.x).x;
                const uint  ls = ((rhd.y >> (8*(rj/2) + 4*(rj%2))) & 0xF) | (((rhd.x >> (16 + 2*rj)) & 3) << 4);
                sw = float2(d*((float) ls - 32.0f), 0.0f);
            } else {
                sw = moe_i8_scale_min(rhd, rj);
            }
            ((threadgroup float2 *) (b + MOE_I8_ACT + MOE_I8_W + SA))[sg*32 + lane] = sw;
        } else {
            ((threadgroup half *) (b + MOE_I8_ACT + MOE_I8_W + SA))[sg*32 + lane] = rsw;
        }
        if (tid < NP) {
            ((threadgroup float *) (b + MOE_I8_ACT + MOE_I8_W))[tid] = rsa;
        }
    };

    typedef tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> ti8;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroup> mm;

    ti8 tA0((threadgroup int8_t *) smem, dextents<int32_t, 2>(32, 16));
    ti8 tW0((threadgroup int8_t *) (smem + MOE_I8_ACT), dextents<int32_t, 2>(32, 32));
    auto cI = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), int32_t>();

    float facc[4][16];
    FOR_UNROLL (short f = 0; f < 4; ++f) {
        FOR_UNROLL (short i = 0; i < 16; ++i) {
            facc[f][i] = 0.0f;
        }
    }

    // element 8h + 4c + e of a lane's 16x32 fragment: column x + 16h + e, row y + 8c
    const short x = 4*(lane & 1) + 8*((lane >> 3) & 1);
    const short y = ((lane >> 1) & 3) + 4*((lane >> 4) & 1);

    load(0);
    store(smem);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kb = 0; kb < args.nkb; ++kb) {
        threadgroup char * b = smem + (kb & 1)*BUF;
        if (kb + 1 < args.nkb) {
            load(kb + 1);
        }

        threadgroup const float * sa = (threadgroup const float *) (b + MOE_I8_ACT + MOE_I8_W);

        float4 w0v, w1v, m0v = 0.0f, m1v = 0.0f;
        if (KQ) {
            threadgroup const float2 * swk = (threadgroup const float2 *) (b + MOE_I8_ACT + MOE_I8_W + SA) + sg*32;
            FOR_UNROLL (short e = 0; e < 4; ++e) {
                const float2 p0 = swk[x + e];
                const float2 p1 = swk[x + 16 + e];
                w0v[e] = p0.x; m0v[e] = p0.y;
                w1v[e] = p1.x; m1v[e] = p1.y;
            }
        } else {
            threadgroup const half * sw = (threadgroup const half *) (b + MOE_I8_ACT + MOE_I8_W + SA) + sg*32;
            w0v = float4(*((threadgroup const half4 *) (sw + x)));
            w1v = float4(*((threadgroup const half4 *) (sw + x + 16)));
        }

        ti8 tW((threadgroup int8_t *) (b + MOE_I8_ACT + sg*1024), dextents<int32_t, 2>(32, 32));
        FOR_UNROLL (short f = 0; f < 4; ++f) {
            if (f < nf) {
                ti8 tA((threadgroup int8_t *) (b + f*16*32), dextents<int32_t, 2>(32, 16));
                mm.run(tA, tW, cI);
                const float a0 = sa[f*16 + y];
                const float a1 = sa[f*16 + y + 8];
                float s0 = 0.0f, s1 = 0.0f;
                if (MIN) {
                    s0 = a0*sa[NP + f*16 + y];
                    s1 = a1*sa[NP + f*16 + y + 8];
                }
                FOR_UNROLL (short i = 0; i < 16; ++i) {
                    const short h = i >> 3, c = (i >> 2) & 1, e = i & 3;
                    const float sc = (c ? a1 : a0)*(h ? w1v[e] : w0v[e]);
                    facc[f][i] = fma(float(cI[i]), sc, facc[f][i]);
                    if (MIN) {
                        facc[f][i] = fma(-(c ? s1 : s0), h ? m1v[e] : m0v[e], facc[f][i]);
                    }
                }
            }
        }

        if (kb + 1 < args.nkb) {
            store(smem + ((kb + 1) & 1)*BUF);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (GU) {
        // the gate simdgroups park their sums, the up simdgroups make silu(gate)*up and quantize it per 32 columns
        threadgroup float * gp = (threadgroup float *) smem;
        if (sg < 2) {
            FOR_UNROLL (short f = 0; f < 4; ++f) {
                if (f < nf) {
                    FOR_UNROLL (short i = 0; i < 16; ++i) {
                        const short h = i >> 3, c = (i >> 2) & 1, e = i & 3;
                        gp[((sg & 1)*NP + f*16 + y + 8*c)*32 + x + 16*h + e] = facc[f][i];
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg >= 2) {
            FOR_UNROLL (short f = 0; f < 4; ++f) {
                if (f < nf) {
                    FOR_UNROLL (short c = 0; c < 2; ++c) {
                        const int r = f*16 + y + 8*c;
                        float v[8];
                        float amax = 0.0f;
                        FOR_UNROLL (short h = 0; h < 2; ++h) {
                            FOR_UNROLL (short e = 0; e < 4; ++e) {
                                const float g = gp[((sg & 1)*NP + r)*32 + x + 16*h + e];
                                const float u = facc[f][8*h + 4*c + e];
                                v[4*h + e] = g/(1.0f + exp(-g))*u;
                                amax = max(amax, fabs(v[4*h + e]));
                            }
                        }
                        // the 4 lanes of a row
                        amax = max(amax, simd_shuffle_xor(amax, 1));
                        amax = max(amax, simd_shuffle_xor(amax, 8));
                        const float d  = amax/127.0f;
                        const float id = d > 0.0f ? 1.0f/d : 0.0f;
                        if (r < np) {
                            const int ent = first + r;
                            device char * o = dst + (uint64_t) ent*args.ne0 + tgpig.x*64 + (sg & 1)*32;
                            *((device char4 *) (o + x))      = char4(rint(float4(v[0], v[1], v[2], v[3])*id));
                            *((device char4 *) (o + x + 16)) = char4(rint(float4(v[4], v[5], v[6], v[7])*id));
                            if (x == 0) {
                                dst_s[(uint64_t) ent*(args.ne0/32) + tgpig.x*2 + (sg & 1)] = d;
                            }
                        }
                    }
                }
            }
        }
    } else {
        // the pair's dst row: entry id token*ne20 + slot of a contiguous [ne0][ne20][tokens] dst
        FOR_UNROLL (short f = 0; f < 4; ++f) {
            if (f < nf) {
                FOR_UNROLL (short c = 0; c < 2; ++c) {
                    const int r = f*16 + y + 8*c;
                    if (r < np) {
                        device float * orow = (device float *) dst + (uint64_t) ents[first + r]*args.ne0 + tgpig.x*128 + sg*32;
                        FOR_UNROLL (short h = 0; h < 2; ++h) {
                            *((device float4 *) (orow + x + 16*h)) = float4(facc[f][8*h + 4*c + 0], facc[f][8*h + 4*c + 1],
                                                                             facc[f][8*h + 4*c + 2], facc[f][8*h + 4*c + 3]);
                        }
                    }
                }
            }
        }
    }
}

// dense q8_0 mat-mul of a prompt on the int8 matrix units (ggml_metal_op_mul_mat_i8): the src1 rows quantized per 32
// values (kernel_moe_i8_in), the weights staged from the file layout (34-byte blocks, rows 4-byte aligned, an even number
// of blocks a row); threadgroup (x: 128 rows, simdgroup s rows 32 s; y: 64 tokens), as kernel_moe_i8's down pass
kernel void kernel_mul_mm_i8_q8_0(
        constant ggml_metal_kargs_mul_mm_i8 & args,
        device const char  * src0,
        device const char  * act,
        device const float * act_s,
        device       char  * dst,
        threadgroup  char  * smem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NP = MOE_I8_NP;

    const int t0 = tgpig.y*NP;
    const int np = min((int) NP, args.ne1 - t0);
    const int nf = (np + 15)/16;

    const short tid  = tiitg;
    const short lane = tiisg;
    const short sg   = sgitg;

    // staging: token row tid/2, 16 bytes at (tid % 2)*16, the scale of row tid < NP (clamped); weight row `lane` of the
    // simdgroup's 32
    const short ar    = tid/2;
    const bool  alive = ar < np;

    device const char  * pa = act + (uint64_t) (t0 + min((int) ar, np - 1))*args.ne00 + (tid % 2)*16;
    device const float * ps = act_s + (uint64_t) (t0 + min((int) tid, np - 1))*args.nkb;

    const int r0 = tgpig.x*128 + sg*32;
    const uint64_t wrow = (uint64_t) (r0 + lane)*args.nb01;

    uint4 ra = 0;
    uint4 rw0;
    uint4 rw1;
    float rsa = 0.0f;
    half  rsw;

    auto load = [&](int kb) {
        if (alive) {
            ra = *((device const uint4 *) (pa + kb*32));
        }
        // block kb: the half d, then the 32 values; odd blocks start 2 bytes into a word, even ones on a word
        const uint64_t off = wrow + (uint64_t) kb*34;
        device const uint * u = (device const uint *) (src0 + (off & ~(uint64_t) 3));
        if (off & 3) {
            rsw = as_type<half2>(u[0]).y;
            rw0 = uint4(u[1], u[2], u[3], u[4]);
            rw1 = uint4(u[5], u[6], u[7], u[8]);
        } else {
            const uint4 a = uint4(u[0], u[1], u[2], u[3]);
            const uint4 b = uint4(u[4], u[5], u[6], u[7]);
            const uint  c = u[8];
            rsw = as_type<half2>(a.x).x;
            rw0 = uint4((a.x >> 16) | (a.y << 16), (a.y >> 16) | (a.z << 16), (a.z >> 16) | (a.w << 16), (a.w >> 16) | (b.x << 16));
            rw1 = uint4((b.x >> 16) | (b.y << 16), (b.y >> 16) | (b.z << 16), (b.z >> 16) | (b.w << 16), (b.w >> 16) | (c   << 16));
        }
        if (tid < NP) {
            rsa = tid < np ? ps[kb] : 0.0f;
        }
    };

    auto store = [&](threadgroup char * b) {
        *((threadgroup uint4 *) (b + ar*32 + (tid % 2)*16)) = ra;
        *((threadgroup uint4 *) (b + MOE_I8_ACT + sg*1024 + lane*32))      = rw0;
        *((threadgroup uint4 *) (b + MOE_I8_ACT + sg*1024 + lane*32 + 16)) = rw1;
        ((threadgroup half *) (b + MOE_I8_ACT + MOE_I8_W + MOE_I8_SA))[sg*32 + lane] = rsw;
        if (tid < NP) {
            ((threadgroup float *) (b + MOE_I8_ACT + MOE_I8_W))[tid] = rsa;
        }
    };

    typedef tensor<threadgroup int8_t, dextents<int32_t, 2>, tensor_inline> ti8;

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(16, 32, 32, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply),
        execution_simdgroup> mm;

    ti8 tA0((threadgroup int8_t *) smem, dextents<int32_t, 2>(32, 16));
    ti8 tW0((threadgroup int8_t *) (smem + MOE_I8_ACT), dextents<int32_t, 2>(32, 32));
    auto cI = mm.template get_destination_cooperative_tensor<decltype(tA0), decltype(tW0), int32_t>();

    float facc[4][16];
    FOR_UNROLL (short f = 0; f < 4; ++f) {
        FOR_UNROLL (short i = 0; i < 16; ++i) {
            facc[f][i] = 0.0f;
        }
    }

    const short x = 4*(lane & 1) + 8*((lane >> 3) & 1);
    const short y = ((lane >> 1) & 3) + 4*((lane >> 4) & 1);

    load(0);
    store(smem);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int kb = 0; kb < args.nkb; ++kb) {
        threadgroup char * b = smem + (kb & 1)*MOE_I8_BUF;
        if (kb + 1 < args.nkb) {
            load(kb + 1);
        }

        threadgroup const half  * sw = (threadgroup const half  *) (b + MOE_I8_ACT + MOE_I8_W + MOE_I8_SA) + sg*32;
        threadgroup const float * sa = (threadgroup const float *) (b + MOE_I8_ACT + MOE_I8_W);

        const float4 w0v = float4(*((threadgroup const half4 *) (sw + x)));
        const float4 w1v = float4(*((threadgroup const half4 *) (sw + x + 16)));

        ti8 tW((threadgroup int8_t *) (b + MOE_I8_ACT + sg*1024), dextents<int32_t, 2>(32, 32));
        FOR_UNROLL (short f = 0; f < 4; ++f) {
            if (f < nf) {
                ti8 tA((threadgroup int8_t *) (b + f*16*32), dextents<int32_t, 2>(32, 16));
                mm.run(tA, tW, cI);
                const float a0 = sa[f*16 + y];
                const float a1 = sa[f*16 + y + 8];
                FOR_UNROLL (short i = 0; i < 16; ++i) {
                    const short h = i >> 3, c = (i >> 2) & 1, e = i & 3;
                    const float sc = (c ? a1 : a0)*(h ? w1v[e] : w0v[e]);
                    facc[f][i] = fma(float(cI[i]), sc, facc[f][i]);
                }
            }
        }

        if (kb + 1 < args.nkb) {
            store(smem + ((kb + 1) & 1)*MOE_I8_BUF);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    FOR_UNROLL (short f = 0; f < 4; ++f) {
        if (f < nf) {
            FOR_UNROLL (short c = 0; c < 2; ++c) {
                const int r = f*16 + y + 8*c;
                if (r < np) {
                    device float * orow = (device float *) (dst + (uint64_t) (t0 + r)*args.nb1) + r0;
                    FOR_UNROLL (short h = 0; h < 2; ++h) {
                        *((device float4 *) (orow + x + 16*h)) = float4(facc[f][8*h + 4*c + 0], facc[f][8*h + 4*c + 1],
                                                                         facc[f][8*h + 4*c + 2], facc[f][8*h + 4*c + 3]);
                    }
                }
            }
        }
    }
}

typedef decltype(kernel_moe_i8<true, MOE_I8_Q8_0>) kernel_moe_i8_t;

template [[host_name("kernel_moe_i8_gu")]]        kernel kernel_moe_i8_t kernel_moe_i8<true,  MOE_I8_Q8_0>;
template [[host_name("kernel_moe_i8_dn")]]        kernel kernel_moe_i8_t kernel_moe_i8<false, MOE_I8_Q8_0>;
template [[host_name("kernel_moe_i8_gu_q4_K")]]   kernel kernel_moe_i8_t kernel_moe_i8<true,  MOE_I8_Q4_K>;
template [[host_name("kernel_moe_i8_dn_q4_K")]]   kernel kernel_moe_i8_t kernel_moe_i8<false, MOE_I8_Q4_K>;
template [[host_name("kernel_moe_i8_gu_q5_K")]]   kernel kernel_moe_i8_t kernel_moe_i8<true,  MOE_I8_Q5_K>;
template [[host_name("kernel_moe_i8_dn_q5_K")]]   kernel kernel_moe_i8_t kernel_moe_i8<false, MOE_I8_Q5_K>;
template [[host_name("kernel_moe_i8_gu_iq4_xs")]] kernel kernel_moe_i8_t kernel_moe_i8<true,  MOE_I8_IQ4_XS>;
template [[host_name("kernel_moe_i8_dn_iq4_xs")]] kernel kernel_moe_i8_t kernel_moe_i8<false, MOE_I8_IQ4_XS>;

// kernel_moe_sp: few-row MoE expert passes after Splash's GGUF expert tiles (Splash, runtime/metal/kernels/shared/
// moe_gguf.metal and common/gguf_staged_tile.h, Apache License 2.0), reading the r32 k-quant tiles: a threadgroup takes
// one (expert, up to 16 pairs) tile of the sorted list and 32 weight rows (gate/up: the same rows of both, simdgroup
// parity the tensor; down: 64 rows, parity the half), its simdgroups split K in MOE_SP_KP parts. Each 64-input unit of a
// simdgroup's 32 rows is dequantized to a half stage, lane l row l, and multiplied with matmul2d(R, 32, 64) by the
// pass's rows: the gate/up pass takes all the step's token rows (at most R) and keeps the rows of its pairs, so it needs
// no gather (Splash's narrow steps), the down pass the tile's GLU rows, which the gate/up pass wrote in sorted order.
#define MOE_SP_Q6_K 4

// the bytes b0..b3 of q as the halves 1024 + b0 .. 1024 + b3, in order
static inline half4 mmid_sp_bytes(uint q) {
    const half4 t = as_type<half4>(uint2((q & 0x00FF00FF) | 0x64006400, ((q >> 8) & 0x00FF00FF) | 0x64006400));
    return t.xzyw;
}
#define MOE_SP_KS  32
#define MOE_SP_SST (MOE_SP_KS + 8)
// the activation stage of a simdgroup: R rows of a 64-input unit, padded
#define MOE_SP_AST (64 + 8)

// one tile of kernel_moe_sp on R-row matmuls (R at most the dispatch's rows, so the stages fit its threadgroup memory);
// CH: in kernel_moe_sp_ch, where the GLU rows pass between threadgroups of one dispatch, through coherent(device)
// pointers (the gate/up pass's stores and the down pass's loads)
template<bool GU, short WT, short R, short KP, bool CH = false>
static inline void moe_sp_tile(
        constant ggml_metal_kargs_moe_sp & args,
        device const char * htpe,
        device const char * hids,
        device const half * act,
        device const char * src0,
        device const char * src0b,
        device       char * dst,
        threadgroup  char * smem,
        threadgroup  half2 * lut,
        uint3  tgpig,
        ushort tiisg,
        ushort sgitg) {
    constexpr int   TB   = WT == MOE_I8_Q4_K ? GGML_METAL_R32_TILE_Q4_K : WT == MOE_I8_Q5_K ? GGML_METAL_R32_TILE_Q5_K :
                           WT == MOE_SP_Q6_K ? GGML_METAL_R32_TILE_Q6_K : GGML_METAL_R32_TILE_IQ4_XS;
    constexpr int   HEAD = WT == MOE_I8_Q5_K ? 5120 : 4096;
    constexpr short KS   = MOE_SP_KS;
    constexpr short SST  = MOE_SP_SST;

    device const uint32_t * tpe = (device const uint32_t *) htpe;

    const int ex    = (int) tpe[1 + 3*tgpig.z];
    const int first = (int) tpe[1 + 3*tgpig.z + 1];
    const int np    = (int) tpe[1 + 3*tgpig.z + 2];

    device const int32_t * ents = (device const int32_t *) hids;

    // gate/up: grid x = column tile + (ne0/32)*(threadgroup K part)
    const int   nct  = args.ne0/32;
    const short hf   = sgitg % 2;
    const int   pg   = GU ? (int) tgpig.x / nct : 0;
    const short part = sgitg / 2;
    const int   rg   = GU ? (int) tgpig.x % nct : (int) tgpig.x*2 + hf;
    const int   npt  = GU ? args.kpg*KP : KP;
    const int   pt   = GU ? pg*KP + part : part;

    device const char * w0 = (GU && hf ? src0b : src0) + (uint64_t) ex*args.nb02 + (uint64_t) rg*32*args.nb01;

    // lane r reads its row's 8 bytes of chunk kc where the tile lane of (r % 8, kc) holds them, at row slot r / 8
    const short r  = tiisg;
    const short m0 = r % 8;
    short off[4];
    FOR_UNROLL (short kc = 0; kc < 4; ++kc) {
        const short l = 8*(2*(m0/4) + kc/2) + 2*(m0%4) + kc%2;
        off[kc] = 32*l + 8*(r/8);
    }

    // a simdgroup's weight stage (32 rows) and activation stage (R rows of a unit)
    threadgroup half * st = (threadgroup half *) smem + sgitg*(32*SST + R*MOE_SP_AST);
    threadgroup half * sa = st + 32*SST;

    // K parts of 64-input units (two 32-input steps each: the low and the high nibbles of the unit's bytes)
    const int nu = args.ne00/64;
    const int u0 = nu*pt/npt;
    const int u1 = nu*(pt + 1)/npt;

    // the column tile (Splash's gguf_column_tile.h) for a tile of at most ncol pairs: each lane sums its row's
    // products with each pair's activations in registers, no stage and no matmul; the activation stage then holds
    // the pairs' rows (gate/up: their tokens')
    const bool col = np <= args.ncol;
    // gate/up: the tile's own token rows (gathered) for the column tile and for steps of more than R tokens, else all
    // the step's token rows (no gather; the routes' rows are kept)
    const bool gat = col || args.ne21 > R;

    device half * pa = (device half *) act + (GU ? 0 : (uint64_t) first*args.ne00);
    const int na = GU && !gat ? args.ne21 : np;

    auto tA = tensor(sa, dextents<int32_t, 2>(64, R), array<int, 2>({1, MOE_SP_AST}));
    auto tS = tensor(st, dextents<int32_t, 2>(KS, 32), array<int, 2>({1, SST}));

    // lane: activation row ar, NV 16-byte pieces from column ac of a unit; rows past the pass's are zeros
    constexpr short LPR = 32/R;
    constexpr short NV  = 64/LPR/8;
    const short ar = tiisg/LPR;
    const short ac = (tiisg%LPR)*(8*NV);
    const bool  av = ar < na;
    const int   arow = !av ? 0 : GU && gat ? ents[first + ar]/args.ne20 : ar;
    typedef typename metal::conditional<CH, device coherent(device) const uint4 *, device const uint4 *>::type act_t;
    act_t pav = (act_t) (pa + (uint64_t) arow*args.ne00 + ac);

    float cs[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    uint4 ra[NV];

    mpp::tensor_ops::matmul2d<
        mpp::tensor_ops::matmul2d_descriptor(R, 32, KS, false, true, false, mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate),
        execution_simdgroups<1>> mm;

    auto a0  = tA.template slice<KS, R>(0, 0);
    auto b0  = tS.template slice<KS, 32>(0, 0);
    auto acc = mm.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
    FOR_UNROLL (short i = 0; i < acc.get_capacity(); ++i) {
        acc[i] = 0.0f;
    }

    // a lane's bytes of a unit (sub-blocks 2*jp and 2*jp + 1 of super-block u/4): q4_K/q5_K: q the quant bytes (low
    // nibbles the first sub-block), qh q5_K's fifth bits, h the row's head; q6_K: q and q2 the low bits of the two
    // sub-blocks, qh their high bits, h.x their four scales, h.y d; iq4_xs: q.x and q.y the two sub-blocks' bytes, h.xy
    // the row's head. In a chunk kc of 8 bytes the q4_K/q5_K values are 8 kc .. 8 kc + 7; the q6_K bytes and the iq4_xs
    // low nibbles are 4 kc .. 4 kc + 3, then 16 + 4 kc .. (q6_K bytes 4-7, iq4_xs high nibbles)
    uint2 q[4];
    uint2 q2[4];
    uint2 qh[4];
    uint4 h = 0;

    auto load = [&](int u) {
        device const char * tl = w0 + (uint64_t) (u/4)*TB;
        const short jp = u%4;
        FOR_UNROLL (short kc = 0; kc < 4; ++kc) {
            if (WT == MOE_I8_Q4_K || WT == MOE_I8_Q5_K) {
                q[kc] = *((device const uint2 *) (tl + 1024*jp + off[kc]));
            }
            if (WT == MOE_I8_Q5_K) {
                qh[kc] = *((device const uint2 *) (tl + GGML_METAL_R32_KQ_QH + off[kc]));
            }
            if (WT == MOE_SP_Q6_K) {
                // sub-blocks j = 2 jp, 2 jp + 1: n = jp/2, groups 2 n and 2 n + 1
                q [kc] = *((device const uint2 *) (tl + 1024*(2*(jp/2)    ) + off[kc]));
                q2[kc] = *((device const uint2 *) (tl + 1024*(2*(jp/2) + 1) + off[kc]));
                qh[kc] = *((device const uint2 *) (tl + 4096 + 1024*(jp/2) + off[kc]));
            }
            if (WT == MOE_I8_IQ4_XS) {
                const short o = off[kc]/2; // 16 bytes a tile lane, 4 a row
                q[kc] = uint2(*((device const uint *) (tl + 512*(2*jp) + o)), *((device const uint *) (tl + 512*(2*jp + 1) + o)));
            }
        }
        if (WT == MOE_SP_Q6_K) {
            h.x = *((device const uint *) (tl + 6144 + 16*r + 8*(jp/2) + 4*(jp%2)));
            h.y = *((device const ushort *) (tl + 6656 + 2*r));
        } else if (WT == MOE_I8_IQ4_XS) {
            h.xy = *((device const uint2 *) (tl + 4096 + 8*r));
        } else {
            h = *((device const uint4 *) (tl + HEAD + 16*r));
        }
        FOR_UNROLL (short i = 0; i < NV; ++i) {
            ra[i] = av ? pav[u*8 + i] : uint4(0);
        }
    };

    if (u0 < u1) {
        load(u0);
    }

    for (int u = u0; u < u1; ++u) {
        const short  jp = u%4;
        const float2 dd = (float2) as_type<half2>(h.x);

        FOR_UNROLL (short i = 0; i < NV; ++i) {
            *((threadgroup uint4 *) (sa + ar*MOE_SP_AST + ac + 8*i)) = ra[i];
        }

        // the unit as two steps' values in registers, so the next unit's bytes load during both matmuls
        half4 v[2][8];
        if (WT == MOE_SP_Q6_K) {
            const float d  = (float) as_type<half2>(h.y).x;
            const char4 sc = as_type<char4>(h.x);
            const short sl = 4*(((2*jp)%4)/2);
            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                const short sh = 2*((2*jp + hh)%4);
                FOR_UNROLL (short kc = 0; kc < 4; ++kc) {
                    const uint2 ql = hh ? q2[kc] : q[kc];
                    FOR_UNROLL (short c = 0; c < 2; ++c) {
                        const uint b = (((c ? ql.y : ql.x) >> sl) & 0x0F0F0F0F) | ((((c ? qh[kc].y : qh[kc].x) >> sh) & 0x03030303) << 4);
                        v[hh][4*c + kc] = (mmid_sp_bytes(b) - 1056.0h)*(half) (d*(float) sc[2*hh + c]);
                    }
                }
            }
        } else if (WT == MOE_I8_IQ4_XS) {
            const float d   = (float) as_type<half2>(h.x).x;
            const uint  shs = h.x >> 16;
            FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                const short j  = 2*jp + hh;
                const int   ls = ((h.y >> 4*j) & 0xF) | (((shs >> 2*j) & 3) << 4);
                const half  dl = (half) (d*(ls - 32));
                FOR_UNROLL (short kc = 0; kc < 4; ++kc) {
                    const uchar4 b = as_type<uchar4>(hh ? q[kc].y : q[kc].x);
                    const half2 t0 = lut[b.x], t1 = lut[b.y], t2 = lut[b.z], t3 = lut[b.w];
                    v[hh][kc]     = dl*half4(t0.x, t1.x, t2.x, t3.x);
                    v[hh][4 + kc] = dl*half4(t0.y, t1.y, t2.y, t3.y);
                }
            }
        } else
        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            const uint2 sm = mmid_mm_scale_min_h(h, 2*jp + hh);
            // the quant bytes as halves 1024 + q without conversions, 1024 off exactly
            const half dl = (half) (dd.x*sm.x);
            const half ml = (half) (-dd.y*sm.y);
            FOR_UNROLL (short kc = 0; kc < 4; ++kc) {
                FOR_UNROLL (short c = 0; c < 2; ++c) {
                    uint x = ((c ? q[kc].y : q[kc].x) >> 4*hh) & 0x0F0F0F0F;
                    if (WT == MOE_I8_Q5_K) {
                        x |= (((c ? qh[kc].y : qh[kc].x) >> (2*jp + hh)) & 0x01010101) << 4;
                    }
                    v[hh][2*kc + c] = (mmid_sp_bytes(x) - 1024.0h)*dl + ml;
                }
            }
        }

        if (u + 1 < u1) {
            load(u + 1);
        }

        if (col) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (short a = 0; a < 4; ++a) {
                if (a < np) {
                    threadgroup const half4 * x = (threadgroup const half4 *) (sa + a*MOE_SP_AST);
                    float4 s4 = 0.0f;
                    FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
                        FOR_UNROLL (short i = 0; i < 8; ++i) {
                            s4 = fma(float4(v[hh][i]), float4(x[8*hh + i]), s4);
                        }
                    }
                    cs[a] += s4.x + s4.y + s4.z + s4.w;
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            continue;
        }

        FOR_UNROLL (short hh = 0; hh < 2; ++hh) {
            FOR_UNROLL (short i = 0; i < 8; ++i) {
                *((threadgroup half4 *) (st + r*SST + 4*i)) = v[hh][i];
            }

            simdgroup_barrier(mem_flags::mem_threadgroup);

            auto as = tA.template slice<KS, R>(hh*KS, 0);
            mm.run(as, b0, acc);

            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // the sums [R][32] in the simdgroup's stage, then the K parts added by the up simdgroup (gate/up) or the part-0
    // simdgroup of each half (down)
    threadgroup float * pk = (threadgroup float *) st;
    if (col) {
        FOR_UNROLL (short a = 0; a < 4; ++a) {
            if (a < np) {
                pk[a*32 + r] = cs[a];
            }
        }
    } else
    FOR_UNROLL (short i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) {
            continue;
        }
        const auto idx = acc.get_multidimensional_index(i);
        pk[idx[1]*32 + idx[0]] = acc[i];
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup const float * pk0 = (threadgroup const float *) smem;
    constexpr int PKS = (32*SST + R*MOE_SP_AST)/2; // floats between the simdgroups' stages
    static_assert(R*32*4 <= 32*SST*2, "the sums fit a stage");

    if (GU) {
        if (sgitg != 1) {
            return;
        }
        // the part's gate and up sums of each pair (kernel_moe_sp_glu adds the parts), or with one part the GLU rows
        for (int i = 0; i < np; ++i) {
            const int tok = gat ? i : ents[first + i]/args.ne20;
            float g = 0.0f;
            float v = 0.0f;
            FOR_UNROLL (short p = 0; p < KP; ++p) {
                g += pk0[(2*p    )*PKS + tok*32 + r];
                v += pk0[(2*p + 1)*PKS + tok*32 + r];
            }
            if (args.kpg == 1) {
                // one threadgroup K part: the GLU row directly
                const half o = (half) (g/(1.0f + exp(-g))*v);
                if (CH) {
                    ((device coherent(device) half *) dst)[(uint64_t) (first + i)*args.ne0 + rg*32 + r] = o;
                } else {
                    ((device half *) dst)[(uint64_t) (first + i)*args.ne0 + rg*32 + r] = o;
                }
            } else {
                device float * o = (device float *) dst + ((uint64_t) pg*args.nsrt + first + i)*2*args.ne0 + rg*32 + r;
                o[0]         = g;
                o[args.ne0]  = v;
            }
        }
    } else {
        if (part != 0) {
            return;
        }
        for (int i = 0; i < np; ++i) {
            const int p = ents[first + i];
            float s = 0.0f;
            FOR_UNROLL (short k = 0; k < KP; ++k) {
                s += pk0[(2*k + hf)*PKS + i*32 + r];
            }
            ((device float *) dst)[(uint64_t) p*args.ne0 + rg*32 + r] = s;
        }
    }
}

template<bool GU, short WT, short R, short KP>
kernel void kernel_moe_sp(
        constant ggml_metal_kargs_moe_sp & args,
        device const char * htpe,
        device const char * hids,
        device const half * act,
        device const char * src0,
        device const char * src0b,
        device       char * dst,
        threadgroup  char * smem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device const uint32_t * tpe = (device const uint32_t *) htpe;
    if (tgpig.z >= tpe[0]) {
        return;
    }

    // iq4_xs: the values of a quant byte's two nibbles, one threadgroup lookup instead of two indexed constant reads
    threadgroup half2 lut[WT == MOE_I8_IQ4_XS ? 256 : 1];
    if (WT == MOE_I8_IQ4_XS) {
        for (short i = 32*sgitg + tiisg; i < 256; i += 32*2*KP) {
            lut[i] = half2((half) kvalues_iq4nl_f[i & 0xF], (half) kvalues_iq4nl_f[i >> 4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // a tile of at most 8 pairs on 8-row matmuls (Splash's moe_live_rows): most tiles of 9-16-token steps
    if (R > 8 && (int) tpe[1 + 3*tgpig.z + 2] <= 8) {
        moe_sp_tile<GU, WT, 8, KP>(args, htpe, hids, act, src0, src0b, dst, smem, lut, tgpig, tiisg, sgitg);
    } else {
        moe_sp_tile<GU, WT, R, KP>(args, htpe, hids, act, src0, src0b, dst, smem, lut, tgpig, tiisg, sgitg);
    }
}

// the GLU rows of kernel_moe_sp's gate/up partial sums: silu(gate)*up of the parts added in order, as half
kernel void kernel_moe_sp_glu(
        constant ggml_metal_kargs_moe_sp_glu & args,
        device const float * src,
        device       half  * dst,
        uint   tgpig[[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort ntg  [[threads_per_threadgroup]]) {
    const int e = tgpig;
    for (int c = 4*tiitg; c < args.nf; c += 4*ntg) {
        float4 g = 0.0f;
        float4 v = 0.0f;
        for (int p = 0; p < args.kpg; ++p) {
            device const float * s = src + ((uint64_t) p*args.nsrt + e)*2*args.nf + c;
            g += *((device const float4 *) s);
            v += *((device const float4 *) (s + args.nf));
        }
        *((device half4 *) (dst + (uint64_t) e*args.nf + c)) = half4(g/(1.0f + exp(-g))*v);
    }
}

typedef decltype(kernel_moe_sp<true, MOE_I8_Q4_K, 8, 2>) kernel_moe_sp_t;

// kernel_moe_sp's gate/up and down passes in one dispatch (Splash 1.8.1's chained MoE passes, runtime/metal/kernels/
// shared/moe_gguf.metal, and 1.8.2's coherent intermediate, Apache License 2.0): the down threadgroups start beside the
// gate/up pass's tail instead of after a dependent dispatch. Threadgroup i < ngu*tiles runs gate/up column tile i % ngu
// of tile i / ngu; the rest run down column tile j % ndn of tile j / ndn. A tile's counters (zeroed by
// kernel_mul_mm_id_map0): the arrivals of its gate/up threadgroups, then a word per down column tile. The last gate/up
// arrival marks each word ready; a down threadgroup loads its word at most polls times and runs once it is ready, else
// marks it given up and returns, and the last arrival, which then finds that mark, runs the tile itself: every down
// tile runs once, after all of its tile's gate/up ones, and no threadgroup waits on another beyond its bounded loads.
// The GLU rows pass through coherent(device) stores and loads between device-scope fences
#define MOE_SP_CH_READY   1u
#define MOE_SP_CH_GIVENUP 2u
#define MOE_SP_CH_MAX_DN  64

template<short WG, short WD, short R, short KP>
kernel void kernel_moe_sp_ch(
        constant ggml_metal_kargs_moe_sp_ch & args,
        device       char * htpe,
        device const char * hids,
        device const half * act,
        device const char * src0g,
        device const char * src0u,
        device const char * src0d,
        device       char * glu,
        device       char * dst,
        threadgroup  char * smem [[threadgroup(0)]],
        uint   tgid [[threadgroup_position_in_grid]],
        ushort tiitg[[thread_index_in_threadgroup]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    device const uint32_t * tpe = (device const uint32_t *) htpe;
    const uint live = tpe[0];
    const uint ngu  = args.ngu;
    const uint ndn  = args.ndn;

    if (tgid >= (ngu + ndn)*live) {
        return;
    }

    threadgroup half2 lut[WG == MOE_I8_IQ4_XS || WD == MOE_I8_IQ4_XS ? 256 : 1];
    if (WG == MOE_I8_IQ4_XS || WD == MOE_I8_IQ4_XS) {
        for (short i = tiitg; i < 256; i += 32*2*KP) {
            lut[i] = half2((half) kvalues_iq4nl_f[i & 0xF], (half) kvalues_iq4nl_f[i >> 4]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup uint flag[1];
    threadgroup uint marks[MOE_SP_CH_MAX_DN];

    device atomic_uint * cnt = (device atomic_uint *) ((device uint32_t *) htpe + args.cnt);

    auto down = [&](uint x, uint y) {
        const uint3 g = uint3(x, 0, y);
        if (R > 8 && (int) tpe[1 + 3*y + 2] <= 8) {
            moe_sp_tile<false, WD, 8, KP, true>(args.dn, htpe, hids, (device const half *) glu, src0d, src0d, dst, smem, lut, g, tiisg, sgitg);
        } else {
            moe_sp_tile<false, WD, R, KP, true>(args.dn, htpe, hids, (device const half *) glu, src0d, src0d, dst, smem, lut, g, tiisg, sgitg);
        }
    };

    if (tgid < ngu*live) {
        const uint y = tgid/ngu;
        const uint3 g = uint3(tgid % ngu, 0, y);
        if (R > 8 && (int) tpe[1 + 3*y + 2] <= 8) {
            moe_sp_tile<true, WG, 8, KP, true>(args.gu, htpe, hids, act, src0g, src0u, glu, smem, lut, g, tiisg, sgitg);
        } else {
            moe_sp_tile<true, WG, R, KP, true>(args.gu, htpe, hids, act, src0g, src0u, glu, smem, lut, g, tiisg, sgitg);
        }

        device atomic_uint * tc = cnt + y*(1 + ndn);

        // this threadgroup's GLU stores, then its arrival; the last arrival takes the tile's down columns
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tiitg == 0) {
            flag[0] = atomic_fetch_add_explicit(tc, 1u, memory_order_relaxed) == ngu - 1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (!flag[0]) {
            return;
        }
        atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        if (tiitg < ndn) {
            marks[tiitg] = atomic_exchange_explicit(tc + 1 + tiitg, MOE_SP_CH_READY, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint x = 0; x < ndn; ++x) {
            if (marks[x] == MOE_SP_CH_GIVENUP) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                down(x, y);
            }
        }
        return;
    }

    const uint j = tgid - ngu*live;
    const uint y = j/ndn;
    const uint x = j%ndn;

    device atomic_uint * mark = cnt + y*(1 + ndn) + 1 + x;
    if (tiitg == 0) {
        bool ready = false;
        for (int p = 0; p < args.polls && !ready; ++p) {
            ready = atomic_load_explicit(mark, memory_order_relaxed) == MOE_SP_CH_READY;
        }
        flag[0] = ready || atomic_exchange_explicit(mark, MOE_SP_CH_GIVENUP, memory_order_relaxed) == MOE_SP_CH_READY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!flag[0]) {
        return;
    }
    atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
    down(x, y);
}

typedef decltype(kernel_moe_sp_ch<MOE_I8_Q4_K, MOE_I8_Q5_K, 8, 2>) kernel_moe_sp_ch_t;

#define MOE_SP_CH_INST2(TG, WG_, TD, WD_) \
template [[host_name("kernel_moe_sp_ch_" #TG "_" #TD "_8_2")]]  kernel kernel_moe_sp_ch_t kernel_moe_sp_ch<WG_, WD_, 8,  2>; \
template [[host_name("kernel_moe_sp_ch_" #TG "_" #TD "_16_2")]] kernel kernel_moe_sp_ch_t kernel_moe_sp_ch<WG_, WD_, 16, 2>;
#define MOE_SP_CH_INST(TG, WG_) \
MOE_SP_CH_INST2(TG, WG_, q4_K, MOE_I8_Q4_K) \
MOE_SP_CH_INST2(TG, WG_, q5_K, MOE_I8_Q5_K) \
MOE_SP_CH_INST2(TG, WG_, q6_K, MOE_SP_Q6_K) \
MOE_SP_CH_INST2(TG, WG_, iq4_xs, MOE_I8_IQ4_XS)


#define MOE_SP_INST(T, WT_) \
template [[host_name("kernel_moe_sp_gu_" #T "_8_1")]]  kernel kernel_moe_sp_t kernel_moe_sp<true,  WT_, 8,  1>; \
template [[host_name("kernel_moe_sp_gu_" #T "_16_1")]] kernel kernel_moe_sp_t kernel_moe_sp<true,  WT_, 16, 1>; \
template [[host_name("kernel_moe_sp_gu_" #T "_8_2")]]  kernel kernel_moe_sp_t kernel_moe_sp<true,  WT_, 8,  2>; \
template [[host_name("kernel_moe_sp_gu_" #T "_16_2")]] kernel kernel_moe_sp_t kernel_moe_sp<true,  WT_, 16, 2>; \
template [[host_name("kernel_moe_sp_gu_" #T "_8_4")]]  kernel kernel_moe_sp_t kernel_moe_sp<true,  WT_, 8,  4>; \
template [[host_name("kernel_moe_sp_gu_" #T "_16_4")]] kernel kernel_moe_sp_t kernel_moe_sp<true,  WT_, 16, 4>; \
template [[host_name("kernel_moe_sp_dn_" #T "_8_1")]]  kernel kernel_moe_sp_t kernel_moe_sp<false, WT_, 8,  1>; \
template [[host_name("kernel_moe_sp_dn_" #T "_16_1")]] kernel kernel_moe_sp_t kernel_moe_sp<false, WT_, 16, 1>; \
template [[host_name("kernel_moe_sp_dn_" #T "_8_2")]]  kernel kernel_moe_sp_t kernel_moe_sp<false, WT_, 8,  2>; \
template [[host_name("kernel_moe_sp_dn_" #T "_16_2")]] kernel kernel_moe_sp_t kernel_moe_sp<false, WT_, 16, 2>; \
template [[host_name("kernel_moe_sp_dn_" #T "_8_4")]]  kernel kernel_moe_sp_t kernel_moe_sp<false, WT_, 8,  4>; \
template [[host_name("kernel_moe_sp_dn_" #T "_16_4")]] kernel kernel_moe_sp_t kernel_moe_sp<false, WT_, 16, 4>;

MOE_SP_INST(q4_K, MOE_I8_Q4_K)
MOE_SP_INST(q5_K, MOE_I8_Q5_K)
MOE_SP_INST(q6_K, MOE_SP_Q6_K)
MOE_SP_INST(iq4_xs, MOE_I8_IQ4_XS)

MOE_SP_CH_INST(q4_K, MOE_I8_Q4_K)
MOE_SP_CH_INST(q5_K, MOE_I8_Q5_K)
MOE_SP_CH_INST(q6_K, MOE_SP_Q6_K)
MOE_SP_CH_INST(iq4_xs, MOE_I8_IQ4_XS)

#endif // GGML_METAL_HAS_TENSOR
