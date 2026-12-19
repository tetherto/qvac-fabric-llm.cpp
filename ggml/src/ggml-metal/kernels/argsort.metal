#include "common.h"

constant bool FC_topk_moe_with_norm [[function_constant(FC_TOPK_MOE + 0)]];
constant int  FC_topk_moe_n_expert  [[function_constant(FC_TOPK_MOE + 1)]];
constant int  FC_topk_moe_top_k     [[function_constant(FC_TOPK_MOE + 2)]];
constant int  FC_topk_moe_gating    [[function_constant(FC_TOPK_MOE + 3)]];
constant bool FC_topk_moe_pbias     [[function_constant(FC_TOPK_MOE + 4)]];
constant bool FC_topk_moe_cat       [[function_constant(FC_TOPK_MOE + 5)]];

constant int  FC_moe_reduce_n_expert_used [[function_constant(FC_MOE_REDUCE + 0)]];
constant bool FC_moe_reduce_shexp         [[function_constant(FC_MOE_REDUCE + 1)]];

// bitonic sort implementation following the CUDA kernels as reference
typedef void (argsort_t)(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_f32_i32(
        constant   ggml_metal_kargs_argsort & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup int32_t * shmem_i32 [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    // bitonic sort
    const int col = tpitg[0];
    const int ib  = tgpig[0] / args.ne01;

    const int i00 = ib*ntg.x;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    device const float * src0_row = (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);

    // initialize indices
    shmem_i32[col] = i00 + col;

    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int k = 2; k <= ntg.x; k *= 2) {
        for (int j = k / 2; j > 0; j /= 2) {
            int ixj = col ^ j;
            if (ixj > col) {
                if ((col & k) == 0) {
                    if (shmem_i32[col] >= args.ne00 ||
                       (shmem_i32[ixj] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                } else {
                    if (shmem_i32[ixj] >= args.ne00 ||
                       (shmem_i32[col] <  args.ne00 && (order == GGML_SORT_ORDER_ASC ?
                            src0_row[shmem_i32[col]] < src0_row[shmem_i32[ixj]] :
                            src0_row[shmem_i32[col]] > src0_row[shmem_i32[ixj]]))
                    ) {
                        SWAP(shmem_i32[col], shmem_i32[ixj]);
                    }
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const int64_t i0 = ib*args.top_k;

    // copy the result to dst without the padding
    if (i0 + col < args.ne0 && col < args.top_k) {
        dst += i0 + args.ne0*i01 + args.ne0*args.ne1*i02 + args.ne0*args.ne1*args.ne2*i03;

        dst[col] = shmem_i32[col];
    }
}

template [[host_name("kernel_argsort_f32_i32_asc")]]  kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_f32_i32_desc")]] kernel argsort_t kernel_argsort_f32_i32<GGML_SORT_ORDER_DESC>;

typedef void (argsort_merge_t)(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]);

template<ggml_sort_order order>
kernel void kernel_argsort_merge_f32_i32(
        constant   ggml_metal_kargs_argsort_merge & args,
        device const char    * src0,
        device const int32_t * tmp,
        device       int32_t * dst,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {

    const int im  = tgpig[0] / args.ne01;
    const int i01 = tgpig[0] % args.ne01;
    const int i02 = tgpig[1];
    const int i03 = tgpig[2];

    const int start = im * (2 * args.len);

    const int len0 = MIN(args.len, MAX(0, args.ne0 - (int)(start)));
    const int len1 = MIN(args.len, MAX(0, args.ne0 - (int)(start + args.len)));

    const int total = len0 + len1;

    device const int32_t * tmp0 = tmp + start
        + i01*args.ne0
        + i02*args.ne0*args.ne01
        + i03*args.ne0*args.ne01*args.ne02;

    device const int32_t * tmp1 = tmp0 + args.len;

    dst += start
        + i01*args.top_k
        + i02*args.top_k*args.ne01
        + i03*args.top_k*args.ne01*args.ne02;

    device const float * src0_row = (device const float *)(src0
        + args.nb01*i01
        + args.nb02*i02
        + args.nb03*i03);

    if (total == 0) {
        return;
    }

    const int chunk = (total + ntg.x - 1) / ntg.x;

    const int k0 = tpitg.x * chunk;
    const int k1 = MIN(MIN(k0 + chunk, total), args.top_k);

    if (k0 >= args.top_k) {
        return;
    }

    if (k0 >= total) {
        return;
    }

    int low  = k0 > len1 ? k0 - len1 : 0;
    int high = MIN(k0, len0);

    // binary-search partition (i, j) such that i + j = k
    while (low < high) {
        const int mid = (low + high) >> 1;

        const int32_t idx0 = tmp0[mid];
        const int32_t idx1 = tmp1[k0 - mid - 1];

        const float val0 = src0_row[idx0];
        const float val1 = src0_row[idx1];

        bool take_left;
        if (order == GGML_SORT_ORDER_ASC) {
            take_left = (val0 <= val1);
        } else {
            take_left = (val0 >= val1);
        }

        if (take_left) {
            low = mid + 1;
        } else {
            high = mid;
        }
    }

    int i = low;
    int j = k0 - i;

    // keep the merge fronts into registers
    int32_t idx0 = 0;
    float   val0 = 0.0f;
    if (i < len0) {
        idx0 = tmp0[i];
        val0 = src0_row[idx0];
    }

    int32_t idx1 = 0;
    float   val1 = 0.0f;
    if (j < len1) {
        idx1 = tmp1[j];
        val1 = src0_row[idx1];
    }

    for (int k = k0; k < k1; ++k) {
        int32_t out_idx;

        if (i >= len0) {
            while (k < k1) {
                dst[k++] = tmp1[j++];
            }
            break;
        } else if (j >= len1) {
            while (k < k1) {
                dst[k++] = tmp0[i++];
            }
            break;
        } else {
            bool take_left;

            if (order == GGML_SORT_ORDER_ASC) {
                take_left = (val0 <= val1);
            } else {
                take_left = (val0 >= val1);
            }

            if (take_left) {
                out_idx = idx0;
                ++i;
                if (i < len0) {
                    idx0 = tmp0[i];
                    val0 = src0_row[idx0];
                }
            } else {
                out_idx = idx1;
                ++j;
                if (j < len1) {
                    idx1 = tmp1[j];
                    val1 = src0_row[idx1];
                }
            }
        }

        dst[k] = out_idx;
    }
}

template [[host_name("kernel_argsort_merge_f32_i32_asc")]]  kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_ASC>;
template [[host_name("kernel_argsort_merge_f32_i32_desc")]] kernel argsort_merge_t kernel_argsort_merge_f32_i32<GGML_SORT_ORDER_DESC>;

static inline uint ggml_top_k_f2ui(float x) {
    uint y = as_type<uint>(x);
    if ((y & 0x80000000u) != 0u) {
        y ^= 0xFFFFFFFFu; // negative floats: flip all bits
    } else {
        y |= 0x80000000u; // positive floats: set the sign bit
    }
    return y;
}

// the columns of a row segment starting at base
struct ggml_top_k_row {
    device const float * row;
    uint base;

    uint    key   (uint i) const { return ggml_top_k_f2ui(row[base + i]); }
    int32_t column(uint i) const { return (int32_t) (base + i); }
};

// candidate columns of a row, picked by the chunk pass of the chunked top-k
struct ggml_top_k_candidates {
    device const float   * row;
    device const int32_t * cand;

    uint    key   (uint i) const { return ggml_top_k_f2ui(row[cand[i]]); }
    int32_t column(uint i) const { return cand[i]; }
};

template<typename Src, bool col_order>
inline void ggml_top_k_radix_select(
        Src src,
        uint ncols,
        uint top_k,
        device int32_t * dst_row,
        threadgroup atomic_uint * histo,
        threadgroup        uint * sh_bucket,
        threadgroup        uint * sh_above,
        uint tid,
        uint ntg_x) {
    uint prefix  = 0;     // fixed high bits of the threshold key
    uint desired = top_k; // count still needed from the candidate range

    for (int shift = 24; shift >= 0; shift -= 8) {
        for (uint i = tid; i < 256; i += ntg_x) {
            atomic_store_explicit(&histo[i], 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint hi_mask   = (shift + 8 >= 32) ? 0u : (0xFFFFFFFFu << uint(shift + 8));
        const uint prefix_hi = prefix & hi_mask;

        for (uint i = tid; i < ncols; i += ntg_x) {
            const uint key = src.key(i);
            if ((key & hi_mask) == prefix_hi) {
                atomic_fetch_add_explicit(&histo[(key >> uint(shift)) & 0xFFu], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // top-down scan for the bucket holding the k-th value: each lane of the first
        // simdgroup sums 8 bins, the lane whose range reaches desired scans its own bins
        if (tid < 32) {
            const uint top = 255 - 8*tid;

            uint c[8];
            uint sum = 0;
            for (uint j = 0; j < 8; ++j) {
                c[j] = atomic_load_explicit(&histo[top - j], memory_order_relaxed);
                sum += c[j];
            }
            uint acc = simd_prefix_exclusive_sum(sum);

            const simd_vote::vote_t hit = simd_vote::vote_t(simd_ballot(acc + sum >= desired));
            if (tid == (uint) ctz(hit)) {
                uint b = top;
                for (uint j = 0; j < 8; ++j) {
                    if (acc + c[j] >= desired) {
                        b = top - j;
                        break;
                    }
                    acc += c[j];
                }
                *sh_bucket = b;
                *sh_above  = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix  |= *sh_bucket << uint(shift);
        desired -= *sh_above;

        // ensure every thread has consumed sh_bucket/sh_above before the next pass
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // deterministic compaction: rank the kept elements by column order, so the
    // result does not depend on the thread scheduling
    const uint threshold = prefix;

    // each warp scans a contiguous chunk of the row, and the lanes of the warp
    // interleave within the chunk with stride 32 to keep the accesses coalesced
    const uint lane  = tid & 31u;
    const uint wg    = tid >> 5u;
    const uint nw    = ntg_x >> 5u;
    const uint wlo   = wg*((ncols + nw - 1) / nw);
    const uint whi   = MIN(wlo + (ncols + nw - 1) / nw, ncols);
    const uint wlen  = wlo < whi ? whi - wlo : 0;
    const uint nstep = (wlen + 31) >> 5;

    uint ca = 0; // elements above the threshold in this lane's substream
    uint ct = 0; // elements tied with the threshold in this lane's substream
    for (uint i = wlo + lane; i < whi; i += 32u) {
        const uint key = src.key(i);
        ca += (key >  threshold) ? 1u : 0u;
        ct += (key == threshold) ? 1u : 0u;
    }

    // per-warp totals into the now unused histogram, so that the first warp can
    // compute the exclusive base of each warp with a scan across its lanes
    const uint wca = simd_sum(ca);
    const uint wct = simd_sum(ct);
    if (lane == 0) {
        atomic_store_explicit(&histo[wg],      wca, memory_order_relaxed);
        atomic_store_explicit(&histo[32 + wg], wct, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 32) {
        const bool valid = tid < nw;
        const uint sa = valid ? atomic_load_explicit(&histo[tid],      memory_order_relaxed) : 0u;
        const uint st = valid ? atomic_load_explicit(&histo[32 + tid], memory_order_relaxed) : 0u;
        const uint ea = simd_prefix_exclusive_sum(sa);
        const uint et = simd_prefix_exclusive_sum(st);
        if (valid) {
            atomic_store_explicit(&histo[tid],      ea, memory_order_relaxed);
            atomic_store_explicit(&histo[32 + tid], et, memory_order_relaxed);
        }
        const uint ta = simd_sum(sa);
        const uint tt = simd_sum(st);
        if (tid == 0) {
            *sh_bucket = ta; // total above the threshold
            *sh_above  = tt; // total tied with the threshold
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint above_total = *sh_bucket;
    const uint tie_total   = *sh_above;
    const uint base_wa = atomic_load_explicit(&histo[wg],      memory_order_relaxed);
    const uint base_wt = above_total + atomic_load_explicit(&histo[32 + wg], memory_order_relaxed);

    // the lanes write their kept elements at lane-major ranks, which does not
    // depend on the thread scheduling. with more tied candidates than remaining
    // slots, the ties are instead ranked in column order with a per-step
    // cross-lane scan, so that the lowest tied indices are the ones kept
    const uint excl_a = simd_prefix_exclusive_sum(ca);
    const uint excl_t = simd_prefix_exclusive_sum(ct);

    if (col_order) {
        const uint n_free  = top_k - above_total;
        const uint prior_t = base_wt - above_total;
        const uint base_wk = base_wa + MIN(prior_t, n_free);

        uint tt = 0;
        uint nk = 0;
        for (uint s = 0; s < nstep; ++s) {
            const uint i    = wlo + 32u*s + lane;
            const bool ok   = i < whi;
            const uint key  = ok ? src.key(i) : 0u;
            const bool a    = ok && key >  threshold;
            const bool t    = ok && key == threshold;
            const uint post = prior_t + tt + simd_prefix_exclusive_sum((uint) t);
            const bool keep = a || (t && post < n_free);
            const uint pos  = base_wk + nk + simd_prefix_exclusive_sum((uint) keep);
            if (keep) {
                dst_row[pos] = src.column(i);
            }
            tt += simd_sum((uint) t);
            nk += simd_sum((uint) keep);
        }
    } else if (tie_total <= top_k - above_total) {
        uint na = 0;
        uint nt = 0;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            const uint key = src.key(i);
            if (key > threshold) {
                dst_row[base_wa + excl_a + na] = src.column(i);
                ++na;
            } else if (key == threshold) {
                dst_row[base_wt + excl_t + nt] = src.column(i);
                ++nt;
            }
        }
    } else {
        uint na = 0;
        for (uint i = wlo + lane; i < whi; i += 32u) {
            if (src.key(i) > threshold) {
                dst_row[base_wa + excl_a + na] = src.column(i);
                ++na;
            }
        }

        uint tt = 0; // tied elements in the earlier steps of this warp
        for (uint s = 0; s < nstep; ++s) {
            const uint i   = wlo + 32u*s + lane;
            const bool ok  = i < whi;
            const bool t   = ok && src.key(i) == threshold;
            const uint pos = base_wt + tt + simd_prefix_exclusive_sum((uint) t);
            if (t && pos < top_k) {
                dst_row[pos] = src.column(i);
            }
            tt += simd_sum((uint) t);
        }
    }
}

inline device const float * ggml_top_k_src_row(constant ggml_metal_kargs_top_k & args, device const char * src0, uint i01, uint i02, uint i03) {
    return (device const float *) (src0 + args.nb01*i01 + args.nb02*i02 + args.nb03*i03);
}

inline uint ggml_top_k_row_index(constant ggml_metal_kargs_top_k & args, uint i01, uint i02, uint i03) {
    return i01 + args.ne01*i02 + args.ne01*args.ne02*i03;
}

kernel void kernel_top_k_f32_i32(
        constant   ggml_metal_kargs_top_k & args,
        device   const char * src0,
        device      int32_t * dst,
        threadgroup atomic_uint * histo     [[threadgroup(0)]],
        threadgroup        uint * sh_bucket [[threadgroup(1)]],
        threadgroup        uint * sh_above  [[threadgroup(2)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const ggml_top_k_row src = { ggml_top_k_src_row(args, src0, tgpig[0], tgpig[1], tgpig[2]), 0 };

    device int32_t * dst_row = dst + args.top_k*ggml_top_k_row_index(args, tgpig[0], tgpig[1], tgpig[2]);

    ggml_top_k_radix_select<ggml_top_k_row, false>(src, args.ne00, args.top_k, dst_row, histo, sh_bucket, sh_above, tpitg.x, ntg.x);
}

// chunked top-k, pass 1: the top_k columns of each chunk of a row (the last chunk also takes the remainder)
kernel void kernel_top_k_chunk_f32_i32(
        constant   ggml_metal_kargs_top_k & args,
        device   const char * src0,
        device      int32_t * cand,
        threadgroup atomic_uint * histo     [[threadgroup(0)]],
        threadgroup        uint * sh_bucket [[threadgroup(1)]],
        threadgroup        uint * sh_above  [[threadgroup(2)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const uint chunk = tgpig[0] % args.n_chunks;
    const uint i01   = tgpig[0] / args.n_chunks;

    const uint c0 = chunk*args.chunk;
    const uint n  = chunk == uint(args.n_chunks - 1) ? args.ne00 - c0 : args.chunk;

    const ggml_top_k_row src = { ggml_top_k_src_row(args, src0, i01, tgpig[1], tgpig[2]), c0 };

    device int32_t * cand_row = cand + args.top_k*(chunk + args.n_chunks*ggml_top_k_row_index(args, i01, tgpig[1], tgpig[2]));

    ggml_top_k_radix_select<ggml_top_k_row, true>(src, n, args.top_k, cand_row, histo, sh_bucket, sh_above, tpitg.x, ntg.x);
}

// chunked top-k, pass 2: the top_k columns of a row among the n_chunks*top_k candidates of pass 1
kernel void kernel_top_k_merge_chunks_f32_i32(
        constant   ggml_metal_kargs_top_k & args,
        device   const char * src0,
        device      int32_t * dst,
        device const int32_t * cand,
        threadgroup atomic_uint * histo     [[threadgroup(0)]],
        threadgroup        uint * sh_bucket [[threadgroup(1)]],
        threadgroup        uint * sh_above  [[threadgroup(2)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const uint row = ggml_top_k_row_index(args, tgpig[0], tgpig[1], tgpig[2]);
    const uint n   = args.n_chunks*args.top_k;

    const ggml_top_k_candidates src = { ggml_top_k_src_row(args, src0, tgpig[0], tgpig[1], tgpig[2]), cand + n*row };

    ggml_top_k_radix_select<ggml_top_k_candidates, false>(src, n, args.top_k, dst + args.top_k*row, histo, sh_bucket, sh_above, tpitg.x, ntg.x);
}

// fused SOFT_MAX or sqrt(softplus) + top-k + GET_ROWS (+ optional norm/scale) for MoE routing.
// One SIMDgroup handles one token row; n_expert is limited to 1024 by the host.
// FC_topk_moe_cat: the ids are written into CONCAT(ids, extra) along the slots, extra holding one more id per row
// (the shared expert slot of build_moe_ffn's extra ids)
kernel void kernel_topk_moe_f32(
        constant   ggml_metal_kargs_topk_moe & args,
        device const char * src0,
        device       float * weights,
        device      int32_t * ids,
        device const float * probs_bias,
        device const int32_t * extra,
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiisg[[thread_index_in_simdgroup]]) {
    const int row = (int) tgpig.x;
    if (row >= args.ne01) {
        return;
    }

    const int n_expert   = FC_topk_moe_n_expert;
    const int top_k      = FC_topk_moe_top_k;
    const int lane       = (int) tiisg;
    const int n_per_lane = (n_expert + 31) / 32;

    device const float * logits_row = (device const float *) (src0 + row * args.nb01);
    device       float * weights_row = weights + row * top_k;
    device      int32_t * ids_row   = ids + row * (args.nb1_ids / sizeof(int32_t));

    if (FC_topk_moe_cat && lane == 0) {
        ids_row[top_k] = extra[row];
    }

    // up to 256 experts and a top 32 in registers: the arrays of the general path below are indexed by the selected expert
    // and by k, values only known at run time, which puts them in thread memory. here every index is a compile-time one,
    // and the k-th output weight stays on lane k. same operations in the same order as the general path. normalized
    // weights only: without the norm the softmax cases of test-backend-ops TOPK_MOE failed on this path (not understood),
    // so those keep the general path
    if (n_expert <= 256 && top_k <= 32 && FC_topk_moe_with_norm) {
        constexpr int NPL = 8;

        float w8[NPL];
        FOR_UNROLL (int i = 0; i < NPL; ++i) {
            const int e = lane + 32*i;
            const float v = e < n_expert ? logits_row[e] : -INFINITY;
            w8[i] = e < n_expert && isnan(v) ? -FLT_MAX : v;
        }

        if (FC_topk_moe_gating == 1) {
            FOR_UNROLL (int i = 0; i < NPL; ++i) {
                const float v = w8[i];
                w8[i] = sqrt(v > 20.0f ? v : log(1.0f + exp(v)));
            }
        } else if (FC_topk_moe_gating == 2) {
            FOR_UNROLL (int i = 0; i < NPL; ++i) {
                w8[i] = 1.0f / (1.0f + exp(-w8[i]));
            }
        } else {
            float max_val = -INFINITY;
            FOR_UNROLL (int i = 0; i < NPL; ++i) {
                max_val = max(max_val, w8[i]);
            }
            max_val = simd_max(max_val);

            float sum_val = 0.0f;
            FOR_UNROLL (int i = 0; i < NPL; ++i) {
                w8[i] = exp(w8[i] - max_val);
                sum_val += w8[i];
            }
            sum_val = simd_sum(sum_val);

            const float inv_sum = 1.0f / sum_val;
            FOR_UNROLL (int i = 0; i < NPL; ++i) {
                w8[i] *= inv_sum;
            }
        }

        // the ranking keys add the selection bias, the output weights stay unbiased
        float s8[NPL];
        FOR_UNROLL (int i = 0; i < NPL; ++i) {
            const int e = lane + 32*i;
            s8[i] = e >= n_expert ? -INFINITY : FC_topk_moe_pbias ? w8[i] + probs_bias[e] : w8[i];
        }

        float my_w   = 0.0f;
        float wt_sum = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            float best_val    = -INFINITY;
            float best_key    = -INFINITY;
            int   best_expert = -1;

            FOR_UNROLL (int i = 0; i < NPL; ++i) {
                const int e = lane + 32*i;
                if (e < n_expert && (s8[i] > best_key || (s8[i] == best_key && e < best_expert))) {
                    best_val    = w8[i];
                    best_key    = s8[i];
                    best_expert = e;
                }
            }

            FOR_UNROLL (int mask = 16; mask > 0; mask >>= 1) {
                const float val    = simd_shuffle_xor(best_val, mask);
                const float key    = simd_shuffle_xor(best_key, mask);
                const int   expert = simd_shuffle_xor(best_expert, mask);
                if (key > best_key || (key == best_key && expert < best_expert)) {
                    best_val    = val;
                    best_key    = key;
                    best_expert = expert;
                }
            }

            // every lane holds the winner now; its owner drops it and adds it to the norm, as the general path
            FOR_UNROLL (int i = 0; i < NPL; ++i) {
                if (lane + 32*i == best_expert) {
                    s8[i] = -INFINITY;
                    if (FC_topk_moe_with_norm) {
                        wt_sum += best_val;
                    }
                }
            }

            if (k == lane) {
                my_w       = best_val;
                ids_row[k] = best_expert;
            }
        }

        if (FC_topk_moe_with_norm) {
            wt_sum = simd_sum(wt_sum);
            wt_sum = max(wt_sum, args.clamp) + args.bias;
            my_w *= 1.0f / wt_sum;
        }

        if (lane < top_k) {
            weights_row[lane] = my_w * args.scale;
        }

        return;
    }

    float wt[32];
    float output_weights[32];
    FOR_UNROLL (int i = 0; i < 32; ++i) {
        wt[i]            = -INFINITY;
        output_weights[i] = 0.0f;
    }

    for (int i = lane; i < n_expert; i += 32) {
        const float v = logits_row[i];
        wt[i / 32] = isnan(v) ? -FLT_MAX : v;
    }

    if (FC_topk_moe_gating == 1) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const float v = wt[i];
            wt[i] = sqrt(v > 20.0f ? v : log(1.0f + exp(v)));
        }
    } else if (FC_topk_moe_gating == 2) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = 1.0f / (1.0f + exp(-wt[i]));
        }
    } else {
        // softmax over the expert logits
        float max_val = -INFINITY;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            max_val = max(max_val, wt[i]);
        }
        max_val = simd_max(max_val);

        float sum_val = 0.0f;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] = exp(wt[i] - max_val);
            sum_val += wt[i];
        }
        sum_val = simd_sum(sum_val);

        const float inv_sum = 1.0f / sum_val;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            wt[i] *= inv_sum;
        }
    }

    // the ranking keys add the selection bias, the output weights stay unbiased
    float sel[32];
    if (FC_topk_moe_pbias) {
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int expert = lane + i * 32;
            sel[i] = expert < n_expert ? wt[i] + probs_bias[expert] : -INFINITY;
        }
    }

    float wt_sum = 0.0f;

    for (int k = 0; k < top_k; ++k) {
        float best_val  = -INFINITY;
        float best_key  = -INFINITY;
        int   best_expert = -1;

        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            const int   expert = lane + i * 32;
            const float key    = FC_topk_moe_pbias ? sel[i] : wt[i];
            if (expert < n_expert && (key > best_key || (key == best_key && expert < best_expert))) {
                best_val    = wt[i];
                best_key    = key;
                best_expert = expert;
            }
        }

        FOR_UNROLL (int mask = 16; mask > 0; mask >>= 1) {
            const float val    = simd_shuffle_xor(best_val, mask);
            const float key    = simd_shuffle_xor(best_key, mask);
            const int   expert = simd_shuffle_xor(best_expert, mask);
            if (key > best_key || (key == best_key && expert < best_expert)) {
                best_val    = val;
                best_key    = key;
                best_expert = expert;
            }
        }

        if ((best_expert & 31) == lane) {
            wt[best_expert / 32] = -INFINITY;
            if (FC_topk_moe_pbias) {
                sel[best_expert / 32] = -INFINITY;
            }
        }

        if ((k & 31) == lane) {
            output_weights[k / 32] = best_val;
        }

        if ((best_expert & 31) == lane) {
            ids_row[k] = best_expert;
            if (FC_topk_moe_with_norm) {
                wt_sum += best_val;
            }
        }
    }

    if (FC_topk_moe_with_norm) {
        wt_sum = simd_sum(wt_sum);
        wt_sum = max(wt_sum, args.clamp) + args.bias;
        const float inv = 1.0f / wt_sum;
        FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
            output_weights[i] *= inv;
        }
    }

    FOR_UNROLL (int i = 0; i < n_per_lane; ++i) {
        const int idx = i * 32 + lane;
        if (idx < top_k) {
            weights_row[idx] = output_weights[i] * args.scale;
        }
    }
}

// fused MoE expert weighting + reduction: weighted = sum(experts[e] * weights[e]).
// The host guarantees all tensors are contiguous F32.
// FC_moe_reduce_shexp: + sh*sigmoid(dot(w_sh, x_sh)), a gated shared expert added to the sum as GGML_METAL_FUSION_SHEXP_GATE
// does it (the same operations in the same order), so the two fusions run as one kernel
kernel void kernel_moe_reduce_f32(
        constant   ggml_metal_kargs_moe_reduce & args,
        device const float * experts,
        device const float * weights,
        device       float * dst,
        device const char  * w_sh,
        device const char  * x_sh,
        device const char  * sh,
        threadgroup  float * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort3 tpitg[[thread_position_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3   ntg[[threads_per_threadgroup]]) {
    const int64_t token = tgpig.x;
    const int64_t col   = (int64_t) tgpig.y * ntg.x + tpitg.x;

    // the token's shared expert gate: every threadgroup of the token makes it, before any thread leaves
    float g = 0.0f;
    if (FC_moe_reduce_shexp) {
        device const float4 * w4 = (device const float4 *) w_sh;
        device const float4 * x4 = (device const float4 *) (x_sh + token*args.nbx1);

        float s = 0.0f;
        for (int i = tpitg.x; i < args.K/4; i += ntg.x) {
            s += dot(w4[i], x4[i]);
        }
        s = simd_sum(s);
        if (tiisg == 0) {
            shmem[sgitg] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            s = tiisg < ntg.x/N_SIMDWIDTH ? shmem[tiisg] : 0.0f;
            s = simd_sum(s);
            if (tiisg == 0) {
                shmem[0] = s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        g = 1 / (1 + exp(-shmem[0]));
    }

    if (token >= args.ne02 || col >= args.ne00) {
        return;
    }

    const int n_expert_used = FC_moe_reduce_n_expert_used;

    const int64_t base = token * (int64_t) (args.nb02/sizeof(float)) + col;
    float sum = 0.0f;
    FOR_UNROLL (int e = 0; e < n_expert_used; ++e) {
        sum += experts[base + e * args.ne00] * weights[token * n_expert_used + e];
    }
    if (FC_moe_reduce_shexp) {
        sum = sum + ((device const float *) (sh + token*args.nbs1))[col]*g;
    }
    dst[token * args.ne00 + col] = sum;
}

// ggml_top_k_rows_sel: the list of ggml_top_k_rows (n_group == 1) of the n_top largest scores of each row, ties to the
// lower pick, without a top_k pass or a sort. one threadgroup per row; thread t holds the keys of picks t + j*ntg (in
// registers for j < TKR_SEL_REG). a radix select over the bits in which the live keys differ (11 bits a pass, a
// threadgroup histogram) finds the n_top-th largest key and how many of its ties to take; the place of a pick in index
// order is the count of picks in the chunks before it, in the simdgroups before it in its chunk, and in its simdgroup
#define TKR_SEL_REG 16

static inline uint tkr_sel_key(float s) {
    const uint u = as_type<uint>(s);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

kernel void kernel_top_k_rows_sel(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst,
        threadgroup  uint * shmem [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int i1  = tgpig.x;
    const int i2  = tgpig.y;
    const int i3  = tgpig.z;
    const int ntg = ntg3.x;
    const int nsg = (ntg + 31)/32;

    const int  n_pick = args.n_pick;
    const int  n_blk  = args.n_blk;
    const uint n_top  = (uint) args.n_top;
    const int  per    = (n_pick + ntg - 1)/ntg; // chunks of ntg picks, at most OP_TOP_K_ROWS_SEL_CHUNKS

    device const float * s = (device const float *) (score + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3);

    threadgroup uint * hist = shmem;                                    // [2048] the histogram of a pass
    threadgroup uint * tot  = shmem + 2048;                             // [32] simdgroup totals, then their prefix
    threadgroup uint * res  = tot + 32;                                 // [3] the bin of a pass, its remainder, whole
    threadgroup uint * cgt  = res + 3;                                  // [per*nsg] picks above T a (chunk, simdgroup)
    threadgroup uint * ceq  = cgt + OP_TOP_K_ROWS_SEL_CHUNKS*32;        // [per*nsg] keys equal to T

    uint kr[TKR_SEL_REG];
    FOR_UNROLL (int j = 0; j < TKR_SEL_REG; ++j) {
        const int p = tiitg + j*ntg;
        kr[j] = j < per && p < n_pick ? tkr_sel_key(s[p]) : 0;
    }

    // the live keys (above -inf): their count, min and max. keys of absent picks are 0, below every live key
    const uint k_dead = tkr_sel_key(-INFINITY);
    uint n_live = 0;
    uint kmin   = 0xffffffffu;
    uint kmax   = 0;
    auto live_stats = [&](uint k) {
        if (k > k_dead) {
            ++n_live;
            kmin = min(kmin, k);
            kmax = max(kmax, k);
        }
    };
    FOR_UNROLL (int j = 0; j < TKR_SEL_REG; ++j) {
        live_stats(kr[j]);
    }
    for (int j = TKR_SEL_REG; j < per; ++j) {
        const int p = tiitg + j*ntg;
        if (p < n_pick) {
            live_stats(tkr_sel_key(s[p]));
        }
    }
    n_live = simd_sum(n_live);
    kmin   = simd_min(kmin);
    kmax   = simd_max(kmax);
    if (tiisg == 0) {
        hist[sgitg]      = n_live;
        hist[32 + sgitg] = kmin;
        hist[64 + sgitg] = kmax;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
        const uint x = tiisg < nsg ? hist[tiisg]      : 0;
        const uint y = tiisg < nsg ? hist[32 + tiisg] : 0xffffffffu;
        const uint z = tiisg < nsg ? hist[64 + tiisg] : 0;
        n_live = simd_sum(x);
        kmin   = simd_min(y);
        kmax   = simd_max(z);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // T: the n_top-th largest key, need: how many keys equal to T the picks take. with low_bits > 0 a key is compared
    // by its bits above low_bits only (the select stopped at a bin that is taken whole)
    uint T;
    uint need;
    int  low_bits = 0;
    if (n_live <= n_top) {
        // every live pick, then the dead ones from the lowest
        T    = k_dead;
        need = n_top - n_live;
    } else {
        // the live keys share the bits above hb
        const uint diff = kmin ^ kmax;
        int  hb     = diff == 0 ? -1 : 31 - (int) clz(diff);
        low_bits = 0;
        uint pmask  = hb < 0 ? 0xffffffffu : hb == 31 ? 0u : ~((2u << hb) - 1u);
        uint prefix = kmin & pmask;
        need = n_top;
        while (hb >= 0) {
            const int  nbits = min(hb + 1, 11);
            const int  shift = hb + 1 - nbits;
            const int  nb    = 1 << nbits;
            const uint bmask = (uint) nb - 1;

            for (int b = tiitg; b < nb; b += ntg) {
                hist[b] = 0;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            auto add = [&](uint k) {
                if ((k & pmask) == prefix) {
                    atomic_fetch_add_explicit((threadgroup atomic_uint *) &hist[(k >> shift) & bmask], 1, memory_order_relaxed);
                }
            };
            FOR_UNROLL (int j = 0; j < TKR_SEL_REG; ++j) {
                if (j < per && (int) tiitg + j*ntg < n_pick) {
                    add(kr[j]);
                }
            }
            for (int j = TKR_SEL_REG; j < per; ++j) {
                const int p = tiitg + j*ntg;
                if (p < n_pick) {
                    add(tkr_sel_key(s[p]));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // the bins from the top: thread t holds bins nb-1 - (t*bper + j)
            const int bper = (nb + ntg - 1)/ntg;
            uint c = 0;
            for (int j = 0; j < bper; ++j) {
                const int b = nb - 1 - ((int) tiitg*bper + j);
                c += b >= 0 ? hist[b] : 0;
            }
            const uint pre = simd_prefix_exclusive_sum(c);
            if (tiisg == 31) {
                tot[sgitg] = pre + c;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sgitg == 0) {
                const uint x  = tiisg < nsg ? tot[tiisg] : 0;
                const uint px = simd_prefix_exclusive_sum(x);
                if (tiisg < nsg) {
                    tot[tiisg] = px;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint above = tot[sgitg] + pre;
            if (above < need && above + c >= need) {
                for (int j = 0; j < bper; ++j) {
                    const int b = nb - 1 - ((int) tiitg*bper + j);
                    if (above + hist[b] >= need) {
                        res[0] = (uint) b;
                        res[1] = need - above;
                        res[2] = hist[b] == need - above ? 1u : 0u;
                        break;
                    }
                    above += hist[b];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            prefix |= res[0] << shift;
            pmask  |= bmask  << shift;
            need    = res[1];
            hb      = shift - 1;
            if (res[2] != 0 && shift > 0) {
                // the bin holds exactly the keys still needed (need of them): all of them are picks, so the keys
                // compare by their bits above the bin's and the bin's keys all count as equal to T
                low_bits = shift;
                break;
            }
        }
        T = prefix;
    }

    // keys compare by their bits from low_bits up
    const uint Tc = T >> low_bits;

    // the counts of each (chunk, simdgroup), then their exclusive prefix in index order (chunk major)
    auto count = [&](int j, uint k) {
        const int  p  = tiitg + j*ntg;
        const bool in = p < n_pick;
        const uint g  = simd_sum(in && (k >> low_bits) >  Tc ? 1u : 0u);
        const uint e  = simd_sum(in && (k >> low_bits) == Tc ? 1u : 0u);
        if (tiisg == 0) {
            cgt[j*nsg + sgitg] = g;
            ceq[j*nsg + sgitg] = e;
        }
    };
    FOR_UNROLL (int j = 0; j < TKR_SEL_REG; ++j) {
        if (j < per) {
            count(j, kr[j]);
        }
    }
    for (int j = TKR_SEL_REG; j < per; ++j) {
        const int p = tiitg + j*ntg;
        count(j, p < n_pick ? tkr_sel_key(s[p]) : 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg < 2) {
        threadgroup uint * c = sgitg == 0 ? cgt : ceq;
        const int m   = per*nsg;
        const int mpl = (m + 31)/32;
        const int a0  = min((int) tiisg*mpl, m);
        const int a1  = min(a0 + mpl, m);
        uint sum = 0;
        for (int a = a0; a < a1; ++a) {
            sum += c[a];
        }
        uint run = simd_prefix_exclusive_sum(sum);
        for (int a = a0; a < a1; ++a) {
            const uint v = c[a];
            c[a] = run;
            run += v;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the picks by place in index order (the histogram is free now), -1 - p for a dead pick
    threadgroup int * picks = (threadgroup int *) hist;
    auto place = [&](int j, uint k) {
        const int  p  = tiitg + j*ntg;
        const bool in = p < n_pick;
        const bool g  = in && (k >> low_bits) >  Tc;
        const bool e  = in && (k >> low_bits) == Tc;
        const uint og = cgt[j*nsg + sgitg] + simd_prefix_exclusive_sum(g ? 1u : 0u);
        const uint oe = ceq[j*nsg + sgitg] + simd_prefix_exclusive_sum(e ? 1u : 0u);
        if (g || (e && oe < need)) {
            picks[og + min(oe, need)] = k > k_dead ? p : -1 - p;
        }
    };
    FOR_UNROLL (int j = 0; j < TKR_SEL_REG; ++j) {
        if (j < per) {
            place(j, kr[j]);
        }
    }
    for (int j = TKR_SEL_REG; j < per; ++j) {
        const int p = tiitg + j*ntg;
        place(j, p < n_pick ? tkr_sel_key(s[p]) : 0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the list: n_blk cells per pick (-1 for a dead pick), the extra cells of the row, then the padding
    device char * row = dst + (uint64_t) i1*args.nb1 + (uint64_t) i2*args.nb2 + (uint64_t) i3*args.nb3;
    const int n_sel = (int) n_top*n_blk;
    for (int e = tiitg; e < args.n_res; e += ntg) {
        int c = -1;
        if (e < n_sel) {
            const int p = picks[e / n_blk];
            if (p >= 0) {
                c = args.nbb1 != 0 ? *((device const int *) (blocks + (uint64_t) p*args.nbb1) + e % n_blk) : p;
            }
        } else if (e < n_sel + args.n_extra) {
            c = *((device const int *) (extra + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3) + (e - n_sel));
        }
        c = c >= 0 && c < args.n_kv ? c : -1;
        if (args.out_type == 0) {
            ((device int *) row)[e] = c;
        } else if (args.out_type == 1) {
            ((device half *) row)[e] = c >= 0 ? half(0.0f) : half(-INFINITY);
        } else {
            ((device float *) row)[e] = c >= 0 ? 0.0f : -INFINITY;
        }
    }
}

// ggml_top_k_rows: the cells that ggml_top_k_mask keeps, as one list per group of n_group rows (and with a mask
// type, each row's mask over its group's list). one threadgroup per group: the picks of its rows are sorted in
// threadgroup memory (bitonic), as the CPU sorts them
//   n_group == 1: the row's picks in index order, n_blk cells each (-1 for a dead pick), then its extra cells
//   n_group  > 1: the picks live in any row of the group in index order (each once, with the bits of the rows it is
//                 live in), then the extra cells of each row of the group
// then padding; cells out of [0, n_kv) are -1. a mask entry is 0 where the row sees the cell, else -inf
// the key that pads the sort of kernel_top_k_rows
constant int TKR_PAD = 0x7fffffff;

kernel void kernel_top_k_rows(
        constant ggml_metal_kargs_top_k_rows & args,
        device const char * top_k,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device       char * dst,
        threadgroup  int  * keys [[threadgroup(0)]],
        uint3   tgpig[[threadgroup_position_in_grid]],
        ushort  tiitg[[thread_index_in_threadgroup]],
        ushort  sgitg[[simdgroup_index_in_threadgroup]],
        ushort  tiisg[[thread_index_in_simdgroup]],
        ushort3 ntg3[[threads_per_threadgroup]]) {
    const int g   = tgpig.x;
    const int i2  = tgpig.y;
    const int i3  = tgpig.z;
    const int ntg = ntg3.x;

    const int G      = args.n_group;
    const int N      = args.n_sort;
    const int n_top  = args.n_top;
    const int n_blk  = args.n_blk;
    const int n_pick = args.n_pick;

    const bool has_score  = args.nbs1 != 0;
    const bool has_blocks = args.nbb1 != 0;
    const bool has_extra  = args.n_extra > 0;

    auto live_of = [&](int p, int i1) -> bool {
        if (p < 0 || p >= n_pick) {
            return false;
        }
        if (has_score) {
            const float s = *((device const float *) (score + i1*args.nbs1 + i2*args.nbs2 + i3*args.nbs3) + p);
            return s > -INFINITY;
        }
        return true;
    };

    auto cell_of = [&](int p, int b) -> int {
        const int c = has_blocks ? *((device const int *) (blocks + (uint64_t) p*args.nbb1) + b) : p;
        return c >= 0 && c < args.n_kv ? c : -1;
    };

    // a list entry of group row r (I32: the group's list, masks: row g*G + r)
    auto store = [&](int r, int e, int c, bool keep) {
        const int i1 = args.out_type == 0 ? g : g*G + r;
        device char * row = dst + (uint64_t) i1*args.nb1 + (uint64_t) i2*args.nb2 + (uint64_t) i3*args.nb3;
        if (args.out_type == 0) {
            ((device int *) row)[e] = c;
        } else if (args.out_type == 1) {
            ((device half *) row)[e] = keep ? half(0.0f) : half(-INFINITY);
        } else {
            ((device float *) row)[e] = keep ? 0.0f : -INFINITY;
        }
    };

    // the keys: the raw picks of the row (G == 1, dead picks included, as the CPU sorts them), or pick*8 + row for
    // the live picks of each row of the group; TKR_PAD pads to N
    for (int idx = tiitg; idx < N; idx += ntg) {
        int key = TKR_PAD;
        const int j  = idx / n_top;
        const int k  = idx % n_top;
        const int i1 = g*G + j;
        if (j < G && i1 < args.ne1) {
            const int p = *((device const int *) (top_k + i1*args.nbt1 + i2*args.nbt2 + i3*args.nbt3) + k);
            if (G == 1) {
                key = p;
            } else if (live_of(p, i1)) {
                key = p*8 + j;
            }
        }
        keys[idx] = key;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // bitonic sort, ascending
    for (int k2 = 2; k2 <= N; k2 <<= 1) {
        for (int jj = k2 >> 1; jj > 0; jj >>= 1) {
            for (int i = tiitg; i < N; i += ntg) {
                const int ixj = i ^ jj;
                if (ixj > i) {
                    const int a = keys[i];
                    const int b = keys[ixj];
                    if ((a > b) == ((i & k2) == 0)) {
                        keys[i]   = b;
                        keys[ixj] = a;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (G == 1) {
        for (int e = tiitg; e < args.n_res; e += ntg) {
            int c = -1;
            if (e < n_top*n_blk) {
                const int p = keys[e / n_blk];
                if (live_of(p, g)) {
                    c = cell_of(p, e % n_blk);
                }
            } else if (e < n_top*n_blk + args.n_extra) {
                c = *((device const int *) (extra + g*args.nbe1 + i2*args.nbe2 + i3*args.nbe3) + (e - n_top*n_blk));
                c = c >= 0 && c < args.n_kv ? c : -1;
            }
            store(0, e, c, c >= 0);
        }
        return;
    }

    // the first key of each pick is its head: the list index of a head is the number of heads before it. each thread
    // counts the heads of a run of consecutive keys, then the counts are scanned across the threadgroup
    threadgroup int * tot = keys + N; // [32] simdgroup totals, then their exclusive prefix

    const int per = (N + ntg - 1)/ntg;
    const int s0  = tiitg*per;

    auto is_head = [&](int s) -> bool {
        const int key = keys[s];
        return key != TKR_PAD && (s == 0 || keys[s - 1]/8 != key/8);
    };

    int cnt = 0;
    for (int s = s0; s < min(s0 + per, N); ++s) {
        cnt += is_head(s) ? 1 : 0;
    }

    const int pre_sg = simd_prefix_exclusive_sum(cnt);
    if (tiisg == 31) {
        tot[sgitg] = pre_sg + cnt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const int nsg = (ntg + 31)/32;
    if (sgitg == 0) {
        // each lane reads and then writes its own slot
        const int t  = tiisg < nsg ? tot[tiisg] : 0;
        const int pt = simd_prefix_exclusive_sum(t);
        const int st = simd_sum(t);
        if (tiisg < nsg) {
            tot[tiisg] = pt;
        }
        if (tiisg == 0) {
            tot[32] = st; // the live picks of the group
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // the picks: n_blk cells each, seen by the rows whose bits are set
    int o = tot[sgitg] + pre_sg;
    for (int s = s0; s < min(s0 + per, N); ++s) {
        if (!is_head(s)) {
            continue;
        }
        const int p = keys[s]/8;
        uint bits = 0;
        // the run of the pick: a row that lists a pick twice adds a key of its own, so the run can pass G
        for (int t = s; t < N && keys[t] != TKR_PAD && keys[t]/8 == p; ++t) {
            bits |= 1u << (keys[t] % 8);
        }
        for (int b = 0; b < n_blk; ++b) {
            const int c = cell_of(p, b);
            if (args.out_type == 0) {
                store(0, o*n_blk + b, c, false);
            } else {
                for (int r = 0; r < G; ++r) {
                    store(r, o*n_blk + b, c, c >= 0 && ((bits >> r) & 1));
                }
            }
        }
        ++o;
    }

    // the extra cells of each row, seen by that row only, then the padding
    const int e0 = tot[32]*n_blk;
    for (int e = e0 + tiitg; e < args.n_res; e += ntg) {
        int c = -1;
        int j = -1;
        if (has_extra && e < e0 + G*args.n_extra) {
            j = (e - e0) / args.n_extra;
            const int i1 = g*G + j;
            if (i1 < args.ne1) {
                c = *((device const int *) (extra + i1*args.nbe1 + i2*args.nbe2 + i3*args.nbe3) + (e - e0) % args.n_extra);
                c = c >= 0 && c < args.n_kv ? c : -1;
            }
        }
        if (args.out_type == 0) {
            store(0, e, c, false);
        } else {
            for (int r = 0; r < G; ++r) {
                store(r, e, c, c >= 0 && r == j);
            }
        }
    }
}
