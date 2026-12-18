#include "common.cuh"
#include "fattn-common.cuh"
#include "fattn-mma-f16.cuh"
#include "fattn-mma-f8.cuh"
#include "fattn-tile.cuh"
#include "fattn-vec.cuh"
#include "fattn.cuh"

#include <algorithm>
#include <array>
#include <vector>

#if !defined(GGML_USE_MUSA)

// one list per group of ncols1 queries: a column is selected if any query of the group can see it
template <int ncols1, bool oob>
__launch_bounds__(256, 1)
static __global__ void flash_attn_mask_to_sparse_indices(
        const half * mask_ptr, int32_t * indices_ptr, int32_t * counts_ptr, const int ne30, const int n_queries,
        const int n_kv_max, const int64_t s31, const int64_t s33) {
    ggml_cuda_pdl_sync();

    constexpr int warp_size = ggml_cuda_get_physical_warp_size();
    constexpr int values_per_lane = 8;
    using lane_mask_t = std::conditional_t<warp_size == 64, uint64_t, uint32_t>;
    constexpr uint64_t ballot_mask = ~(lane_mask_t)0;
    const auto popc = [](const lane_mask_t mask) {
        if constexpr (warp_size == 64) {
            return __popcll(mask);
        } else {
            return __popc(mask);
        }
    };
    const int tid      = threadIdx.x;
    const int warp     = tid / warp_size;
    const int lane     = tid % warp_size;
    const int sequence = blockIdx.y;
    const int group    = blockIdx.x;

    const int q0 = group*ncols1;
    const int q1 = min(q0 + ncols1, n_queries);

    const half * mask = mask_ptr + sequence*s33 + q0*s31;
    int32_t * indices = indices_ptr + (int64_t(sequence)*gridDim.x + group)*n_kv_max;

    __shared__ int warp_offsets[256/warp_size];
    __shared__ int row_count;
    __shared__ int chunk_count;

    if (tid == 0) {
        row_count = 0;
    }
    __syncthreads();

    for (int i0 = 0; i0 < ne30; i0 += blockDim.x*values_per_lane) {
        lane_mask_t selected_warp[values_per_lane];
        int warp_count = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            bool selected = false;
            if (i < ne30) {
#pragma unroll
                for (int q = 0; q < ncols1; ++q) {
                    selected |= (!oob || q < q1 - q0) && isfinite(__half2float(mask[q*s31 + i]));
                }
            }
            selected_warp[item] = (lane_mask_t)ggml_cuda_ballot((int) selected, ballot_mask);
            warp_count += popc(selected_warp[item]);
        }

        if (lane == 0) {
            warp_offsets[warp] = warp_count;
        }
        __syncthreads();

        if (tid == 0) {
            int offset = 0;
#pragma unroll
            for (int iw = 0; iw < 256/warp_size; ++iw) {
                const int count = warp_offsets[iw];
                warp_offsets[iw] = offset;
                offset += count;
            }
            chunk_count = offset;
        }
        __syncthreads();

        const lane_mask_t lane_mask = lane == 0 ? 0 : ((lane_mask_t)1 << lane) - 1;
        int warp_item_offset = 0;
#pragma unroll
        for (int item = 0; item < values_per_lane; ++item) {
            const int i = i0 + (warp*values_per_lane + item)*warp_size + lane;
            const int dst = row_count + warp_offsets[warp] + warp_item_offset + popc(selected_warp[item] & lane_mask);
            if ((selected_warp[item] & ((lane_mask_t)1 << lane)) && dst < n_kv_max) {
                indices[dst] = i;
            }
            warp_item_offset += popc(selected_warp[item]);
        }
        __syncthreads();

        if (tid == 0) {
            row_count += chunk_count;
        }
        __syncthreads();
    }

    const int count = min(row_count, n_kv_max);
    for (int i = count + tid; i < n_kv_max; i += blockDim.x) {
        indices[i] = -1;
    }
    if (tid == 0) {
        counts_ptr[int64_t(sequence)*gridDim.x + group] = count;
    }
    __syncthreads();

    // the dependent grid reads indices, signal once the row is complete
    ggml_cuda_pdl_lc();
}
#endif // !defined(GGML_USE_MUSA)

void ggml_cuda_flash_attn_ext_compact_mask(
        const ggml_tensor * mask, int32_t * indices, int32_t * counts, int32_t n_queries, int32_t ncols1, int32_t n_kv_max, cudaStream_t stream) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(mask, indices, counts, n_queries, ncols1, n_kv_max, stream);
    GGML_ABORT("sparse flash attention is not supported on MUSA");
#else
    const int64_t s31 = mask->nb[1] / sizeof(half);
    const int64_t s33 = mask->nb[3] / sizeof(half);
    const dim3 blocks_num((n_queries + ncols1 - 1)/ncols1, mask->ne[3], 1);
    const dim3 block_dim(256, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params(blocks_num, block_dim, 0, stream);
    // the last group of queries is partial only if ncols1 does not divide n_queries
    GGML_ASSERT(ncols1 == 1 || ncols1 == 8);
    const auto kernel = ncols1 == 1       ? flash_attn_mask_to_sparse_indices<1, false> :
                        n_queries % 8 != 0 ? flash_attn_mask_to_sparse_indices<8, true>  :
                                             flash_attn_mask_to_sparse_indices<8, false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
        (const half *) mask->data, indices, counts, int(mask->ne[0]), n_queries, n_kv_max, s31, s33);
    CUDA_CHECK(cudaGetLastError());
#endif // !defined(GGML_USE_MUSA)
}

bool ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(const int cc, const ggml_tensor * dst, const int ncols1, const int ncols2) {
#ifdef GGML_USE_MUSA
    GGML_UNUSED_VARS(cc, dst, ncols1, ncols2);
    return false;
#else
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    float max_bias = 0.0f;
    float logit_softcap = 0.0f;
    memcpy(&max_bias,      (const float *) dst->op_params + 1, sizeof(float));
    memcpy(&logit_softcap, (const float *) dst->op_params + 2, sizeof(float));

    // On CDNA only the DKQ=576 kernel variant with ncols2=16 is compiled with sparse support.
    if (amd_mfma_available(cc) && !ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(int(Q->ne[0]), int(V->ne[0]), 1, 16)) {
        return false;
    }

    const int32_t n_kv_max = ggml_get_op_params_i32(dst, 4);

    // the dense kernel handles up to 64/ncols2 queries per K/V pass, the single-query gather has to beat that
    const int64_t n_gather = (ncols1 == 1 ? std::min<int64_t>(Q->ne[1], 64/ncols2) : ncols1) * (int64_t) n_kv_max;

    return ((GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc)) || amd_mfma_available(cc)) && dst->src[5] == nullptr &&
        !ggml_flash_attn_ext_has_indexed_bias(dst) && mask != nullptr && n_kv_max > 0 && max_bias == 0.0f && logit_softcap == 0.0f &&
        mask->ne[0] == K->ne[1] && mask->ne[1] >= Q->ne[1] && mask->ne[2] == 1 &&
        K->ne[1] >= std::max<int64_t>(4096, GGML_CUDA_CC_IS_NVIDIA(cc) ? 2*n_gather : 2LL*n_kv_max);
#endif // !defined(GGML_USE_MUSA)
}

template <int DKQ, int DV, int ncols2>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * Q = dst->src[0];

#if !defined(GGML_USE_MUSA)
    if constexpr (ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 1, ncols2)) {
        // a sparse variant at the full tile width gathers the union of its queries once, prefer it for large batches
        constexpr bool has_wide_sparse = ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(DKQ, DV, 64/ncols2, ncols2);
        if (!(has_wide_sparse && Q->ne[1] > 32/ncols2) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, ncols2)) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 1, ncols2>(ctx, dst);
            return;
        }
    }
#endif // !defined(GGML_USE_MUSA)

    if constexpr (ncols2 <= 8) {
        if (turing_mma_available(cc) && Q->ne[1] <= 8/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 8/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if constexpr (ncols2 <= 16) {
        if (Q->ne[1] <= 16/ncols2) {
            ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 16/ncols2, ncols2>(ctx, dst);
            return;
        }
    }

    if (Q->ne[1] <= 32/ncols2 || (GGML_CUDA_CC_IS_NVIDIA(cc) && ggml_cuda_highest_compiled_arch(cc) == GGML_CUDA_CC_TURING) ||
            (GGML_CUDA_CC_IS_AMD(cc) && DKQ > 256)) {
        ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 32/ncols2, ncols2>(ctx, dst);
        return;
    }

    ggml_cuda_flash_attn_ext_mma_f16_case<DKQ, DV, 64/ncols2, ncols2>(ctx, dst);
}

template <int DKQ, int DV>
static void ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = dst->src[5] ? dst->src[5]->ne[0] : K->ne[1];

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // Edge cases like no mask, ALiBi, unpadded K/V, or misaligned addresses for large data transfers
    //     are put into the template specialization without GQA optimizations.
    // a mask with a head dimension is not shared by the Q heads of a K/V head
    bool use_gqa_opt = mask && mask->ne[2] == 1 && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                use_gqa_opt = false;
                break;
            }
        }
    }

    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
    const int gqa_ratio = Q->ne[2] / K->ne[2];

    // On Volta the GQA optimizations aren't as impactful vs. minimizing wasted compute:
    if (cc == GGML_CUDA_CC_VOLTA) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if constexpr (DKQ <= 256) {
            if (use_gqa_opt && gqa_ratio % 2 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
                return;
            }

            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
            return;
        } else {
            GGML_ABORT("fatal error");
        }
    }

    // On RDNA it is preferable to minimize wasted compute vs. duplicate I/O for the mask.
    if (amd_wmma_available(cc)) {
        if (use_gqa_opt && gqa_ratio % 8 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 4 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
            return;
        }

        if (use_gqa_opt && gqa_ratio % 2 == 0) {
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
            return;
        }
    }

    if (use_gqa_opt && gqa_ratio > 4) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 8>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 2) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 4>(ctx, dst);
        return;
    }

    if (use_gqa_opt && gqa_ratio > 1) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 2>(ctx, dst);
        return;
    }

    if constexpr (DKQ <= 256) {
        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<DKQ, DV, 1>(ctx, dst);
    } else {
        GGML_ABORT("fatal error");
    }
}

static void ggml_cuda_flash_attn_ext_mma_f16(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const ggml_tensor * KQV  = dst;
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    switch (Q->ne[0]) {
        case 40:
            GGML_ASSERT(V->ne[0] == 40);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 40,  40>(ctx, dst);
            break;
        case 64:
            GGML_ASSERT(V->ne[0] == 64);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 64,  64>(ctx, dst);
            break;
        case 72:
            GGML_ASSERT(V->ne[0] == 72);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 72,  72>(ctx, dst);
            break;
        case 80:
            GGML_ASSERT(V->ne[0] == 80);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 80,  80>(ctx, dst);
            break;
        case 96:
            GGML_ASSERT(V->ne[0] == 96);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2< 96,  96>(ctx, dst);
            break;
        case 112:
            GGML_ASSERT(V->ne[0] == 112);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<112, 112>(ctx, dst);
            break;
        case 128:
            GGML_ASSERT(V->ne[0] == 128);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<128, 128>(ctx, dst);
            break;
        case 192: {
            // MiMo-V2.5 / V2.5-Pro / V2-Flash: gqa_ratio is 8 (SWA) or 16 (full attn)
            GGML_ASSERT(V->ne[0] == 128);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));
            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);
            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128, 16>(ctx, dst);
            } else {
                GGML_ASSERT(gqa_ratio % 8 == 0);
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<192, 128,  8>(ctx, dst);
            }
        } break;
        case 256:
            GGML_ASSERT(V->ne[0] == 256);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<256, 256>(ctx, dst);
            break;
        case 320:
            // For Mistral Small 4, go straight to the ncols1 switch (ncols2=32-only build).
            GGML_ASSERT(V->ne[0] == 256);
            {
                float max_bias = 0.0f;
                memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

                const bool use_gqa_opt = mask && max_bias == 0.0f;
                GGML_ASSERT(use_gqa_opt);
                GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
                const int gqa_ratio = Q->ne[2] / K->ne[2];
                GGML_ASSERT(gqa_ratio % 32 == 0);

                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<320, 256, 32>(ctx, dst);
            }
            break;
        case 512:
            GGML_ASSERT(V->ne[0] == 512);
            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols2<512, 512>(ctx, dst);
            break;
        case 576: {
            // For Deepseek, go straight to the ncols1 switch to avoid compiling unnecessary kernels.
            GGML_ASSERT(V->ne[0] == 512);
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

            const bool use_gqa_opt = mask && max_bias == 0.0f;
            GGML_ASSERT(use_gqa_opt);

            GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);
            const int gqa_ratio = Q->ne[2] / K->ne[2];
            if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else if (gqa_ratio == 20 && GGML_CUDA_CC_IS_NVIDIA(cc)) { // GLM 4.7 Flash
                if (cc >= GGML_CUDA_CC_DGX_SPARK) {
                    if (Q->ne[1] <= 8) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_BLACKWELL) {
                    if (Q->ne[1] <= 4 && K->ne[1] >= 65536) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 4) {
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                if (cc >= GGML_CUDA_CC_TURING) {
                    if (Q->ne[1] <= 4) {
                        if (K->ne[1] <= 16384) {
                            ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
                            break;
                        }
                        ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 32>(ctx, dst);
                        break;
                    }
                    ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
                    break;
                }
                // Volta:
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 4>(ctx, dst);
            } else if (gqa_ratio % 16 == 0) {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512, 16>(ctx, dst);
            } else {
                ggml_cuda_flash_attn_ext_mma_f16_switch_ncols1<576, 512,  4>(ctx, dst);
            }
        } break;
        default:
            GGML_ABORT("fatal error");
    }
}

#define FATTN_VEC_CASE(D, type_K_case, type_V_case)                                                                                \
    if constexpr (GGML_CUDA_FA_##type_K_case##_##type_V_case) {                                                                    \
        if (head_size == (D) && type_K == GGML_TYPE_##type_K_case && type_V == GGML_TYPE_##type_V_case) {                          \
            return ggml_cuda_flash_attn_ext_vec_case<D, GGML_TYPE_##type_K_case, GGML_TYPE_##type_V_case>;                         \
        }                                                                                                                          \
    }                                                                                                                              \

#define FATTN_VEC_CASES_ALL_D(type_K_case, type_V_case) \
    FATTN_VEC_CASE( 64, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(128, type_K_case, type_V_case)       \
    FATTN_VEC_CASE(256, type_K_case, type_V_case)       \

typedef void (* fattn_vec_case_t)(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

// Vector kernel for the given head size and K/V types, nullptr if its template instance was not compiled:
static fattn_vec_case_t ggml_cuda_get_fattn_vec_case(const int64_t head_size, const ggml_type type_K_in, const ggml_type type_V_in) {
    const ggml_type type_K = type_K_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_K_in;
    const ggml_type type_V = type_V_in == GGML_TYPE_F32 ? GGML_TYPE_F16 : type_V_in;
    FATTN_VEC_CASES_ALL_D(F16,  F16)
    FATTN_VEC_CASES_ALL_D(Q4_0, F16)
    FATTN_VEC_CASES_ALL_D(Q4_1, F16)
    FATTN_VEC_CASES_ALL_D(Q5_0, F16)
    FATTN_VEC_CASES_ALL_D(Q5_1, F16)
    FATTN_VEC_CASES_ALL_D(Q8_0, F16)
    FATTN_VEC_CASES_ALL_D(BF16, F16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F16)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q4_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q4_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q4_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q4_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_0)

    FATTN_VEC_CASES_ALL_D(F16,  Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q5_1)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q5_1)
    FATTN_VEC_CASES_ALL_D(BF16, Q5_1)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q5_1)

    FATTN_VEC_CASES_ALL_D(F16,  Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q4_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q5_1, Q8_0)
    FATTN_VEC_CASES_ALL_D(Q8_0, Q8_0)
    FATTN_VEC_CASES_ALL_D(BF16, Q8_0)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, Q8_0)

    FATTN_VEC_CASES_ALL_D(F16,  BF16)
    FATTN_VEC_CASES_ALL_D(Q4_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q4_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_0, BF16)
    FATTN_VEC_CASES_ALL_D(Q5_1, BF16)
    FATTN_VEC_CASES_ALL_D(Q8_0, BF16)
    FATTN_VEC_CASES_ALL_D(BF16, BF16)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, BF16)

    FATTN_VEC_CASES_ALL_D(F16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q4_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q5_1, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(Q8_0, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(BF16, F8_E4M3)
    FATTN_VEC_CASES_ALL_D(F8_E4M3, F8_E4M3)

    return nullptr;
}

static void ggml_cuda_flash_attn_ext_vec(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_vec_case_t vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type);
    if (vec_case == nullptr) {
        static bool warned = false;
        if (!warned) {
            GGML_LOG_WARN("%s: no FlashAttention vector kernel compiled for K/V types %s-%s, converting K and V to f16 instead (slow). "
                "Add \"%s-%s\" to GGML_CUDA_FA_QUANTS to compile it.\n",
                __func__, ggml_type_name(K->type), ggml_type_name(V->type), ggml_type_name(K->type), ggml_type_name(V->type));
            warned = true;
        }
        vec_case = ggml_cuda_get_fattn_vec_case(Q->ne[0], GGML_TYPE_F16, GGML_TYPE_F16);
    }
    GGML_ASSERT(vec_case != nullptr);
    vec_case(ctx, dst);
}

// Best FlashAttention kernel for a specific GPU:
enum best_fattn_kernel {
    BEST_FATTN_KERNEL_NONE    =   0,
    BEST_FATTN_KERNEL_TILE    = 200,
    BEST_FATTN_KERNEL_VEC     = 100,
    BEST_FATTN_KERNEL_MMA_F16 = 400,
};

// K/V types for which there is a vector kernel template instance, other kernels convert these to f16:
static bool ggml_cuda_fattn_kv_type_supported(const ggml_type type) {
    switch (type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_F8_E4M3:
            return true;
        default:
            return false;
    }
}

static best_fattn_kernel ggml_cuda_get_best_fattn_kernel(const int device, const ggml_tensor * dst) {
#ifndef FLASH_ATTN_AVAILABLE
    GGML_UNUSED(device); GGML_UNUSED(dst);
    return BEST_FATTN_KERNEL_NONE;
#endif// FLASH_ATTN_AVAILABLE

    const ggml_tensor * KQV   = dst;
    const ggml_tensor * Q     = dst->src[0];
    const ggml_tensor * K     = dst->src[1];
    const ggml_tensor * V     = dst->src[2];
    const ggml_tensor * mask  = dst->src[3];
    const ggml_tensor * kv_rows = dst->src[5];

    // with kv_rows the kernel iterates over the mask columns
    const int64_t n_kv = kv_rows ? kv_rows->ne[0] : K->ne[1];

    const int gqa_ratio = Q->ne[2] / K->ne[2];
    GGML_ASSERT(Q->ne[2] % K->ne[2] == 0);

    float max_bias = 0.0f;
    memcpy(&max_bias, (const float *) KQV->op_params + 1, sizeof(float));

    // The effective batch size for the kernel can be increased by gqa_ratio.
    // The kernel versions without this optimization are also used for ALiBi, if there is no mask, if the mask has a head dimension,
    //     or if the KV cache is not padded,
    // an indexed bias reaches the kernels as a mask with a head dimension or as bins for the MMA kernel,
    //     see ggml_cuda_flash_attn_ext
    const bool mask_per_head = mask && (mask->ne[2] != 1 || (ggml_flash_attn_ext_has_indexed_bias(dst) && !ggml_cuda_fattn_has_kernel_bias(dst)));

    bool gqa_opt_applies = gqa_ratio >= 2 && mask && !mask_per_head && max_bias == 0.0f && n_kv % FATTN_KQ_STRIDE == 0;
    for (const ggml_tensor * t : {Q, K, V, mask}) {
        if (t == nullptr || ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                gqa_opt_applies = false;
                break;
            }
        }
    }

    const int cc = ggml_cuda_info().devices[device].cc;

    switch (K->ne[0]) {
        case  40:
        case  64:
        case  72:
        case  80:
        case  96:
        case 128:
        case 112:
        case 256:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 192:
            if (V->ne[0] != 128 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 8 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 320:
            if (V->ne[0] != 256 || !gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (gqa_ratio % 32 != 0) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 512:
            if (V->ne[0] != K->ne[0]) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        case 576:
            if (V->ne[0] != 512) {
                return BEST_FATTN_KERNEL_NONE;
            }
            if (!gqa_opt_applies) {
                return BEST_FATTN_KERNEL_NONE;
            }
            break;
        default:
            return BEST_FATTN_KERNEL_NONE;
    }

    if (!ggml_cuda_fattn_kv_type_supported(K->type) || !ggml_cuda_fattn_kv_type_supported(V->type)) {
        return BEST_FATTN_KERNEL_NONE;
    }

    if (mask_per_head) {
        // the kv_rows mask is compacted per sequence, it has no head dimension
        if (kv_rows) {
            return BEST_FATTN_KERNEL_NONE;
        }
        // the logit softcap kernels are compiled for these head sizes only
        float logit_softcap;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));
        if (logit_softcap != 0.0f && Q->ne[0] != 128 && Q->ne[0] != 256) {
            return BEST_FATTN_KERNEL_NONE;
        }
    }

    // kv_rows needs a mask; on AMD every kernel reads K/V through kv_rows,
    // on NVIDIA the MMA kernel and, for one query per sequence without softcap, the vec kernel
    if (kv_rows && !mask) {
        return BEST_FATTN_KERNEL_NONE;
    }
    if (kv_rows && !GGML_CUDA_CC_IS_AMD(cc)) {
        if (!(GGML_CUDA_CC_IS_NVIDIA(cc) && turing_mma_available(cc))) {
            return BEST_FATTN_KERNEL_NONE;
        }
        float logit_softcap = 0.0f;
        memcpy(&logit_softcap, (const float *) KQV->op_params + 2, sizeof(float));

        // the vec kernel reads quantized/bf16/f8 K/V in place, the MMA kernel would convert the whole cache to f16
        const bool vec_rows = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && n_kv % FATTN_KQ_STRIDE == 0 &&
            (K->type != GGML_TYPE_F16 || V->type != GGML_TYPE_F16) && K->type != GGML_TYPE_F32 && V->type != GGML_TYPE_F32 &&
            Q->ne[1] == 1 && logit_softcap == 0.0f;
        if (vec_rows) {
            return BEST_FATTN_KERNEL_VEC;
        }
        return Q->ne[0] != 40 && Q->ne[0] != 72 ? BEST_FATTN_KERNEL_MMA_F16 : BEST_FATTN_KERNEL_NONE;
    }

    // For small batch sizes the vector kernel may be preferable over the kernels optimized for large batch sizes:
    // 192 satisfies % 64 == 0 but has no vec instance (DKQ != DV); force it onto the MMA path.
    const bool can_use_vector_kernel = Q->ne[0] <= 256 && Q->ne[0] % 64 == 0 && Q->ne[0] != 192 && n_kv % FATTN_KQ_STRIDE == 0;

    // If Turing tensor cores are available, use them:
    if (turing_mma_available(cc)) {
        if (can_use_vector_kernel) {
            if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
                // the sparse gather exists only in the MMA kernel: (DKQ, DV, 1, 8) with GQA > 4
                const bool sparse_decode = gqa_opt_applies && gqa_ratio > 4 &&
                    ggml_cuda_flash_attn_ext_mma_f16_may_use_sparse(K->ne[0], V->ne[0], 1, 8) &&
                    ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 8);
                if (!sparse_decode && cc >= GGML_CUDA_CC_ADA_LOVELACE && Q->ne[1] == 1 && Q->ne[3] == 1 &&
                        !(gqa_ratio > 4 && (Q->ne[0] >= 256 || K->ne[1] >= 8192))) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            } else {
                if (cc >= GGML_CUDA_CC_ADA_LOVELACE) {
                    if (Q->ne[1] <= 2) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                } else {
                    if (Q->ne[1] == 1) {
                        return BEST_FATTN_KERNEL_VEC;
                    }
                }
            }
            if (!gqa_opt_applies && Q->ne[1] == 1) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    const int ncols2_max = Q->ne[0] == 320 ? 32 : ((Q->ne[0] == 576 || Q->ne[0] == 192) ? 16 : 8);
    int gqa_ratio_eff = 1;
    while (max_bias == 0.0f && (!mask || mask->ne[2] == 1) && gqa_ratio % (2*gqa_ratio_eff) == 0 && gqa_ratio_eff < ncols2_max) {
        gqa_ratio_eff *= 2;
    }

    if (volta_mma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if (can_use_vector_kernel && Q->ne[1] * gqa_ratio_eff <= 2) {
            return BEST_FATTN_KERNEL_VEC;
        }
        if (Q->ne[1] * gqa_ratio_eff <= 16) {
            return BEST_FATTN_KERNEL_TILE; // On Volta tensor cores are only faster for sufficiently large matrices.
        }
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // On CDNA, the sparse MMA kernel is used for DKQ=576 regardless of the head size heuristics.
    if (amd_mfma_available(cc) && ggml_cuda_flash_attn_ext_mma_f16_shall_use_sparse(cc, dst, 1, 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // AMD MFMA needs a certain minimum batch size to outscale the tile kernel for large head sizes.
    if (amd_mfma_available(cc) && Q->ne[0] != 40 && Q->ne[0] != 72) {
        if ((Q->ne[0] <= 64 && Q->ne[1] * gqa_ratio_eff > 8)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 128 && Q->ne[1] * gqa_ratio_eff > 16)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if ((Q->ne[0] <= 256 && Q->ne[1] * gqa_ratio_eff > 64)) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
        if (Q->ne[0] > 256 && gqa_opt_applies && Q->ne[1] * gqa_ratio_eff > 128) {
            return BEST_FATTN_KERNEL_MMA_F16;
        }
    }

    // AMD WMMA is faster than the tile kernel if the wide tiles with high arithmetic intensity can be utilized.
    if ((amd_wmma_available(cc) && gqa_opt_applies && Q->ne[0] <= 256) && Q->ne[0] != 40 && Q->ne[0] != 72 &&
            Q->ne[1] * gqa_ratio_eff > (Q->ne[0] <= 128 ? 8 : 16)) {
        return BEST_FATTN_KERNEL_MMA_F16;
    }

    // If there are no tensor cores available, use the generic tile kernel:
    if (can_use_vector_kernel) {
        if (!ggml_is_quantized(K->type) && !ggml_is_quantized(V->type)) {
            if (Q->ne[1] == 1) {
                if (!gqa_opt_applies) {
                    return BEST_FATTN_KERNEL_VEC;
                }
            }
        } else {
            if (Q->ne[1] <= 2) {
                return BEST_FATTN_KERNEL_VEC;
            }
        }
    }
    return BEST_FATTN_KERNEL_TILE;
}

size_t ggml_cuda_flash_attn_ext_get_alloc_size(int device, const ggml_tensor * dst) {
    GGML_ASSERT(dst->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    GGML_ASSERT(K != nullptr);
    GGML_ASSERT(V != nullptr);

    const best_fattn_kernel kernel = ggml_cuda_get_best_fattn_kernel(device, dst);

    bool need_f16_K = false;
    bool need_f16_V = false;

    switch (kernel) {
        case BEST_FATTN_KERNEL_TILE:
        case BEST_FATTN_KERNEL_MMA_F16:
            need_f16_K = true;
            need_f16_V = true;
            break;
        case BEST_FATTN_KERNEL_VEC: {
            const bool f16_fallback = ggml_cuda_get_fattn_vec_case(Q->ne[0], K->type, V->type) == nullptr;
            need_f16_K = K->type == GGML_TYPE_F32 || f16_fallback;
            need_f16_V = V->type == GGML_TYPE_F32 || f16_fallback;
        } break;
        case BEST_FATTN_KERNEL_NONE:
            break;
    }

    const ggml_cuda_flash_attn_ext_f16_extra_data f16_extra =
        ggml_cuda_flash_attn_ext_get_f16_extra_data(dst, need_f16_K, need_f16_V);

    return f16_extra.end - (uintptr_t) dst->data;
}

// indexed bias (ggml_flash_attn_ext_add_indexed_bias) as a mask with a head dimension, F16 like the mask:
//   dst[s][h][q][k] = mask[s][q][k] + table[s*n_q + q][h][indices[s*n_q + q][k]]
// one block per (query, stream), the mask and index rows are read once for all heads
static __global__ void k_fattn_indexed_bias_mask(
        const half * __restrict__ mask, const float * __restrict__ table, const int32_t * __restrict__ indices, half * __restrict__ dst,
        const int n_kv, const int n_q, const int n_head, const int n_bins,
        const int64_t s_m1, const int64_t s_m3, const int64_t s_t1, const int64_t s_t2, const int64_t s_i1) {
    const int q = blockIdx.x;
    const int s = blockIdx.y;

    const int64_t row = int64_t(s)*n_q + q;

    const half    * m   = mask    + s*s_m3 + q*s_m1;
    const int32_t * idx = indices + row*s_i1;
    const float   * t   = table   + row*s_t2;
    half          * d   = dst     + (int64_t(s)*n_head*n_q + q)*n_kv;

    for (int k = threadIdx.x; k < n_kv; k += blockDim.x) {
        const float mk = __half2float(m[k]);
        const int   b  = min(max(idx[k], 0), n_bins - 1);
        for (int h = 0; h < n_head; ++h) {
            d[int64_t(h)*n_q*n_kv + k] = __float2half(mk + t[h*s_t1 + b]);
        }
    }
}

static void ggml_cuda_flash_attn_ext_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst);

static constexpr int     FATTN_BIAS_BLOCK_SIZE  = 256;
static constexpr int64_t FATTN_BIAS_MAX_BINS    = 65536; // the kernel reads 16 bit bins
static constexpr int64_t FATTN_BIAS_HEAD_SIZE   = 128;   // head size and Q heads per K/V head of the kernel variants,
static constexpr int64_t FATTN_BIAS_GQA_MIN     = 3;     //     see ggml_cuda_flash_attn_ext_mma_f16_may_use_bias
static constexpr int64_t FATTN_BIAS_GQA_MAX     = 4;
static constexpr int64_t FATTN_BIAS_MIN_QUERIES = 3;     // fewer queries per sequence use narrow KQ tiles
static constexpr size_t  FATTN_BIAS_ROW_ALIGN   = 16;    // the kernel copies mask and K/V rows in 16 byte pieces

// bins[i] = indices[i] clamped to the table, 16 bit like the mask so that the kernel loads both the same way
static __global__ void k_fattn_bias_bins(
        const int32_t * __restrict__ indices, uint16_t * __restrict__ bins, const int64_t n, const int n_bins) {
    const int64_t i = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    bins[i] = (uint16_t) min(max(indices[i], 0), n_bins - 1);
}

static bool fattn_bias_strides_aligned(const ggml_tensor * t) {
    for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
        if (t->nb[i] % FATTN_BIAS_ROW_ALIGN != 0) {
            return false;
        }
    }
    return true;
}

// every row starts on an aligned address: the first one does, and the strides keep it so
static bool fattn_bias_rows_aligned(const ggml_tensor * t) {
    return (uintptr_t) t->data % FATTN_BIAS_ROW_ALIGN == 0 && fattn_bias_strides_aligned(t);
}

bool ggml_cuda_flash_attn_ext_kernel_bias_supported(const int device) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return false;
#else
    const int cc = ggml_cuda_info().devices[device].cc;
    return GGML_CUDA_CC_IS_NVIDIA(cc) && ampere_mma_available(cc);
#endif // defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
}

// The MMA kernel reads the indexed bias itself and keeps one mask for the Q heads of a K/V head, see
// ggml_cuda_flash_attn_ext_mma_f16_may_use_bias. This holds whatever the K/V view is, so also for a compacted one.
static bool fattn_kernel_bias_supported(const ggml_tensor * dst) {
    if (!ggml_cuda_flash_attn_ext_kernel_bias_supported(ggml_cuda_get_device())) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];

    const float max_bias      = ggml_get_op_params_f32(dst, 1);
    const float logit_softcap = ggml_get_op_params_f32(dst, 2);
    const int64_t gqa_ratio   = Q->ne[2]/K->ne[2];

    return Q->ne[0] == FATTN_BIAS_HEAD_SIZE && V->ne[0] == FATTN_BIAS_HEAD_SIZE && K->type == GGML_TYPE_F16 && V->type == GGML_TYPE_F16 &&
           gqa_ratio >= FATTN_BIAS_GQA_MIN && gqa_ratio <= FATTN_BIAS_GQA_MAX && Q->ne[1] >= FATTN_BIAS_MIN_QUERIES &&
           mask != nullptr && mask->type == GGML_TYPE_F16 && mask->ne[2] == 1 && dst->src[5] == nullptr &&
           dst->src[6]->type == GGML_TYPE_F32 && dst->src[6]->ne[0] <= FATTN_BIAS_MAX_BINS && dst->src[7]->type == GGML_TYPE_I32 &&
           max_bias == 0.0f && logit_softcap == 0.0f && fattn_bias_rows_aligned(Q);
}

// the kernel variant on the K/V view as it is: padded cells and rows it can copy in aligned pieces
static bool fattn_kernel_bias_applies(const ggml_tensor * dst) {
    const ggml_tensor * K = dst->src[1];
    return fattn_kernel_bias_supported(dst) && K->ne[1] % FATTN_KQ_STRIDE == 0 && fattn_bias_rows_aligned(K) &&
           fattn_bias_rows_aligned(dst->src[2]) && fattn_bias_rows_aligned(dst->src[3]);
}

// the bins of n_kv cells per query as the indices tensor the kernel variant expects
static ggml_tensor fattn_bias_bins_tensor(const ggml_tensor * indices, uint16_t * bins, const int64_t n_kv) {
    ggml_tensor t = *indices;
    t.type     = GGML_TYPE_I16;
    t.data     = bins;
    t.view_src = nullptr;
    t.ne[0]    = n_kv;
    t.nb[0]    = sizeof(uint16_t);
    t.nb[1]    = t.nb[0]*t.ne[0];
    t.nb[2]    = t.nb[1]*t.ne[1];
    t.nb[3]    = t.nb[2];
    return t;
}

// rel_bins[i] = the bins of a folded table in pairs of 16 bit values, as the KQ tiles hold K
static __global__ void k_fattn_fold_bins(const float2 * __restrict__ bins, half2 * __restrict__ rel_bins, const int n) {
    const int i = blockIdx.x*blockDim.x + threadIdx.x;
    if (i >= n) {
        return;
    }
    rel_bins[i] = ggml_cuda_fattn_fold_half2(bins[i]);
}

static bool fattn_table_is_folded(const ggml_backend_cuda_context & ctx, const ggml_tensor * table) {
    return std::find(ctx.fattn_folded_tables.begin(), ctx.fattn_folded_tables.end(), table) != ctx.fattn_folded_tables.end();
}

// the bin that ggml_pad appended with zeros to the bins of a folded table, or -1
static int32_t fattn_fold_zero_bin(const ggml_tensor * bins) {
    const bool zero_padded = bins->op == GGML_OP_PAD && ggml_get_op_params_i32(bins, 3) > 0 && ggml_get_op_params_i32(bins, 8) == 0;
    return zero_padded ? (int32_t) bins->ne[1] - 1 : -1;
}

// What the kernel reads the bias from: the op's table, or for a folded table an F16 stand-in with the bins as data and
// the rows and sinks as sources (ggml_cuda_fattn_get_kernel_bias).
static const ggml_tensor * fattn_kernel_table(
        ggml_backend_cuda_context & ctx, const ggml_tensor * dst, ggml_cuda_pool_alloc<half2> & rel_bins, ggml_tensor & fold) {
    ggml_tensor * table = dst->src[6];
    if (!fattn_table_is_folded(ctx, table)) {
        return table;
    }
    const ggml_tensor * product = table->src[0];
    const ggml_tensor * bins    = product->src[0];
    const int           n       = (int) (ggml_nelements(bins)/2);

    rel_bins.alloc(n);
    const dim3 blocks((n + FATTN_BIAS_BLOCK_SIZE - 1)/FATTN_BIAS_BLOCK_SIZE, 1, 1);
    k_fattn_fold_bins<<<blocks, FATTN_BIAS_BLOCK_SIZE, 0, ctx.stream()>>>((const float2 *) bins->data, rel_bins.get(), n);
    CUDA_CHECK(cudaGetLastError());

    fold          = *bins;
    fold.type     = GGML_TYPE_F16;
    fold.op       = GGML_OP_NONE;
    fold.data     = rel_bins.get();
    fold.view_src = nullptr;
    fold.src[0]   = product->src[1];
    fold.src[1]   = table->src[1];
    ggml_set_op_params_i32(&fold, 0, fattn_fold_zero_bin(bins));
    ++ctx.fattn_bias_fold_count;
    return &fold;
}

// the attention with the indexed bias read by the kernel, over the whole K/V view
static void fattn_indexed_bias_kernel(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * indices = dst->src[7];
    const int64_t       n       = ggml_nelements(indices);

    ggml_cuda_pool_alloc<uint16_t> bins(ctx.pool(), n);
    const dim3 blocks((unsigned) ((n + FATTN_BIAS_BLOCK_SIZE - 1)/FATTN_BIAS_BLOCK_SIZE), 1, 1);
    k_fattn_bias_bins<<<blocks, FATTN_BIAS_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const int32_t *) indices->data, bins.get(), n, (int) dst->src[6]->ne[0]);
    CUDA_CHECK(cudaGetLastError());

    ggml_cuda_pool_alloc<half2> rel_bins(ctx.pool());
    ggml_tensor fold;
    ggml_tensor bins_t = fattn_bias_bins_tensor(indices, bins.get(), indices->ne[0]);
    ggml_tensor dst_t  = *dst;
    dst_t.src[6] = const_cast<ggml_tensor *>(fattn_kernel_table(ctx, dst, rel_bins, fold));
    dst_t.src[7] = &bins_t;

    ggml_cuda_flash_attn_ext_dispatch(ctx, &dst_t);
    ++ctx.fattn_kernel_bias_count;
}

// Compact indexed-bias attention: queries are split into chunks, each chunk attends only the K/V cells that one of its
// queries can see. A sliding window then costs n_swa + chunk cells per query instead of the whole K/V view.
static constexpr int     FATTN_COMPACT_CHUNK       = 256;
static constexpr int     FATTN_COMPACT_BLOCK_SIZE  = 256;
static constexpr int64_t FATTN_COMPACT_MIN_QUERIES = 2*FATTN_COMPACT_CHUNK;
static constexpr int64_t FATTN_COMPACT_MIN_GAIN    = 2; // the K/V view must be this many times larger than the compact one
static constexpr int64_t FATTN_COMPACT_MAX_EXCESS   = 48ll << 20; // scratch beyond the path without compaction, see
static constexpr int64_t FATTN_COMPACT_FREE_PERCENT = 10;         //     fattn_compact_scratch_fits: bytes, share of the free memory
static constexpr int     FATTN_PREFIX_CHUNKS       = 4;  // chunks per segment of a causal batch
static constexpr int64_t FATTN_PREFIX_MAX_PERCENT  = 90; // the prefixes must save at least a tenth of the K/V view

struct fattn_compact_shape {
    int     n_kv;
    int     n_q;
    int     n_head;
    int     n_head_kv;
    int     n_embd_head_k;
    int     n_embd_head_v;
    int     n_chunks;
    int     n_cap;
};

static __device__ __forceinline__ bool fattn_compact_column_visible(const half * mask, const int64_t s_m1, const int q0, const int k) {
    for (int q = q0; q < q0 + FATTN_COMPACT_CHUNK; ++q) {
        if (__half2float(mask[q*s_m1 + k]) != -INFINITY) {
            return true;
        }
    }
    return false;
}

// flags[chunk][k] = one query of the chunk can see cell k; counts[chunk] = number of such cells,
// counts[n_chunks + chunk] = one past the last of them
static __global__ void k_fattn_compact_flags(
        const half * __restrict__ mask, int32_t * __restrict__ flags, int32_t * __restrict__ counts, const int n_kv, const int64_t s_m1) {
    const int k     = blockIdx.x*blockDim.x + threadIdx.x;
    const int chunk = blockIdx.y;
    if (k >= n_kv) {
        return;
    }
    const bool visible = fattn_compact_column_visible(mask, s_m1, chunk*FATTN_COMPACT_CHUNK, k);
    flags[(int64_t) chunk*n_kv + k] = visible;
    if (visible) {
        atomicAdd(counts + chunk, 1);
        atomicMax(counts + gridDim.y + chunk, k + 1);
    }
}

// lists[chunk] = the visible cells of the chunk in order, padded with -1 up to n_cap
static __global__ void k_fattn_compact_lists(const int32_t * __restrict__ flags, int32_t * __restrict__ lists, const int n_kv, const int n_cap) {
    const int       chunk = blockIdx.x;
    const int32_t * flag  = flags + (int64_t) chunk*n_kv;
    int32_t *       list  = lists + (int64_t) chunk*n_cap;
    int n = 0;
    for (int k = 0; k < n_kv; ++k) {
        if (flag[k]) {
            list[n++] = k;
        }
    }
    for (; n < n_cap; ++n) {
        list[n] = -1;
    }
}

// dst[chunk][head][i] = src[head][lists[chunk][i]], zero for a padded slot; one block per (slot, head, chunk)
static __global__ void k_fattn_compact_gather(
        const half * __restrict__ src, const int32_t * __restrict__ lists, half * __restrict__ dst,
        const int n_embd_head, const int n_cap, const int n_head_kv, const int64_t s_1, const int64_t s_2) {
    const int i     = blockIdx.x;
    const int head  = blockIdx.y;
    const int chunk = blockIdx.z;
    const int k     = lists[(int64_t) chunk*n_cap + i];

    half *       d = dst + (((int64_t) chunk*n_head_kv + head)*n_cap + i)*n_embd_head;
    const half * x = src + head*s_2 + (k < 0 ? 0 : k)*s_1;
    for (int c = threadIdx.x; c < n_embd_head; c += blockDim.x) {
        d[c] = k < 0 ? __float2half(0.0f) : x[c];
    }
}

// a padded slot is masked for every head, whatever the bias table holds
static __device__ __forceinline__ void fattn_compact_mask_slot_off(half * slot, const int n_cap, const int n_head) {
    for (int h = 0; h < n_head; ++h) {
        slot[(int64_t) h*FATTN_COMPACT_CHUNK*n_cap] = __float2half(-INFINITY);
    }
}

// dst[chunk][h][q][i] = mask[q][k] + table[q][h][indices[q][k]] for k = lists[chunk][i], -inf for a padded slot
// one block per query
static __global__ void k_fattn_compact_bias_mask(
        const half * __restrict__ mask, const float * __restrict__ table, const int32_t * __restrict__ indices,
        const int32_t * __restrict__ lists, half * __restrict__ dst, const int n_cap, const int n_head, const int n_bins,
        const int64_t s_m1, const int64_t s_t1, const int64_t s_t2, const int64_t s_i1) {
    const int q     = blockIdx.x;
    const int chunk = q / FATTN_COMPACT_CHUNK;
    const int q_loc = q % FATTN_COMPACT_CHUNK;

    const half *    m    = mask    + q*s_m1;
    const int32_t * idx  = indices + q*s_i1;
    const float *   t    = table   + q*s_t2;
    const int32_t * list = lists   + (int64_t) chunk*n_cap;
    half *          d    = dst     + ((int64_t) chunk*n_head*FATTN_COMPACT_CHUNK + q_loc)*n_cap;

    for (int i = threadIdx.x; i < n_cap; i += blockDim.x) {
        const int k = list[i];
        if (k < 0) {
            fattn_compact_mask_slot_off(d + i, n_cap, n_head);
            continue;
        }
        const float mk = __half2float(m[k]);
        const int   b  = min(max(idx[k], 0), n_bins - 1);
        for (int h = 0; h < n_head; ++h) {
            d[(int64_t) h*FATTN_COMPACT_CHUNK*n_cap + i] = __float2half(mk + t[h*s_t1 + b]);
        }
    }
}

// mask_c[q][i] = mask[q][k] and bins_c[q][i] = indices[q][k] clamped to the table, for k = lists[chunk][i]; a padded slot
// is masked. One block per query.
static __global__ void k_fattn_compact_mask_bins(
        const half * __restrict__ mask, const int32_t * __restrict__ indices, const int32_t * __restrict__ lists,
        half * __restrict__ mask_c, uint16_t * __restrict__ bins_c, const int n_cap, const int n_bins,
        const int64_t s_m1, const int64_t s_i1) {
    const int q     = blockIdx.x;
    const int chunk = q / FATTN_COMPACT_CHUNK;

    const half *    m    = mask    + q*s_m1;
    const int32_t * idx  = indices + q*s_i1;
    const int32_t * list = lists   + (int64_t) chunk*n_cap;
    half *          d_m  = mask_c  + (int64_t) q*n_cap;
    uint16_t *      d_b  = bins_c  + (int64_t) q*n_cap;

    for (int i = threadIdx.x; i < n_cap; i += blockDim.x) {
        const int k = list[i];
        d_m[i] = k < 0 ? __float2half(-INFINITY) : m[k];
        d_b[i] = k < 0 ? 0 : (uint16_t) min(max(idx[k], 0), n_bins - 1);
    }
}

// the compact path is tuned on NVIDIA only
static bool fattn_compact_device_ok(const int device) {
    return GGML_CUDA_CC_IS_NVIDIA(ggml_cuda_info().devices[device].cc);
}

// the caller's bound on the cells one query can see (ggml_flash_attn_ext_set_n_kv_max), 0 for a dense layer
static bool fattn_compact_has_window(const ggml_tensor * dst, const int64_t n_kv) {
    const int64_t n_kv_max = ggml_get_op_params_i32(dst, 4);
    return n_kv_max > 0 && FATTN_COMPACT_MIN_GAIN*n_kv_max <= n_kv;
}

static bool fattn_compact_f16_rows(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F16 && t->nb[0] == sizeof(half) && t->ne[3] == 1;
}

// one sequence of many queries in whole chunks, F16 K/V rows
static bool fattn_compact_applies(const ggml_tensor * dst) {
    if (!fattn_compact_device_ok(ggml_cuda_get_device())) {
        return false;
    }
    const ggml_tensor * Q    = dst->src[0];
    const ggml_tensor * K    = dst->src[1];
    const ggml_tensor * V    = dst->src[2];
    const ggml_tensor * mask = dst->src[3];
    if (mask == nullptr || mask->type != GGML_TYPE_F16 || mask->ne[2] != 1 || dst->src[6]->type != GGML_TYPE_F32 ||
        dst->src[7]->type != GGML_TYPE_I32) {
        return false;
    }
    return Q->ne[3] == 1 && mask->ne[3] == 1 && dst->src[5] == nullptr && Q->ne[1] >= FATTN_COMPACT_MIN_QUERIES &&
           Q->ne[1] % FATTN_COMPACT_CHUNK == 0 && mask->ne[1] >= Q->ne[1] && K->ne[1] == mask->ne[0] && K->ne[1] == V->ne[1] &&
           K->ne[1] >= FATTN_COMPACT_MIN_GAIN*FATTN_COMPACT_CHUNK && fattn_compact_f16_rows(K) && fattn_compact_f16_rows(V);
}

bool ggml_cuda_flash_attn_ext_compact_supported() {
    return ggml_cuda_info().device_count > 0 && fattn_compact_device_ok(0);
}

// what reaches the attention kernel per K/V cell of a query besides K and V
struct fattn_bias_route {
    bool kernel_bias; // the kernel reads the bias of a compacted view: one mask and one bin per cell, else a mask per head
    bool kernel_view; // the kernel reads the bias of the view as it is: the mask of the op and one bin per cell
};

// scratch of the compact path: its masks and bins, K and V per chunk, flags and lists
static int64_t fattn_compact_scratch(const fattn_compact_shape & shape, const int64_t n_cap, const fattn_bias_route route) {
    const int64_t n_slots     = (int64_t) shape.n_q*n_cap;
    const int64_t bias        = route.kernel_bias ? n_slots*(sizeof(half) + sizeof(uint16_t)) : shape.n_head*n_slots*sizeof(half);
    const int64_t kv          = (int64_t) shape.n_chunks*shape.n_head_kv*n_cap*(shape.n_embd_head_k + shape.n_embd_head_v)*sizeof(half);
    const int64_t bookkeeping = (int64_t) shape.n_chunks*(shape.n_kv + n_cap + 1)*sizeof(int32_t);
    return bias + kv + bookkeeping;
}

// scratch of the path that runs without compaction: the bins of the whole view, or a mask per head
static int64_t fattn_dense_scratch(const fattn_compact_shape & shape, const fattn_bias_route route) {
    const int64_t n_cells = (int64_t) shape.n_q*shape.n_kv;
    return route.kernel_view ? n_cells*sizeof(uint16_t) : shape.n_head*n_cells*sizeof(half);
}

static int64_t fattn_free_device_memory() {
    size_t free  = 0;
    size_t total = 0;
    ggml_backend_cuda_get_device_memory(ggml_cuda_get_device(), &free, &total);
    return (int64_t) free;
}

// Compaction must not run out of memory where the path without it would not, so it takes no more scratch than that
// path. The bins of a kernel that reads the bias of the whole view are small, though: against them a sliding window of
// Inkling 2's size needs up to 40 MiB more, which it may take while the device has that memory to spare.
static bool fattn_compact_scratch_fits(const fattn_compact_shape & shape, const int64_t n_cap, const fattn_bias_route route) {
    const int64_t excess = fattn_compact_scratch(shape, n_cap, route) - fattn_dense_scratch(shape, route);
    if (excess <= 0) {
        return true;
    }
    return route.kernel_view && excess <= FATTN_COMPACT_MAX_EXCESS &&
           100*excess <= FATTN_COMPACT_FREE_PERCENT*fattn_free_device_memory();
}

// per chunk: the number of visible cells, then one past the last visible cell
static std::vector<int32_t> fattn_compact_read_counts(const int32_t * counts_dev, const int n_chunks, cudaStream_t stream) {
    std::vector<int32_t> counts(2*n_chunks);
    CUDA_CHECK(cudaMemcpyAsync(counts.data(), counts_dev, counts.size()*sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return counts;
}

static std::vector<int32_t> fattn_compact_scan(
        ggml_backend_cuda_context & ctx, const ggml_tensor * mask, const fattn_compact_shape & shape, int32_t * flags, int32_t * counts) {
    cudaStream_t stream = ctx.stream();
    CUDA_CHECK(cudaMemsetAsync(counts, 0, 2*shape.n_chunks*sizeof(int32_t), stream));

    const dim3 blocks((shape.n_kv + FATTN_COMPACT_BLOCK_SIZE - 1)/FATTN_COMPACT_BLOCK_SIZE, shape.n_chunks, 1);
    k_fattn_compact_flags<<<blocks, FATTN_COMPACT_BLOCK_SIZE, 0, stream>>>(
        (const half *) mask->data, flags, counts, shape.n_kv, mask->nb[1]/sizeof(half));
    CUDA_CHECK(cudaGetLastError());

    return fattn_compact_read_counts(counts, shape.n_chunks, stream);
}

// the cells per chunk that the K/V view shrinks to, or 0 when the view is not sparse enough
static int fattn_compact_capacity(const std::vector<int32_t> & counts, const fattn_compact_shape & shape, const fattn_bias_route route) {
    const int     max_count = *std::max_element(counts.begin(), counts.begin() + shape.n_chunks);
    const int64_t n_cap     = GGML_PAD(std::max(max_count, 1), FATTN_KQ_STRIDE);
    return FATTN_COMPACT_MIN_GAIN*n_cap <= shape.n_kv && fattn_compact_scratch_fits(shape, n_cap, route) ? (int) n_cap : 0;
}

// the K/V prefix that the queries of each segment can see, padded; a causal batch needs less than the whole view
static std::vector<int> fattn_prefix_lengths(const std::vector<int32_t> & counts, const fattn_compact_shape & shape) {
    std::vector<int> lengths;
    for (int chunk = 0; chunk < shape.n_chunks; chunk += FATTN_PREFIX_CHUNKS) {
        const auto first = counts.begin() + shape.n_chunks + chunk;
        const auto last  = counts.begin() + shape.n_chunks + std::min(chunk + FATTN_PREFIX_CHUNKS, shape.n_chunks);
        lengths.push_back((int) std::min<int64_t>(shape.n_kv, GGML_PAD(std::max(*std::max_element(first, last), 1), FATTN_KQ_STRIDE)));
    }
    return lengths;
}

// a causal batch at the end of the view leaves about half a batch of cells unseen per query: without a window the mask
// is scanned only when that is enough to pay for the scan
static bool fattn_prefix_can_gain(const fattn_compact_shape & shape) {
    const int64_t segment = (int64_t) FATTN_PREFIX_CHUNKS*FATTN_COMPACT_CHUNK;
    return 100*(shape.n_q - segment) >= 2*(100 - FATTN_PREFIX_MAX_PERCENT)*shape.n_kv;
}

static fattn_compact_shape fattn_compact_shape_of(const ggml_tensor * dst) {
    const ggml_tensor * Q = dst->src[0];
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_compact_shape shape;
    shape.n_kv          = (int) K->ne[1];
    shape.n_q           = (int) Q->ne[1];
    shape.n_head        = (int) Q->ne[2];
    shape.n_head_kv     = (int) K->ne[2];
    shape.n_embd_head_k = (int) K->ne[0];
    shape.n_embd_head_v = (int) V->ne[0];
    shape.n_chunks      = shape.n_q/FATTN_COMPACT_CHUNK;
    shape.n_cap         = 0;
    return shape;
}

// the mask is scanned for a window given by the caller, or for a batch that the caller calls causal
// (ggml_flash_attn_ext_set_causal_prefix) and that is large enough to gain from prefixes; the kernel variant skips
// the cells after a prefix itself
static bool fattn_compact_scans(const ggml_tensor * dst, const fattn_compact_shape & shape) {
    const bool prefixes = ggml_flash_attn_ext_has_causal_prefix(dst) && !fattn_kernel_bias_applies(dst) && fattn_prefix_can_gain(shape);
    return fattn_compact_has_window(dst, shape.n_kv) || prefixes;
}

bool ggml_cuda_flash_attn_ext_reads_back(const ggml_tensor * dst) {
    return ggml_flash_attn_ext_has_indexed_bias(dst) && fattn_compact_applies(dst) && fattn_compact_scans(dst, fattn_compact_shape_of(dst));
}

static bool fattn_prefix_is_worth_it(const std::vector<int> & lengths, const fattn_compact_shape & shape) {
    int64_t cells = 0;
    for (const int length : lengths) {
        cells += length;
    }
    return 100*cells <= FATTN_PREFIX_MAX_PERCENT*(int64_t) lengths.size()*shape.n_kv;
}

static void fattn_compact_gather(
        const ggml_tensor * src, const int32_t * lists, half * dst, const fattn_compact_shape & shape, cudaStream_t stream) {
    const dim3 blocks(shape.n_cap, shape.n_head_kv, shape.n_chunks);
    const dim3 threads((unsigned) std::min<int64_t>(FATTN_COMPACT_BLOCK_SIZE, GGML_PAD(src->ne[0], WARP_SIZE)), 1, 1);
    k_fattn_compact_gather<<<blocks, threads, 0, stream>>>(
        (const half *) src->data, lists, dst, (int) src->ne[0], shape.n_cap, shape.n_head_kv, src->nb[1]/sizeof(half), src->nb[2]/sizeof(half));
    CUDA_CHECK(cudaGetLastError());
}

static void fattn_compact_bias_mask(const ggml_tensor * dst, const int32_t * lists, half * mask_c, const fattn_compact_shape & shape, cudaStream_t stream) {
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * table   = dst->src[6];
    const ggml_tensor * indices = dst->src[7];
    k_fattn_compact_bias_mask<<<shape.n_q, FATTN_COMPACT_BLOCK_SIZE, 0, stream>>>(
        (const half *) mask->data, (const float *) table->data, (const int32_t *) indices->data, lists, mask_c,
        shape.n_cap, shape.n_head, (int) table->ne[0],
        mask->nb[1]/sizeof(half), table->nb[1]/sizeof(float), table->nb[2]/sizeof(float), indices->nb[1]/sizeof(int32_t));
    CUDA_CHECK(cudaGetLastError());
}

static void fattn_compact_mask_bins(
        const ggml_tensor * dst, const int32_t * lists, half * mask_c, uint16_t * bins_c, const fattn_compact_shape & shape, cudaStream_t stream) {
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * indices = dst->src[7];
    k_fattn_compact_mask_bins<<<shape.n_q, FATTN_COMPACT_BLOCK_SIZE, 0, stream>>>(
        (const half *) mask->data, (const int32_t *) indices->data, lists, mask_c, bins_c, shape.n_cap, (int) dst->src[6]->ne[0],
        mask->nb[1]/sizeof(half), indices->nb[1]/sizeof(int32_t));
    CUDA_CHECK(cudaGetLastError());
}

static ggml_tensor fattn_compact_tensor(const ggml_tensor * like, void * data, const std::array<int64_t, 4> & ne) {
    ggml_tensor t = *like;
    t.data     = data;
    t.view_src = nullptr;
    t.nb[0]    = sizeof(half);
    for (int i = 0; i < 4; ++i) {
        t.ne[i] = ne[i];
        if (i > 0) {
            t.nb[i] = t.nb[i - 1]*t.ne[i - 1];
        }
    }
    return t;
}

// the chunks as sequences of one flash attention: with bins the kernel reads the indexed bias, without them mask_c
// holds it per head
static void fattn_compact_dispatch(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const fattn_compact_shape & shape, half * K_c, half * V_c, half * mask_c,
        uint16_t * bins_c) {
    const ggml_tensor * Q = dst->src[0];
    const int64_t n_mask_heads = bins_c ? 1 : shape.n_head;

    ggml_tensor Q_t = *Q;
    Q_t.ne[1] = FATTN_COMPACT_CHUNK;
    Q_t.ne[3] = shape.n_chunks;
    Q_t.nb[3] = Q->nb[1]*FATTN_COMPACT_CHUNK;

    ggml_tensor K_t    = fattn_compact_tensor(dst->src[1], K_c, { shape.n_embd_head_k, shape.n_cap, shape.n_head_kv, shape.n_chunks });
    ggml_tensor V_t    = fattn_compact_tensor(dst->src[2], V_c, { shape.n_embd_head_v, shape.n_cap, shape.n_head_kv, shape.n_chunks });
    ggml_tensor mask_t = fattn_compact_tensor(dst->src[3], mask_c, { shape.n_cap, FATTN_COMPACT_CHUNK, n_mask_heads, shape.n_chunks });
    ggml_tensor bins_t = fattn_bias_bins_tensor(dst->src[7], bins_c, shape.n_cap);

    ggml_cuda_pool_alloc<half2> rel_bins(ctx.pool());
    ggml_tensor fold;

    ggml_tensor dst_t = *dst;
    dst_t.src[0] = &Q_t;
    dst_t.src[1] = &K_t;
    dst_t.src[2] = &V_t;
    dst_t.src[3] = &mask_t;
    if (bins_c) {
        dst_t.src[6] = const_cast<ggml_tensor *>(fattn_kernel_table(ctx, dst, rel_bins, fold));
        dst_t.src[7] = &bins_t;
    } else {
        dst_t.src[6] = nullptr;
        dst_t.src[7] = nullptr;
        ggml_set_op_params_i32(&dst_t, 5, 0);
    }

    ggml_cuda_flash_attn_ext_dispatch(ctx, &dst_t);
}

static void fattn_indexed_bias_dense(ggml_backend_cuda_context & ctx, ggml_tensor * dst, int64_t q0, int64_t n_q, int64_t n_kv);

// the queries in segments, each over the K/V prefix its queries can see
static void fattn_prefix_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const std::vector<int> & lengths, const fattn_compact_shape & shape) {
    const int64_t segment = (int64_t) FATTN_PREFIX_CHUNKS*FATTN_COMPACT_CHUNK;
    for (size_t i = 0; i < lengths.size(); ++i) {
        const int64_t q0 = (int64_t) i*segment;
        fattn_indexed_bias_dense(ctx, dst, q0, std::min<int64_t>(segment, shape.n_q - q0), lengths[i]);
    }
}

static bool ggml_cuda_flash_attn_ext_compact_indexed_bias(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    cudaStream_t stream = ctx.stream();
    if (!fattn_compact_applies(dst)) {
        return false;
    }
    const ggml_tensor * K = dst->src[1];
    const ggml_tensor * V = dst->src[2];

    fattn_compact_shape shape = fattn_compact_shape_of(dst);
    if (!fattn_compact_scans(dst, shape)) {
        return false;
    }
    const bool has_window  = fattn_compact_has_window(dst, shape.n_kv);
    const bool kernel_bias = fattn_kernel_bias_supported(dst);
    const bool kernel_view = fattn_kernel_bias_applies(dst);

    ggml_cuda_pool_alloc<int32_t> flags(ctx.pool(), (size_t) shape.n_chunks*shape.n_kv);
    ggml_cuda_pool_alloc<int32_t> counts_dev(ctx.pool(), 2*shape.n_chunks);
    const std::vector<int32_t> counts = fattn_compact_scan(ctx, dst->src[3], shape, flags.get(), counts_dev.get());
    ++ctx.fattn_scan_count;
    shape.n_cap = has_window ? fattn_compact_capacity(counts, shape, { kernel_bias, kernel_view }) : 0;
    if (shape.n_cap == 0) {
        const std::vector<int> lengths = fattn_prefix_lengths(counts, shape);
        if (kernel_view || !fattn_prefix_is_worth_it(lengths, shape)) {
            return false;
        }
        fattn_prefix_dispatch(ctx, dst, lengths, shape);
        ++ctx.fattn_prefix_count;
        return true;
    }

    ggml_cuda_pool_alloc<int32_t> lists(ctx.pool(), (size_t) shape.n_chunks*shape.n_cap);
    k_fattn_compact_lists<<<shape.n_chunks, 1, 0, stream>>>(flags.get(), lists.get(), shape.n_kv, shape.n_cap);
    CUDA_CHECK(cudaGetLastError());

    const size_t n_rows = (size_t) shape.n_chunks*shape.n_head_kv*shape.n_cap;
    ggml_cuda_pool_alloc<half> K_c(ctx.pool(), n_rows*shape.n_embd_head_k);
    ggml_cuda_pool_alloc<half> V_c(ctx.pool(), n_rows*shape.n_embd_head_v);
    const size_t n_slots = (size_t) shape.n_q*shape.n_cap;
    ggml_cuda_pool_alloc<half>     mask_c(ctx.pool(), kernel_bias ? n_slots : shape.n_head*n_slots);
    ggml_cuda_pool_alloc<uint16_t> bins_c(ctx.pool());

    fattn_compact_gather(K, lists.get(), K_c.get(), shape, stream);
    fattn_compact_gather(V, lists.get(), V_c.get(), shape, stream);
    if (kernel_bias) {
        bins_c.alloc(n_slots);
        fattn_compact_mask_bins(dst, lists.get(), mask_c.get(), bins_c.get(), shape, stream);
        ++ctx.fattn_kernel_bias_count;
    } else {
        fattn_compact_bias_mask(dst, lists.get(), mask_c.get(), shape, stream);
    }
    fattn_compact_dispatch(ctx, dst, shape, K_c.get(), V_c.get(), mask_c.get(), kernel_bias ? bins_c.get() : nullptr);
    ++ctx.fattn_compact_count;
    return true;
}

// the indexed bias as a mask per head for the queries [q0, q0 + n_q) over the first n_kv cells, then the attention without the bias
static void fattn_indexed_bias_dense(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const int64_t q0, const int64_t n_q, const int64_t n_kv) {
    const ggml_tensor * Q       = dst->src[0];
    const ggml_tensor * mask    = dst->src[3];
    const ggml_tensor * table   = dst->src[6];
    const ggml_tensor * indices = dst->src[7];
    GGML_ASSERT(mask && mask->type == GGML_TYPE_F16 && mask->ne[2] == 1);
    GGML_ASSERT(table->type == GGML_TYPE_F32 && indices->type == GGML_TYPE_I32);
    GGML_ASSERT(q0 == 0 || Q->ne[3] == 1);

    const int64_t n_head   = Q->ne[2];
    const int64_t n_stream = Q->ne[3];

    ggml_cuda_pool_alloc<half> mask_h(ctx.pool(), n_kv*n_q*n_head*n_stream);

    const dim3 blocks((unsigned) n_q, (unsigned) n_stream, 1);
    const dim3 threads((unsigned) std::min<int64_t>(256, GGML_PAD(n_kv, WARP_SIZE)), 1, 1);
    k_fattn_indexed_bias_mask<<<blocks, threads, 0, ctx.stream()>>>(
        (const half *) mask->data + q0*(mask->nb[1]/sizeof(half)), (const float *) table->data + q0*(table->nb[2]/sizeof(float)),
        (const int32_t *) indices->data + q0*(indices->nb[1]/sizeof(int32_t)), mask_h.get(),
        (int) n_kv, (int) n_q, (int) n_head, (int) table->ne[0],
        mask->nb[1]/sizeof(half), mask->nb[3]/sizeof(half), table->nb[1]/sizeof(float), table->nb[2]/sizeof(float), indices->nb[1]/sizeof(int32_t));
    CUDA_CHECK(cudaGetLastError());

    // the same op with the per-head mask and without the indexed bias
    ggml_tensor mask_t = *mask;
    mask_t.data     = mask_h.get();
    mask_t.view_src = nullptr;
    mask_t.ne[0]    = n_kv;
    mask_t.ne[1]    = n_q;
    mask_t.ne[2]    = n_head;
    mask_t.ne[3]    = n_stream;
    mask_t.nb[1]    = n_kv*sizeof(half);
    mask_t.nb[2]    = mask_t.nb[1]*n_q;
    mask_t.nb[3]    = mask_t.nb[2]*n_head;

    ggml_tensor Q_t   = *Q;
    ggml_tensor K_t   = *dst->src[1];
    ggml_tensor V_t   = *dst->src[2];
    ggml_tensor dst_t = *dst;
    if (q0 != 0 || n_q != Q->ne[1] || n_kv != mask->ne[0]) {
        Q_t.data     = (char *) Q->data + q0*Q->nb[1];
        Q_t.ne[1]    = n_q;
        K_t.ne[1]    = n_kv;
        V_t.ne[1]    = n_kv;
        dst_t.data   = (char *) dst->data + q0*dst->nb[2];
        dst_t.ne[2]  = n_q;
        dst_t.src[0] = &Q_t;
        dst_t.src[1] = &K_t;
        dst_t.src[2] = &V_t;
    }
    dst_t.src[3] = &mask_t;
    dst_t.src[6] = nullptr;
    dst_t.src[7] = nullptr;
    ggml_set_op_params_i32(&dst_t, 5, 0);

    ggml_cuda_flash_attn_ext_dispatch(ctx, &dst_t);
}

int ggml_cuda_flash_attn_ext_bias_table_reader(const ggml_cgraph * cgraph, const int i_table) {
    const ggml_tensor * table = cgraph->nodes[i_table];
    if (ggml_node_get_use_count(cgraph, i_table) != 1 || (table->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int i = i_table + 1; i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op == GGML_OP_FLASH_ATTN_EXT && node->src[6] == table && ggml_flash_attn_ext_has_indexed_bias(node)) {
            return i;
        }
    }
    return -1;
}

static bool fattn_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool fattn_node_writes_factor(const ggml_tensor * node, const ggml_tensor * table) {
    const ggml_tensor * product = table->src[0];
    for (const ggml_tensor * factor : { product->src[0], product->src[1], table->src[1] }) {
        if (fattn_tensors_overlap(node, factor)) {
            return true;
        }
    }
    return false;
}

// no node between the table and its reader writes where a factor of the table is
static bool fattn_fold_factors_kept(const ggml_cgraph * cgraph, const int i_table, const int i_reader) {
    for (int i = i_table + 1; i < i_reader; ++i) {
        if (fattn_node_writes_factor(cgraph->nodes[i], cgraph->nodes[i_table])) {
            return false;
        }
    }
    return true;
}

// The fold multiplies F16 factors. Only a product whose graph allows half precision (ggml_prec_set_acc with
// GGML_PREC_F16) has no term that needs wider factors: an F32 one can hold factors out of the F16 range whose product
// is in it.
static bool fattn_fold_precision_allowed(const ggml_tensor * product) {
    return ggml_prec_get_acc(product) == GGML_PREC_F16;
}

bool ggml_cuda_flash_attn_ext_folds_bias_table(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph, const int i_table) {
    const int i_reader = ggml_cuda_flash_attn_ext_bias_table_reader(cgraph, i_table);
    if (i_reader < 0) {
        return false;
    }
    const ggml_tensor * table   = cgraph->nodes[i_table];
    const ggml_tensor * product = table->src[0];
    const ggml_tensor * bins    = product->src[0];
    if (bins->ne[0] != FATTN_BIAS_FOLD_REL || !fattn_fold_precision_allowed(product) ||
        !fattn_kernel_bias_applies(cgraph->nodes[i_reader]) || !fattn_fold_factors_kept(cgraph, i_table, i_reader)) {
        return false;
    }
    ctx.fattn_folded_tables.push_back(table);
    return true;
}

static void fattn_indexed_bias(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_flash_attn_ext_compact_indexed_bias(ctx, dst)) {
        return;
    }
    if (fattn_kernel_bias_applies(dst)) {
        fattn_indexed_bias_kernel(ctx, dst);
        return;
    }
    GGML_ASSERT(!fattn_table_is_folded(ctx, dst->src[6]));
    fattn_indexed_bias_dense(ctx, dst, 0, dst->src[0]->ne[1], dst->src[3]->ne[0]);
}

void ggml_cuda_flash_attn_ext(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_cuda_set_device(ctx.device);
#ifdef GGML_CUDA_H3_FLASH_ATTN
    if (ggml_cuda_try_h3_flash_attn(ctx, dst)) {
        return;
    }
#endif

    if (ggml_flash_attn_ext_has_indexed_bias(dst)) {
        fattn_indexed_bias(ctx, dst);
        std::vector<const ggml_tensor *> & folded = ctx.fattn_folded_tables;
        folded.erase(std::remove(folded.begin(), folded.end(), dst->src[6]), folded.end());
        return;
    }

    ggml_cuda_flash_attn_ext_dispatch(ctx, dst);
}

static void ggml_cuda_flash_attn_ext_dispatch(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    if (ggml_cuda_flash_attn_ext_f8_supported(ggml_cuda_get_device(), dst)) {
        ggml_cuda_flash_attn_ext_f8(ctx, dst);
        return;
    }
    switch (ggml_cuda_get_best_fattn_kernel(ggml_cuda_get_device(), dst)) {
        case BEST_FATTN_KERNEL_NONE:
            GGML_ABORT("fatal error");
        case BEST_FATTN_KERNEL_TILE:
            ggml_cuda_flash_attn_ext_tile(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_VEC:
            ggml_cuda_flash_attn_ext_vec(ctx, dst);
            break;
        case BEST_FATTN_KERNEL_MMA_F16:
            ggml_cuda_flash_attn_ext_mma_f16(ctx, dst);
            break;
    }
}

bool ggml_cuda_flash_attn_ext_supported(int device, const ggml_tensor * dst) {
    return ggml_cuda_get_best_fattn_kernel(device, dst) != BEST_FATTN_KERNEL_NONE;
}
