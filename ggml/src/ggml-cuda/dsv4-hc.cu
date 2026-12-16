#include "common.cuh"
#include "dsv4-hc.cuh"
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
#include "quantize.cuh"
#endif


static constexpr int DSV4_HC = 4;


static __device__ void dsv4_hc_comb_norm_cols(float * comb, float eps) {
    for (int idst = 0; idst < DSV4_HC; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __device__ void dsv4_hc_comb_norm_rows(float * comb, float eps) {
    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            sum += comb[idst + DSV4_HC*isrc];
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            comb[idst + DSV4_HC*isrc] *= inv_sum;
        }
    }
}

static __global__ void dsv4_hc_comb_f32(
        const float * mixes,
        const float * scale,
        const float * base,
        float * dst,
        int64_t n_tokens,
        int64_t sm0,
        int64_t sm1,
        int64_t ss0,
        int64_t sb0,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float eps,
        int32_t n_iter) {
    constexpr int comb_offset = 2*DSV4_HC;

    ggml_cuda_pdl_lc();
    const int64_t it = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;

    if (it >= n_tokens) {
        return;
    }

    ggml_cuda_pdl_sync();

    const float scale_comb = scale[2*ss0];
    float comb[DSV4_HC*DSV4_HC];

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = mixes[(comb_offset + idx)*sm0 + it*sm1] * scale_comb + base[(comb_offset + idx)*sb0];
            comb[idx] = v;
            max = fmaxf(max, v);
        }

        float sum = 0.0f;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            const float v = expf(comb[idx] - max);
            comb[idx] = v;
            sum += v;
        }

        const float inv_sum = 1.0f / sum;
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            comb[idx] = comb[idx] * inv_sum + eps;
        }
    }

    dsv4_hc_comb_norm_cols(comb, eps);
    for (int32_t i = 1; i < n_iter; ++i) {
        dsv4_hc_comb_norm_rows(comb, eps);
        dsv4_hc_comb_norm_cols(comb, eps);
    }

    for (int isrc = 0; isrc < DSV4_HC; ++isrc) {
        for (int idst = 0; idst < DSV4_HC; ++idst) {
            const int idx = idst + DSV4_HC*isrc;
            dst[idst*sd0 + isrc*sd1 + it*sd2] = comb[idx];
        }
    }
}

template <bool gated>
static __global__ void dsv4_hc_pre_f32(
        const float * x,
        const float * weights,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sx2,
        int64_t sw0,
        int64_t sw1,
        int64_t sw2,
        int64_t sd0,
        int64_t sd1,
        float   scale) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0 = ir % n_embd;
    const int64_t it = ir / n_embd;

    float sum = 0.0f;
    for (int64_t ih = 0; ih < hc; ++ih) {
        const float xv = x[i0*sx0 + ih*sx1 + it*sx2];
        float wv;
        if constexpr (gated) {
            wv = 1.0f / (1.0f + expf(-weights[i0*sw0 + ih*sw1 + it*sw2]));
        } else {
            wv = weights[ih*sw0 + it*sw1];
        }
        sum += xv * wv;
    }

    dst[i0*sd0 + it*sd1] = scale * sum;
}

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
// One complete Qwen4 up projection along K. Each pair of 16x8 MMA fragments holds
// the same eight features of all four streams, so the mix needs no warp reduction.
static constexpr int HC_RANK     = 2 * QK8_1_MMQ;
static constexpr int HC_TOKENS   = 64;
static constexpr int HC_ROWS     = 128;
static constexpr int HC_FEATURES = HC_ROWS / DSV4_HC;
static constexpr int HC_WARPS    = 8;

static __global__ void hc_up_mix_q8_0(const block_q8_0 * __restrict__ up,
                                      const int * __restrict__ lo,
                                      const float * __restrict__ x,
                                      float * __restrict__ dst,
                                      int   n_embd,
                                      int   nt,
                                      float scale) {
#    ifdef BLACKWELL_MMA_AVAILABLE
    using frag            = ggml_cuda_mma::tile<16, 8, int>;
    constexpr int  R      = frag::I / 2;
    constexpr int  blocks = HC_RANK / QK8_0;
    constexpr auto config = ggml_cuda_mmq_get_config(GGML_TYPE_Q8_0, HC_TOKENS, false, GGML_PREC_Q8);
    static_assert(config.sram_layout == GGML_CUDA_MMQ_SRAM_LAYOUT_Q8_0 && config.I == HC_ROWS &&
                      config.nthreads == HC_WARPS * WARP_SIZE && config.rows_per_warp() == R * DSV4_HC &&
                      config.K_vram == HC_RANK,
                  "Unexpected Q8_0 MMA tile");
    constexpr int stride = ggml_cuda_mmq_get_sram_stride(config.sram_layout);
    __shared__ __align__(16) int weights[HC_ROWS * stride];
    __shared__ __align__(16) int activations[HC_TOKENS * MMQ_TILE_Y_K];
    const int                    feature = blockIdx.x * HC_FEATURES;
    const int                    token   = blockIdx.y * HC_TOKENS;
    const int                    lane    = threadIdx.x;
    const int                    warp    = threadIdx.y;

    // Load the normal Q8_0 MMQ tile with stream-major rows interleaved in groups of R.
#        pragma unroll
    for (int i = warp; i < HC_ROWS; i += HC_WARPS) {
        const int          row = feature + i / (DSV4_HC * R) * R + i % R + (i / R % DSV4_HC) * n_embd;
        const block_q8_0 * w   = up + row * blocks;
#        pragma unroll
        for (int k = 0; k < blocks; k += WARP_SIZE / QI8_0) {
            weights[i * stride + k * QI8_0 + lane] = get_int_b2(w[k + lane / QI8_0].qs, lane % QI8_0);
        }
        if (lane < blocks) {
            ((float *) weights)[i * stride + blocks * QI8_0 + lane] = w[lane].d;
        }
    }

    float gates[HC_TOKENS * HC_ROWS / (HC_WARPS * WARP_SIZE)] = {};
#        pragma unroll
    for (int half_k = 0; half_k < HC_RANK / QK8_1_MMQ; ++half_k) {
#        pragma unroll
        for (int j = warp * WARP_SIZE + lane; j < HC_TOKENS * MMQ_TILE_Y_K; j += HC_WARPS * WARP_SIZE) {
            activations[j] = token + j / MMQ_TILE_Y_K < nt ? lo[(half_k * nt + token) * MMQ_TILE_Y_K + j] : 0;
        }
        __syncthreads();
        ggml_cuda_mmq_vec_dot_q8_0_q8_1_mma<GGML_TYPE_Q8_0, HC_TOKENS, false, MMQ_Q8_1_DS_LAYOUT_D4>(
            weights, activations, gates, half_k * MMQ_TILE_NE_K);
        __syncthreads();
    }

    const int f = feature + (warp / 2) * R + frag::get_i(0);
#        pragma unroll
    for (int j = 0; j < HC_TOKENS / (2 * frag::J); ++j) {
#        pragma unroll
        for (int l = 0; l < frag::ne / 2; ++l) {
            const int t = token + (2 * j + warp % 2) * frag::J + frag::get_j(l);
            if (t < nt) {
                float sum = 0.0f;
#        pragma unroll
                for (int s = 0; s < DSV4_HC; ++s) {
                    const float g = gates[(j * DSV4_HC + s) * (frag::ne / 2) + l];
                    sum += x[(t * DSV4_HC + s) * n_embd + f] * (1.0f / (1.0f + expf(-g)));
                }
                dst[t * n_embd + f] = scale * sum;
            }
        }
    }
#    else
    GGML_UNUSED_VARS(up, lo, x, dst, n_embd, nt, scale);
    NO_DEVICE_CODE;
#    endif
}
#endif

bool ggml_cuda_try_hc_up_mix(ggml_backend_cuda_context & ctx, const ggml_tensor * up, ggml_tensor * dst) {
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    const auto * w  = up->src[0];
    const auto * lo = up->src[1];
    const auto * x  = dst->src[0];
    const int    cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!blackwell_mma_available(cc) || w->type != GGML_TYPE_Q8_0 || lo->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || up->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || !ggml_is_matrix(w) ||
        !ggml_is_matrix(lo) || w->ne[0] != HC_RANK || x->ne[1] != DSV4_HC || w->ne[1] != x->ne[0] * DSV4_HC ||
        x->ne[0] % HC_FEATURES || lo->ne[1] != x->ne[2] || lo->ne[1] < HC_TOKENS ||
        lo->ne[1] > 65535 * HC_TOKENS ||  // CUDA grid.y limit
        ggml_nelements(x) > INT_MAX || !ggml_is_contiguous(w) || !ggml_is_contiguous(lo) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(dst) || (uintptr_t) w->data % alignof(block_q8_0) ||
        (uintptr_t) lo->data % alignof(float4) || !ggml_cuda_should_use_mmq(w->type, cc, lo->ne[1], 0)) {
        return false;
    }

    const int                            nt     = lo->ne[1];
    const int                            n_embd = x->ne[0];
    ggml_cuda_pool_alloc<block_q8_1_mmq> q(ctx.pool(), nt * (HC_RANK / QK8_1_MMQ));
    quantize_mmq_q8_1_cuda((const float *) lo->data, nullptr, q.get(), w->type, HC_RANK, HC_RANK, 0, 0, HC_RANK, nt, 1,
                           1, ctx.stream());
    CUDA_CHECK(cudaGetLastError());
    const dim3 grid(n_embd / HC_FEATURES, (nt + HC_TOKENS - 1) / HC_TOKENS);
    hc_up_mix_q8_0<<<grid, dim3(WARP_SIZE, HC_WARPS), 0, ctx.stream()>>>(
        (const block_q8_0 *) w->data, (const int *) q.get(), (const float *) x->data, (float *) dst->data, n_embd, nt,
        ggml_get_op_params_f32(dst, 0));
    CUDA_CHECK(cudaGetLastError());
    return true;
#else
    GGML_UNUSED_VARS(ctx, up, dst);
    return false;
#endif
}

// gated: post = gate_scale_out*sigmoid(gate_scale_in*post), the fused SCALE -> SIGMOID -> SCALE chain of qwen4exp
template <bool has_comb, bool gated>
static __global__ void dsv4_hc_post_f32(
        const float * x,
        const float * residual,
        const float * post,
        const float * comb,
        float * dst,
        int64_t n_embd,
        int64_t hc,
        int64_t n_tokens,
        int64_t sx0,
        int64_t sx1,
        int64_t sr0,
        int64_t sr1,
        int64_t sr2,
        int64_t sp0,
        int64_t sp1,
        int64_t sc0,
        int64_t sc1,
        int64_t sc2,
        int64_t sd0,
        int64_t sd1,
        int64_t sd2,
        float gate_scale_in,
        float gate_scale_out) {
    ggml_cuda_pdl_lc();
    const int64_t ir = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t nr = n_embd * hc * n_tokens;

    if (ir >= nr) {
        return;
    }

    ggml_cuda_pdl_sync();

    const int64_t i0   = ir % n_embd;
    const int64_t idst = (ir / n_embd) % hc;
    const int64_t it   = ir / (n_embd * hc);

    float p = post[idst*sp0 + it*sp1];
    if constexpr (gated) {
        p = gate_scale_out * (1.0f / (1.0f + expf(-(gate_scale_in * p))));
    }

    float sum = x[i0*sx0 + it*sx1] * p;
    if constexpr (has_comb) {
        for (int64_t isrc = 0; isrc < hc; ++isrc) {
            sum += residual[i0*sr0 + isrc*sr1 + it*sr2] * comb[idst*sc0 + isrc*sc1 + it*sc2];
        }
    } else {
        sum += residual[i0*sr0 + idst*sr1 + it*sr2];
    }

    dst[i0*sd0 + idst*sd1 + it*sd2] = sum;
}

void ggml_cuda_op_dsv4_hc_comb(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * mixes = dst->src[0];
    const ggml_tensor * scale = dst->src[1];
    const ggml_tensor * base  = dst->src[2];

    GGML_ASSERT(mixes->type == GGML_TYPE_F32);
    GGML_ASSERT(scale->type == GGML_TYPE_F32);
    GGML_ASSERT(base->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    constexpr int64_t hc_mix_dim = (2 + DSV4_HC)*DSV4_HC;

    GGML_ASSERT(mixes->ne[0] == hc_mix_dim);
    GGML_ASSERT(dst->ne[0] == DSV4_HC);
    GGML_ASSERT(dst->ne[1] == DSV4_HC);
    GGML_ASSERT(dst->ne[2] == mixes->ne[1]);
    GGML_ASSERT(scale->ne[0] >= 3);
    GGML_ASSERT(base->ne[0] == hc_mix_dim);

    GGML_TENSOR_LOCALS(size_t, nbm, mixes, nb);
    GGML_TENSOR_LOCALS(size_t, nbs, scale, nb);
    GGML_TENSOR_LOCALS(size_t, nbb, base,  nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,   nb);

    const int64_t n_tokens = mixes->ne[1];
    const float eps = ggml_get_op_params_f32(dst, 0);
    const int32_t n_iter = ggml_get_op_params_i32(dst, 1);

    const int block_size = 256;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((n_tokens + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    ggml_cuda_kernel_launch(dsv4_hc_comb_f32, launch_params,
            (const float *) mixes->data, (const float *) scale->data, (const float *) base->data, (float *) dst->data,
            n_tokens,
            nbm0 / sizeof(float), nbm1 / sizeof(float),
            nbs0 / sizeof(float),
            nbb0 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            eps, n_iter);
}

void ggml_cuda_op_dsv4_hc_pre(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * x       = dst->src[0];
    const ggml_tensor * weights = dst->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(weights->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,       nb);
    GGML_TENSOR_LOCALS(size_t, nbw, weights, nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,     nb);

    const int64_t n_embd   = x->ne[0];
    const int64_t hc       = x->ne[1];
    const int64_t n_tokens = x->ne[2];

    const float scale = ggml_get_op_params_f32(dst, 0);
    const bool  gated = ggml_get_op_params_i32(dst, 1) != 0;

    const int block_size = 256;
    const int64_t nr = n_embd * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = gated ? dsv4_hc_pre_f32<true> : dsv4_hc_pre_f32<false>;
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) weights->data, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float), nbx2 / sizeof(float),
            nbw0 / sizeof(float), nbw1 / sizeof(float), nbw2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float),
            scale);
}

void ggml_cuda_op_dsv4_hc_post(ggml_backend_cuda_context & ctx, ggml_tensor * dst,
        const ggml_tensor * gate_scale_in, const ggml_tensor * gate_scale_out) {
    const ggml_tensor * x        = dst->src[0];
    const ggml_tensor * residual = dst->src[1];
    const ggml_tensor * comb     = dst->src[3];

    // when fused, read the raw post weights from before the SCALE -> SIGMOID -> SCALE chain
    const bool          gated = gate_scale_in != nullptr;
    const ggml_tensor * post  = gated ? gate_scale_in->src[0] : dst->src[2];

    const float gate_in  = gated ? ggml_get_op_params_f32(gate_scale_in,  0) : 1.0f;
    const float gate_out = gated ? ggml_get_op_params_f32(gate_scale_out, 0) : 1.0f;

    GGML_ASSERT(x->type == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type == GGML_TYPE_F32);
    GGML_ASSERT(comb == nullptr || comb->type == GGML_TYPE_F32);
    GGML_ASSERT(dst->type == GGML_TYPE_F32);

    GGML_TENSOR_LOCALS(size_t, nbx, x,        nb);
    GGML_TENSOR_LOCALS(size_t, nbr, residual, nb);
    GGML_TENSOR_LOCALS(size_t, nbp, post,     nb);
    GGML_TENSOR_LOCALS(size_t, nbd, dst,      nb);

    const size_t nbc0 = comb ? comb->nb[0] : 0;
    const size_t nbc1 = comb ? comb->nb[1] : 0;
    const size_t nbc2 = comb ? comb->nb[2] : 0;

    const int64_t n_embd   = x->ne[0];
    const int64_t n_tokens = x->ne[1];
    const int64_t hc       = residual->ne[1];

    const int block_size = 256;
    const int64_t nr = n_embd * hc * n_tokens;
    const dim3 block_dims(block_size, 1, 1);
    const dim3 grid_dims((nr + block_size - 1) / block_size, 1, 1);
    const ggml_cuda_kernel_launch_params launch_params = ggml_cuda_kernel_launch_params(grid_dims, block_dims, 0, ctx.stream());

    auto kernel = comb ? (gated ? dsv4_hc_post_f32<true,  true> : dsv4_hc_post_f32<true,  false>)
                       : (gated ? dsv4_hc_post_f32<false, true> : dsv4_hc_post_f32<false, false>);
    ggml_cuda_kernel_launch(kernel, launch_params,
            (const float *) x->data, (const float *) residual->data,
            (const float *) post->data, comb ? (const float *) comb->data : nullptr, (float *) dst->data,
            n_embd, hc, n_tokens,
            nbx0 / sizeof(float), nbx1 / sizeof(float),
            nbr0 / sizeof(float), nbr1 / sizeof(float), nbr2 / sizeof(float),
            nbp0 / sizeof(float), nbp1 / sizeof(float),
            nbc0 / sizeof(float), nbc1 / sizeof(float), nbc2 / sizeof(float),
            nbd0 / sizeof(float), nbd1 / sizeof(float), nbd2 / sizeof(float),
            gate_in, gate_out);
}
