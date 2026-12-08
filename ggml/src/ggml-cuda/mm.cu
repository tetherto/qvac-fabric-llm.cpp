#include "common-arch.cuh"
#include "common-context.cuh"
#include "common-fastdiv.cuh"
#include "mm.cuh"
#include "convert.cuh"
#include "convrot.cuh"
#include "fp8.cuh"
#include "fusion.cuh"
#include "fwht.cuh"
#include "getrows.cuh"
#include "mm-small.cuh"
#include "mmq-cutlass.cuh"
#include "mmq-few.cuh"
#include "mmvf.cuh"
#include "mmvq.cuh"
#include "unary.cuh"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstring>

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp32_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_bf16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto convert(ggml_type src_type) { return ggml_get_to_fp16_cuda(src_type); }
    static inline auto convert_nc(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

// the output type of the cuBLAS GEMM for a compute type: F32 or the compute type (the BF16 GEMM writes a BF16 dst directly)
static ggml_type ggml_cuda_cublas_preferred_type(const ggml_type compute_type, const ggml_type type_dst, const int cc) {
    switch (compute_type) {
        case GGML_TYPE_F16:
            return cc == GGML_CUDA_CC_VOLTA || GGML_CUDA_CC_IS_RDNA4(cc) || GGML_CUDA_CC_IS_CDNA(cc) ? GGML_TYPE_F32 : GGML_TYPE_F16;
        case GGML_TYPE_BF16:
            return type_dst == GGML_TYPE_BF16 || GGML_CUDA_CC_IS_RDNA3(cc) || GGML_CUDA_CC_IS_RDNA4_M(cc) || GGML_CUDA_CC_IS_CDNA(cc) ?
                GGML_TYPE_BF16 : GGML_TYPE_F32;
        default:
            return GGML_TYPE_F32;
    }
}

// returns true if the GEMM applied the weight scale of dst
// no_scratch: optional. If the scratch memory does not fit, it is set to true and nothing is computed
template<ggml_type compute_type>
static bool ggml_cuda_mul_mat_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                          bool * no_scratch = nullptr) {
    using traits = batched_mul_mat_traits<compute_type>;
    using cuda_t = typename traits::cuda_type;

    // F32 chunks can have padding between rows to preserve the original destination stride.
    GGML_ASSERT(ggml_is_contiguous(dst) ||
        (compute_type == GGML_TYPE_F32 && ggml_is_contiguous_1(dst)));

    // the GEMM writes F32 or the compute type, see ggml_cuda_cublas_preferred_type
    GGML_ASSERT(dst->type == GGML_TYPE_F32 || dst->type == compute_type);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ldc = nb1 / ggml_type_size(dst->type);
    cudaStream_t main_stream = ctx.stream();

    const size_t src0_ts = ggml_type_size(src0->type);
    GGML_ASSERT(nb00 == src0_ts);
    int64_t s01 = nb01 / src0_ts;
    int64_t s02 = nb02 / src0_ts;
    int64_t s03 = nb03 / src0_ts;

    const size_t src1_ts = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == src1_ts);
    int64_t s11 = nb11 / src1_ts;
    int64_t s12 = nb12 / src1_ts;
    int64_t s13 = nb13 / src1_ts;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    if (no_scratch != nullptr) {
        *no_scratch = (src0->type != compute_type && !src0_alloc.try_alloc(ggml_nelements(src0))) ||
                      (src1->type != compute_type && !src1_alloc.try_alloc(ggml_nelements(src1)));
        if (*no_scratch) {
            return false;
        }
    }

    cublasHandle_t cublas_h = ctx.cublas_handle(/*allow_oom =*/ no_scratch != nullptr);
    if (cublas_h == nullptr) {
        *no_scratch = true;
        return false;
    }

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    if (src0->type == compute_type) {
        src0_ptr = (const cuda_t *) src0->data;
    } else {
        if (no_scratch == nullptr) {
            src0_alloc.alloc(ggml_nelements(src0));
        }

        if (ggml_is_contiguously_allocated(src0)) {
            const auto convert_func = traits::convert(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ggml_nelements(src0), main_stream);
            const size_t src0_bs = ggml_blck_size(src0->type);
            s01 *= src0_bs;
            s02 *= src0_bs;
            s03 *= src0_bs;
        } else {
            const auto convert_func = traits::convert_nc(src0->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src0->data, src0_alloc.get(), ne00, ne01, ne02, ne03, s01, s02, s03, main_stream);
            s01 = ne00;
            s02 = ne01*s01;
            s03 = ne02*s02;
            is_src0_cont_2 = true;
        }
        src0_ptr = src0_alloc.get();
    }

    if (src1->type == compute_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        if (no_scratch == nullptr) {
            src1_alloc.alloc(ggml_nelements(src1));
        }

        if (ggml_is_contiguously_allocated(src1)) {
            const auto convert_func = traits::convert(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ggml_nelements(src1), main_stream);
            const size_t src1_bs = ggml_blck_size(src1->type);
            s11 *= src1_bs;
            s12 *= src1_bs;
            s13 *= src1_bs;
        } else {
            const auto convert_func = traits::convert_nc(src1->type);
            GGML_ASSERT(convert_func != nullptr);
            convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
            s11 = ne10;
            s12 = ne11*s11;
            s13 = ne12*s12;
            is_src1_cont_2 = true;
        }
        src1_ptr = src1_alloc.get();
    }

    char * dst_ptr = (char *) dst->data;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    if (dst->type == GGML_TYPE_F32) {
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    }

    bool scale_alpha = false;
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // a per-tensor weight scale is passed as alpha in device memory if the GEMM takes F32 scalars
    // NVIDIA only: the HIP and MUSA headers do not map the pointer mode, and it is not tested there
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    ggml_cuda_pool_alloc<float> beta_dev(ctx.pool());
    if (scale != nullptr && ggml_nelements(scale) == 1 && cu_compute_type == CUBLAS_COMPUTE_32F) {
        GGML_ASSERT(scale->type == GGML_TYPE_F32);
        beta_dev.alloc(1);
        CUDA_CHECK(cudaMemsetAsync(beta_dev.get(), 0, sizeof(float), main_stream));
        alpha = scale->data;
        beta  = beta_dev.get();
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_DEVICE));
        scale_alpha = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    // Theoretically cublasGemmStridedBatchedEx would always work, even for a single matrix.
    // However, for some old NVIDIA and AMD GPUs the strided/Ex GEMM is much slower,
    //     probably because the internal kernel selection logic is suboptimal.
    if (compute_type == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasSgemm(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    (const float *) alpha, (const float *) src0_ptr, s01,
                                           (const float *) src1_ptr, s11,
                    (const float *) beta,  (float       *)  dst_ptr, ldc));
    } else if (ne12 == 1 && ne13 == 1) {
        CUBLAS_CHECK(
            cublasGemmEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                    ne01, ne11, ne10,
                    alpha, src0_ptr, cu_data_type_a, s01,
                           src1_ptr, cu_data_type_b, s11,
                    beta,   dst_ptr, cu_data_type,   ldc,
                    cu_compute_type,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? s03 : s02;
        const int64_t smb = ne12 == 1 ? s13 : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, s01, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11, smb,     // strideB
                beta,   dst_ptr, cu_data_type,   ldc, ne1*ldc, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        const size_t src_type_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        const dim3 block_dims(threads_x, threads_y);

        const dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_ptr,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                s02*src_type_size, s03*src_type_size,
                s12*src_type_size, s13*src_type_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(cublas_h, CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, s01,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ldc,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    if (scale_alpha) {
        CUBLAS_CHECK(cublasSetPointerMode(cublas_h, CUBLAS_POINTER_MODE_HOST));
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    return scale_alpha;
}

// a + b as one rounded F32 add that the compiler cannot merge with the arithmetic around it: the value
// an ADD node stores before a separate GELU_ERF kernel reads it. Same guard as norm_mul_add in norm.cu.
static __device__ __forceinline__ float row_bias_add_exact(const float a, const float b) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
#    pragma clang fp contract(off)
    return a + b;
#else
    return __fadd_rn(a, b);
#endif
}

// The cuBLAS F16 path leaves its result in a half temporary and converts it to the F32 dst.
// These kernels do that conversion and add bias[row] in the same pass, for a following ADD of
// a per-row bias that is fused into the matmul. The sum is the F32 add the unfused ADD does,
// so the result has the same bits.
// gelu_erf: a GELU_ERF node after the ADD is fused too and its result is what gets stored. For the same
// bits as the GELU_ERF op, the sum goes through row_bias_add_exact and the GELU is the device function
// of unary.cu. That call has no contraction pragma around it on purpose: unary.cu compiles the
// expression with the compiler default, which lets nvcc and hipcc contract, and here it must be compiled
// the same way. The clang pragma is lexical, so the one in row_bias_add_exact does not reach it.
template <bool gelu_erf = false>
static __global__ void k_half_to_float_add_row_bias(
        const half * __restrict__ x, const float * __restrict__ bias, float * __restrict__ dst,
        const uint32_t n, const uint3 nrows) {
    const uint32_t i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= n) {
        return;
    }

    if constexpr (gelu_erf) {
        dst[i] =
            ggml_cuda_op_gelu_erf_single(row_bias_add_exact(ggml_cuda_cast<float>(x[i]), bias[fastmodulo(i, nrows)]));
    } else {
        dst[i] = ggml_cuda_cast<float>(x[i]) + bias[fastmodulo(i, nrows)];
    }
}

template <typename T> struct alignas(sizeof(T)*4) row_bias_vec4 { T v[4]; };

// four elements per thread, as convert_unary_cont_vec4
template <bool gelu_erf = false>
static __global__ void k_half_to_float_add_row_bias_vec4(
        const half * __restrict__ x, const float * __restrict__ bias, float * __restrict__ dst,
        const uint32_t n4, const uint3 nrows4) {
    const uint32_t i = blockDim.x*blockIdx.x + threadIdx.x;

    if (i >= n4) {
        return;
    }

    const row_bias_vec4<half>  xv = ((const row_bias_vec4<half>  *) x)[i];
    const row_bias_vec4<float> bv = ((const row_bias_vec4<float> *) bias)[fastmodulo(i, nrows4)];

    row_bias_vec4<float> yv;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if constexpr (gelu_erf) {
            yv.v[j] = ggml_cuda_op_gelu_erf_single(row_bias_add_exact(ggml_cuda_cast<float>(xv.v[j]), bv.v[j]));
        } else {
            yv.v[j] = ggml_cuda_cast<float>(xv.v[j]) + bv.v[j];
        }
    }

    ((row_bias_vec4<float> *) dst)[i] = yv;
}

// x and dst hold n elements in columns of nrows, bias holds nrows.
// The kernels index with uint32_t: the caller keeps n below INT32_MAX.
template <bool gelu_erf>
static void ggml_cuda_half_to_float_add_row_bias(
        const half * x, const float * bias, float * dst, const int64_t n, const int64_t nrows, cudaStream_t stream) {
    GGML_ASSERT(n <= INT32_MAX);

    if (nrows % 4 == 0 &&
        (uintptr_t) x    % alignof(row_bias_vec4<half>)  == 0 &&
        (uintptr_t) bias % alignof(row_bias_vec4<float>) == 0 &&
        (uintptr_t) dst  % alignof(row_bias_vec4<float>) == 0) {
        const int64_t n4 = n/4;
        const int64_t num_blocks = (n4 + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
        k_half_to_float_add_row_bias_vec4<gelu_erf><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(
            x, bias, dst, (uint32_t) n4, init_fastdiv_values(nrows/4));
        return;
    }

    const int64_t num_blocks = (n + CUDA_DEQUANTIZE_BLOCK_SIZE - 1) / CUDA_DEQUANTIZE_BLOCK_SIZE;
    k_half_to_float_add_row_bias<gelu_erf><<<num_blocks, CUDA_DEQUANTIZE_BLOCK_SIZE, 0, stream>>>(
        x, bias, dst, (uint32_t) n, init_fastdiv_values(nrows));
}

// For a matmul route that writes another type than dst: run the route on a temporary tensor of that type, then convert the result into dst.
// bias: optional F32 tensor of dst->ne[0] elements added to every dst column, only from an F16 result to an F32 dst.
// gelu_erf: optional, with a bias only. A contiguous F32 tensor of as many elements as dst that takes
// GELU_ERF of the biased result. dst then only gives the shape and is not written,
// see ggml_cuda_find_mul_mat_cublas_bias_gelu_erf.
template <typename mul_mat_t>
static void ggml_cuda_mul_mat_via_type(ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_type type, const mul_mat_t & mul_mat,
                                       const ggml_tensor * bias = nullptr, const ggml_tensor * gelu_erf = nullptr) {
    GGML_ASSERT(type != dst->type && ggml_is_contiguous(dst));
    GGML_ASSERT(bias == nullptr || (type == GGML_TYPE_F16 && dst->type == GGML_TYPE_F32));
    GGML_ASSERT(gelu_erf == nullptr || bias != nullptr);

    ggml_cuda_pool_alloc<char> dst_alloc(ctx.pool(), ggml_row_size(type, ggml_nelements(dst)));
    ggml_tensor dst_tmp = *dst;
    dst_tmp.type  = type;
    dst_tmp.data  = dst_alloc.get();
    dst_tmp.nb[0] = ggml_type_size(type);
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        dst_tmp.nb[i] = dst_tmp.nb[i - 1]*dst_tmp.ne[i - 1];
    }

    mul_mat(&dst_tmp);
    if (gelu_erf != nullptr) {
        GGML_ASSERT(gelu_erf->type == GGML_TYPE_F32 && ggml_is_contiguous(gelu_erf) &&
                    ggml_nelements(gelu_erf) == ggml_nelements(dst));
        ggml_cuda_half_to_float_add_row_bias<true>(
            (const half *) dst_tmp.data, (const float *) bias->data, (float *) gelu_erf->data, ggml_nelements(dst), dst->ne[0], ctx.stream());
        return;
    }
    if (bias != nullptr) {
        ggml_cuda_half_to_float_add_row_bias<false>(
            (const half *) dst_tmp.data, (const float *) bias->data, (float *) dst->data, ggml_nelements(dst), dst->ne[0], ctx.stream());
        return;
    }
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_get_to_fp32_cuda(type)(dst_tmp.data, (float *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        case GGML_TYPE_BF16:
            ggml_get_to_bf16_cuda(type)(dst_tmp.data, (nv_bfloat16 *) dst->data, ggml_nelements(dst), ctx.stream());
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

static bool ggml_cuda_mul_mat_requests_full_f32(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    return src0->type == GGML_TYPE_F32 && src1->type == GGML_TYPE_F32 && ggml_get_op_params_i32(dst, 3) == GGML_PREC_F32;
}

static bool ggml_cuda_mul_mat_cublas_full_f32(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    CUBLAS_CHECK(cublasSetMathMode(ctx.cublas_handle(), CUBLAS_DEFAULT_MATH));
    const bool scale_applied = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
    CUBLAS_CHECK(cublasSetMathMode(ctx.cublas_handle(), CUBLAS_TF32_TENSOR_OP_MATH));
    return scale_applied;
}

enum class cublas_compute_override { automatic, f32, f16, bf16, invalid };

static cublas_compute_override get_cublas_compute_override(const char * value) {
    if (!value) {
        return cublas_compute_override::automatic;
    }
    std::string normalized = value;
    for (char & c : normalized) {
        c = std::tolower(static_cast<unsigned char>(c));
    }
    if (normalized == "auto") {
        return cublas_compute_override::automatic;
    }
    if (normalized == "f32" || normalized == "fp32") {
        return cublas_compute_override::f32;
    }
    if (normalized == "f16" || normalized == "fp16") {
        return cublas_compute_override::f16;
    }
    if (normalized == "bf16") {
        return cublas_compute_override::bf16;
    }
    return cublas_compute_override::invalid;
}

// the type cuBLAS multiplies in, dst is the MUL_MAT node
static ggml_type ggml_cuda_mul_mat_cublas_compute_type(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int device) {
    const int cc = ggml_cuda_info().devices[device].cc;
    const ggml_prec prec = ggml_prec_get_acc(dst);
    ggml_type compute_type = src0->type;
    if (ggml_is_quantized(compute_type) || ggml_needs_scale(compute_type)) {
        compute_type = fast_fp16_hardware_available(cc) ? GGML_TYPE_F16 : GGML_TYPE_F32;
        if (ggml_cuda_info().devices[device].prefer_fp32_acc) {
            compute_type = GGML_TYPE_BF16;
        }
    } else if (compute_type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc)) {
        compute_type = GGML_TYPE_F32;
    } else if (compute_type == GGML_TYPE_BF16 && !fast_bf16_hardware_available(cc)) {
        if (GGML_CUDA_CC_IS_AMD(cc) && src1->ne[1] > 32) {
            compute_type = GGML_TYPE_F32;
        }
        if (GGML_CUDA_CC_IS_NVIDIA(cc) && src1->ne[1] > (cc >= GGML_CUDA_CC_VOLTA ? 8 : 128)) {
            compute_type = GGML_TYPE_F32;
        }
    }
    // F16 is the only compute type that can not satisfy a request for BF16
    if (prec == GGML_PREC_BF16 && compute_type == GGML_TYPE_F16) {
        compute_type = fast_bf16_hardware_available(cc) ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    } else if (prec == GGML_PREC_F32) {
        compute_type = GGML_TYPE_F32;
    }

    const char * env_c = getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE");
    switch (get_cublas_compute_override(env_c)) {
        case cublas_compute_override::f32: compute_type = GGML_TYPE_F32; break;
        case cublas_compute_override::f16: compute_type = GGML_TYPE_F16; break;
        case cublas_compute_override::bf16: compute_type = GGML_TYPE_BF16; break;
        case cublas_compute_override::invalid:
            GGML_LOG_WARN("%s: unknown value for GGML_CUDA_CUBLAS_COMPUTE_TYPE: %s\n", __func__, env_c);
            break;
        case cublas_compute_override::automatic: break;
    }

    return compute_type;
}

// returns true if the GEMM applied the weight scale of dst
static bool ggml_cuda_mul_mat_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    const ggml_type compute_type = ggml_cuda_mul_mat_cublas_compute_type(src0, src1, dst, ctx.device);

    // if the GEMM writes another type than dst, it writes a temporary tensor that is then converted into dst;
    // the temporary tensor takes this function again so that the F32 GEMM below is chunked for it as well
    const ggml_type type_cublas = ggml_cuda_cublas_preferred_type(compute_type, dst->type, cc);
    if (type_cublas != dst->type) {
        bool scale_applied = false;
        ggml_cuda_mul_mat_via_type(ctx, dst, type_cublas, [&](ggml_tensor * dst_cublas) {
            scale_applied = ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst_cublas);
        });
        return scale_applied;
    }

    constexpr size_t max_src0_convert_size = 512ull * 1024 * 1024;
    const size_t src0_f32_size = ggml_nelements(src0) * sizeof(float);

    if (compute_type == GGML_TYPE_F32 &&
            (src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
            src0_f32_size > max_src0_convert_size) {
        const size_t f32_row_size = src0_f32_size / src0->ne[1];
        const int64_t rows_per_chunk = std::max<int64_t>(1, (int64_t) (max_src0_convert_size / f32_row_size));

        if (rows_per_chunk < src0->ne[1]) {
            ggml_tensor src0_chunk = *src0;
            ggml_tensor dst_chunk = *dst;

            bool scale_applied = false;
            for (int64_t i01 = 0; i01 < src0->ne[1]; i01 += rows_per_chunk) {
                src0_chunk.ne[1] = std::min(rows_per_chunk, src0->ne[1] - i01);
                src0_chunk.data = (char *) src0->data + i01*src0->nb[1];

                dst_chunk.ne[0] = src0_chunk.ne[1];
                dst_chunk.data = (char *) dst->data + i01*dst->nb[0];

                const bool scale_applied_chunk = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, &src0_chunk, src1, &dst_chunk);
                GGML_ASSERT(i01 == 0 || scale_applied_chunk == scale_applied);
                scale_applied = scale_applied_chunk;
            }
            return scale_applied;
        }
    }

    switch (compute_type) {
        case GGML_TYPE_F32:
            if (ggml_cuda_mul_mat_requests_full_f32(src0, src1, dst)) {
                return ggml_cuda_mul_mat_cublas_full_f32(ctx, src0, src1, dst);
            }
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
        case GGML_TYPE_BF16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
        case GGML_TYPE_F16:
            return ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
        default:
            GGML_ABORT("fatal error");
    }
}

// MUL_MAT with F16 weights on the cuBLAS F16 path, then an ADD of a bias with one value per dst row
// (nn.Linear over many tokens). That path ends with a half to F32 conversion of the whole result,
// which can add the bias for free. The checks mirror ggml_cuda_mul_mat and its canonical path so that the
// fused node runs the same GEMM as the unfused one; ggml_cuda_mul_mat_canonical points back here.
bool ggml_cuda_should_fuse_mul_mat_cublas_bias(const ggml_tensor * mm, const ggml_tensor * add) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];

    // the fused path does not apply a weight scale
    if (add->src[0] != mm || ggml_get_src_scale(mm, 0) != nullptr) {
        return false;
    }
    const ggml_tensor * bias = add->src[1];

    if (src0->type != GGML_TYPE_F16 || src1->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32 || bias->type != GGML_TYPE_F32) {
        return false;
    }
    if (bias->ne[0] != mm->ne[0] || ggml_nelements(bias) != mm->ne[0] || !ggml_is_contiguous(bias)) {
        return false;
    }
    if (!ggml_is_contiguous(add) || ggml_nelements(add) > INT32_MAX) {
        return false;
    }

    if (ggml_backend_buft_is_cuda_repacked(ggml_backend_buffer_get_type(src0->buffer)) ||
            ggml_cuda_op_mul_mat_use_convrot_h256(mm) || ggml_cuda_op_mul_mat_use_fwht(mm)) {
        return false;
    }

    // F16 weights have no quantized path: the custom kernels to rule out are MMVF and MMF
    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;
    if (ggml_cuda_should_use_mmvf(src0, src1->type, mm->type, cc, warp_size, src1->ne[1], /*mul_mat_id =*/ false, src1->ne[2]*src1->ne[3]) ||
            ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[1], /*mul_mat_id =*/ false)) {
        return false;
    }

    return ggml_cuda_mul_mat_cublas_compute_type(src0, src1, mm, ggml_cuda_get_device()) == GGML_TYPE_F16 &&
           ggml_cuda_cublas_preferred_type(GGML_TYPE_F16, mm->type, cc) == GGML_TYPE_F16;
}

void ggml_cuda_mul_mat_cublas_f16_bias(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
                                       const ggml_tensor * bias, const ggml_tensor * gelu_erf) {
    ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F16, [&](ggml_tensor * dst_f16) {
        ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst_f16);
    }, bias, gelu_erf);
}

bool ggml_cuda_repacked_mmvq_supported(
        const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst, const int cc) {
    const int64_t max_batch = ggml_cuda_repacked_mmvq_max_batch(src0->type, cc);
    if (!ggml_cuda_cutlass_weight_supported(src0) || src1 == nullptr || dst == nullptr ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        src0->ne[2] != 1 || src0->ne[3] != 1 ||
        src1->ne[0] != src0->ne[0] || src1->ne[1] <= 0 || src1->ne[1] > max_batch ||
        src1->ne[2] != 1 || src1->ne[3] != 1 ||
        dst->ne[0] != src0->ne[1] || dst->ne[1] != src1->ne[1] || dst->ne[2] != 1 || dst->ne[3] != 1 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) || !ggml_is_contiguous(dst)) {
        return false;
    }

    return true;
}

#ifndef GGML_CUDA_FORCE_MMQ
static bool ggml_cuda_h3_bf16_projection_enabled(
        const ggml_backend_cuda_context & ctx, const ggml_tensor * weights, const ggml_tensor * input) {
    constexpr int64_t min_tokens = 1024;
    if (weights->type != GGML_TYPE_Q4_K || !ggml_is_contiguously_allocated(weights) ||
        input->ne[1] < min_tokens || input->ne[2] != 1 || input->ne[3] != 1 ||
        weights->ne[2] != 1 || weights->ne[3] != 1 || ctx.curr_stream_no != 0 ||
        ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_GB10) {
        return false;
    }
    constexpr char prefix[] = "model.diffusion_model.blocks.";
    const char * name = ggml_get_name(weights);
    if (std::strncmp(name, prefix, sizeof(prefix) - 1) != 0) {
        return false;
    }
    const char * layer = name + sizeof(prefix) - 1;
    const size_t digits = std::strspn(layer, "0123456789");
    if (digits == 0) {
        return false;
    }
    const char * projection = layer + digits;
    static constexpr struct {
        const char * suffix;
        int64_t width;
        int64_t rows;
    } projections[] = {
        { ".attn.qkv_proj.weight", 5376, 21504 },
        { ".attn.out_proj.weight", 7168, 5376 },
        { ".mlp.fc1.weight", 5376, 28672 },
        { ".mlp.fc2.weight", 14336, 5376 },
    };
    const bool qualified = std::any_of(std::begin(projections), std::end(projections), [&](const auto & candidate) {
        return weights->ne[0] == candidate.width && weights->ne[1] == candidate.rows &&
               std::strcmp(projection, candidate.suffix) == 0;
    });
    const char * enable = std::getenv("GGML_CUDA_H3_BF16_PROJECTIONS");
    return qualified && enable && std::strcmp(enable, "1") == 0 &&
        get_cublas_compute_override(std::getenv("GGML_CUDA_CUBLAS_COMPUTE_TYPE")) == cublas_compute_override::automatic;
}
#endif

static bool ggml_cuda_mm_small_disabled() {
    static const bool disabled = [] {
        const char * env = getenv("GGML_CUDA_DISABLE_MM_SMALL");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return disabled;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue, cuBLASLt fp8 fold or cuBLAS alpha),
// so the caller can skip the separate ggml_cuda_op_mul_mat_scale pass
static bool ggml_cuda_mul_mat_canonical(
        ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst,
        const ggml_cuda_mmq_shared_src1 * shared_src1 = nullptr) {
    GGML_TENSOR_BINARY_OP_LOCALS

    // mmvq and mmq can fold the weight scale (src[2]) into their epilogue for NVFP4 per-tensor scales, few-row mmq for F8_E4M3
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        (src0->type == GGML_TYPE_NVFP4 || src0->type == GGML_TYPE_F8_E4M3) && ggml_nelements(ggml_get_src_scale(dst, 0)) == 1;
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // Many small F32 products (windowed attention): ahead of MMVF and cuBLAS, which are both slow on them.
    if (!ggml_cuda_mm_small_disabled() &&
        ggml_cuda_should_use_mm_small(src0, src1, dst, ggml_cuda_info().devices[ctx.device].cc)) {
        ggml_cuda_mul_mat_small(ctx, src0, src1, dst);
        return false;
    }

    // If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
    // But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
    // Therefore, in such cases use cuBLAS.
    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
    // MMVQ, MMQ and MMVF (BF16 and FP8 weights) also read a BF16 src1, MMF only an F32 src1
    if (bad_padding_clear || (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) ||
            (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
    }

    const int cc        = ggml_cuda_info().devices[ctx.device].cc;
    const int warp_size = ggml_cuda_info().devices[ctx.device].warp_size;

    // from a per-type number of src1 columns up to 24, few-row MMQ is faster than MMVF (F8_E4M3), MMVQ and MMQ
    const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, nullptr, dst, cc);

    // F16 weights that pass the MMVF and MMF checks below reach cuBLAS. ggml_cuda_should_fuse_mul_mat_cublas_bias
    // repeats these checks to fuse a bias into that call: a new F16 path here must be ruled out there too.
    if (!use_mmq_few && ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne11, /*mul_mat_id =*/ false, ne12*ne13)) {
        // The custom vector kernel can be used over batched cuBLAS GEMM.
        // But this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    // A transposed vector can still use MMVF (i.e. ne01 == 1)
    if (ne01 == 1 && ne11 > MMVF_MAX_BATCH_SIZE && ne2 == 1 && ne3 == 1
            && src0->type == GGML_TYPE_F32
            && ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && ggml_cuda_should_use_mmvf(src1, src0->type, dst->type, cc, warp_size, /*ne11 =*/ 1, /*mul_mat_id =*/ false)) {
        ggml_tensor dst_vec = *dst;
        dst_vec.ne[0] = ne11;
        dst_vec.ne[1] = 1;
        dst_vec.nb[1] = dst_vec.nb[0]*ne11;
        dst_vec.nb[2] = dst_vec.nb[1];
        dst_vec.nb[3] = dst_vec.nb[1];
        ggml_cuda_mul_mat_vec_f(ctx, src1, src0, nullptr, &dst_vec);
        return false;
    }
    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, ne11, /*mul_mat_id =*/ false) &&
            !ggml_cuda_mul_mat_requests_full_f32(src0, src1, dst)) {
        if (dst->type != GGML_TYPE_F32) {
            // MMF writes only F32
            ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst_f32);
            });
            return false;
        }
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
        return false;
    }
    if (!use_mmq_few && ggml_cuda_should_use_mmvq(src0->type, cc, ne11)) {
        const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst, fold ? &fusion : nullptr);
        return fold;
    }
    if (use_mmq_few) {
        ggml_cuda_mul_mat_q_few(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr);
        return scale_fold;
    }
    const bool use_mmq = ggml_cuda_should_use_mmq(src0->type, cc, ne11, /*n_experts =*/ 0);
#ifndef GGML_CUDA_FORCE_MMQ
    if (use_mmq && ggml_prec_get_acc(dst) != GGML_PREC_F32 && ggml_cuda_h3_bf16_projection_enabled(ctx, src0, src1)) {
        bool no_scratch = false;
        const bool scale_applied = ggml_cuda_mul_mat_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst, &no_scratch);
        if (!no_scratch) {
            static std::atomic_flag logged = ATOMIC_FLAG_INIT;
            if (!logged.test_and_set(std::memory_order_relaxed)) {
                GGML_LOG_INFO("H3 BF16 cuBLAS projections active on Spark\n");
            }
            return scale_applied;
        }
        GGML_LOG_DEBUG("H3 BF16 cuBLAS scratch unavailable for %s. Falling back to MMQ.\n", ggml_get_name(src0));
    }
#endif
    if (use_mmq) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst, scale_fold ? &fusion : nullptr, shared_src1);
        return scale_fold;
    }
    if (src0->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
        const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
        const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
        if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale)) {
            return weight_scale != nullptr;
        }
    }
    return ggml_cuda_mul_mat_cublas(ctx, src0, src1, dst);
}

static bool ggml_cuda_mul_mat(ggml_backend_cuda_context &          ctx,
                              const ggml_tensor *                  src0,
                              const ggml_tensor *                  src1,
                              ggml_tensor *                        dst,
                              bool &                               scale_folded,
                              const ggml_cuda_cutlass_activation * activation  = nullptr,
                              const ggml_cuda_mmq_shared_src1 *    shared_src1 = nullptr) {
    scale_folded = false;

    if (activation == nullptr && ggml_cuda_op_mul_mat_use_convrot_h256(dst) &&
        ggml_cuda_op_convrot_h256(ctx, src1, dst)) {
        return true;
    }
    if (ggml_cuda_op_mul_mat_use_fwht(dst) && ggml_cuda_op_fwht(ctx, src1, dst)) {
        return true;
    }

    if (!ggml_backend_buft_is_cuda_repacked(ggml_backend_buffer_get_type(src0->buffer))) {
        if (activation != nullptr && activation->type == GGML_TYPE_F8_E4M3 && ggml_prec_get_acc(dst) != GGML_PREC_F32) {
            const ggml_tensor * w_scale      = ggml_get_src_scale(dst, 0);
            const ggml_tensor * weight_scale = w_scale && ggml_nelements(w_scale) == 1 ? w_scale : nullptr;
            if (ggml_cuda_mul_mat_fp8(ctx, src0, src1, dst, weight_scale, activation->values, (const float *) activation->scales)) {
                scale_folded = weight_scale != nullptr;
                return true;
            }
        }
        if (activation != nullptr && activation->type == GGML_TYPE_F8_E4M3 && src0->type == GGML_TYPE_BF16 &&
                ggml_cuda_mul_mat_fp8_bf16(ctx, src0, src1, dst, activation->values, (const float *) activation->scales)) {
            return true;
        }
        if (activation != nullptr && !activation->src1_written) {
            return false;
        }
        scale_folded = ggml_cuda_mul_mat_canonical(ctx, src0, src1, dst, shared_src1);
        return true;
    }

    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if ((activation == nullptr || activation->src1_written) && ggml_cuda_should_use_mmq_few_repacked(src0, src1, dst, cc)) {
        ggml_cuda_mul_mat_q_few_repacked(ctx, src0, src1, dst);
        return true;
    }
    if (ggml_cuda_repacked_mmvq_supported(src0, src1, dst, cc) &&
        ggml_cuda_should_use_mmvq(src0->type, cc, src1->ne[1])) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
        return true;
    }

    const ggml_cuda_cutlass_result cutlass_result =
        activation != nullptr ? ggml_cuda_cutlass_mul_mat_prequantized(ctx, src0, src1, dst, *activation) :
                                ggml_cuda_cutlass_mul_mat(ctx, src0, src1, dst);
    if (cutlass_result == ggml_cuda_cutlass_result::success) {
        return true;
    }
    if (!ggml_cuda_cutlass_result_can_fallback(cutlass_result) || (activation != nullptr && !activation->src1_written)) {
        return false;
    }
    const auto canonical_buft = ggml_backend_cuda_buffer_type(ctx.device);
    const size_t canonical_size = ggml_backend_buft_get_alloc_size(canonical_buft, src0);
    ggml_cuda_pool_alloc<char> canonical(ctx.pool(), canonical_size);
    if (!ggml_cuda_cutlass_unpack_weight(src0, canonical.get(), ctx.stream())) {
        return false;
    }
    if (canonical_size > ggml_nbytes(src0)) {
        CUDA_CHECK(cudaMemsetAsync(canonical.get() + ggml_nbytes(src0), 0, canonical_size - ggml_nbytes(src0), ctx.stream()));
    }

    ggml_backend_buffer canonical_buffer = *src0->buffer;
    canonical_buffer.buft = canonical_buft;
    canonical_buffer.iface = ggml_backend_cuda_buffer_get_interface();
    ggml_tensor canonical_src0 = *src0;
    canonical_src0.buffer = &canonical_buffer;
    canonical_src0.data = canonical.get();
    canonical_src0.extra = nullptr;
    canonical_src0.view_src = nullptr;
    canonical_src0.view_offs = 0;
    scale_folded = ggml_cuda_mul_mat_canonical(ctx, &canonical_src0, src1, dst);
    return true;
}

// returns true when ggml_cuda_mul_mat_id takes the fallback path that requires stream synchronization
// [TAG_MUL_MAT_ID_CUDA_GRAPHS]
bool ggml_cuda_mul_mat_id_needs_sync(const ggml_tensor * dst, const int cc) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    if ((src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_BF16) || (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_BF16)) {
        return true;
    }

    if (dst->ne[2] <= MMVQ_MAX_BATCH_SIZE) {
        if (ggml_is_quantized(src0->type)) {
            if (dst->ne[2] <= ggml_cuda_mmid_mmvq_max_batch(src0, dst->src[2], cc)) {
                return false;
            }
        } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, dst->ne[2], /*mul_mat_id =*/ true)) {
            return false;
        }
    }

    if (ggml_cuda_should_use_mmq_few(src0, src1, dst->src[2], dst, cc)) {
        return false;
    }

    if (ggml_cuda_should_use_mmq(src0->type, cc, src1->ne[2], /*n_experts=*/src0->ne[2])) {
        return false;
    }

    if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
        return false;
    }

    return true;
}

// returns true if a scaled matmul applied its weight scale in-kernel (mmvq/mmq epilogue fold)
static bool ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32 || dst->type  == GGML_TYPE_BF16);

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc        = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    const int warp_size = ggml_cuda_info().devices[ggml_cuda_get_device()].warp_size;

    // mmvq and mmq can fold the per-expert weight scale (src[3]) into their epilogue for NVFP4
    const bool scale_fold = ggml_get_src_scale(dst, 0) != NULL &&
        src0->type == GGML_TYPE_NVFP4 && ggml_nelements(ggml_get_src_scale(dst, 0)) == src0->ne[2] &&
        ggml_is_contiguous(ggml_get_src_scale(dst, 0));
    ggml_cuda_mm_fusion_args_host fusion = {};
    if (scale_fold) {
        fusion.x_scale   = ggml_get_src_scale(dst, 0);
        fusion.prec_src1 = ggml_prec_get_src(dst, 1);
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if ((src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_BF16) && (dst->type == GGML_TYPE_F32 || dst->type == GGML_TYPE_BF16)) {
        // up to 24 tokens few-row MMQ is faster than MMQ, on DGX Spark also faster than MMVQ
        const bool use_mmq_few = ggml_cuda_should_use_mmq_few(src0, src1, ids, dst, cc);

        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (!use_mmq_few && ne2 <= MMVQ_MAX_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                const int mmvq_mmid_max = ggml_cuda_mmid_mmvq_max_batch(src0, ids, cc);
                if (ne2 <= mmvq_mmid_max) {
                    const bool fold = scale_fold && ggml_cuda_should_fuse_mul_mat_vec_q(dst);
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst, fold ? &fusion : nullptr);
                    return fold;
                }
            } else if (ggml_cuda_should_use_mmvf(src0, src1->type, dst->type, cc, warp_size, ne2, /*mul_mat_id =*/ true)) {
                ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                return false;
            }
        }

        if (use_mmq_few) {
            ggml_cuda_mul_mat_q_few(ctx, src0, src1, ids, dst);
            return false;
        }

        if (ggml_cuda_should_use_mmq(src0->type, cc, ne12, /*n_experts=*/ne02)) {
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst, scale_fold ? &fusion : nullptr);
            return scale_fold;
        }

        if (src1->type == GGML_TYPE_F32 && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            if (dst->type != GGML_TYPE_F32) {
                // MMF writes only F32
                ggml_cuda_mul_mat_via_type(ctx, dst, GGML_TYPE_F32, [&](ggml_tensor * dst_f32) {
                    ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst_f32);
                });
                return false;
            }
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return false;
        }
    }

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    GGML_ASSERT(ggml_cuda_mul_mat_id_needs_sync(dst, cc));
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) || ggml_needs_scale(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(2*ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    // one more row than slots, the zero row of the skipped slots (id -1)
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), (ne2*n_expert_used + 1)*ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                assert(expert_to_use >= -1 && expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] = ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // TODO: removing the break here was done to make duplicate IDs work but this caused a ~10% performance regression, better solution needed.
                    // break;
                }
            }
        }
    }
    // the skipped slots have no sorted row, they take the zero row after the sorted rows
    const int64_t ne_sorted = ids_to_sorted_host.size();
    GGML_ASSERT(ne_sorted <= ne_get_rows);
    ids_to_sorted_host.resize(ne_get_rows);
    for (int32_t & id : ids_from_sorted_host) {
        if (id < 0) {
            id = ne_sorted;
        }
    }
    if (ne_sorted < ne_get_rows) {
        CUDA_CHECK(cudaMemsetAsync(dst_sorted.ptr + ne_sorted*ne0*ts_dst_sorted, 0, ne0*ts_dst_sorted, stream));
    }

    ids_to_sorted_host.insert(ids_to_sorted_host.end(), ids_from_sorted_host.begin(), ids_from_sorted_host.end());

    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, ids_to_sorted_host.data(), 2*ne_get_rows*sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr + 0*ne_get_rows;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + 1*ne_get_rows;

    // only the slots that are not skipped have a sorted row
    if (ne_sorted > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            ne_sorted, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, ne_get_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        memcpy(dst_slice.op_params, dst->op_params, sizeof(dst_slice.op_params));
        dst_slice.op     = GGML_OP_MUL_MAT; // ggml_prec_get_acc/ggml_prec_get_src check the op
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        bool slice_scale_folded;
        GGML_ASSERT(ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice, slice_scale_folded));
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
    return false;
}

// epilogue for a scaled MUL_MAT/MUL_MAT_ID (weight scale in src[2] dense / src[3] id)
#define CUDA_MUL_MAT_SCALE_BLOCK_SIZE 256
template <ggml_type type_dst>
static __global__ void mul_mat_scale_dense(ggml_cuda_float_type_t<type_dst> * dst, const float * scale,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
        int64_t sne0, int64_t sne1, int64_t sne2, int64_t sne3,
        size_t snb0, size_t snb1, size_t snb2, size_t snb3) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2*ne3) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = (i / (ne0*ne1)) % ne2;
    const int64_t i3 = i / (ne0*ne1*ne2);
    const size_t si = (i0 % sne0)*snb0 + (i1 % sne1)*snb1 + (i2 % sne2)*snb2 + (i3 % sne3)*snb3;
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + si));
}

// strides are in bytes; channel_stride is zero for per-expert scalar scales
template <ggml_type type_dst>
static __global__ void mul_mat_scale_id(ggml_cuda_float_type_t<type_dst> * dst, const float * scale, const int32_t * ids,
        int64_t ne0, int64_t ne1, int64_t ne2, int64_t ids_s0, int64_t ids_s1,
        size_t channel_stride, size_t expert_stride) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ne0*ne1*ne2) {
        return;
    }
    const int64_t i0 = i % ne0;
    const int64_t i1 = (i / ne0) % ne1;
    const int64_t i2 = i / (ne0*ne1);
    const int64_t expert = ids[i1*ids_s0 + i2*ids_s1];
    if (expert < 0) {
        return;
    }
    dst[i] = ggml_cuda_cast<dst_t>(ggml_cuda_cast<float>(dst[i]) * *(const float *) ((const char *) scale + i0*channel_stride + expert*expert_stride));
}

template <ggml_type type_dst>
static void ggml_cuda_op_mul_mat_scale_impl(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    typedef ggml_cuda_float_type_t<type_dst> dst_t;

    const bool is_id = dst->op == GGML_OP_MUL_MAT_ID;
    const ggml_tensor * scale = ggml_get_src_scale(dst, 0);
    GGML_ASSERT(scale != NULL && scale->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_is_contiguous(dst));

    dst_t       * dst_d   = (dst_t       *) dst->data;
    const float * scale_d = (const float *) scale->data;
    cudaStream_t  stream  = ctx.stream();

    const int64_t ne0 = dst->ne[0], ne1 = dst->ne[1], ne2 = dst->ne[2], ne3 = dst->ne[3];

    // per-expert scale is indexed through ids (scalar [n_expert] or 2D per-channel [n_out, n_expert]);
    // per-tensor / dense scale is a plain broadcast, for MUL_MAT_ID it also goes through ids to leave the skipped slots (id -1) at zero
    const bool per_channel_expert = is_id && scale->ne[0] == ne0 && scale->ne[1] == dst->src[0]->ne[2];
    const bool per_expert = is_id && (ggml_nelements(scale) == dst->src[0]->ne[2] || per_channel_expert);

    if (is_id) {
        const ggml_tensor * ids = dst->src[2];
        const int64_t total  = ne0*ne1*ne2;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_id<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, (const int32_t *) ids->data, ne0, ne1, ne2,
            ids->nb[0]/sizeof(int32_t), ids->nb[1]/sizeof(int32_t),
            per_channel_expert ? scale->nb[0] : 0, per_channel_expert ? scale->nb[1] : per_expert ? scale->nb[0] : 0);
    } else {
        const int64_t total  = ne0*ne1*ne2*ne3;
        const int64_t blocks = (total + CUDA_MUL_MAT_SCALE_BLOCK_SIZE - 1) / CUDA_MUL_MAT_SCALE_BLOCK_SIZE;
        mul_mat_scale_dense<type_dst><<<blocks, CUDA_MUL_MAT_SCALE_BLOCK_SIZE, 0, stream>>>(
            dst_d, scale_d, ne0, ne1, ne2, ne3,
            scale->ne[0], scale->ne[1], scale->ne[2], scale->ne[3],
            scale->nb[0], scale->nb[1], scale->nb[2], scale->nb[3]);
    }
    CUDA_CHECK(cudaGetLastError());
}

static void ggml_cuda_op_mul_mat_scale(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    switch (dst->type) {
        case GGML_TYPE_F32:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_F32>(ctx, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_op_mul_mat_scale_impl<GGML_TYPE_BF16>(ctx, dst);
            break;
        default:
            GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_op_mul_mat(
        ggml_backend_cuda_context & ctx, ggml_tensor * dst, const ggml_cuda_cutlass_activation * activation,
        const ggml_cuda_mmq_shared_src1 * shared_src1) {
    bool scale_folded = false;
    if (dst->op == GGML_OP_MUL_MAT_ID) {
        scale_folded = ggml_cuda_mul_mat_id(ctx, dst);
    } else if (!ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst, scale_folded, activation, shared_src1)) {
        return false;
    }
    if (ggml_get_src_scale(dst, 0) != nullptr && !scale_folded) {
        ggml_cuda_op_mul_mat_scale(ctx, dst);
    }
    return true;
}
