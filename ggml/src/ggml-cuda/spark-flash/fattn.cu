#include "../convert.cuh"
#include "../fattn.cuh"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <mutex>

#define FLASH_NAMESPACE ggml_spark_flash
#include "flash.h"
#include "flash_fwd_kernel.h"

namespace ggml_spark_flash_impl {
constexpr int heads = 56;
constexpr int channels = 128;
constexpr int row_size = heads * channels;
constexpr int large_tile_min_tokens = 8192;
constexpr float kv_scale = 1.0f / 128.0f;
constexpr size_t scratch_bytes_per_token = row_size * (sizeof(half) + sizeof(float)) + heads * sizeof(float);
constexpr size_t max_scratch_bytes = 768 * 1024 * 1024;

using ggml_spark_flash::Flash_fwd_params;
using large_kernel_traits = Flash_fwd_kernel_traits<channels, 256, 64, 8, false, false, cutlass::half_t>;
using kernel_traits = Flash_fwd_kernel_traits<channels, 128, 64, 4, false, false, cutlass::half_t>;

template <typename Traits>
constexpr size_t shared_memory_bytes = std::max(size_t(Traits::kSmemSize),
                                               size_t(Traits::kBlockM) * channels * sizeof(float));

template <typename Traits>
__global__ void flash_forward(
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        __grid_constant__
#endif
        const Flash_fwd_params params) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    ggml_spark_flash::compute_attn_splitkv<Traits, false, false, false, false, true, false, true, false>(params);
#endif
}

template <typename Traits>
void launch_flash(const Flash_fwd_params & params, cudaStream_t stream) {
    CUDA_CHECK(cudaFuncSetAttribute(flash_forward<Traits>, cudaFuncAttributeMaxDynamicSharedMemorySize, shared_memory_bytes<Traits>));
    const dim3 grid((params.seqlen_q + Traits::kBlockM - 1) / Traits::kBlockM, 1, heads);
    flash_forward<Traits><<<grid, Traits::kNThreads, shared_memory_bytes<Traits>, stream>>>(params);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void pack_q(const float * src, half * dst, int64_t count, int64_t token_stride, int64_t head_stride) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const int64_t token = i / row_size;
        const int64_t head = i / channels % heads;
        dst[i] = __float2half_rn(src[token * token_stride + head * head_stride + i % channels]);
    }
}

template <bool transpose>
__global__ void scale_cast_f16(const float2 * source, half2 * output, int tokens) {
    constexpr int pairs = channels / 2;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * heads * pairs) {
        return;
    }
    int source_index = index;
    if constexpr (transpose) {
        const int token = index / pairs % tokens;
        const int head = index / (pairs * tokens);
        source_index = (token * heads + head) * pairs + index % pairs;
    }
    const float2 value = source[source_index];
    output[index] = __floats2half2_rn(
        __fmaf_rn(value.x, kv_scale, 0.0f),
        __fmaf_rn(value.y, kv_scale, 0.0f));
}

__global__ void unpack_output(const float * source, float * output, int tokens, float scale) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index < tokens * row_size) {
        const int token = index / row_size;
        const int head = index / channels % heads;
        output[index] = source[(head * tokens + token) * channels + index % channels] * scale;
    }
}

bool valid_shape(const ggml_tensor * t, ggml_type type, int64_t tokens) {
    return t->type == type && t->ne[0] == channels && t->ne[1] == tokens && t->ne[2] == heads && t->ne[3] == 1;
}

bool valid_kv(const ggml_tensor * t, int64_t tokens) {
    return valid_shape(t, GGML_TYPE_F16, tokens) && t->nb[0] == sizeof(half) &&
           t->nb[1] % 16 == 0 && t->nb[2] % 16 == 0 && uintptr_t(t->data) % 16 == 0;
}

bool ensure_workspace(ggml_backend_cuda_context & ctx, size_t bytes) {
    if (ctx.h3_flash_workspace_size >= bytes) {
        return true;
    }
    ggml_cuda_release_h3_flash_workspace(ctx);
    const auto status = cudaMalloc(&ctx.h3_flash_workspace, bytes);
    if (status == cudaErrorMemoryAllocation) {
        const auto pending = cudaGetLastError();
        if (pending != cudaSuccess && pending != cudaErrorMemoryAllocation) {
            CUDA_CHECK(pending);
        }
        return false;
    }
    CUDA_CHECK(status);
    ctx.h3_flash_workspace_size = bytes;
    return true;
}

void launch_scale_cast(ggml_backend_cuda_context & ctx, const ggml_tensor * src, ggml_tensor * dst, bool transpose) {
    const int tokens = transpose ? src->ne[2] : src->ne[1];
    constexpr int threads = 256;
    const int blocks = (tokens * heads * (channels / 2) + threads - 1) / threads;
    const auto * input = static_cast<const float2 *>(src->data);
    auto * output = static_cast<half2 *>(dst->data);
    if (transpose) {
        scale_cast_f16<true><<<blocks, threads, 0, ctx.stream()>>>(input, output, tokens);
    } else {
        scale_cast_f16<false><<<blocks, threads, 0, ctx.stream()>>>(input, output, tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

bool flash_attn_enabled(const ggml_backend_cuda_context & ctx) {
    if (ctx.curr_stream_no != 0 || ggml_cuda_info().devices[ctx.device].cc != GGML_CUDA_CC_DGX_SPARK) {
        return false;
    }
    const char * enable = std::getenv("GGML_CUDA_H3_FLASH_ATTN");
    return enable && std::strcmp(enable, "1") == 0;
}

bool valid_token_count(int64_t tokens) {
    return tokens >= 256 && uint64_t(tokens) <= max_scratch_bytes / scratch_bytes_per_token;
}

bool supports_flash_attn(int device, const ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const int64_t tokens = q->ne[1];
    if (dst->src[3] || dst->src[4] || dst->src[5] || dst->src[6] || dst->src[7] ||
        !valid_token_count(tokens) ||
        !valid_shape(q, GGML_TYPE_F32, tokens) || q->nb[0] != sizeof(float) || q->nb[1] % sizeof(float) != 0 ||
        q->nb[2] % sizeof(float) != 0 || !valid_kv(k, tokens) || !valid_kv(v, tokens) ||
        dst->type != GGML_TYPE_F32 || !ggml_is_contiguous(dst)) {
        return false;
    }
    float op_params[3];
    std::memcpy(op_params, dst->op_params, sizeof(op_params));
    const float scale_log2 = op_params[0] * 1.4426950408889634f;
    return op_params[0] > 0.0f && std::isnormal(scale_log2) && op_params[1] == 0.0f && op_params[2] == 0.0f &&
           shared_memory_bytes<kernel_traits> <= ggml_cuda_info().devices[device].smpbo;
}

bool try_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst, ggml_tensor * scaled) {
    if (!flash_attn_enabled(ctx) || !supports_flash_attn(ctx.device, dst)) {
        return false;
    }
    auto stream = ctx.stream();
    cudaStreamCaptureStatus capture;
    CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone) {
        return false;
    }
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * v = dst->src[2];
    const int64_t tokens = q->ne[1];
    float scale;
    std::memcpy(&scale, dst->op_params, sizeof(scale));
    const auto shared_memory_limit = ggml_cuda_info().devices[ctx.device].smpbo;
    const bool large_tile = tokens >= large_tile_min_tokens && shared_memory_bytes<large_kernel_traits> <= shared_memory_limit;
    if (!ensure_workspace(ctx, tokens * scratch_bytes_per_token)) {
        return false;
    }

    const int64_t count = tokens * row_size;
    auto * q_half = static_cast<half *>(ctx.h3_flash_workspace);
    auto * output = reinterpret_cast<float *>(q_half + count);
    constexpr int threads = 256;
    pack_q<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        static_cast<const float *>(q->data), q_half, count, q->nb[1] / sizeof(float), q->nb[2] / sizeof(float));
    CUDA_CHECK(cudaGetLastError());

    Flash_fwd_params params{};
    params.q_ptr = q_half;
    params.k_ptr = k->data;
    params.v_ptr = v->data;
    params.oaccum_ptr = output;
    params.softmax_lseaccum_ptr = output + count;
    params.q_row_stride = params.o_row_stride = row_size;
    params.q_head_stride = params.o_head_stride = channels;
    params.k_row_stride = k->nb[1] / sizeof(half);
    params.v_row_stride = v->nb[1] / sizeof(half);
    params.k_head_stride = k->nb[2] / sizeof(half);
    params.v_head_stride = v->nb[2] / sizeof(half);
    params.b = 1;
    params.h = params.h_k = heads;
    params.h_h_k_ratio = 1;
    params.d = params.d_rounded = channels;
    params.seqlen_q = params.seqlen_k = tokens;
    params.scale_softmax = params.scale_softmax_rp_dropout = scale;
    params.scale_softmax_log2 = scale * 1.4426950408889634f;
    params.p_dropout = params.rp_dropout = 1.0f;
    params.window_size_left = params.window_size_right = -1;
    params.is_seqlens_k_cumulative = true;
    params.num_splits = 1;

    if (large_tile) {
        launch_flash<large_kernel_traits>(params, stream);
    } else {
        launch_flash<kernel_traits>(params, stream);
    }
    unpack_output<<<(count + threads - 1) / threads, threads, 0, stream>>>(
        output, static_cast<float *>(scaled ? scaled->data : dst->data), tokens, scaled ? 1.0f / kv_scale : 1.0f);
    CUDA_CHECK(cudaGetLastError());
    if (tokens >= large_tile_min_tokens) {
        static std::once_flag tile_reported;
        std::call_once(tile_reported, [large_tile, shared_memory_limit] {
            GGML_LOG_DEBUG("H3 Spark FlashAttention long tile shared memory: available=%zu required=%zu\n",
                size_t(shared_memory_limit), shared_memory_bytes<large_kernel_traits>);
            if (large_tile) {
                GGML_LOG_INFO("H3 Spark FlashAttention using 256x64, eight warps\n");
            }
        });
    }

    static std::once_flag reported;
    std::call_once(reported, [tokens] { GGML_LOG_INFO("Spark FlashAttention active: tokens=%lld\n", (long long) tokens); });
    return true;
}

bool scale_matches(const ggml_tensor * node, float expected) {
    if (node->op != GGML_OP_SCALE || node->type != GGML_TYPE_F32 || !ggml_is_contiguous(node)) {
        return false;
    }
    float params[2];
    std::memcpy(params, node->op_params, sizeof(params));
    return params[0] == expected && params[1] == 0.0f;
}

bool tensors_disjoint(const ggml_tensor * a, const ggml_tensor * b) {
    const auto first = reinterpret_cast<uintptr_t>(a->data);
    const auto second = reinterpret_cast<uintptr_t>(b->data);
    return first + ggml_nbytes(a) <= second || second + ggml_nbytes(b) <= first;
}
} // namespace ggml_spark_flash_impl

bool ggml_cuda_graph_uses_h3_flash_attn(const ggml_backend_cuda_context & ctx, const ggml_cgraph * graph) {
    using namespace ggml_spark_flash_impl;
    if (!flash_attn_enabled(ctx)) {
        return false;
    }
    for (int i = 0; i < graph->n_nodes; ++i) {
        const auto * node = graph->nodes[i];
        if (node->op == GGML_OP_FLASH_ATTN_EXT && (node->flags & GGML_TENSOR_FLAG_COMPUTE) &&
            supports_flash_attn(ctx.device, node)) {
            return true;
        }
    }
    return false;
}

void ggml_cuda_release_h3_flash_workspace(ggml_backend_cuda_context & ctx) {
    if (ctx.h3_flash_workspace == nullptr) {
        return;
    }
    ggml_cuda_set_device(ctx.device);
    CUDA_CHECK(cudaFree(ctx.h3_flash_workspace));
    GGML_LOG_DEBUG("H3 Spark FlashAttention released %zu bytes of scratch\n", ctx.h3_flash_workspace_size);
    ctx.h3_flash_workspace = nullptr;
    ctx.h3_flash_workspace_size = 0;
}

bool ggml_cuda_try_h3_flash_attn(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    return ggml_spark_flash_impl::try_flash_attn(ctx, dst, nullptr);
}

int ggml_cuda_try_h3_flash_attn_fusion(ggml_backend_cuda_context & ctx, const ggml_cgraph * graph, int i) {
    using namespace ggml_spark_flash_impl;
    if (i + 1 >= graph->n_nodes || !flash_attn_enabled(ctx)) {
        return 0;
    }
    auto * op = graph->nodes[i];
    auto * next = graph->nodes[i + 1];
    if (op->op == GGML_OP_FLASH_ATTN_EXT && next->src[0] == op && scale_matches(next, 1.0f / kv_scale) &&
            ggml_are_same_shape(op, next) && uintptr_t(next->data) % alignof(float2) == 0 &&
            ggml_can_fuse_subgraph(graph, i, {GGML_OP_FLASH_ATTN_EXT, GGML_OP_SCALE}, {i + 1}) &&
            try_flash_attn(ctx, op, next)) {
        static std::once_flag reported;
        std::call_once(reported, [] { GGML_LOG_INFO("H3 Spark fused FlashAttention output conversion and scale\n"); });
        return 1;
    }
    if (!scale_matches(op, kv_scale)) {
        return 0;
    }
    const auto * src = op->src[0];
    if (src->type != GGML_TYPE_F32 || src->ne[0] != channels || src->ne[3] != 1 ||
            !ggml_is_contiguous(src) || uintptr_t(src->data) % alignof(float2) != 0) {
        return 0;
    }
    const bool transpose = next->op == GGML_OP_ROPE_FLUX && next->src[0] == op && !next->src[1] &&
                           !next->op_params[0] && i + 2 < graph->n_nodes;
    const int nodes_skipped = transpose ? 2 : 1;
    const int j = i + nodes_skipped;
    auto * cast = graph->nodes[j];
    const int64_t tokens = transpose ? src->ne[2] : src->ne[1];
    // A cast can reuse the original F32 allocation once the staged scale has read it.
    // The fused kernel reads and writes in parallel, so it requires disjoint storage.
    if (cast->op != GGML_OP_CPY || cast->src[0] != (transpose ? next : op) ||
            cast->src[1] != cast ||
            !ggml_is_contiguous(cast) || uintptr_t(cast->data) % alignof(half2) != 0 ||
            !tensors_disjoint(src, cast) || !valid_token_count(tokens) ||
            src->ne[transpose ? 1 : 2] != heads ||
            !valid_shape(cast, GGML_TYPE_F16, tokens)) {
        return 0;
    }
    const auto can_fuse = transpose
        ? ggml_can_fuse_subgraph(graph, i, {GGML_OP_SCALE, GGML_OP_ROPE_FLUX, GGML_OP_CPY}, {j})
        : ggml_can_fuse_subgraph(graph, i, {GGML_OP_SCALE, GGML_OP_CPY}, {j});
    if (!can_fuse) {
        return 0;
    }
    launch_scale_cast(ctx, src, cast, transpose);
    static std::once_flag reported_key;
    static std::once_flag reported_value;
    std::call_once(transpose ? reported_value : reported_key, [transpose] {
        GGML_LOG_INFO("H3 Spark fused %s preparation\n", transpose ? "V scale, permutation, and cast" : "K scale and cast");
    });
    return nodes_skipped;
}
