#include "farthest-point-sample.cuh"
#include "ggml-impl.h"

namespace {

constexpr int block_size = 256;
constexpr int max_points = GGML_FPS_MAX_POINTS;

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
static __device__ __forceinline__ void reduce_best(float & distance, int & point, int & rank) {
    for (int delta = 16; delta > 0; delta >>= 1) {
        const float candidate = __shfl_down_sync(0xffffffffu, distance, delta);
        const int candidate_point = __shfl_down_sync(0xffffffffu, point, delta);
        const int candidate_rank = __shfl_down_sync(0xffffffffu, rank, delta);
        if (candidate > distance || (candidate == distance && candidate_rank < rank)) {
            distance = candidate;
            point = candidate_point;
            rank = candidate_rank;
        }
    }
}
#endif

__global__ void farthest_point_sample(
        const float * input, int32_t * output, int n, int samples, int lanes, float minimum) {
    __shared__ float coordinates[max_points * 3];
    __shared__ float nearest[max_points];
    __shared__ float best_distance[block_size];
    __shared__ int best_point[block_size];
    __shared__ int best_rank[block_size];
    __shared__ int selected;
    const int tid = threadIdx.x;
    input += blockIdx.x * n * 3;
    output += blockIdx.x * samples;

    for (int i = tid; i < n; i += block_size) {
        const float x = input[i * 3];
        const float y = input[i * 3 + 1];
        const float z = input[i * 3 + 2];
        coordinates[i * 3] = x;
        coordinates[i * 3 + 1] = y;
        coordinates[i * 3 + 2] = z;
        nearest[i] = x*x + y*y + z*z > minimum ? INFINITY : -1.0f;
    }
    if (tid == 0) {
        selected = 0;
        output[0] = 0;
    }
    __syncthreads();

    for (int sample = 1; sample < samples; ++sample) {
        const int base = selected * 3;
        const float x = coordinates[base];
        const float y = coordinates[base + 1];
        const float z = coordinates[base + 2];
        int point = 0;
        int rank = n * 512;
        float distance = -1.0f;
        for (int i = tid; i < n; i += block_size) {
            if (nearest[i] < 0.f) {
                continue;
            }
            const float dx = coordinates[i * 3] - x;
            const float dy = coordinates[i * 3 + 1] - y;
            const float dz = coordinates[i * 3 + 2] - z;
            const float candidate = fminf(nearest[i], dx*dx + dy*dy + dz*dz);
            nearest[i] = candidate;
            const int candidate_rank = (__brev(uint32_t(i & (lanes - 1))) >> 23) * n + i;
            if (candidate > distance || (candidate == distance && candidate_rank < rank)) {
                distance = candidate;
                point = i;
                rank = candidate_rank;
            }
        }
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
        reduce_best(distance, point, rank);
        if ((tid & 31) == 0) {
            best_distance[tid / 32] = distance;
            best_point[tid / 32] = point;
            best_rank[tid / 32] = rank;
        }
        __syncthreads();
        if (tid < 32) {
            distance = tid < block_size / 32 ? best_distance[tid] : -1.0f;
            point = tid < block_size / 32 ? best_point[tid] : 0;
            rank = tid < block_size / 32 ? best_rank[tid] : n * 512;
            reduce_best(distance, point, rank);
        }
#else
        best_distance[tid] = distance;
        best_point[tid] = point;
        best_rank[tid] = rank;
        __syncthreads();
        for (int width = block_size / 2; width > 0; width /= 2) {
            if (tid < width) {
                const int other = tid + width;
                if (best_distance[other] > best_distance[tid] ||
                    (best_distance[other] == best_distance[tid] && best_rank[other] < best_rank[tid])) {
                    best_distance[tid] = best_distance[other];
                    best_point[tid] = best_point[other];
                    best_rank[tid] = best_rank[other];
                }
            }
            __syncthreads();
        }
        point = best_point[0];
#endif
        if (tid == 0) {
            selected = point;
            output[sample] = selected;
        }
        __syncthreads();
    }
}

} // namespace

void ggml_cuda_farthest_point_sample(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    GGML_ASSERT(ggml_fps_supported(dst));
    const ggml_tensor * points = dst->src[0];
    const int n = int(points->ne[1]);
    int lanes = 1;
    while (lanes < 512 && lanes * 2 <= n) {
        lanes *= 2;
    }
    farthest_point_sample<<<points->ne[2], block_size, 0, ctx.stream()>>>(
        static_cast<const float *>(points->data), static_cast<int32_t *>(dst->data),
        n, int(dst->ne[0]), lanes, ggml_get_op_params_f32(dst, 0));
}
