#include "depth-mix.cuh"

#include "ggml-impl.h"

#include <array>
#include <climits>

static constexpr int DEPTH_MIX_BLOCK_SIZE   = 1024;
static constexpr int DEPTH_MIX_N_WARPS      = DEPTH_MIX_BLOCK_SIZE / WARP_SIZE;
static constexpr int DEPTH_MIX_MAX_STATES   = 16;
static constexpr int DEPTH_MIX_MAX_QUERIES  = 4;
static constexpr int DEPTH_MIX_MAX_SUMS     = DEPTH_MIX_MAX_STATES * DEPTH_MIX_MAX_QUERIES + 1;
static constexpr int DEPTH_MIX_MAX_NODES    = 10;
static constexpr int DEPTH_MIX_CACHED_STEPS = 3; // channels per thread that stay in registers (Inkling 2: 2304 channels)
static constexpr int DEPTH_MIX_CACHED_EMBD  = DEPTH_MIX_BLOCK_SIZE * DEPTH_MIX_CACHED_STEPS;

struct depth_mix_args {
    const float * stack;
    const float * last;
    const float * queries;
    float *       dst;
    int           n_embd;
    int           n_stack;
    int           n_states;
    int           n_queries;
    float         scale;
    float         eps;
    bool          norm_last;
};

// the channels of a thread: read from memory, or kept from the first read when cached
struct depth_mix_thread_values {
    float states[DEPTH_MIX_MAX_STATES * DEPTH_MIX_CACHED_STEPS];
    float queries[DEPTH_MIX_MAX_QUERIES * DEPTH_MIX_CACHED_STEPS];
};

static __device__ __forceinline__ const float * depth_mix_state(const depth_mix_args & a, const int token, const int s) {
    return s < a.n_stack ? a.stack + ((int64_t) token * a.n_stack + s) * a.n_embd : a.last + (int64_t) token * a.n_embd;
}

static __device__ __forceinline__ void depth_mix_load_queries(const depth_mix_args & a, depth_mix_thread_values & values) {
    int step = 0;
    for (int e = threadIdx.x; e < a.n_embd; e += blockDim.x, ++step) {
        for (int q = 0; q < a.n_queries; ++q) {
            values.queries[step * DEPTH_MIX_MAX_QUERIES + q] = a.queries[(int64_t) q * a.n_embd + e];
        }
    }
}

template <bool cached>
static __device__ __forceinline__ float depth_mix_query(
        const depth_mix_args & a, const depth_mix_thread_values & values, const int q, const int e, const int step) {
    return cached ? values.queries[step * DEPTH_MIX_MAX_QUERIES + q] : a.queries[(int64_t) q * a.n_embd + e];
}

// dots[q] = state^T query over the channels of the thread
template <bool cached>
static __device__ __forceinline__ void depth_mix_thread_dots(
        const depth_mix_args & a, const float * x, const int s, depth_mix_thread_values & values, float * dots) {
    int step = 0;
    for (int e = threadIdx.x; e < a.n_embd; e += blockDim.x, ++step) {
        const float v = x[e];
        if constexpr (cached) {
            values.states[s * DEPTH_MIX_CACHED_STEPS + step] = v;
        }
        for (int q = 0; q < a.n_queries; ++q) {
            dots[q] += v * depth_mix_query<cached>(a, values, q, e, step);
        }
    }
}

// the squares of the last state over the channels of the thread
template <bool cached>
static __device__ __forceinline__ float depth_mix_thread_squares(const depth_mix_args & a, const float * x, depth_mix_thread_values & values) {
    float squares = 0.0f;
    int   step    = 0;
    for (int e = threadIdx.x; e < a.n_embd; e += blockDim.x, ++step) {
        const float v = x[e];
        if constexpr (cached) {
            values.states[(a.n_states - 1) * DEPTH_MIX_CACHED_STEPS + step] = v;
        }
        squares += v * v;
    }
    return squares;
}

// dots[q] = (last_scale * last)^T query over the channels of the thread. The last state is scaled before it is multiplied,
// as RMS_NORM followed by MUL_MAT does: a last state far above its norm would overflow the unscaled product.
template <bool cached>
static __device__ __forceinline__ void depth_mix_thread_last_dots(
        const depth_mix_args & a, const float * x, const float last_scale, const depth_mix_thread_values & values, float * dots) {
    int step = 0;
    for (int e = threadIdx.x; e < a.n_embd; e += blockDim.x, ++step) {
        const float v = last_scale * (cached ? values.states[(a.n_states - 1) * DEPTH_MIX_CACHED_STEPS + step] : x[e]);
        for (int q = 0; q < a.n_queries; ++q) {
            dots[q] += v * depth_mix_query<cached>(a, values, q, e, step);
        }
    }
}

static __device__ __forceinline__ void depth_mix_store_warp_sum(float * warp_sums, const int sum, const float value) {
    const float total = warp_reduce_sum(value);
    if (threadIdx.x % WARP_SIZE == 0) {
        warp_sums[sum * DEPTH_MIX_N_WARPS + threadIdx.x / WARP_SIZE] = total;
    }
}

static __device__ __forceinline__ void depth_mix_store_warp_dots(const depth_mix_args & a, float * warp_sums, const int s, const float * dots) {
    for (int q = 0; q < a.n_queries; ++q) {
        depth_mix_store_warp_sum(warp_sums, s * a.n_queries + q, dots[q]);
    }
}

// the states whose scores need no norm: all of them, or all but a last state that is RMS-normalized here
static __device__ __forceinline__ int depth_mix_n_plain_states(const depth_mix_args & a) {
    return a.norm_last ? a.n_states - 1 : a.n_states;
}

// warp sums of state^T query for every plain state and query, then of the squares of a last state to normalize
template <bool cached>
static __device__ __forceinline__ void depth_mix_plain_warp_sums(
        const depth_mix_args & a, const int token, depth_mix_thread_values & values, float * warp_sums) {
    for (int s = 0; s < depth_mix_n_plain_states(a); ++s) {
        float dots[DEPTH_MIX_MAX_QUERIES] = { 0.0f, 0.0f, 0.0f, 0.0f };
        depth_mix_thread_dots<cached>(a, depth_mix_state(a, token, s), s, values, dots);
        depth_mix_store_warp_dots(a, warp_sums, s, dots);
    }
    if (a.norm_last) {
        const float squares = depth_mix_thread_squares<cached>(a, depth_mix_state(a, token, a.n_states - 1), values);
        depth_mix_store_warp_sum(warp_sums, a.n_states * a.n_queries, squares);
    }
}

// warp sums of the scores of the normalized last state
template <bool cached>
static __device__ __forceinline__ void depth_mix_last_warp_sums(
        const depth_mix_args & a, const int token, const float last_scale, const depth_mix_thread_values & values, float * warp_sums) {
    float dots[DEPTH_MIX_MAX_QUERIES] = { 0.0f, 0.0f, 0.0f, 0.0f };
    depth_mix_thread_last_dots<cached>(a, depth_mix_state(a, token, a.n_states - 1), last_scale, values, dots);
    depth_mix_store_warp_dots(a, warp_sums, a.n_states - 1, dots);
}

static __device__ __forceinline__ float depth_mix_block_sum(const float * warp_sums, const int sum) {
    float total = 0.0f;
    for (int w = 0; w < DEPTH_MIX_N_WARPS; ++w) {
        total += warp_sums[sum * DEPTH_MIX_N_WARPS + w];
    }
    return total;
}

static __device__ __forceinline__ float depth_mix_last_scale(const depth_mix_args & a, const float * sums) {
    if (!a.norm_last) {
        return 1.0f;
    }
    return 1.0f / sqrtf(sums[a.n_states * a.n_queries] / a.n_embd + a.eps);
}

// The product is rounded as the score that SOFT_MAX stores is. Fused into the subtraction of the largest score it would
// leave its rounding error there, and a softmax of large scores would be 0/0.
static __device__ __forceinline__ float depth_mix_score(const depth_mix_args & a, const float * sums, const int s, const int q) {
    return __fmul_rn(a.scale, sums[s * a.n_queries + q]);
}

static __device__ __forceinline__ float depth_mix_max_score(const depth_mix_args & a, const float * sums, const int q) {
    float max_score = -INFINITY;
    for (int s = 0; s < a.n_states; ++s) {
        max_score = fmaxf(max_score, depth_mix_score(a, sums, s, q));
    }
    return max_score;
}

static __device__ __forceinline__ float depth_mix_exp_scores(
        const depth_mix_args & a, const float * sums, const float max_score, const int q, float * weights) {
    float total = 0.0f;
    for (int s = 0; s < a.n_states; ++s) {
        const float value = expf(depth_mix_score(a, sums, s, q) - max_score);
        weights[s * DEPTH_MIX_MAX_QUERIES + q] = value;
        total += value;
    }
    return total;
}

// softmax over the states for query q; the weight of the last state carries its RMS scale, since the states are mixed as read
static __device__ __forceinline__ void depth_mix_query_weights(const depth_mix_args & a, const float * sums, const int q, float * weights) {
    const float max_score = depth_mix_max_score(a, sums, q);
    const float total     = depth_mix_exp_scores(a, sums, max_score, q, weights);
    for (int s = 0; s < a.n_states; ++s) {
        weights[s * DEPTH_MIX_MAX_QUERIES + q] /= total;
    }
    weights[(a.n_states - 1) * DEPTH_MIX_MAX_QUERIES + q] *= depth_mix_last_scale(a, sums);
}

template <bool cached>
static __device__ __forceinline__ void depth_mix_add_states(
        const depth_mix_args & a, const int token, const int e, const int step, const depth_mix_thread_values & values,
        const float * weights, float * mixed) {
    for (int s = 0; s < a.n_states; ++s) {
        const float v = cached ? values.states[s * DEPTH_MIX_CACHED_STEPS + step] : depth_mix_state(a, token, s)[e];
        for (int q = 0; q < a.n_queries; ++q) {
            mixed[q] += weights[s * DEPTH_MIX_MAX_QUERIES + q] * v;
        }
    }
}

template <bool cached>
static __device__ __forceinline__ void depth_mix_write(
        const depth_mix_args & a, const int token, const depth_mix_thread_values & values, const float * weights) {
    float * dst = a.dst + (int64_t) token * a.n_queries * a.n_embd;
    int step = 0;
    for (int e = threadIdx.x; e < a.n_embd; e += blockDim.x, ++step) {
        float mixed[DEPTH_MIX_MAX_QUERIES] = { 0.0f, 0.0f, 0.0f, 0.0f };
        depth_mix_add_states<cached>(a, token, e, step, values, weights, mixed);
        for (int q = 0; q < a.n_queries; ++q) {
            dst[(int64_t) q * a.n_embd + e] = mixed[q];
        }
    }
}

// one block per token; cached keeps the channels of a thread in registers between the scores and the weighted sum
template <bool cached>
static __global__ void depth_mix_f32(const depth_mix_args a) {
    __shared__ float warp_sums[DEPTH_MIX_MAX_SUMS * DEPTH_MIX_N_WARPS];
    __shared__ float sums[DEPTH_MIX_MAX_SUMS];
    __shared__ float weights[DEPTH_MIX_MAX_STATES * DEPTH_MIX_MAX_QUERIES];

    const int token  = blockIdx.x;
    const int n_sums = a.n_states * a.n_queries + 1;

    depth_mix_thread_values values;
    if constexpr (cached) {
        depth_mix_load_queries(a, values);
    }
    depth_mix_plain_warp_sums<cached>(a, token, values, warp_sums);
    __syncthreads();
    if (a.norm_last) {
        if (threadIdx.x == 0) {
            sums[n_sums - 1] = depth_mix_block_sum(warp_sums, n_sums - 1);
        }
        __syncthreads();
        depth_mix_last_warp_sums<cached>(a, token, depth_mix_last_scale(a, sums), values, warp_sums);
        __syncthreads();
    }
    if ((int) threadIdx.x < n_sums - 1) {
        sums[threadIdx.x] = depth_mix_block_sum(warp_sums, threadIdx.x);
    }
    __syncthreads();
    if ((int) threadIdx.x < a.n_queries) {
        depth_mix_query_weights(a, sums, threadIdx.x, weights);
    }
    __syncthreads();
    depth_mix_write<cached>(a, token, values, weights);
}

struct depth_mix_nodes {
    const ggml_tensor * norm    = nullptr;
    const ggml_tensor * concat  = nullptr;
    const ggml_tensor * repeat  = nullptr;
    const ggml_tensor * scores  = nullptr;
    const ggml_tensor * softmax = nullptr;
    const ggml_tensor * trans   = nullptr;
    const ggml_tensor * cont    = nullptr;
    const ggml_tensor * mix     = nullptr;
    const ggml_tensor * permute = nullptr;
    ggml_tensor *       out     = nullptr;
    int                 n_nodes = 0;

    const ggml_tensor * states() const { return scores->src[0]; }
    const ggml_tensor * queries() const { return repeat ? repeat->src[0] : scores->src[1]; }
    const ggml_tensor * stack() const { return concat ? concat->src[0] : states(); }
    const ggml_tensor * last() const { return norm ? norm->src[0] : concat ? concat->src[1] : nullptr; }
};

static bool depth_mix_op_at(const ggml_cgraph * cgraph, const int i, const ggml_op op) {
    return i < cgraph->n_nodes && cgraph->nodes[i]->op == op;
}

static bool depth_mix_core_ops_at(const ggml_cgraph * cgraph, const int i) {
    static constexpr ggml_op core[] = { GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_MUL_MAT };
    for (int k = 0; k < (int) std::size(core); ++k) {
        if (!depth_mix_op_at(cgraph, i + k, core[k])) {
            return false;
        }
    }
    return true;
}

static bool depth_mix_find(const ggml_cgraph * cgraph, const int i, depth_mix_nodes & m) {
    int idx = i;
    if (depth_mix_op_at(cgraph, idx, GGML_OP_RMS_NORM)) {
        m.norm = cgraph->nodes[idx++];
    }
    if (depth_mix_op_at(cgraph, idx, GGML_OP_CONCAT)) {
        m.concat = cgraph->nodes[idx++];
    }
    if (depth_mix_op_at(cgraph, idx, GGML_OP_REPEAT)) {
        m.repeat = cgraph->nodes[idx++];
    }
    if ((m.norm && !m.concat) || !depth_mix_core_ops_at(cgraph, idx)) {
        return false;
    }
    m.scores  = cgraph->nodes[idx];
    m.softmax = cgraph->nodes[idx + 1];
    m.trans   = cgraph->nodes[idx + 2];
    m.cont    = cgraph->nodes[idx + 3];
    m.mix     = cgraph->nodes[idx + 4];
    idx += 5;
    if (depth_mix_op_at(cgraph, idx, GGML_OP_PERMUTE) && depth_mix_op_at(cgraph, idx + 1, GGML_OP_CONT)) {
        m.permute = cgraph->nodes[idx];
        idx += 2;
    }
    m.out     = cgraph->nodes[idx - 1];
    m.n_nodes = idx - i;
    return true;
}

static bool depth_mix_edges_ok(const depth_mix_nodes & m) {
    const bool head_ok = (!m.concat || m.scores->src[0] == m.concat) && (!m.norm || m.concat->src[1] == m.norm);
    const bool core_ok = (!m.repeat || m.scores->src[1] == m.repeat) && m.softmax->src[0] == m.scores &&
                         m.trans->src[0] == m.states() && m.cont->src[0] == m.trans && m.mix->src[0] == m.softmax && m.mix->src[1] == m.cont;
    const bool tail_ok = !m.permute || (m.permute->src[0] == m.mix && m.out->src[0] == m.permute);
    return head_ok && core_ok && tail_ok;
}

static bool depth_mix_f32_contiguous(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool depth_mix_head_ok(const depth_mix_nodes & m) {
    if (!m.concat) {
        return true;
    }
    const ggml_tensor * states = m.states();
    const ggml_tensor * stack  = m.stack();
    const ggml_tensor * last   = m.last();
    return ggml_get_op_params_i32(m.concat, 0) == 1 && depth_mix_f32_contiguous(stack) && depth_mix_f32_contiguous(last) &&
           stack->ne[0] == states->ne[0] && stack->ne[1] >= 1 && stack->ne[1] + 1 == states->ne[1] && stack->ne[2] == states->ne[2] &&
           last->ne[0] == states->ne[0] && last->ne[1] == 1 && last->ne[2] == states->ne[2] && stack->ne[3] == 1 && last->ne[3] == 1;
}

static bool depth_mix_repeat_ok(const depth_mix_nodes & m) {
    const ggml_tensor * states  = m.states();
    const ggml_tensor * queries = m.queries();
    if (!m.repeat) {
        return states->ne[2] == 1;
    }
    return m.repeat->type == GGML_TYPE_F32 && m.repeat->ne[0] == queries->ne[0] && m.repeat->ne[1] == queries->ne[1] &&
           m.repeat->ne[2] == states->ne[2] && m.repeat->ne[3] == 1;
}

static bool depth_mix_inputs_ok(const depth_mix_nodes & m) {
    const ggml_tensor * states  = m.states();
    const ggml_tensor * queries = m.queries();
    return depth_mix_f32_contiguous(states) && depth_mix_f32_contiguous(queries) && states->ne[3] == 1 &&
           states->ne[0] <= INT_MAX && states->ne[2] <= INT_MAX &&
           states->ne[1] <= DEPTH_MIX_MAX_STATES && queries->ne[1] <= DEPTH_MIX_MAX_QUERIES &&
           queries->ne[0] == states->ne[0] && queries->ne[2] == 1 && queries->ne[3] == 1 && depth_mix_head_ok(m) && depth_mix_repeat_ok(m);
}

static bool depth_mix_swaps_01(const ggml_tensor * permute) {
    const int32_t * axes = (const int32_t *) permute->op_params;
    return axes[0] == 1 && axes[1] == 0 && axes[2] == 2 && axes[3] == 3;
}

static bool depth_mix_outputs_ok(const depth_mix_nodes & m) {
    if (m.softmax->src[1] != nullptr || m.softmax->src[2] != nullptr || ggml_get_op_params_f32(m.softmax, 1) != 0.0f) {
        return false;
    }
    const ggml_tensor * states    = m.states();
    const int64_t       n_queries = m.queries()->ne[1];
    if (m.permute ? !depth_mix_swaps_01(m.permute) : n_queries != 1) {
        return false;
    }
    return ggml_are_same_shape(m.cont, m.trans) && m.mix->type == GGML_TYPE_F32 && m.mix->ne[0] == n_queries &&
           m.mix->ne[1] == states->ne[0] && m.mix->ne[2] == states->ne[2] && depth_mix_f32_contiguous(m.out) &&
           ggml_nelements(m.out) == ggml_nelements(m.mix);
}

// no compute node of the block has a reader outside it; without the CONCAT the TRANSPOSE is a view of an input
static bool depth_mix_subgraph_ok(const ggml_cgraph * cgraph, const depth_mix_nodes & m, const int i) {
    std::array<int, DEPTH_MIX_MAX_NODES>     idxs;
    std::array<ggml_op, DEPTH_MIX_MAX_NODES> ops;
    int count = 0;
    for (int k = 0; k < m.n_nodes; ++k) {
        const ggml_tensor * node = cgraph->nodes[i + k];
        if (node != m.trans || m.concat) {
            idxs[count] = i + k;
            ops[count]  = node->op;
            ++count;
        }
    }
    const int outputs[] = { i + m.n_nodes - 1 };
    return ggml_can_fuse_subgraph_ext(cgraph, idxs.data(), count, ops.data(), outputs, 1);
}

static bool depth_mix_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

static bool depth_mix_out_is_apart(const depth_mix_nodes & m) {
    for (const ggml_tensor * input : { m.stack(), m.last(), m.queries() }) {
        if (input && depth_mix_overlap(m.out, input)) {
            return false;
        }
    }
    return true;
}

bool ggml_cuda_depth_mix_starts_at(const enum ggml_op op) {
    return op == GGML_OP_RMS_NORM || op == GGML_OP_CONCAT || op == GGML_OP_REPEAT || op == GGML_OP_MUL_MAT;
}

bool ggml_cuda_match_depth_mix(const ggml_cgraph * cgraph, const int i, ggml_cuda_depth_mix_match & m) {
    depth_mix_nodes nodes;
    if (!ggml_cuda_depth_mix_starts_at(cgraph->nodes[i]->op) || !depth_mix_find(cgraph, i, nodes)) {
        return false;
    }
    if (!depth_mix_edges_ok(nodes) || !depth_mix_inputs_ok(nodes) || !depth_mix_outputs_ok(nodes) ||
        !depth_mix_subgraph_ok(cgraph, nodes, i) || !depth_mix_out_is_apart(nodes)) {
        return false;
    }
    m.stack     = nodes.stack();
    m.last      = nodes.last();
    m.queries   = nodes.queries();
    m.dst       = nodes.out;
    m.scale     = ggml_get_op_params_f32(nodes.softmax, 0);
    m.eps       = nodes.norm ? ggml_get_op_params_f32(nodes.norm, 0) : 0.0f;
    m.norm_last = nodes.norm != nullptr;
    m.n_nodes   = nodes.n_nodes;
    return true;
}

void ggml_cuda_op_depth_mix(ggml_backend_cuda_context & ctx, const ggml_cuda_depth_mix_match & m) {
    depth_mix_args args;
    args.stack     = (const float *) m.stack->data;
    args.last      = m.last ? (const float *) m.last->data : nullptr;
    args.queries   = (const float *) m.queries->data;
    args.dst       = (float *) m.dst->data;
    args.n_embd    = (int) m.stack->ne[0];
    args.n_stack   = (int) m.stack->ne[1];
    args.n_states  = args.n_stack + (m.last ? 1 : 0);
    args.n_queries = (int) m.queries->ne[1];
    args.scale     = m.scale;
    args.eps       = m.eps;
    args.norm_last = m.norm_last;

    const dim3 grid((unsigned int) m.stack->ne[2], 1, 1);
    const dim3 block(DEPTH_MIX_BLOCK_SIZE, 1, 1);
    if (args.n_embd <= DEPTH_MIX_CACHED_EMBD) {
        depth_mix_f32<true><<<grid, block, 0, ctx.stream()>>>(args);
    } else {
        depth_mix_f32<false><<<grid, block, 0, ctx.stream()>>>(args);
    }
}
