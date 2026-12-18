#include "bias-table.cuh"

#include "ggml-impl.h"

#include <climits>

static constexpr int BIAS_TABLE_BLOCK_SIZE = 256;
static constexpr int BIAS_TABLE_MAX_REL    = 32;
static constexpr int BIAS_TABLE_MAX_ROWS   = 1024; // n_rel * n_head values of one query in shared memory
static constexpr int BIAS_TABLE_MAX_GAP    = 4;    // nodes searched after the MUL_MAT for its SUB

static __device__ __forceinline__ void bias_table_load_rows(const float * rows, float * shared_rows, const int n_values) {
    for (int i = threadIdx.x; i < n_values; i += blockDim.x) {
        shared_rows[i] = rows[i];
    }
}

static __device__ __forceinline__ float bias_table_dot(const float * bin, const float * row, const int n_rel) {
    float sum = 0.0f;
    for (int r = 0; r < n_rel; ++r) {
        sum += bin[r] * row[r];
    }
    return sum;
}

static __device__ __forceinline__ void bias_table_write_bin(
        const float * bins, const float * shared_rows, const float * sinks, float * dst,
        const int b, const int n_rel, const int n_bins, const int n_head) {
    float bin[BIAS_TABLE_MAX_REL];
    for (int r = 0; r < n_rel; ++r) {
        bin[r] = bins[(int64_t) b * n_rel + r];
    }
    for (int h = 0; h < n_head; ++h) {
        dst[(int64_t) h * n_bins + b] = bias_table_dot(bin, shared_rows + h * n_rel, n_rel) - sinks[h];
    }
}

// one block per query and BIAS_TABLE_BLOCK_SIZE bins, so that the table of a single query is spread over the device too
static __global__ void k_bias_table(
        const float * __restrict__ bins, const float * __restrict__ rows, const float * __restrict__ sinks, float * __restrict__ dst,
        const int n_rel, const int n_bins, const int n_head) {
    __shared__ float shared_rows[BIAS_TABLE_MAX_ROWS];

    const int64_t q = blockIdx.x;
    const int     b = blockIdx.y * blockDim.x + threadIdx.x;
    bias_table_load_rows(rows + q * n_head * n_rel, shared_rows, n_head * n_rel);
    __syncthreads();
    if (b < n_bins) {
        bias_table_write_bin(bins, shared_rows, sinks + q * n_head, dst + q * n_head * n_bins, b, n_rel, n_bins, n_head);
    }
}

static bool bias_table_f32_contiguous(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t);
}

static bool bias_table_mul_mat_ok(const ggml_tensor * mm) {
    if (mm->op != GGML_OP_MUL_MAT) {
        return false;
    }
    const ggml_tensor * bins = mm->src[0];
    const ggml_tensor * rows = mm->src[1];
    return bias_table_f32_contiguous(bins) && bias_table_f32_contiguous(rows) && bias_table_f32_contiguous(mm) &&
           bins->ne[2] == 1 && bins->ne[3] == 1 && rows->ne[3] == 1 && bins->ne[0] == rows->ne[0] &&
           bins->ne[0] <= BIAS_TABLE_MAX_REL && rows->ne[0] * rows->ne[1] <= BIAS_TABLE_MAX_ROWS &&
           bins->ne[1] <= INT_MAX && rows->ne[2] <= INT_MAX;
}

static bool bias_table_sub_ok(const ggml_tensor * mm, const ggml_tensor * sub) {
    if (sub->op != GGML_OP_SUB || sub->src[0] != mm) {
        return false;
    }
    const ggml_tensor * sinks = sub->src[1];
    return bias_table_f32_contiguous(sub) && ggml_are_same_shape(sub, mm) && bias_table_f32_contiguous(sinks) &&
           sinks->ne[0] == 1 && sinks->ne[1] == mm->ne[1] && sinks->ne[2] == mm->ne[2] && sinks->ne[3] == 1;
}

int ggml_cuda_bias_table_find_sub(const ggml_cgraph * cgraph, const int i) {
    const ggml_tensor * mm = cgraph->nodes[i];
    if (!bias_table_mul_mat_ok(mm) || ggml_node_get_use_count(cgraph, i) != 1 || (mm->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return -1;
    }
    for (int s = i + 1; s < cgraph->n_nodes && s <= i + BIAS_TABLE_MAX_GAP; ++s) {
        if (bias_table_sub_ok(mm, cgraph->nodes[s])) {
            return s;
        }
    }
    return -1;
}

static const ggml_tensor * bias_table_buffer_owner(const ggml_tensor * t) {
    return t->view_src != nullptr ? t->view_src : t;
}

// an in-place op or a copy computes into the tensor it is a view of, a plain view computes nothing
static bool bias_table_writes_to_view_src(const ggml_tensor * node) {
    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            return false;
        default:
            return node->view_src != nullptr;
    }
}

static bool bias_table_writes_to_input(const ggml_tensor * node, const ggml_tensor * mm) {
    if (!bias_table_writes_to_view_src(node)) {
        return false;
    }
    const ggml_tensor * written = bias_table_buffer_owner(node);
    return written == bias_table_buffer_owner(mm->src[0]) || written == bias_table_buffer_owner(mm->src[1]);
}

bool ggml_cuda_bias_table_inputs_written(const ggml_cgraph * cgraph, const int i, const int sub) {
    const ggml_tensor * mm = cgraph->nodes[i];
    for (int n = i + 1; n < sub; ++n) {
        if (bias_table_writes_to_input(cgraph->nodes[n], mm)) {
            return true;
        }
    }
    return false;
}

static bool bias_table_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

bool ggml_cuda_match_bias_table(const ggml_cgraph * cgraph, const int i, ggml_cuda_bias_table_match & m) {
    if (ggml_cuda_bias_table_find_sub(cgraph, i) != i + 1) {
        return false;
    }
    const ggml_tensor * mm  = cgraph->nodes[i];
    ggml_tensor *       sub = cgraph->nodes[i + 1];
    for (const ggml_tensor * input : { mm->src[0], mm->src[1], sub->src[1] }) {
        if (bias_table_overlap(sub, input)) {
            return false;
        }
    }
    m.bins  = mm->src[0];
    m.rows  = mm->src[1];
    m.sinks = sub->src[1];
    m.dst   = sub;
    return true;
}

void ggml_cuda_op_bias_table(ggml_backend_cuda_context & ctx, const ggml_cuda_bias_table_match & m) {
    const int64_t n_bins = m.bins->ne[1];
    const dim3    grid((unsigned int) m.rows->ne[2], (unsigned int) ((n_bins + BIAS_TABLE_BLOCK_SIZE - 1) / BIAS_TABLE_BLOCK_SIZE), 1);
    k_bias_table<<<grid, BIAS_TABLE_BLOCK_SIZE, 0, ctx.stream()>>>(
        (const float *) m.bins->data, (const float *) m.rows->data, (const float *) m.sinks->data, (float *) m.dst->data,
        (int) m.bins->ne[0], (int) m.bins->ne[1], (int) m.rows->ne[1]);
    CUDA_CHECK(cudaGetLastError());
}
