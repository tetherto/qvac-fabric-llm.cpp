#include "moe-grouped.cuh"

#ifdef GGML_CUDA_CUTLASS

#include "mmid.cuh"
#include "mmq-cutlass.cuh"
#include "mmq.cuh"
#include "moe-weighted-reduction.cuh"

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

static constexpr int64_t MOE_GROUPED_ROW_PAD       = 128; // rows of an expert start at a block-scale tile
static constexpr int64_t MOE_GROUPED_K_PAD         = 128;
// mean rows per expert from which the block is faster than its nodes one by one: on DGX Spark, Inkling 2 Mini prefill gains
// 1 % at 4 rows (64 tokens), 9 % at 8, 25 % at 32, 39 % at 128; below 4 rows it loses
static constexpr int64_t MOE_GROUPED_MIN_MEAN_ROWS = 8;
static constexpr int     MOE_GROUPED_BLOCK_SIZE    = 256;
static constexpr size_t  MOE_GROUPED_WIDE_LOAD     = 32;  // alignment of the input for 8 floats per load in the quantizer
static constexpr int     MOE_GROUPED_FORWARD_ONLY  = 1;   // sort arguments that only its forward map reads
static constexpr size_t  MOE_GROUPED_FREE_RESERVE  = (size_t) 4 << 30; // device memory that a copy of expert weights leaves free
static constexpr int     MOE_GROUPED_N_WEIGHTS     = 2;   // gate_up and down

// the nodes of the block ahead of the weighted sum, in graph order
enum moe_grouped_node {
    MOE_GROUPED_GATE_UP,            // MUL_MAT_ID
    MOE_GROUPED_GATE_UP_SCALE,      // RESHAPE of the scale per expert
    MOE_GROUPED_GATE_UP_SCALE_ALL,  // REPEAT over the tokens
    MOE_GROUPED_GATE_UP_SCALE_ROWS, // GET_ROWS by the expert ids
    MOE_GROUPED_GATE_UP_SCALED,     // MUL
    MOE_GROUPED_GATE,               // VIEW
    MOE_GROUPED_GATE_IN,            // SCALE
    MOE_GROUPED_GATE_TANH,          // UNARY
    MOE_GROUPED_GATE_OUT,           // SCALE
    MOE_GROUPED_GATE_SIGMOID,       // UNARY
    MOE_GROUPED_GATE_ACT,           // MUL
    MOE_GROUPED_UP,                 // VIEW
    MOE_GROUPED_UP_IN,              // SCALE
    MOE_GROUPED_UP_TANH,            // UNARY
    MOE_GROUPED_UP_OUT,             // SCALE
    MOE_GROUPED_SITU,               // MUL
    MOE_GROUPED_DOWN,               // MUL_MAT_ID
    MOE_GROUPED_DOWN_SCALE,         // RESHAPE
    MOE_GROUPED_DOWN_SCALE_ALL,     // REPEAT
    MOE_GROUPED_DOWN_SCALE_ROWS,    // GET_ROWS
    MOE_GROUPED_REDUCTION,          // first node of the weighted sum
};

static constexpr ggml_op MOE_GROUPED_HEAD_OPS[MOE_GROUPED_REDUCTION] = {
    GGML_OP_MUL_MAT_ID, GGML_OP_RESHAPE, GGML_OP_REPEAT, GGML_OP_GET_ROWS, GGML_OP_MUL,
    GGML_OP_VIEW,       GGML_OP_SCALE,   GGML_OP_UNARY,  GGML_OP_SCALE,    GGML_OP_UNARY, GGML_OP_MUL,
    GGML_OP_VIEW,       GGML_OP_SCALE,   GGML_OP_UNARY,  GGML_OP_SCALE,    GGML_OP_MUL,
    GGML_OP_MUL_MAT_ID, GGML_OP_RESHAPE, GGML_OP_REPEAT, GGML_OP_GET_ROWS,
};

// expert weights in the layout of the grouped GEMM
struct moe_grouped_weights {
    const char *    values       = nullptr;
    const uint8_t * scales       = nullptr;
    size_t          slice_values = 0; // bytes of one expert
    size_t          slice_scales = 0;
};

// a copy of expert weights in the layout of the grouped GEMM
struct moe_grouped_copy {
    void * data        = nullptr;
    size_t source_size = 0;
    int    device      = 0;
    bool   failed      = false; // no memory for it, the block stays off for these weights
};

// by the data of the tensor they copy; the count lets a write to another tensor leave without the lock
static std::mutex                                         moe_grouped_mutex;
static std::unordered_map<const void *, moe_grouped_copy> moe_grouped_copies;
static std::atomic<size_t>                                moe_grouped_copy_count{ 0 };

struct moe_grouped_dims {
    int64_t n_embd;    // values of a token
    int64_t n_gate_up; // gate values, then up values, of a row
    int64_t n_ff;
    int64_t n_out;
    int64_t n_expert;
    int64_t n_expert_used;
    int64_t n_tokens;
    int64_t n_slots;   // a slot is a token and one of the experts it uses
};

// the rows sorted by expert, each expert padded to whole block-scale tiles
struct moe_grouped_rows {
    std::vector<int32_t> counts;       // rows per expert
    std::vector<int32_t> padded_begin; // first padded row of each expert
    std::vector<int32_t> shift;        // padded row minus sorted row, per expert
    int64_t              n_padded = 0;
};

// The sort describes the sorted rows as tiles of at most a given width. With one tile as wide as all rows, that tile is
// the first expert with rows, and the tile of every expert that follows starts at the first sorted row of the expert.
static constexpr int MOE_GROUPED_SEAM_TILES = 1;

// what the sort of the slots by expert leaves on the device
struct moe_grouped_sorted {
    ggml_cuda_pool_alloc<int32_t> slot_rows;   // the sorted row of each slot, later its padded row
    ggml_cuda_pool_alloc<int32_t> row_slots;   // the slot of each sorted row, which the block does not read
    ggml_cuda_pool_alloc<ggml_cuda_mm_id_tile_spec> tiles; // the seam tile, then one tile per expert

    moe_grouped_sorted(ggml_cuda_pool & pool, const moe_grouped_dims & dims) :
        slot_rows(pool, dims.n_slots), row_slots(pool, dims.n_slots), tiles(pool, MOE_GROUPED_SEAM_TILES + dims.n_expert) {}
};

struct moe_grouped_sizes {
    size_t x_values;
    size_t x_scales;
    size_t h_values;
    size_t h_scales;
};

// the buffers over the padded rows; the pool frees in the reverse order
struct moe_grouped_buffers {
    ggml_cuda_pool_alloc<int32_t>     shift;
    ggml_cuda_pool_alloc<float>       factors_up;   // per slot: the gate_up scale of its expert
    ggml_cuda_pool_alloc<float>       factors_down; // per slot: the down scale of its expert times its router weight
    ggml_cuda_pool_alloc<uint8_t>     x_values;
    ggml_cuda_pool_alloc<uint8_t>     x_scales;
    ggml_cuda_pool_alloc<float>       x_row_scales;
    ggml_cuda_pool_alloc<nv_bfloat16> gate_up;
    ggml_cuda_pool_alloc<uint8_t>     h_values;
    ggml_cuda_pool_alloc<uint8_t>     h_scales;
    ggml_cuda_pool_alloc<float>       h_row_scales;
    ggml_cuda_pool_alloc<nv_bfloat16> down;

    moe_grouped_buffers(ggml_cuda_pool & pool, const moe_grouped_dims & dims, const int64_t n_padded, const moe_grouped_sizes & sizes) :
        shift(pool, dims.n_expert),
        factors_up(pool, dims.n_slots),
        factors_down(pool, dims.n_slots),
        x_values(pool, sizes.x_values),
        x_scales(pool, sizes.x_scales),
        x_row_scales(pool, n_padded),
        gate_up(pool, n_padded*dims.n_gate_up),
        h_values(pool, sizes.h_values),
        h_scales(pool, sizes.h_scales),
        h_row_scales(pool, n_padded),
        down(pool, n_padded*dims.n_out) {}
};

// one grouped GEMM over the padded rows
struct moe_grouped_gemm {
    const uint8_t *     values;
    const uint8_t *     scales;
    const float *       row_scales;
    nv_bfloat16 *       dst;
    moe_grouped_weights weights;
    int64_t             k;
    int64_t             n;
};

// per slot: its padded row and the scales that its rows of gate_up and down are multiplied by
static __global__ void k_moe_grouped_slots(
        const int32_t * __restrict__ ids, const int32_t * __restrict__ shift, const float * __restrict__ scale_up,
        const float * __restrict__ scale_down, const float * __restrict__ weights, int32_t * __restrict__ slot_rows,
        float * __restrict__ factors_up, float * __restrict__ factors_down, const int n_expert_used, const int64_t stride_ids,
        const int64_t n_slots) {
    const int64_t slot = (int64_t) blockIdx.x*blockDim.x + threadIdx.x;
    if (slot >= n_slots) {
        return;
    }
    const int32_t expert = ids[(slot / n_expert_used)*stride_ids + slot % n_expert_used];
    slot_rows[slot]     += shift[expert];
    factors_up[slot]     = scale_up[expert];
    factors_down[slot]   = scale_down[expert]*weights[slot];
}

// one column of the experts of a token: the sum over its slots of factors[slot]*experts[slot_rows[slot]]
static __device__ __forceinline__ float moe_grouped_slot_sum(
        const nv_bfloat16 * __restrict__ experts, const int32_t * __restrict__ slot_rows, const float * __restrict__ factors,
        const int64_t first_slot, const int n_expert_used, const int64_t n_out, const int64_t col) {
    float sum = 0.0f;
    for (int used = 0; used < n_expert_used; ++used) {
        const int64_t slot = first_slot + used;
        sum += __bfloat162float(experts[(int64_t) slot_rows[slot]*n_out + col])*factors[slot];
    }
    return sum;
}

// one block per token and MOE_GROUPED_BLOCK_SIZE columns of dst
static __global__ void k_moe_grouped_reduce(
        const nv_bfloat16 * __restrict__ experts, const int32_t * __restrict__ slot_rows, const float * __restrict__ factors,
        float * __restrict__ dst, const int64_t n_out, const int n_expert_used) {
    const int64_t token = blockIdx.x;
    const int64_t col   = (int64_t) blockIdx.y*blockDim.x + threadIdx.x;
    if (col < n_out) {
        dst[token*n_out + col] = moe_grouped_slot_sum(experts, slot_rows, factors, token*n_expert_used, n_expert_used, n_out, col);
    }
}

static bool moe_grouped_enabled() {
    static const bool enabled = [] {
        const char * env = getenv("GGML_CUDA_MOE_GROUPED");
        return env == nullptr || atoi(env) != 0;
    }();
    return enabled;
}

static bool moe_grouped_device_supported(const int device) {
    return moe_grouped_enabled() && ggml_cuda_cutlass_compiled() && blackwell_mma_available(ggml_cuda_info().devices[device].cc);
}

bool ggml_cuda_moe_grouped_supported(const int device) {
    return moe_grouped_device_supported(device);
}

// a weight that no graph node writes, in canonical blocks, with the K and N the grouped GEMM takes
static bool moe_grouped_weight_supported(const ggml_tensor * weight) {
    return weight->type == GGML_TYPE_NVFP4 && ggml_is_contiguous(weight) && weight->ne[3] == 1 &&
           weight->ne[0] % MOE_GROUPED_K_PAD == 0 && weight->ne[1] % MOE_GROUPED_ROW_PAD == 0 &&
           weight->op == GGML_OP_NONE && weight->view_src == nullptr && weight->buffer != nullptr &&
           ggml_cuda_moe_grouped_buffer_tracked(weight->buffer) &&
           ggml_backend_buffer_get_usage(weight->buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
           !ggml_backend_buft_is_cuda_repacked(ggml_backend_buffer_get_type(weight->buffer));
}

static bool moe_grouped_mul_mat_id_supported(const int device, const ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];
    if (src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32 || !ggml_is_contiguous(src1) ||
        !moe_grouped_weight_supported(src0)) {
        return false;
    }
    // the GEMM multiplies 4 bit activations
    const int cc = ggml_cuda_info().devices[device].cc;
    if (ggml_cuda_mmq_get_prec_src1(src0->type, ggml_prec_get_src(dst, 1), ggml_cuda_mmq_src1_rows(dst), cc) != GGML_PREC_Q4) {
        return false;
    }
    return ids->ne[0]*ids->ne[1] >= MOE_GROUPED_MIN_MEAN_ROWS*src0->ne[2];
}

static const ggml_tensor * moe_grouped_at(const ggml_cgraph * cgraph, const int first, const int node) {
    return cgraph->nodes[first + node];
}

static bool moe_grouped_head_edges_match(const ggml_cgraph * cgraph, const int first) {
    return ggml_check_edges(cgraph, first, {
        { MOE_GROUPED_GATE_UP_SCALE_ALL,  0, MOE_GROUPED_GATE_UP_SCALE },
        { MOE_GROUPED_GATE_UP_SCALE_ROWS, 0, MOE_GROUPED_GATE_UP_SCALE_ALL },
        { MOE_GROUPED_GATE_UP_SCALED,     0, MOE_GROUPED_GATE_UP },
        { MOE_GROUPED_GATE_UP_SCALED,     1, MOE_GROUPED_GATE_UP_SCALE_ROWS },
        { MOE_GROUPED_GATE,               0, MOE_GROUPED_GATE_UP_SCALED },
        { MOE_GROUPED_GATE_IN,            0, MOE_GROUPED_GATE },
        { MOE_GROUPED_GATE_TANH,          0, MOE_GROUPED_GATE_IN },
        { MOE_GROUPED_GATE_OUT,           0, MOE_GROUPED_GATE_TANH },
        { MOE_GROUPED_GATE_SIGMOID,       0, MOE_GROUPED_GATE },
        { MOE_GROUPED_GATE_ACT,           0, MOE_GROUPED_GATE_OUT },
        { MOE_GROUPED_GATE_ACT,           1, MOE_GROUPED_GATE_SIGMOID },
        { MOE_GROUPED_UP,                 0, MOE_GROUPED_GATE_UP_SCALED },
        { MOE_GROUPED_UP_IN,              0, MOE_GROUPED_UP },
        { MOE_GROUPED_UP_TANH,            0, MOE_GROUPED_UP_IN },
        { MOE_GROUPED_UP_OUT,             0, MOE_GROUPED_UP_TANH },
        { MOE_GROUPED_SITU,               0, MOE_GROUPED_GATE_ACT },
        { MOE_GROUPED_SITU,               1, MOE_GROUPED_UP_OUT },
        { MOE_GROUPED_DOWN,               1, MOE_GROUPED_SITU },
        { MOE_GROUPED_DOWN_SCALE_ALL,     0, MOE_GROUPED_DOWN_SCALE },
        { MOE_GROUPED_DOWN_SCALE_ROWS,    0, MOE_GROUPED_DOWN_SCALE_ALL },
    });
}

static bool moe_grouped_head_ops_match(const ggml_cgraph * cgraph, const int first) {
    for (int node = 0; node < MOE_GROUPED_REDUCTION; ++node) {
        if (moe_grouped_at(cgraph, first, node)->op != MOE_GROUPED_HEAD_OPS[node]) {
            return false;
        }
    }
    return true;
}

static bool moe_grouped_is_unary(const ggml_tensor * node, const ggml_unary_op op) {
    return ggml_get_unary_op(node) == op && node->type == GGML_TYPE_F32;
}

// a SCALE without a bias
static bool moe_grouped_is_plain_scale(const ggml_tensor * node) {
    return ggml_get_op_params_f32(node, 1) == 0.0f && node->type == GGML_TYPE_F32;
}

static bool moe_grouped_situ_matches(const ggml_cgraph * cgraph, const int first, ggml_cuda_situ_params & situ) {
    const ggml_tensor * gate_in  = moe_grouped_at(cgraph, first, MOE_GROUPED_GATE_IN);
    const ggml_tensor * gate_out = moe_grouped_at(cgraph, first, MOE_GROUPED_GATE_OUT);
    const ggml_tensor * up_in    = moe_grouped_at(cgraph, first, MOE_GROUPED_UP_IN);
    const ggml_tensor * up_out   = moe_grouped_at(cgraph, first, MOE_GROUPED_UP_OUT);
    if (!moe_grouped_is_plain_scale(gate_in) || !moe_grouped_is_plain_scale(gate_out) || !moe_grouped_is_plain_scale(up_in) ||
        !moe_grouped_is_plain_scale(up_out) ||
        !moe_grouped_is_unary(moe_grouped_at(cgraph, first, MOE_GROUPED_GATE_TANH), GGML_UNARY_OP_TANH) ||
        !moe_grouped_is_unary(moe_grouped_at(cgraph, first, MOE_GROUPED_GATE_SIGMOID), GGML_UNARY_OP_SIGMOID) ||
        !moe_grouped_is_unary(moe_grouped_at(cgraph, first, MOE_GROUPED_UP_TANH), GGML_UNARY_OP_TANH)) {
        return false;
    }
    situ.gate_in  = ggml_get_op_params_f32(gate_in, 0);
    situ.gate_out = ggml_get_op_params_f32(gate_out, 0);
    situ.up_in    = ggml_get_op_params_f32(up_in, 0);
    situ.up_out   = ggml_get_op_params_f32(up_out, 0);
    return true;
}

// one half of the columns of gate_up
static bool moe_grouped_is_half(const ggml_tensor * view, const ggml_tensor * gate_up, const size_t offset) {
    return view->view_src == gate_up && view->view_offs == offset && 2*view->ne[0] == gate_up->ne[0] && view->ne[1] == gate_up->ne[1] &&
           view->ne[2] == gate_up->ne[2] && view->ne[3] == gate_up->ne[3] && view->nb[0] == gate_up->nb[0] &&
           view->nb[1] == gate_up->nb[1] && view->nb[2] == gate_up->nb[2];
}

static bool moe_grouped_halves_match(const ggml_cgraph * cgraph, const int first) {
    const ggml_tensor * gate_up = moe_grouped_at(cgraph, first, MOE_GROUPED_GATE_UP_SCALED);
    return gate_up->ne[0] % 2 == 0 && ggml_is_contiguous(gate_up) &&
           moe_grouped_is_half(moe_grouped_at(cgraph, first, MOE_GROUPED_GATE), gate_up, 0) &&
           moe_grouped_is_half(moe_grouped_at(cgraph, first, MOE_GROUPED_UP), gate_up, (gate_up->ne[0]/2)*gate_up->nb[0]);
}

// the scale per expert behind GET_ROWS(REPEAT(RESHAPE(scale)), ids), nullptr if the nodes are not that
static const ggml_tensor * moe_grouped_expert_scale(
        const ggml_cgraph * cgraph, const int first, const int reshape_node, const ggml_tensor * mul_mat_id) {
    const ggml_tensor * reshape = moe_grouped_at(cgraph, first, reshape_node);
    const ggml_tensor * rows    = moe_grouped_at(cgraph, first, reshape_node + 2);
    const ggml_tensor * scale   = reshape->src[0];
    const ggml_tensor * ids     = mul_mat_id->src[2];
    const int64_t       n_expert = mul_mat_id->src[0]->ne[2];
    if (scale->type != GGML_TYPE_F32 || !ggml_is_contiguous(scale) || ggml_nelements(scale) != n_expert || reshape->ne[1] != n_expert ||
        ggml_nelements(reshape) != n_expert) {
        return nullptr;
    }
    if (rows->src[1] != ids || rows->type != GGML_TYPE_F32 || rows->ne[0] != 1 || rows->ne[1] != ids->ne[0] || rows->ne[2] != ids->ne[1] ||
        rows->ne[3] != 1) {
        return nullptr;
    }
    return scale;
}

static bool moe_grouped_matmuls_match(const ggml_tensor * gate_up, const ggml_tensor * down) {
    const int device = ggml_cuda_get_device();
    if (!moe_grouped_device_supported(device) || !moe_grouped_mul_mat_id_supported(device, gate_up) ||
        !moe_grouped_mul_mat_id_supported(device, down)) {
        return false;
    }
    const int64_t n_ff = down->src[0]->ne[0];
    return gate_up->src[2] == down->src[2] && gate_up->src[1]->ne[1] == 1 && gate_up->src[0]->ne[1] == 2*n_ff &&
           gate_up->src[0]->ne[2] == down->src[0]->ne[2] && n_ff <= CUDA_QUANTIZE_SITU_MAX_COLS;
}

// the intermediate nodes have no reader outside the block
static bool moe_grouped_is_closed(const ggml_cgraph * cgraph, const int first, const int n_nodes) {
    std::vector<int>     nodes(n_nodes);
    std::vector<ggml_op> ops(n_nodes);
    for (int node = 0; node < n_nodes; ++node) {
        nodes[node] = first + node;
        ops[node]   = cgraph->nodes[first + node]->op;
    }
    const int output = first + n_nodes - 1;
    return ggml_can_fuse_subgraph_ext(cgraph, nodes.data(), n_nodes, ops.data(), &output, 1);
}

bool ggml_cuda_match_moe_grouped(const ggml_cgraph * cgraph, const int node_idx, ggml_cuda_moe_grouped_match & match) {
    if (cgraph->nodes[node_idx]->op != GGML_OP_MUL_MAT_ID || node_idx + MOE_GROUPED_REDUCTION >= cgraph->n_nodes ||
        !moe_grouped_head_ops_match(cgraph, node_idx) || !moe_grouped_head_edges_match(cgraph, node_idx)) {
        return false;
    }
    const ggml_tensor * gate_up = moe_grouped_at(cgraph, node_idx, MOE_GROUPED_GATE_UP);
    const ggml_tensor * down    = moe_grouped_at(cgraph, node_idx, MOE_GROUPED_DOWN);
    if (!moe_grouped_matmuls_match(gate_up, down) || !moe_grouped_halves_match(cgraph, node_idx) ||
        !moe_grouped_situ_matches(cgraph, node_idx, match.situ)) {
        return false;
    }

    match.gate_up_scale = moe_grouped_expert_scale(cgraph, node_idx, MOE_GROUPED_GATE_UP_SCALE, gate_up);
    match.down_scale    = moe_grouped_expert_scale(cgraph, node_idx, MOE_GROUPED_DOWN_SCALE, down);
    if (match.gate_up_scale == nullptr || match.down_scale == nullptr) {
        return false;
    }

    ggml_cuda_moe_weighted_reduction_match reduction;
    if (!ggml_cuda_match_moe_weighted_reduction(cgraph, node_idx + MOE_GROUPED_REDUCTION, reduction) || reduction.experts != down ||
        reduction.expert_scale != moe_grouped_at(cgraph, node_idx, MOE_GROUPED_DOWN_SCALE_ROWS)) {
        return false;
    }

    match.gate_up = gate_up;
    match.down    = down;
    match.weights = reduction.weights;
    match.dst     = reduction.dst;
    match.n_nodes = MOE_GROUPED_REDUCTION + reduction.node_count;
    return moe_grouped_is_closed(cgraph, node_idx, match.n_nodes);
}

// the experts as one matrix of n_expert times as many rows: the layout of a 2-D weight then holds them one after another
static ggml_tensor moe_grouped_stacked_view(const ggml_tensor * src0, void * data) {
    ggml_tensor t = *src0;
    t.data     = data;
    t.view_src = nullptr;
    t.ne[1]    = src0->ne[1]*src0->ne[2];
    t.ne[2]    = 1;
    t.nb[2]    = t.nb[1]*t.ne[1];
    t.nb[3]    = t.nb[2];
    return t;
}

// the two weights of a block and their copies
struct moe_grouped_block_weights {
    const ggml_tensor *             sources[MOE_GROUPED_N_WEIGHTS];
    ggml_cuda_cutlass_weight_layout layouts[MOE_GROUPED_N_WEIGHTS];
    moe_grouped_copy *              copies[MOE_GROUPED_N_WEIGHTS];
    bool                            is_new[MOE_GROUPED_N_WEIGHTS]; // no copy yet: this call makes it
};

static bool moe_grouped_get_layouts(moe_grouped_block_weights & block) {
    for (int i = 0; i < MOE_GROUPED_N_WEIGHTS; ++i) {
        const ggml_tensor stacked = moe_grouped_stacked_view(block.sources[i], nullptr);
        if (!ggml_cuda_cutlass_get_weight_layout(&stacked, block.layouts[i])) {
            return false;
        }
    }
    return true;
}

static void moe_grouped_find_copies(moe_grouped_block_weights & block) {
    for (int i = 0; i < MOE_GROUPED_N_WEIGHTS; ++i) {
        block.copies[i] = &moe_grouped_copies[block.sources[i]->data];
        block.is_new[i] = block.copies[i]->data == nullptr;
    }
    moe_grouped_copy_count.store(moe_grouped_copies.size());
}

static bool moe_grouped_copy_failed(const moe_grouped_block_weights & block) {
    for (int i = 0; i < MOE_GROUPED_N_WEIGHTS; ++i) {
        if (block.copies[i]->failed) {
            return true;
        }
    }
    return false;
}

static size_t moe_grouped_new_size(const moe_grouped_block_weights & block) {
    size_t size = 0;
    for (int i = 0; i < MOE_GROUPED_N_WEIGHTS; ++i) {
        size += block.is_new[i] ? block.layouts[i].size_allocation : 0;
    }
    return size;
}

// The copies are an extra: they take what the device has free beyond MOE_GROUPED_FREE_RESERVE, within the budget of the
// context.
static size_t moe_grouped_available(const ggml_backend_cuda_context & ctx) {
    const size_t free  = ggml_cuda_device_free_memory(ctx.device);
    const size_t spare = free > MOE_GROUPED_FREE_RESERVE ? free - MOE_GROUPED_FREE_RESERVE : 0;
    return std::min(spare, ctx.moe_grouped_copy_budget);
}

static bool moe_grouped_allocate_new(moe_grouped_block_weights & block, const int device) {
    for (int i = 0; i < MOE_GROUPED_N_WEIGHTS; ++i) {
        moe_grouped_copy & copy = *block.copies[i];
        if (!block.is_new[i]) {
            continue;
        }
        copy.source_size = ggml_nbytes(block.sources[i]);
        copy.device      = device;
        if (cudaMalloc(&copy.data, block.layouts[i].size_allocation) != cudaSuccess) {
            (void) cudaGetLastError();
            copy.data = nullptr;
            return false;
        }
    }
    return true;
}

// nothing was queued on the new copies yet, so they are freed at once; the block stays off for these weights
static void moe_grouped_drop_new(moe_grouped_block_weights & block) {
    for (int i = 0; i < MOE_GROUPED_N_WEIGHTS; ++i) {
        moe_grouped_copy & copy = *block.copies[i];
        if (!block.is_new[i]) {
            continue;
        }
        if (copy.data != nullptr) {
            CUDA_CHECK(cudaFree(copy.data));
            copy.data = nullptr;
        }
        copy.failed = true;
    }
}

// A copy is found by every context that reads the same weights, each on its own stream, so it is packed before the
// lock that guards the copies is released.
static void moe_grouped_pack_new(ggml_backend_cuda_context & ctx, const moe_grouped_block_weights & block) {
    for (int i = 0; i < MOE_GROUPED_N_WEIGHTS; ++i) {
        if (!block.is_new[i]) {
            continue;
        }
        ggml_tensor stacked = moe_grouped_stacked_view(block.sources[i], block.copies[i]->data);
        GGML_ASSERT(ggml_cuda_cutlass_pack_weight(&stacked, block.sources[i]->data, ctx.stream()));
    }
    CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
}

// A block needs the copies of both of its weights: they are reserved together, so a block that cannot have both keeps
// neither.
static bool moe_grouped_make_copies(ggml_backend_cuda_context & ctx, moe_grouped_block_weights & block) {
    if (moe_grouped_copy_failed(block)) {
        return false;
    }
    const size_t size = moe_grouped_new_size(block);
    if (size == 0) {
        return true;
    }
    if (size > moe_grouped_available(ctx) || !moe_grouped_allocate_new(block, ctx.device)) {
        moe_grouped_drop_new(block);
        GGML_LOG_WARN("%s: no memory for the grouped layout of %s and %s (%zu bytes), their expert block runs node by node\n", __func__,
                      block.sources[0]->name, block.sources[1]->name, size);
        return false;
    }
    moe_grouped_pack_new(ctx, block);
    return true;
}

static moe_grouped_weights moe_grouped_weights_of(const moe_grouped_block_weights & block, const int i) {
    const ggml_tensor *                     src0   = block.sources[i];
    const ggml_cuda_cutlass_weight_layout & layout = block.layouts[i];
    const void *                            data   = block.copies[i]->data;
    moe_grouped_weights weights;
    weights.values       = (const char *) data;
    weights.scales       = (const uint8_t *) data + layout.offset_scales;
    weights.slice_values = (size_t) src0->ne[1]*layout.k_padded/2;
    weights.slice_scales = (size_t) (src0->ne[1]/MOE_GROUPED_ROW_PAD)*ggml_cuda_cutlass_scale_tile_size(layout.k_padded);
    return weights;
}

static bool moe_grouped_get_weights(
        ggml_backend_cuda_context & ctx, const ggml_cuda_moe_grouped_match & match, moe_grouped_weights & weights_up,
        moe_grouped_weights & weights_down) {
    moe_grouped_block_weights block = {};
    block.sources[0] = match.gate_up->src[0];
    block.sources[1] = match.down->src[0];
    if (!moe_grouped_get_layouts(block)) {
        return false;
    }

    std::lock_guard<std::mutex> lock(moe_grouped_mutex);
    moe_grouped_find_copies(block);
    if (!moe_grouped_make_copies(ctx, block)) {
        return false;
    }
    weights_up   = moe_grouped_weights_of(block, 0);
    weights_down = moe_grouped_weights_of(block, 1);
    return true;
}

bool ggml_cuda_moe_grouped_has_copy(const void * data) {
    std::lock_guard<std::mutex> lock(moe_grouped_mutex);
    const auto it = moe_grouped_copies.find(data);
    return it != moe_grouped_copies.end() && it->second.data != nullptr;
}

static bool moe_grouped_copy_overlaps(const void * source, const moe_grouped_copy & copy, const void * data, const size_t size) {
    const char * source_begin = (const char *) source;
    const char * begin        = (const char *) data;
    return source_begin < begin + size && begin < source_begin + copy.source_size;
}

// kernels queued on the device may still read the copy, so the device finishes them first
static void moe_grouped_release_copy(const moe_grouped_copy & copy) {
    if (copy.data == nullptr) {
        return;
    }
    const int current = ggml_cuda_get_device();
    ggml_cuda_set_device(copy.device);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaFree(copy.data));
    ggml_cuda_set_device(current);
}

void ggml_cuda_moe_grouped_forget(const void * data, const size_t size) {
    if (moe_grouped_copy_count.load() == 0) {
        return;
    }
    std::lock_guard<std::mutex> lock(moe_grouped_mutex);
    for (auto it = moe_grouped_copies.begin(); it != moe_grouped_copies.end();) {
        if (moe_grouped_copy_overlaps(it->first, it->second, data, size)) {
            moe_grouped_release_copy(it->second);
            it = moe_grouped_copies.erase(it);
        } else {
            ++it;
        }
    }
    moe_grouped_copy_count.store(moe_grouped_copies.size());
}

static moe_grouped_dims moe_grouped_get_dims(const ggml_cuda_moe_grouped_match & match) {
    const ggml_tensor * weight_up   = match.gate_up->src[0];
    const ggml_tensor * weight_down = match.down->src[0];
    const ggml_tensor * ids         = match.gate_up->src[2];
    moe_grouped_dims dims;
    dims.n_embd        = weight_up->ne[0];
    dims.n_gate_up     = weight_up->ne[1];
    dims.n_ff          = weight_down->ne[0];
    dims.n_out         = weight_down->ne[1];
    dims.n_expert      = weight_up->ne[2];
    dims.n_expert_used = ids->ne[0];
    dims.n_tokens      = ids->ne[1];
    dims.n_slots       = dims.n_expert_used*dims.n_tokens;
    return dims;
}

static int64_t moe_grouped_ids_stride(const ggml_tensor * ids) {
    return ids->nb[1]/ids->nb[0];
}

// first sorted row of each expert, then the number of rows: the tile of an expert starts there, but for the expert of
// the seam tile, whose own tile is what is left after the seam tile
static std::vector<int32_t> moe_grouped_bounds(const std::vector<ggml_cuda_mm_id_tile_spec> & tiles, const moe_grouped_dims & dims) {
    std::vector<int32_t> bounds(dims.n_expert + 1);
    for (int64_t expert = 0; expert < dims.n_expert; ++expert) {
        bounds[expert] = tiles[MOE_GROUPED_SEAM_TILES + expert].col_low;
    }
    bounds[tiles[0].expert] = tiles[0].col_low;
    bounds[dims.n_expert]   = (int32_t) dims.n_slots;
    return bounds;
}

// sorts the slots by expert on the device and reads the first sorted row of each expert back, which waits for the stream
static std::vector<int32_t> moe_grouped_sort(
        const ggml_tensor * ids, const moe_grouped_dims & dims, moe_grouped_sorted & sorted, cudaStream_t stream) {
    ggml_cuda_launch_mm_ids_helper(
        (const int32_t *) ids->data, sorted.slot_rows.get(), sorted.row_slots.get(), sorted.tiles.get(), (int) dims.n_expert,
        (int) dims.n_tokens, (int) dims.n_expert_used, /*nchannels_y=*/MOE_GROUPED_FORWARD_ONLY, /*tile_width=*/(int) dims.n_slots,
        (int) moe_grouped_ids_stride(ids), /*sis1=*/MOE_GROUPED_FORWARD_ONLY, /*write_inverse=*/true, stream);
    CUDA_CHECK(cudaGetLastError());

    std::vector<ggml_cuda_mm_id_tile_spec> tiles(MOE_GROUPED_SEAM_TILES + dims.n_expert);
    CUDA_CHECK(cudaMemcpyAsync(tiles.data(), sorted.tiles.get(), tiles.size()*sizeof(ggml_cuda_mm_id_tile_spec), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return moe_grouped_bounds(tiles, dims);
}

static void moe_grouped_add_expert(moe_grouped_rows & rows, const int32_t sorted_begin, const int32_t count) {
    rows.counts.push_back(count);
    rows.padded_begin.push_back((int32_t) rows.n_padded);
    rows.shift.push_back((int32_t) rows.n_padded - sorted_begin);
    rows.n_padded += GGML_PAD((int64_t) count, MOE_GROUPED_ROW_PAD);
}

static moe_grouped_rows moe_grouped_pad_rows(const std::vector<int32_t> & bounds) {
    moe_grouped_rows rows;
    for (size_t expert = 0; expert + 1 < bounds.size(); ++expert) {
        moe_grouped_add_expert(rows, bounds[expert], bounds[expert + 1] - bounds[expert]);
    }
    return rows;
}

static bool moe_grouped_get_sizes(const moe_grouped_dims & dims, const int64_t n_padded, moe_grouped_sizes & sizes) {
    return ggml_cuda_cutlass_nvfp4_rows_size(n_padded, dims.n_embd, sizes.x_values, sizes.x_scales) &&
           ggml_cuda_cutlass_nvfp4_rows_size(n_padded, dims.n_ff, sizes.h_values, sizes.h_scales);
}

static void moe_grouped_fill_slots(
        const ggml_cuda_moe_grouped_match & match, const moe_grouped_dims & dims, const moe_grouped_rows & rows,
        moe_grouped_sorted & sorted, moe_grouped_buffers & buffers, cudaStream_t stream) {
    const ggml_tensor * ids = match.gate_up->src[2];
    CUDA_CHECK(cudaMemcpyAsync(buffers.shift.get(), rows.shift.data(), rows.shift.size()*sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    const unsigned n_blocks = (unsigned) ((dims.n_slots + MOE_GROUPED_BLOCK_SIZE - 1)/MOE_GROUPED_BLOCK_SIZE);
    k_moe_grouped_slots<<<n_blocks, MOE_GROUPED_BLOCK_SIZE, 0, stream>>>(
        (const int32_t *) ids->data, buffers.shift.get(), (const float *) match.gate_up_scale->data, (const float *) match.down_scale->data,
        (const float *) match.weights->data, sorted.slot_rows.get(), buffers.factors_up.get(), buffers.factors_down.get(),
        (int) dims.n_expert_used, moe_grouped_ids_stride(ids), dims.n_slots);
    CUDA_CHECK(cudaGetLastError());
}

static void moe_grouped_quantize_tokens(
        const ggml_tensor * x, const moe_grouped_dims & dims, moe_grouped_sorted & sorted, moe_grouped_buffers & buffers,
        cudaStream_t stream) {
    quantize_scatter_cutlass_nvfp4_cuda(
        (const float *) x->data, sorted.slot_rows.get(), buffers.x_values.get(), buffers.x_scales.get(), buffers.x_row_scales.get(),
        ggml_cuda_is_aligned(x, MOE_GROUPED_WIDE_LOAD), dims.n_embd, x->nb[2]/sizeof(float), dims.n_tokens,
        (int) dims.n_expert_used, stream);
    CUDA_CHECK(cudaGetLastError());
}

static ggml_cuda_cutlass_group moe_grouped_group(const moe_grouped_rows & rows, const moe_grouped_gemm & gemm, const int64_t expert) {
    const int64_t begin = rows.padded_begin[expert];
    ggml_cuda_cutlass_group group;
    group.m                 = rows.counts[expert];
    group.activation        = gemm.values + begin*gemm.k/2;
    group.activation_scales = gemm.scales + (begin/MOE_GROUPED_ROW_PAD)*ggml_cuda_cutlass_scale_tile_size(gemm.k);
    group.row_scales        = gemm.row_scales + begin;
    group.weight            = gemm.weights.values + expert*gemm.weights.slice_values;
    group.weight_scales     = gemm.weights.scales + expert*gemm.weights.slice_scales;
    group.dst               = gemm.dst + begin*gemm.n;
    return group;
}

static std::vector<ggml_cuda_cutlass_group> moe_grouped_groups(const moe_grouped_rows & rows, const moe_grouped_gemm & gemm) {
    std::vector<ggml_cuda_cutlass_group> groups;
    for (size_t expert = 0; expert < rows.counts.size(); ++expert) {
        if (rows.counts[expert] > 0) {
            groups.push_back(moe_grouped_group(rows, gemm, (int64_t) expert));
        }
    }
    return groups;
}

static bool moe_grouped_run_gemm(ggml_backend_cuda_context & ctx, const moe_grouped_rows & rows, const moe_grouped_gemm & gemm) {
    return ggml_cuda_cutlass_grouped_gemm(ctx, moe_grouped_groups(rows, gemm), (int) gemm.n, (int) gemm.k) ==
           ggml_cuda_cutlass_result::success;
}

static void moe_grouped_reduce(
        const moe_grouped_dims & dims, moe_grouped_sorted & sorted, moe_grouped_buffers & buffers, ggml_tensor * dst, cudaStream_t stream) {
    const dim3 n_blocks((unsigned) dims.n_tokens, (unsigned) ((dims.n_out + MOE_GROUPED_BLOCK_SIZE - 1)/MOE_GROUPED_BLOCK_SIZE), 1);
    k_moe_grouped_reduce<<<n_blocks, MOE_GROUPED_BLOCK_SIZE, 0, stream>>>(
        buffers.down.get(), sorted.slot_rows.get(), buffers.factors_down.get(), (float *) dst->data, dims.n_out,
        (int) dims.n_expert_used);
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_op_moe_grouped(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_grouped_match & match) {
    const moe_grouped_dims dims = moe_grouped_get_dims(match);
    moe_grouped_weights    weights_up;
    moe_grouped_weights    weights_down;
    if (!moe_grouped_get_weights(ctx, match, weights_up, weights_down)) {
        return false;
    }

    cudaStream_t       stream = ctx.stream();
    moe_grouped_sorted sorted(ctx.pool(), dims);
    const std::vector<int32_t> bounds = moe_grouped_sort(match.gate_up->src[2], dims, sorted, stream);
    // an id outside the experts or twice in a token leaves slots without a row
    if (bounds.back() != dims.n_slots) {
        return false;
    }

    const moe_grouped_rows rows = moe_grouped_pad_rows(bounds);
    moe_grouped_sizes      sizes;
    if (!moe_grouped_get_sizes(dims, rows.n_padded, sizes)) {
        return false;
    }
    moe_grouped_buffers buffers(ctx.pool(), dims, rows.n_padded, sizes);

    moe_grouped_fill_slots(match, dims, rows, sorted, buffers, stream);
    moe_grouped_quantize_tokens(match.gate_up->src[1], dims, sorted, buffers, stream);
    const moe_grouped_gemm gemm_up = {
        buffers.x_values.get(), buffers.x_scales.get(), buffers.x_row_scales.get(), buffers.gate_up.get(), weights_up, dims.n_embd,
        dims.n_gate_up };
    if (!moe_grouped_run_gemm(ctx, rows, gemm_up)) {
        return false;
    }

    quantize_cutlass_nvfp4_situ_cuda(
        buffers.gate_up.get(), sorted.slot_rows.get(), buffers.factors_up.get(), buffers.h_values.get(), buffers.h_scales.get(),
        buffers.h_row_scales.get(), dims.n_ff, dims.n_slots, match.situ, stream);
    CUDA_CHECK(cudaGetLastError());
    const moe_grouped_gemm gemm_down = {
        buffers.h_values.get(), buffers.h_scales.get(), buffers.h_row_scales.get(), buffers.down.get(), weights_down, dims.n_ff,
        dims.n_out };
    if (!moe_grouped_run_gemm(ctx, rows, gemm_down)) {
        return false;
    }

    moe_grouped_reduce(dims, sorted, buffers, match.dst, stream);
    ++ctx.moe_grouped_count;
    return true;
}

#else

bool ggml_cuda_match_moe_grouped(const ggml_cgraph * cgraph, const int node_idx, ggml_cuda_moe_grouped_match & match) {
    GGML_UNUSED_VARS(cgraph, node_idx, match);
    return false;
}

bool ggml_cuda_op_moe_grouped(ggml_backend_cuda_context & ctx, const ggml_cuda_moe_grouped_match & match) {
    GGML_UNUSED_VARS(ctx, match);
    return false;
}

void ggml_cuda_moe_grouped_forget(const void * data, const size_t size) {
    GGML_UNUSED_VARS(data, size);
}

bool ggml_cuda_moe_grouped_supported(const int device) {
    GGML_UNUSED(device);
    return false;
}

bool ggml_cuda_moe_grouped_has_copy(const void * data) {
    GGML_UNUSED(data);
    return false;
}

#endif // GGML_CUDA_CUTLASS
