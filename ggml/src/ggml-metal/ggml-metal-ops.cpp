#include "ggml-metal-ops.h"

#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"
#include "ggml-metal-fusion.h"
#include "ggml-metal-tuning.h"

#include <cassert>
#include <cstring>
#include <algorithm>
#include <limits>
#include <cmath>

// threadgroups needed to fill the GPU
// TODO: dedup
static constexpr int64_t GGML_METAL_MIN_THREADGROUPS = 128;

// flash attention KV split for a few query rows: workgroups (one per lane of the vec reduce kernel), and the batch sizes,
// KV length, Q elements (rows x head size) and QK products (rows x KV x head size) per head where it was measured faster
static constexpr int     GGML_METAL_FA_KV_SPLIT_NWG          = 32;
static constexpr int64_t GGML_METAL_FA_KV_SPLIT_MIN_ROWS     = 4;
static constexpr int64_t GGML_METAL_FA_KV_SPLIT_MAX_ROWS     = 19;
static constexpr int64_t GGML_METAL_FA_KV_SPLIT_MIN_KV       = 256;
static constexpr int64_t GGML_METAL_FA_KV_SPLIT_MIN_Q_ELEMS  = 512;
static constexpr int64_t GGML_METAL_FA_KV_SPLIT_MIN_QK_ELEMS = 1024*1024;

// flash attention backward: splitting the DKV q tiles (tuned on the M2)
static constexpr int64_t GGML_METAL_FA_BACK_SPLIT_THREADGROUPS = 256; // threadgroups that fill the GPU
static constexpr int64_t GGML_METAL_FA_BACK_SPLIT_MIN_UNITS    = 16;  // q tiles a split needs to be worth it
static constexpr int64_t GGML_METAL_FA_BACK_NSPLIT_MAX         = 16;  // most splits

// chunked top-k: columns per chunk (one threadgroup each), threads per threadgroup of both passes, and the shapes it
// serves (from 16K columns it beats the one-threadgroup-per-row radix on an M3 Ultra; k must stay below a chunk)
static constexpr int GGML_METAL_TOP_K_CHUNK            = 4096;
static constexpr int GGML_METAL_TOP_K_CHUNK_THREADS    = 256;
static constexpr int GGML_METAL_TOP_K_CHUNKED_MIN_COLS = 4*GGML_METAL_TOP_K_CHUNK;
static constexpr int GGML_METAL_TOP_K_CHUNKED_MAX_K    = 64;

static ggml_metal_buffer_id ggml_metal_get_buffer_id(const ggml_tensor * t) {
    if (!t) {
        return { nullptr, 0 };
    }

    ggml_backend_buffer_t buffer = t->view_src ? t->view_src->buffer : t->buffer;

    ggml_metal_buffer_t ctx = (ggml_metal_buffer_t) buffer->context;

    return ggml_metal_buffer_get_id(ctx, t);
}

struct ggml_metal_op {
    ggml_metal_op(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int  idx_start,
        int  idx_end,
        bool use_concurrency,
        bool use_capture,
        int  debug_graph) {
        this->dev             = dev;
        this->lib             = ggml_metal_device_get_library(dev);
        this->enc             = ggml_metal_encoder_init(cmd_buf, use_concurrency);
        this->mem_ranges      = use_concurrency ? ggml_mem_ranges_init(debug_graph) : nullptr;
        this->finfo           = finfo;
        this->idx_start       = idx_start;
        this->idx_end         = idx_end;
        this->use_concurrency = use_concurrency;
        this->use_capture     = use_capture;
        this->debug_graph     = debug_graph;
        this->gf              = gf;

        idxs.reserve(gf->n_nodes);

        // filter empty nodes
        // TODO: this can be removed when the allocator starts filtering them earlier
        //       https://github.com/ggml-org/llama.cpp/pull/16130#issuecomment-3327905830
        for (int i = idx_start; i < idx_end; i++) {
            if (!ggml_op_is_empty(gf->nodes[i]->op) && !ggml_is_empty(gf->nodes[i])) {
                idxs.push_back(i);
            }
        }
    }

    ~ggml_metal_op() {
        ggml_metal_encoder_end_encoding(this->enc);
        ggml_metal_encoder_free(this->enc);
        ggml_mem_ranges_free(this->mem_ranges);
    }

    int n_nodes() const {
        return idxs.size();
    }

    ggml_tensor * node(int i) const {
        assert(i >= 0 && i < (int) idxs.size());
        return ggml_graph_node(gf, idxs[i]);
    }

    ggml_cgraph * graph() const {
        return gf;
    }

    int graph_idx(int i) const {
        assert(i >= 0 && i < (int) idxs.size());
        return idxs[i];
    }

    // consult the fusion table for the longest pattern starting at i0
    // returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes
    const ggml_metal_fusion * can_fuse(int i0, enum ggml_metal_fusion_mode mode, int * n_out) const {
        assert(use_fusion());
        assert(i0 >= 0 && i0 < n_nodes());

        return ggml_metal_fusion_next(gf, idxs.data(), (int) idxs.size(), i0, mode, n_out);
    }

    // whether the RMS_NORM_FWHT fusion at i0 also writes the weighted norm
    bool rms_norm_fwht_write_norm(int i0) const {
        assert(i0 >= 0 && i0 < n_nodes());

        return ggml_metal_fusion_rms_norm_fwht_write_norm(gf, idxs.data(), i0);
    }

    // whether to attempt fusion; the toggle lives in the shared fusion debugging context owned
    // by the device (initialized from GGML_METAL_FUSION_DISABLE, overridable by the test)
    bool use_fusion() const {
        return ggml_metal_fusion_info_enabled(finfo);
    }

    // the zeroed counts of the deferred GDN's gated norm (see GGML_METAL_GDN_CNT_SLOTS), owned by the context
    ggml_metal_buffer_id gdn_cnt = { nullptr, 0 };

    // the count slots taken by dispatches since the last barrier (GDN slots in the low bits, then the K-slice slots), see
    // ggml_metal_op_cnt_slot: the memory ranges of the concurrency check do not see the count buffer
    uint64_t cnt_slots = 0;

    // record that a fusion fired, indexed by the matching table entry
    void count_fusions(const ggml_metal_fusion * fusion) const {
        ggml_metal_fusion_info_count_fusion(finfo, fusion);
    }

    ggml_metal_device_t  dev;
    ggml_metal_library_t lib;
    ggml_metal_encoder_t enc;
    ggml_mem_ranges_t    mem_ranges;

    // shared fusion debugging context
    ggml_metal_fusion_info * finfo;

    bool use_concurrency;
    bool use_capture;

    int debug_graph;

private:
    ggml_cgraph * gf;

    int idx_start;
    int idx_end;

    // non-empty node indices
    std::vector<int> idxs;
};

// true if the bytes of a and b overlap: a kernel that merges two ops writes its output while it still reads the first op's
// inputs, which the allocator may have handed to that output (they are dead after the first op in the graph's order)
static bool ggml_metal_op_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    if (a == nullptr || b == nullptr || a->data == nullptr || b->data == nullptr) {
        return false;
    }
    const char * a0 = (const char *) a->data;
    const char * b0 = (const char *) b->data;
    return a0 < b0 + ggml_nbytes(b) && b0 < a0 + ggml_nbytes(a);
}

ggml_metal_op_t ggml_metal_op_init(
        ggml_metal_device_t dev,
        ggml_metal_cmd_buf_t cmd_buf,
        ggml_cgraph * gf,
        ggml_metal_fusion_info * finfo,
        int idx_start,
        int idx_end,
        bool use_concurrency,
        bool use_capture,
        int debug_graph,
        ggml_metal_buffer_id gdn_cnt) {
    ggml_metal_op_t res = new ggml_metal_op(
        dev,
        cmd_buf,
        gf,
        finfo,
        idx_start,
        idx_end,
        use_concurrency,
        use_capture,
        debug_graph);

    res->gdn_cnt = gdn_cnt;

    return res;
}

void ggml_metal_op_free(ggml_metal_op_t ctx) {
    delete ctx;
}

int ggml_metal_op_n_nodes(ggml_metal_op_t ctx) {
    return ctx->n_nodes();
}

static bool ggml_metal_op_concurrency_reset(ggml_metal_op_t ctx) {
    if (!ctx->mem_ranges) {
        return true;
    }

    ggml_metal_encoder_memory_barrier(ctx->enc);

    ggml_mem_ranges_reset(ctx->mem_ranges);

    ctx->cnt_slots = 0;

    return true;
}

static_assert(GGML_METAL_GDN_CNT_SLOTS + GGML_METAL_SK_CNT_SLOTS <= 64, "count slots");

// the count slot of node idx's dispatch: GDN norm counts (gdn) or K-slice counts. A slot is the node's graph index modulo
// the slots, and its count is back to zero only when the dispatch ends: a dispatch whose slot an earlier dispatch since
// the last barrier took (concurrent encoding) waits for it behind a barrier. Returns the slot
static int ggml_metal_op_cnt_slot(ggml_metal_op_t ctx, int idx, bool gdn) {
    const int n_slots = gdn ? GGML_METAL_GDN_CNT_SLOTS : GGML_METAL_SK_CNT_SLOTS;
    const int slot    = ctx->graph_idx(idx) % n_slots;
    const uint64_t bit = 1ull << (gdn ? slot : GGML_METAL_GDN_CNT_SLOTS + slot);

    if (ctx->mem_ranges) {
        if (ctx->cnt_slots & bit) {
            ggml_metal_op_concurrency_reset(ctx);
        }
        ctx->cnt_slots |= bit;
    }

    return slot;
}

static bool ggml_metal_op_concurrency_check(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return false;
    }

    return ggml_mem_ranges_check(ctx->mem_ranges, node);
}

static bool ggml_metal_op_concurrency_add(ggml_metal_op_t ctx, const ggml_tensor * node) {
    if (!ctx->mem_ranges) {
        return true;
    }

    return ggml_mem_ranges_add(ctx->mem_ranges, node);
}

// every node of a fused group contributes sources and destinations, so all of them are checked
static bool ggml_metal_op_group_concurrent(ggml_metal_op_t ctx, int idx, int n_fuse) {
    for (int i = 0; i < n_fuse; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            return false;
        }
    }
    return true;
}

// re-checks the nodes between the first and the last of a fused group from inside its encoder
static void ggml_metal_op_fusion_concurrency(ggml_metal_op_t ctx, int idx, int n_fuse) {
    for (int i = 1; i < n_fuse - 1; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
            break;
        }
    }
}

static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {
    struct ggml_tensor * node = ctx->node(idx);

    //GGML_LOG_INFO("%s: encoding node %3d, op = %8s\n", __func__, idx, ggml_op_name(node->op));

    if (ggml_is_empty(node)) {
        return 1;
    }

    switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_PERMUTE:
            {
                // noop -> next node
                if (ctx->debug_graph > 0) {
                    GGML_LOG_DEBUG("%s: node[%5d] - %-12s %s\n", __func__, idx, ggml_op_name(node->op), "(noop)");
                }
            } return 1;
        default:
            {
            } break;
    }

    if (!ggml_metal_device_supports_op(ctx->dev, node)) {
        GGML_LOG_ERROR("%s: error: unsupported op '%s'\n", __func__, ggml_op_desc(node));
        GGML_ABORT("unsupported op");
    }

    if ((node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return 1;
    }

    int n_fuse = 1;

    // check if the current node can run concurrently with other nodes before it
    // the condition is that:
    //  - the current node cannot write to any previous src or dst ranges
    //  - the current node cannot read from any previous dst ranges
    //
    // if the condition is not satisfied, we put a memory barrier and clear all ranges
    // otherwise, we add the new ranges to the encoding context and process the node concurrently
    //
    {
        bool is_concurrent = ggml_metal_op_concurrency_check(ctx, node);

        if (is_concurrent && ctx->use_fusion()) {
            int n_fuse = 1;
            const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
            if (fusion) {
                is_concurrent = ggml_metal_op_group_concurrent(ctx, idx, n_fuse);
            }
        }

        if (!is_concurrent) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        if (ctx->debug_graph > 0) {
            GGML_LOG_DEBUG("%s: node[%5d] - %-12s %-12s %s\n", __func__, idx, ggml_op_name(node->op), ggml_get_name(node), is_concurrent ? "(concurrent)" : "");
        }
        if (ctx->debug_graph > 1) {
            GGML_TENSOR_LOCALS( int64_t, ne0, node->src[0], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb0, node->src[0], nb);
            GGML_TENSOR_LOCALS( int64_t, ne1, node->src[1], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb1, node->src[1], nb);
            GGML_TENSOR_LOCALS( int64_t, ne2, node->src[2], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb2, node->src[2], nb);
            GGML_TENSOR_LOCALS( int64_t, ne3, node->src[3], ne);
            GGML_TENSOR_LOCALS(uint64_t, nb3, node->src[3], nb);
            GGML_TENSOR_LOCALS( int64_t, ne,  node,         ne);
            GGML_TENSOR_LOCALS(uint64_t, nb,  node,         nb);

            if (node->src[0]) {
                GGML_LOG_DEBUG("%s: src0 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[0]->type), ne00, ne01, ne02, ne03, nb00, nb01, nb02, nb03,
                        ggml_is_contiguous(node->src[0]), node->src[0]->name);
            }
            if (node->src[1]) {
                GGML_LOG_DEBUG("%s: src1 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[1]->type), ne10, ne11, ne12, ne13, nb10, nb11, nb12, nb13,
                        ggml_is_contiguous(node->src[1]), node->src[1]->name);
            }
            if (node->src[2]) {
                GGML_LOG_DEBUG("%s: src2 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[2]->type), ne20, ne21, ne22, ne23, nb20, nb21, nb22, nb23,
                        ggml_is_contiguous(node->src[2]), node->src[2]->name);
            }
            if (node->src[3]) {
                GGML_LOG_DEBUG("%s: src3 - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], %d, %s\n", __func__, ggml_type_name(node->src[3]->type), ne30, ne31, ne32, ne33, nb30, nb31, nb32, nb33,
                        ggml_is_contiguous(node->src[3]), node->src[3]->name);
            }
            if (node) {
                GGML_LOG_DEBUG("%s: node - %4s [%5lld, %5lld, %5lld, %5lld] [%5lld, %5lld, %5lld, %5lld], 1, %s\n", __func__, ggml_type_name(node->type), ne0, ne1, ne2, ne3, nb0, nb1, nb2, nb3,
                        node->name);
            }
        }
    }

    switch (node->op) {
        case GGML_OP_CONCAT:
            {
                n_fuse = ggml_metal_op_concat(ctx, idx);
            } break;
        case GGML_OP_ADD:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
            {
                n_fuse = ggml_metal_op_bin(ctx, idx);
            } break;
        case GGML_OP_ADD_ID:
            {
                n_fuse = ggml_metal_op_add_id(ctx, idx);
            } break;
        case GGML_OP_REPEAT:
            {
                n_fuse = ggml_metal_op_repeat(ctx, idx);
            } break;
        case GGML_OP_OUT_PROD:
            {
                n_fuse = ggml_metal_op_out_prod(ctx, idx);
            } break;
        case GGML_OP_ACC:
            {
                n_fuse = ggml_metal_op_acc(ctx, idx);
            } break;
        case GGML_OP_SCALE:
        case GGML_OP_FILL:
        case GGML_OP_CLAMP:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_LOG:
        case GGML_OP_UNARY:
            {
                n_fuse = ggml_metal_op_unary(ctx, idx);
            } break;
        case GGML_OP_SILU_BACK:
            {
                n_fuse = ggml_metal_op_silu_back(ctx, idx);
            } break;
        case GGML_OP_GLU:
            {
                n_fuse = ggml_metal_op_glu(ctx, idx);
            } break;
        case GGML_OP_SUM:
            {
                n_fuse = ggml_metal_op_sum(ctx, idx);
            } break;
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
            {
                n_fuse = ggml_metal_op_sum_rows(ctx, idx);
            } break;
        case GGML_OP_CUMSUM:
            {
                n_fuse = ggml_metal_op_cumsum(ctx, idx);
            } break;
        case GGML_OP_LIGHTNING_INDEXER:
            {
                n_fuse = ggml_metal_op_lightning_indexer(ctx, idx);
            } break;
        case GGML_OP_TOP_K_MASK:
            {
                n_fuse = ggml_metal_op_top_k_mask(ctx, idx);
            } break;
        case GGML_OP_TOP_K_ROWS:
            {
                n_fuse = ggml_metal_op_top_k_rows(ctx, idx);
            } break;
        case GGML_OP_DSV4_HC_COMB:
        case GGML_OP_DSV4_HC_PRE:
        case GGML_OP_DSV4_HC_POST:
            {
                n_fuse = ggml_metal_op_dsv4_hc(ctx, idx);
            } break;
        case GGML_OP_SOFT_MAX:
            {
                n_fuse = ggml_metal_op_soft_max(ctx, idx);
            } break;
        case GGML_OP_SOFT_MAX_BACK:
            {
                n_fuse = ggml_metal_op_soft_max_back(ctx, idx);
            } break;
        case GGML_OP_SSM_CONV:
            {
                n_fuse = ggml_metal_op_ssm_conv(ctx, idx);
            } break;
        case GGML_OP_SSM_CONV_BACK_SX:
            {
                n_fuse = ggml_metal_op_ssm_conv_back_sx(ctx, idx);
            } break;
        case GGML_OP_SSM_CONV_BACK_C:
            {
                n_fuse = ggml_metal_op_ssm_conv_back_c(ctx, idx);
            } break;
        case GGML_OP_SSM_SCAN:
            {
                n_fuse = ggml_metal_op_ssm_scan(ctx, idx);
            } break;
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_RWKV_WKV7:
            {
                n_fuse = ggml_metal_op_rwkv(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET:
            {
                n_fuse = ggml_metal_op_gated_delta_net(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET_DEFERRED:
            {
                n_fuse = ggml_metal_op_gated_delta_net_deferred(ctx, idx);
            } break;
        case GGML_OP_GDN_CONV_DEFERRED:
            {
                n_fuse = ggml_metal_op_gdn_conv_deferred(ctx, idx);
            } break;
        case GGML_OP_GATED_DELTA_NET_BACK:
            {
                n_fuse = ggml_metal_op_gated_delta_net_back(ctx, idx);
            } break;
        case GGML_OP_SOLVE_TRI:
            {
                n_fuse = ggml_metal_op_solve_tri(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT:
            {
                n_fuse = ggml_metal_op_mul_mat(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_CONVROT:
            {
                n_fuse = ggml_metal_op_mul_mat_convrot(ctx, idx);
            } break;
        case GGML_OP_CONVROT:
            {
                n_fuse = ggml_metal_op_convrot(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID:
            {
                n_fuse = ggml_metal_op_mul_mat_id(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID_X:
            {
                n_fuse = ggml_metal_op_mul_mat_id_x(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID_BACK_A:
            {
                n_fuse = ggml_metal_op_mul_mat_id_back_a(ctx, idx);
            } break;
        case GGML_OP_MUL_MAT_ID_BACK_B:
            {
                n_fuse = ggml_metal_op_mul_mat_id_back_b(ctx, idx);
            } break;
        case GGML_OP_GET_ROWS:
            {
                n_fuse = ggml_metal_op_get_rows(ctx, idx);
            } break;
        case GGML_OP_SET_ROWS:
            {
                n_fuse = ggml_metal_op_set_rows(ctx, idx);
            } break;
        case GGML_OP_DIAG:
            {
                n_fuse = ggml_metal_op_diag(ctx, idx);
            } break;
        case GGML_OP_L2_NORM:
            {
                n_fuse = ggml_metal_op_l2_norm(ctx, idx);
            } break;
        case GGML_OP_GROUP_NORM:
            {
                n_fuse = ggml_metal_op_group_norm(ctx, idx);
            } break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
            {
                n_fuse = ggml_metal_op_norm(ctx, idx);
            } break;
        case GGML_OP_RMS_NORM_BACK:
            {
                n_fuse = ggml_metal_op_rms_norm_back(ctx, idx);
            } break;
        case GGML_OP_L2_NORM_BACK:
            {
                n_fuse = ggml_metal_op_l2_norm_back(ctx, idx);
            } break;
        case GGML_OP_GELU_BACK:
            {
                n_fuse = ggml_metal_op_gelu_back(ctx, idx);
            } break;
        case GGML_OP_SIGMOID_BACK:
            {
                n_fuse = ggml_metal_op_sigmoid_back(ctx, idx);
            } break;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            {
                n_fuse = ggml_metal_op_rope(ctx, idx);
            } break;
        case GGML_OP_ROPE_FLUX:
            {
                n_fuse = ggml_metal_op_rope_flux(ctx, idx);
            } break;
        case GGML_OP_IM2COL:
            {
                n_fuse = ggml_metal_op_im2col(ctx, idx);
            } break;
        case GGML_OP_IM2COL_3D:
            {
                n_fuse = ggml_metal_op_im2col_3d(ctx, idx);
            } break;
        case GGML_OP_CONV_2D:
            {
                n_fuse = ggml_metal_op_conv_2d(ctx, idx);
            } break;
        case GGML_OP_CONV_2D_DW:
            {
                n_fuse = ggml_metal_op_conv_2d_dw(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                n_fuse = ggml_metal_op_conv_transpose_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            {
                n_fuse = ggml_metal_op_conv_transpose_2d(ctx, idx);
            } break;
        case GGML_OP_COL2IM_1D:
            {
                n_fuse = ggml_metal_op_col2im_1d(ctx, idx);
            } break;
        case GGML_OP_CONV_3D:
            {
                n_fuse = ggml_metal_op_conv_3d(ctx, idx);
            } break;
        case GGML_OP_UPSCALE:
            {
                n_fuse = ggml_metal_op_upscale(ctx, idx);
            } break;
        case GGML_OP_PAD:
            {
                n_fuse = ggml_metal_op_pad(ctx, idx);
            } break;
        case GGML_OP_SNAKE:
            {
                n_fuse = ggml_metal_op_snake(ctx, idx);
            } break;
        case GGML_OP_LSTM_CELL:
            {
                n_fuse = ggml_metal_op_lstm_cell(ctx, idx);
            } break;
        case GGML_OP_TDT_STEP:
            {
                n_fuse = ggml_metal_op_tdt_step(ctx, idx);
            } break;
        case GGML_OP_CONV_1D_DW_DIRECT:
            {
                n_fuse = ggml_metal_op_conv_1d_dw_direct(ctx, idx);
            } break;
        case GGML_OP_NORM_CHANNEL:
            {
                n_fuse = ggml_metal_op_norm_channel(ctx, idx);
            } break;
        case GGML_OP_SCALE_RESIDUAL:
            {
                n_fuse = ggml_metal_op_scale_residual(ctx, idx);
            } break;
        case GGML_OP_BIAS_GELU:
            {
                n_fuse = ggml_metal_op_bias_gelu(ctx, idx);
            } break;
        case GGML_OP_PAD_REPLICATE_1D:
            {
                n_fuse = ggml_metal_op_pad_replicate_1d(ctx, idx);
            } break;
        case GGML_OP_PAD_REFLECT_1D:
            {
                n_fuse = ggml_metal_op_pad_reflect_1d(ctx, idx);
            } break;
        case GGML_OP_ROLL:
            {
                n_fuse = ggml_metal_op_roll(ctx, idx);
            } break;
        case GGML_OP_ARANGE:
            {
                n_fuse = ggml_metal_op_arange(ctx, idx);
            } break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            {
                n_fuse = ggml_metal_op_timestep_embedding(ctx, idx);
            } break;
        case GGML_OP_ARGSORT:
            {
                n_fuse = ggml_metal_op_argsort(ctx, idx);
            } break;
        case GGML_OP_TOP_K:
            {
                n_fuse = ggml_metal_op_top_k(ctx, idx);
            } break;
        case GGML_OP_TRI:
            {
                n_fuse = ggml_metal_op_tri(ctx, idx);
            } break;
        case GGML_OP_FLASH_ATTN_EXT:
            {
                n_fuse = ggml_metal_op_flash_attn_ext(ctx, idx);
            } break;
        case GGML_OP_FLASH_ATTN_EXT_BACK:
            {
                n_fuse = ggml_metal_op_flash_attn_ext_back(ctx, idx);
            } break;
        case GGML_OP_SET:
            {
                n_fuse = ggml_metal_op_set(ctx, idx);
            } break;
        case GGML_OP_DUP:
        case GGML_OP_CPY:
        case GGML_OP_CONT:
            {
                n_fuse = ggml_metal_op_cpy(ctx, idx);
            } break;
        case GGML_OP_POOL_1D:
            {
                n_fuse = ggml_metal_op_pool_1d(ctx, idx);
            } break;
        case GGML_OP_POOL_2D:
            {
                n_fuse = ggml_metal_op_pool_2d(ctx, idx);
            } break;
        case GGML_OP_FARTHEST_POINT_SAMPLE:
            {
                n_fuse = ggml_metal_op_farthest_point_sample(ctx, idx);
            } break;
        case GGML_OP_ARGMAX:
            {
                n_fuse = ggml_metal_op_argmax(ctx, idx);
            } break;
        case GGML_OP_SPEC_ACCEPT:
            {
                n_fuse = ggml_metal_op_spec_accept(ctx, idx);
            } break;
        case GGML_OP_SPEC_TREE:
            {
                n_fuse = ggml_metal_op_spec_tree(ctx, idx);
            } break;
        case GGML_OP_TREE_WALK:
            {
                n_fuse = ggml_metal_op_tree_walk(ctx, idx);
            } break;
        case GGML_OP_NGRAM_HASH:
            {
                n_fuse = ggml_metal_op_ngram_hash(ctx, idx);
            } break;
        case GGML_OP_TREE_MASK:
            {
                n_fuse = ggml_metal_op_tree_mask(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_ADAMW:
            {
                n_fuse = ggml_metal_op_opt_step_adamw(ctx, idx);
            } break;
        case GGML_OP_OPT_STEP_SGD:
            {
                n_fuse = ggml_metal_op_opt_step_sgd(ctx, idx);
            } break;
        case GGML_OP_COUNT_EQUAL:
            {
                n_fuse = ggml_metal_op_count_equal(ctx, idx);
            } break;
        default:
            {
                GGML_LOG_ERROR("%s: error: node %3d, op = %8s not implemented\n", __func__, idx, ggml_op_name(node->op));
                GGML_ABORT("fatal error");
            }
    }

    if (ctx->debug_graph > 0) {
        if (n_fuse > 1) {
            GGML_LOG_DEBUG("%s:               fuse %d ops\n", __func__, n_fuse);
        }
    }

    // update the mem ranges in the encoding context
    for (int i = 0; i < n_fuse; ++i) {
        if (!ggml_metal_op_concurrency_add(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
        }
    }

    return n_fuse;
}

int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_push(ctx->enc, ggml_op_desc(ctx->node(idx)));
    }

    int res = ggml_metal_op_encode_impl(ctx, idx);
    if (idx + res > ctx->n_nodes()) {
        GGML_ABORT("fusion error: nodes spanning multiple encoders have been fused. this indicates a bug in the fusion logic %s",
                "https://github.com/ggml-org/llama.cpp/pull/14849");
    }

    if (ctx->use_capture) {
        ggml_metal_encoder_debug_group_pop(ctx->enc);
    }

    return res;
}

// CONCAT + CPY + SSM_CONV + UNARY(silu), see GGML_METAL_FUSION_SSM_CONV_STATE
static int ggml_metal_op_ssm_conv_state(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * cc   = ctx->node(idx);
    const ggml_tensor * cpy  = ctx->node(idx + 1);
    const ggml_tensor * conv = ctx->node(idx + 2);
    const ggml_tensor * un   = ctx->node(idx + 3);

    const ggml_tensor * st = cc->src[0];
    const ggml_tensor * x  = cc->src[1];
    const ggml_tensor * ds = cpy->src[1];

    const int32_t C      = (int32_t) st->ne[1];
    const int32_t n_seqs = (int32_t) st->ne[2];

    if (n_fuse == 8) {
        // + the q/k L2 norms, see GGML_METAL_FUSION_SSM_CONV_STATE_NORM
        const ggml_tensor * nq = ctx->node(idx + 4);
        const ggml_tensor * sq = ctx->node(idx + 5);
        const ggml_tensor * sk = ctx->node(idx + 7);

        const int32_t hd = (int32_t) nq->ne[0];

        ggml_metal_kargs_ssm_conv_state_norm args = {
            /*.hd    =*/ hd,
            /*.n_q   =*/ (int32_t) sq->ne[1],
            /*.n_k   =*/ (int32_t) sk->ne[1],
            /*.eps   =*/ ggml_get_op_params_f32(nq, 0),
            /*.scale =*/ ggml_get_op_params_f32(sq, 0),
            /*.bias  =*/ ggml_get_op_params_f32(sq, 1),
            /*.nb01  =*/ st->nb[1],
            /*.nb02  =*/ st->nb[2],
            /*.nb11  =*/ x->nb[1],
            /*.nb12  =*/ x->nb[2],
            /*.nb2   =*/ un->nb[2],
            /*.nbs1  =*/ ds->nb[1],
            /*.nbq1  =*/ sq->nb[1],
            /*.nbq3  =*/ sq->nb[3],
            /*.nbk1  =*/ sk->nb[1],
            /*.nbk3  =*/ sk->nb[3],
        };

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_state(lib, true);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(st),           1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[1]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(un),           4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ds),           5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sq),           6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sk),           7);

        ggml_metal_encoder_dispatch_threadgroups(enc, C/hd, n_seqs, 1, 32, 1, 1);

        if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
            GGML_LOG_DEBUG("%s: fuse: CONCAT + CPY + SSM_CONV + UNARY + 2 x (RMS_NORM + SCALE)\n", __func__);
        }

        return n_fuse;
    }

    if (x->ne[0] > 1) {
        // a prompt: the conv step reads the state and the new columns where they are, see kernel_ssm_conv_state_prefill_f32
        const int32_t T = (int32_t) x->ne[0];

        ggml_metal_kargs_ssm_conv_state_prefill args = {
            /*.C    =*/ C,
            /*.T    =*/ T,
            /*.nb01 =*/ st->nb[1],
            /*.nb02 =*/ st->nb[2],
            /*.nb10 =*/ x->nb[0],
            /*.nb11 =*/ x->nb[1],
            /*.nb12 =*/ x->nb[2],
            /*.nb1  =*/ un->nb[1],
            /*.nb2  =*/ un->nb[2],
            /*.nbs1 =*/ ds->nb[1],
        };

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_state_prefill(lib);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(st),           1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[1]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(un),           4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ds),           5);

        const int nth = 256;
        ggml_metal_encoder_dispatch_threadgroups(enc, (C + nth - 1)/nth, T, n_seqs, nth, 1, 1);

        if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
            GGML_LOG_DEBUG("%s: fuse: CONCAT + CPY + SSM_CONV + UNARY (prompt)\n", __func__);
        }

        return n_fuse;
    }

    ggml_metal_kargs_ssm_conv_state args = {
        /*.C    =*/ C,
        /*.nb01 =*/ st->nb[1],
        /*.nb02 =*/ st->nb[2],
        /*.nb11 =*/ x->nb[1],
        /*.nb12 =*/ x->nb[2],
        /*.nb2  =*/ un->nb[2],
        /*.nbs1 =*/ ds->nb[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_state(lib, false);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(st),           1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(un),           4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ds),           5);

    const int nth = 128;
    ggml_metal_encoder_dispatch_threadgroups(enc, (C + nth - 1)/nth, n_seqs, 1, nth, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: CONCAT + CPY + SSM_CONV + UNARY\n", __func__);
    }

    return n_fuse;
}

// CONCAT + SET_ROWS + SSM_CONV + UNARY(silu), see GGML_METAL_FUSION_SSM_CONV_VERIFY
static int ggml_metal_op_ssm_conv_verify(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * cc   = ctx->node(idx);
    const ggml_tensor * sr   = ctx->node(idx + 1);
    const ggml_tensor * conv = ctx->node(idx + 2);
    const ggml_tensor * un   = ctx->node(idx + 3);

    const ggml_tensor * st  = cc->src[0];
    const ggml_tensor * x   = cc->src[1];
    const ggml_tensor * win = sr->src[0];

    const int32_t C      = (int32_t) st->ne[1];
    const int32_t n_seqs = (int32_t) st->ne[2];

    ggml_metal_kargs_ssm_conv_verify args = {
        /*.C    =*/ C,
        /*.n_t  =*/ (int32_t) x->ne[0],
        /*.kw   =*/ (int32_t) win->ne[1],
        /*.off  =*/ (int32_t) (win->view_offs/sizeof(float)),
        /*.nb01 =*/ st->nb[1],
        /*.nb02 =*/ st->nb[2],
        /*.nb10 =*/ x->nb[0],
        /*.nb11 =*/ x->nb[1],
        /*.nb12 =*/ x->nb[2],
        /*.nb1  =*/ un->nb[1],
        /*.nb2  =*/ un->nb[2],
        /*.nbs1 =*/ sr->nb[1],
        /*.nbs2 =*/ sr->nb[2],
        /*.nbs3 =*/ sr->nb[3],
    };

    auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_verify(lib, false);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(st),           1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr->src[1]),   4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(un),           5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr),           6);

    const int nth = 128;
    ggml_metal_encoder_dispatch_threadgroups(enc, (C + nth - 1)/nth, n_seqs, 1, nth, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: CONCAT + SET_ROWS + SSM_CONV + UNARY\n", __func__);
    }

    return n_fuse;
}

// CONCAT + GET_ROWS + SET_ROWS + SSM_CONV(tree) + UNARY(silu), see GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE
static int ggml_metal_op_ssm_conv_verify_tree(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * cc   = ctx->node(idx);
    const ggml_tensor * sr   = ctx->node(idx + 2);
    const ggml_tensor * conv = ctx->node(idx + 3);
    const ggml_tensor * un   = ctx->node(idx + 4);

    const ggml_tensor * st = cc->src[0];
    const ggml_tensor * x  = cc->src[1];

    const int32_t C = (int32_t) st->ne[1];

    ggml_metal_kargs_ssm_conv_verify args = {
        /*.C    =*/ C,
        /*.n_t  =*/ (int32_t) x->ne[0],
        /*.kw   =*/ (int32_t) x->ne[0],
        /*.off  =*/ 0,
        /*.nb01 =*/ st->nb[1],
        /*.nb02 =*/ st->nb[2],
        /*.nb10 =*/ x->nb[0],
        /*.nb11 =*/ x->nb[1],
        /*.nb12 =*/ x->nb[2],
        /*.nb1  =*/ un->nb[1],
        /*.nb2  =*/ un->nb[2],
        /*.nbs1 =*/ sr->nb[1],
        /*.nbs2 =*/ sr->nb[2],
        /*.nbs3 =*/ sr->nb[3],
    };

    auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_verify(lib, true);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(st),           1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr->src[1]),   4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(un),           5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr),           6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[2]), 7);

    const int nth = 128;
    ggml_metal_encoder_dispatch_threadgroups(enc, (C + nth - 1)/nth, 1, 1, nth, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: CONCAT + GET_ROWS + SET_ROWS + SSM_CONV (tree) + UNARY\n", __func__);
    }

    return n_fuse;
}

// CONCAT + CPY + SSM_CONV + ADD + SCALE, see GGML_METAL_FUSION_SSM_CONV_STATE_RESID
static int ggml_metal_op_ssm_conv_state_resid(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * cc    = ctx->node(idx);
    const ggml_tensor * cpy   = ctx->node(idx + 1);
    const ggml_tensor * conv  = ctx->node(idx + 2);
    const ggml_tensor * scale = ctx->node(idx + 4);

    // with the trailing ADD the group ends in it, and its other operand is the residual
    const ggml_tensor * out = ctx->node(idx + n_fuse - 1);
    const ggml_tensor * res = nullptr;
    if (n_fuse == 6) {
        res = out->src[0] == scale ? out->src[1] : out->src[0];
    }

    const ggml_tensor * st = cc->src[0];
    const ggml_tensor * x  = cc->src[1];
    const ggml_tensor * ds = cpy->src[1];

    const int32_t C      = (int32_t) st->ne[1];
    const int32_t n_seqs = (int32_t) st->ne[2];

    ggml_metal_kargs_ssm_conv_state_resid args = {
        /*.C     =*/ C,
        /*.scale =*/ ggml_get_op_params_f32(scale, 0),
        /*.bias  =*/ ggml_get_op_params_f32(scale, 1),
        /*.nb01  =*/ st->nb[1],
        /*.nb02  =*/ st->nb[2],
        /*.nb11  =*/ x->nb[1],
        /*.nb12  =*/ x->nb[2],
        /*.nb2   =*/ out->nb[1],
        /*.nbs1  =*/ ds->nb[1],
        /*.nbr   =*/ res ? res->nb[1] : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_state_resid(lib, res != nullptr);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(st),           1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(conv->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out),          4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ds),           5);
    if (res) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(res),        6);
    }

    const int nth = 128;
    ggml_metal_encoder_dispatch_threadgroups(enc, (C + nth - 1)/nth, n_seqs, 1, nth, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: CONCAT + CPY + SSM_CONV + ADD + SCALE%s\n", __func__, res ? " + ADD" : "");
    }

    return n_fuse;
}

// [RMS_NORM] [CONCAT] [REPEAT] MUL_MAT + SOFT_MAX + CONT + MUL_MAT [+ CONT], see GGML_METAL_FUSION_DEPTH_MIX
static int ggml_metal_op_depth_mix(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < n_fuse; ++i) {
        nodes[i] = ctx->node(idx + i);
    }
    const ggml_metal_depth_mix_nodes m = ggml_metal_fusion_depth_mix_nodes(nodes, n_fuse);

    const ggml_tensor * states = m.concat ? m.concat : m.scores->src[0];
    const ggml_tensor * stack  = m.concat ? m.concat->src[0] : states;
    const ggml_tensor * last   = m.norm ? m.norm->src[0] : m.concat ? m.concat->src[1] : stack;
    const ggml_tensor * query  = m.repeat ? m.repeat->src[0] : m.scores->src[1];
    const ggml_tensor * dst    = m.tail ? m.tail : m.out;

    const int last_mode = m.norm ? GGML_METAL_DEPTH_MIX_LAST_NORM : m.concat ? GGML_METAL_DEPTH_MIX_LAST_READ : GGML_METAL_DEPTH_MIX_LAST_NONE;

    // dst holds [n_embd, n_queries, n_tokens] with contiguous channels: the one-query out [1, n_embd, n_tokens], the CONT
    // of its permute, or the CONT of a whole view of the one-query out, n_embd floats per token whatever the view's rank
    const bool dst_copy = m.tail && m.tail->src[0]->op == GGML_OP_VIEW;

    ggml_metal_kargs_depth_mix args = {
        /*.n_embd4   =*/ (int32_t) (states->ne[0]/4),
        /*.n_stack   =*/ (int32_t) stack->ne[1],
        /*.n_queries =*/ (int32_t) query->ne[1],
        /*.scale     =*/ ggml_get_op_params_f32(m.soft_max, 0),
        /*.eps       =*/ m.norm ? ggml_get_op_params_f32(m.norm, 0) : 0.0f,
        /*.nbs1      =*/ stack->nb[1],
        /*.nbs2      =*/ stack->nb[2],
        /*.nbl2      =*/ last->nb[2],
        /*.nbq1      =*/ query->nb[1],
        /*.nbd1      =*/ m.tail && !dst_copy ? dst->nb[1] : 0,
        /*.nbd2      =*/ dst_copy ? states->ne[0]*sizeof(float) : dst->nb[2],
    };

    auto pipeline = ggml_metal_library_get_pipeline_depth_mix(lib, last_mode);

    // one float4 channel per thread, in whole simdgroups
    constexpr int simd_width = 32;
    const int nth_max = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), simd_width*GGML_METAL_DEPTH_MIX_MAX_SIMDGROUPS);
    const int nth     = std::min(nth_max, (args.n_embd4 + simd_width - 1)/simd_width*simd_width);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(stack), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(last),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(query), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),   4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, states->ne[2], 1, 1, nth, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: DEPTH_MIX (%d nodes, last mode %d)\n", __func__, n_fuse, last_mode);
    }

    return n_fuse;
}

static constexpr int GGML_METAL_LOOP_CTRL_NTH = 256;

// partial sums per simdgroup in pass 1: cur and msg squares and their dot products with the two weight halves
static constexpr int GGML_METAL_LOOP_CTRL_N_SUMS = 4;

static constexpr int GGML_METAL_SIMD_WIDTH = 32;

static void ggml_metal_op_loop_ctrl_down(ggml_metal_op_t ctx, ggml_metal_kargs_loop_ctrl args,
        const ggml_tensor * cur, const ggml_tensor * msg, const ggml_tensor * wd, const ggml_tensor * gate) {
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_loop_ctrl(ctx->lib, false);

    const int nth = MIN(GGML_METAL_LOOP_CTRL_NTH, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nsg = nth/GGML_METAL_SIMD_WIDTH;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cur),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(msg),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(wd),   3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate), 4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(GGML_METAL_LOOP_CTRL_N_SUMS*nsg*sizeof(float), 16), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, args.rank, cur->ne[1], 1, nth, 1, 1);
}

static void ggml_metal_op_loop_ctrl_up(ggml_metal_op_t ctx, ggml_metal_kargs_loop_ctrl args,
        const ggml_tensor * cur, const ggml_tensor * msg, const ggml_tensor * gate,
        const ggml_tensor * wg, const ggml_tensor * wf, const ggml_tensor * dst) {
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_loop_ctrl(ctx->lib, true);

    const int nth = MIN(GGML_METAL_LOOP_CTRL_NTH, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nsg = nth/GGML_METAL_SIMD_WIDTH;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cur),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(msg),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(wg),   4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(wf),   5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),  6);

    ggml_metal_encoder_dispatch_threadgroups(enc, (args.n + nsg - 1)/nsg, cur->ne[1], 1, nth, 1, 1);
}

// Inkling 2's loop controller (see GGML_METAL_FUSION_LOOP_CTRL): pass 1 writes the gate, pass 2 reads it and writes the mix
static int ggml_metal_op_loop_ctrl(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * concat = ctx->node(idx);
    const ggml_tensor * norm   = ctx->node(idx + 1);
    const ggml_tensor * gate   = ctx->node(idx + 2);
    const ggml_tensor * forget = ctx->node(idx + 3);
    const ggml_tensor * gain   = ctx->node(idx + 7);
    const ggml_tensor * dst    = ctx->node(idx + n_fuse - 1);

    const ggml_tensor * cur = concat->src[0]->src[0];
    const ggml_tensor * msg = concat->src[1]->src[0];

    ggml_metal_kargs_loop_ctrl args = {
        /*.n    =*/ (int32_t) cur->ne[0],
        /*.rank =*/ (int32_t) gate->src[0]->ne[1],
        /*.eps  =*/ ggml_get_op_params_f32(norm, 0),
    };

    ggml_metal_op_loop_ctrl_down(ctx, args, cur, msg, gate->src[0], gate);

    ggml_metal_op_concurrency_reset(ctx);

    ggml_metal_op_loop_ctrl_up(ctx, args, cur, msg, gate, gain->src[0], forget->src[0], dst);

    return n_fuse;
}

int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_STATE ||
                       ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_STATE_NORM)) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_ssm_conv_state(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_STATE_RESID) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_ssm_conv_state_resid(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_VERIFY) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_ssm_conv_verify(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_ssm_conv_verify_tree(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_DEPTH_MIX) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_depth_mix(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_LOOP_CTRL) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_loop_ctrl(ctx, idx, n);
        }
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t dim = ((const int32_t *) op->op_params)[0];

    const bool is_q = ggml_is_quantized(op->type);

    // for quantized types, concat is done at the block level (nb0 == type_size == block size)
    int32_t ne00_arg = ne00;
    int32_t ne10_arg = ne10;
    int32_t ne0_arg  = ne0;
    if (is_q) {
        const int32_t blck = ggml_blck_size(op->type);
        GGML_ASSERT(ne00 % blck == 0);
        GGML_ASSERT(ne10 % blck == 0);
        GGML_ASSERT(ne0  % blck == 0);
        ne00_arg = ne00/blck;
        ne10_arg = ne10/blck;
        ne0_arg  = ne0/blck;
    }

    int nth = std::min(256, ne0_arg);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;
    if (nth < 256) {
        nrptg = std::min((256 + nth - 1) / nth, ne1);
        if (nrptg * nth > 256) {
            nrptg = 256 / nth;
        }
    }

    const int nw0 = (ne1 + nrptg - 1) / nrptg;

    // split long rows across threadgroups when there are too few rows to fill the GPU
    const int64_t n_rows = (int64_t) nw0*ne2*ne3;

    int nc0 = 1;
    if (nrptg == 1) {
        nc0 = (int) std::max<int64_t>(1, std::min<int64_t>((ne0_arg + nth - 1)/nth, (GGML_METAL_MIN_THREADGROUPS + n_rows - 1)/n_rows));
    }

    ggml_metal_kargs_concat args = {
        /*.ne00 =*/ ne00_arg,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10_arg,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0_arg,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.dim  =*/ dim,
        /*.nc0  =*/ nc0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_concat(lib, op->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*nc0, ne2, ne3, nth, nrptg, 1);

    return 1;
}

// the DFlash2 drafter's dynamic short conv (see GGML_METAL_FUSION_DFLASH2_CONV)
static int ggml_metal_op_dflash2_conv(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * rep  = ctx->node(idx);
    const ggml_tensor * wall = ctx->node(idx + 1);
    const ggml_tensor * mul0 = ctx->node(idx + 2);
    const ggml_tensor * pad  = ctx->node(idx + 3);
    const ggml_tensor * out  = ctx->node(idx + n_fuse - 1);

    const ggml_tensor * coef = rep->src[0];
    const ggml_tensor * base = wall->src[1];
    const ggml_tensor * x    = mul0->src[0];

    // GGML_METAL_FUSION_DFLASH2_CONV_ADD: out is the residual ADD after the conv; GGML_METAL_FUSION_DFLASH2_CONV_NORM: then
    // the RMS_NORM + MUL of it, nrm
    const ggml_tensor * res = nullptr;
    const ggml_tensor * nrm = nullptr;
    const ggml_tensor * nw  = nullptr;
    float eps = 0.0f;
    if (n_fuse == 9) {
        nrm = out;
        out = ctx->node(idx + 6);
        const ggml_tensor * norm = ctx->node(idx + 7);
        nw  = nrm->src[0] == norm ? nrm->src[1] : nrm->src[0];
        memcpy(&eps, norm->op_params, sizeof(float));
    }
    if (out->op == GGML_OP_ADD && n_fuse >= 7) {
        const ggml_tensor * conv = ctx->node(idx + 5);
        res = out->src[0] == conv ? out->src[1] : out->src[0];
    }

    ggml_metal_kargs_dflash2_conv args = {
        /*.ne0   =*/ (int32_t) out->ne[0],
        /*.ne1   =*/ (int32_t) out->ne[1],
        /*.block =*/ (int32_t) pad->ne[1],
        /*.gs    =*/ (int32_t) rep->ne[0],
        /*.nbx1  =*/ x->nb[3],
        /*.nbc1  =*/ coef->nb[2],
        /*.nbc2  =*/ coef->nb[3],
        /*.nbb1  =*/ base->nb[2],
        /*.nbd1  =*/ out->nb[1],
        /*.nbr1  =*/ res ? res->nb[1] : 0,
        /*.nbn1  =*/ nrm ? nrm->nb[1] : 0,
        /*.eps   =*/ eps,
    };

    auto pipeline = nrm ? ggml_metal_library_get_pipeline_dflash2_conv_norm(lib) : ggml_metal_library_get_pipeline_dflash2_conv(lib);

    const int n4  = args.ne0/4;
    const int nth = nrm ? std::min(1024, (n4 + 31)/32*32) : std::min(256, (n4 + 31)/32*32);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),    1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(coef), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(base), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(out),  4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res ? res : out), 5);

    if (nrm) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(nw),  6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(nrm), 7);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, args.ne1, 1, nth, 1, 1);
        return n_fuse;
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, (n4 + nth - 1)/nth, args.ne1, 1, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_repeat(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_DEPTH_MIX) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_depth_mix(ctx, idx, n);
        }
        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_DFLASH2_CONV ||
                       ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_DFLASH2_CONV_ADD ||
                       ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_DFLASH2_CONV_NORM)) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_dflash2_conv(ctx, idx, n);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // TODO: optimize for degenerate cases such as ggml_nelements(op->src[0]) == 1 and others

    auto pipeline = ggml_metal_library_get_pipeline_repeat(lib, op->type);

    ggml_metal_kargs_repeat args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_acc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(ggml_is_contiguous_rows(op->src[1]));

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);
        const int nw0 = (ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ pnb1,
        /*.nb02 =*/ pnb2,
        /*.nb03 =*/ pnb3,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
        /*.offs =*/ offs,
        /*.o1   =*/ { 0 },
    };

    auto pipeline = ggml_metal_library_get_pipeline_bin_one(lib, GGML_OP_ADD);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    int nth = 1;

    while (2*nth < args.ne0 && nth < nth_max) {
        nth *= 2;
    }

    ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, nth, 1, 1);

    return 1;
}

// UNARY (silu/sigmoid/softplus) + MUL in one pass (see GGML_METAL_FUSION_UNARY_MUL)
static int ggml_metal_op_unary_mul(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_tensor * unary = ctx->node(idx);
    ggml_tensor * mul   = ctx->node(idx + n_fuse - 1);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * src0  = unary->src[0];
    const ggml_tensor * other = mul->src[0] == unary ? mul->src[1] : mul->src[0];

    auto pipeline = ggml_metal_library_get_pipeline_unary_mul(lib, unary, mul);

    GGML_TENSOR_LOCALS( int32_t, ne0, src0,  ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, src0,  nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, other, ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, other, nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  mul,   ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  mul,   nb);

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.offs =*/ 0,
        /*.o1   =*/ { 0 },
    };

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne10 = ne10/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src0),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(other), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),   3);

    if (pipeline.cnt) {
        const int n = pipeline.c4 ? ggml_nelements(mul)/4 : ggml_nelements(mul);

        const int nth = MIN(256, n);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n + nth - 1)/nth, 1, 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        int nth = 1;
        while (2*nth < args.ne0 && nth < nth_max) {
            nth *= 2;
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);
    }

    return n_fuse;
}

static constexpr int GGML_METAL_SITU_NTH_MAX = 256;

// smallest power of two covering ne0, capped at nth_max
static int ggml_metal_op_situ_nth(int ne0, int nth_max) {
    int nth = 1;
    while (nth < ne0 && nth < nth_max) {
        nth *= 2;
    }
    return nth;
}

// situ(gate, up) in one pass over the gate and up rows (see GGML_METAL_FUSION_SITU)
static int ggml_metal_op_situ(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * gate_in  = ctx->node(idx);
    const ggml_tensor * gate_out = ctx->node(idx + 2);
    const ggml_tensor * up_in    = ctx->node(idx + 5);
    const ggml_tensor * up_out   = ctx->node(idx + 7);
    const ggml_tensor * dst      = ctx->node(idx + n_fuse - 1);

    const ggml_tensor * gate = gate_in->src[0];
    const ggml_tensor * up   = up_in->src[0];

    auto pipeline = ggml_metal_library_get_pipeline_situ(lib, gate, up, dst);

    const int ne0 = pipeline.c4 ? (int) dst->ne[0]/4 : (int) dst->ne[0];

    ggml_metal_kargs_situ args = {
        /*.ne0            =*/ ne0,
        /*.ne1            =*/ (int32_t) dst->ne[1],
        /*.ne2            =*/ (int32_t) dst->ne[2],
        /*.ne3            =*/ (int32_t) dst->ne[3],
        /*.nb01           =*/ gate->nb[1],
        /*.nb02           =*/ gate->nb[2],
        /*.nb03           =*/ gate->nb[3],
        /*.nb11           =*/ up->nb[1],
        /*.nb12           =*/ up->nb[2],
        /*.nb13           =*/ up->nb[3],
        /*.nb1            =*/ dst->nb[1],
        /*.nb2            =*/ dst->nb[2],
        /*.nb3            =*/ dst->nb[3],
        /*.gate_in_scale  =*/ ggml_get_op_params_f32(gate_in,  0),
        /*.gate_in_bias   =*/ ggml_get_op_params_f32(gate_in,  1),
        /*.gate_out_scale =*/ ggml_get_op_params_f32(gate_out, 0),
        /*.gate_out_bias  =*/ ggml_get_op_params_f32(gate_out, 1),
        /*.up_in_scale    =*/ ggml_get_op_params_f32(up_in,    0),
        /*.up_in_bias     =*/ ggml_get_op_params_f32(up_in,    1),
        /*.up_out_scale   =*/ ggml_get_op_params_f32(up_out,   0),
        /*.up_out_bias    =*/ ggml_get_op_params_f32(up_out,   1),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gate), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),  3);

    const int nth_max = MIN(GGML_METAL_SITU_NTH_MAX, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nth     = ggml_metal_op_situ_nth(ne0, nth_max);

    ggml_metal_encoder_dispatch_threadgroups(enc, dst->ne[1], dst->ne[2], dst->ne[3], nth, 1, 1);

    return n_fuse;
}

// UNARY(sigmoid) + SCALE + DSV4_HC_POST, defined with the DSV4_HC ops
static int ggml_metal_op_hc_post_gate(ggml_metal_op_t ctx, int idx, int n_fuse);
static int ggml_metal_op_hc_post_norm(ggml_metal_op_t ctx, int idx, int n_fuse);

// SCALE + UNARY(silu) + MUL_MAT + DSV4_HC_PRE, see GGML_METAL_FUSION_HC_PRE_MM
// the tail of a mixer of hc streams of n_embd runs on kernel_hc_pre_mm_mma: 4 streams, a device with simdgroup matrices,
// unless GGML_METAL_HC_PRE_MMA=0
static bool ggml_metal_op_hc_pre_mma_ok(const ggml_metal_device_props * props, int64_t hc, int64_t n_embd) {
    static const bool enabled = getenv("GGML_METAL_HC_PRE_MMA") == nullptr || atoi(getenv("GGML_METAL_HC_PRE_MMA")) != 0;
    return enabled && props->has_simdgroup_mm && hc == 4 && n_embd % 8 == 0;
}

// a HC_PRE_MM group of more tokens than the scalar kernel takes runs fused only on kernel_hc_pre_mm_mma: at 16 and 32
// tokens the scalar kernel is slower than the unfused ops (see ggml_metal_fusion_check_hc_pre_mm)
static bool ggml_metal_op_hc_pre_mm_fuses(ggml_metal_op_t ctx, int idx) {
    const ggml_tensor * sc  = ctx->node(idx);
    const ggml_tensor * pre = ctx->node(idx + 3);

    return sc->src[0]->ne[1] <= GGML_METAL_HC_PRE_MM_MAX_TOKENS ||
        ggml_metal_op_hc_pre_mma_ok(ggml_metal_device_get_props(ctx->dev), pre->src[0]->ne[1], pre->ne[0]);
}

// the tail of the mixer at the SCALE node idx; its input r is read from bid_r, as the sum of nsplit K slices nb_rs bytes
// apart (nsplit > 1: kernel_hc_pre_mm_mma only)
static void ggml_metal_op_hc_pre_mm_encode(ggml_metal_op_t ctx, int idx, ggml_metal_buffer_id bid_r_in, int nsplit, uint64_t nb_rs) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * sc  = ctx->node(idx);
    const ggml_tensor * mm  = ctx->node(idx + 2);
    const ggml_tensor * pre = ctx->node(idx + 3);
    const ggml_tensor * r   = sc->src[0];
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * x   = pre->src[0];

    const int nt = (int) r->ne[1];
    const int hc = (int) x->ne[1];

    float s_scale, s_bias, p_scale;
    memcpy(&s_scale, ((const int32_t *) sc->op_params) + 0, sizeof(float));
    memcpy(&s_bias,  ((const int32_t *) sc->op_params) + 1, sizeof(float));
    p_scale = ggml_get_op_params_f32(pre, 0);

    ggml_metal_kargs_hc_pre_mm args = {
        /*.n_embd  =*/ (int32_t) pre->ne[0],
        /*.hc      =*/ hc,
        /*.n_li    =*/ (int32_t) r->ne[0],
        /*.s_scale =*/ s_scale,
        /*.s_bias  =*/ s_bias,
        /*.p_scale =*/ p_scale,
        /*.nb_r1   =*/ r->nb[1],
        /*.nb_s1   =*/ sc->nb[1],
        /*.nb_w1   =*/ w->nb[1],
        /*.nb_x1   =*/ x->nb[1],
        /*.nb_x2   =*/ x->nb[2],
        /*.nb_d1   =*/ pre->nb[1],
        /*.nt      =*/ nt,
        /*.nsplit  =*/ nsplit,
        /*.nb_rs   =*/ nb_rs,
    };

    // 4 streams on the matrix units (kernel_hc_pre_mm_mma), up to 32 tokens; else the scalar kernel, 8 tokens at a time
    const bool mma = ggml_metal_op_hc_pre_mma_ok(ggml_metal_device_get_props(ctx->dev), hc, pre->ne[0]);

    GGML_ASSERT(mma || nsplit == 1);

    // the matrix-unit tail (kernel_hc_pre_mm_sk) from GGML_METAL_SK_TAIL_MINT tokens (default 9) to 64, unsplit down rows
    static const int sk_tail_mint = getenv("GGML_METAL_SK_TAIL_MINT") ? atoi(getenv("GGML_METAL_SK_TAIL_MINT")) : 9;
    const bool sk = mma && nsplit == 1 && ggml_metal_device_get_props(ctx->dev)->has_tensor_mmid && sk_tail_mint > 0 &&
        nt >= sk_tail_mint && nt <= 64 && w->ne[0] == 256 && (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_Q8_0) &&
        args.nb_r1 % 16 == 0 && (uintptr_t) r->data % 16 == 0;

    if (sk) {
        char name[128];
        snprintf(name, sizeof(name), "kernel_hc_pre_mm_sk_%s_f%d", ggml_type_name(w->type), (nt + 15)/16);

        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }
        GGML_ASSERT(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 256);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_r_in,                     1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),   2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),   3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),  4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pre), 5);
        // the gates of the 8 simdgroups for one fragment
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*16*32*sizeof(float), 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, pre->ne[0]/8, 1, 1, 32, 8, 1);
    } else if (mma) {
        const int rt  = nt <= 8 ? 1 : nt <= 16 ? 2 : 4;
        const int nsg = 4; // HC_PRE_MMA_NSG

        auto pipeline = ggml_metal_library_get_pipeline_hc_pre_mm_mma(lib, w->type, rt);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_r_in,                     1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),   2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),   3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),  4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pre), 5);
        // the K slices of the simdgroups [nsg][rt][hc][64], then the activated gates [hc][8][8*rt]
        ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) (nsg*rt*hc*64 + hc*64*rt)*sizeof(float), 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, pre->ne[0]/8, (nt + 8*rt - 1)/(8*rt), 1, 32, nsg, 1);
    } else {
        const int E   = GGML_METAL_HC_PRE_MM_E;
        const int nsg = GGML_METAL_HC_PRE_MM_NSG;
        const int tc  = GGML_METAL_HC_PRE_MM_TC;

        GGML_ASSERT(pre->ne[0] % E == 0);

        for (int t0 = 0; t0 < nt; t0 += tc) {
            const int n = std::min(tc, nt - t0);

            auto pipeline = ggml_metal_library_get_pipeline_hc_pre_mm(lib, w->type, n);

            ggml_metal_buffer_id bid_r   = bid_r_in;
            ggml_metal_buffer_id bid_x   = ggml_metal_get_buffer_id(x);
            ggml_metal_buffer_id bid_sc  = ggml_metal_get_buffer_id(sc);
            ggml_metal_buffer_id bid_pre = ggml_metal_get_buffer_id(pre);

            bid_r.offs   += t0*r->nb[1];
            bid_x.offs   += t0*x->nb[2];
            bid_sc.offs  += t0*sc->nb[1];
            bid_pre.offs += t0*pre->nb[1];

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_r,                      1);
            ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w), 2);
            ggml_metal_encoder_set_buffer  (enc, bid_x,                      3);
            ggml_metal_encoder_set_buffer  (enc, bid_sc,                     4);
            ggml_metal_encoder_set_buffer  (enc, bid_pre,                    5);
            // the activated gates [hc*E][n], then the silu inputs of a token chunk [tc][GGML_METAL_HC_PRE_MM_K]
            ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD((size_t) (hc*E*n + tc*GGML_METAL_HC_PRE_MM_K)*sizeof(float), 16), 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, pre->ne[0]/E, 1, 1, 32, nsg, 1);
        }
    }

}

static int ggml_metal_op_hc_pre_mm(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    ggml_metal_op_hc_pre_mm_encode(ctx, idx, ggml_metal_get_buffer_id(ctx->node(idx)->src[0]), 1, 0);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: SCALE + UNARY + MUL_MAT + DSV4_HC_PRE\n", __func__);
    }

    return n_fuse;
}

int ggml_metal_op_unary(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_PRE_MM && ggml_metal_op_hc_pre_mm_fuses(ctx, idx)) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_hc_pre_mm(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_UNARY_MUL) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_unary_mul(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SITU) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_situ(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_POST_GATE) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_hc_post_gate(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_POST_NORM) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_hc_post_norm(ctx, idx, n);
        }
    }

    ggml_tensor * op = ctx->node(idx);

    // the sigmoid and sqrt(softplus) TOPK_MOE fusions anchor at the gating unary node
    if (op->op == GGML_OP_UNARY && ctx->use_fusion() &&
        (ggml_get_unary_op(op) == GGML_UNARY_OP_SOFTPLUS || ggml_get_unary_op(op) == GGML_UNARY_OP_SIGMOID)) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_unary args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.slope =*/ 0.0,
        /*.scale =*/ 0.0,
        /*.bias  =*/ 0.0,
        /*.val   =*/ 0.0,
        /*.min   =*/ 0.0,
        /*.max   =*/ 0.0,
    };

    if (op->op == GGML_OP_LEAKY_RELU) {
        args.slope = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_SCALE) {
        args.scale = ggml_get_op_params_f32(op, 0);
        args.bias  = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_FILL) {
        args.val = ggml_get_op_params_f32(op, 0);
    }

    if (op->op == GGML_OP_CLAMP) {
        args.min = ggml_get_op_params_f32(op, 0);
        args.max = ggml_get_op_params_f32(op, 1);
    }

    if (op->op == GGML_OP_UNARY && ggml_get_unary_op(op) == GGML_UNARY_OP_XIELU) {
        args.slope = ggml_get_op_params_f32(op, 1); // alpha_n
        args.scale = ggml_get_op_params_f32(op, 2); // alpha_p
        args.bias  = ggml_get_op_params_f32(op, 3); // beta
        args.val   = ggml_get_op_params_f32(op, 4); // eps
    }

    auto pipeline = ggml_metal_library_get_pipeline_unary(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    if (pipeline.cnt) {
        const int n = pipeline.c4 ? ggml_nelements(op)/4 : ggml_nelements(op);

        const int nth = MIN(256, n);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n + nth - 1)/nth, 1, 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        const int nth = MIN(args.ne00, nth_max);
        const int nk0 = (args.ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}

// SWIGLU + MUL_MAT, defined with the mat-mul encoders
static int ggml_metal_op_glu_mul_mat(ggml_metal_op_t ctx, int idx, int n_fuse);

int ggml_metal_op_glu(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GLU_MUL_MAT) {
            const int n_glu = ggml_metal_op_glu_mul_mat(ctx, idx, n);
            if (n_glu > 0) {
                ctx->count_fusions(fusion);

                return n_glu;
            }
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    if (op->src[1]) {
        GGML_ASSERT(ggml_are_same_shape(op->src[0], op->src[1]));
    }

    auto pipeline = ggml_metal_library_get_pipeline_glu(lib, op);

    const int32_t swp = ggml_get_op_params_i32(op, 1);
    const float alpha = ggml_get_op_params_f32(op, 2);
    const float limit = ggml_get_op_params_f32(op, 3);

    const int32_t i00 = swp ? ne0 : 0;
    const int32_t i10 = swp ? 0 : ne0;

    ggml_metal_kargs_glu args = {
        /*.ne00 =*/ ne00,
        /*.nb01 =*/ nb01,
        /*.ne10 =*/ op->src[1] ? ne10 : ne00,
        /*.nb11 =*/ op->src[1] ? nb11 : nb01,
        /*.ne0  =*/ ne0,
        /*.nb1  =*/ nb1,
        /*.i00  =*/ op->src[1] ? 0 : i00,
        /*.i10  =*/ op->src[1] ? 0 : i10,
        /*.alpha=*/ alpha,
        /*.limit=*/ limit
    };

    const int64_t nrows = ggml_nrows(op->src[0]);

    // split each row over several threadgroups: with a single row (decode) one threadgroup would run on one GPU core
    const int32_t nth = std::max(1, std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), std::min(256, ne0)));
    const int32_t nk  = (ne0 + nth - 1)/nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk, nrows, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op  = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const uint64_t n = (uint64_t) ggml_nelements(op->src[0]);

    ggml_metal_kargs_sum args = {
        /*.np =*/ n,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum(lib, op);

    int nth = 32; // SIMD width

    while (nth < (int) n && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) n);

    const int nsg = (nth + 31) / 32;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(nsg * sizeof(float), 16), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_sum_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_sum_rows args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_sum_rows(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < args.ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (int) args.ne00);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_cumsum(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline_blk = ggml_metal_library_get_pipeline_cumsum_blk(lib, op);

    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_blk)) {
        nth *= 2;
    }

    GGML_ASSERT(ne00 <= nth*nth);

    const int64_t net0 = (ne00 + nth - 1) / nth;
    const int64_t net1 = ne01;
    const int64_t net2 = ne02;
    const int64_t net3 = ne03;

    const uint64_t nbt0 = sizeof(float);
    const uint64_t nbt1 = net0*nbt0;
    const uint64_t nbt2 = net1*nbt1;
    const uint64_t nbt3 = net2*nbt2;

    const size_t smem = GGML_PAD(32*sizeof(float), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    {
        ggml_metal_kargs_cumsum_blk args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.net0 =*/ net0,
            /*.net1 =*/ net1,
            /*.net2 =*/ net2,
            /*.net3 =*/ net3,
            /*.nbt0 =*/ nbt0,
            /*.nbt1 =*/ nbt1,
            /*.nbt2 =*/ nbt2,
            /*.nbt3 =*/ nbt3,
            /*.outb =*/ ne00 > nth,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
    }

    if (ne00 > nth) {
        ggml_metal_op_concurrency_reset(ctx);

        {
            ggml_metal_kargs_cumsum_blk args = {
                /*.ne00 =*/ net0,
                /*.ne01 =*/ net1,
                /*.ne02 =*/ net2,
                /*.ne03 =*/ net3,
                /*.nb00 =*/ nbt0,
                /*.nb01 =*/ nbt1,
                /*.nb02 =*/ nbt2,
                /*.nb03 =*/ nbt3,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
                /*.outb =*/ false,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_blk);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 3);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, net1, net2, net3, nth, 1, 1);
        }

        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline_add = ggml_metal_library_get_pipeline_cumsum_add(lib, op);

            ggml_metal_kargs_cumsum_add args = {
                /*.ne00 =*/ ne00,
                /*.ne01 =*/ ne01,
                /*.ne02 =*/ ne02,
                /*.ne03 =*/ ne03,
                /*.nb00 =*/ nb00,
                /*.nb01 =*/ nb01,
                /*.nb02 =*/ nb02,
                /*.nb03 =*/ nb03,
                /*.net0 =*/ net0,
                /*.net1 =*/ net1,
                /*.net2 =*/ net2,
                /*.net3 =*/ net3,
                /*.nbt0 =*/ nbt0,
                /*.nbt1 =*/ nbt1,
                /*.nbt2 =*/ nbt2,
                /*.nbt3 =*/ nbt3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline_add);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);

            ggml_metal_encoder_dispatch_threadgroups(enc, net0*ne01, ne02, ne03, nth, 1, 1);
        }
    }

    return 1;
}

// f32 rows copied as float4 need a row length and every row start 16-byte aligned
static bool ggml_metal_op_get_rows_use_vec4(const ggml_tensor * op) {
    constexpr size_t align = sizeof(float)*4;

    const ggml_tensor * src0 = op->src[0];

    return src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && src0->ne[0] % 4 == 0 &&
        src0->nb[1] % align == 0 && src0->nb[2] % align == 0 && src0->nb[3] % align == 0 &&
        op->nb[1] % align == 0 && op->nb[2] % align == 0 && op->nb[3] % align == 0 &&
        ggml_metal_get_buffer_id(src0).offs % align == 0 && ggml_metal_get_buffer_id(op).offs % align == 0;
}

// GET_ROWS + ADD x (kpool - 1) or CONT + RMS_NORM + MUL + ROPE + SET_ROWS, see GGML_METAL_FUSION_KPOOL_ROPE
static int ggml_metal_op_kpool_rope(ggml_metal_op_t ctx, int idx, int n_fuse) {
    const ggml_tensor * g    = ctx->node(idx);
    const ggml_tensor * c    = g->src[0];
    const ggml_tensor * norm = ctx->node(idx + n_fuse - 4);
    const ggml_tensor * mul  = ctx->node(idx + n_fuse - 3);
    const ggml_tensor * rope = ctx->node(idx + n_fuse - 2);
    const ggml_tensor * sr   = ctx->node(idx + n_fuse - 1);

    const int64_t kpool  = ctx->node(idx + 1)->op == GGML_OP_CONT ? 1 : n_fuse - 4;
    const int64_t n_pool = g->ne[1]/kpool;

    const ggml_tensor * w   = mul->src[1];
    const ggml_tensor * pos = rope->src[1];
    const ggml_tensor * ff  = rope->src[2];

    const int32_t * rp = (const int32_t *) rope->op_params;

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    float freq_base, freq_scale, ext_factor, attn_factor, beta_fast, beta_slow;
    memcpy(&freq_base,   rp +  5, sizeof(float));
    memcpy(&freq_scale,  rp +  6, sizeof(float));
    memcpy(&ext_factor,  rp +  7, sizeof(float));
    memcpy(&attn_factor, rp +  8, sizeof(float));
    memcpy(&beta_fast,   rp +  9, sizeof(float));
    memcpy(&beta_slow,   rp + 10, sizeof(float));

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    ggml_metal_kargs_kpool_rope args = {
        /*.ne00        =*/ (int32_t) c->ne[0],
        /*.n_pool      =*/ (int32_t) n_pool,
        /*.kpool       =*/ (int32_t) kpool,
        /*.nb_g        =*/ c->nb[1],
        /*.nb_set      =*/ sr->nb[1],
        /*.g_i32       =*/ g->src[1]->type == GGML_TYPE_I32,
        /*.r_i32       =*/ sr->src[1]->type == GGML_TYPE_I32,
        /*.eps         =*/ eps,
        /*.n_ctx_orig  =*/ rp[4],
        /*.freq_base   =*/ freq_base,
        /*.freq_scale  =*/ freq_scale,
        /*.ext_factor  =*/ ext_factor,
        /*.attn_factor =*/ attn_factor,
        /*.beta_fast   =*/ beta_fast,
        /*.beta_slow   =*/ beta_slow,
        /*.src2        =*/ ff != nullptr,
        /*.n_dims      =*/ rp[1],
        /*.sect_0      =*/ rp[11],
        /*.sect_1      =*/ rp[12],
        /*.sect_2      =*/ rp[13],
        /*.sect_3      =*/ rp[14],
    };

    auto pipeline = ggml_metal_library_get_pipeline_kpool_rope(ctx->lib, rp[2], rp[1]);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(c),           1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g->src[1]),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),           3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pos),         4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ff ? ff : w), 5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr->src[1]),  6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr),          7);

    // one simdgroup per pool
    const int nsg = 4;
    ggml_metal_encoder_dispatch_threadgroups(enc, (n_pool + nsg - 1)/nsg, 1, 1, 32, nsg, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: GET_ROWS + %d ADD + RMS_NORM + MUL + ROPE + SET_ROWS\n", __func__, (int) kpool - 1);
    }

    return n_fuse;
}

int ggml_metal_op_get_rows(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_KPOOL_ROPE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_kpool_rope(ctx, idx, n);
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const bool vec4 = ggml_metal_op_get_rows_use_vec4(op);

    // rows of fewer elements than a simdgroup (tree verify gathers single columns): a thread per row
    const ggml_type t0 = op->src[0]->type;
    const bool small = !vec4 && ne00 < 32 &&
        (t0 == GGML_TYPE_F32 || t0 == GGML_TYPE_F16 || t0 == GGML_TYPE_BF16 || t0 == GGML_TYPE_I32);

    // rows of an r32 LM head in the REPACK buffer (its tiles keep the size and the 32-row group offsets of the rows)
    const bool r32 = ggml_metal_tensor_is_r32(op->src[0]);
    GGML_ASSERT(!r32 || (t0 == GGML_TYPE_Q8_0 && !vec4 && !small));

    auto pipeline = r32 ? ggml_metal_library_get_pipeline(lib, "kernel_get_rows_q8_0_r32") :
        ggml_metal_library_get_pipeline_get_rows(lib, op->src[0]->type, vec4, small);
    if (r32 && !pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_get_rows_q8_0_r32", "kernel_get_rows_q8_0_r32", nullptr);
    }

    ggml_metal_kargs_get_rows args = {
        /*.ne00t =*/ vec4 ? ne00/4 : ggml_is_quantized(op->src[0]->type) ? ne00/16 : ne00,
        /*.ne00  =*/ ne00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    if (small) {
        const int nth = std::min(256, std::min(32*((ne10 + 31)/32), ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)));
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + nth - 1)/nth, ne11, ne12, nth, 1, 1);
        return 1;
    }

    const int nth = std::min(args.ne00t, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const int nw0 = (args.ne00t + nth - 1)/nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne10, ne11, ne12, nth, 1, 1);

    return 1;
}

int ggml_metal_op_set_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_set_rows(lib, op);

    const int32_t nk0 = ne0/ggml_blck_size(op->type);

    int nth = 32; // SIMD width

    while (nth < nk0 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    int nrptg = 1;
    if (nth > nk0) {
        nrptg = (nth + nk0 - 1)/nk0;
        nth   = nk0;

        if (nrptg*nth > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nrptg--;
        }
    }

    nth = std::min(nth, nk0);

    // short rows of a float destination: no idle rows, and several planes of dim 2 a threadgroup (kernel_set_rows_f). the
    // rollback slots of the conv states (3 values a row, 4 rows a channel) took one threadgroup of 33 threads (12 busy) per
    // channel and sequence: on an M5 Ultra a Qwen4-35B-A3B MTP verify of 4 sequences spent 17.6 us per write, now 7.4
    int nz = 1;
    if (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16) {
        nrptg = std::min(nrptg, std::max(ne01, 1));
        nz    = std::max(1, std::min(ne02, 256/(nth*nrptg)));
    }

    ggml_metal_kargs_set_rows args = {
        /*.nk0  =*/ nk0,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nrptg - 1)/nrptg, (ne02 + nz - 1)/nz, ne03, nth, nrptg, nz);

    return 1;
}

int ggml_metal_op_diag(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(int32_t,  ne, op, ne);
    GGML_TENSOR_LOCALS(uint64_t, nb, op, nb);

    ggml_metal_kargs_diag args = {
        /*.ne00 =*/ne00,
        /*.ne01 =*/ne01,
        /*.ne02 =*/ne02,
        /*.ne03 =*/ne03,
        /*.nb00 =*/nb00,
        /*.nb01 =*/nb01,
        /*.nb02 =*/nb02,
        /*.nb03 =*/nb03,
        /*.ne0  =*/ne0,
        /*.ne1  =*/ne1,
        /*.ne2  =*/ne2,
        /*.ne3  =*/ne3,
        /*.nb0  =*/nb0,
        /*.nb1  =*/nb1,
        /*.nb2  =*/nb2,
        /*.nb3  =*/nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_diag(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, 32, 1, 1);

    return 1;
}

int ggml_metal_op_lightning_indexer(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(op->op == GGML_OP_LIGHTNING_INDEXER);

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];
    const ggml_tensor * w = op->src[2];
    const ggml_tensor * m = op->src[3];

    GGML_ASSERT(q->type == GGML_TYPE_F32);
    GGML_ASSERT(k->type == GGML_TYPE_F32  ||
                k->type == GGML_TYPE_F16  ||
                k->type == GGML_TYPE_BF16 ||
                k->type == GGML_TYPE_Q4_0 ||
                k->type == GGML_TYPE_Q4_1 ||
                k->type == GGML_TYPE_Q5_0 ||
                k->type == GGML_TYPE_Q5_1 ||
                k->type == GGML_TYPE_Q8_0);
    GGML_ASSERT(w->type == GGML_TYPE_F32);
    GGML_ASSERT(m->type == GGML_TYPE_F16);
    GGML_ASSERT(op->type == GGML_TYPE_F32);

    GGML_ASSERT(q->ne[0] == OP_LIGHTNING_INDEXER_DK);

    // ggml_lightning_indexer_rows: the scores are of the K rows that the list names
    const ggml_tensor * k_rows = op->src[4];
    const int64_t       n_kv   = k_rows ? k_rows->ne[0] : k->ne[2];

    ggml_metal_kargs_lightning_indexer args = {
        /*.n_kv      =*/ (int32_t) n_kv,
        /*.n_batch   =*/ (int32_t) q->ne[2],
        /*.mask_ne3  =*/ (int32_t) m->ne[3],
        /*.nb1       =*/ op->nb[1],
        /*.nb3       =*/ op->nb[3],
        /*.nbq1      =*/ q->nb[1],
        /*.nbq2      =*/ q->nb[2],
        /*.nbq3      =*/ q->nb[3],
        /*.nbk2      =*/ k->nb[2],
        /*.nbk3      =*/ k->nb[3],
        /*.nbw1      =*/ w->nb[1],
        /*.nbw3      =*/ w->nb[3],
        /*.nbm1      =*/ m->nb[1],
        /*.nbm3      =*/ m->nb[3],
    };

    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q),  1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k),  2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w),  3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(m),  4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 5);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k_rows ? k_rows : op), 6);

    // few heads in prompt-size batches (Qwen4-35B-A3B's QSA, 4 heads): the queries of a simdgroup's tokens stay in
    // registers and the threadgroup stages its keys once (kernel_lightning_indexer_fh). It wins on GPUs with the tensor
    // API too: on an M5 Ultra all prompt-size cases of 2/4/8 heads run 1.58-2.37x faster (QSA at 2048 tokens and 32k
    // 1993 -> 855 us), server prefill +1.0/+1.9/+6.6% at 9k/33k/129k.
    // GGML_METAL_LI_FH=0 keeps kernel_lightning_indexer, GGML_METAL_LI_FH_NSG=8/16 sets the simdgroups
    {
        static const bool fh_enabled = getenv("GGML_METAL_LI_FH") == nullptr || atoi(getenv("GGML_METAL_LI_FH")) != 0;
        static const int  fh_nsg     = getenv("GGML_METAL_LI_FH_NSG") && atoi(getenv("GGML_METAL_LI_FH_NSG")) == 16 ? 16 : 8;

        const int64_t nh = q->ne[1];

        // a pipeline that cannot run the simdgroups of a threadgroup (register pressure) takes 8 of them, and the
        // older kernel if it cannot run those either
        ggml_metal_pipeline_with_params pipeline = {};
        int nsg = 0;
        if (fh_enabled && (nh == 2 || nh == 4 || nh == 8) && q->ne[2] >= OP_LIGHTNING_INDEXER_FH_MIN_BATCH) {
            for (int n : { fh_nsg, 8 }) {
                pipeline = ggml_metal_library_get_pipeline_lightning_indexer_fh(ctx->lib, op, n);
                if (pipeline.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 32*n) {
                    nsg = n;
                    break;
                }
            }
        }

        if (nsg > 0) {
            const int nk  = OP_LIGHTNING_INDEXER_FH_NK;
            const int ntg = nsg*(8/nh); // tokens of a threadgroup

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
            // the K tile, then a flag per simdgroup (the threadgroup's early exit)
            ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) nk*OP_LIGHTNING_INDEXER_DK*sizeof(ggml_fp16_t) + 16*sizeof(int16_t), 0);
            ggml_metal_encoder_dispatch_threadgroups(enc,
                    (n_kv + nk - 1)/nk,
                    (q->ne[2] + ntg - 1)/ntg,
                    q->ne[3], 32, nsg, 1);

            return 1;
        }
    }

    const int nsg   = OP_LIGHTNING_INDEXER_NSG;
    const int nkptg = OP_LIGHTNING_INDEXER_NKPSG*nsg;
    const int nbptg = OP_LIGHTNING_INDEXER_NBPTG;

    auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer(ctx->lib, op);
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_dispatch_threadgroups(enc,
            (n_kv + nkptg - 1)/nkptg,
            (q->ne[2] + nbptg - 1)/nbptg,
            q->ne[3], 32, nsg, 1);

    return 1;
}

// one threadgroup per group of n_group rows (see kernel_top_k_rows)
int ggml_metal_op_top_k_rows(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * top_k  = op->src[0];
    const ggml_tensor * score  = op->src[1];
    const ggml_tensor * blocks = op->src[2];
    const ggml_tensor * extra  = op->src[3];

    const int32_t n_kv    = ggml_get_op_params_i32(op, 0);
    const int32_t n_group = ggml_get_op_params_i32(op, 1);

    // ggml_top_k_rows_sel: the kernel selects the picks from the score (src[0] == src[1])
    if (top_k->type == GGML_TYPE_F32) {
        ggml_metal_kargs_top_k_rows args = {};
        args.n_kv     = n_kv;
        args.n_group  = 1;
        args.n_res    = (int32_t) op->ne[0];
        args.n_top    = ggml_get_op_params_i32(op, 2);
        args.n_pick   = (int32_t) score->ne[0];
        args.n_blk    = (int32_t) (blocks ? blocks->ne[0] : 1);
        args.n_extra  = (int32_t) (extra ? extra->ne[0] : 0);
        args.ne1      = (int32_t) score->ne[1];
        args.out_type = op->type == GGML_TYPE_I32 ? 0 : op->type == GGML_TYPE_F16 ? 1 : 2;
        args.nbs1     = score->nb[1];
        args.nbs2     = score->nb[2];
        args.nbs3     = score->nb[3];
        args.nbb1     = blocks ? blocks->nb[1] : 0;
        args.nbe1     = extra  ? extra->nb[1]  : 0;
        args.nbe2     = extra  ? extra->nb[2]  : 0;
        args.nbe3     = extra  ? extra->nb[3]  : 0;
        args.nb1      = op->nb[1];
        args.nb2      = op->nb[2];
        args.nb3      = op->nb[3];

        auto pipeline = ggml_metal_library_get_pipeline_top_k_rows(lib, op);

        const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(score), 1);
        ggml_metal_encoder_set_buffer  (enc, blocks ? ggml_metal_get_buffer_id(blocks) : bid_dst, 2);
        ggml_metal_encoder_set_buffer  (enc, extra  ? ggml_metal_get_buffer_id(extra)  : bid_dst, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 4);

        // the histogram of a pass (2048 bins), 32 simdgroup totals, the bin and its remainder, two counts per (chunk,
        // simdgroup)
        ggml_metal_encoder_set_threadgroup_memory_size(enc,
                GGML_PAD((2048 + 32 + 2 + 2*OP_TOP_K_ROWS_SEL_CHUNKS*32)*sizeof(uint32_t), 16), 0);

        GGML_ASSERT(args.n_pick <= 1024*OP_TOP_K_ROWS_SEL_CHUNKS);
        GGML_ASSERT(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 1024);

        ggml_metal_encoder_dispatch_threadgroups(enc, score->ne[1], score->ne[2], score->ne[3], 1024, 1, 1);

        return 1;
    }

    const int32_t n_top   = (int32_t) top_k->ne[0];

    int32_t n_sort = 1;
    while (n_sort < n_group*n_top) {
        n_sort *= 2;
    }
    GGML_ASSERT(n_sort <= OP_TOP_K_ROWS_N_SORT_MAX);

    ggml_metal_kargs_top_k_rows args = {
        /*.n_kv     =*/ n_kv,
        /*.n_group  =*/ n_group,
        /*.n_res    =*/ (int32_t) op->ne[0],
        /*.n_top    =*/ n_top,
        /*.n_pick   =*/ (int32_t) (blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv),
        /*.n_blk    =*/ (int32_t) (blocks ? blocks->ne[0] : 1),
        /*.n_extra  =*/ (int32_t) (extra ? extra->ne[0] : 0),
        /*.ne1      =*/ (int32_t) top_k->ne[1],
        /*.n_sort   =*/ n_sort,
        /*.out_type =*/ op->type == GGML_TYPE_I32 ? 0 : op->type == GGML_TYPE_F16 ? 1 : 2,
        /*.nbt1     =*/ top_k->nb[1],
        /*.nbt2     =*/ top_k->nb[2],
        /*.nbt3     =*/ top_k->nb[3],
        /*.nbs1     =*/ score  ? score->nb[1]  : 0,
        /*.nbs2     =*/ score  ? score->nb[2]  : 0,
        /*.nbs3     =*/ score  ? score->nb[3]  : 0,
        /*.nbb1     =*/ blocks ? blocks->nb[1] : 0,
        /*.nbe1     =*/ extra  ? extra->nb[1]  : 0,
        /*.nbe2     =*/ extra  ? extra->nb[2]  : 0,
        /*.nbe3     =*/ extra  ? extra->nb[3]  : 0,
        /*.nb1      =*/ op->nb[1],
        /*.nb2      =*/ op->nb[2],
        /*.nb3      =*/ op->nb[3],
    };

    auto pipeline = ggml_metal_library_get_pipeline_top_k_rows(lib, op);

    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(top_k), 1);
    ggml_metal_encoder_set_buffer  (enc, score  ? ggml_metal_get_buffer_id(score)  : bid_dst, 2);
    ggml_metal_encoder_set_buffer  (enc, blocks ? ggml_metal_get_buffer_id(blocks) : bid_dst, 3);
    ggml_metal_encoder_set_buffer  (enc, extra  ? ggml_metal_get_buffer_id(extra)  : bid_dst, 4);
    ggml_metal_encoder_set_buffer  (enc, bid_dst, 5);

    // the keys, then 33 ints of simdgroup totals (the grouped scan)
    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD((n_sort + 64)*sizeof(int32_t), 16), 0);

    const int nth = std::min<int>(1024, std::max<int>(32, n_sort));
    const int n_grp1 = (int) ((top_k->ne[1] + n_group - 1)/n_group);

    ggml_metal_encoder_dispatch_threadgroups(enc, n_grp1, top_k->ne[2], top_k->ne[3], nth, 1, 1);

    return 1;
}

int ggml_metal_op_top_k_mask(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mask   = op->src[0];
    const ggml_tensor * top_k  = op->src[1];
    const ggml_tensor * score  = op->src[2];
    const ggml_tensor * blocks = op->src[3];
    const ggml_tensor * extra  = op->src[4];

    GGML_ASSERT(op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_F32);
    GGML_ASSERT(mask->type == op->type);
    GGML_ASSERT(top_k->type == GGML_TYPE_I32);
    GGML_ASSERT(!score  || score->type  == GGML_TYPE_F32);
    GGML_ASSERT(!blocks || blocks->type == GGML_TYPE_I32);
    GGML_ASSERT(!extra  || extra->type  == GGML_TYPE_I32);

    const int32_t n_kv    = mask->ne[0];
    const int32_t n_top   = (int32_t) top_k->ne[0];
    const int32_t n_pick  = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;
    const int32_t n_blk   = blocks ? blocks->ne[0] : 0;
    const int32_t n_extra = extra  ? extra->ne[0]  : 0;

    const ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(op);

    // the vector fill stores 4 elements at a time
    const int32_t ts      = ggml_type_size(op->type);
    const int64_t n_elems = ggml_nelements(op);

    const bool has_score  = score  != NULL;
    const bool has_blocks = blocks != NULL;
    const bool has_extra  = extra  != NULL;

    const bool vec = n_elems % 4 == 0 && bid.offs % (4*ts) == 0;

    ggml_metal_kargs_top_k_mask args = {
        /*.n_kv    =*/ n_kv,
        /*.m1      =*/ (int32_t) mask->ne[1],
        /*.m2      =*/ (int32_t) mask->ne[2],
        /*.m3      =*/ (int32_t) mask->ne[3],
        /*.n_top   =*/ n_top,
        /*.n_pick  =*/ n_pick,
        /*.n_blk   =*/ n_blk,
        /*.n_extra =*/ n_extra,
        /*.n_elems =*/ n_elems,
        /*.nb1     =*/ op->nb[1],
        /*.nb2     =*/ op->nb[2],
        /*.nb3     =*/ op->nb[3],
        /*.nbm1    =*/ mask->nb[1],
        /*.nbm2    =*/ mask->nb[2],
        /*.nbm3    =*/ mask->nb[3],
        /*.nbk0    =*/ top_k->nb[0],
        /*.nbk1    =*/ top_k->nb[1],
        /*.nbk2    =*/ top_k->nb[2],
        /*.nbk3    =*/ top_k->nb[3],
        /*.nbs0    =*/ score  ? score->nb[0]  : 0,
        /*.nbs1    =*/ score  ? score->nb[1]  : 0,
        /*.nbs2    =*/ score  ? score->nb[2]  : 0,
        /*.nbs3    =*/ score  ? score->nb[3]  : 0,
        /*.nbb0    =*/ blocks ? blocks->nb[0] : 0,
        /*.nbb1    =*/ blocks ? blocks->nb[1] : 0,
        /*.nbe0    =*/ extra  ? extra->nb[0]  : 0,
        /*.nbe1    =*/ extra  ? extra->nb[1]  : 0,
        /*.nbe2    =*/ extra  ? extra->nb[2]  : 0,
        /*.nbe3    =*/ extra  ? extra->nb[3]  : 0,
    };

    // the fill covers the whole dst, the scatter overwrites the kept cells with the mask values
    {
        auto pipeline_fill = ggml_metal_library_get_pipeline_top_k_mask(lib, op, true, false, false, false, vec);

        const int64_t n_fill  = n_elems/(vec ? 4 : 1);
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_fill);

        int nth = 32; // SIMD width

        while (nth < nth_max && nth < n_fill) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_fill);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid, 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, (n_fill + nth - 1)/nth, 1, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    {
        auto pipeline = ggml_metal_library_get_pipeline_top_k_mask(lib, op, false, has_score, has_blocks, has_extra, false);

        const int32_t n_max   = n_top + n_extra;
        const int32_t nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);

        int nth = 32; // SIMD width

        while (nth < nth_max && nth < n_max) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mask),  1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(top_k), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(score  ? score  : mask), 3);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(blocks ? blocks : mask), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(extra  ? extra  : mask), 5);
        ggml_metal_encoder_set_buffer(enc, bid, 6);

        ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2], op->ne[3], nth, 1, 1);
    }

    return 1;
}

// DSV4_HC_POST op, with its post weights read from post: op->src[2], or with act the raw weights the
// GGML_METAL_FUSION_HC_POST_GATE group activates as ps*sigmoid(w) + pb
static void ggml_metal_op_dsv4_hc_post_encode(
        ggml_metal_op_t     ctx,
        const ggml_tensor * op,
        const ggml_tensor * post,
        bool                act,
        float               ps,
        float               pb) {
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * x        = op->src[0];
    const ggml_tensor * residual = op->src[1];
    const ggml_tensor * comb     = op->src[3];

    GGML_ASSERT(x->type        == GGML_TYPE_F32);
    GGML_ASSERT(residual->type == GGML_TYPE_F32);
    GGML_ASSERT(post->type     == GGML_TYPE_F32);
    GGML_ASSERT(op->type       == GGML_TYPE_F32);
    GGML_ASSERT(residual->ne[1] == 4);

    auto pipeline = ggml_metal_library_get_pipeline_dsv4_hc(ctx->lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);

    ggml_metal_kargs_dsv4_hc_post args = {
        /*.n_embd   =*/ (int32_t) x->ne[0],
        /*.n_tokens =*/ (int32_t) x->ne[1],
        /*.nb_x0    =*/ x->nb[0],
        /*.nb_x1    =*/ x->nb[1],
        /*.nb_r0    =*/ residual->nb[0],
        /*.nb_r1    =*/ residual->nb[1],
        /*.nb_r2    =*/ residual->nb[2],
        /*.nb_p0    =*/ post->nb[0],
        /*.nb_p1    =*/ post->nb[1],
        /*.nb_c0    =*/ comb ? comb->nb[0] : 0,
        /*.nb_c1    =*/ comb ? comb->nb[1] : 0,
        /*.nb_c2    =*/ comb ? comb->nb[2] : 0,
        /*.nb_d0    =*/ op->nb[0],
        /*.nb_d1    =*/ op->nb[1],
        /*.nb_d2    =*/ op->nb[2],
        /*.act      =*/ act ? 1 : 0,
        /*.ps       =*/ ps,
        /*.pb       =*/ pb,
    };

    ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),        1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(residual), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(post),     3);
    if (comb) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(comb), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   5);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   4);
    }

    const int n_tiles = (args.n_embd + 31)/32;
    const int nsg = std::min(4, n_tiles);
    ggml_metal_encoder_dispatch_threadgroups(
            enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
}

// UNARY(sigmoid) + SCALE + DSV4_HC_POST, see GGML_METAL_FUSION_HC_POST_GATE
static int ggml_metal_op_hc_post_gate(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * sig   = ctx->node(idx);
    const ggml_tensor * scale = ctx->node(idx + 1);
    const ggml_tensor * post  = ctx->node(idx + 2);

    ggml_metal_op_dsv4_hc_post_encode(ctx, post, sig->src[0], true,
            ggml_get_op_params_f32(scale, 0), ggml_get_op_params_f32(scale, 1));

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: UNARY + SCALE + DSV4_HC_POST\n", __func__);
    }

    return n_fuse;
}

// UNARY(sigmoid) + SCALE + DSV4_HC_POST + RMS_NORM + MUL, see GGML_METAL_FUSION_HC_POST_NORM: a threadgroup per
// (stream, token) writes the combine and the scaled norm of its row
// the skinny mixer path (kernel_mul_mm_skh, kernel_hc_pre_mm_skh), Splash's layout of the mixer: when the combine + norm
// is followed by the mixer's down projection, the norm also writes xn as half rows into the context buffer
// (GGML_METAL_SK_XH_OFFS), which the down projection reads straight into the matrix units; with the mixer's tail fused
// after it (GGML_METAL_FUSION_HC_MIX) the down projection's last threadgroups write the SCALE output and silu(lo) as half
// rows (GGML_METAL_SK_LO_OFFS), which the tail reads the same way, and when nothing else reads xn the norm writes only the
// half rows, which the tail gates (GGML_METAL_SK_XH_ONLY=0 keeps the f32 rows). The three kernels are encoded together,
// barriers between them. M5 Ultra, Qwen4-35B-A3B Q8_0, llama-bench steps against the separate skinny kernels: 1/4/8 tokens
// -1.5/-1.4/-1.4%, 16/32/64 -0.8/-1.2/-1.3%. GGML_METAL_SK_MIX=0 turns it off, GGML_METAL_SK_MIX_MINT sets the fewest tokens
struct ggml_metal_sk_mix {
    int  n_down  = 0;     // nodes of the down projection's group (0: no merge)
    bool tail    = false;
    bool xh_only = false; // with the tail, xn has no other reader: the norm writes only the half rows, the tail gates them
    bool big     = false; // more than 64 tokens: the half rows in xn's own buffer, see ggml_metal_op_hc_mix_big_encode
    int  big_nf  = 0;     // big: fragments of 16 tokens a simdgroup of the tail (kernel_hc_pre_mm_big)
};

static bool ggml_metal_op_mul_mat_sk_shape(const ggml_tensor * op);
static int  ggml_metal_op_mul_mat_sk_nsplit(const ggml_tensor * op);
static int  ggml_metal_sk_env(const char * name, int def);

// the uses of a graph node, -1 if it is not in the graph
static int32_t ggml_metal_op_tensor_use_count(const ggml_cgraph * gf, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&gf->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(gf->visited_hash_set.used, pos)) {
        return -1;
    }
    return gf->use_counts[pos];
}

// the readers of t that are not views, through the views a and b of t (chains of RESHAPE/VIEW down to t): the uses of t and
// of the views, less the one use each view makes of its source. -1 if a chain does not reach t
static int ggml_metal_op_sk_xn_readers(const ggml_cgraph * gf, const ggml_tensor * t, const ggml_tensor * a, const ggml_tensor * b) {
    const ggml_tensor * views[8];
    int nv = 0;
    for (const ggml_tensor * v : { a, b }) {
        while (v != t) {
            if ((v->op != GGML_OP_RESHAPE && v->op != GGML_OP_VIEW) || v->view_src != t || v->view_offs != 0 || nv == 8) {
                return -1;
            }
            bool seen = false;
            for (int i = 0; i < nv; ++i) {
                seen = seen || views[i] == v;
            }
            if (!seen) {
                views[nv++] = v;
            }
            v = v->src[0];
        }
    }
    int uses = ggml_metal_op_tensor_use_count(gf, t);
    for (int i = 0; i < nv; ++i) {
        const int u = ggml_metal_op_tensor_use_count(gf, views[i]);
        if (u < 0 || uses < 0) {
            return -1;
        }
        uses += u - 1;
    }
    return uses;
}

// the tail of the prompt-size mixer, GGML_METAL_HC_MIX_BIG_TAIL_F fragments of 16 tokens a simdgroup (1, 2 or 4). M5 Ultra,
// Qwen4-35B-A3B Q8_0, the whole mixer a call in 2048-token graphs (per-op profiler): 481/625/657 us with 1/2/4, 524 with
// the skinny tail kernel over every 64 tokens: more fragments hold more destination tiles in registers. The most fragments
// up to that whose pipeline takes the kernel's 256 threads, 0 if none does
static int ggml_metal_op_hc_mix_big_tail_nf(ggml_metal_library_t lib, ggml_type tw) {
    static const int tf = ggml_metal_sk_env("GGML_METAL_HC_MIX_BIG_TAIL_F", 1);
    for (int nf = tf >= 4 ? 4 : tf >= 2 ? 2 : 1; nf >= 1; nf /= 2) {
        auto pipeline = ggml_metal_library_get_pipeline_hc_pre_mm_big(lib, tw, nf);
        if (pipeline.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 256) {
            return nf;
        }
    }
    return 0;
}

static ggml_metal_sk_mix ggml_metal_op_sk_mix_check(ggml_metal_op_t ctx, int idx, const ggml_tensor * mul) {
    static const bool xh_only = getenv("GGML_METAL_SK_XH_ONLY") == nullptr || atoi(getenv("GGML_METAL_SK_XH_ONLY")) != 0;

    static const bool enabled = getenv("GGML_METAL_SK_MIX")      == nullptr || atoi(getenv("GGML_METAL_SK_MIX")) != 0;
    static const int  mint    = getenv("GGML_METAL_SK_MIX_MINT") ? atoi(getenv("GGML_METAL_SK_MIX_MINT")) : 1;

    ggml_metal_sk_mix res;

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    if (!ctx->use_fusion() || idx >= ctx->n_nodes()) {
        return res;
    }

    const ggml_tensor * down = ctx->node(idx);
    if (down->op != GGML_OP_MUL_MAT || (down->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
        return res;
    }

    const ggml_tensor * src1 = down->src[1];

    const int64_t K = mul->ne[0]*mul->ne[1];
    const int64_t T = mul->ne[2];

    const bool of_mul = src1 == mul ||
        ((src1->op == GGML_OP_RESHAPE || src1->op == GGML_OP_VIEW) && src1->view_src == mul && src1->view_offs == 0);

    if (!of_mul || mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || mul->ne[3] != 1 || src1->ne[0] != K ||
        src1->ne[1] != T || src1->ne[2] != 1 || K % 32 != 0) {
        return res;
    }

    const bool big = T > GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA;

    if (big) {
        // the fusion check's predicate (the prompt-size path, from GGML_METAL_HC_MIX_BIG_MINT tokens on devices with
        // has_tensor_mmid), so the pattern never matches where this path cannot take it
        if (T < ggml_metal_fusion_hc_mix_big_min_tokens() || !props->has_tensor_mmid) {
            return res;
        }
    } else {
        if (!enabled || !props->has_tensor_mmid || ctx->gdn_cnt.metal == nullptr || K > GGML_METAL_SK_XH_LD_MAX ||
            T < mint || T > GGML_METAL_SK_XH_ROWS || !ggml_metal_op_mul_mat_sk_shape(down)) {
            return res;
        }
        res.n_down = 1;
    }

    int n = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
    if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_MIX && n == 5) {
        const ggml_tensor * sc  = ctx->node(idx + 1);
        const ggml_tensor * mm  = ctx->node(idx + 3);
        const ggml_tensor * pre = ctx->node(idx + 4);
        const ggml_tensor * x   = pre->src[0];
        const ggml_tensor * w   = mm->src[0];

        if (sc->op == GGML_OP_SCALE && sc->ne[0] == down->ne[0] && sc->ne[1] == T && sc->nb[0] == sizeof(float) &&
            pre->op == GGML_OP_DSV4_HC_PRE && x->ne[1] == 4 && pre->ne[0] % 8 == 0 && pre->ne[0]*4 == w->ne[1] &&
            w->ne[0] == 256 && down->ne[0] >= 256 && (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_Q8_0) && big) {
            // the K slices of the down projection go after its dst (sized for the most slices), the half silu rows in dst
            const int nsplit = std::max(1, ggml_metal_op_mul_mat_splitk(down, true));
            // the tail's 256 threads: GGML_METAL_HC_MIX_BIG_TAIL_F fragments (1, 2 or 4) hold more accumulators, fewer
            // where the pipeline's register limit is below 256 threads; none fits: the unfused path
            const int nf = ggml_metal_op_hc_mix_big_tail_nf(ctx->lib, w->type);
            if (nf > 0 && (mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && down->src[0]->ne[2] == 1 && down->src[0]->ne[3] == 1 &&
                ggml_metal_op_sk_xn_readers(ctx->graph(), mul, src1, pre->src[0]) == 2 &&
                ggml_metal_op_mul_mat_extra_splitk(down, true) >= (size_t) nsplit*ggml_nbytes(down)) {
                res.big     = true;
                res.big_nf  = nf;
                res.tail    = true;
                res.xh_only = true;
                res.n_down  = n;
                ctx->count_fusions(fusion);
            }
        } else if (sc->op == GGML_OP_SCALE && sc->ne[0] == down->ne[0] && sc->ne[1] == T && sc->nb[0] == sizeof(float) &&
            pre->op == GGML_OP_DSV4_HC_PRE && x->ne[1] == 4 && pre->ne[0] % 8 == 0 && pre->ne[0]*4 == w->ne[1] &&
            w->ne[0] == 256 && down->ne[0] >= 256 && (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_Q8_0) && !big) {
            res.tail   = true;
            res.n_down = n;
            ctx->count_fusions(fusion);

            // xn's readers through its views (qwen4exp reshapes it to 2D for the down projection, and that again to 3D for
            // the tail): the down projection and the tail alone, both of which read the half rows
            res.xh_only = xh_only && (mul->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
                ggml_metal_op_sk_xn_readers(ctx->graph(), mul, src1, pre->src[0]) == 2;
        }
    }

    return res;
}

// the down projection of the skinny mixer path at node idx, reading xn as half rows (xh); with the tail, the mixer
// epilogue writes the SCALE output (node idx + 1) and the half silu rows
static void ggml_metal_op_mul_mat_skh_encode(ggml_metal_op_t ctx, int idx, ggml_metal_buffer_id bid_xh, bool tail) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * op   = ctx->node(idx);
    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * sc   = tail ? ctx->node(idx + 1) : nullptr;

    const int ne01  = (int) src0->ne[1];
    const int ne11  = (int) op->src[1]->ne[1];
    const int ns    = ggml_metal_op_mul_mat_sk_nsplit(op);
    const int nf    = (ne11 + 15)/16;
    const int tiles = (ne01 + 31)/32;

    // the tokens over threadgroups of at most GGML_METAL_SK_MIX_TG_F fragments of 16 (default 2; 4 keeps them in one): a
    // threadgroup of more runs every fragment's matmuls and epilogue in turn, and its K slices' last threadgroup adds them
    // up in two rounds past 32 tokens; the weights are read again from the cache. M5 Ultra, Qwen4-35B-A3B Q8_0, the merged
    // mixer (norm + down + tail) a call at 40/48/64 tokens: 35.6/36.4/39.9 us -> 31.9/32.7/34.4 with these groups, 30.9/
    // 31.5/33.3 with the tail's too (groups of 1 fragment: 30.1/31.0/35.2)
    // the groups' fragments must end within the GGML_METAL_SK_XH_ROWS rows of xh (with 4 fragments: groups of 1, 2 or 4)
    static const int tg_f = ggml_metal_sk_env("GGML_METAL_SK_MIX_TG_F", 2);
    int nfk = nf; // fragments a threadgroup
    int ntg = 1;  // token groups (grid z), each with its own counts
    if (tg_f >= 1 && tg_f < nf && ((nf + tg_f - 1)/tg_f)*tg_f*16 <= GGML_METAL_SK_XH_ROWS &&
        tiles*((nf + tg_f - 1)/tg_f) <= GGML_METAL_SK_CNT_PER_SLOT) {
        nfk = tg_f;
        ntg = (nf + tg_f - 1)/tg_f;
    }

    // simdgroups split fragments x K parts (see mul_mm_skh_fs) from GGML_METAL_SK_FS_MINF fragments (default 4, 0 never):
    // 64-token steps -0.7%, 48 tokens +0.4% (M5 Ultra, Qwen4-35B-A3B Q8_0, llama-bench); one token group only
    static const int fs_minf = getenv("GGML_METAL_SK_FS_MINF") ? atoi(getenv("GGML_METAL_SK_FS_MINF")) : 4;
    const bool fs = fs_minf > 0 && nfk >= fs_minf && ntg == 1;

    char base[128];
    char name[160];
    snprintf(base, sizeof(base), "kernel_mul_mm_skh_%s_f%d", ggml_type_name(src0->type), nfk);
    snprintf(name, sizeof(name), "%s_ns%d_epi%d_fs%d", base, ns, tail ? 1 : 0, fs ? 1 : 0);

    ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
    if (!pipeline.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, (int16_t) ns,        FC_MUL_MM_SK + 0);
        ggml_metal_cv_set_int16(cv, (int16_t) (tail ? 1 : 0), FC_MUL_MM_SK + 6);
        ggml_metal_cv_set_bool (cv, fs,                  FC_MUL_MM_SK + 8);
        pipeline = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }
    GGML_ASSERT(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 256);

    float s_scale = 1.0f;
    float s_bias  = 0.0f;
    if (tail) {
        memcpy(&s_scale, ((const int32_t *) sc->op_params) + 0, sizeof(float));
        memcpy(&s_bias,  ((const int32_t *) sc->op_params) + 1, sizeof(float));
    }

    ggml_metal_kargs_mul_mm_sk args = {
        /*.ne00    =*/ (int32_t) src0->ne[0],
        /*.ne01    =*/ ne01,
        /*.nb01    =*/ src0->nb[1],
        /*.ne11    =*/ ne11,
        /*.nb11    =*/ 0,
        /*.nb1     =*/ tail ? sc->nb[1] : op->nb[1],
        /*.cnt     =*/ GGML_METAL_SK_CNT_BASE + ggml_metal_op_cnt_slot(ctx, idx, false)*GGML_METAL_SK_CNT_PER_SLOT,
        /*.s_scale =*/ s_scale,
        /*.s_bias  =*/ s_bias,
        /*.n_lo    =*/ 256,
        /*.ld_lo   =*/ 256,
        /*.r32_t0  =*/ 0,
        /*.r32_sh  =*/ 0,
    };
    // the epilogue writes the silu of the first n_lo rows only (the tail's w->ne[0], checked by ggml_metal_op_sk_mix_check),
    // ld_lo apart, whatever down->ne[0] is
    static_assert(256 <= GGML_METAL_SK_LO_LD_MAX, "the silu rows of the tail fit their region");

    ggml_metal_buffer_id bid_part = ggml_metal_get_buffer_id(op);
    bid_part.offs += GGML_PAD(ggml_nbytes(op), 256);

    ggml_metal_buffer_id bid_lo = ctx->gdn_cnt;
    bid_lo.offs += GGML_METAL_SK_LO_OFFS;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src0), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_xh, 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(tail ? sc : op), 3);
    ggml_metal_encoder_set_buffer  (enc, ns > 1 ? bid_part : ggml_metal_get_buffer_id(op), 4);
    ggml_metal_encoder_set_buffer  (enc, ctx->gdn_cnt, 5);
    ggml_metal_encoder_set_buffer  (enc, bid_lo, 6);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) 8*16*32*sizeof(float) + 16, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, tiles, ns, ntg, 32, 8, 1);
}

// the tail of the skinny mixer path at the SCALE node idx (HC_MIX: idx + 2 the up projection, idx + 3 DSV4_HC_PRE)
static void ggml_metal_op_hc_pre_mm_skh_encode(ggml_metal_op_t ctx, int idx, const ggml_metal_buffer_id * bid_xh) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * sc  = ctx->node(idx);
    const ggml_tensor * mm  = ctx->node(idx + 2);
    const ggml_tensor * pre = ctx->node(idx + 3);
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * x   = pre->src[0];

    const int nt = (int) sc->ne[1];

    // the tokens over threadgroups of at most GGML_METAL_SK_MIX_TAIL_F fragments of 16 (default 2; 4 keeps them in one):
    // 3-4 fragments make every simdgroup run twice the K groups, each group's weights decoded once a fragment. M5 Ultra,
    // Qwen4-35B-A3B Q8_0, the merged mixer a call at 40/48/64 tokens with the down's groups: 31.9/32.7/34.4 -> 30.9/31.5/33.3 us
    // the groups' fragments must end within the GGML_METAL_SK_XH_ROWS rows of xh and lo, as for the down projection
    static const int tail_f = ggml_metal_sk_env("GGML_METAL_SK_MIX_TAIL_F", 2);
    const int nf  = (nt + 15)/16;
    const int nfk = tail_f >= 1 && tail_f < nf && ((nf + tail_f - 1)/tail_f)*tail_f*16 <= GGML_METAL_SK_XH_ROWS ? tail_f : nf; // fragments a threadgroup
    const int ntg = (nf + nfk - 1)/nfk;                                                                                      // token groups (grid y)

    ggml_metal_kargs_hc_pre_mm args = {
        /*.n_embd  =*/ (int32_t) pre->ne[0],
        /*.hc      =*/ (int32_t) x->ne[1],
        /*.n_li    =*/ (int32_t) sc->ne[0],
        /*.s_scale =*/ 1.0f,
        /*.s_bias  =*/ 0.0f,
        /*.p_scale =*/ ggml_get_op_params_f32(pre, 0),
        /*.nb_r1   =*/ 0,
        /*.nb_s1   =*/ sc->nb[1],
        /*.nb_w1   =*/ w->nb[1],
        /*.nb_x1   =*/ x->nb[1],
        /*.nb_x2   =*/ x->nb[2],
        /*.nb_d1   =*/ pre->nb[1],
        /*.nt      =*/ nt,
        /*.nsplit  =*/ 1,
        /*.nb_rs   =*/ 0,
    };

    char base[128];
    char name[160];
    snprintf(base, sizeof(base), "kernel_hc_pre_mm_skh_%s_f%d", ggml_type_name(w->type), nfk);
    snprintf(name, sizeof(name), "%s_xh%d", base, bid_xh ? 1 : 0);

    ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
    if (!pipeline.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_bool(cv, bid_xh != nullptr, FC_MUL_MM_SK + 7);
        pipeline = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }
    GGML_ASSERT(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 256);

    ggml_metal_buffer_id bid_lo = ctx->gdn_cnt;
    bid_lo.offs += GGML_METAL_SK_LO_OFFS;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_lo, 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),   2);
    ggml_metal_encoder_set_buffer  (enc, bid_xh ? *bid_xh : ggml_metal_get_buffer_id(x), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pre), 4);

    // the parts of the 8 simdgroups (fragments x K parts), 16 tokens x 32 rows each
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*16*32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, pre->ne[0]/8, ntg, 1, 32, 8, 1);
}

// the prompt-size mixer (more than 64 tokens) at node idx (the down projection), after the combine + norm wrote xn as half
// rows (bid_xh, xn's own buffer: nothing else reads the f32 xn):
// - the down projection on the matrix units with the half rows as its activations (bf16 weights staged as half) into K
//   slices after its dst
// - kernel_hc_mix_lo: the slices summed in order through the SCALE (its output kept) and silu into half rows in the
//   down projection's dst, which GGML_METAL_FUSION_HC_MIX keeps allocated until the tail
// - kernel_hc_pre_mm_big: the up projection gates xn's half rows and averages the streams
// so neither the [hc*n_embd, T] gate nor a f32 xn is written or read
static void ggml_metal_op_hc_mix_big_encode(ggml_metal_op_t ctx, int idx, ggml_metal_buffer_id bid_xh, int nf) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * down = ctx->node(idx);
    const ggml_tensor * sc   = ctx->node(idx + 1);
    const ggml_tensor * w    = down->src[0];

    const int64_t K = w->ne[0];
    const int64_t T = down->ne[1];

    const int nsplit = std::max(1, ggml_metal_op_mul_mat_splitk(down, true));

    ggml_metal_buffer_id bid_part = ggml_metal_get_buffer_id(down);
    bid_part.offs += GGML_PAD(ggml_nbytes(down), 256);

    {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mm_t1(lib, down, nsplit, GGML_TYPE_F16);

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ (int32_t) K,
            /*.ne02 =*/ (int32_t) w->ne[2],
            /*.nb01 =*/ w->nb[1],
            /*.nb02 =*/ w->nb[2],
            /*.nb03 =*/ w->nb[3],
            /*.ne12 =*/ 1,
            /*.nb10 =*/ sizeof(ggml_fp16_t),
            /*.nb11 =*/ (uint64_t) K*sizeof(ggml_fp16_t),
            /*.nb12 =*/ (uint64_t) K*T*sizeof(ggml_fp16_t),
            /*.nb13 =*/ (uint64_t) K*T*sizeof(ggml_fp16_t),
            /*.ne0  =*/ (int32_t) down->ne[0],
            /*.ne1  =*/ (int32_t) T,
            /*.r2   =*/ 1,
            /*.r3   =*/ 1,
            /*.nsplit =*/ (int16_t) nsplit,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_xh,   2);
        ggml_metal_encoder_set_buffer  (enc, bid_part, 3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((T + pipeline.nr1 - 1)/pipeline.nr1),
                (int) ((down->ne[0] + pipeline.nr0 - 1)/pipeline.nr0), nsplit, 32, pipeline.nsg, 1);
    }

    ggml_metal_encoder_memory_barrier(enc);

    {
        ggml_metal_kargs_hc_pre_mm args = {
            /*.n_embd  =*/ 0,
            /*.hc      =*/ 0,
            /*.n_li    =*/ (int32_t) down->ne[0],
            /*.s_scale =*/ ggml_get_op_params_f32(sc, 0),
            /*.s_bias  =*/ ggml_get_op_params_f32(sc, 1),
            /*.p_scale =*/ 0.0f,
            /*.nb_r1   =*/ down->nb[1],
            /*.nb_s1   =*/ sc->nb[1],
            /*.nb_w1   =*/ 0,
            /*.nb_x1   =*/ 0,
            /*.nb_x2   =*/ 0,
            /*.nb_d1   =*/ 0,
            /*.nt      =*/ (int32_t) T,
            /*.nsplit  =*/ nsplit,
            /*.nb_rs   =*/ ggml_nbytes(down),
        };

        auto pipeline = ggml_metal_library_get_pipeline_hc_mix_lo(lib);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_part, 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sc),   2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(down), 3);

        ggml_metal_encoder_dispatch_threadgroups(enc, (int) T, 1, 1, 128, 1, 1);
    }

    ggml_metal_encoder_memory_barrier(enc);

    const ggml_metal_buffer_id bid_lo = ggml_metal_get_buffer_id(down);

    // the tail, nf fragments of 16 tokens a simdgroup (ggml_metal_op_hc_mix_big_tail_nf)
    const ggml_tensor * mm  = ctx->node(idx + 3);
    const ggml_tensor * pre = ctx->node(idx + 4);
    const ggml_tensor * wu  = mm->src[0];
    const ggml_tensor * x   = pre->src[0];

    ggml_metal_kargs_hc_pre_mm args = {
        /*.n_embd  =*/ (int32_t) pre->ne[0],
        /*.hc      =*/ (int32_t) x->ne[1],
        /*.n_li    =*/ (int32_t) sc->ne[0],
        /*.s_scale =*/ 1.0f,
        /*.s_bias  =*/ 0.0f,
        /*.p_scale =*/ ggml_get_op_params_f32(pre, 0),
        /*.nb_r1   =*/ 0,
        /*.nb_s1   =*/ sc->nb[1],
        /*.nb_w1   =*/ wu->nb[1],
        /*.nb_x1   =*/ x->nb[1],
        /*.nb_x2   =*/ x->nb[2],
        /*.nb_d1   =*/ pre->nb[1],
        /*.nt      =*/ (int32_t) T,
        /*.nsplit  =*/ 1,
        /*.nb_rs   =*/ 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_hc_pre_mm_big(lib, wu->type, nf);
    GGML_ASSERT(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 256);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_lo, 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(wu),  2);
    ggml_metal_encoder_set_buffer  (enc, bid_xh, 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(pre), 4);

    // the up projection's 32 rows of the threadgroup's 8 columns as half, rows of 256 + 8 (kernel_hc_pre_mm_big)
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*(256 + 8)*sizeof(ggml_fp16_t), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (int) (pre->ne[0]/8), (int) ((T + 8*16*nf - 1)/(8*16*nf)), 1, 32, 8, 1);
}

static int ggml_metal_op_hc_post_norm(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * sig   = ctx->node(idx);
    const ggml_tensor * scale = ctx->node(idx + 1);
    const ggml_tensor * op    = ctx->node(idx + 2);
    const ggml_tensor * norm  = ctx->node(idx + 3);
    const ggml_tensor * mul   = ctx->node(idx + 4);
    const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];

    const ggml_tensor * x        = op->src[0];
    const ggml_tensor * residual = op->src[1];
    const ggml_tensor * post     = sig->src[0];

    const ggml_metal_sk_mix mix = ggml_metal_op_sk_mix_check(ctx, idx + n_fuse, mul);

    auto pipeline = ggml_metal_library_get_pipeline_hc_post_norm(ctx->lib, mix.n_down > 0, mix.xh_only);

    ggml_metal_kargs_dsv4_hc_post args = {
        /*.n_embd   =*/ (int32_t) x->ne[0],
        /*.n_tokens =*/ (int32_t) x->ne[1],
        /*.nb_x0    =*/ x->nb[0],
        /*.nb_x1    =*/ x->nb[1],
        /*.nb_r0    =*/ residual->nb[0],
        /*.nb_r1    =*/ residual->nb[1],
        /*.nb_r2    =*/ residual->nb[2],
        /*.nb_p0    =*/ post->nb[0],
        /*.nb_p1    =*/ post->nb[1],
        /*.nb_c0    =*/ 0,
        /*.nb_c1    =*/ 0,
        /*.nb_c2    =*/ 0,
        /*.nb_d0    =*/ op->nb[0],
        /*.nb_d1    =*/ op->nb[1],
        /*.nb_d2    =*/ op->nb[2],
        /*.act      =*/ 1,
        /*.ps       =*/ ggml_get_op_params_f32(scale, 0),
        /*.pb       =*/ ggml_get_op_params_f32(scale, 1),
    };

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    ggml_metal_kargs_hc_post_norm nargs = {
        /*.eps   =*/ eps,
        /*.nb_w1 =*/ gamma->nb[1],
        /*.nb_n0 =*/ mul->nb[0],
        /*.nb_n1 =*/ mul->nb[1],
        /*.nb_n2 =*/ mul->nb[2],
        /*.xh_ld =*/ (int32_t) (mul->ne[0]*mul->ne[1]),
    };

    ggml_metal_buffer_id bid_xh = ctx->gdn_cnt;
    bid_xh.offs += GGML_METAL_SK_XH_OFFS;
    if (mix.big) {
        bid_xh = ggml_metal_get_buffer_id(mul);
    }

    // 4 values of a row a thread, up to 8 for rows over 4096: more threads keep more loads in flight (M5 Ultra,
    // Qwen4-35B-A3B, n_embd 2048: 1/8/32-token steps 9.20/15.46/29.00 -> 9.05/9.72 (noisy)/15.42/28.88 ms with 4 values,
    // 9.14/15.49/28.98 with 8). no more threads than the pipeline takes: the kernel keeps up to 8 values a thread, and the
    // fusion takes rows up to 8*1024 wide (GGML_METAL_HC_POST_NORM_MAX)
    const int nv     = x->ne[0] > 4096 ? 8 : 4;
    const int nth_mx = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) & ~31;
    const int nth    = std::min(nth_mx, std::max(32, 32*(int) ((x->ne[0] + nv*32 - 1)/(nv*32))));
    GGML_ASSERT(8*nth >= x->ne[0] && "HC_POST_NORM: the row is wider than 8 values a thread of the pipeline");

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args,  sizeof(args),  0);
    ggml_metal_encoder_set_bytes   (enc, &nargs, sizeof(nargs), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),        2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(residual), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(post),     4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),       5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gamma),    6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),      7);
    ggml_metal_encoder_set_buffer  (enc, mix.n_down > 0 ? bid_xh : ggml_metal_get_buffer_id(mul), 8);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, residual->ne[1], x->ne[1], 1, nth, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: UNARY + SCALE + DSV4_HC_POST + RMS_NORM + MUL\n", __func__);
    }

    if (mix.n_down == 0) {
        return n_fuse;
    }

    ggml_metal_encoder_memory_barrier(enc);

    if (mix.big) {
        ggml_metal_op_hc_mix_big_encode(ctx, idx + n_fuse, bid_xh, mix.big_nf);

        if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
            GGML_LOG_DEBUG("%s: fuse: + prompt-size mixer\n", __func__);
        }

        return n_fuse + mix.n_down;
    }

    // the skinny mixer path: the down projection (and the tail) after the norm, see ggml_metal_op_sk_mix_check
    ggml_metal_op_mul_mat_skh_encode(ctx, idx + n_fuse, bid_xh, mix.tail);

    if (mix.tail) {
        ggml_metal_encoder_memory_barrier(enc);
        ggml_metal_op_hc_pre_mm_skh_encode(ctx, idx + n_fuse + 1, mix.xh_only ? &bid_xh : nullptr);
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: + skinny mixer down%s\n", __func__, mix.tail ? " + tail" : "");
    }

    return n_fuse + mix.n_down;
}

int ggml_metal_op_dsv4_hc(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (op->op == GGML_OP_DSV4_HC_POST) {
        ggml_metal_op_dsv4_hc_post_encode(ctx, op, op->src[2], false, 1.0f, 0.0f);
        return 1;
    }

    ggml_metal_encoder_t enc = ctx->enc;
    auto pipeline = ggml_metal_library_get_pipeline_dsv4_hc(ctx->lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);

    switch (op->op) {
        case GGML_OP_DSV4_HC_COMB:
            {
                const ggml_tensor * mixes = op->src[0];
                const ggml_tensor * scale = op->src[1];
                const ggml_tensor * base  = op->src[2];

                GGML_ASSERT(mixes->type == GGML_TYPE_F32);
                GGML_ASSERT(scale->type == GGML_TYPE_F32);
                GGML_ASSERT(base->type  == GGML_TYPE_F32);
                GGML_ASSERT(op->type    == GGML_TYPE_F32);
                GGML_ASSERT(mixes->ne[0] == 24);
                GGML_ASSERT(op->ne[0] == 4 && op->ne[1] == 4);

                ggml_metal_kargs_dsv4_hc_comb args = {
                    /*.n_tokens =*/ (int32_t) mixes->ne[1],
                    /*.n_iter   =*/ ggml_get_op_params_i32(op, 1),
                    /*.nb_m0    =*/ mixes->nb[0],
                    /*.nb_m1    =*/ mixes->nb[1],
                    /*.nb_s0    =*/ scale->nb[0],
                    /*.nb_b0    =*/ base->nb[0],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.nb_d2    =*/ op->nb[2],
                    /*.eps      =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mixes), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(base),  3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),    4);

                // One SIMDgroup owns one 4x4 Sinkhorn matrix. Packing up to four
                // independent tokens per threadgroup keeps both decode and prompt
                // dispatches compact without any threadgroup-memory synchronization.
                const int nsg = std::min(4, args.n_tokens);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (args.n_tokens + nsg - 1)/nsg, 1, 1, 32, nsg, 1);
            } break;
        case GGML_OP_DSV4_HC_PRE:
            {
                const ggml_tensor * x       = op->src[0];
                const ggml_tensor * weights = op->src[1];

                GGML_ASSERT(x->type       == GGML_TYPE_F32);
                GGML_ASSERT(weights->type == GGML_TYPE_F32);
                GGML_ASSERT(op->type      == GGML_TYPE_F32);

                ggml_metal_kargs_dsv4_hc_pre args = {
                    /*.n_embd   =*/ (int32_t) x->ne[0],
                    /*.n_tokens =*/ (int32_t) x->ne[2],
                    /*.nb_x0    =*/ x->nb[0],
                    /*.nb_x1    =*/ x->nb[1],
                    /*.nb_x2    =*/ x->nb[2],
                    /*.nb_w0    =*/ weights->nb[0],
                    /*.nb_w1    =*/ weights->nb[1],
                    /*.nb_w2    =*/ weights->nb[2],
                    /*.nb_d0    =*/ op->nb[0],
                    /*.nb_d1    =*/ op->nb[1],
                    /*.scale    =*/ ggml_get_op_params_f32(op, 0),
                };

                ggml_metal_encoder_set_bytes (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x),       1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(weights), 2);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),      3);

                const int n_tiles = (args.n_embd + 31)/32;
                const int nsg = std::min(4, n_tiles);
                ggml_metal_encoder_dispatch_threadgroups(
                        enc, (n_tiles + nsg - 1)/nsg, args.n_tokens, 1, 32, nsg, 1);
            } break;
        default:
            GGML_ABORT("fatal error");
    }

    return 1;
}

static constexpr int64_t GGML_METAL_SOFT_MAX_GRID_THREADS = 8192;

int ggml_metal_op_soft_max(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {
            return ggml_metal_op_topk_moe(ctx, idx);
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale;
    float max_bias;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    // softmax

    ggml_metal_kargs_soft_max args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne11        =*/ ne11,
        /*.ne12        =*/ ne12,
        /*.ne13        =*/ ne13,
        /*.nb11        =*/ nb11,
        /*.nb12        =*/ nb12,
        /*.nb13        =*/ nb13,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.scale       =*/ scale,
        /*.max_bias    =*/ max_bias,
        /*.m0          =*/ m0,
        /*.m1          =*/ m1,
        /*.n_head_log2 =*/ n_head_log2,
    };

    auto pipeline = ggml_metal_library_get_pipeline_soft_max(lib, op);

    int nth = 32; // SIMD width
    const int nth_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);

    if (ne00%4 == 0) {
        while (nth < ne00/4 && int64_t(nth)*ne01*ne02*ne03 < GGML_METAL_SOFT_MAX_GRID_THREADS && nth <= nth_max/2) {
            nth *= 2;
        }
    } else {
        while (nth < ne00 && int64_t(nth)*ne01*ne02*ne03 < GGML_METAL_SOFT_MAX_GRID_THREADS && nth <= nth_max/2) {
            nth *= 2;
        }
    }

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    if (op->src[1]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 2);
    }
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ssm_conv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    int n_fuse = 1;
    bool use_silu = false;

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SSM_CONV_SILU) {
            n_fuse = n;
            use_silu = true;

            ctx->count_fusions(fusion);
        }
    }

    ggml_metal_kargs_ssm_conv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.ne11 =*/ ne11,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
    };

    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(n_fuse > 1 ? ctx->node(idx + n_fuse - 1) : op);

    // Use batched kernel for prefill to reduce threadgroup dispatch overhead. it runs a threadgroup of the tokens per
    // channel, which for a few tokens is a few threads: on an M5 Ultra (Qwen4-35B-A3B, 8192 channels) an MTP verify of 4
    // sequences of 4 tokens took 58.5 us, 5.4 on the per-channel kernel; one sequence of 16 tokens 10.1 -> 5.7 us, 64
    // tokens 14.3 -> 15.5, 512 tokens 66 -> 115
    const bool use_batched = (ne1 > 16);

    if (op->src[2]) {
        // tree windows (ggml_ssm_conv_tree), a tree per sequence
        GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[2]) && op->src[2]->ne[2] == ne02);

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv(lib, op, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 4);

        const int nth = 32;
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nth - 1) / nth, ne1, ne02, nth, 1, 1);
    } else if (use_batched) {
        // Determine the smallest power of 2 that's >= ne1, but <= 256
        int BATCH_SIZE;
        if      (ne1 > 128) BATCH_SIZE = 256;
        else if (ne1 > 64 ) BATCH_SIZE = 128;
        else if (ne1 > 32 ) BATCH_SIZE = 64;
        else if (ne1 > 16 ) BATCH_SIZE = 32;
        else if (ne1 > 8  ) BATCH_SIZE = 16;
        else if (ne1 > 4  ) BATCH_SIZE = 8;
        else                BATCH_SIZE = 2;

        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_batched(lib, op, BATCH_SIZE, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);

        // Dispatch: ne01 rows, ceil(ne1/BATCH_SIZE) token batches, ne02 sequences
        // Each threadgroup has BATCH_SIZE threads, each handling one token
        const int n_token_batches = (ne1 + BATCH_SIZE - 1) / BATCH_SIZE;
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, n_token_batches, ne02, BATCH_SIZE, 1, 1);
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_ssm_conv(lib, op, (int32_t) ne10, use_silu);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst, 3);

        const int nth = 32;
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nth - 1) / nth, ne1, ne02, nth, 1, 1);
    }

    if (n_fuse > 1 && ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: SSM_CONV + UNARY\n", __func__);
    }

    return n_fuse;
}

int ggml_metal_op_ssm_scan(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;
    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne4, op->src[4], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb4, op->src[4], nb);
    GGML_TENSOR_LOCALS( int32_t, ne5, op->src[5], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb5, op->src[5], nb);
    GGML_TENSOR_LOCALS( int32_t, ne6, op->src[6], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb6, op->src[6], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const ggml_tensor * src3 = op->src[3];
    const ggml_tensor * src4 = op->src[4];
    const ggml_tensor * src5 = op->src[5];
    const ggml_tensor * src6 = op->src[6];

    GGML_ASSERT(src3);
    GGML_ASSERT(src4);
    GGML_ASSERT(src5);
    GGML_ASSERT(src6);

    const int64_t d_state      = ne00;
    const int64_t d_inner      = ne01;
    const int64_t n_head       = ne02;
    const int64_t n_group      = ne41;
    const int64_t n_seq_tokens = ne12;
    const int64_t n_seqs       = ne13;
    const int64_t K            = ggml_get_op_params_i32(op, 0);

    GGML_ASSERT(K >= 1);
    GGML_ASSERT(ggml_nelements(op->src[1]) + K*d_state*d_inner*n_head*n_seqs == ggml_nelements(op));

    ggml_metal_kargs_ssm_scan args = {
        /*.d_state      =*/ d_state,
        /*.d_inner      =*/ d_inner,
        /*.n_head       =*/ n_head,
        /*.n_group      =*/ n_group,
        /*.n_seq_tokens =*/ n_seq_tokens,
        /*.n_seq_tokens_total =*/ n_seq_tokens,
        /*.token_offset =*/ 0,
        /*.n_seqs       =*/ n_seqs,
        /*.K            =*/ K,
        /*.s_off        =*/ ggml_nelements(op->src[1]) * sizeof(float),
        /*.nb00         =*/ nb00,
        /*.nb01         =*/ nb01,
        /*.nb02         =*/ nb02,
        /*.nb03         =*/ nb03,
        /*.nb10         =*/ nb10,
        /*.nb11         =*/ nb11,
        /*.nb12         =*/ nb12,
        /*.ns12         =*/ nb12/nb10,
        /*.nb13         =*/ nb13,
        /*.nb20         =*/ nb20,
        /*.nb21         =*/ nb21,
        /*.ns21         =*/ nb21/nb20,
        /*.nb22         =*/ nb22,
        /*.ne30         =*/ ne30,
        /*.nb31         =*/ nb31,
        /*.nb41         =*/ nb41,
        /*.nb42         =*/ nb42,
        /*.ns42         =*/ nb42/nb40,
        /*.nb43         =*/ nb43,
        /*.nb51         =*/ nb51,
        /*.nb52         =*/ nb52,
        /*.ns52         =*/ nb52/nb50,
        /*.nb53         =*/ nb53,
        /*.nb0          =*/ nb0,
    };

    constexpr int64_t CHUNK = OP_SSM_SCAN_SSD_CS;

    const int64_t snap_reserve = K > 1 ? K : 0; // tokens reserved for sequential kernel rollback snapshots
    const int64_t mma_tokens = ((n_seq_tokens - snap_reserve) / CHUNK) * CHUNK; // largest multiple of CHUNK that leaves snap_reserve for the tail
    const bool use_mma =
        mma_tokens > 0 &&
        ne30 == 1 && // checks that A tensor is set to scalar decay per head (A shape {1, n_head})
        props_dev->has_simdgroup_mm && // hardware check for M1 or newer
        d_state % 8 == 0 && // d_state must be multiple of 8 to align with simdgroup_float 8x8 tiles
        d_inner == OP_SSM_SCAN_SSD_HD; // mma kernel is specialized for the Mamba-2 head dim; this checks it

    const auto dispatch = [&](ggml_metal_pipeline_with_params pipeline, int64_t nth, int64_t n_tg_x) {
        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(pipeline.smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), 6);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), 7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         8);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, n_tg_x, n_head, n_seqs, nth, 1, 1);
    };

    if (!use_mma) {
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, false), d_state, d_inner);
        return 1;
    }

    args.n_seq_tokens = mma_tokens;
    dispatch(
        ggml_metal_library_get_pipeline_ssm_scan_ssd_mma(lib, op),
        OP_SSM_SCAN_SSD_NSG*32,
        1);

    if (mma_tokens < n_seq_tokens) {
        ggml_metal_op_concurrency_reset(ctx);

        args.n_seq_tokens = n_seq_tokens - mma_tokens;
        args.token_offset = mma_tokens;
        dispatch(ggml_metal_library_get_pipeline_ssm_scan(lib, op, true), d_state, d_inner);
    }

    return 1;
}

int ggml_metal_op_rwkv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t B = op->op == GGML_OP_RWKV_WKV6 ? op->src[5]->ne[1] : op->src[6]->ne[1];
    const int64_t T = op->src[0]->ne[2];
    const int64_t C = op->ne[0];
    const int64_t H = op->src[0]->ne[1];

    auto pipeline = ggml_metal_library_get_pipeline_rwkv(lib, op);

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++);
    if (op->op == GGML_OP_RWKV_WKV7) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), ida++);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &B, sizeof(B), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &T, sizeof(T), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &C, sizeof(C), ida++);
    ggml_metal_encoder_set_bytes   (enc, (void *) &H, sizeof(H), ida++);

    ggml_metal_encoder_dispatch_threadgroups(enc, B * H, 1, 1, C/H, 1, 1);

    return 1;
}

// encode the GATED_DELTA_NET at idx. with cpy, the new state goes straight into the cache view of that cpy; with gates
// ({alpha, dt, a, beta}, see GGML_METAL_FUSION_GDN_GATES) the kernel activates the raw gates itself
static void ggml_metal_op_gated_delta_net_encode(
        ggml_metal_op_t             ctx,
        int                         idx,
        const ggml_tensor *         cpy,
        const ggml_tensor * const * gates);

int ggml_metal_op_gated_delta_net(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    const bool use_fusion = ctx->use_fusion();
    const int  debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    const ggml_tensor * cpy = nullptr;
    int n_fuse = 1;

    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_CACHE) {
            cpy = ctx->node(idx + 1);
            n_fuse = 2;

            ctx->count_fusions(fusion);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: GATED_DELTA_NET + CPY\n", __func__);
            }
        }
    }

    GGML_UNUSED(op);

    ggml_metal_op_gated_delta_net_encode(ctx, idx, cpy, nullptr);

    return n_fuse;
}

// ADD + UNARY(softplus) + MUL + UNARY(sigmoid) + GATED_DELTA_NET + CPY, see GGML_METAL_FUSION_GDN_GATES
static int ggml_metal_op_gdn_gates(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const ggml_tensor * add = ctx->node(idx);
    const ggml_tensor * mul = ctx->node(idx + 2);
    const ggml_tensor * sig = ctx->node(idx + 3);

    const ggml_tensor * gates[4] = { add->src[0], add->src[1], mul->src[1], sig->src[0] };

    ggml_metal_op_gated_delta_net_encode(ctx, idx + 4, ctx->node(idx + 5), gates);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: ADD + UNARY + MUL + UNARY + GATED_DELTA_NET + CPY\n", __func__);
    }

    return n_fuse;
}

static void ggml_metal_op_gated_delta_net_encode(
        ggml_metal_op_t             ctx,
        int                         idx,
        const ggml_tensor *         cpy,
        const ggml_tensor * const * gates) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net(lib, op, gates != nullptr);

    // when fused with the trailing cache cpy, the snapshots are written straight into the
    // recurrent cache and the cpy is skipped (see GGML_METAL_FUSION_GDN_CACHE)
    ggml_metal_buffer_id bid_out = ggml_metal_get_buffer_id(op);
    uint64_t nb_out = 0;

    if (cpy) {
        const ggml_tensor * dst_cache = cpy->src[1]; // cache view

        bid_out = ggml_metal_get_buffer_id(dst_cache);
        nb_out  = dst_cache->nb[2]/sizeof(float);
    }

    // the token and sequence strides of g and b, in floats: the activated gates [G, H, T, S] and [1, H, T, S], or the
    // raw alpha [H, T, S] and beta [1, H, T, S] (or [H, T, S]) of GGML_METAL_FUSION_GDN_GATES
    const ggml_tensor * tg = gates ? gates[0] : op->src[3];
    const ggml_tensor * tb = gates ? gates[3] : op->src[4];

    const int dg = gates ? 1 : 2;
    const int db = tb->ne[0] == 1 ? 2 : 1;

    int ida = 0;

    ggml_metal_kargs_gated_delta_net args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne20 =*/ ne20,
        /*.ne21 =*/ ne21,
        /*.ne22 =*/ ne22,
        /*.ne23 =*/ ne23,
        /*.nb20 =*/ nb20,
        /*.nb21 =*/ nb21,
        /*.nb22 =*/ nb22,
        /*.nb23 =*/ nb23,
        /*.ns02 =*/ (int32_t) (nb02/sizeof(float)),
        /*.ns12 =*/ (int32_t) (nb12/sizeof(float)),
        /*.ns22 =*/ (int32_t) (nb22/sizeof(float)),
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.nb_out =*/ nb_out,
        /*.ng1  =*/ (int32_t) (tg->nb[dg    ]/sizeof(float)),
        /*.ng2  =*/ (int32_t) (tg->nb[dg + 1]/sizeof(float)),
        /*.nbt1 =*/ (int32_t) (tb->nb[db    ]/sizeof(float)),
        /*.nbt2 =*/ (int32_t) (tb->nb[db + 1]/sizeof(float)),
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  ida++); // args
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++); // q
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++); // k
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++); // v
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gates ? gates[0] : op->src[3]), ida++); // gate (raw alpha)
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gates ? gates[3] : op->src[4]), ida++); // beta (raw)
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++); // state
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++); // dst (attn)
    ggml_metal_encoder_set_buffer  (enc, bid_out,                              ida++); // state_out
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gates ? gates[1] : op->src[3]), ida++); // dt
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gates ? gates[2] : op->src[3]), ida++); // a
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6] ? op->src[6] : op->src[3]), ida++); // tree parents

    const int nsg = pipeline.nsg;

    if (pipeline.gdn_scan) {
        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ne20/pipeline.nr0, ne21, ne23, 32, nsg, 1);
    } else if (pipeline.gdn_c8) {
        // the state-independent part of every chunk, then the sequential pass over the chunks
        ggml_metal_buffer_id bid_prep = ggml_metal_get_buffer_id(op);
        bid_prep.offs += GGML_PAD(ggml_nbytes(op), 256);

        ggml_metal_encoder_set_buffer(enc, bid_prep, 11);

        auto pipeline_prep = ggml_metal_library_get_pipeline_gated_delta_net_c8_prep(lib);

        ggml_metal_encoder_set_pipeline(enc, pipeline_prep);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // q
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // k
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 3); // gate
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), 4); // beta
        ggml_metal_encoder_set_buffer  (enc, bid_prep,                             5);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne22 + 7)/8, ne21, ne23, 32, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        ida = 0;
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args),                  ida++); // args
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++); // q
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++); // k
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++); // v
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++); // gate
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++); // beta
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++); // state
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++); // dst (attn)
        ggml_metal_encoder_set_buffer  (enc, bid_out,                              ida++); // state_out
        ggml_metal_encoder_set_buffer  (enc, bid_prep,                             11);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne20 + 31)/32, ne21, ne23, 32, nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, (op->src[2]->ne[0] + nsg - 1)/nsg, op->src[2]->ne[1], op->src[2]->ne[3], 32, nsg, 1);
    }
}

// every simdgroup of the deferred GDN kernel's threadgroups has state rows (none returns early), which the threadgroup
// barriers of its gated norm need
static bool ggml_metal_op_gdn_deferred_whole_groups(ggml_metal_library_t lib, const ggml_tensor * op) {
    const auto p = ggml_metal_library_get_pipeline_gated_delta_net_deferred(lib, op, false);
    return p.nr0 > 0 && p.nsg > 0 && (op->src[2]->ne[0]/p.nr0) % p.nsg == 0;
}

int ggml_metal_op_gated_delta_net_deferred(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();
    const int  debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    const ggml_tensor * q   = op->src[0];
    const ggml_tensor * k   = op->src[1];
    const ggml_tensor * v   = op->src[2];
    const ggml_tensor * st  = op->src[5];
    const ggml_tensor * rec = op->src[6];

    const int64_t S_v = v->ne[0];
    const int64_t H   = v->ne[1];
    const int64_t G   = op->src[3]->ne[0];
    const int64_t K   = ggml_get_op_params_i32(op, 0);

    // when fused with the trailing cache cpy, the new base is written straight into the
    // recurrent cache and the cpy is skipped (see GGML_METAL_FUSION_GDN_DEFERRED_CACHE)
    ggml_metal_buffer_id bid_fuse = ggml_metal_get_buffer_id(op);
    int32_t fused  = 0;
    int     n_fuse = 1;

    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_DEFERRED_CACHE) {
            bid_fuse = ggml_metal_get_buffer_id(ctx->node(idx + 1)->src[1]); // cache view
            fused  = 1;
            n_fuse = 2;

            ctx->count_fusions(fusion);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: GATED_DELTA_NET_DEFERRED + CPY\n", __func__);
            }
        }
    }

    // the gated RMS norm of the output heads right after (GGML_METAL_FUSION_RMS_NORM_GATE with a sigmoid over the S_v rows
    // of a head, as qwen4exp's output norm), made by the last threadgroup of each head (FC_gdn_deferred_norm) at verify
    // sizes; the attention output is still written for the norm to read. GGML_METAL_GDN_NORM=0 keeps the norm kernel
    static const bool norm_env = getenv("GGML_METAL_GDN_NORM") == nullptr || atoi(getenv("GGML_METAL_GDN_NORM")) != 0;

    const ggml_tensor * nrm_z   = nullptr;
    const ggml_tensor * nrm_w   = nullptr;
    const ggml_tensor * nrm_out = nullptr;
    float nrm_eps = 0.0f;
    int   n_norm  = 0;

    const int64_t n_tok_all = v->ne[2]*v->ne[3];

    // the norm's device-scope fences need MSL 3.2: the library tells (a library built ahead of time, or for iOS, can be
    // older than the tensor API library that sets has_tensor); the merge stays on the devices with the tensor API
    const bool has_fences = ggml_metal_device_get_props(ctx->dev)->has_tensor &&
        ggml_metal_library_has_function(lib, "kernel_gated_delta_net_deferred_fences");

    if (use_fusion && norm_env && has_fences && ctx->gdn_cnt.metal != nullptr && idx + n_fuse < ctx->n_nodes() &&
            n_tok_all <= 64 && st->ne[3]*H <= GGML_METAL_GDN_CNT_PER_SLOT) {
        int n2 = 1;
        const ggml_metal_fusion * f2 = ctx->can_fuse(idx + n_fuse, GGML_METAL_FUSION_FULL, &n2);
        if (f2 && ggml_metal_fusion_get_id(f2) == GGML_METAL_FUSION_RMS_NORM_GATE && n2 == 4) {
            const ggml_tensor * nrm = ctx->node(idx + n_fuse);
            const ggml_tensor * mul = ctx->node(idx + n_fuse + 1);
            const ggml_tensor * act = ctx->node(idx + n_fuse + 2);
            const ggml_tensor * out = ctx->node(idx + n_fuse + 3);
            const ggml_tensor * x   = nrm->src[0];
            const ggml_tensor * z   = act->src[0];
            const ggml_tensor * w   = mul->src[1];

            // tokens of [S_v, H, ne2, ne3] f32 rows equally far apart; the kernel reads and writes them as float4 (and w),
            // so the rows and the start of the data are 16-byte aligned (a view can start anywhere)
            auto tok_ok = [&](const ggml_tensor * t) {
                return t->type == GGML_TYPE_F32 && t->nb[0] == sizeof(float) && t->ne[0] == S_v && t->ne[1] == H &&
                    t->ne[2]*t->ne[3] == n_tok_all && (t->ne[3] == 1 || t->nb[3] == t->nb[2]*t->ne[2]) && t->nb[1] % 16 == 0 &&
                    t->nb[2] % 16 == 0 && (uintptr_t) t->data % 16 == 0;
            };

            // the norm's output is written while the other threadgroups still read the op's inputs and write its outputs:
            // it may not take their memory (they are dead in the graph's order after the op)
            bool disjoint = !ggml_metal_op_tensors_overlap(out, op) && !ggml_metal_op_tensors_overlap(out, z) &&
                !ggml_metal_op_tensors_overlap(out, w) && (!fused || !ggml_metal_op_tensors_overlap(out, ctx->node(idx + 1)->src[1]));
            for (int i = 0; i < GGML_MAX_SRC && disjoint; ++i) {
                disjoint = !ggml_metal_op_tensors_overlap(out, op->src[i]);
            }

            // x is the attention output as the kernel writes it: [S_v, H, tokens] at the start of dst
            if (disjoint && nrm->op == GGML_OP_RMS_NORM && ggml_get_unary_op(act) == GGML_UNARY_OP_SIGMOID &&
                    x->view_src == op && x->view_offs == 0 && tok_ok(x) && x->nb[1] == S_v*sizeof(float) &&
                    x->nb[2] == H*S_v*sizeof(float) && tok_ok(z) && tok_ok(out) &&
                    w->type == GGML_TYPE_F32 && w->ne[0] == S_v && ggml_nelements(w) == S_v && ggml_is_contiguous(w) &&
                    (uintptr_t) w->data % 16 == 0 && ggml_metal_op_gdn_deferred_whole_groups(lib, op)) {
                nrm_z   = z;
                nrm_w   = w;
                nrm_out = out;
                memcpy(&nrm_eps, nrm->op_params, sizeof(float));
                n_norm  = 4;

                ctx->count_fusions(f2);

                // the norm's nodes join the work in flight check
                for (int i = 0; i < n_norm; ++i) {
                    if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + n_fuse + i))) {
                        ggml_metal_op_concurrency_reset(ctx);
                        break;
                    }
                }

                if (debug_fusion > 1) {
                    GGML_LOG_DEBUG("%s: fuse: GATED_DELTA_NET_DEFERRED + RMS_NORM_GATE\n", __func__);
                }
            }
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net_deferred(lib, op, n_norm > 0);

    // GGML_METAL_GDN_TREE_Q=1: tree verify blocks from their queries carried up their paths, see
    // kernel_gated_delta_net_deferred_impl. Off by default: the kernel is 8% faster (Qwen4-35B-A3B on an M5 Ultra, 1 x 8 rows
    // 26.9 -> 24.6 us, 8 x 4 61.6 -> 56.4) but client t/s stayed within noise at 1/4/8 requests and greedy texts move
    static const bool gdn_tree_q = getenv("GGML_METAL_GDN_TREE_Q") != nullptr && atoi(getenv("GGML_METAL_GDN_TREE_Q")) != 0;

    ggml_metal_kargs_gated_delta_net_deferred args = {
        /*.ne01  =*/ (int32_t) q->ne[1],
        /*.ne11  =*/ (int32_t) k->ne[1],
        /*.ne21  =*/ (int32_t) v->ne[1],
        /*.ne22  =*/ (int32_t) v->ne[2],
        /*.ne23  =*/ (int32_t) v->ne[3],
        /*.nb01  =*/ q->nb[1],
        /*.nb02  =*/ q->nb[2],
        /*.nb03  =*/ q->nb[3],
        /*.nb11  =*/ k->nb[1],
        /*.nb12  =*/ k->nb[2],
        /*.nb13  =*/ k->nb[3],
        /*.nb21  =*/ v->nb[1],
        /*.nb22  =*/ v->nb[2],
        /*.nb23  =*/ v->nb[3],
        /*.nb31  =*/ op->src[3]->nb[1],
        /*.nb32  =*/ op->src[3]->nb[2],
        /*.nb33  =*/ op->src[3]->nb[3],
        /*.nb41  =*/ op->src[4]->nb[1],
        /*.nb42  =*/ op->src[4]->nb[2],
        /*.nb43  =*/ op->src[4]->nb[3],
        /*.nb51  =*/ st->nb[1],
        /*.nb52  =*/ st->nb[2],
        /*.nb53  =*/ st->nb[3],
        /*.nb61  =*/ rec->nb[1],
        /*.rec_v =*/ (int32_t) (K*S_v*k->ne[1]),
        /*.rec_g =*/ (int32_t) (K*S_v*k->ne[1] + K*S_v*H),
        /*.rec_b =*/ (int32_t) (K*S_v*k->ne[1] + K*S_v*H + K*G*H),
        /*.fused =*/ fused,
        /*.gates =*/ ggml_get_op_params_i32(op, 1),
        /*.n_idx =*/ (int32_t) op->src[7]->ne[0],
        /*.ragged=*/ ggml_get_op_params_i32(op, 2),
        /*.norm_cnt =*/ n_norm ? (int32_t) (ggml_metal_op_cnt_slot(ctx, idx, true)*GGML_METAL_GDN_CNT_PER_SLOT) : 0,
        /*.norm_eps =*/ nrm_eps,
        /*.nbz1     =*/ nrm_z   ? nrm_z->nb[1]   : 0,
        /*.nbz2     =*/ nrm_z   ? nrm_z->nb[2]   : 0,
        /*.nbo1     =*/ nrm_out ? nrm_out->nb[1] : 0,
        /*.nbo2     =*/ nrm_out ? nrm_out->nb[2] : 0,
        /*.tree_q   =*/ gdn_tree_q ? 1 : 0,
        /*.nt_max   =*/ 0,
        /*.kp_max   =*/ 0,
        /*.skip_ntok=*/ 0,
    };

    // verify blocks run on kernel_gated_delta_net_verify: a threadgroup a (seq, v head) holds the head's 128 state rows, and
    // each token's output comes from its query carried up its path to the base (see the kernel). It takes the seqs of at
    // most nt_max <= K tokens, which start at the base; in a ragged batch of more than K tokens the deferred kernel takes the
    // longer seqs in a second dispatch (skip_ntok). M5 Ultra, Qwen4-35B-A3B's gdn layers, 8-token trees with 3 pending rows
    // a seq, the state streamed: 1/2/4/8 seqs 18.9/29.4/56.0/91.2 -> 13.0/16.2/25.8/44.6 us. GGML_METAL_GDN_VERIFY=0 keeps
    // the deferred kernel; GGML_METAL_GDN_VERIFY_NSG (8, 16) sets its simdgroups (16 for one or two seqs, else 8)
    static const bool verify_env     = getenv("GGML_METAL_GDN_VERIFY") == nullptr || atoi(getenv("GGML_METAL_GDN_VERIFY")) != 0;
    static const int  verify_nsg_env = getenv("GGML_METAL_GDN_VERIFY_NSG") ? atoi(getenv("GGML_METAL_GDN_VERIFY_NSG")) : 0;

    const bool    ragged = ggml_get_op_params_i32(op, 2) != 0;
    const int64_t n_seqs = st->ne[3];
    const int64_t nt_max = ragged ? std::min<int64_t>(v->ne[2], K) : v->ne[2];

    // the kernel keeps a path coefficient a lane: at most GGML_METAL_GDN_VERIFY_NT_MAX (32) tokens a seq
    bool   use_verify = verify_env && S_v == 128 && G == 1 && nt_max >= 1 && nt_max <= K &&
        nt_max <= GGML_METAL_GDN_VERIFY_NT_MAX && !gdn_tree_q;
    int    kp_max     = 0;
    size_t smem_v     = 0;
    if (use_verify) {
        // as many pending rows staged as the threadgroup memory takes, up to K
        const size_t smem_max = ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size;
        auto smem_of = [&](int64_t kp) {
            const int64_t nv = nt_max + kp;
            return (size_t) (nt_max*S_v + kp*S_v + S_v*nv + nt_max*GGML_METAL_GDN_VERIFY_NT_MAX + 2*nv)*sizeof(float);
        };
        for (kp_max = (int) K; kp_max > 0 && GGML_PAD(smem_of(kp_max), 16) > smem_max; --kp_max) {}
        smem_v     = GGML_PAD(smem_of(kp_max), 16);
        use_verify = kp_max > 0;
    }

    // 16 simdgroups for one or two seqs, else 8; a pipeline the device can't run with 16 takes 8, and one it can't create
    // or run at all leaves the block to the deferred kernel
    int nsg_v = 0;
    ggml_metal_pipeline_with_params pipeline_v = {};
    if (use_verify) {
        nsg_v      = verify_nsg_env == 8 || verify_nsg_env == 16 ? verify_nsg_env : (n_seqs <= 2 ? 16 : 8);
        pipeline_v = ggml_metal_library_get_pipeline_gated_delta_net_verify(lib, op, nsg_v, n_norm > 0);
        if (nsg_v == 16 && (!pipeline_v.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_v) < 32*nsg_v)) {
            nsg_v      = 8;
            pipeline_v = ggml_metal_library_get_pipeline_gated_delta_net_verify(lib, op, nsg_v, n_norm > 0);
        }
        use_verify = pipeline_v.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_v) >= 32*nsg_v;
    }
    const bool use_deferred = !use_verify || (ragged && v->ne[2] > nt_max);

    auto encode = [&](const ggml_metal_pipeline_with_params & pl, ggml_metal_kargs_gated_delta_net_deferred a, size_t smem) {
        int ida = 0;

        ggml_metal_encoder_set_pipeline(enc, pl);
        ggml_metal_encoder_set_bytes   (enc, &a, sizeof(a),                        ida++);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++); // q
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++); // k
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++); // v
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++); // gate
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++); // beta
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[5]), ida++); // base state
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[6]), ida++); // record (in/out)
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[7]), ida++); // record indices
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         ida++); // dst
        ggml_metal_encoder_set_buffer  (enc, bid_fuse,                             ida++); // new base (fused)
        // the gate parameters, bound to dst when unused
        ggml_metal_encoder_set_buffer  (enc, op->src[8] ? ggml_metal_get_buffer_id(op->src[8]) : ggml_metal_get_buffer_id(op), ida++); // dt
        ggml_metal_encoder_set_buffer  (enc, op->src[9] ? ggml_metal_get_buffer_id(op->src[9]) : ggml_metal_get_buffer_id(op), ida++); // a
        // the gated norm's z, w, output and counts, bound to dst when unused
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(nrm_z   ? nrm_z   : op), ida++);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(nrm_w   ? nrm_w   : op), ida++);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(nrm_out ? nrm_out : op), ida++);
        ggml_metal_encoder_set_buffer  (enc, n_norm ? ctx->gdn_cnt : ggml_metal_get_buffer_id(op), ida++);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    };

    if (use_verify) {
        args.nt_max = (int32_t) nt_max;
        args.kp_max = kp_max;

        encode(pipeline_v, args, smem_v);
        ggml_metal_encoder_dispatch_threadgroups(enc, n_seqs, H, 1, 32*nsg_v, 1, 1);
    }

    // the seqs longer than the verify kernel takes (prompts) on kernel_gated_delta_net_deferred_scan: the prompt scan with
    // the state in registers and the deferred commit (replay, new base at t_base, record of the last K tokens), where the
    // deferred kernel's simdgroups each walk all the tokens for 4-8 rows. M5 Ultra, Qwen4-35B-A3B's gdn layers in the
    // server's 2048-token prompt ubatches with DFlash2: 1297 -> 764 us a call (the prompt scan without speculation: 746),
    // server prefill of 9k/33k-token prompts 5175/5198 -> 5396/5429 t/s. GGML_METAL_GDN_DEFERRED_SCAN=0 keeps the
    // deferred kernel
    static const bool dscan_env = getenv("GGML_METAL_GDN_DEFERRED_SCAN") == nullptr || atoi(getenv("GGML_METAL_GDN_DEFERRED_SCAN")) != 0;

    // it computes every seq as a chain: tree verify blocks (at most K tokens) stay on the verify or the deferred kernel. With
    // the verify kernel on, it takes the seqs past nt_max (K in a ragged batch of more than K tokens); with it off
    // (GGML_METAL_GDN_VERIFY=0) only batches whose seqs all hold more than K tokens
    const bool dscan_chains = use_verify || (!ragged && v->ne[2] > K);

    const bool use_dscan = use_deferred && dscan_env && dscan_chains && S_v == 128 && G == 1 && n_norm == 0 && !gdn_tree_q;

    if (use_dscan) {
        args.skip_ntok = use_verify ? (int32_t) nt_max : 0;

        auto pipeline_s = ggml_metal_library_get_pipeline_gated_delta_net_deferred_scan(lib, op);

        // keys and queries of 16 tokens, values of 16 rows, exp(g), g and beta
        encode(pipeline_s, args, (2*16*128 + 16*16 + 3*16)*sizeof(float));

        const int64_t n_rg = 128/16;
        if (ragged) {
            ggml_metal_encoder_dispatch_threadgroups(enc, n_seqs, n_rg, H, 128, 1, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, n_rg, H, n_seqs, 128, 1, 1);
        }
    } else if (use_deferred) {
        // the seqs the verify kernel leaves (writing other seqs' rows, the two may run at once)
        args.skip_ntok = use_verify ? (int32_t) nt_max : 0;

        encode(pipeline, args, 16);

        const int nsg = pipeline.nsg;
        const int rps = pipeline.nr0; // state rows per simdgroup

        // one threadgroup column per seq: the state's seqs (a ragged batch has one sequence axis of inputs). a ragged batch
        // puts the seq first in the grid, see kernel_gated_delta_net_deferred_impl
        const int64_t n_rg = (S_v/rps + nsg - 1)/nsg;
        if (ragged) {
            ggml_metal_encoder_dispatch_threadgroups(enc, n_seqs, n_rg, H, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, n_rg, H, n_seqs, 32, nsg, 1);
        }
    }

    return n_fuse + n_norm;
}

int ggml_metal_op_gdn_conv_deferred(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * x    = op->src[0];
    const ggml_tensor * hist = op->src[2];

    const int32_t head_dim = ggml_get_op_params_i32(op, 2);

    ggml_metal_kargs_gdn_conv_deferred args = {
        /*.C        =*/ (int32_t) x->ne[0],
        /*.n_tokens =*/ (int32_t) x->ne[1],
        /*.K        =*/ ggml_get_op_params_i32(op, 0),
        /*.n_norm   =*/ ggml_get_op_params_i32(op, 1),
        /*.eps      =*/ ggml_get_op_params_f32(op, 3),
        /*.nb_x1    =*/ x->nb[1],
        /*.nb_x2    =*/ x->nb[2],
        /*.nb1      =*/ op->nb[1],
        /*.nb2      =*/ op->nb[2],
        /*.nb_h1    =*/ hist->nb[1],
        /*.n_idx    =*/ (int32_t) op->src[3]->ne[0],
        /*.ragged   =*/ ggml_get_op_params_i32(op, 4),
        /*.n_seqs   =*/ (int32_t) ggml_nrows(op->src[3]),
    };

    auto pipeline = ggml_metal_library_get_pipeline_gdn_conv_deferred(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // x
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // conv weights
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3); // history (in/out)
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4); // record indices
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         5); // dst

    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD((head_dim/32)*sizeof(float), 16), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, x->ne[0]/head_dim, x->ne[1], x->ne[2], head_dim, 1, 1);

    return 1;
}

int ggml_metal_op_solve_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_solve_tri args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_solve_tri(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    const int nsg = pipeline.nsg;

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + nsg - 1)/nsg, ne02, ne03, 32, nsg, 1);

    return 1;
}

int ggml_metal_op_set(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const size_t pnb1 = ((const int32_t *) op->op_params)[0];
    const size_t pnb2 = ((const int32_t *) op->op_params)[1];
    const size_t pnb3 = ((const int32_t *) op->op_params)[2];
    const size_t offs = ((const int32_t *) op->op_params)[3];

    const bool inplace = (bool) ((const int32_t *) op->op_params)[4];

    if (!inplace) {
        // run a separate kernel to cpy src->dst
        // not sure how to avoid this
        // TODO: make a simpler cpy_bytes kernel

        //const id<MTLComputePipelineState> pipeline = ctx->pipelines[GGML_METAL_PIPELINE_TYPE_CPY_F32_F32].obj;
        auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

        ggml_metal_kargs_cpy args = {
            /*.nk0  =*/ ne00,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.ne2  =*/ ne2,
            /*.ne3  =*/ ne3,
            /*.nb0  =*/ nb0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb3  =*/ nb3,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);
        const int nw0 = (ne00 + nth - 1)/nth;

        ggml_metal_encoder_dispatch_threadgroups(enc, nw0*ne01, ne02, ne03, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);
    }

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[1]->type, op->type);

    GGML_ASSERT(ne10 % ggml_blck_size(op->src[1]->type) == 0);

    int64_t nk0 = ne10;
    if (ggml_is_quantized(op->src[1]->type)) {
        nk0 = ne10/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne10/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne11, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[1]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne10,
        /*.ne01 =*/ ne11,
        /*.ne02 =*/ ne12,
        /*.ne03 =*/ ne13,
        /*.nb00 =*/ nb10,
        /*.nb01 =*/ nb11,
        /*.nb02 =*/ nb12,
        /*.nb03 =*/ nb13,
        /*.ne0  =*/ ne10,
        /*.ne1  =*/ ne11,
        /*.ne2  =*/ ne12,
        /*.ne3  =*/ ne13,
        /*.nb0  =*/ ggml_element_size(op),
        /*.nb1  =*/ pnb1,
        /*.nb2  =*/ pnb2,
        /*.nb3  =*/ pnb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    bid_dst.offs += offs;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne11 + nrptg - 1)/nrptg, ne12, ne13, nth, nrptg, 1);

    return 1;
}

static int ggml_metal_op_cont_fwht(ggml_metal_op_t ctx, int idx);

int ggml_metal_op_cpy(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    if (op->op == GGML_OP_CONT && ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_CONT_FWHT) {
            const int n_fwht = ggml_metal_op_cont_fwht(ctx, idx);
            if (n_fwht > 0) {
                ctx->count_fusions(fusion);
                return n_fwht;
            }
        }
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_cpy(lib, op->src[0]->type, op->type);

    GGML_ASSERT(ne00 % ggml_blck_size(op->src[0]->type) == 0);

    int64_t nk0 = ne00;
    if (ggml_is_quantized(op->src[0]->type)) {
        nk0 = ne00/16;
    } else if (ggml_is_quantized(op->type)) {
        nk0 = ne00/ggml_blck_size(op->type);
    }

    int nth = std::min<int>(nk0*ne01, 256);

    // when rows are small, we can batch them together in a single threadgroup
    int nrptg = 1;

    // TODO: relax this constraint in the future
    if (ggml_blck_size(op->src[0]->type) == 1 && ggml_blck_size(op->type) == 1) {
        if (nth > nk0) {
            nrptg = (nth + nk0 - 1)/nk0;
            nth   = nk0;

            if (nrptg*nth > 256) {
                nrptg--;
            }
        }
    }

    nth = std::min<int>(nth, nk0);

    ggml_metal_kargs_cpy args = {
        /*.nk0  =*/ nk0,
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    const int nw0 = nrptg == 1 ? (nk0 + nth - 1)/nth : 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nw0*(ne01 + nrptg - 1)/nrptg, ne02, ne03, nth, nrptg, 1);

    return 1;
}

int ggml_metal_op_pool_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t s0 = opts[2];
    const int32_t p0 = opts[3];

    const int64_t IW = op->src[0]->ne[0];
    const int64_t OW = op->ne[0];

    const int64_t np = ggml_nelements(op);

    ggml_metal_kargs_pool_1d args_pool_1d = {
        /* .k0 = */  k0,
        /* .s0 = */  s0,
        /* .p0 = */  p0,
        /* .IW = */  IW,
        /* .OW = */  OW,
        /* .np = */  np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_1d(lib, op, op_pool);

    const int nth = std::min(256, std::max(1, k0));
    const int ntg = (int) np;

    const size_t smem = op_pool == GGML_OP_POOL_AVG ?
        2*32*sizeof(float) :
        32*sizeof(float);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_1d, sizeof(args_pool_1d),  0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

static int ggml_metal_op_fwht_impl(ggml_metal_op_t ctx, ggml_tensor * op, const ggml_tensor * src, const ggml_tensor * signs) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int64_t n = op->src[0]->ne[0];
    const int64_t nrows = ggml_nelements(src) / n;

    ggml_metal_kargs_fwht args = {
        /*.nrows = */ (int32_t) nrows,
        /*.n_blk  = */ signs ? (int32_t) (signs->ne[0] / n) : 0,
    };

    GGML_ASSERT(src->type == GGML_TYPE_F32 || src->type == GGML_TYPE_F16);
    GGML_ASSERT(op->type == GGML_TYPE_F32);

    int nth = n >= GGML_METAL_FWHT_TG_MIN_N ? GGML_METAL_FWHT_TG_NT : 0;
    auto pipeline = ggml_metal_library_get_pipeline_fwht(lib, n, src->type, nth);
    if (nth != 0 && (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < nth)) {
        nth = GGML_METAL_FWHT_TG_NT_FALLBACK;
        pipeline = ggml_metal_library_get_pipeline_fwht(lib, n, src->type, nth);
    }
    if (!pipeline.pipeline || (nth != 0 && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < nth)) {
        GGML_ABORT("FWHT pipeline unavailable: n=%lld, type=%s, nth=%d", (long long) n, ggml_type_name(src->type), nth);
    }

    const int th_max = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(signs ? signs : src), 3);

    if (nth != 0) {
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);
        return 1;
    }

    const int simd_size = 32;
    int sg_per_tg = 2;
    sg_per_tg = std::min(sg_per_tg, th_max/simd_size);
    sg_per_tg = std::max(sg_per_tg, 1);

    const int64_t n_tg = (nrows + sg_per_tg - 1) / sg_per_tg;
    ggml_metal_encoder_dispatch_threadgroups(enc, n_tg, 1, 1, 32*sg_per_tg, 1, 1);

    return 1;
}

int ggml_metal_op_fwht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    return ggml_metal_op_fwht_impl(ctx, op, op->src[1], nullptr);
}

// the fusion table (ggml_metal_fusion_check_fwht_signed) matched MUL -> RESHAPE -> MUL_MAT and
// verified that the MUL/RESHAPE have no other consumer. the table has no device handle, so the
// threadgroup-memory bound of the wide FWHT kernels is enforced here: a declined fusion falls
// back to the unfused MUL + MUL_MAT
static bool ggml_metal_op_fwht_signed_elidable(ggml_metal_op_t ctx, int idx) {
    const ggml_tensor * mm = ctx->node(idx + 1);

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    return ggml_metal_op_mul_mat_use_fwht(mm, props_dev->max_theadgroup_memory_size);
}

static int ggml_metal_op_fwht_signed(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * mul = ctx->node(idx);
    ggml_tensor * mm  = ctx->node(idx + 1);

    const auto [x, signs] = ggml_metal_fwht_signed_operands(mul);

    // encode_impl checks only the first fused node (the MUL); the fused kernel writes the MUL_MAT
    if (!ggml_metal_op_concurrency_check(ctx, mm)) {
        ggml_metal_op_concurrency_reset(ctx);
    }

    ggml_metal_op_fwht_impl(ctx, mm, x, signs);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MUL + MUL_MAT (signed FWHT)\n", __func__);
    }

    return 2;
}

int ggml_metal_op_pool_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t * opts = op->op_params;
    ggml_op_pool op_pool = (ggml_op_pool) opts[0];

    const int32_t k0 = opts[1];
    const int32_t k1 = opts[2];
    const int32_t s0 = opts[3];
    const int32_t s1 = opts[4];
    const int32_t p0 = opts[5];
    const int32_t p1 = opts[6];

    const int64_t IH = op->src[0]->ne[1];
    const int64_t IW = op->src[0]->ne[0];

    const int64_t N  = op->ne[3];
    const int64_t OC = op->ne[2];
    const int64_t OH = op->ne[1];
    const int64_t OW = op->ne[0];

    const int64_t np = N * OC * OH * OW;

    ggml_metal_kargs_pool_2d args_pool_2d = {
        /* .k0 = */ k0,
        /* .k1 = */ k1,
        /* .s0 = */ s0,
        /* .s1 = */ s1,
        /* .p0 = */ p0,
        /* .p1 = */ p1,
        /* .IH = */ IH,
        /* .IW = */ IW,
        /* .OH = */ OH,
        /* .OW = */ OW,
        /* .np = */ np
    };

    auto pipeline = ggml_metal_library_get_pipeline_pool_2d(lib, op, op_pool);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), (int) np);
    const int ntg = (np + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args_pool_2d, sizeof(args_pool_2d), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// the number of nodes from idx on that the fusion table fuses as pattern id into one dispatch, 1 if it fuses none
static int ggml_metal_op_try_fusion(ggml_metal_op_t ctx, int idx, ggml_metal_fusion_id id) {
    if (!ctx->use_fusion()) {
        return 1;
    }

    int n = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
    if (fusion == nullptr || ggml_metal_fusion_get_id(fusion) != id) {
        return 1;
    }

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s to %s, %d nodes\n", __func__, ggml_op_name(ctx->node(idx)->op), ggml_op_name(ctx->node(idx + n - 1)->op), n);
    }

    return n;
}

// a few-row MMA mat-mul of op into bid_dst, plus the residual in bid_res if the pipeline adds it; nsplit > 1: the partial
// sums of the K slices one after the other from bid_dst (a split pipeline, see ggml_metal_op_mul_mat_mma_nsplit)
// src1: another tensor of the same rows than op->src[1] (GGML_METAL_FUSION_GLU_MUL_MAT: the [gate | up] rows of its SWIGLU)
static void ggml_metal_op_mul_mat_mma_encode(
        ggml_metal_op_t ctx, const ggml_tensor * op, const ggml_metal_pipeline_with_params & pipeline,
        ggml_metal_buffer_id bid_dst, ggml_metal_buffer_id bid_res, int nsplit, const ggml_tensor * src1 = nullptr) {
    ggml_metal_encoder_t enc = ctx->enc;

    if (!src1) {
        src1 = op->src[1];
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, src1,       ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, src1,       nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ (int16_t) (ne12/ne02),
        /*.r3    =*/ (int16_t) (ne13/ne03),
        /*.nei0  =*/ 0,
        /*.nei1  =*/ 0,
        /*.nbi1  =*/ 0,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src1),       2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,                              3);
    ggml_metal_encoder_set_buffer  (enc, bid_res,                              4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    const int rows0 = pipeline.nr0;
    const int rows1 = pipeline.nr1;

    GGML_ASSERT(nsplit == 1 || ne12*ne13 == 1);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + rows0 - 1)/rows0, (ne11 + rows1 - 1)/rows1, nsplit > 1 ? nsplit : ne12*ne13, 32, pipeline.nsg, 1);
}

static int ggml_metal_op_mul_mat_mma(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // the MMA store adds the residual when the table fuses the ADD after this mat-mul
    const int  n_fuse   = ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD);
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = dst;

    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        // the residual is the other operand of the ADD, by identity: it can itself be a MUL_MAT output
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_auto(ctx->lib, op, fuse_add);

    ggml_metal_op_mul_mat_mma_encode(ctx, op, pipeline, ggml_metal_get_buffer_id(dst), ggml_metal_get_buffer_id(res), 1);

    return n_fuse;
}

// SWIGLU + MUL_MAT, see GGML_METAL_FUSION_GLU_MUL_MAT: the mat-mul reads the [gate | up] rows and makes silu(gate)*up as it
// loads them. 0 when the mat-mul does not run on the per-block few-row MMA kernel
static int ggml_metal_op_glu_mul_mat(ggml_metal_op_t ctx, int idx, int n_fuse) {
    const ggml_tensor * glu = ctx->node(idx);
    const ggml_tensor * mm  = ctx->node(idx + 1);

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    if (!props->has_simdgroup_mm || !ggml_metal_op_mul_mat_use_mma(mm) || !ggml_metal_op_mul_mat_mma_glu_ok(mm, props->gpu_family)) {
        return 0;
    }

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_glu(ctx->lib, mm);

    ggml_metal_op_mul_mat_mma_encode(ctx, mm, pipeline, ggml_metal_get_buffer_id(mm), ggml_metal_get_buffer_id(mm), 1, glu->src[0]);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: GLU + MUL_MAT\n", __func__);
    }

    return n_fuse;
}

static bool ggml_metal_op_mul_mat_use_sk(const ggml_metal_device_props * props, const ggml_tensor * op);

// MUL_MAT + SCALE + UNARY(silu) + MUL_MAT + DSV4_HC_PRE, see GGML_METAL_FUSION_HC_MIX: the mixer down projection in K
// slices, whose partial sums the tail adds up as it reads them. 0 when the down projection does not split, or runs on the
// skinny matrix-unit kernel (it adds its slices up itself)
static int ggml_metal_op_hc_mix(ggml_metal_op_t ctx, int idx, int n_fuse) {
    const ggml_tensor * down = ctx->node(idx);

    const ggml_metal_device_props * props = ggml_metal_device_get_props(ctx->dev);
    // the partial sums are reserved for this shape only (ggml_metal_op_mul_mat_extra_splitk_mma)
    if (!ggml_metal_op_hc_pre_mma_ok(props, ctx->node(idx + 4)->src[0]->ne[1], ctx->node(idx + 4)->ne[0]) ||
        !props->has_simdgroup_mm || !ggml_metal_op_mul_mat_use_mma(down) || ggml_metal_op_mul_mat_use_sk(props, down) ||
        !ggml_metal_op_mul_mat_hc_mix_down(down)) {
        return 0;
    }

    const int nsplit = ggml_metal_op_mul_mat_mma_nsplit(down, props->gpu_family);
    if (nsplit < 2) {
        return 0;
    }

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    // the partial sums after dst, see ggml_metal_op_mul_mat_extra_splitk_mma
    ggml_metal_buffer_id bid_part = ggml_metal_get_buffer_id(down);
    bid_part.offs += GGML_PAD(ggml_nbytes(down), 256);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_split(ctx->lib, down, nsplit);
    ggml_metal_op_mul_mat_mma_encode(ctx, down, pipeline, bid_part, bid_part, nsplit);

    ggml_metal_encoder_memory_barrier(ctx->enc);

    ggml_metal_op_hc_pre_mm_encode(ctx, idx + 1, bid_part, nsplit, ggml_nbytes(down));

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MUL_MAT (%d K slices) + SCALE + UNARY + MUL_MAT + DSV4_HC_PRE\n", __func__, nsplit);
    }

    return n_fuse;
}

// fused gate + up matrix-vector products followed by SWIGLU (see GGML_METAL_FUSION_MUL_MV_GLU)
// split:   up/gate MUL_MAT(_ID) + GLU
// stacked: ffn_gate_up_exps MUL_MAT_ID + GLU over its two halves (the VIEWs are elided)
// with norm, a leading RMS_NORM + MUL is folded in as well (see GGML_METAL_FUSION_RMS_NORM_MUL_MV_GLU)
static int ggml_metal_op_mul_mv_glu(ggml_metal_op_t ctx, int idx, int n_fuse, const ggml_tensor * norm = nullptr) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // encode_impl checks only the first and the last fused node; the second matmul reads its
    // own weights, which a pending producer may still be writing
    for (int i = 1; i < n_fuse; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);
            break;
        }
    }

    ggml_tensor * glu = ctx->node(idx + n_fuse - 1);

    const bool stacked = glu->src[0]->op == GGML_OP_VIEW;

    const ggml_tensor * up     = stacked ? ctx->node(idx) : glu->src[1];
    const ggml_tensor * gate_w = stacked ? up->src[0]     : glu->src[0]->src[0];

    const ggml_tensor * src0 = up->src[0];
    const ggml_tensor * src1 = norm ? norm->src[0] : up->src[1];
    const ggml_tensor * ids  = up->src[2];

    float eps = 0.0f;
    if (norm) {
        GGML_ASSERT(up->op == GGML_OP_MUL_MAT && !stacked);
        memcpy(&eps, norm->op_params, sizeof(float));
    }

    ggml_metal_buffer_id bid_up   = ggml_metal_get_buffer_id(src0);
    ggml_metal_buffer_id bid_gate = ggml_metal_get_buffer_id(gate_w);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(src1);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(glu);
    ggml_metal_buffer_id bid_w    = norm ? ggml_metal_get_buffer_id(ctx->node(idx + 1)->src[1]) : bid_src1;

    if (stacked) {
        // a tile boundary in repacked weights (see ggml_metal_fusion_check_mul_mv_glu_stacked)
        GGML_ASSERT(!ggml_metal_tensor_is_r32(src0) || glu->ne[0] % GGML_METAL_R32_ROWS == 0);
        bid_up.offs += (size_t) glu->ne[0] * src0->nb[1];
    }

    const int32_t ne00 = (int32_t) src0->ne[0];
    const int32_t ne01 = (int32_t) glu->ne[0];
    const int32_t ne02 = (int32_t) src0->ne[2];
    const int32_t ne10 = (int32_t) src1->ne[0];
    const int32_t ne11 = (int32_t) src1->ne[1];
    const int32_t ne12 = (int32_t) src1->ne[2];
    const int32_t ne13 = (int32_t) src1->ne[3];
    const int32_t ne0  = (int32_t) glu->ne[0];
    const int32_t ne1  = (int32_t) glu->ne[1];

    if (up->op == GGML_OP_MUL_MAT_ID) {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id_glu(lib, up);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;
        const size_t smem = pipeline.smem;

        const int32_t ne20 = (int32_t) ids->ne[0];
        const int32_t ne21 = (int32_t) ids->ne[1];

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ ids->nb[1],
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ src0->nb[0],
            /*.nb01 =*/ src0->nb[1],
            /*.nb02 =*/ src0->nb[2],
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ src1->nb[0],
            /*.nb11 =*/ src1->nb[1],
            /*.nb12 =*/ src1->nb[2],
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ glu->nb[1],
            /*.nr0  =*/ nr0,
            /*.scale_grouped =*/ 0,
            /*.nes0          =*/ 0,
            /*.nes1          =*/ 0,
            /*.nes2          =*/ 0,
            /*.nbs0          =*/ 0,
            /*.nbs1          =*/ 0,
            /*.nbs2          =*/ 0,
        };

        // the tile kernel (r32) splits the blocks of K over its simdgroups, and those without a block idle
        if (ggml_is_quantized(src0->type) && !ggml_metal_tensor_is_r32(src0)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_up,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids), 4);
        ggml_metal_encoder_set_buffer  (enc, bid_gate, 5);

        const int64_t _ne1  = 1;
        const int64_t ne123 = (int64_t) ne20 * ne21;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        // pairs x . x row blocks, see kernel_mul_mv_id_glu
        // (the tile mat-vecs: nr0 = the 32 rows of a threadgroup)
        if (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_Q8_0 || ggml_metal_tensor_is_r32(src0)) {
            ggml_metal_encoder_dispatch_threadgroups(enc, ne123, (_ne1 + nr1 - 1)/nr1, (ne01 + nr0 - 1)/(nr0), 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, ne123, (_ne1 + nr1 - 1)/nr1, (ne01 + nr0*nsg - 1)/(nr0*nsg), 32, nsg, 1);
        }
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_glu(lib, up, norm != nullptr);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;
        const size_t smem = pipeline.smem;

        const int32_t ne03 = (int32_t) src0->ne[3];
        const int16_t r2 = (int16_t) (ne12 / (int32_t) src0->ne[2]);
        const int16_t r3 = (int16_t) (ne13 / ne03);

        ggml_metal_kargs_mul_mv args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ src0->nb[0],
            /*.nb01 =*/ src0->nb[1],
            /*.nb02 =*/ src0->nb[2],
            /*.nb03 =*/ src0->nb[3],
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ src1->nb[0],
            /*.nb11 =*/ src1->nb[1],
            /*.nb12 =*/ src1->nb[2],
            /*.nb13 =*/ src1->nb[3],
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nr0  =*/ nr0,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
            /*.eps  =*/ eps,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_up,   1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_gate, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_w,    5);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        if (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 ||
                src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_Q8_0) {
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/(nr0)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
        }
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 0) {
        GGML_LOG_INFO("%s: fused %s%s + GLU (%s)\n",
                __func__, norm ? "RMS_NORM + MUL + " : "", ggml_op_name(up->op), stacked ? "stacked" : "split");
    }

    return n_fuse;
}

// encode the mat-vec op into dst; the store adds res when dst is a fused ADD.
// with norm (a fused RMS_NORM + MUL) the kernel reads the norm input row and normalizes it with the weight w
static void ggml_metal_op_mul_mat_mv_encode(
        ggml_metal_op_t     ctx,
        const ggml_tensor * op,
        const ggml_tensor * dst,
        const ggml_tensor * res,
        const ggml_tensor * norm,
        const ggml_tensor * w) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    const bool add = dst != op;

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv(lib, op, add, norm != nullptr);

    const int nr0 = pipeline.nr0;
    const int nr1 = pipeline.nr1;
    const int nsg = pipeline.nsg;

    const size_t smem = pipeline.smem;

    ggml_metal_kargs_mul_mv args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nr0  =*/ nr0,
        /*.r2   =*/ r2,
        /*.r3   =*/ r3,
        /*.eps  =*/ norm ? ggml_get_op_params_f32(norm, 0) : 0.0f,
    };

    const ggml_tensor * src1 = norm ? norm->src[0] : op->src[1];

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src1),       2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),        4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w ? w : src1), 5);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    if (op->src[0]->type == GGML_TYPE_F32 ||
        op->src[0]->type == GGML_TYPE_F16 ||
        op->src[0]->type == GGML_TYPE_BF16 ||
        op->src[0]->type == GGML_TYPE_Q8_0) {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0 - 1)/(nr0)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);
    }
}

// the generic mat-vec kernel, or its 2-row Q4_0 variant if nc
static int ggml_metal_op_mul_mat_mv(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // the mat-vec store adds the residual when the table fuses the ADD after this mat-mul
    const int  n_fuse   = ggml_metal_mul_mat_mv_use_add(op) ? ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD) : 1;
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = dst;

    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        // the residual is the other operand of the ADD, by identity: it can itself be a MUL_MAT output
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    ggml_metal_op_mul_mat_mv_encode(ctx, op, dst, res, nullptr, nullptr);

    return n_fuse;
}

static void ggml_metal_op_mul_mat_convrot_compat(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_kargs_mul_mat_convrot & args) {
    const ggml_tensor * activations = op->src[0];
    const ggml_tensor * weights     = op->src[1];

    auto pipeline = ggml_metal_library_get_pipeline_mul_mat_convrot(ctx->lib, op, "mm");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes(ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(activations), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(weights),     2);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[2]),  3);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op),          4);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,
        (weights->ne[1] + 15)/16, (activations->ne[1] + 15)/16, activations->ne[2]*activations->ne[3], 128, 1, 1);
}

// rotates the activations into scratch placed after dst (see get_alloc_size), then runs the tiled I8 matmul
static void ggml_metal_op_mul_mat_convrot_native(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_kargs_mul_mat_convrot & args) {
    const ggml_tensor * activations = op->src[0];
    const ggml_tensor * weights     = op->src[1];

    auto scratch = ggml_metal_get_buffer_id(op);
    scratch.offs += GGML_PAD(ggml_nbytes(op), 256);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mat_convrot(ctx->lib, op, "rotate");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes(ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(activations), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(weights),     2);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[2]),  3);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op),          4);
    ggml_metal_encoder_set_buffer(ctx->enc, scratch,                               5);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,
        weights->ne[0]/256, activations->ne[1], activations->ne[2]*activations->ne[3], 64, 1, 1);
    ggml_metal_encoder_memory_barrier(ctx->enc);

    pipeline = ggml_metal_library_get_pipeline_mul_mat_convrot(ctx->lib, op, "i8mm");
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,
        (weights->ne[1] + 31)/32, (activations->ne[1] + 63)/64, activations->ne[2]*activations->ne[3], 256, 1, 1);
}

int ggml_metal_op_mul_mat_convrot(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * activations = op->src[0];
    const ggml_tensor * weights     = op->src[1];
    const ggml_tensor * scales      = op->src[2];

    GGML_ASSERT(activations->type == GGML_TYPE_F32 || activations->type == GGML_TYPE_F16);
    GGML_ASSERT(weights->type == GGML_TYPE_I8 && scales->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_get_op_params_i32(op, 0) == 256);
    GGML_ASSERT(weights->ne[0] == activations->ne[0] && weights->ne[0] % 256 == 0);

    ggml_metal_kargs_mul_mat_convrot args = {
        /* .k            = */ (int32_t) activations->ne[0],
        /* .out_features = */ (int32_t) weights->ne[1],
        /* .ne01         = */ (int32_t) activations->ne[1],
        /* .ne02         = */ (int32_t) activations->ne[2],
        /* .ne03         = */ (int32_t) activations->ne[3],
        /* .f16_compat   = */ ggml_get_op_params_i32(op, 1) != 0,
        /* .nb00         = */ activations->nb[0],
        /* .nb01         = */ activations->nb[1],
        /* .nb02         = */ activations->nb[2],
        /* .nb03         = */ activations->nb[3],
        /* .nb10         = */ weights->nb[0],
        /* .nb11         = */ weights->nb[1],
        /* .nb20         = */ scales->nb[0],
        /* .nb0          = */ op->nb[0],
        /* .nb1          = */ op->nb[1],
        /* .nb2          = */ op->nb[2],
        /* .nb3          = */ op->nb[3],
    };

    if (args.f16_compat) {
        ggml_metal_op_mul_mat_convrot_compat(ctx, op, args);
    } else {
        ggml_metal_op_mul_mat_convrot_native(ctx, op, args);
    }
    return 1;
}

int ggml_metal_op_convrot(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * src0 = op->src[0];

    const int32_t group_size = ggml_get_op_params_i32(op, 0);

    GGML_ASSERT(src0->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_convrot_group_size_is_valid(group_size));
    GGML_ASSERT(src0->ne[0] % group_size == 0);

    ggml_metal_kargs_convrot args = {
        /* .ne00       = */ (int32_t) src0->ne[0],
        /* .ne01       = */ (int32_t) src0->ne[1],
        /* .ne02       = */ (int32_t) src0->ne[2],
        /* .ne03       = */ (int32_t) src0->ne[3],
        /* .group_size = */ group_size,
        /* .nb00       = */ src0->nb[0],
        /* .nb01       = */ src0->nb[1],
        /* .nb02       = */ src0->nb[2],
        /* .nb03       = */ src0->nb[3],
        /* .nb0        = */ op->nb[0],
        /* .nb1        = */ op->nb[1],
        /* .nb2        = */ op->nb[2],
        /* .nb3        = */ op->nb[3],
    };

    auto pipeline = ggml_metal_library_get_pipeline_convrot(ctx->lib, op);
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes(ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(src0), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op),   2);

    const int threads = std::min(64, group_size/4);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc,
        src0->ne[0]/group_size, src0->ne[1], src0->ne[2]*src0->ne[3], threads, 1, 1);

    return 1;
}

// output tiles at or below which a tensor-path mat-mul is bound by its serial K loop, the threadgroups its K slices aim
// for, and the fewest 32-deep K steps per slice. Qwen4-35B-A3B's mixer down projections [8192 -> 260] make 20 tiles of
// 64x128 at 512 tokens and ran at ~6 TFLOPS unsplit, 20% of a prompt step; on an M5 Ultra 64 tiles and 256 threadgroups
// (was 16 and 128) took llama-bench pp128/pp512/pp2048 54.8/152.1/617.0 -> 49.3/128.1/523.6 ms, 8-64 token steps the same
// up to 128 tiles: at a 2048-token ubatch the hc down projections [8192 -> 260] make 80 tiles of 128x64, which ran
// unsplit at 22 TFLOPS (395 us); 3 slices take 241 us (Qwen4-35B-A3B Q8_0, M5 Ultra; prefill +2-3%)
static constexpr int64_t GGML_METAL_MM_SPLITK_MAX_TILES = 128;
static constexpr int64_t GGML_METAL_MM_SPLITK_TG        = 256;
static constexpr int64_t GGML_METAL_MM_SPLITK_MIN_STEPS = 8;

// dst rows and columns of one tensor-path mul_mm tile
static constexpr int64_t GGML_METAL_MM_TILE_M = SZ_SIMDGROUP * N_MM_BLOCK_Y * N_MM_SIMD_GROUP_Y;
static constexpr int64_t GGML_METAL_MM_TILE_N = SZ_SIMDGROUP * N_MM_BLOCK_X * N_MM_SIMD_GROUP_X;

// balanced K slices for a grid of this many output tiles; never more for more tiles
static int64_t ggml_metal_op_mul_mat_splitk_count(int64_t tiles, int64_t steps) {
    const int64_t want = std::min((GGML_METAL_MM_SPLITK_TG + tiles - 1)/tiles, steps/GGML_METAL_MM_SPLITK_MIN_STEPS);

    static const int64_t max_tiles = getenv("GGML_METAL_MM_SPLITK_MAX_TILES") ? atoi(getenv("GGML_METAL_MM_SPLITK_MAX_TILES")) : GGML_METAL_MM_SPLITK_MAX_TILES;

    if (tiles > max_tiles || want < 2) {
        return 1;
    }

    const int64_t per = (steps + want - 1)/want;

    return (steps + per - 1)/per;
}

static int64_t ggml_metal_op_mul_mat_splitk_steps(const ggml_tensor * op) {
    return (op->src[0]->ne[0] + N_MM_NK_TOTAL - 1)/N_MM_NK_TOTAL;
}

// the partial sums need the tensor API, and a Hadamard mat-mul never splits: the FWHT kernels take it
static bool ggml_metal_op_mul_mat_splitk_allowed(const ggml_tensor * op, bool has_tensor) {
    return has_tensor && op->op == GGML_OP_MUL_MAT && op->type == GGML_TYPE_F32 &&
           ggml_get_op_params_i32(op, 1) != GGML_HINT_SRC0_IS_HADAMARD;
}

int ggml_metal_op_mul_mat_splitk(const ggml_tensor * op, bool has_tensor) {
    if (!ggml_metal_op_mul_mat_splitk_allowed(op, has_tensor) || !ggml_metal_op_mul_mat_use_mm(op, true)) {
        return 1;
    }

    const int64_t tiles = ((op->ne[1] + GGML_METAL_MM_TILE_N - 1)/GGML_METAL_MM_TILE_N) *
                          ((op->ne[0] + GGML_METAL_MM_TILE_M - 1)/GGML_METAL_MM_TILE_M) * op->ne[2] * op->ne[3];

    return (int) ggml_metal_op_mul_mat_splitk_count(tiles, ggml_metal_op_mul_mat_splitk_steps(op));
}

// the most bytes of partial sums of any column count up to the op's (batch 1: the most slices), so the allocation of a
// later graph with fewer tokens never grows past the reserved one. the slices shrink as the column tiles grow, and past
// GGML_METAL_MM_SPLITK_MAX_TILES tiles there are none, so a large ubatch reserves for its largest column count that splits
size_t ggml_metal_op_mul_mat_extra_splitk(const ggml_tensor * op, bool has_tensor) {
    if (!ggml_metal_op_mul_mat_splitk_allowed(op, has_tensor)) {
        return 0;
    }

    const int64_t tiles_m = (op->ne[0] + GGML_METAL_MM_TILE_M - 1)/GGML_METAL_MM_TILE_M;
    const int64_t tiles_n = (op->ne[1] + GGML_METAL_MM_TILE_N - 1)/GGML_METAL_MM_TILE_N;
    const int64_t steps   = ggml_metal_op_mul_mat_splitk_steps(op);

    // bytes of dst per column
    const size_t col_bytes = ggml_nbytes(op)/op->ne[1];

    size_t res = 0;
    for (int64_t tn = 1; tn <= tiles_n && tiles_m*tn <= GGML_METAL_MM_SPLITK_MAX_TILES; ++tn) {
        const int64_t nsplit = ggml_metal_op_mul_mat_splitk_count(tiles_m*tn, steps);
        if (nsplit > 1) {
            res = std::max(res, (size_t) nsplit*col_bytes*(size_t) std::min<int64_t>(op->ne[1], tn*GGML_METAL_MM_TILE_N));
        }
    }

    return res;
}

// a split-K mat-mul writes its per-slice partial sums after dst (see get_alloc_size)
static ggml_metal_buffer_id ggml_metal_op_mul_mat_mm_out(const ggml_tensor * op, int nsplit) {
    ggml_metal_buffer_id res = ggml_metal_get_buffer_id(op);

    if (nsplit > 1) {
        res.offs += GGML_PAD(ggml_nbytes(op), 256);
    }

    return res;
}

static void ggml_metal_op_mul_mat_splitk_reduce(ggml_metal_op_t ctx, const ggml_tensor * op, int nsplit) {
    ggml_metal_kargs_mul_mm_splitk_reduce args = {
        /*.nsplit =*/ nsplit,
        /*.ne     =*/ op->ne[0]*op->ne[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_mul_mm_splitk_reduce(ctx->lib);

    const int nth = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_memory_barrier(ctx->enc);

    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_op_mul_mat_mm_out(op, nsplit), 1);
    ggml_metal_encoder_set_buffer  (ctx->enc, ggml_metal_get_buffer_id(op),             2);

    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((args.ne + nth - 1)/nth), (int) (op->ne[2]*op->ne[3]), 1, nth, 1, 1);
}

// MUL_MAT(f32 [K, 1]) + UNARY(sigmoid) + MUL + ADD, see GGML_METAL_FUSION_SHEXP_GATE
static int ggml_metal_op_shexp_gate(ggml_metal_op_t ctx, int idx, int n_fuse) {
    const ggml_tensor * mm  = ctx->node(idx);
    const ggml_tensor * sig = ctx->node(idx + 1);
    const ggml_tensor * mul = ctx->node(idx + 2);
    const ggml_tensor * add = ctx->node(idx + 3);

    const ggml_tensor * sh  = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * moe = add->src[0] == mul ? add->src[1] : add->src[0];

    ggml_metal_kargs_shexp_gate args = {
        /*.K    =*/ (int32_t) mm->src[0]->ne[0],
        /*.N    =*/ (int32_t) add->ne[0],
        /*.nbx1 =*/ mm->src[1]->nb[1],
        /*.nbs1 =*/ sh->nb[1],
        /*.nbm1 =*/ moe->nb[1],
        /*.nb1  =*/ add->nb[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_shexp_gate(ctx->lib);

    const int    nth  = GGML_METAL_SHEXP_GATE_NTH;
    const size_t smem = GGML_PAD(GGML_METAL_SHEXP_GATE_NSG*sizeof(float), 16);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sh),         3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(moe),        4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),        5);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, add->ne[1], 1, 1, nth, 1, 1);

    return n_fuse;
}

// a src1 precision request (ggml_prec_set_src, [TAG_GGML_PREC]) names the lowest precision src1 may be converted to:
// a mat-mul path that converts src1 to prec runs only without a request or with one that allows it
static bool ggml_metal_op_src1_prec_allows(const ggml_tensor * op, enum ggml_prec prec) {
    const enum ggml_prec req = ggml_prec_get_src(op, 1);
    return req == GGML_PREC_UNDEFINED || req >= prec;
}

// q8_0 MUL_MAT of 16-64 src1 rows on the matrix units (kernel_mul_mm_mpp), where it beats the few-row MMA kernels: from 32
// rows, and from 16 rows for 4096 or more src0 rows. M5 Ultra, Qwen4-35B-A3B's projections (us, few-row MMA -> mpp):
// [2048 -> 12288] 16/32/64 rows 41.5/77.2/148.3 -> 31.9/46.8/81.5, [2048 -> 8192] 29.5/53.4/101.0 -> 22.8/28.2/49.2,
// [4096 -> 2048] 32/64 rows 30.2/60.7 -> 26.1/38.3. Narrower matrices make too few threadgroups and lose (in the model at
// 32 rows [8192 -> 260] 22.9 -> 47.1, [2048 -> 1024] 13 -> 24), so they keep the MMA kernels. GGML_METAL_MPP_DENSE=0 turns it off
static bool ggml_metal_op_mul_mat_use_mpp(const ggml_metal_device_props * props, const ggml_tensor * op) {
    static const bool enabled = getenv("GGML_METAL_MPP_DENSE") == nullptr || atoi(getenv("GGML_METAL_MPP_DENSE")) != 0;

    // takes src1 as half: a src1 precision request (ggml_prec_set_src) below that keeps the other kernels
    if (!ggml_metal_op_src1_prec_allows(op, GGML_PREC_F16)) {
        return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    const int64_t n = src1->ne[1];

    return enabled && props->has_tensor_mmid && src0->type == GGML_TYPE_Q8_0 && !ggml_metal_tensor_is_r32(src0) &&
        src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && n <= 64 && src0->ne[1] >= 2048 &&
        (n >= 32 || (n >= 16 && src0->ne[1] >= 4096)) &&
        src0->ne[0] % 32 == 0 && src0->nb[0] == ggml_type_size(src0->type) && src0->ne[2] == 1 && src0->ne[3] == 1 &&
        src1->ne[2] == 1 && src1->ne[3] == 1 && src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 &&
        ggml_is_contiguous(op) && ggml_get_op_params_i32(op, 1) != GGML_HINT_SRC0_IS_HADAMARD;
}

static int ggml_metal_op_mul_mat_mpp(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // the store adds the residual when the table fuses the ADD after this mat-mul, as the MMA store does
    const int  n_fuse   = ggml_metal_op_try_fusion(ctx, idx, GGML_METAL_FUSION_MUL_MAT_ADD);
    const bool fuse_add = n_fuse > 1;

    const ggml_tensor * dst = op;
    const ggml_tensor * res = op;
    if (fuse_add) {
        dst = ctx->node(idx + n_fuse - 1);
        res = dst->src[0] == op ? dst->src[1] : dst->src[0];
    }

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    // GGML_METAL_DENSE_NCT (token tiles of 16 a threadgroup: 1, 2, 4) and GGML_METAL_DENSE_NSG (simdgroups) override the
    // choice; other values are ignored
    static const int nct_env = [] {
        const int v = getenv("GGML_METAL_DENSE_NCT") ? atoi(getenv("GGML_METAL_DENSE_NCT")) : 0;
        return v == 1 || v == 2 || v == 4 ? v : 0;
    }();
    static const int nsg_env = getenv("GGML_METAL_DENSE_NSG") ? atoi(getenv("GGML_METAL_DENSE_NSG")) : 0;

    // about 1536 simdgroups in flight: a second token tile per threadgroup past 1024 threadgroups, then the fewest simdgroups
    // (2, 4, 8) that reach it (the best of the nct/nsg sweep at every shape above)
    const int64_t tiles_r = (ne01 + 31)/32;

    int     nct = 1;
    int64_t tgs = tiles_r*((ne11 + 15)/16);
    if (tgs > 1024) {
        nct = 2;
        tgs = tiles_r*((ne11 + 31)/32);
    }

    int nsg = 2;
    while (nsg < 8 && tgs*nsg < 1536) {
        nsg *= 2;
    }

    if (nct_env > 0) {
        nct = nct_env;
    }
    if (nsg_env > 0) {
        nsg = nsg_env;
    }

    ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline_mul_mm_mpp(lib, nct, fuse_add);

    // the parts of K of simdgroups 1.. for one token tile (32 rows x 16 tokens) in threadgroup memory
    const auto smem = [](int n) { return (size_t) (n - 1)*32*16*sizeof(float); };

    const size_t smem_max = ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size;
    while (nsg > 1 && (ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < nsg*32 || smem(nsg) > smem_max)) {
        nsg /= 2;
    }

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ 1,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ 1,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ 1,
        /*.r3    =*/ 1,
        /*.nei0  =*/ 0,
        /*.nei1  =*/ 0,
        /*.nbi1  =*/ 0,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),        3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(res),        4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, std::max<size_t>(16, smem(nsg)), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 31)/32, (ne11 + 16*nct - 1)/(16*nct), 1, 32, nsg, 1);

    return n_fuse;
}

// skinny mat-muls on the matrix units (kernel_mul_mm_sk): bf16 or q8_0 src0 of at most GGML_METAL_SK_MAXN rows (default 1024)
// times up to 64 f32 src1 rows (see ggml_metal_op_mul_mat_use_sk), the layout of Splash's matrix tile. The few-row MMA
// kernels run these at ~6-8 TFLOPS and the tensor-path mul_mm makes one or two threadgroups of them. GGML_METAL_SK=0 turns
// it off; GGML_METAL_SK_MINT/_MAXN set the fewest tokens of a long K and the most src0 rows, GGML_METAL_SK_NS forces the K
// slices
static int ggml_metal_sk_env(const char * name, int def) {
    const char * v = getenv(name);
    return v ? atoi(v) : def;
}

// the large q8_0 projections (more src0 rows than GGML_METAL_SK_MAXN), which the skinny tile also runs (see
// ggml_metal_op_mul_mat_use_sk for the token counts): it reads each weight once for all tokens and gets ~1.3-1.6x the work
// of kernel_mul_mm_mpp out of the matrix units (M5 Ultra, weights streamed: [2048 -> 12288] 16/32/64 tokens
// 41.7/55.3/93.4 -> 32.4/41.6/72.2 us, [4096 -> 2048] 32/64 tokens with 2 K slices 27.1/36.9 -> 17.5/26.9; in
// Qwen4-35B-A3B's 32-row DFlash2 verify the target graph 21.84 -> 20.90 ms, the draft 2.34 -> 1.95). GGML_METAL_SK_DENSE=0
// turns it off
static bool ggml_metal_op_mul_mat_sk_dense(const ggml_tensor * op) {
    static const int  maxn  = ggml_metal_sk_env("GGML_METAL_SK_MAXN", 1024);
    static const bool dense = ggml_metal_sk_env("GGML_METAL_SK_DENSE", 1) != 0;

    return dense && (op->src[0]->type == GGML_TYPE_Q8_0 || op->src[0]->type == GGML_TYPE_Q4_0) && op->src[0]->ne[1] > maxn;
}

// q4_0 src0 on the skinny tile (mm_sk_q4_0): GGML_METAL_SK_Q4=0 keeps the other kernels
static bool ggml_metal_op_mul_mat_sk_q4(void) {
    static const bool on = ggml_metal_sk_env("GGML_METAL_SK_Q4", 1) != 0;
    return on;
}

// the shape check, without the token count (the allocation reserves the partial sums for any of them)
static bool ggml_metal_op_mul_mat_sk_shape(const ggml_tensor * op) {
    static const int  maxn    = ggml_metal_sk_env("GGML_METAL_SK_MAXN", 1024);
    static const bool enabled = ggml_metal_sk_env("GGML_METAL_SK", 1) != 0;

    // takes src1 as half: a src1 precision request (ggml_prec_set_src) below that keeps the other kernels
    if (!ggml_metal_op_src1_prec_allows(op, GGML_PREC_F16)) {
        return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    return enabled && (src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_Q8_0 || (src0->type == GGML_TYPE_Q4_0 && ggml_metal_op_mul_mat_sk_q4())) &&
        !ggml_metal_tensor_is_r32(src0) &&
        src1->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && (src0->ne[1] <= maxn || ggml_metal_op_mul_mat_sk_dense(op)) &&
        src0->ne[0] % 32 == 0 && src0->nb[0] == ggml_type_size(src0->type) && src0->nb[1] % 8 == 0 &&
        src0->ne[2] == 1 && src0->ne[3] == 1 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && op->nb[0] == sizeof(float) &&
        ggml_get_op_params_i32(op, 1) != GGML_HINT_SRC0_IS_HADAMARD;
}

// K slices: doubled while the row tiles make fewer than 64 threadgroups (128 for the large q8_0 projections: [4096 ->
// 2048] and [6144 -> 2048] at 32 tokens 20.1 -> 17.5 and 29.9 -> 23.3 us with 2) and a slice keeps 512 K values for each of
// two halves (Splash's matrix law), at most 8
static int ggml_metal_op_mul_mat_sk_nsplit(const ggml_tensor * op) {
    static const int force = ggml_metal_sk_env("GGML_METAL_SK_NS", 0);

    const int64_t tiles = (op->src[0]->ne[1] + 31)/32;
    const int64_t ne00  = op->src[0]->ne[0];
    const int64_t tgs   = ggml_metal_op_mul_mat_sk_dense(op) ? 128 : 64;

    int ns = 1;
    while (ns < 8 && tiles*ns < tgs && ne00/(2*ns) >= 512) {
        ns *= 2;
    }
    if (force > 0) {
        ns = std::min<int64_t>(force, ne00/32);
    }
    // the kernel adds up at most 16 slices
    ns = std::min(ns, 16);

    return tiles <= GGML_METAL_SK_CNT_PER_SLOT ? ns : 1;
}

size_t ggml_metal_op_mul_mat_extra_sk(const ggml_tensor * op, bool has_tensor_mmid) {
    if (!has_tensor_mmid || op->op != GGML_OP_MUL_MAT || !ggml_metal_op_mul_mat_sk_shape(op)) {
        return 0;
    }

    const int ns = ggml_metal_op_mul_mat_sk_nsplit(op);

    // [row tile][slice][token][32 rows]
    return ns > 1 ? (size_t) ns*64*((op->src[0]->ne[1] + 31)/32)*32*sizeof(float) : 0;
}

size_t ggml_metal_op_mul_mat_extra(const ggml_tensor * op, const ggml_metal_device_props * props) {
    return std::max({ ggml_metal_op_mul_mat_extra_splitk(op, props->has_tensor),
            props->has_simdgroup_mm ? ggml_metal_op_mul_mat_extra_splitk_mma(op, props->gpu_family) : 0,
            ggml_metal_op_mul_mat_extra_sk(op, props->has_tensor_mmid) });
}

// the tensor-path mat-muls of 256 tokens or more take their f32 activations as a half copy: on an M5 Ultra's matrix
// units q8_0 x f16 runs [2048 -> 12288] at 2048 tokens at 71.6 TFLOPS against 60.4 with f32 activations, [4096 -> 2048]
// at 63.9 against 56.4. f32 and bf16 weights keep f32 activations (no half kernel for bf16; a router stays exact).
// - weights only: src0 is not a view, so the KV products of attention without flash attention (the K or V cache view
//   times q or the scores) keep f32 activations and reserve no half copy of the scores
// - the copy is made per mat-mul, and |x| > 65504 becomes inf as in any half staging (kernel_mul_mm stages src1 as half
//   in threadgroup memory too). A src1 precision request (ggml_prec_set_src) that F16 does not meet keeps f32
// - kernel_mul_mm_cvt_f16 reads float4: 16-byte aligned rows and start (view_offs; the buffer bases are 32-byte aligned,
//   and view_offs is known when get_alloc_size plans the scratch, unlike the data pointer)
// GGML_METAL_MM_F16_MIN: from this many src1 rows (256), 0 = never
static bool ggml_metal_op_mul_mat_use_f16(const ggml_tensor * op, bool has_tensor) {
    static const int64_t nmin = getenv("GGML_METAL_MM_F16_MIN") ? atoi(getenv("GGML_METAL_MM_F16_MIN")) : 256;

    // takes src1 as half: a src1 precision request (ggml_prec_set_src) below that keeps the other kernels
    if (!ggml_metal_op_src1_prec_allows(op, GGML_PREC_F16)) {
        return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    return nmin > 0 && has_tensor && op->op == GGML_OP_MUL_MAT &&
        src1->type == GGML_TYPE_F32 && src0->type != GGML_TYPE_F32 && src0->type != GGML_TYPE_BF16 && src0->view_src == nullptr &&
        src1->ne[1] >= nmin && src1->nb[0] == sizeof(float) && src1->ne[0] % 4 == 0 && src1->view_offs % 16 == 0 &&
        src1->nb[1] % 16 == 0 && src1->nb[2] % 16 == 0 && src1->nb[3] % 16 == 0 &&
        ggml_get_op_params_i32(op, 1) != GGML_HINT_SRC0_IS_HADAMARD &&
        ggml_metal_op_mul_mat_use_mm(op, true);
}

size_t ggml_metal_op_mul_mat_extra_f16(const ggml_tensor * op, bool has_tensor) {
    if (!ggml_metal_op_mul_mat_use_f16(op, has_tensor)) {
        return 0;
    }

    return GGML_PAD((size_t) ggml_nelements(op->src[1])*sizeof(ggml_fp16_t), 256);
}

// dense q8_0 mat-muls of a prompt on the int8 matrix units (kernel_mul_mm_i8_q8_0): 2D weights in the file layout of an
// even number of blocks a row and a multiple of 128 rows, from GGML_METAL_MM_I8_MIN tokens (256); GGML_METAL_MM_I8=0 keeps
// the half path. The int8 copy of src1 (a byte a value and a float scale per 32) goes where the half copy goes. M5 Ultra,
// Qwen4-35B-A3B at 2048 tokens (per-op profiler, us a call, half -> int8): [2048 -> 12288] 1280 -> 1050, [4096 -> 2048]
// 532 -> 388, [2048 -> 8192] 864 -> 700
// the fewest tokens of an r32 LM head's MUL_MAT on kernel_mul_mm_i8_q8_0_r32 (48). M5 Ultra, [2048 -> 248320], us, r32
// skinny tile -> int8 (the file layout on its own kernels in brackets): 32 tokens 613 -> 617 (744), 48 873 -> 698,
// 64 1189 -> 816 (1233), 128 2453 -> 1577 (2192), 512 8876 -> 5500 (6463), 2048 34564 -> 18902 (20196)
static int64_t ggml_metal_r32_i8_min() {
    static const int64_t v = std::max(1, ggml_metal_sk_env("GGML_METAL_R32_I8_MIN", 48));
    return v;
}

static bool ggml_metal_op_mul_mat_use_i8(const ggml_tensor * op, const ggml_metal_device_props * props) {
    static const bool    on   = ggml_metal_sk_env("GGML_METAL_MM_I8", 1) != 0;
    static const int64_t nmin = ggml_metal_sk_env("GGML_METAL_MM_I8_MIN", 256);

    if (op->op != GGML_OP_MUL_MAT) {
        return false;
    }

    // takes src1 as int8: a src1 precision request (ggml_prec_set_src) below that keeps the other kernels
    if (!ggml_metal_op_src1_prec_allows(op, GGML_PREC_Q8)) {
        return false;
    }

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    // an r32 LM head (whole, not a row view): kernel_mul_mm_i8_q8_0_r32 from GGML_METAL_R32_I8_MIN tokens (48), below
    // which the r32 skinny tile wins (see ggml_metal_op_mul_mat_r32); row views keep the skinny tile at any count
    const bool r32 = ggml_metal_tensor_is_r32(src0);
    if (r32 && (src0->view_src != nullptr || !ggml_metal_mul_mat_r32_head(src0) || src1->ne[1] < ggml_metal_r32_i8_min())) {
        return false;
    }

    if (!on || !props->has_tensor_i8 || src0->type != GGML_TYPE_Q8_0 || (!r32 && src1->ne[1] < nmin)) {
        return false;
    }

    // kernel_moe_i8_in reads the f32 src1 rows in float4 loads: 16-byte aligned rows, also for a view at an offset
    return src0->ne[0] % 64 == 0 && src0->ne[1] % 128 == 0 && src0->ne[2] == 1 && src0->ne[3] == 1 && src0->nb[1] % 4 == 0 &&
        (uintptr_t) src0->data % 4 == 0 && src1->type == GGML_TYPE_F32 && src1->nb[0] == sizeof(float) &&
        src1->nb[1] % 16 == 0 && (uintptr_t) src1->data % 16 == 0 && src1->ne[2] == 1 && src1->ne[3] == 1 &&
        op->type == GGML_TYPE_F32 && op->nb[0] == sizeof(float) && op->nb[1] % 16 == 0;
}

// the int8 rows of src1 (a byte a value) and their float scales (one per 32 values), where the half copy goes
size_t ggml_metal_op_mul_mat_extra_i8(const ggml_tensor * op, const ggml_metal_device_props * props) {
    if (!ggml_metal_op_mul_mat_use_i8(op, props)) {
        return 0;
    }

    const ggml_tensor * src1 = op->src[1];

    return (size_t) GGML_PAD(src1->ne[0]*src1->ne[1], 16) + (size_t) src1->ne[1]*(src1->ne[0]/32)*sizeof(float);
}

// where it wins on the M5 Ultra (test-backend-ops, us, current kernels -> skinny): K of 4096 or more from 9 tokens ([8192 ->
// 260] bf16 16/32/64 tokens 13.5/22.8/28.0 -> 8.3/11.1/18.5; at 4-8 tokens the split few-row MMA of the mixer is as fast);
// K = 2048 only past the bf16 few-row MMA kernels' 48 rows ([2048 -> 64] 32/64 tokens 5.7/17.0 -> 6.1/8.8, q8_0 keeps its own)
static bool ggml_metal_op_mul_mat_use_sk(const ggml_metal_device_props * props, const ggml_tensor * op) {
    static const int mint  = ggml_metal_sk_env("GGML_METAL_SK_MINT", 9);

    // the large q8_0 projections from GGML_METAL_SK_DENSE_MINT tokens (9), those of 4096 rows or more from
    // GGML_METAL_SK_DENSE_MINT_WIDE (5): at 8 tokens [2048 -> 12288] 35.2 -> 33.4 us, [2048 -> 8192] 25.4 -> 23.8, the LM
    // head 567 -> 550, but [4096 -> 2048] 15.3 -> 16.6, which stays on the small-batch mat-vec kernels
    static const int dmint  = ggml_metal_sk_env("GGML_METAL_SK_DENSE_MINT", 9);
    static const int dmintw = ggml_metal_sk_env("GGML_METAL_SK_DENSE_MINT_WIDE", 5);

    const int64_t n = op->src[1]->ne[1];

    // q4_0: GGML_METAL_SK_Q4_MINT tokens (5) at any shape the tile takes
    static const int q4mint = ggml_metal_sk_env("GGML_METAL_SK_Q4_MINT", 5);

    const bool ok_n = op->src[0]->type == GGML_TYPE_Q4_0 ? n >= q4mint :
        ggml_metal_op_mul_mat_sk_dense(op) ? n >= dmint || (n >= dmintw && op->src[0]->ne[1] >= 4096) :
        op->src[0]->ne[0] >= 4096 ? n >= mint : op->src[0]->type == GGML_TYPE_BF16 && n > 48;

    // the kernel reads src1 in float4 loads
    return props->has_tensor_mmid && ok_n && n <= 64 && ggml_metal_op_mul_mat_sk_shape(op) && (uintptr_t) op->src[1]->data % 16 == 0;
}

static int ggml_metal_op_mul_mat_sk(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    const int ne01 = (int) src0->ne[1];
    const int ne11 = (int) src1->ne[1];

    int ns = ggml_metal_op_mul_mat_sk_nsplit(op);
    if (ctx->gdn_cnt.metal == nullptr) {
        ns = 1;
    }

    const int nf  = (ne11 + 15)/16;

    // simdgroups: 8 (MM_SK_NSG); 4 for the large q8_0 projections from 49 tokens (Qwen4-35B-A3B DFlash2 verify steps of 64
    // rows 35.83 -> 35.40 ms) and for those of 12288 rows or more (at 32 tokens [2048 -> 12288] 46.4 -> 44.8 us, the LM head
    // 723 -> 704; the narrower ones lose: [2048 -> 8192] 29.4 -> 30.5, 2 K slices of [4096 -> 2048] 23.0 -> 30.8).
    // GGML_METAL_SK_DENSE_NSG = 4 or 8 forces it
    static const int dense_nsg = ggml_metal_sk_env("GGML_METAL_SK_DENSE_NSG", 0);
    int nsg = 8;
    if (ggml_metal_op_mul_mat_sk_dense(op)) {
        nsg = dense_nsg == 4 || dense_nsg == 8 ? dense_nsg : nf >= 4 || ne01 >= 12288 ? 4 : 8;
    }

    char base[128];
    char name[160];
    snprintf(base, sizeof(base), "kernel_mul_mm_sk_%s_f%d%s", ggml_type_name(src0->type), nf, nsg == 4 ? "_g4" : "");
    snprintf(name, sizeof(name), "%s_ns%d", base, ns);

    ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
    if (!pipeline.pipeline) {
        ggml_metal_cv_t cv = ggml_metal_cv_init();
        ggml_metal_cv_set_int16(cv, (int16_t) ns, FC_MUL_MM_SK + 0);
        pipeline = ggml_metal_library_compile_pipeline(lib, base, name, cv);
        ggml_metal_cv_free(cv);
    }

    GGML_ASSERT(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= nsg*32);

    ggml_metal_kargs_mul_mm_sk args = {
        /*.ne00 =*/ (int32_t) src0->ne[0],
        /*.ne01 =*/ ne01,
        /*.nb01 =*/ src0->nb[1],
        /*.ne11 =*/ ne11,
        /*.nb11 =*/ src1->nb[1],
        /*.nb1  =*/ op->nb[1],
        /*.cnt  =*/ ns > 1 ? GGML_METAL_SK_CNT_BASE + ggml_metal_op_cnt_slot(ctx, idx, false)*GGML_METAL_SK_CNT_PER_SLOT : 0,
        /*.s_scale =*/ 1.0f,
        /*.s_bias  =*/ 0.0f,
        /*.n_lo    =*/ 0,
        /*.ld_lo   =*/ 0,
        /*.r32_t0  =*/ 0,
        /*.r32_sh  =*/ 0,
    };

    ggml_metal_buffer_id bid_part = ggml_metal_get_buffer_id(op);
    bid_part.offs += GGML_PAD(ggml_nbytes(op), 256);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src0), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src1), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),   3);
    ggml_metal_encoder_set_buffer  (enc, ns > 1 ? bid_part : ggml_metal_get_buffer_id(op), 4);
    ggml_metal_encoder_set_buffer  (enc, ns > 1 ? ctx->gdn_cnt : ggml_metal_get_buffer_id(op), 5);

    // the simdgroups' sums of a fragment, then the arrival
    ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) nsg*16*32*sizeof(float) + 16, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 31)/32, ns, 1, 32, nsg, 1);

    return 1;
}

// a Q8_0 LM head in the REPACK buffer (ggml_metal_mul_mat_r32_head): the skinny tile on its r32 tiles, in dispatches of at
// most GGML_METAL_R32_CHUNK tokens (48; one K slice: 48 tokens run 873 us in one, 1131 in two of 24, 64 1210 in one, 1188
// in two of 32). M5 Ultra, [2048 -> 248320],
// us at 1/2/4/16/24/32 tokens: 470/555/563/617/697/746 -> 474/479/487/528/576/602. Whole heads from GGML_METAL_R32_I8_MIN
// tokens (48) take kernel_mul_mm_i8_q8_0_r32 instead (ggml_metal_op_mul_mat_use_i8), which reads each tile once per 64
// tokens; row views (the DFlash2 draft vocabulary, at most a draft step's rows) stay here at any count
static int ggml_metal_op_mul_mat_r32(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    GGML_ASSERT(src0->type == GGML_TYPE_Q8_0 && src0->ne[0] % 32 == 0);
    GGML_ASSERT(src1->nb[0] == sizeof(float) && src1->nb[1] % 16 == 0 && op->nb[0] == sizeof(float));

    const int ne01 = (int) src0->ne[1];
    const int ne11 = (int) src1->ne[1];

    // a row view (the DFlash2 draft vocabulary's ranges of the head): the tiles of its rows, from its first's
    ggml_tensor * head = src0->view_src ? src0->view_src : const_cast<ggml_tensor *>(src0);
    const int64_t row_lo = src0->view_src ? (int64_t) (src0->view_offs/src0->nb[1]) : 0;
    GGML_ASSERT(src0->view_offs % src0->nb[1] == 0 && src0->nb[1] == head->nb[1]);
    const int r32_t0 = (int) (row_lo/32);
    const int r32_sh = (int) (row_lo%32);
    const int ntiles = (r32_sh + ne01 + 31)/32;

    // the kernel takes 1 to 4 fragments of 16 tokens (kernel_mul_mm_sk_q8_0_r32_f1 .. f4): GGML_METAL_R32_CHUNK in 1 .. 64
    static const int chunk = [] {
        const int v = ggml_metal_sk_env("GGML_METAL_R32_CHUNK", 48);
        const int c = std::min(64, std::max(1, v));
        if (c != v) {
            GGML_LOG_WARN("ggml_metal_op_mul_mat_r32: GGML_METAL_R32_CHUNK = %d out of 1 .. 64 (4 fragments of 16 tokens), using %d\n", v, c);
        }
        return c;
    }();
    const int nchunk = (ne11 + chunk - 1)/chunk;
    const int per    = (ne11 + nchunk - 1)/nchunk;

    for (int t0 = 0; t0 < ne11; t0 += per) {
        const int nt  = std::min(per, ne11 - t0);
        const int nf  = (nt + 15)/16;
        const int nsg = 4;

        char base[128];
        char name[160];
        snprintf(base, sizeof(base), "kernel_mul_mm_sk_q8_0_r32_f%d_g%d", nf, nsg);
        snprintf(name, sizeof(name), "%s_ns1", base);

        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            ggml_metal_cv_t cv = ggml_metal_cv_init();
            ggml_metal_cv_set_int16(cv, 1, FC_MUL_MM_SK + 0);
            pipeline = ggml_metal_library_compile_pipeline(lib, base, name, cv);
            ggml_metal_cv_free(cv);
        }

        ggml_metal_kargs_mul_mm_sk args = {
            /*.ne00 =*/ (int32_t) src0->ne[0],
            /*.ne01 =*/ ne01,
            /*.nb01 =*/ src0->nb[1],
            /*.ne11 =*/ nt,
            /*.nb11 =*/ src1->nb[1],
            /*.nb1  =*/ op->nb[1],
            /*.cnt  =*/ 0,
            /*.s_scale =*/ 1.0f,
            /*.s_bias  =*/ 0.0f,
            /*.n_lo    =*/ 0,
            /*.ld_lo   =*/ 0,
            /*.r32_t0  =*/ r32_t0,
            /*.r32_sh  =*/ r32_sh,
        };

        ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(src1);
        ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);
        bid_src1.offs += (size_t) t0*src1->nb[1];
        bid_dst.offs  += (size_t) t0*op->nb[1];

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(head), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  4);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, (size_t) nsg*16*32*sizeof(float) + 16, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, ntiles, 1, 1, 32, nsg, 1);
    }

    return 1;
}

static int ggml_metal_op_mul_mat_i8(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    const ggml_tensor * src0 = op->src[0];
    const ggml_tensor * src1 = op->src[1];

    const int32_t ne00 = (int32_t) src0->ne[0];
    const int32_t ne01 = (int32_t) src0->ne[1];
    const int32_t ne11 = (int32_t) src1->ne[1];

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(src0);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(src1);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    // the int8 rows and their scales where the half copy of src1 goes (see ggml_metal_op_mul_mat_use_f16)
    ggml_metal_buffer_id bid_q = bid_dst;
    bid_q.offs += GGML_PAD(ggml_nbytes(op), 256) + GGML_PAD(ggml_metal_op_mul_mat_extra(op, props_dev), 256);

    ggml_metal_buffer_id bid_qs = bid_q;
    bid_qs.offs += GGML_PAD((size_t) ne11*ne00, 16);

    {
        ggml_metal_kargs_moe_i8_in args = {
            /*.ne10 =*/ ne00,
            /*.nb12 =*/ src1->nb[1],
        };

        auto pipeline = ggml_metal_library_get_pipeline(lib, "kernel_moe_i8_in");
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_moe_i8_in", "kernel_moe_i8_in", nullptr);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_q,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_qs,   3);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne00 + 2047)/2048, ne11, 1, 256, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    {
        ggml_metal_kargs_mul_mm_i8 args = {
            /*.ne00 =*/ ne00,
            /*.nkb  =*/ ne00/32,
            /*.ne01 =*/ ne01,
            /*.ne1  =*/ ne11,
            /*.nb01 =*/ src0->nb[1],
            /*.nb1  =*/ op->nb[1],
        };

        const char * kname = ggml_metal_tensor_is_r32(src0) ? "kernel_mul_mm_i8_q8_0_r32" : "kernel_mul_mm_i8_q8_0";
        auto pipeline = ggml_metal_library_get_pipeline(lib, kname);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, kname, kname, nullptr);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_q,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_qs,   3);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  4);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_METAL_MOE_I8_SMEM, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01/128, (ne11 + GGML_METAL_MOE_I8_NP - 1)/GGML_METAL_MOE_I8_NP, 1, 32, 4, 1);
    }

    return 1;
}

int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {
    if (ggml_metal_tensor_is_r32(ctx->node(idx)->src[0])) {
        // large batches (perplexity, embeddings: logits of every token) on the int8 matrix units
        if (ggml_metal_op_mul_mat_use_i8(ctx->node(idx), ggml_metal_device_get_props(ctx->dev))) {
            return ggml_metal_op_mul_mat_i8(ctx, idx);
        }
        return ggml_metal_op_mul_mat_r32(ctx, idx);
    }

    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MV_GLU) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_mul_mv_glu(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_DEPTH_MIX) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_depth_mix(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SHEXP_GATE) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_shexp_gate(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_HC_MIX) {
            const int n_mix = ggml_metal_op_hc_mix(ctx, idx, n);
            if (n_mix > 0) {
                ctx->count_fusions(fusion);

                return n_mix;
            }
            // no K split: the mat-mul alone, then the tail as GGML_METAL_FUSION_HC_PRE_MM
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    if (ggml_metal_op_mul_mat_use_fwht(op, props_dev->max_theadgroup_memory_size)) {
        return ggml_metal_op_fwht(ctx, idx);
    }

    if (ggml_metal_op_mul_mat_use_i8(op, props_dev)) {
        return ggml_metal_op_mul_mat_i8(ctx, idx);
    }

    if (ggml_metal_op_mul_mat_use_sk(props_dev, op)) {
        return ggml_metal_op_mul_mat_sk(ctx, idx);
    }

    if (ggml_metal_op_mul_mat_use_mpp(props_dev, op)) {
        return ggml_metal_op_mul_mat_mpp(ctx, idx);
    }

    if (props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_use_mma(op)) {
        return ggml_metal_op_mul_mat_mma(ctx, idx);
    }

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 == ne10);

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int16_t r2 = ne12/ne02;
    const int16_t r3 = ne13/ne03;

    // first try to use small-batch mat-mv kernels
    // these should be efficient for BS [2, ~8]
    if (op->src[1]->type == GGML_TYPE_F32 && (ne00%128 == 0) &&
        (
         (
          (
           op->src[0]->type == GGML_TYPE_F32  || // TODO: helper function
           op->src[0]->type == GGML_TYPE_F16  ||
           op->src[0]->type == GGML_TYPE_BF16 ||
           op->src[0]->type == GGML_TYPE_Q1_0 ||
           op->src[0]->type == GGML_TYPE_Q2_0 ||
           op->src[0]->type == GGML_TYPE_PQ2_0 ||
           op->src[0]->type == GGML_TYPE_PTQ1_0 ||
           op->src[0]->type == GGML_TYPE_Q4_0 ||
           op->src[0]->type == GGML_TYPE_Q4_1 ||
           op->src[0]->type == GGML_TYPE_Q5_0 ||
           op->src[0]->type == GGML_TYPE_Q5_1 ||
           op->src[0]->type == GGML_TYPE_Q8_0 ||
           op->src[0]->type == GGML_TYPE_MXFP4 ||
           op->src[0]->type == GGML_TYPE_IQ4_NL ||
           false) && (ne11 >= 2 && ne11 <= 8)
         ) ||
         (
          (
           op->src[0]->type == GGML_TYPE_Q4_K ||
           op->src[0]->type == GGML_TYPE_Q5_K ||
           op->src[0]->type == GGML_TYPE_Q6_K ||
           op->src[0]->type == GGML_TYPE_Q2_K ||
           op->src[0]->type == GGML_TYPE_Q3_K ||
           false) && (ne11 >= 4 && ne11 <= 8)
         )
        )
       ) {
        // TODO: determine the optimal parameters based on grid utilization
        //       I still don't know why we should not always use the maximum available threads:
        //
        //       nsg = pipeline.maxTotalThreadsPerThreadgroup / 32
        //
        //       my current hypothesis is that the work grid is not evenly divisible for different nsg
        //       values and there can be some tail effects when nsg is high. need to confirm this
        //
        const int nsg    = 2;                 // num simdgroups per threadgroup

        // num threads along row per simdgroup
        int16_t nxpsg = 0;
        if (ne00 % 256 == 0 && ne11 < 3) {
            nxpsg = 16;
        } else if (ne00 % 128 == 0) {
            nxpsg = 8;
        } else {
            nxpsg = 4;
        }

        const int16_t nypsg  = 32/nxpsg;          // num threads along col per simdgroup (i.e. a simdgroup processes that many src0 rows at a time)
        const int16_t r0ptg  = nypsg*nsg;         // num src0 rows per threadgroup
              int16_t r1ptg  = 4;                 // num src1 rows per threadgroup

        // note: not sure how optimal are those across all different hardware. there might be something cleverer
        switch (ne11) {
            case 2:
                r1ptg = 2; break;
            case 3:
            case 6:
                r1ptg = 3; break;
            case 4:
            case 7:
            case 8:
                r1ptg = 4; break;
            case 5:
                r1ptg = 5; break;
            default:
                GGML_ABORT("unsupported ne11");
        };

        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_ext(lib, op, nsg, nxpsg, r1ptg);

        ggml_metal_kargs_mul_mv_ext args = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne10  =*/ ne10,
            /*.ne11  =*/ ne11,
            /*.ne12  =*/ ne12,
            /*.nb10  =*/ nb10,
            /*.nb11  =*/ nb11,
            /*.nb12  =*/ nb12,
            /*.nb13  =*/ nb13,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.r2    =*/ r2,
            /*.r3    =*/ r3,
            /*.nei0  =*/ 0,
            /*.nei1  =*/ 0,
            /*.nbi1  =*/ 0,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + r0ptg - 1)/r0ptg), ((ne11 + r1ptg - 1)/r1ptg), ne12*ne13, 32, nsg, 1);
    } else if (ggml_metal_op_mul_mat_use_mm(op, props_dev->has_simdgroup_mm)) {
        //GGML_LOG_INFO("matrix: ne00 = %6d, ne01 = %6d, ne02 = %6d, ne11 = %6d, ne12 = %6d\n", ne00, ne01, ne02, ne11, ne12);

        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

        const int nsplit = ggml_metal_op_mul_mat_splitk(op, props_dev->has_tensor);

        // f32 activations of a large batch as a half copy after dst's scratch (see ggml_metal_op_mul_mat_use_f16)
        const bool f16 = ggml_metal_op_mul_mat_use_f16(op, props_dev->has_tensor);

        ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);

        uint64_t nb10_b = nb10;
        uint64_t nb11_b = nb11;
        uint64_t nb12_b = nb12;
        uint64_t nb13_b = nb13;

        if (f16) {
            ggml_metal_buffer_id bid_f16 = ggml_metal_get_buffer_id(op);
            bid_f16.offs += GGML_PAD(ggml_nbytes(op), 256) + GGML_PAD(ggml_metal_op_mul_mat_extra(op, props_dev), 256);

            ggml_metal_kargs_mul_mm_cvt_f16 args_c = {
                /*.ne10 =*/ ne10,
                /*.ne11 =*/ ne11,
                /*.ne12 =*/ ne12,
                /*.nb11 =*/ nb11,
                /*.nb12 =*/ nb12,
                /*.nb13 =*/ nb13,
            };

            auto pipeline_c = ggml_metal_library_get_pipeline_mul_mm_cvt_f16(lib);

            ggml_metal_encoder_set_pipeline(enc, pipeline_c);
            ggml_metal_encoder_set_bytes   (enc, &args_c, sizeof(args_c), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_f16,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne11, ne12, ne13, std::min(256, ne10/4), 1, 1);

            ggml_metal_op_concurrency_reset(ctx);

            bid_src1 = bid_f16;

            nb10_b = sizeof(ggml_fp16_t);
            nb11_b = nb10_b*ne10;
            nb12_b = nb11_b*ne11;
            nb13_b = nb12_b*ne12;
        }

        auto pipeline = ggml_metal_library_get_pipeline_mul_mm_t1(lib, op, nsplit, f16 ? GGML_TYPE_F16 : op->src[1]->type);

        ggml_metal_kargs_mul_mm args = {
            /*.ne00 =*/ ne00,
            /*.ne02 =*/ ne02,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.ne12 =*/ ne12,
            /*.nb10 =*/ nb10_b,
            /*.nb11 =*/ nb11_b,
            /*.nb12 =*/ nb12_b,
            /*.nb13 =*/ nb13_b,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.r2   =*/ r2,
            /*.r3   =*/ r3,
            /*.nsplit =*/ (int16_t) nsplit,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_op_mul_mat_mm_out(op, nsplit), 3);

        const size_t smem = pipeline.smem;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + nr1 - 1) / nr1), ((ne01 + nr0 - 1) / nr0), ne12 * ne13 * nsplit, 32, nsg, 1);

        if (nsplit > 1) {
            ggml_metal_op_mul_mat_splitk_reduce(ctx, op, nsplit);

            if (ctx->debug_graph > 0) {
                GGML_LOG_DEBUG("%s: split K: %s into %d slices\n", __func__, ggml_get_name(op), nsplit);
            }
        }
    } else {
        return ggml_metal_op_mul_mat_mv(ctx, idx);
    }

    return 1;
}

// upper bound on the number of entry tiles emitted by kernel_mul_mm_id_map0: the full tiles
// over all entries plus at most one partial tile per expert
// tiles of up to ntile entries of the expert-sorted list of kernel_mul_mm_id_map0
static int64_t ggml_metal_op_mul_mat_id_max_tiles(const ggml_tensor * op, int64_t ntile = 32) {
    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    const int64_t n_rows = ne20*ne21;
    const int64_t tiles  = (n_rows + ntile - 1)/ntile + (ne02 < n_rows ? ne02 : n_rows) - 1;

    return n_rows < tiles ? n_rows : tiles;
}

size_t ggml_metal_op_mul_mat_id_extra_tpe(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_MUL_MAT_ID_X);

    // row map of kernel_mul_mm_id: total tile count + one
    // (expert, first entry, valid rows) descriptor per tile; the sorted grouped kernel has the smaller tiles
    // (kernel_moe_sp sorts into the same 16-entry tiles below the sorted minimum, see ggml_metal_op_moe_sp)
    const int64_t max_tiles = ggml_metal_op_mul_mat_id_use_srt(op) || ggml_metal_op_moe_sp_gate_ok(op) ?
        ggml_metal_op_mul_mat_id_max_tiles(op, GGML_METAL_MMID_SRT_NTILE) : ggml_metal_op_mul_mat_id_max_tiles(op);

    // then the indirect grids of the sorted passes and of kernel_moe_sp_ch (see kernel_mul_mm_id_map0)
    return ggml_type_size(GGML_TYPE_I32)*(1 + 3*max_tiles + 9);
}

// a broadcast src1 (one row a token) of a repacked expert (any tile type): its rows as half, 16-byte aligned after the tile list
size_t ggml_metal_op_mul_mat_id_extra_in_half(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_MUL_MAT_ID_X);

    // kernel_mul_mm_id_in_half reads the rows in float4 loads: 16-byte aligned rows, also for a view at an offset
    const ggml_tensor * src1 = op->src[1];
    if (!ggml_metal_tensor_is_r32(op->src[0]) || src1->type != GGML_TYPE_F32 || src1->ne[1] != 1 || src1->ne[0] % 4 != 0 ||
        src1->nb[0] != sizeof(float) || src1->nb[2] % 16 != 0 || (uintptr_t) src1->data % 16 != 0) {
        return 0;
    }

    return 16 + sizeof(uint16_t)*src1->ne[0]*src1->ne[2];
}

size_t ggml_metal_op_mul_mat_id_extra_ids(const ggml_tensor * op) {
    assert(op->op == GGML_OP_MUL_MAT_ID || op->op == GGML_OP_MUL_MAT_ID_X);

    const int64_t ne02 = op->src[0]->ne[2]; // n_expert
    const int64_t ne20 = op->src[2]->ne[0]; // n_expert_used
    const int64_t ne21 = op->src[2]->ne[1]; // n_token

    // one entry per (expert used, token) pair of ids plus one padding slot per expert (see kernel_mul_mm_id_map0),
    // then the scratch of the whole-GPU map: a counter per expert and the rank of every entry
    // (see kernel_mul_mm_id_map_count)
    return ggml_type_size(GGML_TYPE_I32)*(ne20*ne21 + ne02) + ggml_type_size(GGML_TYPE_I32)*(ne02 + ne20*ne21);
}

// MUL_MAT_ID with the routing-weight MUL applied in the mat-vec epilogue (see GGML_METAL_FUSION_MUL_MV_ID_MUL)
static int ggml_metal_op_mul_mv_id_mul(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_tensor * mm  = ctx->node(idx);
    ggml_tensor * mul = ctx->node(idx + n_fuse - 1);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(!ggml_metal_op_mul_mat_id_use_mm(mm, ggml_metal_device_get_props(ctx->dev)->has_simdgroup_mm));

    const ggml_tensor * src0  = mm->src[0];
    const ggml_tensor * src1  = mm->src[1];
    const ggml_tensor * ids   = mm->src[2];
    const ggml_tensor * scale = mul->src[0] == mm ? mul->src[1] : mul->src[0];

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id(lib, mm, 1);

    const int nr0 = pipeline.nr0;
    const int nr1 = pipeline.nr1;
    const int nsg = pipeline.nsg;
    const size_t smem = pipeline.smem;

    // the K-split kernels write nr0 rows per simdgroup (the tile mat-vec 32/nsg of its tile), the others nr0 per threadgroup
    const enum ggml_type t = src0->type;
    const int32_t scale_grouped = ggml_metal_tensor_is_r32(src0) ||
        !(t == GGML_TYPE_F32 || t == GGML_TYPE_F16 || t == GGML_TYPE_BF16 || (t == GGML_TYPE_Q8_0 && !ggml_metal_mul_mv_id_q8_0_rows(mm)));

    ggml_metal_kargs_mul_mv_id args = {
        /*.nei0          =*/ (int32_t) ids->ne[0],
        /*.nei1          =*/ (int32_t) ids->ne[1],
        /*.nbi1          =*/ ids->nb[1],
        /*.ne00          =*/ (int32_t) src0->ne[0],
        /*.ne01          =*/ (int32_t) src0->ne[1],
        /*.ne02          =*/ (int32_t) src0->ne[2],
        /*.nb00          =*/ src0->nb[0],
        /*.nb01          =*/ src0->nb[1],
        /*.nb02          =*/ src0->nb[2],
        /*.ne10          =*/ (int32_t) src1->ne[0],
        /*.ne11          =*/ (int32_t) src1->ne[1],
        /*.ne12          =*/ (int32_t) src1->ne[2],
        /*.ne13          =*/ (int32_t) src1->ne[3],
        /*.nb10          =*/ src1->nb[0],
        /*.nb11          =*/ src1->nb[1],
        /*.nb12          =*/ src1->nb[2],
        /*.ne0           =*/ (int32_t) mul->ne[0],
        /*.ne1           =*/ (int32_t) mul->ne[1],
        /*.nb1           =*/ mul->nb[1],
        /*.nr0           =*/ nr0,
        /*.scale_grouped =*/ scale_grouped,
        /*.nes0          =*/ (int32_t) scale->ne[0],
        /*.nes1          =*/ (int32_t) scale->ne[1],
        /*.nes2          =*/ (int32_t) scale->ne[2],
        /*.nbs0          =*/ scale->nb[0],
        /*.nbs1          =*/ scale->nb[1],
        /*.nbs2          =*/ scale->nb[2],
    };

    if (ggml_is_quantized(src0->type)) {
        GGML_ASSERT(src0->ne[0] >= (int64_t) nsg*nr0);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src0),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src1),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul),   3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),   4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(scale), 5);

    const int64_t _ne1  = 1;
    const int64_t ne01  = src0->ne[1];
    const int64_t ne123 = ids->ne[0] * ids->ne[1];

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    // pairs x . x row blocks, see kernel_mul_mv_id
    if (scale_grouped == 0) {
        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ne123, (int) ((_ne1 + nr1 - 1)/nr1), (int) ((ne01 + nr0 - 1)/nr0), 32, nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, (int) ne123, (int) ((_ne1 + nr1 - 1)/nr1), (int) ((ne01 + nr0*nsg - 1)/(nr0*nsg)), 32, nsg, 1);
    }

    return n_fuse;
}

// MUL_MAT_ID of a few tokens on the few-row MMA kernels: the (token, slot) pairs that selected an expert are the src1
// columns of one threadgroup per row tile (see mmid_grp), so a selected expert is read once per 8*rt pairs, not per pair
static int ggml_metal_op_mul_mat_id_mma(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mv_mma_id(lib, op);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ 1,
        /*.r3    =*/ 1,
        /*.nei0  =*/ ne20,
        /*.nei1  =*/ ne21,
        /*.nbi1  =*/ nb21,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    // one threadgroup per row tile and (token, slot) pair; only the first pair of each group computes
    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + pipeline.nr0 - 1)/pipeline.nr0, 1, ne20*ne21, 32, pipeline.nsg, 1);

    return 1;
}

// MUL_MAT_ID of a few tokens on the matrix units, grouped by expert (see kernel_mul_mm_id_grp)
static int ggml_metal_op_mul_mat_id_grp(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_grp(lib, op, false, false, 1, 0, 0);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ 1,
        /*.r3    =*/ 1,
        /*.nei0  =*/ ne20,
        /*.nei1  =*/ ne21,
        /*.nbi1  =*/ nb21,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 5); // unused
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 6); // unused
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 7); // unused (glu)

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    // one threadgroup per 32 rows and (token, slot) pair; only the first pair of each group computes
    ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + pipeline.nr0 - 1)/pipeline.nr0, 1, ne20*ne21, 32, pipeline.nsg, 1);

    return 1;
}

// the ids of an argsort's top k (the MoE routing) are never -1: no row of a skipped slot needs zeroing. Only the graph's
// structure counts: ids that pass through a graph input (such as qwen4exp's shared expert slot, a CONCAT of the top k
// and an input column) keep the zeroing, which costs nothing measurable (M5 Ultra, Qwen4-35B-A3B Q8_0, llama-bench
// pp16/32/64 with it forced on every pass: 17.91/22.76/30.12 vs 17.92-18.13/22.74-22.88/30.08-30.22 ms)
static bool ggml_metal_op_mmid_ids_all_valid(const ggml_tensor * ids) {
    const ggml_tensor * base = ids->view_src ? ids->view_src : ids;
    if (base->op == GGML_OP_CONCAT && base->src[0] && base->src[1]) {
        return ggml_metal_op_mmid_ids_all_valid(base->src[0]) && ggml_metal_op_mmid_ids_all_valid(base->src[1]);
    }
    return base->op == GGML_OP_ARGSORT || base->op == GGML_OP_TOP_K;
}

// the sorted passes: R row tiles of 32 a threadgroup and its simdgroups (GGML_METAL_MMID_R_GU/_NSG_GU for the gate/up pass,
// _DN for the others; 0 = the default: 2 gate/up row tiles of repacked q8_0, else 1), and grids sized by the live tile count that the sort writes
// (GGML_METAL_MMID_INDIRECT=0: the tile bound, the threadgroups past the live tiles exit)
struct ggml_metal_mmid_srt_cfg {
    int r   = 1;
    int nsg = 0;
};

static ggml_metal_mmid_srt_cfg ggml_metal_op_mmid_srt_cfg(const ggml_tensor * op, bool gate_up) {
    static const int r_gu   = getenv("GGML_METAL_MMID_R_GU")   ? atoi(getenv("GGML_METAL_MMID_R_GU"))   : 0;
    static const int nsg_gu = getenv("GGML_METAL_MMID_NSG_GU") ? atoi(getenv("GGML_METAL_MMID_NSG_GU")) : 0;
    static const int r_dn   = getenv("GGML_METAL_MMID_R_DN")   ? atoi(getenv("GGML_METAL_MMID_R_DN"))   : 1;
    static const int nsg_dn = getenv("GGML_METAL_MMID_NSG_DN") ? atoi(getenv("GGML_METAL_MMID_NSG_DN")) : 0;

    ggml_metal_mmid_srt_cfg res;
    // the repacked q8_0 gate/up pass takes 2 row tiles a threadgroup (llama-bench 16/32/64-token steps -0.5/-0.4/-1.0%)
    res.r   = gate_up ? (r_gu > 0 ? r_gu : ggml_metal_tensor_is_r32(op->src[0]) ? 2 : 1) : r_dn;
    res.nsg = gate_up ? nsg_gu : nsg_dn;

    const int64_t tiles = op->src[0]->ne[1]/32;
    if (res.r < 1 || op->src[0]->ne[1] % 32 != 0 || tiles % res.r != 0) {
        res.r = 1;
    }

    return res;
}

// GGML_METAL_FUSION_MOE_SRT: the GLU output as half rows (the down pass, its only reader, reads them as half) for the repacked
// q8_0 passes; GGML_METAL_MMID_GLU_HALF=0 keeps f32
static bool ggml_metal_op_mmid_glu_half(const ggml_tensor * down) {
    static const bool res = getenv("GGML_METAL_MMID_GLU_HALF") == nullptr || atoi(getenv("GGML_METAL_MMID_GLU_HALF")) != 0;
    return res && ggml_metal_tensor_is_r32(down->src[0]);
}

static bool ggml_metal_op_mmid_indirect() {
    static const bool res = getenv("GGML_METAL_MMID_INDIRECT") == nullptr || atoi(getenv("GGML_METAL_MMID_INDIRECT")) != 0;
    return res;
}

// MUL_MAT_ID of tens of tokens on the matrix units: kernel_mul_mm_id_map0 sorts the (token, slot) pairs by expert into
// tiles of up to 16, then the sorted grouped kernel runs a threadgroup per 32 rows and tile. With tiles, the pairs were
// sorted already for the same ids (GGML_METAL_FUSION_MOE_SRT: the gate/up pass), and *tiles holds their tile list
// the expert-sorted entry list of a MUL_MAT_ID and its (expert, first entry, rows) tiles of ntile entries, with the
// indirect grids of the sorted passes when ig_x0 > 0: one threadgroup scans all the ids (kernel_mul_mm_id_map0) below
// GGML_METAL_MMID_MAP_GPU_MIN tokens (256), the whole GPU in four passes from there (at 2048 tokens of 8 experts the
// single threadgroup took ~0.5 ms a call; an M3 Ultra's llama-bench pp2048 of Qwen4-35B-A3B Q8_0 goes from 2136 to 2240 t/s
// at ub 2048, 1787 to 1835 at ub 512)
static void ggml_metal_op_mul_mat_id_map(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_buffer_id bid_src2,
        ggml_metal_buffer_id bid_tpe, ggml_metal_buffer_id bid_ids, int ntile, int32_t ig_off, int32_t ig_x0, int32_t ig_x1,
        int32_t ig_ch = 0, int32_t ch_off = 0, int32_t ch_words = 0) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    const int32_t  ne02 = (int32_t) op->src[0]->ne[2]; // n_expert
    const int32_t  ne10 = (int32_t) op->src[1]->ne[0];
    const int32_t  ne11 = (int32_t) op->src[1]->ne[1];
    const uint64_t nb11 = op->src[1]->nb[1];
    const uint64_t nb12 = op->src[1]->nb[2];
    const int32_t  ne20 = (int32_t) op->src[2]->ne[0]; // n_expert_used
    const int32_t  ne21 = (int32_t) op->src[2]->ne[1]; // n_tokens
    const uint64_t nb21 = op->src[2]->nb[1];

    if (ne21 >= ggml_metal_op_mmid_map_gpu_min()) {
        GGML_ASSERT(ig_ch == 0 && "kernel_moe_sp_ch takes the one-threadgroup map");
        ggml_metal_kargs_mul_mm_id_map args = {
            /*.ne02   =*/ ne02,
            /*.ne20   =*/ ne20,
            /*.ne21   =*/ ne21,
            /*.nb21   =*/ nb21,
            /*.ig_off =*/ ig_off,
            /*.ig_x0  =*/ ig_x0,
            /*.ig_x1  =*/ ig_x1,
        };

        ggml_metal_buffer_id bid_cnt = bid_ids;
        bid_cnt.offs += ggml_type_size(GGML_TYPE_I32)*(ne20*ne21 + ne02);

        ggml_metal_buffer_id bid_rank = bid_cnt;
        bid_rank.offs += ggml_type_size(GGML_TYPE_I32)*ne02;

        const int n_ent = ne20*ne21;
        const int nth   = 256;
        const int ntg   = (n_ent + nth - 1)/nth;

        auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map(lib, "zero", ntile);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_cnt, 1);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map(lib, "count", ntile);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_cnt,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_rank, 3);
        ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map(lib, "tiles", ntile);

        GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_cnt, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tpe, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(2*ne02*sizeof(uint32_t), 16), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map(lib, "scatter", ntile);
        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_cnt,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_rank, 3);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
        ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);
    } else {
        ggml_metal_kargs_mul_mm_id_map0 args = {
            ne10,
            ne11, // n_expert_used (bcast)
            nb11,
            nb12,
            ne21, // n_tokens
            ne20, // n_expert_used
            nb21,
            /*.ig_off   =*/ ig_off,
            /*.ig_x0    =*/ ig_x0,
            /*.ig_x1    =*/ ig_x1,
            /*.ig_ch    =*/ ig_ch,
            /*.ch_off   =*/ ch_off,
            /*.ch_words =*/ ch_words,
        };

        auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_map0(lib, ne02, ne20, ntile);

        GGML_ASSERT(ne02 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(pipeline.smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tpe,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_ids,  3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, ne02, 1, 1);
    }
}

static void ggml_metal_op_mul_mat_id_srt_encode(ggml_metal_op_t ctx, const ggml_tensor * op, const ggml_metal_buffer_id * tiles) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tpe = bid_dst;
    bid_tpe.offs += ggml_nbytes(op);

    ggml_metal_buffer_id bid_ids = bid_tpe;
    bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(op);

    const ggml_metal_mmid_srt_cfg cfg = ggml_metal_op_mmid_srt_cfg(op, false);

    const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op, GGML_METAL_MMID_SRT_NTILE);

    // the grid of this pass after the tile list: the down pass of GGML_METAL_FUSION_MOE_SRT has the second one
    ggml_metal_buffer_id bid_grid = tiles ? tiles[0] : bid_tpe;
    bid_grid.offs += sizeof(uint32_t)*(1 + 3*max_tiles + (tiles ? 3 : 0));

    if (tiles) {
        bid_tpe = tiles[0];
        bid_ids = tiles[1];
    } else {
        ggml_metal_op_mul_mat_id_map(ctx, op, bid_src2, bid_tpe, bid_ids, GGML_METAL_MMID_SRT_NTILE,
                1 + 3*max_tiles, (ne01 + 32*cfg.r - 1)/(32*cfg.r), 0);
    }

    // the rows of the skipped slots (ids -1) are in no tile
    if (!ggml_metal_op_mmid_ids_all_valid(op->src[2])) {
        ggml_metal_kargs_mul_mm_id_zero args = {
            /*.ne0  =*/ ne0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb21 =*/ nb21,
        };

        auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    // the down pass of GGML_METAL_FUSION_MOE_SRT reads the GLU output as half rows when the gate/up pass wrote them
    const int h = tiles && ggml_metal_op_mmid_glu_half(op) ? 2 : 0;

    auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_grp(lib, op, true, false, cfg.r, cfg.nsg, h);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ 1,
        /*.r3    =*/ 1,
        /*.nei0  =*/ ne20,
        /*.nei1  =*/ ne21,
        /*.nbi1  =*/ nb21,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);
    ggml_metal_encoder_set_buffer  (enc, bid_src2, 4);
    ggml_metal_encoder_set_buffer  (enc, bid_tpe,  5);
    ggml_metal_encoder_set_buffer  (enc, bid_ids,  6);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 7); // unused (glu)

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    // one threadgroup per 32*r rows and live tile, or per tile of the bound (the threadgroups past the tile count exit)
    if (ggml_metal_op_mmid_indirect()) {
        ggml_metal_encoder_dispatch_threadgroups_indirect(enc, bid_grid, 32, pipeline.nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 32*cfg.r - 1)/(32*cfg.r), 1, max_tiles, 32, pipeline.nsg, 1);
    }
}

static int ggml_metal_op_mul_mat_id_srt(ggml_metal_op_t ctx, int idx) {
    ggml_metal_op_mul_mat_id_srt_encode(ctx, ctx->node(idx), nullptr);

    return 1;
}

// MUL_MAT_ID (gate) + MUL_MAT_ID (up) + GLU on the sorted kernel (GGML_METAL_FUSION_MUL_MV_GLU from the sorted path's
// token counts): one sort of the pairs, one zeroing of the skipped slots, and kernel_mul_mm_id_srt_glu, which runs the
// gate and up rows of each tile and writes silu(gate)*up. The tile list sits after the GLU output (get_alloc_size)
static int ggml_metal_op_mul_mat_id_srt_glu(ggml_metal_op_t ctx, int idx, int n_fuse, ggml_metal_buffer_id * tiles_out = nullptr,
        const ggml_tensor * down = nullptr) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * glu  = ctx->node(idx + n_fuse - 1);
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];

    // the up and gate mat-muls are both in the group; check the second one against the work in flight too
    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    GGML_TENSOR_LOCALS( int32_t, ne0, gate->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, gate->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, gate->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, gate->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, gate->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, gate->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  glu,          ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  glu,          nb);

    ggml_metal_buffer_id bid_src0  = ggml_metal_get_buffer_id(gate->src[0]);
    ggml_metal_buffer_id bid_src0b = ggml_metal_get_buffer_id(up->src[0]);
    ggml_metal_buffer_id bid_src1  = ggml_metal_get_buffer_id(gate->src[1]);
    ggml_metal_buffer_id bid_src2  = ggml_metal_get_buffer_id(gate->src[2]);
    ggml_metal_buffer_id bid_dst   = ggml_metal_get_buffer_id(glu);

    ggml_metal_buffer_id bid_tpe = bid_dst;
    bid_tpe.offs += ggml_nbytes(glu);

    ggml_metal_buffer_id bid_ids = bid_tpe;
    bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(gate);

    if (tiles_out) {
        tiles_out[0] = bid_tpe;
        tiles_out[1] = bid_ids;
    }

    const ggml_metal_mmid_srt_cfg cfg    = ggml_metal_op_mmid_srt_cfg(gate, true);
    const ggml_metal_mmid_srt_cfg cfg_dn = down ? ggml_metal_op_mmid_srt_cfg(down, false) : ggml_metal_mmid_srt_cfg();

    // the half copy of src1 (one row a token) after the tile list and the pair list, 16-byte aligned
    static const bool in_half_env = getenv("GGML_METAL_MMID_IN_HALF") == nullptr || atoi(getenv("GGML_METAL_MMID_IN_HALF")) != 0;
    const bool in_half = in_half_env && down && ggml_metal_op_mmid_glu_half(down) && ggml_metal_op_mul_mat_id_extra_in_half(gate) > 0;

    ggml_metal_buffer_id bid_inh = bid_ids;
    bid_inh.offs += ggml_metal_op_mul_mat_id_extra_ids(gate);
    bid_inh.offs  = GGML_PAD(bid_inh.offs, 16);

    const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(gate, GGML_METAL_MMID_SRT_NTILE);

    ggml_metal_buffer_id bid_grid = bid_tpe;
    bid_grid.offs += sizeof(uint32_t)*(1 + 3*max_tiles);

    ggml_metal_op_mul_mat_id_map(ctx, gate, bid_src2, bid_tpe, bid_ids, GGML_METAL_MMID_SRT_NTILE, 1 + 3*max_tiles,
            (ne01 + 32*cfg.r - 1)/(32*cfg.r), down ? (int32_t) ((down->src[0]->ne[1] + 32*cfg_dn.r - 1)/(32*cfg_dn.r)) : 0);

    // beside the sort (one threadgroup), the src1 rows as half rows after the tile list (GGML_METAL_MMID_IN_HALF=0: f32)
    if (in_half) {
        ggml_metal_kargs_mul_mm_id_in_half args = {
            /*.ne10   =*/ ne10,
            /*.nb_src =*/ nb12,
        };

        auto pipeline = ggml_metal_library_get_pipeline(lib, "kernel_mul_mm_id_in_half");
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_mul_mm_id_in_half", "kernel_mul_mm_id_in_half", nullptr);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_inh,  2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne10 + 1023)/1024, ne12, 1, 256, 1, 1);
    }

    // the rows of the skipped slots (ids -1) are in no tile
    if (!ggml_metal_op_mmid_ids_all_valid(gate->src[2])) {
        ggml_metal_kargs_mul_mm_id_zero args = {
            /*.ne0  =*/ ne0,
            /*.nb1  =*/ nb1,
            /*.nb2  =*/ nb2,
            /*.nb21 =*/ nb21,
        };

        auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    // the GLU output as half rows for the down pass of GGML_METAL_FUSION_MOE_SRT, its only reader; with src1 as half rows too
    const int h = (down && ggml_metal_op_mmid_glu_half(down) ? 1 : 0) | (in_half ? 2 : 0);

    auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_grp(lib, gate, true, true, cfg.r, cfg.nsg, h);

    ggml_metal_kargs_mul_mv_ext args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne10  =*/ ne10,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.nb10  =*/ nb10,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.r2    =*/ 1,
        /*.r3    =*/ 1,
        /*.nei0  =*/ ne20,
        /*.nei1  =*/ ne21,
        /*.nbi1  =*/ nb21,
    };

    if (in_half) {
        args.nb11 = 0;
        args.nb12 = (uint64_t) ne10*sizeof(uint16_t);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0,  1);
    ggml_metal_encoder_set_buffer  (enc, in_half ? bid_inh : bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,   3);
    ggml_metal_encoder_set_buffer  (enc, bid_src2,  4);
    ggml_metal_encoder_set_buffer  (enc, bid_tpe,   5);
    ggml_metal_encoder_set_buffer  (enc, bid_ids,   6);
    ggml_metal_encoder_set_buffer  (enc, bid_src0b, 7);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    if (ggml_metal_op_mmid_indirect()) {
        ggml_metal_encoder_dispatch_threadgroups_indirect(enc, bid_grid, 32, pipeline.nsg, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 32*cfg.r - 1)/(32*cfg.r), 1, max_tiles, 32, pipeline.nsg, 1);
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MUL_MAT_ID + MUL_MAT_ID + GLU (sorted)\n", __func__);
    }

    return n_fuse;
}

// GGML_METAL_FUSION_MOE_SRT of a prompt ubatch on the int8 matrix units (kernel_moe_i8): repacked q8_0 gate, up and down,
// one f32 input row a token, from GGML_METAL_MOE_I8_MIN tokens (256); GGML_METAL_MOE_I8=0 keeps the half kernels. Tiles of
// up to GGML_METAL_MOE_I8_NP pairs read each expert's weights once per 64 pairs

static bool ggml_metal_op_moe_i8_ok(const ggml_metal_device_props * props, const ggml_tensor * glu, const ggml_tensor * down) {
    static const bool    on      = ggml_metal_sk_env("GGML_METAL_MOE_I8", 1) != 0;
    static const int64_t min_tok = ggml_metal_sk_env("GGML_METAL_MOE_I8_MIN", 256);

    // takes the activations and the GLU rows as int8: a src1 precision request (ggml_prec_set_src) below that on any of
    // the three keeps the half kernels
    if (!ggml_metal_op_src1_prec_allows(glu->src[0], GGML_PREC_Q8) || !ggml_metal_op_src1_prec_allows(glu->src[1], GGML_PREC_Q8) ||
        !ggml_metal_op_src1_prec_allows(down, GGML_PREC_Q8)) {
        return false;
    }

    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * src1 = gate->src[1];
    const ggml_tensor * ids  = gate->src[2];

    const int64_t ne00 = gate->src[0]->ne[0]; // inputs
    const int64_t nf   = gate->src[0]->ne[1]; // GLU width
    const int64_t ne02 = gate->src[0]->ne[2]; // experts
    const int64_t nh   = down->src[0]->ne[1]; // outputs
    const int64_t ne20 = ids->ne[0];          // slots
    const int64_t ne21 = ids->ne[1];          // tokens

    if (!on || !props->has_tensor_i8 || ne21 < min_tok) {
        return false;
    }

    // repacked q8_0, q4_K or q5_K tiles, gate and up of one type (not q6_K: two scales a 32-K block; not iq4_xs: on
    // Qwen4-35B-A3B UD-Q4_K_M its layers take int8 inputs worse, PPL +0.65% vs +0.12%, so it has no int8 kernel);
    // GGML_METAL_MOE_I8_KQ keeps k-quants on the half kernels (a bit mask of the int8 ones: 1 q4_K, 2 q5_K; default 3)
    static const int kq = getenv("GGML_METAL_MOE_I8_KQ") ? atoi(getenv("GGML_METAL_MOE_I8_KQ")) : 3;
    const auto type_ok = [](ggml_type t) {
        return t == GGML_TYPE_Q8_0 || (t == GGML_TYPE_Q4_K && (kq & 1)) || (t == GGML_TYPE_Q5_K && (kq & 2));
    };
    if (!type_ok(gate->src[0]->type) || up->src[0]->type != gate->src[0]->type || !type_ok(down->src[0]->type)) {
        return false;
    }
    if ((gate->src[0]->type != GGML_TYPE_Q8_0 && ne00 % 256 != 0) || (down->src[0]->type != GGML_TYPE_Q8_0 && nf % 256 != 0)) {
        return false;
    }

    if (!ggml_metal_tensor_is_r32(gate->src[0]) || !ggml_metal_tensor_is_r32(up->src[0]) || !ggml_metal_tensor_is_r32(down->src[0]) ||
        !ggml_are_same_shape(gate->src[0], up->src[0]) || gate->src[0]->nb[1] != up->src[0]->nb[1] || gate->src[0]->nb[2] != up->src[0]->nb[2]) {
        return false;
    }

    if (ne00 % 32 != 0 || nf % 64 != 0 || nh % 128 != 0 || down->src[0]->ne[0] != nf || down->src[0]->ne[2] != ne02) {
        return false;
    }

    // kernel_moe_i8_in reads the f32 rows in float4 loads: 16-byte aligned rows, also for a view at an offset
    if (src1->type != GGML_TYPE_F32 || src1->ne[0] != ne00 || src1->ne[1] != 1 || src1->ne[2] != ne21 || src1->nb[0] != sizeof(float) ||
        src1->nb[2] % 16 != 0 || (uintptr_t) src1->data % 16 != 0 || ggml_metal_op_mul_mat_id_extra_in_half(gate) == 0) {
        return false;
    }

    if (down->type != GGML_TYPE_F32 || down->ne[0] != nh || down->ne[1] != ne20 || !ggml_is_contiguous(down)) {
        return false;
    }

    // the GLU rows in sorted order (one padding entry an expert) in the GLU node's buffer: int8, then a float scale per 32
    const int64_t nsrt = ne20*ne21 + ne02;

    return (size_t) GGML_PAD(nsrt*nf, 16) + (size_t) nsrt*(nf/32)*sizeof(float) <= ggml_nbytes(glu);
}

static int ggml_metal_op_moe_i8(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * glu  = ctx->node(idx + n_fuse - 2);
    const ggml_tensor * down = ctx->node(idx + n_fuse - 1);
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * src1 = gate->src[1];

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const int32_t ne00 = (int32_t) gate->src[0]->ne[0];
    const int32_t nf   = (int32_t) gate->src[0]->ne[1];
    const int32_t ne02 = (int32_t) gate->src[0]->ne[2];
    const int32_t nh   = (int32_t) down->src[0]->ne[1];
    const int32_t ne20 = (int32_t) gate->src[2]->ne[0];
    const int32_t ne21 = (int32_t) gate->src[2]->ne[1];

    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(src1);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(gate->src[2]);
    ggml_metal_buffer_id bid_glu  = ggml_metal_get_buffer_id(glu);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(down);

    // after the GLU output: the tile list, the entry list, then the int8 input rows where the half copy of the input goes
    ggml_metal_buffer_id bid_tpe = bid_glu;
    bid_tpe.offs += ggml_nbytes(glu);

    ggml_metal_buffer_id bid_ids = bid_tpe;
    bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(gate);

    ggml_metal_buffer_id bid_q = bid_ids;
    bid_q.offs += ggml_metal_op_mul_mat_id_extra_ids(gate);
    bid_q.offs  = GGML_PAD(bid_q.offs, 16);

    ggml_metal_buffer_id bid_qs = bid_q;
    bid_qs.offs += GGML_PAD((size_t) ne21*ne00, 16);

    // the GLU rows by sorted entry and their scales
    const int64_t nsrt = (int64_t) ne20*ne21 + ne02;

    ggml_metal_buffer_id bid_glus = bid_glu;
    bid_glus.offs += GGML_PAD((size_t) nsrt*nf, 16);

    const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(gate, GGML_METAL_MOE_I8_NP);

    ggml_metal_buffer_id bid_grid_gu = bid_tpe;
    bid_grid_gu.offs += sizeof(uint32_t)*(1 + 3*max_tiles);

    ggml_metal_buffer_id bid_grid_dn = bid_grid_gu;
    bid_grid_dn.offs += 3*sizeof(uint32_t);

    ggml_metal_op_mul_mat_id_map(ctx, gate, bid_src2, bid_tpe, bid_ids, GGML_METAL_MOE_I8_NP, 1 + 3*max_tiles, nf/64, nh/128);

    // beside the sort: the input rows as int8
    {
        ggml_metal_kargs_moe_i8_in args = {
            /*.ne10 =*/ ne00,
            /*.nb12 =*/ src1->nb[2],
        };

        auto pipeline = ggml_metal_library_get_pipeline(lib, "kernel_moe_i8_in");
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_moe_i8_in", "kernel_moe_i8_in", nullptr);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_q,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_qs,   3);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne00 + 2047)/2048, ne21, 1, 256, 1, 1);
    }

    for (int pass = 0; pass < 2; ++pass) {
        const bool gu = pass == 0;

        const ggml_tensor * w = gu ? gate->src[0] : down->src[0];

        ggml_metal_kargs_moe_i8 args = {
            /*.ne00 =*/ gu ? ne00 : nf,
            /*.nkb  =*/ (gu ? ne00 : nf)/32,
            /*.ne0  =*/ gu ? nf : nh,
            /*.ne20 =*/ ne20,
            /*.nb01 =*/ w->nb[1],
            /*.nb02 =*/ w->nb[2],
        };

        const bool q8 = w->type == GGML_TYPE_Q8_0;

        char name[64];
        snprintf(name, sizeof(name), "kernel_moe_i8_%s%s%s", gu ? "gu" : "dn", q8 ? "" : "_", q8 ? "" : ggml_type_name(w->type));

        auto pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }

        // the gate/up pass reads the tile list and the int8 input, the down pass the GLU rows
        ggml_metal_op_concurrency_reset(ctx);

        // beside the down pass, which writes only the rows of the pairs in its tiles: zeros in the rows of skipped slots
        // (ids -1). After the gate/up pass: dst may take the memory of src1
        if (!gu && !ggml_metal_op_mmid_ids_all_valid(gate->src[2])) {
            ggml_metal_kargs_mul_mm_id_zero zargs = {
                /*.ne0  =*/ nh,
                /*.nb1  =*/ down->nb[1],
                /*.nb2  =*/ down->nb[2],
                /*.nb21 =*/ gate->src[2]->nb[1],
            };

            auto zpipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

            ggml_metal_encoder_set_pipeline(enc, zpipeline);
            ggml_metal_encoder_set_bytes   (enc, &zargs, sizeof(zargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tpe, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 2);
        ggml_metal_encoder_set_buffer  (enc, gu ? bid_q  : bid_glu,  3);
        ggml_metal_encoder_set_buffer  (enc, gu ? bid_qs : bid_glus, 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w), 5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gu ? up->src[0] : w), 6);
        ggml_metal_encoder_set_buffer  (enc, gu ? bid_glu  : bid_dst, 7);
        ggml_metal_encoder_set_buffer  (enc, bid_glus, 8);

        // the double-buffered operands; the gate/up pass parks the gate sums of its 64 pairs x 64 columns there
        ggml_metal_encoder_set_threadgroup_memory_size(enc, gu ? GGML_METAL_MOE_I8_SMEM_GU : (q8 ? GGML_METAL_MOE_I8_SMEM : GGML_METAL_MOE_I8_SMEM_KQ), 0);

        if (ggml_metal_op_mmid_indirect()) {
            ggml_metal_encoder_dispatch_threadgroups_indirect(enc, gu ? bid_grid_gu : bid_grid_dn, 32, 4, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, gu ? nf/64 : nh/128, 1, max_tiles, 32, 4, 1);
        }
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MUL_MAT_ID + MUL_MAT_ID + GLU + MUL_MAT_ID (int8)\n", __func__);
    }

    return n_fuse;
}

// GGML_METAL_FUSION_MOE_SRT of a few tokens on Splash's expert tiles (kernel_moe_sp, ggml_metal_op_moe_sp_ok): one sort
// into tiles of up to 16 pairs (one an expert at up to 16 tokens), the input as half rows, the gate/up pass writing the GLU
// rows as half in sorted order (in the GLU node's output when they fit, else after the half input rows), and the down pass

// the iq4_xs table of kernel_moe_sp (256 half2) in threadgroup memory beside the dynamic stages
static constexpr size_t GGML_METAL_MOE_SP_LUT_SMEM = 256*2*sizeof(uint16_t);

// a K part's threadgroup memory: two simdgroups, each a weight stage of 32 rows x (32 + 8) halves and an activation stage
// of rr rows x (64 + 8)
static size_t ggml_metal_op_moe_sp_smem(int rr, int kp) {
    return 2*(size_t) kp*(32*40 + rr*72)*sizeof(uint16_t);
}

static int ggml_metal_op_moe_sp_env_kp(const char * name) {
    // K parts of a pass within one threadgroup: 1, 2 (default) or 4
    const char * v = getenv(name);
    const int    k = v ? atoi(v) : 2;
    return k >= 4 ? 4 : k >= 2 ? 2 : 1;
}

static int ggml_metal_op_moe_sp(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * glu  = ctx->node(idx + n_fuse - 2);
    const ggml_tensor * down = ctx->node(idx + n_fuse - 1);
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    const ggml_tensor * src1 = gate->src[1];

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    const int32_t ne00 = (int32_t) gate->src[0]->ne[0];
    const int32_t nf   = (int32_t) gate->src[0]->ne[1];
    const int32_t nh   = (int32_t) down->src[0]->ne[1];
    const int32_t ne20 = (int32_t) gate->src[2]->ne[0];
    const int32_t ne21 = (int32_t) gate->src[2]->ne[1];

    // GGML_OP_MUL_MAT_ID_X: expert x_id's q8_0 gate, up and down rows (file layout)
    const bool          has_x = gate->op == GGML_OP_MUL_MAT_ID_X;
    const ggml_tensor * xg    = has_x ? gate->src[3] : nullptr;
    const ggml_tensor * xu    = has_x ? up->src[3]   : nullptr;
    const ggml_tensor * xd    = has_x ? down->src[3] : nullptr;
    const int32_t       x_id  = has_x ? ggml_get_op_params_i32(gate, 1) : -1;

    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(src1);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(gate->src[2]);
    ggml_metal_buffer_id bid_glu  = ggml_metal_get_buffer_id(glu);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(down);

    // after the GLU output: the tile list, the entry list, the half input rows, then the sorted GLU rows if they do not
    // fit in the GLU output and kernel_moe_sp_ch's counters (ggml_metal_op_moe_sp_extra)
    ggml_metal_buffer_id bid_tpe = bid_glu;
    bid_tpe.offs += ggml_nbytes(glu);

    ggml_metal_buffer_id bid_ids = bid_tpe;
    bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(gate);

    ggml_metal_buffer_id bid_inh = bid_ids;
    bid_inh.offs += ggml_metal_op_mul_mat_id_extra_ids(gate);
    bid_inh.offs  = GGML_PAD(bid_inh.offs, 16);

    ggml_metal_buffer_id bid_sg = bid_glu;
    if (!ggml_metal_op_moe_sp_rows_in_glu(gate)) {
        bid_sg = bid_inh;
        bid_sg.offs += GGML_PAD((size_t) ne21*ne00*sizeof(uint16_t), 16);
    }

    // K parts of the gate/up pass (GGML_METAL_MOE_SP_KP_GU) and the down pass (_KP_DN) within a threadgroup
    static const int kp_gu = ggml_metal_op_moe_sp_env_kp("GGML_METAL_MOE_SP_KP_GU");
    static const int kp_dn = ggml_metal_op_moe_sp_env_kp("GGML_METAL_MOE_SP_KP_DN");
    // tiles of at most GGML_METAL_MOE_SP_NCOL pairs (2, at most 4) on the column tile
    static const int ncol  = std::min(4, getenv("GGML_METAL_MOE_SP_NCOL") ? atoi(getenv("GGML_METAL_MOE_SP_NCOL")) : 2);

    // the 16-entry tiles: ggml_metal_op_mul_mat_id_extra_tpe sizes the tile list for them (ggml_metal_op_moe_sp_gate_ok)
    const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(gate, GGML_METAL_MMID_SRT_NTILE);

    ggml_metal_buffer_id bid_grid_gu = bid_tpe;
    bid_grid_gu.offs += sizeof(uint32_t)*(1 + 3*max_tiles);

    ggml_metal_buffer_id bid_grid_dn = bid_grid_gu;
    bid_grid_dn.offs += 3*sizeof(uint32_t);

    // activation rows of the matmuls: an expert has at most ne21 pairs of an argsort's or top k's ids, so 8 rows take
    // the steps of up to 8 tokens; ids from elsewhere may repeat an expert in a token (map0 keeps every pair), so a tile
    // can hold 16 pairs (the kernel still takes tiles of up to 8 pairs on 8 rows)
    const bool ids_valid = ggml_metal_op_mmid_ids_all_valid(gate->src[2]);
    const int  rr        = ne21 <= 8 && ids_valid ? 8 : 16;

    const size_t smem_max = ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size;

    // fewer K parts until the stages and the iq4_xs table fit the threadgroup memory (16 rows: at most 2, the kernels
    // of 4 parts are not built)
    auto clamp_kp = [&](int kp) {
        if (rr == 16) {
            kp = std::min(kp, 2);
        }
        while (kp > 1 && ggml_metal_op_moe_sp_smem(rr, kp) + GGML_METAL_MOE_SP_LUT_SMEM > smem_max) {
            kp /= 2;
        }
        return kp;
    };

    // both passes in one dispatch (kernel_moe_sp_ch) for steps of up to 64 tokens with the same K parts in both passes;
    // GGML_METAL_MOE_SP_CHAIN=0 runs them apart, _POLLS sets the down threadgroups' loads of their tile's word (4096)
    static const bool chain_on = getenv("GGML_METAL_MOE_SP_CHAIN") == nullptr || atoi(getenv("GGML_METAL_MOE_SP_CHAIN")) != 0;
    static const int  polls    = getenv("GGML_METAL_MOE_SP_CHAIN_POLLS") ? atoi(getenv("GGML_METAL_MOE_SP_CHAIN_POLLS")) : 4096;
    // the kernel is built for 2 K parts (2*2 simdgroups, a thread for each of the GGML_METAL_MOE_SP_CH_MAX_DN marks)
    const int  kp_ch = clamp_kp(kp_gu);
    const bool chain = chain_on && ggml_metal_op_moe_sp_chain_ok(gate, down) && kp_ch == clamp_kp(kp_dn) && kp_ch == 2;

    // the chained passes' counters, 16-byte aligned after the half input rows and the GLU rows (if they are not in the
    // GLU output), as u32 index from the tile list (ggml_metal_op_moe_sp_extra)
    ggml_metal_buffer_id bid_cnt = bid_inh;
    bid_cnt.offs += GGML_PAD((size_t) ne21*ne00*sizeof(uint16_t), 16);
    if (!ggml_metal_op_moe_sp_rows_in_glu(gate)) {
        bid_cnt = bid_sg;
        bid_cnt.offs += GGML_PAD(sizeof(uint16_t)*(size_t) nf*((size_t) ne20*ne21 + gate->src[0]->ne[2] + 16), 16);
    }
    const int32_t ch_words = 1 + nh/64;

    ggml_metal_op_mul_mat_id_map(ctx, gate, bid_src2, bid_tpe, bid_ids, GGML_METAL_MMID_SRT_NTILE, 1 + 3*max_tiles, nf/32, nh/64,
            chain ? nf/32 + nh/64 : 0, chain ? (int32_t) ((bid_cnt.offs - bid_tpe.offs)/sizeof(uint32_t)) : 0, ch_words);

    // beside the sort: the input rows as half
    {
        ggml_metal_kargs_mul_mm_id_in_half args = {
            /*.ne10   =*/ ne00,
            /*.nb_src =*/ src1->nb[2],
        };

        auto pipeline = ggml_metal_library_get_pipeline(lib, "kernel_mul_mm_id_in_half");
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, "kernel_mul_mm_id_in_half", "kernel_mul_mm_id_in_half", nullptr);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_inh,  2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne00 + 1023)/1024, ne21, 1, 256, 1, 1);
    }

    if (chain) {
        ggml_metal_op_concurrency_reset(ctx);

        if (!ids_valid) {
            ggml_metal_kargs_mul_mm_id_zero zargs = {
                /*.ne0  =*/ nh,
                /*.nb1  =*/ down->nb[1],
                /*.nb2  =*/ down->nb[2],
                /*.nb21 =*/ gate->src[2]->nb[1],
            };

            auto zpipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

            ggml_metal_encoder_set_pipeline(enc, zpipeline);
            ggml_metal_encoder_set_bytes   (enc, &zargs, sizeof(zargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            // beside the chained kernel: this writes the rows of the -1 slots only, the chained kernel those of the
            // valid pairs (as in the unchained path beside the down pass)
            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }

        const ggml_tensor * wg = gate->src[0];
        const ggml_tensor * wd = down->src[0];

        ggml_metal_kargs_moe_sp_ch args = {
            /*.gu    =*/ { ne00, nf, ne20, ne21, ncol, x_id, wg->nb[1], wg->nb[2], xg ? xg->nb[1] : 0 },
            /*.dn    =*/ { nf,   nh, ne20, ne21, ncol, x_id, wd->nb[1], wd->nb[2], xd ? xd->nb[1] : 0 },
            /*.ngu   =*/ nf/32,
            /*.ndn   =*/ nh/64,
            /*.cnt   =*/ (int32_t) ((bid_cnt.offs - bid_tpe.offs)/sizeof(uint32_t)),
            /*.polls =*/ polls,
        };

        char name[64];
        snprintf(name, sizeof(name), "kernel_moe_sp_ch_%s_%s_%d_%d", ggml_type_name(wg->type), ggml_type_name(wd->type), rr, kp_ch);

        auto pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tpe, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 2);
        ggml_metal_encoder_set_buffer  (enc, bid_inh, 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(wg), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(up->src[0]), 5);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(wd), 6);
        ggml_metal_encoder_set_buffer  (enc, bid_sg,  7);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 8);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xg ? xg : wg), 9);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xu ? xu : wg), 10);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(xd ? xd : wd), 11);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, ggml_metal_op_moe_sp_smem(rr, kp_ch), 0);

        if (ggml_metal_op_mmid_indirect()) {
            ggml_metal_buffer_id bid_grid_ch = bid_grid_dn;
            bid_grid_ch.offs += 3*sizeof(uint32_t);
            ggml_metal_encoder_dispatch_threadgroups_indirect(enc, bid_grid_ch, 32, 2*kp_ch, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, (nf/32 + nh/64)*max_tiles, 1, 1, 32, 2*kp_ch, 1);
        }

        if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
            GGML_LOG_DEBUG("%s: fuse: MUL_MAT_ID + MUL_MAT_ID + GLU + MUL_MAT_ID (few-row expert tiles, chained)\n", __func__);
        }

        return n_fuse;
    }

    for (int pass = 0; pass < 2; ++pass) {
        const bool gu = pass == 0;

        const ggml_tensor * w = gu ? gate->src[0] : down->src[0];

        ggml_metal_kargs_moe_sp args = {
            /*.ne00 =*/ gu ? ne00 : nf,
            /*.ne0  =*/ gu ? nf : nh,
            /*.ne20 =*/ ne20,
            /*.ne21 =*/ ne21,
            /*.ncol =*/ ncol,
            /*.x_id =*/ x_id,
            /*.nb01 =*/ w->nb[1],
            /*.nb02 =*/ w->nb[2],
            /*.xnb01 =*/ (gu ? xg : xd) ? (gu ? xg : xd)->nb[1] : 0,
        };

        const int kp = clamp_kp(gu ? kp_gu : kp_dn);
        const size_t smem = ggml_metal_op_moe_sp_smem(rr, kp);
        GGML_ASSERT(smem + GGML_METAL_MOE_SP_LUT_SMEM <= smem_max);

        char name[64];
        snprintf(name, sizeof(name), "kernel_moe_sp_%s_%s_%d_%d", gu ? "gu" : "dn", ggml_type_name(w->type), rr, kp);

        auto pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        }

        ggml_metal_op_concurrency_reset(ctx);

        if (!gu && !ids_valid) {
            ggml_metal_kargs_mul_mm_id_zero zargs = {
                /*.ne0  =*/ nh,
                /*.nb1  =*/ down->nb[1],
                /*.nb2  =*/ down->nb[2],
                /*.nb21 =*/ gate->src[2]->nb[1],
            };

            auto zpipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

            ggml_metal_encoder_set_pipeline(enc, zpipeline);
            ggml_metal_encoder_set_bytes   (enc, &zargs, sizeof(zargs), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tpe, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_ids, 2);
        ggml_metal_encoder_set_buffer  (enc, gu ? bid_inh : bid_sg, 3);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w), 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(gu ? up->src[0] : w), 5);
        ggml_metal_encoder_set_buffer  (enc, gu ? bid_sg : bid_dst, 6);
        {
            const ggml_tensor * xa = gu ? xg : xd;
            const ggml_tensor * xb = gu ? xu : xd;
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(xa ? xa : w), 7);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(xb ? xb : w), 8);
        }

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        if (ggml_metal_op_mmid_indirect()) {
            ggml_metal_encoder_dispatch_threadgroups_indirect(enc, gu ? bid_grid_gu : bid_grid_dn, 32, 2*kp, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, gu ? nf/32 : nh/64, 1, max_tiles, 32, 2*kp, 1);
        }
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MUL_MAT_ID + MUL_MAT_ID + GLU + MUL_MAT_ID (few-row expert tiles)\n", __func__);
    }

    return n_fuse;
}

// MUL_MAT_ID (gate) + MUL_MAT_ID (up) + GLU + MUL_MAT_ID (down), see GGML_METAL_FUSION_MOE_SRT: the gate/up pass sorts the
// pairs and leaves the tile list after the GLU output, and the down pass reads it instead of sorting them again
static int ggml_metal_op_moe_srt(ggml_metal_op_t ctx, int idx, int n_fuse) {
    if (ggml_metal_op_moe_sp_ok(ctx->node(idx + n_fuse - 2), ctx->node(idx + n_fuse - 1))) {
        return ggml_metal_op_moe_sp(ctx, idx, n_fuse);
    }

    if (ggml_metal_op_moe_i8_ok(ggml_metal_device_get_props(ctx->dev), ctx->node(idx + n_fuse - 2), ctx->node(idx + n_fuse - 1))) {
        return ggml_metal_op_moe_i8(ctx, idx, n_fuse);
    }

    ggml_metal_buffer_id tiles[2];
    ggml_metal_op_mul_mat_id_srt_glu(ctx, idx, n_fuse - 1, tiles, ctx->node(idx + n_fuse - 1));

    // the down pass reads the GLU output and the tile list
    ggml_metal_op_concurrency_reset(ctx);

    ggml_metal_op_mul_mat_id_srt_encode(ctx, ctx->node(idx + n_fuse - 1), tiles);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MUL_MAT_ID + MUL_MAT_ID + GLU + MUL_MAT_ID (one sort)\n", __func__);
    }

    return n_fuse;
}

// GGML_OP_MUL_MAT_ID_X runs only as the gate, up and down of a few-row MoE on the expert tiles (kernel_moe_sp(_ch)), whose
// tiles of expert x_id read the q8_0 rows of src[3] (see ggml_metal_op_moe_sp_x_ok, which supports_op asks)
int ggml_metal_op_mul_mat_id_x(ggml_metal_op_t ctx, int idx) {
    int n = 1;
    const ggml_metal_fusion * fusion = ctx->use_fusion() ? ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n) : nullptr;
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MOE_SRT ||
        !ggml_metal_device_get_props(ctx->dev)->has_tensor_mmid ||
        !ggml_metal_op_moe_sp_ok(ctx->node(idx + n - 2), ctx->node(idx + n - 1))) {
        GGML_ABORT("%s: %s runs only as the fused few-row MoE (gate, up, GLU, down of MUL_MAT_ID_X)", __func__, ctx->node(idx)->name);
    }
    ctx->count_fusions(fusion);

    return ggml_metal_op_moe_sp(ctx, idx, n);
}

int ggml_metal_op_mul_mat_id(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MOE_SRT &&
            ggml_metal_device_get_props(ctx->dev)->has_tensor_mmid) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_moe_srt(ctx, idx, n);
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MV_GLU) {
            const ggml_tensor * op = ctx->node(idx);
            // from the sorted path's token counts the pair runs on the sorted kernel, on the devices that have it
            if (op->ne[2] > 1 && ggml_metal_op_mul_mat_id_use_srt(op)) {
                if (ggml_metal_device_get_props(ctx->dev)->has_tensor_mmid) {
                    ctx->count_fusions(fusion);

                    return ggml_metal_op_mul_mat_id_srt_glu(ctx, idx, n);
                }
            } else {
                ctx->count_fusions(fusion);

                return ggml_metal_op_mul_mv_glu(ctx, idx, n);
            }
        }
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MUL_MV_ID_MUL) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_mul_mv_id_mul(ctx, idx, n);
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // src2 = ids
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);

    GGML_ASSERT(!ggml_is_transposed(op->src[0]));
    GGML_ASSERT(!ggml_is_transposed(op->src[1]));

    GGML_ASSERT(ne03 == 1);
    GGML_ASSERT(ne13 == 1);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    const uint32_t r2 = 1;
    const uint32_t r3 = 1;

    // from mul_mm_id's batch size on it runs the batch: at 32 tokens of 8 experts (256 pairs) it is 8% faster on an M5
    // Ultra than the grouped few-row kernels
    const bool use_mm = ggml_metal_op_mul_mat_id_use_mm(op, props_dev->has_simdgroup_mm);

    if (ggml_metal_op_mul_mat_id_use_srt(op)) {
        return ggml_metal_op_mul_mat_id_srt(ctx, idx);
    }

    if (ggml_metal_op_mul_mat_id_use_grp(op)) {
        return ggml_metal_op_mul_mat_id_grp(ctx, idx);
    }

    // repacked weights (tiles) are read by the sorted matrix-unit kernel above, mul_mm_id and the tile mat-vec below
    const bool r32 = ggml_metal_tensor_is_r32(op->src[0]);

    if (!use_mm && !r32 && props_dev->has_simdgroup_mm && ggml_metal_op_mul_mat_id_use_mma(op)) {
        return ggml_metal_op_mul_mat_id_mma(ctx, idx);
    }

    if (use_mm) {
        // some Metal matrix data types require aligned pointers
        // ref: https://developer.apple.com/metal/Metal-Shading-Language-Specification.pdf (Table 2.5)
        //switch (op->src[0]->type) {
        //    case GGML_TYPE_F32:  GGML_ASSERT(nb01 % 16 == 0); break;
        //    case GGML_TYPE_F16:  GGML_ASSERT(nb01 % 8  == 0); break;
        //    case GGML_TYPE_BF16: GGML_ASSERT(nb01 % 8  == 0); break;
        //    default: break;
        //}

        // extra buffers for intermediate id mapping
        ggml_metal_buffer_id bid_tpe = bid_dst;
        bid_tpe.offs += ggml_nbytes(op);

        ggml_metal_buffer_id bid_ids = bid_tpe;
        bid_ids.offs += ggml_metal_op_mul_mat_id_extra_tpe(op);

        ggml_metal_op_mul_mat_id_map(ctx, op, bid_src2, bid_tpe, bid_ids, 32, 0, 0, 0);

        // zero the rows that no expert owns - disjoint from what kernel_mul_mm_id writes
        {
            ggml_metal_kargs_mul_mm_id_zero args = {
                /*.ne0  =*/ ne0,
                /*.nb1  =*/ nb1,
                /*.nb2  =*/ nb2,
                /*.nb21 =*/ nb21,
            };

            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id_zero(lib);

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne20, ne21, 1, 32, 1, 1);
        }

        // this barrier is always needed because the next kernel has to wait for the id maps to be computed
        ggml_metal_op_concurrency_reset(ctx);

        {
            auto pipeline = ggml_metal_library_get_pipeline_mul_mm_id(lib, op);

            ggml_metal_kargs_mul_mm_id args = {
                /*.ne00  =*/ ne00,
                /*.ne02  =*/ ne02,
                /*.nb01  =*/ nb01,
                /*.nb02  =*/ nb02,
                /*.nb03  =*/ nb03,
                /*.ne11  =*/ ne11, // n_expert_used (bcast)
                /*.nb10  =*/ nb10,
                /*.nb11  =*/ nb11,
                /*.nb12  =*/ nb12,
                /*.nb13  =*/ nb13,
                /*.ne20  =*/ ne20, // n_expert_used
                /*.ne0   =*/ ne0,
                /*.ne1   =*/ ne1,
                /*.r2    =*/ r2,
                /*.r3    =*/ r3,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
            ggml_metal_encoder_set_buffer  (enc, bid_tpe,  3);
            ggml_metal_encoder_set_buffer  (enc, bid_ids,  4);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);

            const size_t smem = pipeline.smem;

            GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            const int max_tiles = (int) ggml_metal_op_mul_mat_id_max_tiles(op);

            ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01 + 63)/64, 1, 128, 1, 1);
        }
    } else {
        auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id(lib, op, 0);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const size_t smem = pipeline.smem;

        ggml_metal_kargs_mul_mv_id args = {
            /*.nei0 =*/ ne20,
            /*.nei1 =*/ ne21,
            /*.nbi1 =*/ nb21,
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.ne10 =*/ ne10,
            /*.ne11 =*/ ne11,
            /*.ne12 =*/ ne12,
            /*.ne13 =*/ ne13,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.ne0  =*/ ne0,
            /*.ne1  =*/ ne1,
            /*.nb1  =*/ nb1,
            /*.nr0  =*/ nr0,
            /*.scale_grouped =*/ 0,
            /*.nes0          =*/ 0,
            /*.nes1          =*/ 0,
            /*.nes2          =*/ 0,
            /*.nbs0          =*/ 0,
            /*.nbs1          =*/ 0,
            /*.nbs2          =*/ 0,
        };

        if (ggml_is_quantized(op->src[0]->type)) {
            GGML_ASSERT(ne00 >= nsg*nr0);
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer(enc, bid_src1, 2);
        ggml_metal_encoder_set_buffer(enc, bid_dst,  3);
        ggml_metal_encoder_set_buffer(enc, bid_src2, 4);
        ggml_metal_encoder_set_buffer(enc, bid_dst,  5);

        const int64_t _ne1 = 1;
        const int64_t ne123 = ne20*ne21;

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        // pairs x . x row blocks, see kernel_mul_mv_id
        if (op->src[0]->type == GGML_TYPE_F32 ||
            op->src[0]->type == GGML_TYPE_F16 ||
            op->src[0]->type == GGML_TYPE_BF16 ||
            (op->src[0]->type == GGML_TYPE_Q8_0 && !ggml_metal_mul_mv_id_q8_0_rows(op) && !r32)) {
            ggml_metal_encoder_dispatch_threadgroups(enc, ne123, (_ne1 + nr1 - 1)/nr1, (ne01 + nr0 - 1)/(nr0), 32, nsg, 1);
        } else {
            ggml_metal_encoder_dispatch_threadgroups(enc, ne123, (_ne1 + nr1 - 1)/nr1, (ne01 + nr0*nsg - 1)/(nr0*nsg), 32, nsg, 1);
        }
    }

    return 1;
}

int ggml_metal_op_add_id(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[2]->type == GGML_TYPE_I32);
    GGML_ASSERT(op->type         == GGML_TYPE_F32);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_kargs_add_id args = {
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb11 =*/ nb11,
        /*.nb21 =*/ nb21,
    };

    auto pipeline = ggml_metal_library_get_pipeline_base(lib, GGML_OP_ADD_ID);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne00);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, 1, nth, 1, 1);

    return 1;
}

// the non-vec kernel reads the K/V once per tile of 8 query rows, the vec kernel once per 1-2 rows; with the KV split,
// the few threadgroups of a small batch still fill the GPU. the two kernels sum in different orders, so a batch that
// crosses these bounds as the KV grows changes kernel and its results in the last bits
// with kv_rows lists the small batches stay on the vec kernel, which reads the listed rows in place instead of
// gathering them first (as upstream), and the KV thresholds below count the whole cache, not the listed rows
static bool ggml_metal_op_flash_attn_ext_use_kv_split(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const int64_t ne00 = op->src[0]->ne[0]; // head size
    const int64_t ne01 = op->src[0]->ne[1]; // batch size
    const int64_t ne11 = op->src[1]->ne[1]; // KV size

    return op->src[5] == nullptr &&
           ne01 >= GGML_METAL_FA_KV_SPLIT_MIN_ROWS &&
           ne01 <= GGML_METAL_FA_KV_SPLIT_MAX_ROWS &&
           ne11 >= GGML_METAL_FA_KV_SPLIT_MIN_KV &&
           ne01*ne00 >= GGML_METAL_FA_KV_SPLIT_MIN_Q_ELEMS &&
           ne01*ne11*ne00 >= GGML_METAL_FA_KV_SPLIT_MIN_QK_ELEMS &&
           ne00 % 32 == 0;
}

// true if the batch size is small and the head size is supported by the vec kernel
static bool ggml_metal_op_flash_attn_ext_vec_eligible(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const int64_t ne00 = op->src[0]->ne[0]; // head size
    const int64_t ne01 = op->src[0]->ne[1]; // batch size

    return (ne01 < 20) && (ne00 % 32 == 0);
}

bool ggml_metal_op_flash_attn_ext_use_vec(const ggml_tensor * op) {
    return ggml_metal_op_flash_attn_ext_vec_eligible(op) && !ggml_metal_op_flash_attn_ext_use_kv_split(op);
}

// ref: https://github.com/ggml-org/llama.cpp/pull/27390
// dequantize the quantized KV cache to F16 before running the F16 flash attention kernels
static bool ggml_metal_op_flash_attn_ext_use_kv_f16(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // depending on compute/bandwidth ratio, dequant to f16 kv is not always beneficial
    // ref: https://github.com/ggml-org/llama.cpp/pull/27390#issuecomment-5355152767
    // TODO: tune per device
    // large heads need the upfront dequant to fit the non-vec threadgroup memory
    if (op->src[0]->ne[1] < 32 &&
        (op->src[0]->ne[0] < 512 || ggml_metal_op_flash_attn_ext_use_vec(op))) {
        return false;
    }

    switch (op->src[1]->type) {
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            return true;
        default:
            return false;
    }
}

static bool ggml_metal_op_flash_attn_ext_use_tensor(const ggml_tensor * op, bool has_tensor) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    if (!has_tensor || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return false;
    }

    const int64_t ne01 = op->src[0]->ne[1];
    const int64_t ne02 = op->src[0]->ne[2];
    const int64_t ne03 = op->src[0]->ne[3];

    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 64  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 192 && dv == 128) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return false;
    }

    // large heads use fewer queries per threadgroup, so that the queries fit in threadgroup memory
    const int64_t nqptg = dk >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG;

    // few heads and small batches do not fill the GPU - the half8x8 kernel is faster there
    // TODO: tune per device
    if (((ne01 + nqptg - 1)/nqptg)*ne02*ne03*dk < 8192) {
        return false;
    }

    if (op->src[1]->type != GGML_TYPE_F16 && op->src[1]->type != GGML_TYPE_BF16 && !ggml_metal_op_flash_attn_ext_use_kv_f16(op)) {
        return false;
    }

    // with kv_rows, the attention runs over the compacted row lists (padded to 256), not over the cache
    const int64_t ne11_attn = op->src[5] ? op->src[5]->ne[0] : op->src[1]->ne[1];

    return ne11_attn % OP_FLASH_ATTN_EXT_TENSOR_NCPSG == 0;
}

// upper bound on the n_kv_max hint for the sparse path, larger hints use the dense kernels
static constexpr int32_t OP_FLASH_ATTN_EXT_SPARSE_NKV_MAX = 4096;

static int32_t ggml_metal_op_flash_attn_ext_n_kv_max_hint(const ggml_tensor * op) {
    int32_t n_kv_max = 0;
    memcpy(&n_kv_max, ((const int32_t *) op->op_params) + 4, sizeof(n_kv_max));

    return n_kv_max;
}

// structural conditions for the sparse path: a positive hint, a mask and vec kernels for (type, dk, dv)
// independent of the hint magnitude, so the index scratch reserved for a graph stays valid when the hint changes
static bool ggml_metal_op_flash_attn_ext_sparse_eligible(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // K/V row lists and the indexed bias are handled by the dense kernels, not by the sparse path
    if (op->src[5] != nullptr || ggml_flash_attn_ext_has_indexed_bias(op)) {
        return false;
    }

    if (ggml_metal_op_flash_attn_ext_n_kv_max_hint(op) <= 0) {
        return false;
    }

    // the sparse indices are gathered from the mask
    if (!op->src[3]) {
        return false;
    }

    // vec kernel instantiations exist for these (type, dk, dv) combinations only
    const int64_t dk = op->src[1]->ne[0];
    const int64_t dv = op->src[2]->ne[0];

    const bool dk_dv_ok = (dk == 32  && dv == 32)  ||
                          (dk == 64  && dv == 64)  ||
                          (dk == 96  && dv == 96)  ||
                          (dk == 96  && dv == 64)  ||
                          (dk == 128 && dv == 128) ||
                          (dk == 128 && dv == 96)  ||
                          (dk == 192 && dv == 128) ||
                          (dk == 192 && dv == 192) ||
                          (dk == 256 && dv == 256) ||
                          (dk == 320 && dv == 256) ||
                          (dk == 512 && dv == 512) ||
                          (dk == 576 && dv == 512);

    if (!dk_dv_ok) {
        return false;
    }

    switch (op->src[1]->type) {
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F32:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q8_0:
            break;
        default:
            return false;
    }

    return true;
}

// returns the n_kv_max used by the sparse kernels for this op, or 0 for the dense path
// the mask (src[3]) remains the single source of truth, n_kv_max only bounds the finite entries per row;
// the cutoff applies to the raw hint, the result is clamped to the mask width (the hint may exceed it, e.g. qwen4exp)
static int ggml_metal_op_flash_attn_ext_n_kv_max_sparse(const ggml_tensor * op) {
    if (!ggml_metal_op_flash_attn_ext_sparse_eligible(op)) {
        return 0;
    }

    const int32_t n_kv_max = ggml_metal_op_flash_attn_ext_n_kv_max_hint(op);

    if (n_kv_max > OP_FLASH_ATTN_EXT_SPARSE_NKV_MAX) {
        return 0;
    }

    return std::min<int32_t>(n_kv_max, op->src[3]->ne[0]);
}

// in some models (e.g. MLA-based), V is a view of K (the first ne20 elements of each K row);
// the dequantized V is then a view of the dequantized K and does not need its own dequant or scratch
// - ref: https://github.com/ggml-org/llama.cpp/pull/13435
static bool ggml_metal_op_flash_attn_ext_v_is_view_of_k(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * K = op->src[1];
    const ggml_tensor * V = op->src[2];

    return V->view_src && (V->view_src == K || (V->view_src == K->view_src && V->view_offs == K->view_offs));
}

// size of the F16 dequantized K tensor; the dequantized V tensor follows it in the same scratch buffer
static size_t ggml_metal_op_flash_attn_ext_kv_f16_k_size(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);

    return GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*ne11*ne12*ne13, 16);
}

size_t ggml_metal_op_flash_attn_ext_extra_pad(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;
    const bool use_kv_f16 = ggml_metal_op_flash_attn_ext_use_kv_f16(op);

    // when the KV is dequantized to F16, the pad kernel copies the tail chunk from the F16 scratch buffer
    // note: when V is a view of K, the dequantized V is read from the dequantized K with K's row stride
    const bool v_is_view_of_k = use_kv_f16 && ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    uint64_t nb11_pad = nb11;
    uint64_t nb21_pad = nb21;

    if (use_kv_f16) {
        nb11_pad = sizeof(ggml_fp16_t)*ne10;
        nb21_pad = sizeof(ggml_fp16_t)*(v_is_view_of_k ? ne10 : ne20);
    }

    // note: the non-vec kernel requires more extra memory, so always reserve for it
    GGML_ASSERT(OP_FLASH_ATTN_EXT_NCPSG >= OP_FLASH_ATTN_EXT_VEC_NCPSG);

    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (false) {
        // note: always reserve the padding space to avoid graph reallocations
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_VEC_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_VEC_NCPSG*(
                nb11_pad*ne12*ne13 +
                nb21_pad*ne22*ne23 +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    } else {
        //const bool has_kvpad = ne11 % OP_FLASH_ATTN_EXT_NCPSG != 0;
        const bool has_kvpad = true;

        if (has_kvpad) {
            res += OP_FLASH_ATTN_EXT_NCPSG*(
                nb11_pad*ne12*ne13 +
                nb21_pad*ne22*ne23 +
                (has_mask ? ggml_type_size(GGML_TYPE_F16)*ne31*ne32*ne33 : 0));
        }
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_blk(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    size_t res = 0;

    const bool has_mask = op->src[3] != nullptr;

    if (!has_mask) {
        return res;
    }

    // the vec layout is the larger one: reserve it whenever the vec kernel may run, so the size does not change when
    // the KV split moves the batch to the non-vec kernel
    const bool is_vec = ggml_metal_op_flash_attn_ext_vec_eligible(op);

    // this optimization is not useful for the vector kernels
    // note: always reserve the blk buffer to avoid graph reallocations
    //if (is_vec) {
    //    return res;
    //}

    const int nqptg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NQPSG : OP_FLASH_ATTN_EXT_NQPSG;
    const int ncpsg = is_vec ? OP_FLASH_ATTN_EXT_VEC_NCPSG : OP_FLASH_ATTN_EXT_NCPSG;

    const int64_t ne1 = (ne01 + nqptg - 1)/nqptg;
    const int64_t ne0 = (ne30 + ncpsg - 1)/ncpsg;

    res += GGML_PAD(ggml_type_size(GGML_TYPE_I8)*ne0*ne1*ne32*ne33, 32);

    return res;
}

// the workgroups of kernel_flash_attn_ext_rows_tensor: about GGML_METAL_FA_ROWS_TENSOR_TG threadgroups (256), at most 32
// and one step of the list each
static int32_t ggml_metal_op_flash_attn_ext_rows_tensor_nwg(const ggml_tensor * op) {
    static const int64_t tg_target = getenv("GGML_METAL_FA_ROWS_TENSOR_TG") ? atoi(getenv("GGML_METAL_FA_ROWS_TENSOR_TG")) : 256;

    const int64_t ne01 = op->src[0]->ne[1];
    const int64_t ne03 = op->src[0]->ne[3];
    const int64_t ne12 = op->src[1]->ne[2];
    const int64_t nrt  = ne01 % 2 == 0 ? 2 : 1; // query rows of a threadgroup

    const int64_t n_steps = op->src[5]->ne[0]/OP_FLASH_ATTN_EXT_ROWS_TENSOR_C;
    const int64_t n_base  = ne12*(ne01/nrt)*ne03;

    return (int32_t) std::max<int64_t>(1, std::min<int64_t>({32, n_steps, (std::max<int64_t>(1, tg_target) + n_base - 1)/n_base}));
}

size_t ggml_metal_op_flash_attn_ext_extra_tmp(const ggml_tensor * op, bool has_tensor) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
  //GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
  //GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);

    // kv_rows lists on the matrix units: the workgroups that kernel_flash_attn_ext_rows_tensor runs, for all the query
    // rows. prompt steps on lists of 2 tokens put the tokens in ne03, where the 32 workgroups of the vec kernel below
    // would reserve 32x what the one workgroup of a prompt-size grid writes (Qwen4-35B-A3B at -ub 2048: 32 MiB, not 1.0 GiB)
    if (op->src[5] != nullptr && ggml_metal_op_flash_attn_ext_use_rows_tensor(op, has_tensor)) {
        const int64_t nwg = ggml_metal_op_flash_attn_ext_rows_tensor_nwg(op);

        return ggml_type_size(GGML_TYPE_F32)*((int64_t) ne01*ne02*ne03*nwg*(ne20 + 2));
    }

    size_t res = 0;

    // note: always reserve the temp buffer to avoid graph reallocations
    //if (ggml_metal_op_flash_attn_ext_use_vec(op)) {
    if (true) {
        const int64_t nwg = 32;
        const int64_t ne01_max = std::min(ne01, 32);

        // temp buffer for writing the results from each workgroup
        // - ne20: the size of the Value head
        // -  + 2: the S and M values for each intermediate result
        res += ggml_type_size(GGML_TYPE_F32)*(ne01_max*ne02*ne03*nwg*(ne20 + 2));
    }

    return res;
}

size_t ggml_metal_op_flash_attn_ext_extra_kv_f16(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    // note: always reserve the temp buffer to avoid graph reallocations
    //if (!ggml_metal_op_flash_attn_ext_use_kv_f16(op)) {
    //    return 0;
    //}

    // except for K/V row lists on the vec kernel (no KV split with lists), which reads the listed rows in place and
    // dequantizes inline: K/V views of the whole cache (llama's kv_view_all) would reserve every cell here
    if (op->src[5] != nullptr && ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return 0;
    }

    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const size_t k_size = ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

    // when V is a view of K, the dequantized V is a view of the dequantized K
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);
    if (v_is_view_of_k) {
        return k_size;
    }

    const size_t v_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne20*ne21*ne22*ne23, 16);

    return k_size + v_size;
}

// size of the sparse index lists: one list of KV indices per mask row,
// padded with -1 up to a multiple of OP_FLASH_ATTN_EXT_VEC_NCPSG
// sized from the mask width and not from the hint: the hint can change between graphs of the same
// context (e.g. llama_set_causal_attn) and the buffer reserved for the first graph has to fit the others
size_t ggml_metal_op_flash_attn_ext_extra_idx(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    if (!ggml_metal_op_flash_attn_ext_sparse_eligible(op)) {
        return 0;
    }

    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);

    const int n_kv_max_padded = GGML_PAD(std::min(ne30, OP_FLASH_ATTN_EXT_SPARSE_NKV_MAX), OP_FLASH_ATTN_EXT_VEC_NCPSG);

    return GGML_PAD(sizeof(int32_t)*(size_t) n_kv_max_padded*ne31*ne32*ne33, 16);
}

// size of the contiguous F16 buffers holding the K/V rows referenced by the kv_rows lists
// the attention over these buffers is a standard dense op (no per-tile gather in the main kernel)
size_t ggml_metal_op_flash_attn_ext_extra_rows(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT);

    const ggml_tensor * kv_rows = op->src[5];

    // the vec kernel reads the listed rows in place (the gather is for the non-vec kernel)
    if (!kv_rows || ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return 0;
    }

    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);

    const int64_t n_rows   = kv_rows->ne[0];
    const int64_t n_slices = kv_rows->ne[1];

    // note: when V is a view of K, the gathered V is read from the gathered K, so only K is gathered
    const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

    const size_t k_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*n_rows*ne12*n_slices, 16);
    const size_t v_size = v_is_view_of_k ? 0 : GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne20*n_rows*ne22*n_slices, 16);

    return k_size + v_size;
}

// kv_rows lists of the few query rows that take the vec kernel, on the matrix units (kernel_flash_attn_ext_rows_tensor):
// a threadgroup takes the GQA query heads of one KV head for 1-2 query rows of a list, so that they share each K/V row
// it gathers. F16 K/V, heads of 256, a GQA of 8 and no sinks, ALiBi, softcap or indexed bias (Qwen4-35B-A3B's QSA:
// 82.5 -> 45.7 us a call at 8 sequences x 4 verify rows on an M5 Ultra). GGML_METAL_FA_ROWS_TENSOR=0 keeps the vec kernel.
// The kernel reads q as float4 and the K/V rows as uint4: 16-byte strides and view offsets (the Metal buffer bases are
// 32-byte aligned). The rows of the list index K and V as in ggml_flash_attn_ext_rows (ggml.h): negative is padding,
// the others must be rows of the views, as on the other backends
bool ggml_metal_op_flash_attn_ext_use_rows_tensor(const ggml_tensor * op, bool has_tensor) {
    static const bool enabled = getenv("GGML_METAL_FA_ROWS_TENSOR") == nullptr || atoi(getenv("GGML_METAL_FA_ROWS_TENSOR")) != 0;
    // heads of 128 too (Qwen4-35B-A3B's DFlash2 draft: 16 query heads over 2 KV heads); GGML_METAL_FA_ROWS_TENSOR_128=0
    // keeps them on the vec kernel
    static const bool heads128 = getenv("GGML_METAL_FA_ROWS_TENSOR_128") == nullptr || atoi(getenv("GGML_METAL_FA_ROWS_TENSOR_128")) != 0;

    if (!enabled || !has_tensor || op->src[5] == nullptr || op->src[3] == nullptr || op->src[4] != nullptr ||
        ggml_flash_attn_ext_has_indexed_bias(op) || !ggml_metal_op_flash_attn_ext_use_vec(op)) {
        return false;
    }

    float max_bias;
    float logit_softcap;
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const ggml_tensor * mask = op->src[3];
    const ggml_tensor * rows = op->src[5];

    return max_bias == 0.0f && logit_softcap == 0.0f &&
        k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 &&
        k->ne[0] == q->ne[0] && v->ne[0] == q->ne[0] && (q->ne[0] == 256 || (q->ne[0] == 128 && heads128)) &&
        k->nb[0] == sizeof(ggml_fp16_t) && v->nb[0] == sizeof(ggml_fp16_t) &&
        k->nb[1] % 16 == 0 && v->nb[1] % 16 == 0 && k->nb[2] % 16 == 0 && v->nb[2] % 16 == 0 &&
        q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && q->nb[3] % 16 == 0 &&
        q->view_offs % 16 == 0 && k->view_offs % 16 == 0 && v->view_offs % 16 == 0 &&
        k->ne[3] == 1 && v->ne[3] == 1 &&
        q->ne[2] % k->ne[2] == 0 && q->ne[2]/k->ne[2] == 8 &&
        (q->ne[1] == 1 || q->ne[1] % 2 == 0) &&
        rows->ne[0] % OP_FLASH_ATTN_EXT_ROWS_TENSOR_C == 0 &&
        mask->ne[2] == 1 && q->ne[3] % mask->ne[3] == 0 &&
        op->type == GGML_TYPE_F32;
}

// kv_rows lists shared by 2, 4 or 8 query rows (ggml_top_k_rows with n_group > 1: the live entries first, then the
// padding) on simdgroup matrices, for the GPUs without the tensor API (kernel_flash_attn_ext_rows_sg): a threadgroup takes
// the 8 query heads of one KV head for every query row of a slice, so that they share each K/V row it gathers, where the
// sparse vec kernel of a prompt's dense mask reads a query's cells once per head (Qwen4-35B-A3B's QSA). F16 K/V, heads of
// 256, a GQA of 8 and no sinks, ALiBi, softcap or indexed bias. any_rows: the query rows a slice of this op may have, for
// llama's choice of the list size. GGML_METAL_FA_ROWS_SG=0 keeps the vec kernel
// threadgroup memory of kernel_flash_attn_ext_rows_sg for nrt query rows: the stage of C rows, probabilities, masks,
// row scales, flag
size_t ggml_metal_op_flash_attn_ext_rows_sg_smem(int32_t nrt, int64_t dk, int64_t dv) {
    const size_t c = OP_FLASH_ATTN_EXT_ROWS_SG_C;
    const size_t m = (size_t) nrt*OP_FLASH_ATTN_EXT_ROWS_SG_GQA;

    return GGML_PAD(c*std::max(dk, dv)*sizeof(ggml_fp16_t) + m*c*sizeof(ggml_fp16_t) + (size_t) nrt*c*sizeof(ggml_fp16_t) +
            m*sizeof(float) + 16, 16);
}

bool ggml_metal_op_flash_attn_ext_use_rows_sg(const ggml_tensor * op, const ggml_metal_device_props * props, bool any_rows) {
    static const bool enabled = getenv("GGML_METAL_FA_ROWS_SG") == nullptr || atoi(getenv("GGML_METAL_FA_ROWS_SG")) != 0;

    if (!enabled || props->has_tensor || !props->has_simdgroup_mm || op->op != GGML_OP_FLASH_ATTN_EXT ||
        op->src[5] == nullptr || op->src[3] == nullptr || op->src[4] != nullptr || ggml_flash_attn_ext_has_indexed_bias(op)) {
        return false;
    }

    float max_bias;
    float logit_softcap;
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    const ggml_tensor * q    = op->src[0];
    const ggml_tensor * k    = op->src[1];
    const ggml_tensor * v    = op->src[2];
    const ggml_tensor * mask = op->src[3];
    const ggml_tensor * rows = op->src[5];

    constexpr int64_t dk = OP_FLASH_ATTN_EXT_ROWS_SG_DK;

    // the kernel gathers K/V rows in 16-byte (uint4) loads, scans the lists in int4 loads and loads Q in 8x8 float
    // blocks: the start of each view must be aligned as well as its strides (a buffer's base is page-aligned, so data
    // is the offset that counts; an unallocated tensor of a probe has none)
    const auto aligned = [](const ggml_tensor * t, size_t a) { return ((uintptr_t) t->data) % a == 0; };

    // the threadgroup memory of the most query rows a slice may have
    const int32_t nrt_max = any_rows ? 8 : (int32_t) q->ne[1];

    return max_bias == 0.0f && logit_softcap == 0.0f &&
        k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16 && mask->type == GGML_TYPE_F16 &&
        k->ne[0] == dk && v->ne[0] == dk && q->ne[0] == dk &&
        k->nb[0] == sizeof(ggml_fp16_t) && v->nb[0] == sizeof(ggml_fp16_t) &&
        k->nb[1] % 16 == 0 && v->nb[1] % 16 == 0 && k->nb[2] % 16 == 0 && v->nb[2] % 16 == 0 &&
        q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && q->nb[3] % 16 == 0 &&
        mask->nb[0] == sizeof(ggml_fp16_t) && mask->nb[1] % 4 == 0 &&
        aligned(k, 16) && aligned(v, 16) && aligned(q, 16) && aligned(rows, 16) &&
        k->ne[3] == 1 && v->ne[3] == 1 &&
        q->ne[2] % k->ne[2] == 0 && q->ne[2]/k->ne[2] == OP_FLASH_ATTN_EXT_ROWS_SG_GQA &&
        (any_rows || q->ne[1] == 2 || q->ne[1] == 4 || q->ne[1] == 8) && mask->ne[1] >= q->ne[1] &&
        ggml_metal_op_flash_attn_ext_rows_sg_smem(nrt_max, dk, dk) <= props->max_theadgroup_memory_size &&
        rows->ne[0] % OP_FLASH_ATTN_EXT_ROWS_SG_C == 0 &&
        mask->ne[2] == 1 && q->ne[3] % mask->ne[3] == 0 &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op);
}

// grouping the heads pays off when the K/V reads dominate: a single tile of query rows over an F16 cache
// the sparse index lists live past a head's shared memory, so they rule it out
// with kv_rows lists of several slices only for heads of 256 or more: concurrent sequences decode into interleaved cells,
// and their scattered lists run faster ungrouped with heads of 128 (M5 Ultra, 8 slices of 4096 rows: 280 -> 297 us
// grouped), while heads of 256 gain (24 heads of 256 over 4: 249 -> 197 us; Qwen4-35B-A3B's QSA rows, 8 tokens over
// 512 rows: 41 -> 24 us with the workgroups below)
// kv_rows lists with heads of 256 group at any query count: each query tile of a slice shares its K/V pass across the
// heads (Qwen4-35B-A3B's QSA, one list per 8 tokens over 2560 rows: 94 -> 30 us)
static bool ggml_metal_op_flash_attn_ext_vec_can_group_heads(const ggml_tensor * op, bool use_sparse, bool has_rows, int nqptg) {
    if (use_sparse || op->src[1]->type != GGML_TYPE_F16 || op->src[2]->type != GGML_TYPE_F16) {
        return false;
    }
    if (has_rows && op->src[0]->ne[0] >= 256) {
        return true;
    }
    return (!has_rows || op->src[0]->ne[3] == 1) && op->src[0]->ne[1] <= nqptg;
}

// largest divisor of the GQA ratio n_rep that is at most nhptg_max
static int ggml_metal_op_flash_attn_ext_vec_nhptg(int64_t n_rep, int64_t nhptg_max) {
    for (int64_t nhptg = std::min(n_rep, nhptg_max); nhptg > 1; --nhptg) {
        if (n_rep % nhptg == 0) {
            return nhptg;
        }
    }

    return 1;
}

// the attention gate right after the attention (GGML_METAL_FUSION_UNARY_MUL: sigmoid(gate) times the attention output,
// as qwen4exp's QSA gates each head), made by the reduce of a KV split: the nodes it takes after the attention (0 or 2),
// the [DV, heads, tokens] gate view and the MUL. its output must be apart from the gate and the temp buffer, and dst itself
// or apart from it. GGML_METAL_FA_GATE=0 keeps the gate kernel
static int ggml_metal_op_flash_attn_ext_gate(ggml_metal_op_t ctx, int idx, const ggml_tensor * op,
        const ggml_tensor ** gate_out, const ggml_tensor ** mul_out) {
    static const bool enabled = getenv("GGML_METAL_FA_GATE") == nullptr || atoi(getenv("GGML_METAL_FA_GATE")) != 0;

    if (!enabled || !ctx->use_fusion() || idx + 2 >= ctx->n_nodes()) {
        return 0;
    }

    int n = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx + 1, GGML_METAL_FUSION_FULL, &n);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_UNARY_MUL || n != 2) {
        return 0;
    }

    const ggml_tensor * un  = ctx->node(idx + 1);
    const ggml_tensor * mul = ctx->node(idx + 2);
    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SIGMOID || (mul->src[0] == un) == (mul->src[1] == un)) {
        return 0;
    }

    const ggml_tensor * x    = mul->src[0] == un ? mul->src[1] : mul->src[0];
    const ggml_tensor * gate = un->src[0];

    const int64_t DV = op->ne[0];
    const int64_t H  = op->ne[1];
    const int64_t T  = op->ne[2]*op->ne[3];

    // x is the attention output as is, the gate [DV, H, T] f32 rows of float4s with equally spaced tokens
    if ((x != op && !(x->view_src == op && x->view_offs == 0 && ggml_is_contiguous(x))) || ggml_nelements(x) != ggml_nelements(op) ||
        x->ne[0] != DV || op->type != GGML_TYPE_F32 || !ggml_is_contiguous(op) ||
        gate->type != GGML_TYPE_F32 || gate->ne[0] != DV || gate->ne[1] != H || gate->ne[2]*gate->ne[3] != T ||
        gate->nb[0] != sizeof(float) || gate->nb[1] % 16 != 0 || gate->nb[2] % 16 != 0 ||
        (gate->ne[3] > 1 && gate->nb[3] != gate->nb[2]*gate->ne[2]) || ((uintptr_t) gate->data) % 16 != 0 ||
        mul->type != GGML_TYPE_F32 || !ggml_is_contiguous(mul) || ggml_nelements(mul) != ggml_nelements(op) || DV % 4 != 0) {
        return 0;
    }

    // the reduce writes the gated rows while it still reads the gate and the temp buffer past dst
    const char * m0 = (const char *) mul->data;
    const char * m1 = m0 + ggml_nbytes(mul);
    const char * d0 = (const char *) op->data;
    const char * t0 = d0 + ggml_nbytes(op); // the pad and block areas, then the temp buffer
    const char * t1 = t0 + ggml_metal_op_flash_attn_ext_extra_pad(op) + ggml_metal_op_flash_attn_ext_extra_blk(op) +
        ggml_metal_op_flash_attn_ext_extra_tmp(op, ggml_metal_device_get_props(ctx->dev)->has_tensor);
    const bool same_as_dst = m0 == d0;
    if (ggml_metal_op_tensors_overlap(mul, gate) || (m0 < t1 && t0 < m1) || (!same_as_dst && ggml_metal_op_tensors_overlap(mul, op))) {
        return 0;
    }

    *gate_out = gate;
    *mul_out  = mul;

    return 2;
}

// combine the unnormalized results that nwg workgroups wrote to the temp buffer into dst, and with a gate the gated
// rows into out (see ggml_metal_op_flash_attn_ext_gate)
static void ggml_metal_op_flash_attn_ext_reduce(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_buffer_id bid_tmp, ggml_metal_buffer_id bid_dst, int32_t nwg,
        const ggml_tensor * gate = nullptr, const ggml_tensor * out = nullptr) {
    GGML_TENSOR_LOCALS(int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(int32_t, ne,  op,         ne);

    // sanity checks
    assert(ggml_metal_op_flash_attn_ext_extra_tmp(op, ggml_metal_device_get_props(ctx->dev)->has_tensor) != 0);

    GGML_ASSERT(ne01*ne02*ne03 == ne1*ne2*ne3);
    GGML_ASSERT((uint64_t)ne1*ne2*ne3 <= (1u << 31));

    // sync with the kernel that wrote the temp buffer
    ggml_metal_op_concurrency_reset(ctx);

    const int32_t nrows = ne1*ne2*ne3;

    ggml_metal_kargs_flash_attn_ext_vec_reduce args = {
        /*.nrows =*/ nrows,
        /*.ne1   =*/ (int32_t) ne1,
        /*.nbg1  =*/ gate ? gate->nb[1] : 0,
        /*.nbg2  =*/ gate ? gate->nb[2] : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_vec_reduce(ctx->lib, op, op->src[2]->ne[0], nwg, gate != nullptr);

    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_tmp, 1);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_dst, 2);
    ggml_metal_encoder_set_buffer  (ctx->enc, gate ? ggml_metal_get_buffer_id(gate) : bid_dst, 3);
    ggml_metal_encoder_set_buffer  (ctx->enc, out  ? ggml_metal_get_buffer_id(out)  : bid_dst, 4);

    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, nrows, 1, 1, 32*nwg, 1, 1);
}

int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // the nodes of an attention gate made by the reduce (see ggml_metal_op_flash_attn_ext_gate)
    int n_gate = 0;

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, op->src[2], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, op->src[2], nb);
    GGML_TENSOR_LOCALS( int32_t, ne3, op->src[3], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb3, op->src[3], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS( int32_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[1]->type == op->src[2]->type);

    //GGML_ASSERT(ggml_are_same_shape (src1, src2));
    GGML_ASSERT(ne11 == ne21);
    GGML_ASSERT(ne12 == ne22);

    GGML_ASSERT(!op->src[3] || op->src[3]->type == GGML_TYPE_F16);
    GGML_ASSERT(!op->src[3] || op->src[3]->ne[1] >= op->src[0]->ne[1] &&
            "the Flash-Attention Metal kernel requires the mask to be at least n_queries big");

    // K/V row lists (ggml_flash_attn_ext_rows): src[5] holds one list of cache rows per q slice
    // the attention loops then run over the mask columns and read K/V rows through the lists
    const ggml_tensor * kv_rows = op->src[5];
    const bool has_rows = kv_rows != nullptr;

    GGML_ASSERT(!has_rows || (kv_rows->type == GGML_TYPE_I32 && ggml_is_contiguous(kv_rows)));
    GGML_ASSERT(!has_rows || (kv_rows->ne[1] == ne03 && kv_rows->ne[2] == 1 && kv_rows->ne[3] == 1));
    GGML_ASSERT(!has_rows || op->src[3]);

    // the loop bound over the mask columns / K/V row lists
    const int64_t ne11_attn = has_rows ? kv_rows->ne[0] : ne11;

    // the row lists are padded by the KV cache to a multiple of 256 (supports_op rejects other lengths), so the pad path never triggers
    GGML_ASSERT(!has_rows || ne11_attn % OP_FLASH_ATTN_EXT_NCPSG == 0);
    GGML_ASSERT(!has_rows || ne11_attn % OP_FLASH_ATTN_EXT_VEC_NCPSG == 0);

    float scale;
    float max_bias;
    float logit_softcap;

    memcpy(&scale,         ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias,      ((const int32_t *) op->op_params) + 1, sizeof(max_bias));
    memcpy(&logit_softcap, ((const int32_t *) op->op_params) + 2, sizeof(logit_softcap));

    if (logit_softcap != 0.0f) {
        scale /= logit_softcap;
    }

    const bool has_mask  = op->src[3] != NULL;
    const bool has_sinks = op->src[4] != NULL;

    const bool has_indexed_bias = ggml_flash_attn_ext_has_indexed_bias(op);

    const ggml_tensor * bias_table   = has_indexed_bias ? op->src[6] : nullptr;
    const ggml_tensor * bias_indices = has_indexed_bias ? op->src[7] : nullptr;

    GGML_ASSERT(!has_indexed_bias || (has_mask && bias_table && bias_indices));

    const int32_t bias_n_bins       = has_indexed_bias ? (int32_t) bias_table->ne[0] : 0;
    const int32_t bias_n_keys       = has_indexed_bias ? (int32_t) bias_indices->ne[0] : 0;
    const int32_t bias_query_stride = has_indexed_bias ? (int32_t) (bias_table->ne[0]*bias_table->ne[1]) : 0;

    GGML_ASSERT(!has_rows || has_mask);
    const bool has_bias  = max_bias != 0.0f;
    const bool has_scap  = logit_softcap != 0.0f;

    const uint32_t n_head      = op->src[0]->ne[2];
    const  int32_t n_head_log2 = 1u << (uint32_t) floorf(log2f((float) n_head));

    const float m0 = powf(2.0f, -(max_bias       ) / n_head_log2);
    const float m1 = powf(2.0f, -(max_bias / 2.0f) / n_head_log2);

    GGML_ASSERT(ne01 < 65536);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_src2 = ggml_metal_get_buffer_id(op->src[2]);
    ggml_metal_buffer_id bid_src3 = has_mask  ? ggml_metal_get_buffer_id(op->src[3]) : bid_src0;
    ggml_metal_buffer_id bid_src4 = has_sinks ? ggml_metal_get_buffer_id(op->src[4]) : bid_src0;
    ggml_metal_buffer_id bid_src6 = has_indexed_bias ? ggml_metal_get_buffer_id(bias_table)   : bid_src0;
    ggml_metal_buffer_id bid_src7 = has_indexed_bias ? ggml_metal_get_buffer_id(bias_indices) : bid_src0;

    ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_pad = bid_dst;
    bid_pad.offs += ggml_nbytes(op);

    ggml_metal_buffer_id bid_blk = bid_pad;
    bid_blk.offs += ggml_metal_op_flash_attn_ext_extra_pad(op);

    ggml_metal_buffer_id bid_tmp = bid_blk;
    bid_tmp.offs += ggml_metal_op_flash_attn_ext_extra_blk(op);

    ggml_metal_buffer_id bid_kv_f16 = bid_tmp;
    bid_kv_f16.offs += ggml_metal_op_flash_attn_ext_extra_tmp(op, props_dev->has_tensor);

    // sparse path: gather the finite mask entries into index lists and run the vec kernels over them
    const int n_kv_max_sparse = ggml_metal_op_flash_attn_ext_n_kv_max_sparse(op);
    const bool use_sparse = n_kv_max_sparse > 0;
    const int n_kv_max_padded = use_sparse ? GGML_PAD(n_kv_max_sparse, OP_FLASH_ATTN_EXT_VEC_NCPSG) : 0;

    const bool use_vec = ggml_metal_op_flash_attn_ext_use_vec(op);

    // with kv_rows and a few query rows (KV split), the half8x8 kernel reads the K/V rows through the lists, since a
    // gather pass over all the listed rows costs more than the attention. the blk pass flags the blocks of consecutive
    // rows in the list of each mask slice. large heads keep the gather: the kernel needs extra threadgroup memory for
    // the scattered blocks of the lists
    const bool rows_direct = has_rows && ggml_metal_op_flash_attn_ext_use_kv_split(op) &&
        !ggml_metal_op_flash_attn_ext_use_tensor(op, props_dev->has_tensor) && ne00 < 512 && ne33 == ne03;

    // otherwise the non-vec path gathers the referenced rows into a contiguous F16 buffer and
    // attends over it with the F16 kernel - quantized KV is first dequantized with the F16 pass
    const bool rows_gather = has_rows && !use_vec && !rows_direct;

    // the vec kernels dequantize the KV inline; no need for the F16 dequant pass in the sparse path
    const bool dequant_kv = !use_sparse && (rows_gather ?
        ggml_is_quantized(op->src[1]->type) : ggml_metal_op_flash_attn_ext_use_kv_f16(op));

    const bool use_kv_f16 = !use_sparse && (rows_gather ? true : dequant_kv);

    ggml_metal_buffer_id bid_idx = bid_kv_f16;
    bid_idx.offs += ggml_metal_op_flash_attn_ext_extra_kv_f16(op);

    // contiguous K/V buffers holding the rows referenced by the kv_rows lists
    ggml_metal_buffer_id bid_rows = bid_idx;
    bid_rows.offs += ggml_metal_op_flash_attn_ext_extra_idx(op);

    ggml_metal_buffer_id bid_k = bid_src1;
    ggml_metal_buffer_id bid_v = bid_src2;

    uint64_t nb10_attn = nb10;
    uint64_t nb11_attn = nb11;
    uint64_t nb12_attn = nb12;
    uint64_t nb13_attn = nb13;
    uint64_t nb20_attn = nb20;
    uint64_t nb21_attn = nb21;
    uint64_t nb22_attn = nb22;
    uint64_t nb23_attn = nb23;

    if (dequant_kv) {
        assert(ggml_metal_op_flash_attn_ext_extra_kv_f16(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        const int64_t nblocks1_64 = (ne10/ggml_blck_size(op->src[1]->type))*(int64_t) ne11*ne12*ne13;
        GGML_ASSERT(nblocks1_64 <= INT32_MAX);
        const int32_t nblocks1 = nblocks1_64;

        ggml_metal_buffer_id bid_v_f16 = bid_kv_f16;
        bid_v_f16.offs += ggml_metal_op_flash_attn_ext_kv_f16_k_size(op);

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_kv_f16(lib, op);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);

        // K
        ggml_metal_kargs_flash_attn_ext_kv_f16 args_k = {
            /*.ne0    =*/ ne10,
            /*.ne1    =*/ ne11,
            /*.ne2    =*/ ne12,
            /*.ne3    =*/ ne13,
            /*.nb0    =*/ nb10,
            /*.nb1    =*/ nb11,
            /*.nb2    =*/ nb12,
            /*.nb3    =*/ nb13,
            /*.nblocks =*/ nblocks1,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args_k, sizeof(args_k), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src1,        1);
        ggml_metal_encoder_set_buffer  (enc, bid_kv_f16, 2);

        ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks1 + nth - 1)/nth, 1, 1, nth, 1, 1);

        // V (skip when V is a view of K: the dequantized V is a view of the dequantized K)
        if (!v_is_view_of_k) {
            const int64_t nblocks2_64 = (ne20/ggml_blck_size(op->src[2]->type))*(int64_t) ne21*ne22*ne23;
            GGML_ASSERT(nblocks2_64 <= INT32_MAX);
            const int32_t nblocks2 = nblocks2_64;

            ggml_metal_kargs_flash_attn_ext_kv_f16 args_v = {
                /*.ne0    =*/ ne20,
                /*.ne1    =*/ ne21,
                /*.ne2    =*/ ne22,
                /*.ne3    =*/ ne23,
                /*.nb0    =*/ nb20,
                /*.nb1    =*/ nb21,
                /*.nb2    =*/ nb22,
                /*.nb3    =*/ nb23,
                /*.nblocks =*/ nblocks2,
            };

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args_v, sizeof(args_v), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src2,        1);
            ggml_metal_encoder_set_buffer  (enc, bid_v_f16,       2);

            ggml_metal_encoder_dispatch_threadgroups(enc, (nblocks2 + nth - 1)/nth, 1, 1, nth, 1, 1);
        }

        // the pad and attention kernels read the dequantized KV
        ggml_metal_op_concurrency_reset(ctx);

        bid_k = bid_kv_f16;
        bid_v = v_is_view_of_k ? bid_k : bid_v_f16;

        // contiguous F16 layout of the dequantized K
        nb10_attn = sizeof(ggml_fp16_t);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the dequantized V is read from the dequantized K with K's strides
        if (v_is_view_of_k) {
            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            // contiguous F16 layout of the dequantized V
            nb20_attn = sizeof(ggml_fp16_t);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne21;
            nb23_attn = nb22_attn*ne22;
        }
    }

    // with kv_rows, gather the cache rows referenced by the lists into contiguous F16 buffers
    // the attention then runs as a standard dense op over the gathered rows (tensor or half8x8 kernel)
    if (rows_gather) {
        assert(ggml_metal_op_flash_attn_ext_extra_rows(op) != 0);

        const bool v_is_view_of_k = ggml_metal_op_flash_attn_ext_v_is_view_of_k(op);

        GGML_ASSERT(ne20 % 4 == 0);

        const size_t k_size = GGML_PAD(sizeof(ggml_fp16_t)*(size_t) ne10*ne11_attn*ne12*ne03, 16);

        ggml_metal_kargs_flash_attn_ext_rows args0 = {
            /*.ne11    =*/ (int32_t) ne11_attn,
            /*.ne_12_2 =*/ ne12,
            /*.ne10    =*/ ne10,
            /*.ne20    =*/ v_is_view_of_k ? 0 : ne20, // the gathered V is a view of the gathered K
            /*.v_off   =*/ k_size,
            /*.nb11    =*/ nb11_attn,
            /*.nb12    =*/ nb12_attn,
            /*.nb21    =*/ nb21_attn,
            /*.nb22    =*/ nb22_attn,
        };

        auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_rows(lib, op);
        const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 64);

        ggml_metal_encoder_set_pipeline(enc, pipeline0);
        ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_k, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_v, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(kv_rows), 3);
        ggml_metal_encoder_set_buffer  (enc, bid_rows, 4);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne11_attn, ne03, 1, nth, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        // contiguous F16 layout of the gathered rows: [DK, n_rows, n_head_kv, n_streams]
        bid_k = bid_rows;

        nb10_attn = sizeof(ggml_fp16_t);
        nb11_attn = nb10_attn*ne10;
        nb12_attn = nb11_attn*ne11_attn;
        nb13_attn = nb12_attn*ne12;

        // if V is a view of K, the gathered V is read from the gathered K with K's strides
        if (v_is_view_of_k) {
            bid_v = bid_k;

            nb20_attn = nb10_attn;
            nb21_attn = nb11_attn;
            nb22_attn = nb12_attn;
            nb23_attn = nb13_attn;
        } else {
            bid_v = bid_rows;
            bid_v.offs += k_size;

            nb20_attn = sizeof(ggml_fp16_t);
            nb21_attn = nb20_attn*ne20;
            nb22_attn = nb21_attn*ne11_attn;
            nb23_attn = nb22_attn*ne22;
        }
    }

    // prefill with F16 K/V and head size 256: mul_mm-like layout, 30% faster than the half8x8 kernel at long KV
    // (GGML_METAL_FA_TB=0 falls back to the half8x8 kernel; devices that use the tensor API kernel keep it)
    // not with kv_rows lists: the kernel takes ne11 as the KV length and the K/V layout from before the gather
    static const bool fa_tb_env = !getenv("GGML_METAL_FA_TB") || atoi(getenv("GGML_METAL_FA_TB")) != 0;
    const bool use_tb = fa_tb_env && !use_sparse && !has_rows && !ggml_metal_op_flash_attn_ext_use_vec(op) &&
        !ggml_metal_op_flash_attn_ext_use_tensor(op, props_dev->has_tensor) &&
        (use_kv_f16 || op->src[1]->type == GGML_TYPE_F16) &&
        ne00 == 256 && ne20 == 256 && ne11 % 64 == 0 && ne01 >= 32 && ne02 % ne12 == 0 && ne03 % ne13 == 0 &&
        nb10_attn == sizeof(ggml_fp16_t) && nb20_attn == sizeof(ggml_fp16_t) &&
        has_mask && !has_sinks && !has_bias && !has_scap && !has_indexed_bias;

    if (use_tb) {
        const char * name = "kernel_flash_attn_ext_tb_f16_dk256_bk64";

        ggml_metal_pipeline_with_params pipeline = ggml_metal_library_get_pipeline(lib, name);
        if (!pipeline.pipeline) {
            ggml_metal_cv_t cv = ggml_metal_cv_init();
            pipeline = ggml_metal_library_compile_pipeline(lib, name, name, cv);
            ggml_metal_cv_free(cv);
        }

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ ne11,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ (int32_t) (nb11_attn/nb10_attn),
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ (int32_t) (nb21_attn/nb20_attn),
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.bias_n_bins       =*/ bias_n_bins,
            /*.bias_n_keys       =*/ bias_n_keys,
            /*.bias_query_stride =*/ bias_query_stride,
        };

        // staged Q (32 rows of half), S (32 x 64 floats) and the per-row rescale factors, padded as in the kernel
        const size_t smem = 32*(ne00 + 8)*sizeof(ggml_fp16_t) + (32*(64 + 4) + 32)*sizeof(float);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  5);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(smem, 16), 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 31)/32, ne02, ne03, 32, 8, 1);

        return 1;
    }

    ggml_metal_pipeline_with_params pipeline_rows_sg = {};

    if (!use_sparse && ggml_metal_op_flash_attn_ext_use_tensor(op, props_dev->has_tensor)) {
        // tensor API kernel
        const int nqptg = ne00 >= 512 ? OP_FLASH_ATTN_EXT_TENSOR_NQPSG_LARGE : OP_FLASH_ATTN_EXT_TENSOR_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_TENSOR_NCPSG; // cache values per threadgroup
        const int nsg   = OP_FLASH_ATTN_EXT_TENSOR_NSG;

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg, ncpsg, false);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);

            const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            ggml_metal_op_concurrency_reset(ctx);
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ has_rows ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.bias_n_bins       =*/ bias_n_bins,
            /*.bias_n_keys       =*/ bias_n_keys,
            /*.bias_query_stride =*/ bias_query_stride,
        };

        // shared memory layout: queries (16-bit), scores (float), probabilities (16-bit), row scale (float), rescale flag (int)
        const size_t smem = GGML_PAD(nqptg*ne00*sizeof(ggml_fp16_t) + nqptg*ncpsg*(sizeof(float) + sizeof(ggml_fp16_t)) + nqptg*sizeof(float) + sizeof(int32_t), 16);

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_tensor(lib, op, has_mask, has_sinks, has_bias, has_scap, has_indexed_bias);

        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);
        ggml_metal_encoder_set_buffer  (enc, bid_src6, 8);
        ggml_metal_encoder_set_buffer  (enc, bid_src7, 9);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03, 32, nsg, 1);
    } else if (!use_sparse && !ggml_metal_op_flash_attn_ext_use_vec(op)) {
        // half8x8 kernel
        const int nqptg = OP_FLASH_ATTN_EXT_NQPSG; // queries per threadgroup
        const int ncpsg = OP_FLASH_ATTN_EXT_NCPSG; // cache values per simdgroup

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg  % 8  == 0);
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = ne11_attn % ncpsg != 0;

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/ne11,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/ne13,
                /*.nb11    =*/nb11_attn,
                /*.nb12    =*/nb12_attn,
                /*.nb13    =*/nb13_attn,
                /*.nb21    =*/nb21_attn,
                /*.nb22    =*/nb22_attn,
                /*.nb23    =*/nb23_attn,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max(ne13, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (has_mask) {
            assert(ggml_metal_op_flash_attn_ext_extra_blk(op) != 0);

            ggml_metal_kargs_flash_attn_ext_blk args0 = {
                /*.ne01 =*/ ne01,
                /*.ne30 =*/ ne30,
                /*.ne31 =*/ ne31,
                /*.ne32 =*/ ne32,
                /*.ne33 =*/ ne33,
                /*.nb31 =*/ nb31,
                /*.nb32 =*/ nb32,
                /*.nb33 =*/ nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_blk(lib, op, nqptg, ncpsg, rows_direct);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  2);
            ggml_metal_encoder_set_buffer  (enc, rows_direct ? ggml_metal_get_buffer_id(kv_rows) : bid_src3, 3);

            const int32_t nblk1 = ((ne01 + nqptg - 1)/nqptg);
            const int32_t nblk0 = ((ne30 + ncpsg - 1)/ncpsg);

            ggml_metal_encoder_dispatch_threadgroups(enc, nblk0, nblk1, ne32*ne33, 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // the quantized K/V and the scattered blocks of the kv_rows lists are staged through a per-simdgroup scratch
        const int is_q = (!use_kv_f16 && ggml_is_quantized(op->src[1]->type)) || rows_direct ? 1 : 0;

        // shared memory layout (halfs unless noted):
        //   queries/attn/result: Q*(DK + 2*PAD2(DV,64) + 4*C)
        //   quantized KV scratch: 16*32*NSG (only when is_q)
        const int64_t dv_pad = GGML_PAD(ne20, 64);

        auto fa_smem = [&](int32_t nsg) -> size_t {
            const size_t smem_half = nqptg*(ne00 + 2*dv_pad + 4*ncpsg) + is_q*(16*32*nsg);
            return GGML_PAD(smem_half*sizeof(ggml_fp16_t), 16);
        };

        // simdgroups per threadgroup (a.k.a. warps)
        int32_t nsg = ne00 >= 512 ? 8 : 4;

        const size_t smem = fa_smem(nsg);

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ rows_gather ? ne03 : ne13, // the gathered K/V holds one copy per stream
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.bias_n_bins       =*/ bias_n_bins,
            /*.bias_n_keys       =*/ bias_n_keys,
            /*.bias_query_stride =*/ bias_query_stride,
        };

        // workgroups: with the KV split each writes its unnormalized result to the temp buffer for the reduce kernel
        const int32_t nwg = ggml_metal_op_flash_attn_ext_use_kv_split(op) ? GGML_METAL_FA_KV_SPLIT_NWG : 1;

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, rows_direct, has_indexed_bias, nsg, nwg, use_kv_f16, ns10, ns20);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, bid_pad,  6);
        ggml_metal_encoder_set_buffer  (enc, bid_blk,  7);
        ggml_metal_encoder_set_buffer  (enc, nwg > 1 ? bid_tmp : bid_dst, 8);
        ggml_metal_encoder_set_buffer  (enc, rows_direct ? ggml_metal_get_buffer_id(kv_rows) : bid_src0, 9);
        ggml_metal_encoder_set_buffer  (enc, bid_src6, 10);
        ggml_metal_encoder_set_buffer  (enc, bid_src7, 11);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02, ne03*nwg, 32, nsg, 1);

        if (nwg > 1) {
            const ggml_tensor * gate = nullptr;
            const ggml_tensor * gout = nullptr;
            n_gate = ggml_metal_op_flash_attn_ext_gate(ctx, idx, op, &gate, &gout);
            ggml_metal_op_flash_attn_ext_reduce(ctx, op, bid_tmp, bid_dst, nwg, gate, gout);
        }
    } else if (ggml_metal_op_flash_attn_ext_use_rows_sg(op, props_dev, false) &&
               (pipeline_rows_sg = ggml_metal_library_get_pipeline_flash_attn_ext_rows_sg(lib, op, ne01)).pipeline != nullptr &&
               ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_rows_sg) >= 32*ne01) {
        // kv_rows lists shared by the query rows of a slice on simdgroup matrices (kernel_flash_attn_ext_rows_sg): a
        // threadgroup per KV head and slice takes the whole list and normalizes its rows itself. the attention gate
        // stays its own ops: made in this kernel it was no faster (M3 Ultra, Qwen4-35B-A3B's QSA). a pipeline that
        // cannot run a simdgroup per query row leaves the lists to the kernels below
        const int32_t nrt = ne01; // query rows of a slice, all in one threadgroup

        GGML_ASSERT(nb10_attn == sizeof(ggml_fp16_t) && nb20_attn == sizeof(ggml_fp16_t));

        ggml_metal_kargs_flash_attn_ext_rows_sg args = {
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne11  =*/ (int32_t) ne11_attn,
            /*.ne33  =*/ ne33,
            /*.nb11  =*/ nb11_attn,
            /*.nb12  =*/ nb12_attn,
            /*.nb21  =*/ nb21_attn,
            /*.nb22  =*/ nb22_attn,
            /*.nb31  =*/ nb31,
            /*.nb33  =*/ nb33,
            /*.scale =*/ scale,
        };

        // checked by ggml_metal_op_flash_attn_ext_use_rows_sg
        const size_t smem = ggml_metal_op_flash_attn_ext_rows_sg_smem(nrt, ne00, ne20);

        ggml_metal_encoder_set_pipeline(enc, pipeline_rows_sg);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(kv_rows), 5);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  6);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, ne12, ne03, 32, nrt, 1);
    } else if (ggml_metal_op_flash_attn_ext_use_rows_tensor(op, props_dev->has_tensor)) {
        // kv_rows on the matrix units (kernel_flash_attn_ext_rows_tensor), then the reduce of its workgroups
        const int32_t gqa = ne02/ne12;
        const int32_t nrt = ne01 % 2 == 0 ? 2 : 1; // query rows of a threadgroup
        const int32_t nrb = ne01/nrt;
        const int32_t m   = nrt*gqa;
        const int32_t c   = OP_FLASH_ATTN_EXT_ROWS_TENSOR_C;
        const int32_t nsg = OP_FLASH_ATTN_EXT_ROWS_TENSOR_NSG;

        const int32_t nwg = ggml_metal_op_flash_attn_ext_rows_tensor_nwg(op);

        GGML_ASSERT(nb10_attn == sizeof(ggml_fp16_t) && nb20_attn == sizeof(ggml_fp16_t));

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ (int32_t) (nb11_attn/nb10_attn),
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ (int32_t) (nb21_attn/nb20_attn),
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.n_kv_max_padded =*/ 0,
            /*.bias_n_bins       =*/ 0,
            /*.bias_n_keys       =*/ 0,
            /*.bias_query_stride =*/ 0,
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_rows_tensor(lib, op, nrt, gqa, nwg);

        // queries, the stage of C rows, scores, probabilities, masks, cells, row scales, flag
        const size_t smem = GGML_PAD((size_t) (m*ne00 + c*std::max(ne00, ne20))*sizeof(ggml_fp16_t) +
                (size_t) m*c*(sizeof(float) + sizeof(ggml_fp16_t)) + (size_t) nrt*c*sizeof(ggml_fp16_t) +
                (size_t) c*sizeof(int32_t) + (size_t) m*sizeof(float) + 16, 16);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);
        GGML_ASSERT(ggml_metal_op_flash_attn_ext_extra_tmp(op, props_dev->has_tensor) >= (size_t) ne01*ne02*ne03*nwg*(ne20 + 2)*sizeof(float));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(kv_rows), 5);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  6);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, nwg, ne12*nrb, ne03, 32, nsg, 1);

        const ggml_tensor * gate = nullptr;
        const ggml_tensor * gout = nullptr;
        n_gate = ggml_metal_op_flash_attn_ext_gate(ctx, idx, op, &gate, &gout);

        // sync with the kernel that wrote the temp buffer
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_kargs_flash_attn_ext_rows_reduce args_r = {
            /*.nrows =*/ ne1*ne2*ne3,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.gqa   =*/ gqa,
            /*.nbg1  =*/ gate ? gate->nb[1] : 0,
            /*.nbg2  =*/ gate ? gate->nb[2] : 0,
        };

        auto pipeline_r = ggml_metal_library_get_pipeline_flash_attn_ext_rows_reduce(lib, op, ne20, nwg, gate != nullptr);

        ggml_metal_encoder_set_pipeline(enc, pipeline_r);
        ggml_metal_encoder_set_bytes   (enc, &args_r, sizeof(args_r), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);
        ggml_metal_encoder_set_buffer  (enc, gate ? ggml_metal_get_buffer_id(gate) : bid_dst, 3);
        ggml_metal_encoder_set_buffer  (enc, gout ? ggml_metal_get_buffer_id(gout) : bid_dst, 4);

        ggml_metal_encoder_dispatch_threadgroups(enc, ne1*ne2*ne3, 1, 1, ne20/4, 1, 1);
    } else {
        // half4x4 kernel
        // sparse: the index lists are per query row, so a threadgroup can share KV with Q == 1 only
        // tuned by the KV length the kernel loops over: with K/V row lists that is the list, not the view of the cache,
        // which a list op may take of the whole cache (llama's kv_view_all: the >16k-cell config for 2304-entry lists)
        auto cfg = use_sparse
                ? ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20)
                : ggml_metal_tuning::fa_vec_pick(
                          props_dev->gpu_family,
                          (int) op->src[1]->type,
                          (int) ne00, (int) ne20,   // dk, dv (ne00 == dk for FA)
                          ne11_attn, ne01);

        int nqptg = cfg.Q; // queries per threadgroup

        const int ncpsg = OP_FLASH_ATTN_EXT_VEC_NCPSG; // cache values per simdgroup !! sync with kernel template arguments !!

        GGML_ASSERT(nqptg <= 32);
        GGML_ASSERT(nqptg == 1 || nqptg == 2 || nqptg == 4);  // only instantiated Q values
        GGML_ASSERT(ncpsg  % 32 == 0);

        bool need_sync = false;

        const bool has_kvpad = !use_sparse && ne11_attn % ncpsg != 0;

        if (use_sparse) {
            assert(ggml_metal_op_flash_attn_ext_extra_idx(op) != 0);

            GGML_ASSERT(ne30 == ne11);

            ggml_metal_kargs_flash_attn_ext_vec_idx args0 = {
                /*.ne30              =*/ ne30,
                /*.ne31              =*/ ne31,
                /*.ne32              =*/ ne32,
                /*.ne33              =*/ ne33,
                /*.nb31              =*/ nb31,
                /*.nb32              =*/ nb32,
                /*.nb33              =*/ nb33,
                /*.n_kv_max          =*/ n_kv_max_sparse,
                /*.n_kv_max_padded   =*/ n_kv_max_padded,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_vec_idx(lib, op);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_idx,  2);

            int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline0), 256);
            nth = std::max(32, (nth/32)*32);

            ggml_metal_encoder_dispatch_threadgroups(enc, ne31, ne32, ne33, nth, 1, 1);

            need_sync = true;
        }

        if (has_kvpad) {
            assert(ggml_metal_op_flash_attn_ext_extra_pad(op) != 0);

            ggml_metal_kargs_flash_attn_ext_pad args0 = {
                /*.ne11    =*/ne11,
                /*.ne_12_2 =*/ne12,
                /*.ne_12_3 =*/ne13,
                /*.nb11    =*/nb11_attn,
                /*.nb12    =*/nb12_attn,
                /*.nb13    =*/nb13_attn,
                /*.nb21    =*/nb21_attn,
                /*.nb22    =*/nb22_attn,
                /*.nb23    =*/nb23_attn,
                /*.ne31    =*/ne31,
                /*.ne32    =*/ne32,
                /*.ne33    =*/ne33,
                /*.nb31    =*/nb31,
                /*.nb32    =*/nb32,
                /*.nb33    =*/nb33,
            };

            auto pipeline0 = ggml_metal_library_get_pipeline_flash_attn_ext_pad(lib, op, has_mask, ncpsg);

            ggml_metal_encoder_set_pipeline(enc, pipeline0);
            ggml_metal_encoder_set_bytes   (enc, &args0, sizeof(args0), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    1);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 3);
            ggml_metal_encoder_set_buffer  (enc, bid_pad,  4);

            assert(ne12 == ne22);
            assert(ne13 == ne23);

            ggml_metal_encoder_dispatch_threadgroups(enc, ncpsg, std::max(ne12, ne32), std::max(ne13, ne33), 32, 1, 1);

            need_sync = true;
        }

        if (need_sync) {
            ggml_metal_op_concurrency_reset(ctx);
        }

        // note: for simplicity assume the K is larger or equal than V
        GGML_ASSERT(ne10 >= ne20);

        // shared memory layout (halfs unless noted):
        //   queries:      Q*NSG*PAD2(ne00, 128)
        //   attn + mask:  NSG*4*Q*C
        //   results:      2*NSG*Q*PAD2(ne20, 128)
        //   sparse idx:   NSG*C ints (when use_sparse, or when gathering K/V rows)
        const int64_t dk_pad = GGML_PAD(ne00, 128);
        const int64_t dv_pad = GGML_PAD(ne20, 128);

        auto fa_vec_smem = [&](int64_t nsg, int32_t nqptg) -> size_t {
            const size_t smem_half = (size_t) (dk_pad + 4*ncpsg + 2*dv_pad)*nqptg*nsg;
            return GGML_PAD(smem_half*sizeof(ggml_fp16_t) + ((use_sparse || has_rows) ? (size_t) nsg*ncpsg*sizeof(int) : 0), 16);
        };

        int64_t nsg = 1;

        // workgroups
        // each workgroup handles nsg*nkpsg cache values
        int32_t nwg = 1;
        if (use_sparse) {
            if (ne01 > 32) {
                // large sparse batch
                nwg = 1;
                nsg = 1;
                if (n_kv_max_padded == 640) {
                    nsg = 4; // 640 % (4*32) == 0
                } else {
                    while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                        nsg *= 2;
                    }
                }
            } else {
                // small sparse batch
                nwg = 32;
                nsg = 1;
                while (2*nwg*nsg*ncpsg < n_kv_max_padded && nsg < 4) {
                    nsg *= 2;
                }
            }
        } else {
            nwg = 32;
            nsg = 1;
            while (2*nwg*nsg*ncpsg < ne11_attn && nsg < 4) {
                nsg *= 2;
            }
        }

        // fall back to baseline (Q=1) if the tuned config exceeds threadgroup memory
        if (fa_vec_smem(nsg, nqptg) > props_dev->max_theadgroup_memory_size) {
            cfg   = ggml_metal_tuning::fa_vec_baseline_cfg((int) ne00, (int) ne20);
            nqptg = cfg.Q;  // = 1
        }

        // GQA: the query heads that share a KV head run in one threadgroup, one simdgroup each, so each K/V chunk
        // is fetched once per KV head while it is cached; the per-head math is unchanged
        int nhptg = 1; // heads per threadgroup
        if (ggml_metal_op_flash_attn_ext_vec_can_group_heads(op, use_sparse, has_rows, nqptg)) {
            const int64_t nhptg_max = std::min<int64_t>(OP_FLASH_ATTN_EXT_VEC_NHPTG_MAX, props_dev->max_theadgroup_memory_size/fa_vec_smem(1, nqptg));

            nhptg = ggml_metal_op_flash_attn_ext_vec_nhptg(ne02/ne12, nhptg_max);
            if (nhptg > 1) {
                nsg = 1;
            }
        }

        // kv_rows lists: about 4 chunks of rows a workgroup, more workgroups while the grid has fewer than 512
        // threadgroups, and at least a chunk each. 32 workgroups over short lists leave half of each chunk empty and
        // add to the reduction (Qwen4-35B-A3B's QSA, 8 tokens over 512 rows: 32 -> 16 workgroups; 2048 rows: 77 -> 54 us)
        if (has_rows && !use_sparse) {
            const int64_t n_tg    = ((ne01 + nqptg - 1)/nqptg)*(ne02/nhptg)*ne03; // threadgroups a workgroup
            const int64_t nwg_max = std::max<int64_t>(1, std::min<int64_t>(32, ne11_attn/ncpsg));

            int64_t w = std::max<int64_t>(1, std::min<int64_t>(nwg_max, ne11_attn/(4*ncpsg)));
            while (w < nwg_max && w*n_tg < 512) {
                w = std::min<int64_t>(nwg_max, 2*w);
            }
            nwg = (int32_t) w;

            // the fallback above checked the threadgroup memory at the nsg of 32 workgroups: with fewer workgroups
            // nsg only grows while the tuned nqptg still fits (D = 512 at nqptg 4 fits 2 simdgroups, not 4)
            if (nhptg == 1) {
                nsg = 1;
                while (2*nwg*nsg*ncpsg < ne11_attn && nsg < 4 &&
                        fa_vec_smem(2*nsg, nqptg) <= props_dev->max_theadgroup_memory_size) {
                    nsg *= 2;
                }
            }
        }

        const int32_t ns10 = nb11_attn/nb10_attn;
        const int32_t ns20 = nb21_attn/nb20_attn;

        ggml_metal_kargs_flash_attn_ext_vec args = {
            /*.ne01          =*/ ne01,
            /*.ne02          =*/ ne02,
            /*.ne03          =*/ ne03,
            /*.nb01          =*/ nb01,
            /*.nb02          =*/ nb02,
            /*.nb03          =*/ nb03,
            /*.ne11          =*/ use_sparse ? n_kv_max_padded : (int32_t) ne11_attn,
            /*.ne_12_2       =*/ ne12,
            /*.ne_12_3       =*/ ne13,
            /*.ns10          =*/ ns10,
            /*.nb11          =*/ nb11_attn,
            /*.nb12          =*/ nb12_attn,
            /*.nb13          =*/ nb13_attn,
            /*.ns20          =*/ ns20,
            /*.nb21          =*/ nb21_attn,
            /*.nb22          =*/ nb22_attn,
            /*.nb23          =*/ nb23_attn,
            /*.ne31          =*/ ne31,
            /*.ne32          =*/ ne32,
            /*.ne33          =*/ ne33,
            /*.nb31          =*/ nb31,
            /*.nb32          =*/ nb32,
            /*.nb33          =*/ nb33,
            /*.ne1           =*/ ne1,
            /*.ne2           =*/ ne2,
            /*.ne3           =*/ ne3,
            /*.scale         =*/ scale,
            /*.max_bias      =*/ max_bias,
            /*.m0            =*/ m0,
            /*.m1            =*/ m1,
            /*.n_head_log2   =*/ n_head_log2,
            /*.logit_softcap =*/ logit_softcap,
            /*.n_kv_max_padded =*/ n_kv_max_padded,
            /*.bias_n_bins       =*/ bias_n_bins,
            /*.bias_n_keys       =*/ bias_n_keys,
            /*.bias_query_stride =*/ bias_query_stride,
        };

        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_vec(lib, op, has_mask, has_sinks, has_bias, has_scap, has_kvpad, use_sparse, has_rows, has_indexed_bias, nqptg, cfg.NE, nsg, nwg, nhptg, use_kv_f16, ns10, ns20);

        GGML_ASSERT(nhptg*nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
        ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
        ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
        ggml_metal_encoder_set_buffer  (enc, bid_src4, 5);
        ggml_metal_encoder_set_buffer  (enc, use_sparse ? bid_idx : (has_rows ? ggml_metal_get_buffer_id(kv_rows) : bid_src0), 8);
        ggml_metal_encoder_set_buffer  (enc, bid_src6, 9);
        ggml_metal_encoder_set_buffer  (enc, bid_src7, 10);

        const size_t smem = nhptg*fa_vec_smem(nsg, nqptg);

        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);

        if (nwg == 1) {
            // using 1 workgroup -> write the result directly into dst
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_dst, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02/nhptg, ne03*nwg, 32, nsg*nhptg, 1);
        } else {
            // write the results from each workgroup into a temp buffer
            ggml_metal_encoder_set_buffer(enc, bid_pad, 6);
            ggml_metal_encoder_set_buffer(enc, bid_tmp, 7);

            ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + nqptg - 1)/nqptg, ne02/nhptg, ne03*nwg, 32, nsg*nhptg, 1);

            const ggml_tensor * gate = nullptr;
            const ggml_tensor * gout = nullptr;
            n_gate = ggml_metal_op_flash_attn_ext_gate(ctx, idx, op, &gate, &gout);
            ggml_metal_op_flash_attn_ext_reduce(ctx, op, bid_tmp, bid_dst, nwg, gate, gout);
        }
    }

    if (n_gate > 0) {
        int n2 = 1;
        const ggml_metal_fusion * f2 = ctx->can_fuse(idx + 1, GGML_METAL_FUSION_FULL, &n2);
        if (f2) {
            ctx->count_fusions(f2);
        }
        if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
            GGML_LOG_DEBUG("%s: fuse: FLASH_ATTN_EXT + UNARY_MUL (gate in the reduce)\n", __func__);
        }
    }

    return 1 + n_gate;
}

// head sizes of the simdgroup matrix kernels (fa_back_mma.metal)
static bool ggml_metal_op_flash_attn_ext_back_mma_d(int64_t D) {
    switch (D) {
        case 32:
        case 64:
        case 80:
        case 96:
        case 112:
        case 128:
            return true;
        default:
            return false;
    }
}

// how many ways to split the DKV q tiles: enough to fill the GPU, with enough tiles in each split to be worth it;
// GGML_METAL_FA_BACK_NSPLIT=n overrides it. It must depend on the shape only: buffer sizing and dispatch both call it
static int ggml_metal_op_flash_attn_ext_back_nsplit(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT_BACK);

    const ggml_tensor * q = op->src[0];
    const ggml_tensor * k = op->src[1];

    if (ggml_get_op_params_i32(op, 5) != GGML_FLASH_ATTN_EXT_BACK_DKV ||
       !ggml_metal_op_flash_attn_ext_back_mma_d(q->ne[0]) ||
        ggml_is_empty(op)) {
        return 1;
    }

    static const int nsplit_env = getenv("GGML_METAL_FA_BACK_NSPLIT") ? atoi(getenv("GGML_METAL_FA_BACK_NSPLIT")) : 0;

    const int64_t n_kvb   = (k->ne[1] + OP_FLASH_ATTN_EXT_BACK_MMA_BR - 1)/OP_FLASH_ATTN_EXT_BACK_MMA_BR;
    const int64_t n_units = (q->ne[2]/k->ne[2])*((q->ne[1] + OP_FLASH_ATTN_EXT_BACK_MMA_BC - 1)/OP_FLASH_ATTN_EXT_BACK_MMA_BC);
    const int64_t base    = n_kvb*k->ne[2]*q->ne[3];

    if (nsplit_env > 0) {
        return (int) std::max<int64_t>(1, std::min<int64_t>({n_units, GGML_METAL_FA_BACK_NSPLIT_MAX, nsplit_env}));
    }

    return (int) std::max<int64_t>(1, std::min({
        n_units/GGML_METAL_FA_BACK_SPLIT_MIN_UNITS, GGML_METAL_FA_BACK_NSPLIT_MAX, GGML_METAL_FA_BACK_SPLIT_THREADGROUPS/base}));
}

// the partial dK and dV of the q tile splits, one dst sized slice per split
size_t ggml_metal_op_flash_attn_ext_back_extra_tmp(const ggml_tensor * op) {
    assert(op->op == GGML_OP_FLASH_ATTN_EXT_BACK);

    const int nsplit = ggml_metal_op_flash_attn_ext_back_nsplit(op);

    return nsplit > 1 ? (size_t) nsplit*ggml_nelements(op)*sizeof(float) : 0;
}

// sum the nsplit partial dK and dV of the temp buffer into dst
static void ggml_metal_op_flash_attn_ext_back_sum_splits(ggml_metal_op_t ctx, const ggml_tensor * op, ggml_metal_buffer_id bid_tmp, ggml_metal_buffer_id bid_dst, int32_t nsplit) {
    const int64_t n_out = ggml_nelements(op); // dK and dV

    assert(ggml_metal_op_flash_attn_ext_back_extra_tmp(op) == (size_t) nsplit*n_out*sizeof(float));

    GGML_ASSERT(n_out <= (1u << 31));

    // wait for the DKV kernel to finish writing the partials
    ggml_metal_op_concurrency_reset(ctx);

    ggml_metal_kargs_ext_back_sum_splits args = {
        /* .n      =*/ n_out,
        /* .nsplit =*/ nsplit,
    };

    auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_back_mma_sum_splits(ctx->lib, op);

    const int nth = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes   (ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_tmp, 1);
    ggml_metal_encoder_set_buffer  (ctx->enc, bid_dst, 2);

    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (n_out + nth - 1)/nth, 1, 1, nth, 1, 1);
}

int ggml_metal_op_flash_attn_ext_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * q      = op->src[0];
    const ggml_tensor * k      = op->src[1];
    const ggml_tensor * v      = op->src[2];
    const ggml_tensor * mask   = op->src[3];
    const ggml_tensor * o      = op->src[4];
    const ggml_tensor * grad_o = op->src[5];
    const ggml_tensor * stats  = op->src[6];
    const ggml_tensor * dst_d  = op;

    ggml_metal_kargs_ext_back_kargs args = {
        /* .target    =*/ ggml_get_op_params_i32(op, 5),
        /* .D;        =*/ q->ne[0],
        /* .n_q;      =*/ q->ne[1],
        /* .n_kv;     =*/ k->ne[1],
        /* .n_head    =*/ q->ne[2],
        /* .n_head_kv =*/ k->ne[2],
        /* .ne3       =*/ q->ne[3],
        /* .nbq1      =*/ q->nb[1],
        /* .nbq2      =*/ q->nb[2],
        /* .nbq3      =*/ q->nb[3],
        /* .nbk1      =*/ k->nb[1],
        /* .nbk2      =*/ k->nb[2],
        /* .nbk3      =*/ k->nb[3],
        /* .nbv1      =*/ v->nb[1],
        /* .nbv2      =*/ v->nb[2],
        /* .nbv3      =*/ v->nb[3],
        /* .nem2      =*/ mask ? mask->ne[2] : 1,
        /* .nem3      =*/ mask ? mask->ne[3] : 1,
        /* .nbm1      =*/ mask ? mask->nb[1] : 0,
        /* .nbm2      =*/ mask ? mask->nb[2] : 0,
        /* .nbm3      =*/ mask ? mask->nb[3] : 0,
        /* .scale     =*/ ggml_get_op_params_f32(op, 0),
    };

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    // simdgroup matrix kernels (fa_back_mma.metal) where supported, else the warp kernels (fa_back.metal);
    // GGML_METAL_FA_BACK_NO_MMA forces the warp kernels
    static const bool no_mma = getenv("GGML_METAL_FA_BACK_NO_MMA") != nullptr;
    const bool use_mma = !no_mma && props_dev->has_simdgroup_mm &&
                         ggml_metal_op_flash_attn_ext_back_mma_d(args.D);

    // DKV: the q tile splits write partial dK and dV to the temp buffer past dst, then a kernel sums them into dst
    const int nsplit = use_mma ? ggml_metal_op_flash_attn_ext_back_nsplit(op) : 1;

    ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(dst_d);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    const int32_t d_max = args.D <= 64 ? 64 : args.D <= 128 ? 128 : 256;

    // rows of a head: q rows, or kv rows of a kv head for DKV
    const bool    dkv     = args.target == GGML_FLASH_ATTN_EXT_BACK_DKV;
    const int64_t n_rows  = dkv ? args.n_kv      : args.n_q;
    const int64_t n_heads = dkv ? args.n_head_kv : args.n_head;

    // threadgroups of the simdgroup matrix kernels: one per OP_FLASH_ATTN_EXT_BACK_MMA_BR rows of a head, and per q tile
    // split for DKV
    const int64_t ntg0 = (n_rows + OP_FLASH_ATTN_EXT_BACK_MMA_BR - 1)/OP_FLASH_ATTN_EXT_BACK_MMA_BR;
    const int64_t ntg  = ntg0*n_heads*args.ne3*nsplit;

    // DKV takes dO, Q and dO again through one tile on grids of at least GGML_METAL_MIN_THREADGROUPS threadgroups, where
    // its smaller threadgroup memory fits more of them per core
    const bool dkv_seq = use_mma && dkv && ntg >= GGML_METAL_MIN_THREADGROUPS;

    auto pipeline = use_mma ?
        ggml_metal_library_get_pipeline_flash_attn_ext_back_mma(lib, args.target, (int32_t) args.D, nsplit > 1, dkv_seq, op) :
        ggml_metal_library_get_pipeline_flash_attn_ext_back    (lib, args.target, d_max, op);

    const int nsg = pipeline.nsg;

    GGML_ASSERT(nsg > 0 && nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);

    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(q),      1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(k),      2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(grad_o), 3);
    ggml_metal_encoder_set_buffer  (enc, nsplit > 1 ? bid_tmp : bid_dst,   4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mask ? mask : q), 5);

    if (args.target == GGML_FLASH_ATTN_EXT_BACK_STATS) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(o),     6);
    }
    if (args.target == GGML_FLASH_ATTN_EXT_BACK_DQ || args.target == GGML_FLASH_ATTN_EXT_BACK_DKV) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(v),     7);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(stats), 8);
    }

    if (use_mma) {
        GGML_ASSERT(pipeline.smem <= props_dev->max_theadgroup_memory_size);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, n_heads, args.ne3*nsplit, 32, nsg, 1);

        if (nsplit > 1) {
            ggml_metal_op_flash_attn_ext_back_sum_splits(ctx, op, bid_tmp, bid_dst, nsplit);
        }
    } else {
        // a simdgroup per row
        const int64_t n_rows_all = n_rows*n_heads*args.ne3;
        ggml_metal_encoder_dispatch_threadgroups(enc, (n_rows_all + nsg - 1)/nsg, 1, 1, 32, nsg, 1);
    }

    return 1;
}

// [MUL +] L2_NORM + SCALE [+ MUL] in one pass (see GGML_METAL_FUSION_L2_CLIP), one threadgroup per row as the L2_NORM
static int ggml_metal_op_l2_clip(ggml_metal_op_t ctx, int idx, int n_fuse) {
    const bool has_w = ctx->node(idx)->op == GGML_OP_MUL;
    const bool has_f = ctx->node(idx + n_fuse - 1)->op == GGML_OP_MUL;

    const ggml_tensor * l2    = ctx->node(idx + (has_w ? 1 : 0));
    const ggml_tensor * scale = ctx->node(idx + (has_w ? 2 : 1));
    const ggml_tensor * dst   = ctx->node(idx + n_fuse - 1);

    // an absent weight or factor binds x, which the kernel then does not read
    const ggml_tensor * x = has_w ? ctx->node(idx)->src[0] : l2->src[0];
    const ggml_tensor * w = has_w ? ctx->node(idx)->src[1] : x;
    const ggml_tensor * f = has_f ? dst->src[1]            : x;

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, x,   ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, x,   nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, w,   ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, w,   nb);
    GGML_TENSOR_LOCALS( int32_t, ne2, f,   ne);
    GGML_TENSOR_LOCALS(uint64_t, nb2, f,   nb);
    GGML_TENSOR_LOCALS(uint64_t, nb,  dst, nb);

    auto pipeline = ggml_metal_library_get_pipeline_l2_clip(lib, l2, has_w, has_f);

    ggml_metal_kargs_l2_clip args = {
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.nb11  =*/ nb11,
        /*.nb12  =*/ nb12,
        /*.nb13  =*/ nb13,
        /*.nb21  =*/ nb21,
        /*.nb22  =*/ nb22,
        /*.nb23  =*/ nb23,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.ne00  =*/ pipeline.c4 ? ne00/4 : ne00,
        /*.ne11  =*/ ne11,
        /*.ne12  =*/ ne12,
        /*.ne13  =*/ ne13,
        /*.ne21  =*/ ne21,
        /*.ne22  =*/ ne22,
        /*.ne23  =*/ ne23,
        /*.eps   =*/ ggml_get_op_params_f32(l2, 0),
        /*.scale =*/ ggml_get_op_params_f32(scale, 0),
        /*.bias  =*/ ggml_get_op_params_f32(scale, 1),
    };

    // the thread count of ggml_metal_op_l2_norm, so the sums reduce in the same order
    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: L2 clip, %d nodes, weight %d, factor %d\n", __func__, n_fuse, has_w, has_f);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),   1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(w),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(f),   3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst), 4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_bin(ggml_metal_op_t ctx, int idx) {
    int n_fuse = 1;
    const ggml_metal_fusion * fusion = nullptr;

    const bool use_fusion = ctx->use_fusion();

    if (use_fusion) {
        int n = 1;
        fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        n_fuse = n;

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_GDN_GATES) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_gdn_gates(ctx, idx, n_fuse);
        }

        // snake activation autofuse: mul -> sin -> sqr -> mul -> add
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_SNAKE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_snake_fused(ctx, idx);
        }

        // MoE output reduction: experts * weights -> weighted sum
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MOE_REDUCE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_moe_reduce(ctx, idx);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_L2_CLIP) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_l2_clip(ctx, idx, n_fuse);
        }

        // sign vector + hadamard mul_mat: mul -> reshape -> mul_mat
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_FWHT_SIGNED) {
            if (ggml_metal_op_fwht_signed_elidable(ctx, idx)) {
                ctx->count_fusions(fusion);
                return ggml_metal_op_fwht_signed(ctx, idx);
            }

            fusion = nullptr;
            n_fuse = 1;
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const bool f16_add =
        op->op == GGML_OP_ADD &&
        op->src[0]->type == GGML_TYPE_F16 &&
        op->src[1]->type == GGML_TYPE_F16 &&
        op->type == GGML_TYPE_F16;

    GGML_ASSERT(f16_add || ggml_is_contiguous_rows(op->src[0]));
    GGML_ASSERT(f16_add || ggml_is_contiguous_rows(op->src[1]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_src1 = ggml_metal_get_buffer_id(op->src[1]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_bin args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.offs =*/ 0,
        /*.o1   =*/ { bid_src1.offs },
    };

    // c[0] = add(a,    b[0])
    // c[1] = add(c[0], b[1])
    // c[2] = add(c[1], b[2])
    // ...
    if (use_fusion && fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_ADD_CHAIN) {
        // the offsets of the fused addends are relative to the start of the src1 buffer
        for (int i = 1; i < n_fuse; i++) {
            args.o1[i] = ggml_metal_get_buffer_id(ctx->node(idx + i)->src[1]).offs;
        }

        ctx->count_fusions(fusion);

        if (debug_fusion > 1) {
            GGML_LOG_DEBUG("%s: fuse: ADD x %d\n", __func__, n_fuse);
        }
    }

    // the offsets of src1 and all fused buffers are relative to the start of the src1 buffer
    bid_src1.offs = 0;

    struct ggml_metal_pipeline_with_params pipeline;

    pipeline = ggml_metal_library_get_pipeline_bin(lib, op, n_fuse);

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne10 = ne10/4;
        args.ne0  = ne0/4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_src1, 2);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  3);

    if (pipeline.cnt) {
        const int nth = MIN(256, args.ne0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne0 + nth - 1)/nth, ggml_nrows(op), 1, nth, 1, 1);
    } else {
        const int nth_max = MIN(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        int nth = 1;

        while (2*nth < args.ne0 && nth < nth_max) {
            nth *= 2;
        }

        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return n_fuse;
}

int ggml_metal_op_silu_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_silu_back(lib, op);

    const int64_t ne = ggml_nelements(op);

    ggml_metal_kargs_silu_back args = {
        /*.ne =*/ ne,
    };

    int arg_idx{0};

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), arg_idx++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), arg_idx++);

    const int nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne);
    const int64_t n = (ne + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_l2_norm(ggml_metal_op_t ctx, int idx) {
    if (ctx->use_fusion()) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_L2_CLIP) {
            ctx->count_fusions(fusion);

            return ggml_metal_op_l2_clip(ctx, idx, n);
        }
    }

    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_l2_norm args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.eps   =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_l2_norm(lib, op);

    if (pipeline.c4) {
        args.ne00 = ne00/4;
        args.ne0  = ne0/4;
    }

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_group_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t ngrp = ((const int32_t *) op->op_params)[0];

    float eps;
    memcpy(&eps, op->op_params + 1, sizeof(float));

    ggml_metal_kargs_group_norm args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.ngrp =*/ ngrp,
        /*.eps  =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_group_norm(lib, op);

    int nth = 32; // SIMD width
    //while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
    //    nth *= 2;
    //}

    //nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    //nth = std::min(nth, ne00/4);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ngrp, 1, ne03, nth, 1, 1);

    return 1;
}

// slot i (1 or 2) of the fused norm kernel reads t, broadcast over the norm rows
static void ggml_metal_op_norm_set_operand(ggml_metal_kargs_norm & args, ggml_metal_buffer_id * bid_fuse, int i, const ggml_tensor * t) {
    bid_fuse[i - 1] = ggml_metal_get_buffer_id(t);

    args.nef1[i] = t->ne[1];
    args.nef2[i] = t->ne[2];
    args.nef3[i] = t->ne[3];

    args.nbf1[i] = t->nb[1];
    args.nbf2[i] = t->nb[2];
    args.nbf3[i] = t->nb[3];
}

static constexpr int GGML_METAL_RMS_NORM_FWHT_N_OPS = 4;

using ggml_metal_fwht_tg_getter = ggml_metal_pipeline_with_params (*)(ggml_metal_library_t lib, int n, int nth);

// a fused threadgroup FWHT kernel for blocks of n, with *nth threads per threadgroup (the fallback width if the default does not fit)
static ggml_metal_pipeline_with_params ggml_metal_op_fwht_tg_pipeline(ggml_metal_library_t lib, ggml_metal_fwht_tg_getter get, int64_t n, int * nth) {
    *nth = GGML_METAL_FWHT_TG_NT;
    auto pipeline = get(lib, n, *nth);
    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < *nth) {
        *nth = GGML_METAL_FWHT_TG_NT_FALLBACK;
        pipeline = get(lib, n, *nth);
    }
    return pipeline;
}

// returns the number of fused nodes, or 0 when the group cannot fuse
static int ggml_metal_op_rms_norm_fwht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * norm  = ctx->node(idx);
    ggml_tensor * mul   = ctx->node(idx + 1);
    ggml_tensor * mul_s = ctx->node(idx + 2);
    ggml_tensor * mm    = ctx->node(idx + 3);

    // the fusion table (ggml_metal_fusion_check_rms_norm_fwht) verified the consumers; the weighted norm is written
    // when it has consumers outside the group
    const bool write_norm = ctx->rms_norm_fwht_write_norm(idx);

    const int64_t n = mm->src[0]->ne[0];

    int nth = 0;
    auto pipeline = ggml_metal_op_fwht_tg_pipeline(ctx->lib, ggml_metal_library_get_pipeline_rms_norm_fwht, n, &nth);
    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < nth) {
        return 0;
    }

    ggml_metal_kargs_rms_norm_fwht args = {
        /*.ne00       =*/ (int32_t) norm->ne[0],
        /*.n_blk      =*/ (int32_t) (norm->ne[0] / n),
        /*.eps        =*/ ggml_get_op_params_f32(norm, 0),
        /*.write_norm =*/ write_norm ? 1 : 0,
    };

    ggml_metal_op_fusion_concurrency(ctx, idx, GGML_METAL_RMS_NORM_FWHT_N_OPS);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(norm->src[0]),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul->src[1]),   2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul_s->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm),            4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(write_norm ? mul : mm), 5);

    ggml_metal_encoder_dispatch_threadgroups(enc, ggml_nrows(norm)*args.n_blk, 1, 1, nth, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: RMS_NORM + MUL + MUL + MUL_MAT (signed FWHT), write_norm = %d\n", __func__, args.write_norm);
    }

    return GGML_METAL_RMS_NORM_FWHT_N_OPS;
}

static constexpr int GGML_METAL_CONT_FWHT_N_OPS = 3;

// returns the number of fused nodes, or 0 when the group cannot fuse
static int ggml_metal_op_cont_fwht(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * cont = ctx->node(idx);
    ggml_tensor * mul  = ctx->node(idx + 1);
    ggml_tensor * mm   = ctx->node(idx + 2);

    // the fusion table (ggml_metal_fusion_check_cont_fwht) verified that no intermediate has another consumer
    const ggml_tensor * signs = ggml_metal_fwht_signed_operands(mul).signs;
    const ggml_tensor * src   = cont->src[0];

    const int64_t n = mm->src[0]->ne[0];

    int nth = 0;
    auto pipeline = ggml_metal_op_fwht_tg_pipeline(ctx->lib, ggml_metal_library_get_pipeline_fwht_gather, n, &nth);
    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < nth) {
        return 0;
    }

    ggml_metal_kargs_fwht_gather args = {
        /*.nrows =*/ (int32_t) (ggml_nelements(cont) / n),
        /*.n_blk =*/ (int32_t) (signs->ne[0] / n),
        /*.ne0   =*/ (int32_t) src->ne[0],
        /*.ne1   =*/ (int32_t) src->ne[1],
        /*.ne2   =*/ (int32_t) src->ne[2],
        /*.nb0   =*/ src->nb[0],
        /*.nb1   =*/ src->nb[1],
        /*.nb2   =*/ src->nb[2],
        /*.nb3   =*/ src->nb[3],
    };

    ggml_metal_op_fusion_concurrency(ctx, idx, GGML_METAL_CONT_FWHT_N_OPS);

    ggml_metal_encoder_t enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(src),   1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mm),    2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(signs), 3);

    ggml_metal_encoder_dispatch_threadgroups(enc, args.nrows, 1, 1, nth, 1, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: CONT + MUL + MUL_MAT (signed FWHT gather)\n", __func__);
    }

    return GGML_METAL_CONT_FWHT_N_OPS;
}

// RMS_NORM + MUL + ROPE (+ SET_ROWS): one dispatch normalizes, weights and rotates the rows, and writes them to the ROPE
// output or, with SET_ROWS, straight into the indexed dst rows
static int ggml_metal_op_rms_norm_rope(ggml_metal_op_t ctx, int idx, int n_fuse) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * norm = ctx->node(idx);
    const ggml_tensor * mul  = ctx->node(idx + 1);
    const ggml_tensor * rope = ctx->node(idx + 2);
    const ggml_tensor * sr   = n_fuse == 4 ? ctx->node(idx + 3) : nullptr;

    const ggml_tensor * x   = norm->src[0];
    const ggml_tensor * dst = sr ? sr : rope;

    float eps;
    memcpy(&eps, norm->op_params, sizeof(float));

    const int32_t * rp = (const int32_t *) rope->op_params;

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   rp +  5, sizeof(float));
    memcpy(&freq_scale,  rp +  6, sizeof(float));
    memcpy(&ext_factor,  rp +  7, sizeof(float));
    memcpy(&attn_factor, rp +  8, sizeof(float));
    memcpy(&beta_fast,   rp +  9, sizeof(float));
    memcpy(&beta_slow,   rp + 10, sizeof(float));

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    ggml_metal_kargs_norm_rope args = {
        /*.ne00        =*/ (int32_t) x->ne[0],
        /*.ne01        =*/ (int32_t) x->ne[1],
        /*.ne02        =*/ (int32_t) x->ne[2],
        /*.nb01        =*/ x->nb[1],
        /*.nb02        =*/ x->nb[2],
        /*.nb1         =*/ rope->nb[1],
        /*.nb2         =*/ rope->nb[2],
        /*.nb_set      =*/ sr ? sr->nb[1] : 0,
        /*.eps         =*/ eps,
        /*.n_ctx_orig  =*/ rp[4],
        /*.freq_base   =*/ freq_base,
        /*.freq_scale  =*/ freq_scale,
        /*.ext_factor  =*/ ext_factor,
        /*.attn_factor =*/ attn_factor,
        /*.beta_fast   =*/ beta_fast,
        /*.beta_slow   =*/ beta_slow,
        /*.src2        =*/ rope->src[2] != nullptr,
        /*.set_rows    =*/ sr != nullptr,
        /*.idx_i32     =*/ sr && sr->src[1]->type == GGML_TYPE_I32,
        /*.n_dims      =*/ rp[1],
        /*.sect_0      =*/ rp[11],
        /*.sect_1      =*/ rp[12],
        /*.sect_2      =*/ rp[13],
        /*.sect_3      =*/ rp[14],
    };

    auto pipeline = ggml_metal_library_get_pipeline_norm_rope(lib, rp[2], rp[1], dst->type);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),            1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(mul->src[1]),  2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rope->src[1]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(rope->src[2] ? rope->src[2] : x), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sr ? sr->src[1] : x), 5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(dst),          6);

    // one simdgroup per row, nsg rows per threadgroup
    const int nsg = 4;

    ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne01 + nsg - 1)/nsg, args.ne02, 1, 32, nsg, 1);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: RMS_NORM + MUL + ROPE%s\n", __func__, sr ? " + SET_ROWS" : "");
    }

    return n_fuse;
}

// RMS_NORM + MUL + MUL_MAT x N: encode only the N mat-vecs; each one normalizes the norm input with the norm weight
static int ggml_metal_op_rms_norm_mul_mv(ggml_metal_op_t ctx, int idx, int n_fuse) {
    const ggml_tensor * norm = ctx->node(idx);
    const ggml_tensor * mul  = ctx->node(idx + 1);

    ggml_metal_op_fusion_concurrency(ctx, idx, n_fuse);

    for (int i = 2; i < n_fuse; ++i) {
        const ggml_tensor * mm = ctx->node(idx + i);

        ggml_metal_op_mul_mat_mv_encode(ctx, mm, mm, mm, norm, mul->src[1]);
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: RMS_NORM + MUL + %d MUL_MAT\n", __func__, n_fuse - 2);
    }

    return n_fuse;
}

int ggml_metal_op_norm(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const bool use_fusion = ctx->use_fusion();

    const int debug_fusion = ggml_metal_fusion_info_debug(ctx->finfo);

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_kargs_norm args = {
        /*.ne00   =*/ ne00,
        /*.ne00_t =*/ ne00 % 4 == 0 ? ne00/4 : ne00,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
        /*.nef1   =*/ { ne01 },
        /*.nef2   =*/ { ne02 },
        /*.nef3   =*/ { ne03 },
        /*.nbf1   =*/ { nb01 },
        /*.nbf2   =*/ { nb02 },
        /*.nbf3   =*/ { nb03 },
        /*.scale  =*/ 1.0f,
        /*.bias   =*/ 0.0f,
    };

    int n_fuse = 1;
    bool fused_norm_scale = false;

    int epilogue = GGML_METAL_NORM_EPI_NONE;

    ggml_metal_buffer_id bid_fuse[2] = { bid_src0, bid_src0 };

    // d[0] = norm(a)
    // d[1] = mul(d[0], b) or scale(d[0])
    // d[2] = add(d[1], c)
    if (use_fusion) {
        int n = 1;
        const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_RMS_NORM_MUL_MV) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_rms_norm_mul_mv(ctx, idx, n);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_RMS_NORM_MUL_MV_GLU) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_mul_mv_glu(ctx, idx, n, op);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_RMS_NORM_ROPE) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_rms_norm_rope(ctx, idx, n);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_DEPTH_MIX) {
            ctx->count_fusions(fusion);
            return ggml_metal_op_depth_mix(ctx, idx, n);
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_RMS_NORM_FWHT) {
            const int n_fwht = ggml_metal_op_rms_norm_fwht(ctx, idx);
            if (n_fwht > 0) {
                ctx->count_fusions(fusion);
                return n_fwht;
            }

            // no fused pipeline fits this device: run the norm alone
            fusion = nullptr;
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_RMS_NORM_GATE) {
            const bool sigmoid = ggml_get_unary_op(ctx->node(idx + 2)) == GGML_UNARY_OP_SIGMOID;

            n_fuse   = n;
            epilogue = sigmoid ? GGML_METAL_NORM_EPI_SIGMOID_GATE : GGML_METAL_NORM_EPI_SILU_GATE;

            ctx->count_fusions(fusion);

            ggml_metal_op_norm_set_operand(args, bid_fuse, 1, ctx->node(idx + 1)->src[1]);
            ggml_metal_op_norm_set_operand(args, bid_fuse, 2, ctx->node(idx + 2)->src[0]);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: %s + MUL + UNARY(%s) + MUL\n", __func__, ggml_op_name(op->op), sigmoid ? "SIGMOID" : "SILU");
            }
        }

        if (fusion && (ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL || ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_MUL_ADD)) {
            n_fuse = n;

            ctx->count_fusions(fusion);

            for (int i = 1; i < n_fuse; i++) {
                ggml_metal_op_norm_set_operand(args, bid_fuse, i, ctx->node(idx + i)->src[1]);
            }

            if (debug_fusion > 1) {
                if (n_fuse == 2) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL\n", __func__, ggml_op_name(op->op));
                }
                if (n_fuse == 3) {
                    GGML_LOG_DEBUG("%s: fuse: %s + MUL + ADD\n", __func__, ggml_op_name(op->op));
                }
            }
        }

        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_NORM_SCALE) {
            n_fuse = n;
            fused_norm_scale = true;

            ctx->count_fusions(fusion);

            const ggml_tensor * scale_node = ctx->node(idx + 1);
            args.scale = ggml_get_op_params_f32(scale_node, 0);
            args.bias  = ggml_get_op_params_f32(scale_node, 1);

            if (debug_fusion > 1) {
                GGML_LOG_DEBUG("%s: fuse: %s + SCALE\n", __func__, ggml_op_name(op->op));
            }
        }
    }

    if (n_fuse > 1) {
        bid_dst = ggml_metal_get_buffer_id(ctx->node(idx + n_fuse - 1));

        for (int i = 1; i < n_fuse; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
                ggml_metal_op_concurrency_reset(ctx);

                break;
            }
        }
    }

    auto pipeline = fused_norm_scale ?
        ggml_metal_library_get_pipeline_norm_scale(lib, op) :
        ggml_metal_library_get_pipeline_norm(lib, op, n_fuse, epilogue);

    int nth = 32; // SIMD width

    while (nth < args.ne00_t && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, (args.ne00_t + 31)/32*32);

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0,    1);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[0], 2);
    ggml_metal_encoder_set_buffer  (enc, bid_fuse[1], 3);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,     4);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return n_fuse;
}

int ggml_metal_op_rope_flux(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * x  = op->src[0];
    const ggml_tensor * pe = op->src[1];

    GGML_ASSERT(x->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32);
    GGML_ASSERT(ggml_nelements(op) <= INT32_MAX);

    ggml_metal_kargs_rope_flux args = {
        /* .d_head = */ (int32_t) x->ne[0],
        /* .n_head = */ (int32_t) x->ne[1],
        /* .L      = */ (int32_t) x->ne[2],
        /* .N      = */ (int32_t) x->ne[3],
        /* .nb00   = */ x->nb[0],
        /* .nb01   = */ x->nb[1],
        /* .nb02   = */ x->nb[2],
        /* .nb03   = */ x->nb[3],
        /* .pe_nb0 = */ pe ? pe->nb[0] : 0,
        /* .pe_nb1 = */ pe ? pe->nb[1] : 0,
        /* .pe_nb2 = */ pe ? pe->nb[2] : 0,
        /* .pe_nb3 = */ pe ? pe->nb[3] : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rope_flux(ctx->lib, op);
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes(ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(x), 1);
    if (pe) {
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(pe), 2);
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 3);
    } else {
        ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 2);
    }

    const int nth = 256;
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ((ggml_nelements(op) + nth - 1)/nth), 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_rope(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // make sure we have one or more position id(ne10) per token(ne02)
    GGML_ASSERT(ne10 % ne02 == 0);
    GGML_ASSERT(ne10 >= ne02);

    const int nth = std::min(1024, ne00);

    const int n_past     = ((const int32_t *) op->op_params)[0];
    const int n_dims     = ((const int32_t *) op->op_params)[1];
  //const int mode       = ((const int32_t *) op->op_params)[2];
    // skip 3, n_ctx, used in GLM RoPE, unimplemented in metal
    const int n_ctx_orig = ((const int32_t *) op->op_params)[4];

    float freq_base;
    float freq_scale;
    float ext_factor;
    float attn_factor;
    float beta_fast;
    float beta_slow;

    memcpy(&freq_base,   (const int32_t *) op->op_params +  5, sizeof(float));
    memcpy(&freq_scale,  (const int32_t *) op->op_params +  6, sizeof(float));
    memcpy(&ext_factor,  (const int32_t *) op->op_params +  7, sizeof(float));
    memcpy(&attn_factor, (const int32_t *) op->op_params +  8, sizeof(float));
    memcpy(&beta_fast,   (const int32_t *) op->op_params +  9, sizeof(float));
    memcpy(&beta_slow,   (const int32_t *) op->op_params + 10, sizeof(float));

    // mrope
    const int sect_0 = ((const int32_t *) op->op_params)[11];
    const int sect_1 = ((const int32_t *) op->op_params)[12];
    const int sect_2 = ((const int32_t *) op->op_params)[13];
    const int sect_3 = ((const int32_t *) op->op_params)[14];

    const int n_offs = ((const int32_t *) op->op_params)[15];

    // when dst aliases src0, the channels outside the rotated window already hold the correct data
    const bool inplace = op->data == op->src[0]->data;

    ggml_metal_kargs_rope args = {
        /*.ne00        =*/ ne00,
        /*.ne01        =*/ ne01,
        /*.ne02        =*/ ne02,
        /*.ne03        =*/ ne03,
        /*.nb00        =*/ nb00,
        /*.nb01        =*/ nb01,
        /*.nb02        =*/ nb02,
        /*.nb03        =*/ nb03,
        /*.ne0         =*/ ne0,
        /*.ne1         =*/ ne1,
        /*.ne2         =*/ ne2,
        /*.ne3         =*/ ne3,
        /*.nb0         =*/ nb0,
        /*.nb1         =*/ nb1,
        /*.nb2         =*/ nb2,
        /*.nb3         =*/ nb3,
        /*.n_past      =*/ n_past,
        /*.n_dims      =*/ n_dims,
        /*.n_offs      =*/ n_offs,
        /*.n_ctx_orig  =*/ n_ctx_orig,
        /*.freq_base   =*/ freq_base,
        /*.freq_scale  =*/ freq_scale,
        /*.ext_factor  =*/ ext_factor,
        /*.attn_factor =*/ attn_factor,
        /*.beta_fast   =*/ beta_fast,
        /*.beta_slow   =*/ beta_slow,
        /* sect_0      =*/ sect_0,
        /* sect_1      =*/ sect_1,
        /* sect_2      =*/ sect_2,
        /* sect_3      =*/ sect_3,
        /* src2        =*/ op->src[2] != nullptr,
        /* inplace     =*/ inplace,
        /* sin_sign    =*/ 1.0f,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rope(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    if (op->src[2]) {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    } else {
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_im2col(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];
    const int32_t p1 = ((const int32_t *)(op->op_params))[3];
    const int32_t d0 = ((const int32_t *)(op->op_params))[4];
    const int32_t d1 = ((const int32_t *)(op->op_params))[5];

    const bool is_2D = ((const int32_t *)(op->op_params))[6] == 1;

    const int32_t N  = op->src[1]->ne[is_2D ? 3 : 2];
    const int32_t IC = op->src[1]->ne[is_2D ? 2 : 1];
    const int32_t IH = is_2D ? op->src[1]->ne[1] : 1;
    const int32_t IW =         op->src[1]->ne[0];

    const int32_t KH = is_2D ? op->src[0]->ne[1] : 1;
    const int32_t KW =         op->src[0]->ne[0];

    const int32_t OH = is_2D ? op->ne[2] : 1;
    const int32_t OW =         op->ne[1];

    const int32_t CHW = IC * KH * KW;

    const uint64_t ofs0 = op->src[1]->nb[is_2D ? 3 : 2] / 4;
    const uint64_t ofs1 = op->src[1]->nb[is_2D ? 2 : 1] / 4;

    ggml_metal_kargs_im2col args = {
        /*.ofs0 =*/ ofs0,
        /*.ofs1 =*/ ofs1,
        /*.IW   =*/ IW,
        /*.IH   =*/ IH,
        /*.CHW  =*/ CHW,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
        /*.N    =*/ N,
        /*.KH   =*/ KH,
        /*.KW   =*/ KW,
        /*.KHW  =*/ KH * KW,
    };

    auto pipeline = ggml_metal_library_get_pipeline_im2col(lib, op);

    if (KH*KW <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        const uint64_t ntptg0 = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)/(KH*KW), N);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, IC, OH, OW, ntptg0, KH, KW);
    } else {
        const uint64_t n_threads = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), N);
        const int64_t  quotient  = N / n_threads + (N % n_threads > 0 ? 1 : 0);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

        ggml_metal_encoder_dispatch_threadgroups(enc, quotient * CHW, OH, OW, n_threads, 1, 1);
    }

    return 1;
}

int ggml_metal_op_im2col_3d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);
    const ggml_tensor * kernel = op->src[0];
    const ggml_tensor * input  = op->src[1];

    const int32_t IC = ggml_get_op_params_i32(op, 9);
    const int64_t N  = input->ne[3] / IC;

    ggml_metal_kargs_im2col_3d args = {
        /*.s0   =*/ ggml_get_op_params_i32(op, 0),
        /*.s1   =*/ ggml_get_op_params_i32(op, 1),
        /*.s2   =*/ ggml_get_op_params_i32(op, 2),
        /*.p0   =*/ ggml_get_op_params_i32(op, 3),
        /*.p1   =*/ ggml_get_op_params_i32(op, 4),
        /*.p2   =*/ ggml_get_op_params_i32(op, 5),
        /*.d0   =*/ ggml_get_op_params_i32(op, 6),
        /*.d1   =*/ ggml_get_op_params_i32(op, 7),
        /*.d2   =*/ ggml_get_op_params_i32(op, 8),
        /*.IC   =*/ IC,
        /*.ID   =*/ input->ne[2],
        /*.IH   =*/ input->ne[1],
        /*.IW   =*/ input->ne[0],
        /*.KD   =*/ kernel->ne[2],
        /*.KH   =*/ kernel->ne[1],
        /*.KW   =*/ kernel->ne[0],
        /*.OD   =*/ op->ne[3] / N,
        /*.OH   =*/ op->ne[2],
        /*.ne0  =*/ op->ne[0],
        /*.nb10 =*/ input->nb[0],
        /*.nb11 =*/ input->nb[1],
        /*.nb12 =*/ input->nb[2],
        /*.nb13 =*/ input->nb[3],
        /*.nb1  =*/ op->nb[1],
        /*.nb2  =*/ op->nb[2],
        /*.nb3  =*/ op->nb[3],
    };

    auto pipeline = ggml_metal_library_get_pipeline_im2col_3d(ctx->lib, op);
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes(ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(input), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 2);

    const int64_t nth = std::min<int64_t>(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), op->ne[0]);
    const int64_t ntg = (op->ne[0] + nth - 1)/nth;
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (int) ntg, (int) op->ne[1], (int) (op->ne[2]*op->ne[3]), (int) nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ggml_is_contiguous(op->src[0]));
    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.IC   =*/ ne02,
        /*.OC   =*/ ne03,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
    };

    const ggml_metal_device_props * props_dev = ggml_metal_device_get_props(ctx->dev);

    if (props_dev->has_simdgroup_mm && ggml_get_op_params_i32(op, GGML_METAL_CONV_1D_MM_PARAM)) {
        auto pipeline = ggml_metal_library_get_pipeline_conv_2d_mm(lib, op);

        const int nr0 = pipeline.nr0;
        const int nr1 = pipeline.nr1;
        const int nsg = pipeline.nsg;

        const int64_t NP = ne3*ne1*ne0;
        const int64_t OC = ne03;

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, pipeline.smem, 0);

        ggml_metal_encoder_dispatch_threadgroups(enc, (NP + nr1 - 1)/nr1, (OC + nr0 - 1)/nr0, 1, 32, nsg, 1);

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d(lib, op);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const uint64_t n_out = ggml_nelements(op);

    uint64_t tg = (n_out + nth - 1)/nth;
    tg = std::max<uint64_t>(tg, 1);
    tg = std::min<uint64_t>(tg, (uint64_t) std::numeric_limits<int>::max());

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_2d_dw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(op->src[1]->type == GGML_TYPE_F32);
    GGML_ASSERT(op->type == GGML_TYPE_F32);
    GGML_ASSERT(op->src[0]->type == GGML_TYPE_F16 || op->src[0]->type == GGML_TYPE_F32);

    const int32_t s0 = ((const int32_t *) op->op_params)[0];
    const int32_t s1 = ((const int32_t *) op->op_params)[1];
    const int32_t p0 = ((const int32_t *) op->op_params)[2];
    const int32_t p1 = ((const int32_t *) op->op_params)[3];
    const int32_t d0 = ((const int32_t *) op->op_params)[4];
    const int32_t d1 = ((const int32_t *) op->op_params)[5];

    ggml_metal_kargs_conv_2d_dw args = {
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb03,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.IW   =*/ ne10,
        /*.IH   =*/ ne11,
        /*.KW   =*/ ne00,
        /*.KH   =*/ ne01,
        /*.C    =*/ ne12,
        /*.OW   =*/ ne0,
        /*.OH   =*/ ne1,
        /*.N    =*/ ne13,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.p0   =*/ p0,
        /*.p1   =*/ p1,
        /*.d0   =*/ d0,
        /*.d1   =*/ d1,
    };

    const bool use_tiled = (nb12 < nb10);

    auto pipeline = ggml_metal_library_get_pipeline_conv_2d_dw(lib, op, use_tiled);

    int nth = ggml_metal_pipeline_max_theads_per_threadgroup(pipeline);
    nth = std::min(nth, 256);
    nth = std::max(nth, 1);

    const int32_t OW = ne0;
    const int32_t OH = ne1;
    const int32_t C  = ne12;
    const int32_t N  = ne13;

    const int tg_x = use_tiled ? (C + nth - 1) / nth : (OW + nth - 1) / nth;
    const int tg_y = OH;
    const int tg_z = use_tiled ? OW * N : C * N;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, tg_x, tg_y, tg_z, nth, 1, 1);

    return 1;
}

int ggml_metal_op_conv_3d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    // 1. Extract standard dimensions and byte strides
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    // 2. Extract hyperparams from op_params
    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t s1 = ((const int32_t *)(op->op_params))[1];
    const int32_t s2 = ((const int32_t *)(op->op_params))[2];
    const int32_t p0 = ((const int32_t *)(op->op_params))[3];
    const int32_t p1 = ((const int32_t *)(op->op_params))[4];
    const int32_t p2 = ((const int32_t *)(op->op_params))[5];
    const int32_t d0 = ((const int32_t *)(op->op_params))[6];
    const int32_t d1 = ((const int32_t *)(op->op_params))[7];
    const int32_t d2 = ((const int32_t *)(op->op_params))[8];
    const int32_t IC = ((const int32_t *)(op->op_params))[9];
    const int32_t N  = ((const int32_t *)(op->op_params))[10];
    const int32_t OC = ((const int32_t *)(op->op_params))[11];

    // 3. Build the parameter struct using the macro-generated variables
    ggml_metal_kargs_conv_3d args = {
        /*.IW =*/ (int32_t)op->src[1]->ne[0],
        /*.IH =*/ (int32_t)op->src[1]->ne[1],
        /*.ID =*/ (int32_t)op->src[1]->ne[2],
        /*.OW =*/ (int32_t)op->ne[0],
        /*.OH =*/ (int32_t)op->ne[1],
        /*.OD =*/ (int32_t)op->ne[2],
        /*.KW =*/ (int32_t)op->src[0]->ne[0],
        /*.KH =*/ (int32_t)op->src[0]->ne[1],
        /*.KD =*/ (int32_t)op->src[0]->ne[2],
        s0, s1, s2,
        p0, p1, p2,
        d0, d1, d2,
        IC, N, OC,
        nb00, nb01, nb02, nb03, // Weight strides
        nb10, nb11, nb12, nb13, // Input strides
        nb0,  nb1,  nb2,  nb3   // Output strides
    };

    // 4. Fetch the JIT pipeline
    auto pipeline = ggml_metal_library_get_pipeline_conv_3d(lib, op);

    // 5. Grid mapping
    int nth0 = 32; // Standard SIMD width for Apple Silicon
    int nth1 = 1;
    int nth2 = 1;

    int64_t spatial_volume = args.OW * args.OH * args.OD;

    int ntg0 = (spatial_volume + nth0 - 1) / nth0;
    int ntg1 = args.OC;
    int ntg2 = args.N;

    // 6. Bind and Dispatch via the ggml C wrapper
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg0, ntg1, ntg2, nth0, nth1, nth2);

    return 1;
}

int ggml_metal_op_conv_transpose_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[1];
    const int32_t IL = op->src[1]->ne[0];

    const int32_t K  = op->src[0]->ne[0];

    const int32_t OL = op->ne[0];
    const int32_t OC = op->ne[1];

    ggml_metal_kargs_conv_transpose_1d args = {
        /*.IC  =*/ IC,
        /*.IL  =*/ IL,
        /*.K   =*/ K,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_1d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, OL, OC, 1, 1, 1, 1);

    return 1;
}

int ggml_metal_op_col2im_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];
    const int32_t OC = ((const int32_t *)(op->op_params))[1];
    const int32_t p0 = ((const int32_t *)(op->op_params))[2];

    const int32_t K_OC  = (int32_t) op->src[0]->ne[0];
    const int32_t T_in  = (int32_t) op->src[0]->ne[1];
    const int32_t K     = K_OC / OC;
    const int32_t T_out = (int32_t) op->ne[0];

    ggml_metal_kargs_col2im_1d args = {
        /*.T_in  =*/ T_in,
        /*.T_out =*/ T_out,
        /*.OC    =*/ OC,
        /*.K     =*/ K,
        /*.K_OC  =*/ K_OC,
        /*.s0    =*/ s0,
        /*.p0    =*/ p0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_col2im_1d(lib, op);

    const int total = T_out * OC;
    const int nth   = 256;
    const int ntg   = (total + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ntg, 1, 1, nth, 1, 1);

    return 1;
}

// Dispatch the fused snake kernel from the matched mul -> sin -> sqr -> mul -> add chain.
// idx points at the leading mul. The caller has validated the chain.
int ggml_metal_op_snake_fused(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mul0 = ctx->node(idx + 0);
    const ggml_tensor * sqr  = ctx->node(idx + 2);
    const ggml_tensor * mul1 = ctx->node(idx + 3);
    ggml_tensor *       add  = ctx->node(idx + 4);

    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    const int     T     = (int) x->ne[0];
    const int     C     = (int) x->ne[1];
    const int64_t total = (int64_t) T * C;

    // the encode loop pre-checked the leading mul only, check the rest of the chain
    for (int i = 1; i < 5; ++i) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) {
            ggml_metal_op_concurrency_reset(ctx);

            break;
        }
    }

    auto pipeline = ggml_metal_library_get_pipeline_snake(lib, x->type);

    ggml_metal_kargs_snake args = {
        /*.T  =*/ T,
        /*.C  =*/ C,
        /*.ne =*/ total,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(x),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(a),     2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(inv_b), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(add),   4);

    const int     nth = 256;
    const int64_t ntg = (total + nth - 1) / nth;
    GGML_ASSERT(ntg <= INT32_MAX);
    ggml_metal_encoder_dispatch_threadgroups(enc, (int) ntg, 1, 1, nth, 1, 1);

    return 5;
}

int ggml_metal_op_conv_transpose_2d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ((const int32_t *)(op->op_params))[0];

    const int32_t IC = op->src[1]->ne[2];
    const int32_t IH = op->src[1]->ne[1];
    const int32_t IW = op->src[1]->ne[0];

    const int32_t KH = op->src[0]->ne[1];
    const int32_t KW = op->src[0]->ne[0];

    const int32_t OW = op->ne[0];
    const int32_t OH = op->ne[1];
    const int32_t OC = op->ne[2];
    const int32_t N  = op->src[1]->ne[3];

    ggml_metal_kargs_conv_transpose_2d args = {
        /*.IC  =*/ IC,
        /*.IH  =*/ IH,
        /*.IW  =*/ IW,
        /*.KH  =*/ KH,
        /*.KW  =*/ KW,
        /*.OC  =*/ OC,
        /*.s0  =*/ s0,
        /*.nb0 =*/ nb0,
        /*.nb1 =*/ nb1,
        /*.nb2 =*/ nb2,
        /*.nb3 =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_transpose_2d(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    // Metal requires buffer size to be multiple of 16 bytes
    const size_t smem = GGML_PAD(KW * KH * sizeof(float), 16);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, OW, OH, OC * N, KW, KH, 1);

    return 1;
}

int ggml_metal_op_upscale(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float sf0 = (float)ne0/op->src[0]->ne[0];
    float sf1 = (float)ne1/op->src[0]->ne[1];
    float sf2 = (float)ne2/op->src[0]->ne[2];
    float sf3 = (float)ne3/op->src[0]->ne[3];

    const int32_t mode_flags = ggml_get_op_params_i32(op, 0);

    float poffs = 0.5f;

    if (mode_flags & GGML_SCALE_FLAG_ALIGN_CORNERS) {
        poffs = 0.0f;
        sf0 = ne0 > 1 && ne00 > 1 ? (float)(ne0 - 1) / (ne00 - 1) : sf0;
        sf1 = ne1 > 1 && ne01 > 1 ? (float)(ne1 - 1) / (ne01 - 1) : sf1;
    }

    ggml_metal_kargs_upscale args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
        /*.sf0   =*/ sf0,
        /*.sf1   =*/ sf1,
        /*.sf2   =*/ sf2,
        /*.sf3   =*/ sf3,
        /*.poffs =*/ poffs,
    };

    auto pipeline = ggml_metal_library_get_pipeline_upscale(lib, op);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_roll(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int32_t s0 = ggml_get_op_params_i32(op, 0);
    const int32_t s1 = ggml_get_op_params_i32(op, 1);
    const int32_t s2 = ggml_get_op_params_i32(op, 2);
    const int32_t s3 = ggml_get_op_params_i32(op, 3);

    ggml_metal_kargs_roll args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.s0   =*/ s0,
        /*.s1   =*/ s1,
        /*.s2   =*/ s2,
        /*.s3   =*/ s3
    };

    auto pipeline = ggml_metal_library_get_pipeline_roll(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.lp0  =*/ ggml_get_op_params_i32(op, 0),
        /*.lp1  =*/ ggml_get_op_params_i32(op, 2),
        /*.lp2  =*/ ggml_get_op_params_i32(op, 4),
        /*.lp3  =*/ ggml_get_op_params_i32(op, 6),
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad(lib, op);

    const int nth_max = MIN(64, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int nth = MIN(args.ne0, nth_max);
    const int nk0 = (args.ne0 + 1024 - 1)/1024; // note: 1024 is hardcoded in the kernel!

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, nk0*ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad_reflect_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_pad_reflect_1d args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
        /*.p0 =*/ ((const int32_t *)(op->op_params))[0],
        /*.p1 =*/ ((const int32_t *)(op->op_params))[1]
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad_reflect_1d(lib, op);

    const int nth = std::min(1024, ne0);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_arange(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float start;
    float step;

    memcpy(&start, ((const int32_t *) op->op_params) + 0, sizeof(float));
    memcpy(&step,  ((const int32_t *) op->op_params) + 2, sizeof(float));

    ggml_metal_kargs_arange args = {
        /*.ne0   =*/ ne0,
        /*.start =*/ start,
        /*.step  =*/ step
    };

    const int nth = std::min(1024, ne0);

    auto pipeline = ggml_metal_library_get_pipeline_arange(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 1);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_timestep_embedding(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int dim        = op->op_params[0];
    const int max_period = op->op_params[1];

    ggml_metal_kargs_timestep_embedding args = {
        /*.nb1 =*/ nb1,
        /*.dim =*/ dim,
        /*.max_period =*/ max_period,
    };

    auto pipeline = ggml_metal_library_get_pipeline_timestep_embedding(lib, op);

    const int nth = std::max(1, std::min(1024, dim/2));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne00, 1, 1, nth, 1, 1);

    return 1;
}

size_t ggml_metal_op_argmax_extra(const ggml_tensor * op) {
    assert(op->op == GGML_OP_ARGMAX);

    const int64_t ne00 = op->src[0]->ne[0];
    const int64_t ne01 = op->src[0]->ne[1];

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    if (npart == 1) {
        return 0;
    }

    // partial max + partial argmax for every row
    return (sizeof(float) + sizeof(int32_t)) * npart * ne01;
}

int ggml_metal_op_farthest_point_sample(ggml_metal_op_t ctx, int idx) {
    const ggml_tensor * op = ctx->node(idx);
    GGML_ASSERT(ggml_fps_supported(op));
    uint32_t points = uint32_t(op->src[0]->ne[1]);
    uint32_t lanes = 1;
    while (lanes < 512 && lanes * 2 <= points) {
        lanes *= 2;
    }
    ggml_metal_kargs_farthest_point_sample args = {
        points, uint32_t(op->ne[0]), lanes, ggml_get_op_params_f32(op, 0)
    };

    const char * name = "kernel_farthest_point_sample";
    auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    }
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes(ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 2);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, op->src[0]->ne[2], 1, 1, 128, 1, 1);
    return 1;
}

int ggml_metal_op_argmax(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    const int64_t nrows = ggml_nrows(op->src[0]);

    int npart = 1;
    if (ne00 > N_ARGMAX_CHUNK) {
        npart = (int) std::min<int64_t>(N_ARGMAX_NPART_MAX, (ne00 + N_ARGMAX_CHUNK - 1)/N_ARGMAX_CHUNK);
    }

    ggml_metal_kargs_argmax args = {
        /*.ne00  = */ ne00,
        /*.nb01  = */ nb01,
        /*.npart = */ npart,
        /*.ne01  = */ ne01,
    };

    const size_t smem = 32*(sizeof(float) + sizeof(int32_t));

    if (npart > 1) {
        auto pipeline_part = ggml_metal_library_get_pipeline_argmax_part(lib);
        auto pipeline_final = ggml_metal_library_get_pipeline_argmax_final(lib);

        ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
        ggml_metal_buffer_id bid_tmp = bid_dst;
        bid_tmp.offs += ggml_nbytes(op);

        ggml_metal_encoder_set_pipeline(enc, pipeline_part);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 2);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, npart, nrows, 1, 256, 1, 1);

        ggml_metal_op_concurrency_reset(ctx);

        int nth = 32; // SIMD width
        while (nth < npart && nth < 256) {
            nth *= 2;
        }

        ggml_metal_encoder_set_pipeline(enc, pipeline_final);
        ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst, 2);
        ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 3); // a row with a NaN is scanned again
        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

        return 1;
    }

    auto pipeline = ggml_metal_library_get_pipeline_argmax(lib, op);

    int nth = 32; // SIMD width
    while (nth < ne00 && nth*ne01*ne02*ne03 < 256) {
        nth *= 2;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, nrows, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ngram_hash(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_kargs_ngram_hash args = {
        /*.n_gram   =*/ (int32_t) op->src[0]->ne[0],
        /*.n_heads  =*/ (int32_t) op->ne[0],
        /*.per_gram =*/ op->op_params[0],
        /*.eos      =*/ op->op_params[1],
        /*.n_tokens =*/ op->ne[1],
    };

    auto pipeline = ggml_metal_library_get_pipeline_ngram_hash(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);

    // a (token, head) a thread
    const int64_t n_thr = args.n_tokens*args.n_heads;
    const int nth = 128;
    ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((n_thr + nth - 1)/nth), 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_tree_walk(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * tv   = op->src[1];
    const ggml_tensor * hv   = op->src[2];
    const ggml_tensor * base = op->src[3];

    ggml_metal_kargs_tree_walk args = {
        /*.n_rows   =*/ (int32_t) ggml_nelements(op->src[0]),
        /*.n_steps  =*/ op->op_params[0],
        /*.cnt_a    =*/ op->op_params[1],
        /*.cnt_m    =*/ op->op_params[2],
        /*.sentinel =*/ op->op_params[3],
        /*.off      =*/ op->op_params[4],
        /*.s_row    =*/ op->op_params[5],
        /*.s_step   =*/ op->op_params[6],
        /*.H        =*/ hv ? (int32_t) ggml_nelements(hv) : 0,
        /*.has_tv   =*/ tv != nullptr,
        /*.has_hv   =*/ hv != nullptr,
        /*.has_base =*/ base != nullptr,
        /*.n_base   =*/ base ? ggml_nelements(base) : 0,
        /*.step0    =*/ op->op_params[7],
        /*.step_inc =*/ op->op_params[8],
        /*.d_mul    =*/ op->op_params[9],
        /*.e_mul    =*/ op->op_params[10],
        /*.tv_add   =*/ op->op_params[11],
        /*.h_add    =*/ op->op_params[12],
        /*.has_phase =*/ op->src[4] ? (int32_t) std::min<int64_t>(ggml_nelements(op->src[4]), 2) : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_tree_walk(lib);

    // unused sources are bound to the destination
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
    auto bid_or_dst = [&](const ggml_tensor * t) { return t ? ggml_metal_get_buffer_id(t) : bid_dst; };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_or_dst(tv),   2);
    ggml_metal_encoder_set_buffer  (enc, bid_or_dst(hv),   3);
    ggml_metal_encoder_set_buffer  (enc, bid_or_dst(base), 4);
    ggml_metal_encoder_set_buffer  (enc, bid_dst, 5);
    ggml_metal_encoder_set_buffer  (enc, bid_or_dst(op->src[4]), 6);
    // one threadgroup: the copy of base, a barrier, then the walked values
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1024, 1, 1);

    return 1;
}

int ggml_metal_op_tree_mask(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mask = op->src[0];

    ggml_metal_kargs_tree_mask args = {
        /*.n_rows       =*/ (int32_t) ggml_nelements(op->src[1]),
        /*.d_a          =*/ op->op_params[0],
        /*.d_m          =*/ op->op_params[1],
        /*.has_phase    =*/ op->src[3] != nullptr,
        /*.n_cols       =*/ mask->ne[0],
        /*.n_mask_rows  =*/ mask->ne[1]*mask->ne[2]*mask->ne[3],
    };

    auto pipeline = ggml_metal_library_get_pipeline_tree_mask(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3] ? op->src[3] : op), 5);

    // a column of the mask a thread
    const int nth = 256;
    ggml_metal_encoder_dispatch_threadgroups(enc, (int) ((args.n_cols + nth - 1)/nth), 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_spec_tree(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * lat = op->src[0];

    ggml_metal_kargs_spec_tree args = {
        /*.top_k   =*/ op->op_params[0],
        /*.n_nodes =*/ op->op_params[1],
        /*.n_cal   =*/ op->op_params[2],
        /*.n_rows  =*/ (int32_t) lat->ne[1],
        /*.n_out   =*/ (int32_t) op->ne[0],
        /*.nb1     =*/ lat->nb[1],
        /*.nb2     =*/ lat->nb[2],
        /*.nbd2    =*/ op->nb[2],
        /*.cal     =*/ {},
    };
    for (int i = 0; i < args.n_cal; ++i) {
        args.cal[i] = ggml_get_op_params_f32(op, 3 + i);
    }

    const int64_t K = args.top_k;
    const int64_t N = args.n_nodes;
    const int64_t F = K + N*K; // frontier entries
    const size_t smem = (args.n_rows*K*K + F)*sizeof(float) + F*sizeof(int32_t) + 5*N*sizeof(int32_t);

    auto pipeline = ggml_metal_library_get_pipeline_spec_tree(lib);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, GGML_PAD(smem, 16), 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, lat->ne[2], 1, 1, 256, 1, 1);

    return 1;
}

int ggml_metal_op_spec_accept(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);



    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * seqs = op->src[2];
    const ggml_tensor * a    = op->src[3];
    const ggml_tensor * d    = op->src[6];

    const int32_t mode = op->op_params[0];
    const int32_t k1   = op->op_params[1];
    const int32_t nb   = op->op_params[2];

    GGML_ASSERT(k1 <= GGML_METAL_SPEC_ACCEPT_K1_MAX);

    const int32_t n_seq = (int32_t) seqs->ne[1];

    ggml_metal_kargs_spec_accept args = {
        /*.mode       =*/ mode,
        /*.k1         =*/ k1,
        /*.nb         =*/ nb,
        /*.mask_token =*/ op->op_params[3],
        /*.n_seq      =*/ n_seq,
        /*.n_sec      =*/ mode == GGML_SPEC_ACCEPT_POS ? (int32_t) (ggml_nelements(a)/((int64_t) nb*n_seq)) : 0,
        /*.has_d      =*/ d != nullptr,
        /*.n_tree     =*/ (int32_t) op->src[1]->ne[1],
        /*.sliced     =*/ mode == GGML_SPEC_ACCEPT_MASK && (d != nullptr || a->ne[3] > 1),
        /*.n_cells    =*/ op->op_params[4],
        /*.n_kv       =*/ mode == GGML_SPEC_ACCEPT_MASK ? a->ne[0] : 0,
        /*.n_rows_a   =*/ mode == GGML_SPEC_ACCEPT_MASK ? a->ne[1] : 0,
        /*.nba0       =*/ a ? a->nb[0] : 0,
        /*.nba1       =*/ a ? a->nb[1] : 0,
        /*.nba3       =*/ a ? a->nb[3] : 0,
        /*.nbd0       =*/ d ? d->nb[0] : 0,
        /*.nbd1       =*/ d ? d->nb[1] : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_spec_accept(lib);

    // unused sources are bound to the destination
    const ggml_metal_buffer_id bid_dst = ggml_metal_get_buffer_id(op);
    auto bid_or_dst = [&](const ggml_tensor * t) { return t ? ggml_metal_get_buffer_id(t) : bid_dst; };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, bid_or_dst(op->src[3]), 4);
    ggml_metal_encoder_set_buffer  (enc, bid_or_dst(op->src[4]), 5);
    ggml_metal_encoder_set_buffer  (enc, bid_or_dst(op->src[5]), 6);
    ggml_metal_encoder_set_buffer  (enc, bid_or_dst(op->src[6]), 7);
    ggml_metal_encoder_set_buffer  (enc, bid_dst, 8);

    if (mode == GGML_SPEC_ACCEPT_MASK) {
        // a column of the mask a thread
        const int nth = 256;
        ggml_metal_encoder_dispatch_threadgroups(enc, n_seq, (int) ((args.n_kv + nth - 1)/nth), 1, nth, 1, 1);
    } else {
        ggml_metal_encoder_dispatch_threadgroups(enc, n_seq, 1, 1, 1, 1, 1);
    }

    return 1;
}

int ggml_metal_op_argsort(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_argsort(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    const int npr = (ne00 + nth - 1)/nth;

    // Metal kernels require the buffer size to be multiple of 16 bytes
    // https://developer.apple.com/documentation/metal/mtlcomputecommandencoder/1443142-setthreadgroupmemorylength
    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += ggml_nbytes(op);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ nth,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_argsort_merge(lib, op);

    int len = nth;

    while (len < ne00) {
        ggml_metal_op_concurrency_reset(ctx);

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ ne00,
            /*.len   =*/ len,
        };

        // merges per row
        const int nm = (ne00 + 2*len - 1) / (2*len);

        const int nth = std::min(512, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge));

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }

    return 1;
}

// bitonic-sort + merge fallback: efficient when k is small and there are few rows,
// where the single-workgroup-per-row radix-select cannot reach enough parallelism
static void ggml_metal_op_top_k_bitonic(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k(lib, op);

    // bitonic sort requires the number of elements to be power of 2
    int nth = 1;
    while (nth < ne00 && 2*nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    // blocks per row
    const int npr = (ne00 + nth - 1)/nth;

    const size_t smem = GGML_PAD(nth*sizeof(int32_t), 16);

    ggml_metal_buffer_id bid_src0 = ggml_metal_get_buffer_id(op->src[0]);
    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);

    ggml_metal_buffer_id bid_tmp = bid_dst;
    bid_tmp.offs += sizeof(int32_t)*ggml_nelements(op->src[0]);

    if ((int) ceil(std::log(npr) / std::log(2)) % 2 == 1) {
        std::swap(bid_dst, bid_tmp);
    }

    const int top_k = ne0;

    ggml_metal_kargs_argsort args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.top_k =*/ std::min(nth, top_k), // for each block, keep just the top_k indices
    };

    if (npr > 1) {
        args.ne0 = (npr - 1)*args.top_k + std::min(ne00 - (npr - 1)*nth, args.top_k);
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, npr*ne01, ne02, ne03, nth, 1, 1);

    auto pipeline_merge = ggml_metal_library_get_pipeline_top_k_merge(lib, op);

    int len = args.top_k;

    while (len < args.ne0) {
        ggml_metal_op_concurrency_reset(ctx);

        // merges per row
        const int nm = (args.ne0 + 2*len - 1) / (2*len);

        const int nth = std::min(512, std::min(len, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge)));

        ggml_metal_kargs_argsort_merge args_merge = {
            /*.ne00  =*/ ne00,
            /*.ne01  =*/ ne01,
            /*.ne02  =*/ ne02,
            /*.ne03  =*/ ne03,
            /*.nb00  =*/ nb00,
            /*.nb01  =*/ nb01,
            /*.nb02  =*/ nb02,
            /*.nb03  =*/ nb03,
            /*.ne0   =*/ args.ne0,
            /*.ne1   =*/ ne1,
            /*.ne2   =*/ ne2,
            /*.ne3   =*/ ne3,
            /*.top_k =*/ nm == 1 ? top_k : args.ne0, // the final merge outputs top_k elements
            /*.len   =*/ len,
        };

        ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
        ggml_metal_encoder_set_bytes   (enc, &args_merge, sizeof(args_merge), 0);
        ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
        ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
        ggml_metal_encoder_set_buffer  (enc, bid_tmp,  3);

        ggml_metal_encoder_dispatch_threadgroups(enc, nm*ne01, ne02, ne03, nth, 1, 1);

        std::swap(bid_dst, bid_tmp);

        len <<= 1;
    }
}

// threadgroup memory of the radix-select kernels: 256-entry histogram + bucket/above scalars
static void ggml_metal_op_top_k_radix_smem(ggml_metal_encoder_t enc) {
    const size_t smem_histo  = GGML_PAD(256*sizeof(uint32_t), 16);
    const size_t smem_scalar = GGML_PAD(    sizeof(uint32_t), 16);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_histo,  0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_scalar, 1);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem_scalar, 2);
}

// radix-select: one workgroup per row. Maps each float to an order-preserving unsigned
// key, finds the k-th largest via 4 radix-8 histogram passes, then compacts the top-k
// indices. Fast for large k and/or many rows.
static void ggml_metal_op_top_k_radix(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);

    auto pipeline = ggml_metal_library_get_pipeline_top_k_radix(lib, op);

    // one workgroup per row; radix-select the k-th largest value
    const int nth = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_kargs_top_k args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.top_k =*/ (int32_t) op->ne[0],
        /*.chunk    =*/ 0,
        /*.n_chunks =*/ 0,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_op_top_k_radix_smem(enc);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
}

// chunked radix-select for long rows and a small k: one threadgroup per chunk of a row keeps its top-k columns,
// then one threadgroup per row selects the top-k among the chunks' candidates (placed after the output in dst)
static void ggml_metal_op_top_k_chunked(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_ASSERT(ggml_is_contiguous_rows(op->src[0]));

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);

    auto pipeline_chunk = ggml_metal_library_get_pipeline_top_k_chunked(lib, op, false);
    auto pipeline_merge = ggml_metal_library_get_pipeline_top_k_chunked(lib, op, true);

    const int n_chunks = ne00/GGML_METAL_TOP_K_CHUNK;

    ggml_metal_kargs_top_k args = {
        /*.ne00     =*/ ne00,
        /*.ne01     =*/ ne01,
        /*.ne02     =*/ ne02,
        /*.ne03     =*/ ne03,
        /*.nb01     =*/ nb01,
        /*.nb02     =*/ nb02,
        /*.nb03     =*/ nb03,
        /*.top_k    =*/ (int32_t) op->ne[0],
        /*.chunk    =*/ GGML_METAL_TOP_K_CHUNK,
        /*.n_chunks =*/ n_chunks,
    };

    ggml_metal_buffer_id bid_dst  = ggml_metal_get_buffer_id(op);
    ggml_metal_buffer_id bid_cand = bid_dst;
    bid_cand.offs += sizeof(int32_t)*ggml_nelements(op->src[0]);

    ggml_metal_encoder_set_pipeline(enc, pipeline_chunk);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_cand, 2);
    ggml_metal_op_top_k_radix_smem(enc);

    const int nth_chunk = std::min(GGML_METAL_TOP_K_CHUNK_THREADS, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_chunk));
    ggml_metal_encoder_dispatch_threadgroups(enc, n_chunks*ne01, ne02, ne03, nth_chunk, 1, 1);

    ggml_metal_op_concurrency_reset(ctx);

    ggml_metal_encoder_set_pipeline(enc, pipeline_merge);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, bid_dst,  2);
    ggml_metal_encoder_set_buffer  (enc, bid_cand, 3);
    ggml_metal_op_top_k_radix_smem(enc);

    const int nth_merge = std::min(GGML_METAL_TOP_K_CHUNK_THREADS, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline_merge));
    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth_merge, 1, 1);
}

int ggml_metal_op_topk_moe(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_TOPK_MOE) {
        return 1;
    }

    ggml_tensor * first  = ctx->node(idx);
    ggml_tensor * logits = first->src[0];

    // the unary chains score with sigmoid or sqrt(softplus) and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const int  gating     = !with_unary ? 0 : ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS ? 1 : 2;

    ggml_tensor * get_rows  = nullptr;
    ggml_tensor * sum_rows  = nullptr;
    ggml_tensor * prob_bias = nullptr;
    int sum_rows_pos = -1;
    for (int j = 0; j < n_fuse; ++j) {
        ggml_tensor * node = ctx->node(idx + j);
        if (node->op == GGML_OP_GET_ROWS) { get_rows = node; }
        if (node->op == GGML_OP_ADD)      { prob_bias = node->src[1]; }
        if (node->op == GGML_OP_SUM_ROWS) { sum_rows = node; sum_rows_pos = j; }
    }

    // with a trailing CONCAT(ids, extra) the ids go into the concat, with the extra id after them
    ggml_tensor * cat     = ctx->node(idx + n_fuse - 1)->op == GGML_OP_CONCAT ? ctx->node(idx + n_fuse - 1) : nullptr;
    ggml_tensor * ids     = get_rows->src[1];
    ggml_tensor * weights = ctx->node(idx + n_fuse - (cat ? 2 : 1));

    const bool with_norm  = sum_rows != nullptr;
    const bool with_scale = weights->op == GGML_OP_SCALE;

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    float clamp = -INFINITY;
    float bias  = 0.0f;
    if (with_norm) {
        ggml_tensor * denom_node = ctx->node(idx + sum_rows_pos + 1);
        if (denom_node->op == GGML_OP_SCALE) {
            bias = ggml_get_op_params_f32(denom_node, 1);
        } else {
            clamp = ggml_get_op_params_f32(denom_node, 0);
        }
    }

    float scale = 1.0f;
    if (with_scale) {
        scale = ggml_get_op_params_f32(weights, 0);
    }

    ggml_metal_kargs_topk_moe args = {
        /*.ne01      =*/ (int32_t) n_tokens,
        /*.nb01      =*/ logits->nb[1],
        /*.nb1_ids   =*/ cat ? cat->nb[1] : ids->nb[1],
        /*.clamp =*/ clamp,
        /*.bias  =*/ bias,
        /*.scale =*/ scale,
    };

    auto pipeline = ggml_metal_library_get_pipeline_topk_moe(lib, (int32_t) n_expert, (int32_t) n_expert_used,
            with_norm, gating, prob_bias != nullptr, cat != nullptr);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(logits),  1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cat ? cat : ids), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(prob_bias ? prob_bias : logits), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(cat ? cat->src[1] : logits), 5);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) n_tokens, 1, 1, 32, 1, 1);

    ctx->count_fusions(fusion);

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: %s + ARGSORT + GET_ROWS\n", __func__,
                gating == 1 ? "SOFTPLUS + SQRT" : gating == 2 ? "SIGMOID" : "SOFT_MAX");
    }

    return n_fuse;
}

int ggml_metal_op_moe_reduce(ggml_metal_op_t ctx, int idx) {
    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    int n_fuse = 1;
    const ggml_metal_fusion * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n_fuse);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MOE_REDUCE) {
        return 1;
    }

    ggml_tensor * mul     = ctx->node(idx);
    ggml_tensor * experts = mul->src[0];
    ggml_tensor * weights = mul->src[1];
    ggml_tensor * dst     = ctx->node(idx + n_fuse - 1);

    // a SHEXP_GATE right after that adds the gated shared expert to this sum, and nothing else reads the sum: one kernel for
    // both (the shared expert slot of build_moe_ffn's extra ids leaves exactly this). GGML_METAL_MOE_SHEXP_MERGE=0 turns it off
    static const bool merge_env = getenv("GGML_METAL_MOE_SHEXP_MERGE") == nullptr || atoi(getenv("GGML_METAL_MOE_SHEXP_MERGE")) != 0;

    const ggml_metal_fusion * fusion_sh = nullptr;
    const ggml_tensor * sh_mm  = nullptr;
    const ggml_tensor * sh     = nullptr;
    const ggml_tensor * sh_add = nullptr;
    int n_sh = 0;
    if (merge_env && idx + n_fuse < ctx->n_nodes() &&
            ggml_node_get_use_count(ctx->graph(), ctx->graph_idx(idx + n_fuse - 1)) == 1) {
        int n2 = 1;
        const ggml_metal_fusion * f2 = ctx->can_fuse(idx + n_fuse, GGML_METAL_FUSION_FULL, &n2);
        if (f2 && ggml_metal_fusion_get_id(f2) == GGML_METAL_FUSION_SHEXP_GATE && n2 == 4) {
            const ggml_tensor * mm2  = ctx->node(idx + n_fuse);
            const ggml_tensor * sig2 = ctx->node(idx + n_fuse + 1);
            const ggml_tensor * mul2 = ctx->node(idx + n_fuse + 2);
            const ggml_tensor * add2 = ctx->node(idx + n_fuse + 3);

            const ggml_tensor * moe2 = add2->src[0] == mul2 ? add2->src[1] : add2->src[0];
            const ggml_tensor * sh2  = mul2->src[0] == sig2 ? mul2->src[1] : mul2->src[0];

            // the sum is read as moe; the output rows and the shared expert rows are the sum's columns. the output must
            // not take the memory of anything the kernel reads (dead in the graph's order after the sum)
            const bool disjoint =
                !ggml_metal_op_tensors_overlap(add2, experts) && !ggml_metal_op_tensors_overlap(add2, weights) &&
                !ggml_metal_op_tensors_overlap(add2, sh2)     && !ggml_metal_op_tensors_overlap(add2, mm2->src[0]) &&
                !ggml_metal_op_tensors_overlap(add2, mm2->src[1]);
            if (moe2 == dst && add2->ne[0] == dst->ne[0] && add2->ne[1] == dst->ne[1] && ggml_is_contiguous(add2) && disjoint) {
                fusion_sh = f2;
                sh_mm     = mm2;
                sh        = sh2;
                sh_add    = add2;
                n_sh      = n2;
            }
        }
    }

    if (n_sh > 0) {
        // the gate's nodes join the work in flight check of the sum's
        for (int i = 0; i < n_sh; ++i) {
            if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + n_fuse + i))) {
                ggml_metal_op_concurrency_reset(ctx);
                break;
            }
        }
    }

    ggml_metal_kargs_moe_reduce args = {
        /*.ne00 =*/ (int32_t) experts->ne[0],
        /*.ne02 =*/ (int32_t) experts->ne[2],
        /*.nb02 =*/ experts->nb[2],
        /*.K    =*/ n_sh ? (int32_t) sh_mm->src[0]->ne[0] : 0,
        /*.nbx1 =*/ n_sh ? sh_mm->src[1]->nb[1] : 0,
        /*.nbs1 =*/ n_sh ? sh->nb[1] : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_moe_reduce(lib, (int32_t) experts->ne[1], n_sh > 0);

    const int nth = std::min(256, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    const int n_col_tiles = (args.ne00 + nth - 1) / nth;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(experts), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(weights), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_sh ? sh_add : dst), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_sh ? sh_mm->src[0] : experts), 4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_sh ? sh_mm->src[1] : experts), 5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(n_sh ? sh : experts), 6);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, (uint32_t) args.ne02, (uint32_t) n_col_tiles, 1, nth, 1, 1);

    ctx->count_fusions(fusion);
    if (fusion_sh) {
        ctx->count_fusions(fusion_sh);
    }

    if (ggml_metal_fusion_info_debug(ctx->finfo) > 1) {
        GGML_LOG_DEBUG("%s: fuse: MOE_REDUCE%s\n", __func__, n_sh ? " + SHEXP_GATE" : "");
    }

    return n_fuse + n_sh;
}

int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    // long rows with a small k split into chunks; otherwise radix-select has a fixed single-workgroup-per-row cost
    // that is only amortized for long rows, many rows, or a large k, and the bitonic path wins
    const int ncols = op->src[0]->ne[0];
    const int k     = op->ne[0];
    const int nrows = ggml_nrows(op->src[0]);

    const bool use_radix =
        ncols > 2048 && (k > 64 || (nrows > 4 && ncols >= 8192));

    if (ncols >= GGML_METAL_TOP_K_CHUNKED_MIN_COLS && k <= GGML_METAL_TOP_K_CHUNKED_MAX_K) {
        ggml_metal_op_top_k_chunked(ctx, idx);
    } else if (use_radix) {
        ggml_metal_op_top_k_radix(ctx, idx);
    } else {
        ggml_metal_op_top_k_bitonic(ctx, idx);
    }

    return 1;
}

int ggml_metal_op_tri(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_tri args = {
        /*.ne00  =*/ ne00,
        /*.ne01  =*/ ne01,
        /*.ne02  =*/ ne02,
        /*.ne03  =*/ ne03,
        /*.nb00  =*/ nb00,
        /*.nb01  =*/ nb01,
        /*.nb02  =*/ nb02,
        /*.nb03  =*/ nb03,
        /*.ne0   =*/ ne0,
        /*.ne1   =*/ ne1,
        /*.ne2   =*/ ne2,
        /*.ne3   =*/ ne3,
        /*.nb0   =*/ nb0,
        /*.nb1   =*/ nb1,
        /*.nb2   =*/ nb2,
        /*.nb3   =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_tri(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    nth = std::min(nth, ne00);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_out_prod(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    ggml_metal_kargs_out_prod args = {
        /*.ne00 =*/ ne00,
        /*.ne01 =*/ ne01,
        /*.ne02 =*/ ne02,
        /*.ne03 =*/ ne03,
        /*.nb00 =*/ nb00,
        /*.nb01 =*/ nb01,
        /*.nb02 =*/ nb02,
        /*.nb03 =*/ nb03,
        /*.ne10 =*/ ne10,
        /*.ne11 =*/ ne11,
        /*.ne12 =*/ ne12,
        /*.ne13 =*/ ne13,
        /*.nb10 =*/ nb10,
        /*.nb11 =*/ nb11,
        /*.nb12 =*/ nb12,
        /*.nb13 =*/ nb13,
        /*.ne0  =*/ ne0,
        /*.ne1  =*/ ne1,
        /*.ne2  =*/ ne2,
        /*.ne3  =*/ ne3,
        /*.nb0  =*/ nb0,
        /*.nb1  =*/ nb1,
        /*.nb2  =*/ nb2,
        /*.nb3  =*/ nb3,
    };

    auto pipeline = ggml_metal_library_get_pipeline_out_prod(lib, op);

    const int threads = ne0 < 1 ? 1 : (int) ne0;
    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), threads);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne1, ne2, ne3, nth, 1, 1);

    return 1;
}

int ggml_metal_op_soft_max_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    float scale    = 1.0f;
    float max_bias = 0.0f;

    memcpy(&scale,    ((const int32_t *) op->op_params) + 0, sizeof(scale));
    memcpy(&max_bias, ((const int32_t *) op->op_params) + 1, sizeof(max_bias));

    GGML_ASSERT(max_bias == 0.0f);

    const bool use_vec4 = (ne00 % 4) == 0;

    ggml_metal_kargs_soft_max_back args = {
        /*.ne00   =*/ ne00,
        /*.ne00_4 =*/ ne00/4,
        /*.nb01   =*/ nb01,
        /*.nb02   =*/ nb02,
        /*.nb03   =*/ nb03,
        /*.nb11   =*/ nb11,
        /*.nb12   =*/ nb12,
        /*.nb13   =*/ nb13,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.scale  =*/ scale,
    };

    auto pipeline = ggml_metal_library_get_pipeline_soft_max_back(lib, op);

    int nth = 32; // SIMD width

    if (use_vec4) {
        const int ne00_4 = ne00/4;
        while (nth < ne00_4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nth *= 2;
        }
    } else {
        while (nth < ne00 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
            nth *= 2;
        }
    }

    nth = std::max(1, nth);
    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_rms_norm_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_rms_norm_back args = {
        /*.ne00   =*/ ne00,
        /*.ne00_4 =*/ ne00/4,
        /*.nb01   =*/ nb01,
        /*.nb02   =*/ nb02,
        /*.nb03   =*/ nb03,
        /*.nb11   =*/ nb11,
        /*.nb12   =*/ nb12,
        /*.nb13   =*/ nb13,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_rms_norm_back(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_gelu_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_gelu_back(lib, op);

    int64_t n = ggml_nelements(op);

    if (n % 4 == 0) {
        n /= 4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, 1, 1, 1);

    return 1;
}

int ggml_metal_op_sigmoid_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    auto pipeline = ggml_metal_library_get_pipeline_sigmoid_back(lib, op);

    int64_t n = ggml_nelements(op);

    if (n % 4 == 0) {
        n /= 4;
    }

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2);

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, 1, 1, 1);

    return 1;
}

int ggml_metal_op_l2_norm_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne1, op->src[1], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    GGML_ASSERT(ne00 % 4 == 0);

    float eps;
    memcpy(&eps, op->op_params, sizeof(float));

    ggml_metal_kargs_l2_norm_back args = {
        /*.ne00   =*/ ne00,
        /*.ne00_4 =*/ ne00/4,
        /*.nb01   =*/ nb01,
        /*.nb02   =*/ nb02,
        /*.nb03   =*/ nb03,
        /*.nb11   =*/ nb11,
        /*.nb12   =*/ nb12,
        /*.nb13   =*/ nb13,
        /*.nb1    =*/ nb1,
        /*.nb2    =*/ nb2,
        /*.nb3    =*/ nb3,
        /*.eps    =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_l2_norm_back(lib, op);

    int nth = 32; // SIMD width

    while (nth < ne00/4 && nth < ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) {
        nth *= 2;
    }

    nth = std::min(nth, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);

    return 1;
}

int ggml_metal_op_mul_mat_id_back_a(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * grad_out = op->src[0];
    const ggml_tensor * b        = op->src[1];
    const ggml_tensor * ids      = op->src[2];

    const int64_t fsz = sizeof(float);
    const int64_t isz = sizeof(int32_t);

    ggml_metal_kargs_mul_mat_id_back_a args = {
        /*.K        =*/ (int32_t) op->ne[0],
        /*.N        =*/ (int32_t) op->ne[1],
        /*.n_expert =*/ (int32_t) op->ne[2],
        /*.n_used   =*/ (int32_t) ids->ne[0],
        /*.n_tok    =*/ (int32_t) ids->ne[1],
        /*.b_ne1    =*/ (int32_t) b->ne[1],
        /*.g_nb1    =*/ grad_out->nb[1]/fsz,
        /*.g_nb2    =*/ grad_out->nb[2]/fsz,
        /*.b_nb1    =*/ b->nb[1]/fsz,
        /*.b_nb2    =*/ b->nb[2]/fsz,
        /*.ids_nb1  =*/ ids->nb[1]/isz,
        /*.d_nb1    =*/ op->nb[1]/fsz,
        /*.d_nb2    =*/ op->nb[2]/fsz,
    };

    auto pipeline = ggml_metal_library_get_pipeline_mul_mat_id_back_a(lib, op);

    int nth = std::min<int>(op->ne[0], ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(grad_out), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(b),        2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),      3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),       4);

    ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2], 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_mul_mat_id_back_b(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * as       = op->src[0];
    const ggml_tensor * grad_out = op->src[1];
    const ggml_tensor * ids      = op->src[2];

    const bool as_is_f32 = (as->type == GGML_TYPE_F32);

    const int64_t fsz = sizeof(float);
    const int64_t isz = sizeof(int32_t);

    ggml_metal_kargs_mul_mat_id_back_b args = {
        /*.K        =*/ (int32_t) op->ne[0],
        /*.N        =*/ (int32_t) grad_out->ne[0],
        /*.n_used   =*/ (int32_t) ids->ne[0],
        /*.n_tok    =*/ (int32_t) ids->ne[1],
        /*.n_expert =*/ (int32_t) as->ne[2],
        /*.dst_ne1  =*/ (int32_t) op->ne[1],
        /*.as_nb1   =*/ as_is_f32 ? as->nb[1]/fsz : 0,
        /*.as_nb2   =*/ as_is_f32 ? as->nb[2]/fsz : 0,
        /*.g_nb1    =*/ grad_out->nb[1]/fsz,
        /*.g_nb2    =*/ grad_out->nb[2]/fsz,
        /*.ids_nb1  =*/ ids->nb[1]/isz,
        /*.d_nb1    =*/ op->nb[1]/fsz,
        /*.d_nb2    =*/ op->nb[2]/fsz,
    };

    auto pipeline = ggml_metal_library_get_pipeline_mul_mat_id_back_b(lib, op);

    int nth = std::min<int>(op->ne[0], ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(as),       1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(grad_out), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ids),      3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),       4);

    ggml_metal_encoder_dispatch_threadgroups(enc, op->ne[1], op->ne[2], 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ssm_conv_back_sx(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * grad_out = op->src[0];
    const ggml_tensor * c        = op->src[1];

    const int64_t fsz = sizeof(float);

    const int32_t nc  = (int32_t) c->ne[0];
    const int32_t ncs = (int32_t) op->ne[0];
    const int32_t nr  = (int32_t) op->ne[1];
    const int32_t n_t = (int32_t) grad_out->ne[1];
    const int32_t n_s = (int32_t) op->ne[2];

    ggml_metal_kargs_ssm_conv_back_sx args = {
        /*.nc       =*/ nc,
        /*.ncs      =*/ ncs,
        /*.nr       =*/ nr,
        /*.n_t      =*/ n_t,
        /*.n_s      =*/ n_s,
        /*.grad_nb0 =*/ grad_out->nb[0]/fsz,
        /*.grad_nb1 =*/ grad_out->nb[1]/fsz,
        /*.grad_nb2 =*/ grad_out->nb[2]/fsz,
        /*.c_nb1    =*/ c->nb[1]/fsz,
        /*.dst_nb0  =*/ op->nb[0]/fsz,
        /*.dst_nb1  =*/ op->nb[1]/fsz,
        /*.dst_nb2  =*/ op->nb[2]/fsz,
    };

    auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_back_sx(lib, op);

    const int nth = std::min(32, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(grad_out), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(c),        2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),       3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (ncs + nth - 1)/nth, nr, n_s, nth, 1, 1);

    return 1;
}

int ggml_metal_op_ssm_conv_back_c(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * grad_out = op->src[0];
    const ggml_tensor * sx       = op->src[1];

    const int64_t fsz = sizeof(float);

    const int32_t nc  = (int32_t) op->ne[0];
    const int32_t nr  = (int32_t) op->ne[1];
    const int32_t n_t = (int32_t) grad_out->ne[1];
    const int32_t n_s = (int32_t) grad_out->ne[2];

    ggml_metal_kargs_ssm_conv_back_c args = {
        /*.nc       =*/ nc,
        /*.ncs      =*/ (int32_t) sx->ne[0],
        /*.nr       =*/ nr,
        /*.n_t      =*/ n_t,
        /*.n_s      =*/ n_s,
        /*.grad_nb0 =*/ grad_out->nb[0]/fsz,
        /*.grad_nb1 =*/ grad_out->nb[1]/fsz,
        /*.grad_nb2 =*/ grad_out->nb[2]/fsz,
        /*.sx_nb0   =*/ sx->nb[0]/fsz,
        /*.sx_nb1   =*/ sx->nb[1]/fsz,
        /*.sx_nb2   =*/ sx->nb[2]/fsz,
        /*.dst_nb1  =*/ op->nb[1]/fsz,
    };

    auto pipeline = ggml_metal_library_get_pipeline_ssm_conv_back_c(lib, op);

    const int nth = std::min(32, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(grad_out), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(sx),       2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),       3);

    ggml_metal_encoder_dispatch_threadgroups(enc, (nc + nth - 1)/nth, nr, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_gated_delta_net_back(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * q     = op->src[0];
    const ggml_tensor * k     = op->src[1];
    const ggml_tensor * v     = op->src[2];
    const ggml_tensor * g     = op->src[3];
    const ggml_tensor * beta  = op->src[4];
    const ggml_tensor * state = op->src[5];
    const ggml_tensor * d     = op->src[6];

    const int64_t fsz = sizeof(float);

    const int64_t S_v      = v->ne[0];
    const int64_t H        = v->ne[1];
    const int64_t n_tokens = v->ne[2];
    const int64_t n_seqs   = v->ne[3];
    const int64_t neq1     = q->ne[1];
    const int64_t neq3     = q->ne[3];
    // K (snapshot slot count) is set as an op param by ggml_gated_delta_net_back().
    const int64_t K        = ggml_get_op_params_i32(op, 0);

    const int64_t pad_q = GGML_PAD(ggml_nelements(q)     * fsz, GGML_MEM_ALIGN) / fsz;
    const int64_t pad_k = GGML_PAD(ggml_nelements(k)     * fsz, GGML_MEM_ALIGN) / fsz;
    const int64_t pad_v = GGML_PAD(ggml_nelements(v)     * fsz, GGML_MEM_ALIGN) / fsz;
    const int64_t pad_g = GGML_PAD(ggml_nelements(g)     * fsz, GGML_MEM_ALIGN) / fsz;
    const int64_t pad_b = GGML_PAD(ggml_nelements(beta)  * fsz, GGML_MEM_ALIGN) / fsz;
    const int64_t pad_s = GGML_PAD(ggml_nelements(state) * fsz, GGML_MEM_ALIGN) / fsz;

    const int64_t off_dk      = pad_q;
    const int64_t off_dv      = off_dk + pad_k;
    const int64_t off_dg      = off_dv + pad_v;
    const int64_t off_db      = off_dg + pad_g;
    const int64_t off_ds      = off_db + pad_b;
    const int64_t off_scratch = off_ds + pad_s;
    const int64_t wg_stride   = n_tokens * (2*S_v*S_v + 2*S_v);

    GGML_UNUSED(d);

    ggml_metal_kargs_gated_delta_net_back args = {
        /*.H           =*/ (int32_t) H,
        /*.n_tokens    =*/ (int32_t) n_tokens,
        /*.n_seqs      =*/ (int32_t) n_seqs,
        /*.K           =*/ (int32_t) K,
        /*.neq1        =*/ (int32_t) neq1,
        /*.rq3         =*/ (int32_t) (n_seqs / neq3),
        /*.s_off       =*/ (uint64_t) (S_v * H * n_tokens * n_seqs),
        /*.sq1         =*/ q->nb[1]/fsz,
        /*.sq2         =*/ q->nb[2]/fsz,
        /*.sq3         =*/ q->nb[3]/fsz,
        /*.sv1         =*/ v->nb[1]/fsz,
        /*.sv2         =*/ v->nb[2]/fsz,
        /*.sv3         =*/ v->nb[3]/fsz,
        /*.sb1         =*/ beta->nb[1]/fsz,
        /*.sb2         =*/ beta->nb[2]/fsz,
        /*.sb3         =*/ beta->nb[3]/fsz,
        /*.off_dk      =*/ (uint64_t) off_dk,
        /*.off_dv      =*/ (uint64_t) off_dv,
        /*.off_dg      =*/ (uint64_t) off_dg,
        /*.off_db      =*/ (uint64_t) off_db,
        /*.off_ds      =*/ (uint64_t) off_ds,
        /*.off_scratch =*/ (uint64_t) off_scratch,
        /*.wg_stride   =*/ (uint64_t) wg_stride,
        /*.scale       =*/ 1.0f / sqrtf((float) S_v),
    };

    auto pipeline = ggml_metal_library_get_pipeline_gated_delta_net_back(lib, op);

    const int nth = pipeline.nth;

    const size_t smem = pipeline.smem;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(q),     1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(k),     2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(v),     3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(g),     4);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(beta),  5);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(state), 6);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(d),     7);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),    8);

    ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, neq1, neq3, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_adamw(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_adamw(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_adamw args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[4]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_opt_step_sgd(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS( int32_t, ne,  op,         ne);
    GGML_TENSOR_LOCALS(uint64_t, nb,  op,         nb);

    auto pipeline = ggml_metal_library_get_pipeline_opt_step_sgd(lib, op);

    const int64_t np = ggml_nelements(op->src[0]);
    ggml_metal_kargs_opt_step_sgd args = {
        /*.np =*/ np,
    };

    int ida = 0;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), ida++);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), ida++);

    const int nth = std::min(ggml_metal_pipeline_max_theads_per_threadgroup(pipeline), ne0);
    const int64_t n = (np + nth - 1) / nth;

    ggml_metal_encoder_dispatch_threadgroups(enc, n, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_count_equal(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t,  ne0, op->src[0], ne);
    GGML_TENSOR_LOCALS(uint64_t, nb0, op->src[0], nb);
    GGML_TENSOR_LOCALS(uint64_t, nb1, op->src[1], nb);

    {
        ggml_metal_kargs_memset args = { /*.val =*/ 0 };

        auto pipeline = ggml_metal_library_get_pipeline_memset(lib, op);

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 1);

        ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1, 1, 1);
    }

    ggml_metal_op_concurrency_reset(ctx);

    {
        ggml_metal_kargs_count_equal args = {
            /*.ne00 =*/ ne00,
            /*.ne01 =*/ ne01,
            /*.ne02 =*/ ne02,
            /*.ne03 =*/ ne03,
            /*.nb00 =*/ nb00,
            /*.nb01 =*/ nb01,
            /*.nb02 =*/ nb02,
            /*.nb03 =*/ nb03,
            /*.nb10 =*/ nb10,
            /*.nb11 =*/ nb11,
            /*.nb12 =*/ nb12,
            /*.nb13 =*/ nb13,
        };

        auto pipeline = ggml_metal_library_get_pipeline_count_equal(lib, op);

        const size_t smem = pipeline.smem;

        const int nth = 32*pipeline.nsg;

        GGML_ASSERT(nth <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));

        ggml_metal_encoder_set_pipeline(enc, pipeline);
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);

        ggml_metal_encoder_set_threadgroup_memory_size(enc, smem, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, ne01, ne02, ne03, nth, 1, 1);
    }

    return 1;
}

static bool ggml_metal_dw_ln_fusion_enabled() {
    static const bool enabled = getenv("GGML_METAL_FUSION_DW_LN_DISABLE") == nullptr;
    return enabled;
}

#define GGML_METAL_DW_LN_MAX_PER_THREAD 8
#define GGML_METAL_NORM_CHANNEL_MAX_SIMDGROUPS 8

static bool ggml_metal_tensors_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const ggml_metal_buffer_id ba = ggml_metal_get_buffer_id(a);
    const ggml_metal_buffer_id bb = ggml_metal_get_buffer_id(b);
    if (ba.metal != bb.metal) {
        return false;
    }
    return ba.offs < bb.offs + ggml_nbytes(b) && bb.offs < ba.offs + ggml_nbytes(a);
}

// Scratch for the channel layer norm reduction: one float per simdgroup.
static const size_t ggml_metal_norm_channel_shared_bytes = GGML_METAL_NORM_CHANNEL_MAX_SIMDGROUPS * sizeof(float);
static const int    ggml_metal_norm_channel_max_threads  = GGML_METAL_NORM_CHANNEL_MAX_SIMDGROUPS * 32;

// Threads per timestep for the channel layer norm: a multiple of 32 covering C, capped at 256.
static int ggml_metal_norm_channel_nth(int C) {
    const int max_threads = ggml_metal_norm_channel_max_threads;
    int nth = 32;
    while (nth < C && nth < max_threads) nth *= 2;
    if (nth > C) nth = ((C + 31) / 32) * 32;
    if (nth > max_threads) nth = max_threads;
    if (nth < 32) nth = 32;
    return nth;
}

// The layer norm consuming this depthwise output when both fit one dispatch: same layout, channels
// within the per-thread registers, and a result that does not alias the input the kernel keeps reading.
static const ggml_tensor * ggml_metal_dw_ln_match(ggml_metal_op_t ctx, int idx, int32_t layout, int C, int nth) {
    if (!ctx->use_fusion() || !ggml_metal_dw_ln_fusion_enabled() || idx + 1 >= ctx->n_nodes()) {
        return nullptr;
    }
    const ggml_op ops[2] = { GGML_OP_CONV_1D_DW_DIRECT, GGML_OP_NORM_CHANNEL };
    const int gi = ctx->graph_idx(idx);
    if (ctx->graph_idx(idx + 1) != gi + 1 || !ggml_can_fuse(ctx->graph(), gi, ops, 2)) {
        return nullptr;
    }
    const ggml_tensor * dw = ctx->node(idx);
    const ggml_tensor * ln = ctx->node(idx + 1);
    if (ln->src[0] != dw || ggml_get_op_params_i32(ln, 1) != layout) {
        return nullptr;
    }
    if (C > nth * GGML_METAL_DW_LN_MAX_PER_THREAD || ggml_metal_tensors_overlap(ln, dw->src[0])) {
        return nullptr;
    }
    return ln;
}

static int ggml_metal_op_conv_1d_dw_direct_norm_channel(ggml_metal_op_t ctx, int idx, const ggml_tensor * ln,
                                                            const ggml_metal_kargs_conv_1d_dw_direct & dw, int nth) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    float eps;
    memcpy(&eps, ln->op_params, sizeof(eps));

    ggml_metal_kargs_conv_1d_dw_direct_norm_channel args = {
        /*.L        =*/ dw.L,
        /*.C        =*/ dw.C,
        /*.B        =*/ dw.B,
        /*.K        =*/ dw.K,
        /*.dilation =*/ dw.dilation,
        /*.has_bias =*/ dw.has_bias,
        /*.causal   =*/ dw.causal,
        /*.seg_len  =*/ dw.seg_len,
        /*.sxt      =*/ dw.sxt,
        /*.sxc      =*/ dw.sxc,
        /*.syt      =*/ dw.syt,
        /*.syc      =*/ dw.syc,
        /*.eps      =*/ eps,
    };

    auto pipeline = ggml_metal_library_get_pipeline_conv_1d_dw_direct_norm_channel(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // x
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // w
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2] ? op->src[2] : op->src[0]), 3); // bias
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ln->src[1]), 4); // g
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ln->src[2]), 5); // b
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(ln),         6); // y
    ggml_metal_encoder_set_threadgroup_memory_size(enc, ggml_metal_norm_channel_shared_bytes, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, dw.L, dw.B, 1, nth, 1, 1);

    return 2;
}

int ggml_metal_op_snake(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const int     T     = (int) op->ne[0];
    const int     C     = (int) op->ne[1];
    const int64_t total = (int64_t) T * C;

    auto pipeline = ggml_metal_library_get_pipeline_snake(lib, op->src[0]->type);

    ggml_metal_kargs_snake args = {
        /*.T  =*/ T,
        /*.C  =*/ C,
        /*.ne =*/ total,
    };

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4);

    const int     nth = 256;
    const int64_t ntg = (total + nth - 1) / nth;
    GGML_ASSERT(ntg <= INT32_MAX);
    ggml_metal_encoder_dispatch_threadgroups(enc, (int) ntg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_lstm_cell(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    const ggml_tensor * mask = op->src[2];

    // Unmasked: src1 is c_prev [H, N]. Masked: src1 is hc_prev [2H, N] and c
    // starts half a row in.
    const int32_t H = (int32_t) (op->ne[0]/GGML_LSTM_N_OUTS);
    const int32_t N = (int32_t) op->src[1]->ne[1];

    ggml_metal_kargs_lstm_cell args = {
        /*.H           =*/ H,
        /*.N           =*/ N,
        /*.prev_row    =*/ (int32_t) op->src[1]->ne[0],
        /*.c_base      =*/ mask ? H : 0,
        /*.mask_stride =*/ (mask && ggml_nelements(mask) > 1) ? 1 : 0,
    };

    auto pipeline = ggml_metal_library_get_pipeline_lstm_cell(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // gates
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // c_prev / hc_prev
    if (mask) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mask), 3);     // select mask
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   4);     // h_new | c_new
    } else {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op),   3);     // h_new | c_new
    }

    // Flat 1D grid over H*N elements with a grid-stride loop for high occupancy.
    const int64_t total = (int64_t) H * (int64_t) N;
    const int     nth   = 256;
    int64_t ntg = (total + nth - 1) / nth;
    if (ntg < 1)      ntg = 1;
    if (ntg > 65535)  ntg = 65535;  // grid-stride covers the remainder
    ggml_metal_encoder_dispatch_threadgroups(enc, (int) ntg, 1, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_tdt_step(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    ggml_metal_kargs_tdt_step args = {
        /*.n_dur       =*/ (int32_t) ggml_nelements(op->src[3]),
        /*.blank_id    =*/ ggml_get_op_params_i32(op, 0),
        /*.max_symbols =*/ ggml_get_op_params_i32(op, 1),
        /*.rnnt        =*/ ggml_get_op_params_i32(op, 2),
    };

    auto pipeline = ggml_metal_library_get_pipeline_tdt_step(lib, op);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // token
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // duration index
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3); // loop counters
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4); // duration table
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         5);

    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 1, 1, 1);

    return 1;
}

int ggml_metal_op_conv_1d_dw_direct(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS( int32_t, ne, op, ne);

    const int32_t * opts = (const int32_t *) op->op_params;
    const int K        = opts[0];
    const int dilation = opts[1];
    // opts[2] layout (0 = [T, C], 1 = [C, T]), opts[3] causal (0 = edge clamp, 1 = left pad),
    // opts[4] segment length along T (0 = the whole row).
    const int32_t layout = opts[2];
    const int32_t causal = opts[3];
    const int32_t seg_len = opts[4];

    int L, C, sxt, sxc, syt, syc;
    if (layout == 0) {
        L = ne0; C = ne1;
        sxt = 1; sxc = L; syt = 1; syc = L;
    } else {
        C = ne0; L = ne1;
        sxt = C; sxc = 1; syt = C; syc = 1;
    }

    ggml_metal_kargs_conv_1d_dw_direct args = {
        /*.L        =*/ L,
        /*.C        =*/ C,
        /*.B        =*/ ne2,
        /*.K        =*/ K,
        /*.dilation =*/ dilation,
        /*.has_bias =*/ (op->src[2] != nullptr) ? 1 : 0,
        /*.causal   =*/ causal,
        /*.seg_len  =*/ seg_len,
        /*.sxt      =*/ sxt,
        /*.sxc      =*/ sxc,
        /*.syt      =*/ syt,
        /*.syc      =*/ syc,
    };

    const int ln_nth = ggml_metal_norm_channel_nth(C);
    if (const ggml_tensor * ln = ggml_metal_dw_ln_match(ctx, idx, layout, C, ln_nth)) {
        if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + 1))) {
            ggml_metal_op_concurrency_reset(ctx);
        }
        return ggml_metal_op_conv_1d_dw_direct_norm_channel(ctx, idx, ln, args, ln_nth);
    }

    auto pipeline = ggml_metal_library_get_pipeline_conv_1d_dw_direct(lib, op);

    // Cap threads-per-threadgroup at min(L, 1024).  One threadgroup per
    // channel; threads stride over time.
    int nth = L;
    if (nth > 1024) nth = 1024;
    if (nth < 1)    nth = 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // x
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // w
    if (op->src[2] != nullptr) {
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[2]), 3); // bias
    } else {
        // Bind src[0] as a harmless placeholder; the kernel won't read it.
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 3);
    }
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4); // y

    ggml_metal_encoder_dispatch_threadgroups(enc, C, ne2, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_norm_channel(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t, ne, op, ne);

    // op_params layout: [eps (f32), layout_flag (i32)].  layout_flag is
    // 0 (default) for [T, C] activations (T inner-most, the historical
    // contract), 1 for [C, T] (C inner-most — full B2 path).
    float eps;
    memcpy(&eps, op->op_params, sizeof(eps));
    const int32_t layout = ((const int32_t *) op->op_params)[1];

    int L, C;
    int sxt, sxc, syt, syc;
    if (layout == 0) {
        // [T, C]: ne0 = T, ne1 = C.  T inner-most (stride 1), C outer (stride L).
        L = ne0;
        C = ne1;
        sxt = 1;       sxc = L;
        syt = 1;       syc = L;
    } else {
        // [C, T]: ne0 = C, ne1 = T.  C inner-most (stride 1), T outer (stride C).
        C = ne0;
        L = ne1;
        sxt = C;       sxc = 1;
        syt = C;       syc = 1;
    }

    ggml_metal_kargs_norm_channel args = {
        /*.L   =*/ L,
        /*.C   =*/ C,
        /*.B   =*/ ne2,
        /*.eps =*/ eps,
        /*.sxt =*/ sxt,
        /*.sxc =*/ sxc,
        /*.syt =*/ syt,
        /*.syc =*/ syc,
    };

    auto pipeline = ggml_metal_library_get_pipeline_norm_channel(lib, op);

    const int nth = ggml_metal_norm_channel_nth(C);

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // x
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // g
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3); // b
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         4); // y
    ggml_metal_encoder_set_threadgroup_memory_size(enc, ggml_metal_norm_channel_shared_bytes, 0);

    ggml_metal_encoder_dispatch_threadgroups(enc, L, ne2, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_scale_residual(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t, ne, op, ne);

    // op_params[0]: 0 = [T, C], 1 = [C, T], 2 = [T, C] input to [C, T] output.
    const int32_t layout = ((const int32_t *) op->op_params)[0];

    int L, C, sxt, sxc, syt, syc, srt, src;
    if (layout == 0) {
        L = ne0; C = ne1;
        sxt = 1; sxc = L; syt = 1; syc = L; srt = 1; src = L;
    } else {
        C = ne0; L = ne1;
        sxt = layout == 1 ? C : 1;
        sxc = layout == 1 ? 1 : L;
        syt = C; syc = 1; srt = C; src = 1;
    }

    ggml_metal_kargs_scale_residual args = {
        /*.L   =*/ L,
        /*.C   =*/ C,
        /*.B   =*/ ne2,
        /*.sxt =*/ sxt,
        /*.sxc =*/ sxc,
        /*.syt =*/ syt,
        /*.syc =*/ syc,
        /*.srt =*/ srt,
        /*.src =*/ src,
    };

    auto pipeline = ggml_metal_library_get_pipeline_scale_residual(lib, op);

    int nth = L;
    if (nth > 256) nth = 256;
    if (nth < 1)   nth = 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // x
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // bias
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[2]), 3); // gamma
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[3]), 4); // residual
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         5); // y

    ggml_metal_encoder_dispatch_threadgroups(enc, C, ne2, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_bias_gelu(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t, ne, op, ne);

    // op_params[0]: 0 = [T, C], 1 = [C, T], 2 = [T, C] input to [C, T] output.
    const int32_t layout = ((const int32_t *) op->op_params)[0];

    int L, C, sxt, sxc, syt, syc;
    if (layout == 0) {
        L = ne0; C = ne1;
        sxt = 1; sxc = L; syt = 1; syc = L;
    } else {
        C = ne0; L = ne1;
        sxt = layout == 1 ? C : 1;
        sxc = layout == 1 ? 1 : L;
        syt = C; syc = 1;
    }

    ggml_metal_kargs_bias_gelu args = {
        /*.L   =*/ L,
        /*.C   =*/ C,
        /*.B   =*/ ne2,
        /*.sxt =*/ sxt,
        /*.sxc =*/ sxc,
        /*.syt =*/ syt,
        /*.syc =*/ syc,
    };

    auto pipeline = ggml_metal_library_get_pipeline_bias_gelu(lib, op);

    int nth = L;
    if (nth > 256) nth = 256;
    if (nth < 1)   nth = 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // x
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[1]), 2); // bias
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         3); // y

    ggml_metal_encoder_dispatch_threadgroups(enc, C, ne2, 1, nth, 1, 1);

    return 1;
}

int ggml_metal_op_pad_replicate_1d(ggml_metal_op_t ctx, int idx) {
    ggml_tensor * op = ctx->node(idx);

    ggml_metal_library_t lib = ctx->lib;
    ggml_metal_encoder_t enc = ctx->enc;

    GGML_TENSOR_LOCALS(int32_t, ne, op, ne);

    const int pad_left = ((const int32_t *) op->op_params)[0];
    // opts[2]: layout flag (opts[1] = pad_right).  0 = [T, C], 1 = [C, T].
    const int32_t layout = ((const int32_t *) op->op_params)[2];

    int L_in, L_out, C, sxt, sxc, syt, syc;
    if (layout == 0) {
        L_in  = (int) op->src[0]->ne[0];
        C     = (int) op->src[0]->ne[1];
        L_out = ne0;
        sxt = 1;     sxc = L_in;   syt = 1;     syc = L_out;
    } else {
        C     = (int) op->src[0]->ne[0];
        L_in  = (int) op->src[0]->ne[1];
        L_out = ne1;
        sxt = C;     sxc = 1;      syt = C;     syc = 1;
    }

    ggml_metal_kargs_pad_replicate_1d args = {
        /*.L_in     =*/ L_in,
        /*.L_out    =*/ L_out,
        /*.C        =*/ C,
        /*.pad_left =*/ pad_left,
        /*.sxt      =*/ sxt,
        /*.sxc      =*/ sxc,
        /*.syt      =*/ syt,
        /*.syc      =*/ syc,
    };

    auto pipeline = ggml_metal_library_get_pipeline_pad_replicate_1d(lib, op);

    int nth = L_out;
    if (nth > 256) nth = 256;
    if (nth < 1)   nth = 1;

    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1); // x
    ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op),         2); // y

    ggml_metal_encoder_dispatch_threadgroups(enc, C, 1, 1, nth, 1, 1);

    return 1;
}
