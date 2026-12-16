#include "ggml-metal-fusion.h"

#include "ggml-metal-impl.h"
#include "ggml-metal-common.h"
#include "ggml-metal-device.h"

#include "ggml-backend-impl.h"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

// derive the non-empty op sequence from the raw `ops_all` sequence
static std::vector<ggml_op> ggml_metal_fusion_filter_ops(const std::vector<ggml_op> & ops_all) {
    std::vector<ggml_op> ops;

    for (ggml_op op : ops_all) {
        if (!ggml_op_is_empty(op)) {
            ops.push_back(op);
        }
    }

    return ops;
}

struct ggml_metal_fusion {
    ggml_metal_fusion_id id;

    std::vector<ggml_op> ops;     // non-empty op sequence, derived from ops_all
    std::vector<ggml_op> ops_all; // full raw op sequence (may include empty RESHAPE/VIEW nodes)
    std::vector<int>     outs;    // additional fused output nodes, relative to ops

    // if unsafe: the generic chain/shape + ggml_can_fuse_subgraph checks are skipped and the
    // check callback below is the sole validator (used for patterns that are not elision chains,
    // e.g. the gdn + cache-cpy write-through fusion)
    bool unsafe;

    // extra backend constraints on top of ggml_can_fuse_subgraph
    // nodes[j] is the j-th node of the pattern; node_idxs[idx + j] is its raw graph index
    bool (*check)(const struct ggml_metal_fusion   * fusion,
                  const struct ggml_tensor * const * nodes,
                  const struct ggml_cgraph         * gf,
                  const int                        * node_idxs,
                        int                          idx,
                        ggml_metal_fusion_mode       mode);

    ggml_metal_fusion(
            ggml_metal_fusion_id id,
            const std::vector<ggml_op> & ops_all,
            const std::vector<int> & outs,
            bool unsafe,
            bool (*check)(const struct ggml_metal_fusion   * fusion,
                          const struct ggml_tensor * const * nodes,
                          const struct ggml_cgraph         * gf,
                          const int                        * node_idxs,
                                int                          idx,
                                ggml_metal_fusion_mode       mode))
        : id(id),
          ops(ggml_metal_fusion_filter_ops(ops_all)),
          ops_all(ops_all),
          outs(outs),
          unsafe(unsafe),
          check(check) {
    }
};

ggml_metal_fusion_id ggml_metal_fusion_get_id(const ggml_metal_fusion * fusion) {
    return fusion->id;
}

// ---- helpers -------------------------------------------------------------

// true if two tensors live in the same Metal buffer
static bool ggml_metal_fusion_same_buffer(const ggml_tensor * a, const ggml_tensor * b) {
    if (!a || !b) {
        return false;
    }

    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    ggml_metal_buffer_t ca = (ggml_metal_buffer_t) ba->context;
    ggml_metal_buffer_t cb = (ggml_metal_buffer_t) bb->context;

    return ggml_metal_buffer_get_id(ca, a).metal == ggml_metal_buffer_get_id(cb, b).metal;
}

// true if the memory of two tensors overlaps in the same Metal buffer
static bool ggml_metal_fusion_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    ggml_backend_buffer_t ba = a->view_src ? a->view_src->buffer : a->buffer;
    ggml_backend_buffer_t bb = b->view_src ? b->view_src->buffer : b->buffer;

    const ggml_metal_buffer_id bid_a = ggml_metal_buffer_get_id((ggml_metal_buffer_t) ba->context, a);
    const ggml_metal_buffer_id bid_b = ggml_metal_buffer_get_id((ggml_metal_buffer_t) bb->context, b);

    if (bid_a.metal == nullptr || bid_a.metal != bid_b.metal) {
        return false;
    }

    return bid_a.offs <= bid_b.offs
        ? bid_b.offs - bid_a.offs < ggml_nbytes(a)
        : bid_a.offs - bid_b.offs < ggml_nbytes(b);
}

// true if every row of f32 tensor t starts 16-byte aligned, so a kernel can read it as float4
static bool ggml_metal_fusion_float4_rows(const ggml_tensor * t) {
    constexpr size_t align = 4*sizeof(float);

    ggml_backend_buffer_t buf = t->view_src ? t->view_src->buffer : t->buffer;
    const ggml_metal_buffer_id bid = ggml_metal_buffer_get_id((ggml_metal_buffer_t) buf->context, t);

    return bid.offs % align == 0 && t->nb[1] % align == 0 && t->nb[2] % align == 0 && t->nb[3] % align == 0;
}

// true if a and b visit the same bytes in the same element order: the same layout, or both contiguous with equal sizes
static bool ggml_metal_fusion_same_linear_layout(const ggml_tensor * a, const ggml_tensor * b) {
    return a->type == b->type && ggml_nbytes(a) == ggml_nbytes(b) &&
        (ggml_are_same_layout(a, b) || (ggml_is_contiguous(a) && ggml_is_contiguous(b)));
}

// true if the byte ranges of a and b overlap, except when b is exactly a: the same data in the same linear layout
static bool ggml_metal_fusion_partial_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    return !(a->data == b->data && ggml_metal_fusion_same_linear_layout(a, b)) && ggml_metal_fusion_overlap(a, b);
}

// the raw graph indices of an unsafe pattern whose non-empty nodes start at idx: the raw nodes from the first to the
// last non-empty node must match fusion->ops_all one to one. returns the raw node count, or 0 if they do not
static int ggml_metal_fusion_raw_span(
        const ggml_metal_fusion * fusion,
        const ggml_cgraph       * gf,
        const int               * node_idxs,
              int                 idx,
              int               * raw_idxs) {
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + (int) fusion->ops.size() - 1];
    const int raw_count = raw_end - raw_start + 1;

    if (raw_count != (int) ops_all.size() || raw_count > GGML_METAL_FUSION_MAX) {
        return 0;
    }

    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return 0;
        }
    }

    return raw_count;
}

// ---- pattern checks ------------------------------------------------------

// NORM/RMS_NORM + MUL + ADD: the weight/bias of each fused step must match the norm input
// width, be contiguous rows, and the fused outputs must stay F32
static bool ggml_metal_fusion_check_norm(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    GGML_ASSERT(fusion->ops.size() >= 2);

    if (fusion->id == GGML_METAL_FUSION_NORM_SCALE) {
        GGML_ASSERT(fusion->ops.size() == 2);

        const ggml_tensor * scale = nodes[1];
        if (scale->op != GGML_OP_SCALE || scale->src[0] != nodes[0] || scale->src[1] ||
            scale->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        // the fused MUL/ADD must read the previous node as src0
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        // the weight/bias must have the same row width as the norm input
        if (nodes[j]->src[1]->ne[0] != nodes[0]->ne[0]) {
            return false;
        }

        if (!ggml_is_contiguous_rows(nodes[j]->src[1])) {
            return false;
        }

        if (nodes[j]->type != GGML_TYPE_F32) {
            return false;
        }
    }

    return true;
}

// SSM_CONV + UNARY (silu)
static bool ggml_metal_fusion_check_ssm_conv_silu(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * conv = nodes[0];
    const ggml_tensor * un   = nodes[1];

    if (conv->op != GGML_OP_SSM_CONV || un->op != GGML_OP_UNARY || un->src[0] != conv || un->src[1]) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU) {
        return false;
    }

    if (conv->type != GGML_TYPE_F32 || un->type != GGML_TYPE_F32 || !ggml_is_contiguous_rows(un)) {
        return false;
    }

    return true;
}

// CONCAT + CPY + SSM_CONV + UNARY(silu): one decode step of a d_conv = 4 conv, as the gated delta net layers build it.
// the concat of the conv state and the new input feeds only the conv and the cpy of its last 3 columns into the conv
// state cache, so the kernel reads the state and the input directly, writes the new state and the silu output, and
// the concat is elided (unsafe = true). the state may be the cache row the cpy writes: each channel is updated in
// place by the thread that read it
static bool ggml_metal_fusion_ssm_conv_state_ok(
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode,
              bool                     prefill = false) {
    const ggml_tensor * cc   = nodes[0];
    const ggml_tensor * cpy  = nodes[1];
    const ggml_tensor * conv = nodes[2];
    const ggml_tensor * un   = nodes[3];
    const ggml_tensor * tail = cpy->src[0];
    const ggml_tensor * dst  = cpy->src[1];
    const ggml_tensor * st   = cc->src[0];
    const ggml_tensor * x    = cc->src[1];
    const ggml_tensor * w    = conv->src[1];

    const int64_t C      = st->ne[1];
    const int64_t n_seqs = st->ne[2];

    if (ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        st->ne[0] != 3 || st->ne[3] != 1 || st->nb[0] != sizeof(float) ||
        x->ne[1] != C || x->ne[2] != n_seqs || x->ne[3] != 1) {
        return false;
    }

    // a single new column: the decode step; several (a prompt) only for the plain conv step, see
    // kernel_ssm_conv_state_prefill_f32
    if (mode == GGML_METAL_FUSION_FULL && x->ne[0] != 1 && !prefill) {
        return false;
    }

    // tree windows (ggml_ssm_conv_tree) only fuse as GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE
    if (conv->src[0] != cc || conv->src[2] || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || !ggml_is_contiguous(w)) {
        return false;
    }

    if (un->src[0] != conv || un->src[1] || ggml_get_unary_op(un) != GGML_UNARY_OP_SILU ||
        un->type != GGML_TYPE_F32 || !ggml_is_contiguous(un)) {
        return false;
    }

    // the cpy stores the last 3 columns, the new state, into contiguous cache rows
    if (tail->view_src != cc || tail->view_offs != (size_t) (cc->ne[0] - 3)*sizeof(float) ||
        tail->ne[0] != 3 || tail->ne[1] != C || tail->ne[2] != n_seqs || tail->ne[3] != 1 ||
        tail->nb[1] != cc->nb[1] || tail->nb[2] != cc->nb[2]) {
        return false;
    }

    if (tail->op != GGML_OP_VIEW || dst->type != GGML_TYPE_F32 ||
        dst->ne[0] != 3*C || ggml_nrows(dst) != n_seqs || dst->nb[0] != sizeof(float)) {
        return false;
    }

    // the concat and the tail view are elided: they may have no consumers outside the group
    int raw_idxs[5] = { node_idxs[idx], -1, node_idxs[idx + 1], node_idxs[idx + 2], node_idxs[idx + 3] };
    for (int i = raw_idxs[0] + 1; i < raw_idxs[2]; ++i) {
        if (gf->nodes[i] == tail) {
            raw_idxs[1] = i;
            break;
        }
    }
    if (raw_idxs[1] < 0) {
        return false;
    }

    static const ggml_op ops[5] = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY };
    const int outputs[2] = { raw_idxs[2], raw_idxs[4] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 5, ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the state is read in place or from elsewhere; a partial overlap would let a thread overwrite another's state.
        // with several new columns, other threads read the state than the one that writes the new state: no overlap
        if (ggml_metal_fusion_partial_overlap(st, dst) || (x->ne[0] != 1 && ggml_metal_fusion_overlap(st, dst))) {
            return false;
        }
        // the silu output is written while other threadgroups still read the inputs: the weights too (only a computed
        // w can alias it: the allocator may reuse w's memory for un once the conv has read it)
        if (ggml_metal_fusion_overlap(un, st) || ggml_metal_fusion_overlap(un, x) || ggml_metal_fusion_overlap(un, dst) ||
            ggml_metal_fusion_overlap(un, w) || ggml_metal_fusion_overlap(dst, x) || ggml_metal_fusion_overlap(dst, w)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_ssm_conv_state(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    return ggml_metal_fusion_ssm_conv_state_ok(nodes, gf, node_idxs, idx, mode, /*prefill =*/ true);
}

// true if each element of the conv state [3, C, n_seqs] sits at the byte of its channel and sequence in rollback slot 0
static bool ggml_metal_fusion_conv_verify_in_place(const ggml_tensor * st, const ggml_tensor * sr) {
    return st->data == sr->data && st->nb[0] == sizeof(float) && sr->nb[0] == sizeof(float) &&
        st->nb[1] == sr->nb[2] && st->nb[2] == sr->nb[3];
}

// most tokens of a fused verify conv: its kernel runs a channel's tokens in one thread, the batched SSM_CONV kernel a
// thread per token. M5 Ultra, 8192 channels (Qwen4-35B-A3B), one sequence, us per conv: 32 tokens 25.3 vs 33.0
// unfused, 64 40.8 vs 44.7, 128 69.5 vs 63.9, 512 222 vs 184
static constexpr int64_t GGML_METAL_SSM_CONV_VERIFY_MAX_TOKENS = 64;

// CONCAT + SET_ROWS + SSM_CONV + UNARY(silu): the conv of a verify batch as build_conv_state_store builds it when the
// memory keeps rollback slots: the concat of the conv state and the n_t new columns feeds the conv and a SET_ROWS of
// its 3-column windows into slot rows of the conv state cache. the kernel reads the state and the input directly and
// the concat is elided (unsafe = true); the state may be slot 0 of its own cache row, which each thread reads before
// it writes it
static bool ggml_metal_fusion_check_ssm_conv_verify(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * cc   = nodes[0];
    const ggml_tensor * sr   = nodes[1];
    const ggml_tensor * conv = nodes[2];
    const ggml_tensor * un   = nodes[3];
    const ggml_tensor * st   = cc->src[0];
    const ggml_tensor * x    = cc->src[1];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * win  = sr->src[0]; // ggml_set_rows: src[0] the rows, src[1] their indices, src[2] the destination
    const ggml_tensor * ids  = sr->src[1];

    const int64_t C      = st->ne[1];
    const int64_t n_seqs = st->ne[2];
    const int64_t n_t    = x->ne[0];

    if (ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        st->ne[0] != 3 || st->ne[3] != 1 || st->nb[0] != sizeof(float) ||
        x->ne[1] != C || x->ne[2] != n_seqs || x->ne[3] != 1) {
        return false;
    }

    // a single new token is left to the decode fusions, and above GGML_METAL_SSM_CONV_VERIFY_MAX_TOKENS the batched
    // SSM_CONV kernel is faster. the graph optimizer still packs the group, so the node order does not depend on the
    // ubatch size and the allocator can reuse the plan of the reserved graph
    if (mode == GGML_METAL_FUSION_FULL && (n_t < 2 || n_t > GGML_METAL_SSM_CONV_VERIFY_MAX_TOKENS)) {
        return false;
    }

    // tree windows (ggml_ssm_conv_tree) only fuse as GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE
    if (conv->src[0] != cc || conv->src[2] || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || !ggml_is_contiguous(w)) {
        return false;
    }

    if (un->src[0] != conv || un->src[1] || ggml_get_unary_op(un) != GGML_UNARY_OP_SILU ||
        un->type != GGML_TYPE_F32 || !ggml_is_contiguous(un)) {
        return false;
    }

    // window i: the 3 columns of the concat rows from column off + i, written to slot ids[i] of each channel and sequence
    if (sr->type != GGML_TYPE_F32 || sr->ne[0] != 3 || sr->ne[2] != C || sr->ne[3] != n_seqs || sr->nb[0] != sizeof(float)) {
        return false;
    }

    if (win->op != GGML_OP_VIEW || win->view_src != cc || win->type != GGML_TYPE_F32 ||
        win->ne[0] != 3 || win->ne[2] != C || win->ne[3] != n_seqs ||
        win->nb[0] != sizeof(float) || win->nb[1] != sizeof(float) || win->nb[2] != cc->nb[1] || win->nb[3] != cc->nb[2] ||
        win->view_offs % sizeof(float) != 0 || (int64_t) (win->view_offs/sizeof(float)) + win->ne[1] + 2 > cc->ne[0]) {
        return false;
    }

    if (ids->type != GGML_TYPE_I32 || ids->ne[0] != win->ne[1] || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }

    // the concat and the window view are elided: they may have no consumers outside the group
    int raw_idxs[5] = { node_idxs[idx], -1, node_idxs[idx + 1], node_idxs[idx + 2], node_idxs[idx + 3] };
    for (int i = raw_idxs[0] + 1; i < raw_idxs[2]; ++i) {
        if (gf->nodes[i] == win) {
            raw_idxs[1] = i;
            break;
        }
    }
    if (raw_idxs[1] < 0) {
        return false;
    }

    static const ggml_op ops[5] = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_SET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY };
    const int outputs[2] = { raw_idxs[2], raw_idxs[4] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 5, ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(st, sr) && !ggml_metal_fusion_conv_verify_in_place(st, sr)) {
            return false;
        }
        if (ggml_metal_fusion_overlap(un, st) || ggml_metal_fusion_overlap(un, x) || ggml_metal_fusion_overlap(un, sr) ||
            ggml_metal_fusion_overlap(un, ids) || ggml_metal_fusion_overlap(un, w) || ggml_metal_fusion_overlap(sr, x) ||
            ggml_metal_fusion_overlap(sr, w) ||
            ggml_metal_fusion_overlap(sr, ids)) {
            return false;
        }
    }

    return true;
}

// CONCAT + GET_ROWS + SET_ROWS + SSM_CONV(tree) + UNARY(silu): GGML_METAL_FUSION_SSM_CONV_VERIFY for a tree verify, as
// build_conv_state_store builds it for a tree ubatch: the window after token t (the 3 columns of its path that end at it)
// is gathered from the concat viewed as single columns and written to slot ids[t], and the conv reads the columns of the
// path through its window table (ggml_ssm_conv_tree). the kernel takes the slot windows from that table too, as columns
// win[1, t], win[2, t] and t: the graph builds both from the same tree
static bool ggml_metal_fusion_check_ssm_conv_verify_tree(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_tensor * cc   = nodes[0];
    const ggml_tensor * gr   = nodes[1];
    const ggml_tensor * sr   = nodes[2];
    const ggml_tensor * conv = nodes[3];
    const ggml_tensor * un   = nodes[4];
    const ggml_tensor * st   = cc->src[0];
    const ggml_tensor * x    = cc->src[1];
    const ggml_tensor * w    = conv->src[1];
    const ggml_tensor * win  = conv->src[2];
    const ggml_tensor * cols = gr->src[0];
    const ggml_tensor * gi   = gr->src[1];
    const ggml_tensor * rw   = sr->src[0]; // ggml_set_rows: src[0] the rows, src[1] their indices, src[2] the destination
    const ggml_tensor * ids  = sr->src[1];

    const int64_t C   = st->ne[1];
    const int64_t n_t = x->ne[0];

    if (ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        st->ne[0] != 3 || st->ne[2] != 1 || st->ne[3] != 1 || st->nb[0] != sizeof(float) ||
        x->ne[1] != C || x->ne[2] != 1 || x->ne[3] != 1 || !ggml_is_contiguous(cc)) {
        return false;
    }

    if (conv->src[0] != cc || !win || win->type != GGML_TYPE_I32 || win->ne[0] != 3 || win->ne[1] != n_t || !ggml_is_contiguous(win) ||
        w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || !ggml_is_contiguous(w)) {
        return false;
    }

    if (un->src[0] != conv || un->src[1] || ggml_get_unary_op(un) != GGML_UNARY_OP_SILU ||
        un->type != GGML_TYPE_F32 || !ggml_is_contiguous(un)) {
        return false;
    }

    // the single columns of the concat, gathered as the windows [3, n_t, C, 1]
    if (cols->op != GGML_OP_RESHAPE || cols->view_src != cc || cols->ne[0] != 1 || cols->ne[1] != 3 + n_t || cols->ne[2] != C ||
        gi->type != GGML_TYPE_I32 || gi->ne[0] != 3*n_t || gi->ne[1] != C || gi->ne[2] != 1 ||
        rw->op != GGML_OP_RESHAPE || rw->view_src != gr || rw->ne[0] != 3 || rw->ne[1] != n_t || rw->ne[2] != C || rw->ne[3] != 1) {
        return false;
    }

    if (sr->type != GGML_TYPE_F32 || sr->ne[0] != 3 || sr->ne[2] != C || sr->ne[3] != 1 || sr->nb[0] != sizeof(float) ||
        ids->type != GGML_TYPE_I32 || ids->ne[0] != n_t || ids->ne[1] != 1 || ids->ne[2] != 1 || ids->nb[0] != sizeof(int32_t)) {
        return false;
    }

    // the concat, the gather and their reshapes are elided: they may have no consumers outside the group. the view of the
    // slot rows (a view of the cache, when it is a node here) stays out of the subgraph check, as for the chain verify
    const bool has_view = fusion->ops_all.size() == 8;
    const int  i0       = node_idxs[idx];
    if (node_idxs[idx + 4] != i0 + (has_view ? 7 : 6) || gf->nodes[i0 + 1] != cols || gf->nodes[i0 + 3] != rw) {
        return false;
    }
    const int raw_idxs[7] = { i0, i0 + 1, i0 + 2, i0 + 3, node_idxs[idx + 2], node_idxs[idx + 3], node_idxs[idx + 4] };
    static const ggml_op ops[7] = { GGML_OP_CONCAT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY };
    const int outputs[2] = { raw_idxs[4], raw_idxs[6] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 7, ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(st, sr) && !ggml_metal_fusion_conv_verify_in_place(st, sr)) {
            return false;
        }
        if (ggml_metal_fusion_overlap(un, st) || ggml_metal_fusion_overlap(un, x) || ggml_metal_fusion_overlap(un, sr) ||
            ggml_metal_fusion_overlap(un, ids) || ggml_metal_fusion_overlap(un, win) || ggml_metal_fusion_overlap(sr, x) ||
            ggml_metal_fusion_overlap(sr, w) || ggml_metal_fusion_overlap(sr, ids) || ggml_metal_fusion_overlap(sr, win)) {
            return false;
        }
    }

    return true;
}

// SCALE + UNARY(silu) + MUL_MAT + DSV4_HC_PRE (gated): the tail of a hyper-connection mixer (qwen4exp build_hc_mix) of up
// to GGML_METAL_HC_PRE_MM_MAX_TOKENS tokens: the scaled down rows (an output: the injection reads their last rows), silu
// of the first 256, the up projection to hc*n_embd gates and the gated mean of the streams, in one kernel
// (kernel_hc_pre_mm). M5 Ultra, Qwen4-35B-A3B Q8_0, llama-bench steps: 1 token 9.44 -> 9.18 ms, 4 tokens 14.11 -> 13.93,
// 8 tokens tie; at 16 and 32 tokens the scalar kernel loses 2% and 5% against the few-row MMA up projection.
// 4 streams take kernel_hc_pre_mm_mma (simdgroup MMA) or kernel_hc_pre_mm_sk (the M5's matrix units, from 9 tokens), to
// GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA tokens (see ggml-metal-fusion.h); where the encoder cannot take them
// (GGML_METAL_HC_PRE_MMA=0, no simdgroup matrices) it leaves the groups of more than GGML_METAL_HC_PRE_MM_MAX_TOKENS
// tokens unfused

// -1 until a device is initialized, then whether all the initialized devices support it
static std::atomic<int> g_hc_mix_big_supported{-1};

void ggml_metal_fusion_set_hc_mix_big_supported(bool supported) {
    int cur = g_hc_mix_big_supported.load();
    while (!g_hc_mix_big_supported.compare_exchange_weak(cur, cur == -1 ? (int) supported : (int) (cur == 1 && supported))) {}
}

// the prompt-size mixer (ggml_metal_op_hc_mix_big_encode, after GGML_METAL_FUSION_HC_POST_NORM) takes the whole mixer from
// GGML_METAL_HC_MIX_BIG_MINT tokens (65); GGML_METAL_HC_MIX_BIG=0 keeps HC_MIX to GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA
int64_t ggml_metal_fusion_hc_mix_big_min_tokens(void) {
    static const int64_t v = [] {
        const char * e = getenv("GGML_METAL_HC_MIX_BIG");
        if (e != nullptr && atoi(e) == 0) {
            return INT64_MAX;
        }
        const char * m = getenv("GGML_METAL_HC_MIX_BIG_MINT");
        return (int64_t) std::max<int64_t>(GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA + 1, m != nullptr ? atoi(m) : 65);
    }();
    return g_hc_mix_big_supported.load() == 1 ? v : INT64_MAX;
}

// big: the tail of the prompt-size mixer (GGML_METAL_FUSION_HC_MIX), any token count from ggml_metal_fusion_hc_mix_big_min_tokens
static bool ggml_metal_fusion_check_hc_pre_mm_nt(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode,
              bool                     big) {
    GGML_UNUSED(fusion);

    const ggml_tensor * sc  = nodes[0];
    const ggml_tensor * un  = nodes[1];
    const ggml_tensor * mm  = nodes[2];
    const ggml_tensor * pre = nodes[3];
    const ggml_tensor * r   = sc->src[0];
    const ggml_tensor * lo  = un->src[0];
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * x   = pre->src[0];
    const ggml_tensor * g   = pre->src[1];

    const int64_t nt     = r->ne[1];
    const int64_t n_embd = pre->ne[0];
    const int64_t hc     = x->ne[1];

    const int64_t max_nt = hc == 4 && n_embd % 8 == 0 ? (big ? INT64_MAX : GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA) : GGML_METAL_HC_PRE_MM_MAX_TOKENS;

    if (sc->type != GGML_TYPE_F32 || r->type != GGML_TYPE_F32 || r->nb[0] != sizeof(float) || r->ne[2] != 1 || r->ne[3] != 1 ||
        !ggml_are_same_shape(sc, r) || sc->nb[0] != sizeof(float) || nt < 1) {
        return false;
    }

    // the kernel's limit is a FULL check only: the graph optimizer packs the group at any token count, so a graph
    // reserved at the ubatch size orders its nodes as a decode graph does
    if (mode == GGML_METAL_FUSION_FULL && nt > max_nt) {
        return false;
    }

    if (ggml_get_unary_op(un) != GGML_UNARY_OP_SILU || un->type != GGML_TYPE_F32 || !ggml_is_contiguous(un) ||
        lo->op != GGML_OP_VIEW || lo->view_src != sc || lo->view_offs != 0 || lo->ne[0] != GGML_METAL_HC_PRE_MM_K || lo->ne[1] != nt ||
        lo->nb[1] != sc->nb[1] || r->ne[0] < GGML_METAL_HC_PRE_MM_K) {
        return false;
    }

    if (mm->src[1] != un || (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_Q8_0) || w->ne[0] != GGML_METAL_HC_PRE_MM_K ||
        w->ne[1] != hc*n_embd || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) || !ggml_is_contiguous(mm)) {
        return false;
    }

    if (ggml_get_op_params_i32(pre, 1) != 1 || x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) ||
        x->ne[0] != n_embd || x->ne[2] != nt || hc < 1 || hc > 8 || n_embd % GGML_METAL_HC_PRE_MM_E != 0 ||
        g->op != GGML_OP_RESHAPE || g->view_src != mm || g->ne[0] != n_embd || g->ne[1] != hc || g->ne[2] != nt ||
        pre->ne[1] != nt || pre->nb[0] != sizeof(float)) {
        return false;
    }

    // the silu input view and the gate reshape sit between the nodes; the SCALE output stays an output
    const int i0 = node_idxs[idx];
    if (node_idxs[idx + 3] != i0 + 5 || gf->nodes[i0 + 1] != lo || gf->nodes[i0 + 4] != g) {
        return false;
    }
    static const ggml_op ops[6] = { GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    const int raw_idxs[6] = { i0, i0 + 1, i0 + 2, i0 + 3, i0 + 4, i0 + 5 };
    const int outputs[2]  = { i0, i0 + 5 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 6, ops, outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (ggml_metal_fusion_overlap(sc, r) || ggml_metal_fusion_overlap(sc, x) || ggml_metal_fusion_overlap(sc, w) ||
            ggml_metal_fusion_overlap(pre, r) || ggml_metal_fusion_overlap(pre, x) || ggml_metal_fusion_overlap(pre, w) ||
            ggml_metal_fusion_overlap(pre, sc)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_check_hc_pre_mm(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    return ggml_metal_fusion_check_hc_pre_mm_nt(fusion, nodes, gf, node_idxs, idx, mode, false);
}

// MUL_MAT + SCALE + UNARY(silu) + MUL_MAT + DSV4_HC_PRE: the whole Qwen4 hyper-connection mixer after its norm. The
// down projection [hc*n_embd -> 256 + hc] runs few threadgroups (one per 8 output rows), so it splits K over the grid
// and the tail (kernel_hc_pre_mm_mma) adds the partial sums up as it reads them. The down projection must feed only the
// SCALE; the encoder falls back to the mat-mul alone when it does not split (ggml_metal_op_mul_mat_mma_nsplit). After the
// combine + norm (GGML_METAL_FUSION_HC_POST_NORM) the skinny mixer path takes the group (ggml_metal_op_sk_mix_check)
static bool ggml_metal_fusion_check_hc_mix(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_tensor * down = nodes[0];
    const ggml_tensor * sc   = nodes[1];
    const ggml_tensor * pre  = nodes[4];
    const ggml_tensor * x    = pre->src[0];

    const ggml_tensor * w  = down->src[0];
    const ggml_tensor * xd = down->src[1];

    if (sc->src[0] != down || down->type != GGML_TYPE_F32 || !ggml_is_contiguous(down) ||
        (w->type != GGML_TYPE_BF16 && w->type != GGML_TYPE_Q8_0) || w->ne[2] != 1 || w->ne[3] != 1 ||
        xd->type != GGML_TYPE_F32 || xd->ne[2] != 1 || xd->ne[3] != 1 ||
        x->ne[1] != 4 || pre->ne[0] % 8 != 0 || node_idxs[idx + 1] != node_idxs[idx] + 1) {
        return false;
    }

    const bool big = xd->ne[1] > GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA;
    if (big && xd->ne[1] < ggml_metal_fusion_hc_mix_big_min_tokens()) {
        return false;
    }

    if (!ggml_metal_fusion_check_hc_pre_mm_nt(fusion, nodes + 1, gf, node_idxs, idx + 1, mode, big)) {
        return false;
    }

    // the down projection is read only by the SCALE
    const int i0 = node_idxs[idx];
    static const ggml_op ops[7] = {
        GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    const int raw_idxs[7] = { i0, i0 + 1, i0 + 2, i0 + 3, i0 + 4, i0 + 5, i0 + 6 };
    const int outputs[2]  = { i0 + 1, i0 + 6 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 7, ops, outputs, 2)) {
        return false;
    }

    return mode != GGML_METAL_FUSION_FULL || (!ggml_metal_fusion_overlap(down, xd) && !ggml_metal_fusion_overlap(down, w));
}

// GLU(swiglu) + MUL_MAT: a mat-mul of silu(gate)*up of one [gate | up] tensor (qwen4exp's shared expert: its merged
// gate/up projection, then the down projection). The few-row MMA kernel reads the [gate | up] rows and makes the
// product in its loads; the GLU must have no other reader. The encoder falls back to the GLU alone when the mat-mul
// does not run on the per-block q8_0 kernel (ggml_metal_op_mul_mat_mma_glu_ok)
static bool ggml_metal_fusion_check_glu_mul_mat(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_tensor * glu = nodes[0];
    const ggml_tensor * mm  = nodes[1];
    const ggml_tensor * x   = glu->src[0];

    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU || glu->src[1] != nullptr || ggml_get_op_params_i32(glu, 1) != 0 ||
        x->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[0] != 2*glu->ne[0] ||
        x->ne[2] != 1 || x->ne[3] != 1 || x->nb[1] % 16 != 0 || !ggml_is_contiguous(glu)) {
        return false;
    }

    if (mm->src[1] != glu || mm->src[0]->type != GGML_TYPE_Q8_0 || mm->type != GGML_TYPE_F32 || mm->src[0]->ne[0] != glu->ne[0]) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    // the row count picks the kernel, so the graph optimizer packs the pattern at any ubatch size and only the fusion
    // itself needs the few-row mat-mul
    return mode != GGML_METAL_FUSION_FULL || (ggml_metal_op_mul_mat_use_mma(mm) && !ggml_metal_fusion_overlap(mm, x));
}

// CONCAT + CPY + SSM_CONV + ADD + SCALE: the decode conv step of the Inkling short convs, scale*(x + conv(window)) with x
// the new column; the ADD operand must be the tensor x is read from, so the kernel loads x once
static bool ggml_metal_fusion_same_root_data(const ggml_tensor * a, const ggml_tensor * b) {
    const ggml_tensor * ra = a->view_src ? a->view_src : a;
    const ggml_tensor * rb = b->view_src ? b->view_src : b;

    return ra == rb && (a->view_src ? a->view_offs : 0) == (b->view_src ? b->view_offs : 0);
}

// true if each element of the conv state [3, C, n_seqs] sits at the byte the cpy writes it to in the cache rows
static bool ggml_metal_fusion_conv_state_in_place(const ggml_tensor * st, const ggml_tensor * dst) {
    return st->data == dst->data && st->nb[0] == sizeof(float) && st->nb[1] == 3*sizeof(float) &&
        st->nb[2] == dst->nb[1] && dst->nb[0] == sizeof(float);
}

static bool ggml_metal_fusion_resid_operand_ok(
        const ggml_tensor * add,
        const ggml_tensor * conv_out,
        const ggml_tensor * x,
        int64_t             C,
        int64_t             n_seqs) {
    const ggml_tensor * a = add->src[0] == conv_out ? add->src[1] : add->src[0];

    return a && add->src[0] != add->src[1] && (add->src[0] == conv_out || add->src[1] == conv_out) &&
        a->type == GGML_TYPE_F32 && a->ne[0] == C && a->ne[1] == n_seqs && a->ne[2] == 1 && a->ne[3] == 1 &&
        a->nb[0] == x->nb[1] && a->nb[1] == x->nb[2] && ggml_metal_fusion_same_root_data(a, x);
}

static bool ggml_metal_fusion_resid_shapes_ok(
        const ggml_tensor * cc,
        const ggml_tensor * conv,
        const ggml_tensor * scale,
        ggml_metal_fusion_mode mode) {
    const ggml_tensor * st = cc->src[0];
    const ggml_tensor * x  = cc->src[1];
    const ggml_tensor * w  = conv->src[1];

    const int64_t C      = st->ne[1];
    const int64_t n_seqs = st->ne[2];

    if (ggml_get_op_params_i32(cc, 0) != 0 || cc->type != GGML_TYPE_F32 || st->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        st->ne[0] != 3 || st->ne[3] != 1 || st->nb[0] != sizeof(float) ||
        x->ne[1] != C || x->ne[2] != n_seqs || x->ne[3] != 1) {
        return false;
    }

    // a single new column: the decode step
    if (mode == GGML_METAL_FUSION_FULL && x->ne[0] != 1) {
        return false;
    }

    // tree windows (ggml_ssm_conv_tree) only fuse as GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE
    if (conv->src[0] != cc || conv->src[2] || w->type != GGML_TYPE_F32 || w->ne[0] != 4 || w->ne[1] != C || !ggml_is_contiguous(w)) {
        return false;
    }

    return scale->type == GGML_TYPE_F32 && scale->ne[0] == C && scale->ne[1] == n_seqs && ggml_is_contiguous(scale);
}

static bool ggml_metal_fusion_resid_cpy_ok(const ggml_tensor * cc, const ggml_tensor * cpy) {
    const ggml_tensor * tail = cpy->src[0];
    const ggml_tensor * dst  = cpy->src[1];

    const int64_t C      = cc->src[0]->ne[1];
    const int64_t n_seqs = cc->src[0]->ne[2];

    // the cpy stores the last 3 columns, the new state, into contiguous cache rows
    return tail->op == GGML_OP_VIEW && tail->view_src == cc && tail->view_offs == (size_t) (cc->ne[0] - 3)*sizeof(float) &&
        tail->ne[0] == 3 && tail->ne[1] == C && tail->ne[2] == n_seqs && tail->ne[3] == 1 &&
        tail->nb[1] == cc->nb[1] && tail->nb[2] == cc->nb[2] &&
        dst->type == GGML_TYPE_F32 && dst->ne[0] == 3*C && ggml_nrows(dst) == n_seqs && dst->nb[0] == sizeof(float);
}

// the raw index in (lo, hi) of the first node with the given op reading src, or -1
static int ggml_metal_fusion_find_raw(const ggml_cgraph * gf, int lo, int hi, ggml_op op, const ggml_tensor * src) {
    for (int i = lo + 1; i < hi; ++i) {
        if (gf->nodes[i]->op == op && gf->nodes[i]->src[0] == src) {
            return i;
        }
    }
    return -1;
}

static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t);

// the operand of add2 that is not the scale output, when it is an f32 [C, n_seqs] row block the kernel can read
static const ggml_tensor * ggml_metal_fusion_resid_second(const ggml_tensor * add2, const ggml_tensor * scale) {
    if (add2->op != GGML_OP_ADD || add2->type != GGML_TYPE_F32 || add2->src[0] == add2->src[1] ||
        (add2->src[0] != scale && add2->src[1] != scale)) {
        return nullptr;
    }

    const ggml_tensor * r = add2->src[0] == scale ? add2->src[1] : add2->src[0];

    const bool ok = r->type == GGML_TYPE_F32 && ggml_are_same_shape(r, scale) && r->nb[0] == sizeof(float) &&
        ggml_is_contiguous(r) && !ggml_metal_tensor_is_weight(r);

    return ok ? r : nullptr;
}

static bool ggml_metal_fusion_resid_memory_ok(
        const ggml_tensor * cc,
        const ggml_tensor * cpy,
        const ggml_tensor * conv,
        const ggml_tensor * out,
        const ggml_tensor * res) {
    const ggml_tensor * st = cc->src[0];
    const ggml_tensor * x  = cc->src[1];
    const ggml_tensor * ds = cpy->src[1];
    const ggml_tensor * w  = conv->src[1];

    // the state is read in place or from elsewhere; a partial overlap would let a thread overwrite another's state
    if (ggml_metal_fusion_overlap(st, ds) && !ggml_metal_fusion_conv_state_in_place(st, ds)) {
        return false;
    }

    // the output may overwrite the input column or the residual it was computed from, element by element
    for (const ggml_tensor * in : { x, res }) {
        if (in && ggml_metal_fusion_overlap(out, in) && !(out->data == in->data && ggml_metal_fusion_same_linear_layout(out, in))) {
            return false;
        }
    }

    return !ggml_metal_fusion_overlap(out, st) && !ggml_metal_fusion_overlap(out, ds) && !ggml_metal_fusion_overlap(out, w) &&
        !ggml_metal_fusion_overlap(ds, x) && !ggml_metal_fusion_overlap(ds, w) &&
        !(res && (ggml_metal_fusion_overlap(ds, res) || ggml_metal_fusion_overlap(res, st)));
}

static bool ggml_metal_fusion_check_ssm_conv_state_resid(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * cc    = nodes[0];
    const ggml_tensor * cpy   = nodes[1];
    const ggml_tensor * conv  = nodes[2];
    const ggml_tensor * add   = nodes[3];
    const ggml_tensor * scale = nodes[4];

    // the optional trailing ADD of a second residual; the group ends in it
    const bool          has_add2 = fusion->ops.size() == 6;
    const ggml_tensor * add2     = has_add2 ? nodes[5] : nullptr;
    const ggml_tensor * out      = has_add2 ? add2 : scale;

    if (add->op != GGML_OP_ADD || scale->op != GGML_OP_SCALE || scale->src[0] != add || scale->src[1] || add->type != GGML_TYPE_F32) {
        return false;
    }

    if (conv->src[2] || !ggml_metal_fusion_resid_shapes_ok(cc, conv, out, mode) || !ggml_metal_fusion_resid_cpy_ok(cc, cpy)) {
        return false;
    }

    const ggml_tensor * res = has_add2 ? ggml_metal_fusion_resid_second(add2, scale) : nullptr;
    if (has_add2 && res == nullptr) {
        return false;
    }

    // the conv output reaches the add through a reshape of the same element order
    const int idx_cc    = node_idxs[idx];
    const int idx_cpy   = node_idxs[idx + 1];
    const int idx_conv  = node_idxs[idx + 2];
    const int idx_add   = node_idxs[idx + 3];
    const int idx_tail  = ggml_metal_fusion_find_raw(gf, idx_cc, idx_cpy, GGML_OP_VIEW, cc);
    const int idx_rs    = ggml_metal_fusion_find_raw(gf, idx_conv, idx_add, GGML_OP_RESHAPE, conv);
    if (idx_tail < 0 || idx_rs < 0 || gf->nodes[idx_tail] != cpy->src[0]) {
        return false;
    }

    const ggml_tensor * x = cc->src[1];
    if (!ggml_metal_fusion_resid_operand_ok(add, gf->nodes[idx_rs], x, cc->src[0]->ne[1], cc->src[0]->ne[2]) ||
        !ggml_is_contiguous(gf->nodes[idx_rs]) || ggml_nelements(gf->nodes[idx_rs]) != ggml_nelements(conv)) {
        return false;
    }

    // the concat and the views are elided: they may have no consumers outside the group
    const int n_raw = has_add2 ? 8 : 7;
    const int raw_idxs[8] = { idx_cc, idx_tail, idx_cpy, idx_conv, idx_rs, idx_add, node_idxs[idx + 4], has_add2 ? node_idxs[idx + 5] : -1 };
    static const ggml_op ops[8] = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD };
    const int outputs[2] = { idx_cpy, raw_idxs[n_raw - 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, n_raw, ops, outputs, 2)) {
        return false;
    }

    return mode != GGML_METAL_FUSION_FULL || ggml_metal_fusion_resid_memory_ok(cc, cpy, conv, out, res);
}

// SSM_CONV_STATE + (VIEW + RMS_NORM + SCALE) x 2: the L2 norms of the q and k heads at the start of the conv output, as
// the gated delta net layers build them (rms_norm with eps/n, then scale 1/sqrt(n)). the kernel normalizes each head of
// up to 128 channels in one simdgroup and writes the normed heads to the SCALE outputs; the RMS_NORMs are elided
static bool ggml_metal_fusion_check_ssm_conv_state_norm(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    if (!ggml_metal_fusion_ssm_conv_state_ok(nodes, gf, node_idxs, idx, mode)) {
        return false;
    }

    const ggml_tensor * un = nodes[3];
    const ggml_tensor * nq = nodes[4];
    const ggml_tensor * sq = nodes[5];
    const ggml_tensor * nk = nodes[6];
    const ggml_tensor * sk = nodes[7];
    const ggml_tensor * vq = nq->src[0];
    const ggml_tensor * vk = nk->src[0];

    const int64_t C      = un->ne[0];
    const int64_t n_seqs = un->ne[2];
    const int64_t hd     = vq->ne[0];

    if (sq->src[0] != nq || sk->src[0] != nk || sq->src[1] || sk->src[1] ||
        sq->type != GGML_TYPE_F32 || sk->type != GGML_TYPE_F32 || nq->type != GGML_TYPE_F32 || nk->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(sq) || !ggml_is_contiguous(sk)) {
        return false;
    }

    if (hd % 4 != 0 || hd > 128 || C % hd != 0 || vk->ne[0] != hd) {
        return false;
    }

    if (ggml_get_op_params_f32(nq, 0) != ggml_get_op_params_f32(nk, 0) ||
        ggml_get_op_params_f32(sq, 0) != ggml_get_op_params_f32(sk, 0) ||
        ggml_get_op_params_f32(sq, 1) != ggml_get_op_params_f32(sk, 1)) {
        return false;
    }

    // whole heads of one token, the q heads first and the k heads right after them
    for (const ggml_tensor * v : { vq, vk }) {
        if (v->op != GGML_OP_VIEW || v->view_src != un || v->ne[0] != hd || v->ne[2] != 1 || v->ne[3] != n_seqs ||
            v->nb[0] != sizeof(float) || v->nb[1] != (size_t) hd*sizeof(float) || (n_seqs > 1 && v->nb[3] != un->nb[2])) {
            return false;
        }
    }
    if (!ggml_are_same_shape(nq, vq) || !ggml_are_same_shape(nk, vk) || !ggml_are_same_shape(sq, vq) || !ggml_are_same_shape(sk, vk) ||
        vq->view_offs != 0 || vk->view_offs != (size_t) (vq->ne[1]*hd)*sizeof(float) || (vq->ne[1] + vk->ne[1])*hd > C) {
        return false;
    }

    // the views and the norms are elided: only the SCALEs (and the conv output) may have consumers outside the group
    int raw_idxs[7] = { node_idxs[idx + 3], -1, node_idxs[idx + 4], node_idxs[idx + 5], -1, node_idxs[idx + 6], node_idxs[idx + 7] };
    for (int i = raw_idxs[0] + 1; i < raw_idxs[2]; ++i) {
        if (gf->nodes[i] == vq) {
            raw_idxs[1] = i;
        }
    }
    for (int i = raw_idxs[3] + 1; i < raw_idxs[5]; ++i) {
        if (gf->nodes[i] == vk) {
            raw_idxs[4] = i;
        }
    }
    if (raw_idxs[1] < 0 || raw_idxs[4] < 0) {
        return false;
    }

    static const ggml_op ops[7] = { GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE };
    const int outputs[3] = { raw_idxs[0], raw_idxs[3], raw_idxs[6] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 7, ops, outputs, 3)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // float4 stores of the conv output and the normed heads
        if (!ggml_metal_fusion_float4_rows(un) || !ggml_metal_fusion_float4_rows(sq) || !ggml_metal_fusion_float4_rows(sk)) {
            return false;
        }

        const ggml_tensor * srcs[5] = { nodes[0]->src[0], nodes[0]->src[1], nodes[2]->src[1], nodes[1]->src[1], un };
        for (const ggml_tensor * t : srcs) {
            if (ggml_metal_fusion_overlap(sq, t) || ggml_metal_fusion_overlap(sk, t)) {
                return false;
            }
        }
        if (ggml_metal_fusion_overlap(sq, sk)) {
            return false;
        }
    }

    return true;
}

// ADD x N: each ADD reads the previous ADD as src0, and all addends must share layout
// (and, in FULL mode, live in the same Metal buffer)
static bool ggml_metal_fusion_check_add_chain(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_ASSERT(fusion->ops.size() >= 2);

    for (int j = 1; j < (int) fusion->ops.size(); j++) {
        if (nodes[j]->src[0] != nodes[j - 1]) {
            return false;
        }

        if (!ggml_are_same_layout(nodes[j]->src[1], nodes[j - 1]->src[1])) {
            return false;
        }

        if (mode == GGML_METAL_FUSION_FULL) {
            if (!ggml_metal_fusion_same_buffer(nodes[j]->src[1], nodes[0]->src[1])) {
                return false;
            }
        }
    }

    return true;
}

// GATED_DELTA_NET + CPY: the trailing cpy scatters the gdn state snapshots into the recurrent
// cache, so the gdn kernel writes them straight to the cache and the cpy is elided.
// mirrors ggml_metal_op_can_fuse_gdn_cache (PR #25788). the gdn output has other consumers (the
// attn scores view), so unlike the other patterns this is not an elision chain: the structural
// checks live entirely in this callback (unsafe = true).
static bool ggml_metal_fusion_check_gdn_cache(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    // the kernel skips the snapshot tail, so the gdn output must not be a graph output
    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs   = gdn->src[2]->ne[3];
    const int64_t K        = ggml_get_op_params_i32(gdn, 0);
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs);

    const int64_t D         = S_v * S_v * H;
    const int64_t n_written = std::min<int64_t>(n_tokens, K);

    const ggml_tensor * src = cpy->src[0]; // gdn snapshot tail view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    // src must be this gdn's snapshot tail (contiguous, at the tail offset)
    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, n_written, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the cache must be allocated so the kernel can write straight to its buffer
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// ADD + UNARY(softplus) + MUL + UNARY(sigmoid) + GATED_DELTA_NET + CPY: the gates of a gated delta net layer,
// g = softplus(alpha + dt)*a and beta = sigmoid(beta), feed only the gdn, which activates them itself from the raw
// alpha and beta (one value per head), as in GDN_CACHE (unsafe = true). the raw gates may be views with strided tokens
// and sequences (the beta and alpha rows of one matmul); the heads of a token are adjacent
static bool ggml_metal_fusion_check_gdn_gates(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    const ggml_tensor * add = nodes[0];
    const ggml_tensor * sp  = nodes[1];
    const ggml_tensor * mul = nodes[2];
    const ggml_tensor * sig = nodes[3];
    const ggml_tensor * gdn = nodes[4];

    if (!ggml_metal_fusion_check_gdn_cache(fusion, nodes + 4, gf, node_idxs, idx + 4, mode)) {
        return false;
    }

    // any number of state snapshots (a speculative verify keeps one per token): the kernel writes them as without the
    // raw gates
    if (gdn->op != GGML_OP_GATED_DELTA_NET) {
        return false;
    }

    const ggml_tensor * g = gdn->src[3];
    const ggml_tensor * b = gdn->src[4];

    const ggml_tensor * alpha = add->src[0];
    const ggml_tensor * dt    = add->src[1];
    const ggml_tensor * a     = mul->src[1];
    const ggml_tensor * beta  = sig->src[0];

    const int64_t H   = gdn->src[2]->ne[1];
    const int64_t n_g = H*gdn->src[2]->ne[2]*gdn->src[2]->ne[3];

    if (sp->src[0] != add || ggml_get_unary_op(sp) != GGML_UNARY_OP_SOFTPLUS || mul->src[0] != sp ||
        ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || b != sig || g->op != GGML_OP_RESHAPE || g->src[0] != mul) {
        return false;
    }

    if (g->ne[0] != 1 || ggml_nelements(mul) != n_g || ggml_nelements(sig) != n_g) {
        return false;
    }

    for (const ggml_tensor * t : { dt, a, (const ggml_tensor *) add, (const ggml_tensor *) mul, (const ggml_tensor *) sig }) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) {
            return false;
        }
    }

    // raw alpha [H, T, S] and beta [1, H, T, S] or [H, T, S]: adjacent heads, any token and sequence strides
    // (the kernel takes them in floats)
    const int db = beta->ne[0] == 1 ? 1 : 0;
    if (alpha->type != GGML_TYPE_F32 || beta->type != GGML_TYPE_F32 || alpha->ne[3] != 1 || (db == 0 && beta->ne[3] != 1) ||
        alpha->nb[0] != sizeof(float) || beta->nb[db] != sizeof(float) || beta->ne[db] != H ||
        alpha->nb[1] % sizeof(float) != 0 || alpha->nb[2] % sizeof(float) != 0 ||
        beta->nb[db + 1] % sizeof(float) != 0 || beta->nb[db + 2] % sizeof(float) != 0 ||
        alpha->ne[1] != gdn->src[2]->ne[2] || alpha->ne[2] != gdn->src[2]->ne[3] ||
        beta->ne[db + 1] != gdn->src[2]->ne[2] || beta->ne[db + 2] != gdn->src[2]->ne[3]) {
        return false;
    }

    // per-head dt and a, broadcast over the tokens and sequences
    if (alpha->ne[0] != H || ggml_nelements(alpha) != n_g || ggml_nelements(beta) != n_g ||
        dt->ne[0] != H || ggml_nelements(dt) != H || a->ne[0] != H || ggml_nelements(a) != H ||
        !ggml_are_same_shape(add, alpha) || !ggml_are_same_shape(mul, add)) {
        return false;
    }

    // the gate chain and the sigmoid are elided: their only consumer is the gdn
    int raw_idxs[6] = { node_idxs[idx], node_idxs[idx + 1], node_idxs[idx + 2], -1, node_idxs[idx + 3], node_idxs[idx + 4] };
    for (int i = raw_idxs[2] + 1; i < raw_idxs[5]; ++i) {
        if (gf->nodes[i] == g) {
            raw_idxs[3] = i;
        }
    }
    if (raw_idxs[3] < 0) {
        return false;
    }

    static const ggml_op ops[6] = { GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_GATED_DELTA_NET };
    const int outputs[1] = { raw_idxs[5] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 6, ops, outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        // the sequential kernel: decode and verify batches. the raw gates would also keep a prompt off the chunked
        // kernel, which has none
        if (gdn->src[2]->ne[2] >= GGML_METAL_GDN_C8_MIN_TOKENS) {
            return false;
        }

        const ggml_tensor * cache = nodes[5]->src[1];
        for (const ggml_tensor * t : { alpha, dt, a, beta }) {
            if (ggml_metal_fusion_overlap(gdn, t) || ggml_metal_fusion_overlap(cache, t)) {
                return false;
            }
        }
    }

    return true;
}

// GATED_DELTA_NET_DEFERRED + CPY: the trailing cpy stores the new base state into the recurrent
// cache, so the kernel writes it there directly. as with GDN_CACHE the gdn output has other
// consumers (the attn view), so the structural checks live entirely in this callback.
static bool ggml_metal_fusion_check_gdn_deferred_cache(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * gdn = nodes[0];
    const ggml_tensor * cpy = nodes[1];

    if (gdn->type != GGML_TYPE_F32 || (gdn->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    if (cpy->op != GGML_OP_CPY || (cpy->flags & GGML_TENSOR_FLAG_OUTPUT)) {
        return false;
    }

    // the seqs are the state's: a ragged gdn has one sequence axis of inputs (ggml_gated_delta_net_deferred_ragged)
    const int64_t S_v      = gdn->src[2]->ne[0];
    const int64_t H        = gdn->src[2]->ne[1];
    const int64_t n_tokens = gdn->src[2]->ne[2];
    const int64_t n_seqs_x = gdn->src[2]->ne[3];
    const int64_t n_seqs   = gdn->src[5]->ne[3];
    const size_t  tail_off = ggml_row_size(GGML_TYPE_F32, S_v * H * n_tokens * n_seqs_x);

    const int64_t D = S_v * S_v * H;

    const ggml_tensor * src = cpy->src[0]; // base view
    const ggml_tensor * dst = cpy->src[1]; // cache view

    if (src->op != GGML_OP_VIEW || src->view_src != gdn ||
        src->view_offs != tail_off || !ggml_is_contiguous(src)) {
        return false;
    }

    const int64_t expected_ne[GGML_MAX_DIMS] = { D, n_seqs, 1, 1 };
    if (dst->type != GGML_TYPE_F32 ||
        !std::equal(expected_ne, expected_ne + GGML_MAX_DIMS, dst->ne) ||
        dst->nb[0] != ggml_type_size(GGML_TYPE_F32) ||
        dst->nb[1] != ggml_row_size(GGML_TYPE_F32, D)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (dst->data == nullptr) {
            return false;
        }
    }

    return true;
}

// MUL + SIN + SQR + MUL + ADD (snake activation)
static bool ggml_metal_fusion_check_snake(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const ggml_tensor * mul0     = nodes[0];
    const ggml_tensor * sin_node = nodes[1];
    const ggml_tensor * sqr      = nodes[2];
    const ggml_tensor * mul1     = nodes[3];
    const ggml_tensor * add      = nodes[4];

    // x carries the full activation shape, a is the broadcast operand
    const ggml_tensor * x = ggml_are_same_shape(mul0, mul0->src[0]) ? mul0->src[0] : mul0->src[1];
    const ggml_tensor * a = (x == mul0->src[0]) ? mul0->src[1] : mul0->src[0];

    // mul1 reads sqr and inv_b in either operand order
    const ggml_tensor * inv_b = (mul1->src[0] == sqr) ? mul1->src[1] : mul1->src[0];

    // closure check: the trailing add reads the same x as the leading mul
    const ggml_tensor * x_in_add = (add->src[0] == mul1) ? add->src[1] : add->src[0];

    // x is in the supported whitelist and every chain intermediate shares x's type.
    // a and inv_b bind as device const float * in the kernel, so they stay F32.
    const bool types_ok =
        (x->type == GGML_TYPE_F32 || x->type == GGML_TYPE_F16 || x->type == GGML_TYPE_BF16) &&
        (a->type    == GGML_TYPE_F32) && (inv_b->type    == GGML_TYPE_F32) &&
        (mul0->type == x->type)       && (sin_node->type == x->type) &&
        (sqr->type  == x->type)       && (mul1->type     == x->type) &&
        (add->type  == x->type);

    // a / inv_b collapse to [1, C, 1, 1], x and add stay 2D
    const bool shape_ok = ggml_are_same_shape(a, inv_b) && a->ne[0] == 1 && a->ne[1] == x->ne[1];
    const bool dim_ok =
        (x->ne[2]     == 1) && (x->ne[3]     == 1) &&
        (add->ne[2]   == 1) && (add->ne[3]   == 1) &&
        (a->ne[2]     == 1) && (a->ne[3]     == 1) &&
        (inv_b->ne[2] == 1) && (inv_b->ne[3] == 1);

    // kernel reads x[idx] and a[c] / inv_b[c] linearly, so every operand is contiguous
    const bool contig_ok =
        ggml_is_contiguous(x) && ggml_is_contiguous(add) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(inv_b);

    return types_ok && shape_ok && dim_ok && contig_ok && x_in_add == x;
}

// the signed FWHT MUL -> RESHAPE -> MUL_MAT(hadamard), without the consumer checks: the sign vector folds into the
// FWHT kernel, which reads x and writes mm in one pass
static bool ggml_metal_fusion_fwht_signed_ok(
        const ggml_tensor          * mul,
        const ggml_tensor          * reshape,
        const ggml_tensor          * mm,
              ggml_metal_fusion_mode mode) {
    // the fusion table has no device handle, so the threadgroup-memory bound of the wide FWHT
    // kernels is not checked here; the encoder (ggml_metal_op_fwht_signed_elidable) re-checks
    // against the device and falls back to the unfused MUL + MUL_MAT when it does not fit
    if (reshape->src[0] != mul || mm->src[1] != reshape ||
        !ggml_metal_op_mul_mat_use_fwht(mm, SIZE_MAX)) {
        return false;
    }

    const auto [x, signs] = ggml_metal_fwht_signed_operands(mul);
    const int64_t n = mm->src[0]->ne[0];

    const bool ok =
        signs->type == GGML_TYPE_F32 &&
        signs->ne[1] == 1 && signs->ne[2] == 1 && signs->ne[3] == 1 &&
        x->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && mm->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(signs) && ggml_is_contiguous(mm) &&
        signs->ne[0] == x->ne[0] && signs->ne[0] % n == 0;

    if (!ok) {
        return false;
    }

    // each thread writes only the elements it read, so an exact alias is safe
    return mode != GGML_METAL_FUSION_FULL || !ggml_metal_fusion_partial_overlap(x, mm);
}

// MUL + MUL_MAT(hadamard): the sign vector folds into the FWHT kernel, so the MUL is elided.
// the MUL_MAT reads the MUL through a RESHAPE, which is not a chain link, so the checks live
// here (unsafe = true): the raw pattern MUL -> RESHAPE -> MUL_MAT must be consecutive and the
// MUL/RESHAPE must have no other consumers.
static bool ggml_metal_fusion_check_fwht_signed(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    int raw_idxs[GGML_METAL_FUSION_MAX];
    const int raw_count = ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs);
    if (raw_count == 0) {
        return false;
    }

    if (!ggml_metal_fusion_fwht_signed_ok(nodes[0], gf->nodes[raw_idxs[1]], nodes[1], mode)) {
        return false;
    }

    const int outputs[1] = { raw_idxs[raw_count - 1] };
    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, fusion->ops_all.data(), outputs, 1);
}

// RMS_NORM + MUL + UNARY(SILU or SIGMOID) + MUL: the gated norm act(z)*(norm(x)*w) (Qwen3.5: silu, qwen4exp: sigmoid);
// the UNARY reads the gate, not the chain, so the checks live here (unsafe = true) and the norm, the weighted norm and
// the activation must have no other consumers
static bool ggml_metal_fusion_check_rms_norm_gate(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_tensor * norm  = nodes[0];
    const ggml_tensor * mul   = nodes[1];
    const ggml_tensor * act   = nodes[2];
    const ggml_tensor * gated = nodes[3];

    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[1];
    const ggml_tensor * z = act->src[0];

    const bool ok =
        mul->src[0] == norm && (ggml_get_unary_op(act) == GGML_UNARY_OP_SILU || ggml_get_unary_op(act) == GGML_UNARY_OP_SIGMOID) &&
        gated->src[0] == mul && gated->src[1] == act &&
        x->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 && z->type == GGML_TYPE_F32 &&
        norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && act->type == GGML_TYPE_F32 && gated->type == GGML_TYPE_F32 &&
        w->ne[0] == x->ne[0] && ggml_is_contiguous_rows(w) && ggml_is_contiguous_rows(z) &&
        ggml_are_same_shape(mul, norm) && ggml_are_same_shape(act, norm) && ggml_are_same_shape(gated, norm);

    if (!ok) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    if (ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs) == 0) {
        return false;
    }

    // a RESHAPE or VIEW of the gate is a view of an outside tensor, so only the non-empty nodes are checked for consumers
    const int outputs[1] = { node_idxs[idx + 3] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 4, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    if (mode != GGML_METAL_FUSION_FULL) {
        return true;
    }

    // the kernel reads the gate as float4 rows when the rows are a multiple of 4 wide
    return !ggml_metal_fusion_partial_overlap(x, gated) && !ggml_metal_fusion_partial_overlap(z, gated) &&
        (x->ne[0] % 4 != 0 || ggml_metal_fusion_float4_rows(z));
}

// the RMS_NORM_FWHT outputs: the MUL_MAT, and the weighted norm when it has other consumers. returns the output
// count (1 or 2), or 0 if an intermediate other than the weighted norm has other consumers
static int ggml_metal_fusion_rms_norm_fwht_outputs(const ggml_cgraph * gf, const int * raw_idxs, const ggml_op * ops) {
    const int outs[2] = { raw_idxs[4], raw_idxs[1] };

    if (ggml_can_fuse_subgraph_ext(gf, raw_idxs, 5, ops, outs, 1)) {
        return 1;
    }

    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, 5, ops, outs, 2) ? 2 : 0;
}

// RMS_NORM + MUL + signed FWHT: each FWHT block recomputes the sum of its whole input row, so the norm input must
// not overlap the outputs. the norm and the sign MUL must have no other consumers; the weighted norm may, and the
// kernel then writes it too (unsafe = true)
static bool ggml_metal_fusion_check_rms_norm_fwht(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_tensor * norm  = nodes[0];
    const ggml_tensor * mul   = nodes[1];
    const ggml_tensor * mul_s = nodes[2];
    const ggml_tensor * mm    = nodes[3];

    int raw_idxs[GGML_METAL_FUSION_MAX];
    const int raw_count = ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs);
    if (raw_count == 0) {
        return false;
    }

    if (mul->src[0] != norm || mul_s->src[0] != mul ||
        !ggml_metal_fusion_fwht_signed_ok(mul_s, gf->nodes[raw_idxs[3]], mm, mode)) {
        return false;
    }

    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[1];
    const int64_t n = mm->src[0]->ne[0];

    const bool ok =
        x->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 && mul->type == GGML_TYPE_F32 && w->type == GGML_TYPE_F32 &&
        ggml_is_contiguous(x) && ggml_is_contiguous(mul) && ggml_is_contiguous(w) &&
        ggml_are_same_shape(mul, norm) && ggml_are_same_shape(mul, mul_s) &&
        w->ne[0] == x->ne[0] && ggml_nrows(w) == 1 && n >= GGML_METAL_FWHT_TG_MIN_N;

    if (!ok) {
        return false;
    }

    const int n_outs = ggml_metal_fusion_rms_norm_fwht_outputs(gf, raw_idxs, fusion->ops_all.data());
    if (n_outs == 0) {
        return false;
    }

    if (mode != GGML_METAL_FUSION_FULL) {
        return true;
    }

    // the kernel writes the weighted norm and mm separately, and reads the norm input as float4 rows
    return (n_outs == 1 || mul->data != mm->data) &&
        !ggml_metal_fusion_overlap(x, mm) && !ggml_metal_fusion_overlap(x, mul) && ggml_metal_fusion_float4_rows(x);
}

bool ggml_metal_fusion_rms_norm_fwht_write_norm(const struct ggml_cgraph * gf, const int * node_idxs, int idx) {
    static const ggml_op ops[5] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };

    int raw_idxs[5];
    for (int i = 0; i < 5; ++i) {
        raw_idxs[i] = node_idxs[idx] + i;
    }

    return ggml_metal_fusion_rms_norm_fwht_outputs(gf, raw_idxs, ops) == 2;
}

// CONT + signed FWHT: the FWHT loads each element of the CONT output from the CONT source view, so the source may not
// overlap the output; the MUL reads the CONT directly or through a RESHAPE, and the MUL_MAT reads the MUL through a
// RESHAPE, so the checks live here (unsafe = true) and no intermediate may have other consumers
static bool ggml_metal_fusion_check_cont_fwht(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_tensor * cont = nodes[0];
    const ggml_tensor * mul  = nodes[1];
    const ggml_tensor * mm   = nodes[2];

    int raw_idxs[GGML_METAL_FUSION_MAX];
    const int raw_count = ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs);
    if (raw_count == 0) {
        return false;
    }

    // the CONT output is never read, so only the structure of the signed FWHT matters
    if (!ggml_metal_fusion_fwht_signed_ok(mul, gf->nodes[raw_idxs[raw_count - 2]], mm, GGML_METAL_FUSION_STRUCTURAL)) {
        return false;
    }

    const ggml_tensor * x   = ggml_metal_fwht_signed_operands(mul).x;
    const ggml_tensor * x_r = raw_count == 5 ? gf->nodes[raw_idxs[1]] : cont;
    const ggml_tensor * src = cont->src[0];

    const bool ok =
        x == x_r && (x_r == cont || x_r->src[0] == cont) &&
        src->type == GGML_TYPE_F32 && cont->type == GGML_TYPE_F32 &&
        ggml_nelements(cont) <= INT32_MAX && mm->src[0]->ne[0] >= GGML_METAL_FWHT_TG_MIN_N;

    if (!ok) {
        return false;
    }

    const int outputs[1] = { raw_idxs[raw_count - 1] };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, fusion->ops_all.data(), outputs, 1)) {
        return false;
    }

    return mode != GGML_METAL_FUSION_FULL || !ggml_metal_fusion_overlap(src, mm);
}

#define GGML_METAL_TOPK_MOE_MAX_EXPERTS 1024

static const std::vector<ggml_op> ops_topk_moe = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_norm = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
// the same with the ids appended a column of extra ids (CONCAT along the slots), as build_moe_ffn's extra ids do
static const std::vector<ggml_op> ops_topk_moe_norm_cat = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_CONCAT
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_cat = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE, GGML_OP_CONCAT
};
static const std::vector<ggml_op> ops_topk_moe_norm_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_norm_scale_bias = {
    GGML_OP_SOFT_MAX, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sp = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sp_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sp_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_SQRT, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static const std::vector<ggml_op> ops_topk_moe_sig = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS
};
static const std::vector<ggml_op> ops_topk_moe_sig_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE
};
static const std::vector<ggml_op> ops_topk_moe_sig_norm_scale_bias = {
    GGML_OP_UNARY, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
    GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_SCALE, GGML_OP_DIV, GGML_OP_RESHAPE, GGML_OP_SCALE
};

static bool ggml_metal_fusion_check_topk_moe(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_ASSERT(fusion->ops.size() >= 3);
    GGML_UNUSED(nodes);

    // a trailing CONCAT appends the extra ids to the selected ones; the routing pattern is the nodes before it
    const bool with_cat = fusion->ops.back() == GGML_OP_CONCAT;

    const int n_ops = (int) fusion->ops.size() - (with_cat ? 1 : 0);

    bool with_norm = false;
    for (int j = 0; j < n_ops; ++j) {
        with_norm |= fusion->ops[j] == GGML_OP_SUM_ROWS;
    }
    const bool with_scale = fusion->ops[n_ops - 1] == GGML_OP_SCALE;

    // the fusion table operates on the non-empty node sequence; the raw graph also
    // contains the RESHAPE/VIEW nodes that the fused kernel elides.
    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    int       raw_end   = node_idxs[idx + n_ops - 1];

    // the norm variant ends with a RESHAPE that the non-empty sequence filters out;
    // include it so the output use-count check sees the real final routing tensor
    if (with_norm && !with_scale) {
        if (raw_end + 1 >= gf->n_nodes) {
            return false;
        }
        const ggml_tensor * trailing_reshape = gf->nodes[raw_end + 1];
        if (trailing_reshape->op != GGML_OP_RESHAPE || trailing_reshape->src[0] != gf->nodes[raw_end]) {
            return false;
        }
        raw_end++;
    }

    const int raw_count = raw_end - raw_start + 1;
    if (raw_count + (with_cat ? 1 : 0) != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * first = gf->nodes[raw_start];
    const ggml_tensor * out   = gf->nodes[raw_end];

    // the unary chains start at the sigmoid or the softplus node and rank biased scores
    const bool with_unary = first->op == GGML_OP_UNARY;
    const bool with_sp    = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SOFTPLUS;
    const bool with_sig   = with_unary && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID;

    if (with_unary && !with_sp && !with_sig) {
        return false;
    }

    const ggml_tensor * probs;          // the scoring output
    const ggml_tensor * scores;         // the node the argsort ranks (adds the bias for the unary chains)
    const ggml_tensor * probs_reshaped;
    const ggml_tensor * argsort;
    const ggml_tensor * ids;
    const ggml_tensor * get_rows;
    const ggml_tensor * logits = first->src[0];
    int ids_off;

    if (with_unary) {
        // the softplus chains add a SQRT node, the sigmoid chains start at the sigmoid node
        const int base = with_sp ? 1 : 0;

        probs          = gf->nodes[raw_start + base + 0];
        probs_reshaped = gf->nodes[raw_start + base + 1];
        scores         = gf->nodes[raw_start + base + 2];
        argsort        = gf->nodes[raw_start + base + 3];
        ids            = gf->nodes[raw_start + base + 4];
        get_rows       = gf->nodes[raw_start + base + 5];
        ids_off        = base + 4;

        if (scores->op != GGML_OP_ADD || scores->src[0] != probs ||
            (with_sp && (probs->op != GGML_OP_SQRT || probs->src[0] != first))) {
            return false;
        }

        // the selection bias is a per-expert vector shared by all rows
        const ggml_tensor * bias = scores->src[1];
        if (bias->type != GGML_TYPE_F32 || scores->type != GGML_TYPE_F32 || !ggml_is_contiguous(bias) ||
            bias->ne[0] != probs->ne[0] || bias->ne[1] != 1 || bias->ne[2] != 1 || bias->ne[3] != 1) {
            return false;
        }
    } else {
        probs          = first;
        scores         = first;
        probs_reshaped = gf->nodes[raw_start + 1];
        argsort        = gf->nodes[raw_start + 2];
        ids            = gf->nodes[raw_start + 3];
        get_rows       = gf->nodes[raw_start + 4];
        ids_off        = 3;

        // the fused kernel implements plain softmax only
        float scale    = 1.0f;
        float max_bias = 0.0f;
        memcpy(&scale,    ((const int32_t *) first->op_params) + 0, sizeof(scale));
        memcpy(&max_bias, ((const int32_t *) first->op_params) + 1, sizeof(max_bias));
        if (scale != 1.0f || max_bias != 0.0f || first->src[1] || first->src[2]) {
            return false;
        }
    }

    if (logits->type != GGML_TYPE_F32 || probs->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || ids->type != GGML_TYPE_I32) {
        return false;
    }

    const int64_t n_expert      = logits->ne[0];
    const int64_t n_tokens      = logits->ne[1];
    const int64_t n_expert_used = ids->ne[0];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_expert <= 0 || n_expert_used <= 0 || n_expert_used > n_expert ||
        n_expert > GGML_METAL_TOPK_MOE_MAX_EXPERTS || n_expert_used > GGML_METAL_TOPK_MOE_MAX_EXPERTS) {
        return false;
    }

    if (logits->ne[2] != 1 || logits->ne[3] != 1 ||
        ids->ne[1] != n_tokens || ids->ne[2] != 1 || ids->ne[3] != 1 ||
        out->ne[0] != 1 || out->ne[1] != n_expert_used || out->ne[2] != n_tokens || out->ne[3] != 1) {
        return false;
    }

    if (!ggml_is_contiguous(logits) || !ggml_is_contiguous(out) ||
        ids->nb[0] != ggml_type_size(GGML_TYPE_I32) ||
        ids->nb[1] != ggml_type_size(GGML_TYPE_I32) * n_expert) {
        return false;
    }

    // the top-k gathers the unbiased scores, the argsort ranks the biased ones
    if (probs_reshaped->src[0] != probs || argsort->src[0] != scores ||
        ids->src[0] != argsort || get_rows->src[0] != probs_reshaped || get_rows->src[1] != ids) {
        return false;
    }

    if (with_norm) {
        const int norm_off = with_unary ? 6 + (with_sp ? 1 : 0) : 5;

        const ggml_tensor * weights_reshaped = gf->nodes[raw_start + norm_off + 0];
        const ggml_tensor * sum_rows         = gf->nodes[raw_start + norm_off + 1];
        const ggml_tensor * denom            = gf->nodes[raw_start + norm_off + 2];
        const ggml_tensor * div              = gf->nodes[raw_start + norm_off + 3];
        const ggml_tensor * out_reshaped     = gf->nodes[raw_start + norm_off + 4];

        if (weights_reshaped->src[0] != get_rows || sum_rows->src[0] != weights_reshaped ||
            denom->src[0] != sum_rows || div->src[0] != weights_reshaped || div->src[1] != denom ||
            out_reshaped->src[0] != div) {
            return false;
        }

        // the kernel applies the sum adjustment as a lower clamp or an additive bias, never a scale
        if (denom->op == GGML_OP_SCALE && ggml_get_op_params_f32(denom, 0) != 1.0f) {
            return false;
        }

        if (with_scale && out->src[0] != out_reshaped) {
            return false;
        }
    } else if (with_scale && out->src[0] != get_rows) {
        return false;
    }

    // the concat follows the routing directly: [ids | extra] along the slots, with one I32 extra id per row
    const ggml_tensor * cat = nullptr;
    if (with_cat) {
        if (node_idxs[idx + n_ops] != raw_end + 1) {
            return false;
        }
        cat = gf->nodes[raw_end + 1];
        const ggml_tensor * extra = cat->src[1];
        if (cat->op != GGML_OP_CONCAT || cat->src[0] != ids || ggml_get_op_params_i32(cat, 0) != 0 ||
            cat->type != GGML_TYPE_I32 || !ggml_is_contiguous(cat) ||
            cat->ne[0] != n_expert_used + 1 || cat->ne[1] != n_tokens || cat->ne[2] != 1 || cat->ne[3] != 1 ||
            extra == nullptr || extra->type != GGML_TYPE_I32 || !ggml_is_contiguous(extra) ||
            extra->ne[0] != 1 || extra->ne[1] != n_tokens || extra->ne[2] != 1 || extra->ne[3] != 1) {
            return false;
        }
        raw_idxs[raw_count] = raw_end + 1;
    }

    // the ids are an output, or internal when the concat consumes them
    const int outputs[2] = { with_cat ? raw_end + 1 : raw_start + ids_off, raw_end };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count + (with_cat ? 1 : 0), ops_all.data(), outputs, 2)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!logits->data || !out->data || !ids->data || (cat && (!cat->data || !cat->src[1]->data))) {
            return false;
        }
    }

    return true;
}

#define GGML_METAL_MOE_REDUCE_MAX_EXPERTS 8

struct ggml_metal_moe_reduce_match {
    const ggml_tensor * experts;
    const ggml_tensor * weights;
    const ggml_tensor * dst;
    int node_count;
};

static bool ggml_metal_fusion_match_moe_reduce(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops_all,
        ggml_metal_moe_reduce_match * match) {
    if (match == nullptr || node_idx < 0 || node_idx + (int) ops_all.size() > gf->n_nodes) {
        return false;
    }

    const ggml_tensor * mul = gf->nodes[node_idx];
    if (mul->op != GGML_OP_MUL || mul->type != GGML_TYPE_F32) {
        return false;
    }

    // MUL, then one VIEW per expert, then one ADD per additional expert
    const int raw_count     = (int) ops_all.size();
    const int n_expert_used = raw_count / 2;

    if (n_expert_used < 2 || n_expert_used > GGML_METAL_MOE_REDUCE_MAX_EXPERTS ||
        raw_count != 2 * n_expert_used) {
        return false;
    }

    int n_views = 0;
    while (node_idx + 1 + n_views < gf->n_nodes &&
           gf->nodes[node_idx + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    if (n_views != n_expert_used) {
        return false;
    }

    for (int i = n_expert_used + 1; i < raw_count; ++i) {
        if (gf->nodes[node_idx + i]->op != GGML_OP_ADD) {
            return false;
        }
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = node_idx + i;
        if (gf->nodes[node_idx + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * experts = mul->src[0];
    const ggml_tensor * weights = mul->src[1];
    const ggml_tensor * dst     = gf->nodes[node_idx + raw_count - 1];

    if (experts->type != GGML_TYPE_F32 || weights->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32) {
        return false;
    }

    const int64_t n_embd   = experts->ne[0];
    const int64_t n_tokens = experts->ne[2];

    // note: n_tokens == 0 (no-output batch) must match so that the packing stays shape-independent
    if (n_embd <= 0 || experts->ne[1] != n_expert_used || experts->ne[3] != 1 ||
        weights->ne[0] != 1 || weights->ne[1] != n_expert_used || weights->ne[2] != n_tokens || weights->ne[3] != 1 ||
        dst->ne[0] != n_embd || dst->ne[1] != n_tokens || dst->ne[2] != 1 || dst->ne[3] != 1) {
        return false;
    }

    // the expert outputs of a token are contiguous; the tokens may be further apart (a slot after them that the sum leaves
    // out, such as the shared expert slot of build_moe_ffn's extra ids)
    if (experts->nb[0] != sizeof(float) || experts->nb[1] != n_embd*sizeof(float) ||
        experts->nb[2] < n_expert_used*experts->nb[1] || experts->nb[2] % sizeof(float) != 0 ||
        !ggml_is_contiguous(weights) || !ggml_is_contiguous(dst)) {
        return false;
    }

    for (int i = 1; i <= n_expert_used; ++i) {
        const ggml_tensor * view = gf->nodes[node_idx + i];
        if (view->view_src != mul || view->src[0] != mul ||
            view->view_offs != (size_t) (i - 1) * mul->nb[1] ||
            view->ne[0] != n_embd || view->ne[1] != n_tokens ||
            view->nb[1] != mul->nb[2]) {
            return false;
        }
    }

    const ggml_tensor * prev_add = nullptr;
    for (int j = 1; j < n_expert_used; ++j) {
        const ggml_tensor * add = gf->nodes[node_idx + n_expert_used + j];
        const ggml_tensor * rhs = gf->nodes[node_idx + j + 1];
        const ggml_tensor * lhs = j == 1 ? gf->nodes[node_idx + 1] : prev_add;
        if (add->src[0] != lhs || add->src[1] != rhs) {
            return false;
        }
        prev_add = add;
    }

    const int outputs[1] = { node_idx + raw_count - 1 };
    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1)) {
        return false;
    }

    match->experts    = experts;
    match->weights    = weights;
    match->dst        = dst;
    match->node_count = raw_count;
    return true;
}

static bool ggml_metal_fusion_check_moe_reduce(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(nodes);

    ggml_metal_moe_reduce_match match;
    if (!ggml_metal_fusion_match_moe_reduce(gf, node_idxs[idx], fusion->ops_all, &match)) {
        return false;
    }

    if ((int) fusion->ops.size() != match.experts->ne[1]) {
        return false;
    }

    const int raw_end = node_idxs[idx] + match.node_count - 1;
    if (node_idxs[idx + (int) fusion->ops.size() - 1] != raw_end) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL) {
        if (!match.experts->data || !match.weights->data || !match.dst->data) {
            return false;
        }

        // the fused kernel reads experts and weights while writing dst, so dst must not overlap either input
        if (ggml_metal_fusion_overlap(match.dst, match.experts) || ggml_metal_fusion_overlap(match.dst, match.weights)) {
            return false;
        }
    }

    return true;
}

// true if t is or views a tensor in a buffer marked as weights, such as a bias; the model loader marks its buffers before
// any graph is optimized, and tensors in unmarked or not yet allocated buffers count as non-weights in both phases
static bool ggml_metal_tensor_is_weight(const struct ggml_tensor * t) {
    const ggml_tensor * base = t->view_src != NULL ? t->view_src : t;

    return base->buffer != NULL && ggml_backend_buffer_get_usage(base->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_operand(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    if (add->op != GGML_OP_ADD || (add->src[0] == mm) == (add->src[1] == mm)) {
        return NULL;
    }

    const ggml_tensor * other = add->src[0] == mm ? add->src[1] : add->src[0];

    const bool ok = other->type == GGML_TYPE_F32 && add->type == GGML_TYPE_F32 && !ggml_metal_tensor_is_weight(other);

    return ok ? other : NULL;
}

static const struct ggml_tensor * ggml_metal_mul_mat_add_residual(const struct ggml_tensor * mm, const struct ggml_tensor * add) {
    const ggml_tensor * res = ggml_metal_mul_mat_add_operand(mm, add);

    const bool ok = res != NULL && ggml_are_same_shape(res, mm) &&
        ggml_is_contiguous(res) && ggml_is_contiguous(mm) && ggml_is_contiguous(add);

    return ok ? res : NULL;
}

// MUL_MAT + ADD of an f32 non-weight: the reorder packs it without reading row counts, so ubatch sizes share one order;
// the encoder fuses only a same-shape residual in the few-row MMA or one-row PQ2_0 mat-vec store, which the sum may
// overlap only in place
static bool ggml_metal_fusion_check_mul_mat_add(
        const ggml_metal_fusion       * fusion,
        const ggml_tensor * const     * nodes,
        const ggml_cgraph             * gf,
        const int                     * node_idxs,
              int                       idx,
              ggml_metal_fusion_mode    mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * add = nodes[1];

    if (ggml_metal_mul_mat_add_operand(mm, add) == nullptr ||
        !(ggml_metal_op_mul_mat_may_use_mma(mm) || ggml_metal_mul_mat_mv_may_add(mm))) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    const ggml_tensor * res = ggml_metal_mul_mat_add_residual(mm, add);

    const bool store_adds = ggml_metal_op_mul_mat_use_mma(mm) || ggml_metal_mul_mat_mv_use_add(mm);

    if (res == nullptr || !store_adds) {
        return false;
    }

    return !ggml_metal_fusion_overlap(add, mm->src[0]) && !ggml_metal_fusion_overlap(add, mm->src[1]) &&
        (add->data == res->data || !ggml_metal_fusion_overlap(add, res));
}

// gate + up + SWIGLU: fuse only single-token decode, without storing the matmul outputs.
// ignore row counts when packing to keep pp and tg node order stable and avoid graph reallocation.
// a MUL_MAT_ID of several tokens that runs on the mat-vec kernel anyway (none of the batched, few-row MMA or grouped
// matrix-unit paths of ggml_metal_op_mul_mat_id takes it, on any device) fuses with its pair and GLU as at one token: the
// MTP verify batches of Qwen4-35B-A3B q8_0 (4 tokens of 8 of 256 experts)
static bool ggml_metal_fusion_mul_mv_id_glu_tokens_ok(const ggml_tensor * mm) {
    // (repacked tiles never take the few-row MMA kernels, see ggml_metal_op_mul_mat_id)
    return !ggml_metal_op_mul_mat_id_use_mm(mm, true) &&
        (ggml_metal_tensor_is_r32(mm->src[0]) || !ggml_metal_op_mul_mat_id_use_mma(mm)) &&
        !ggml_metal_op_mul_mat_id_use_grp(mm) && !ggml_metal_op_mul_mat_id_use_srt(mm);
}

static bool ggml_metal_fusion_mul_mv_glu_decode_ok(const ggml_tensor * mm, ggml_metal_fusion_mode mode) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];

    if (!src0 || !src1 || src1->type != GGML_TYPE_F32) {
        return false;
    }

    switch (src0->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_F16:
        case GGML_TYPE_BF16:
            if (src0->ne[0] < 32) {
                return false;
            }
            break;
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q4_0:
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
            break;
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
            // the tile kernels only (kernel_mul_mv_k6_r32_f32_impl, kernel_mul_mm_id_srt_glu)
            if (!ggml_metal_tensor_is_r32(src0)) {
                return false;
            }
            break;
        default:
            return false;
    }

    if (ggml_is_transposed(src0) || ggml_is_transposed(src1)) {
        return false;
    }
    // hadamard-hinted matmuls take the FWHT path
    if (mm->op == GGML_OP_MUL_MAT && ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (mm->op == GGML_OP_MUL_MAT && mm->ne[1] != 1) {
            return false;
        }
        // several tokens: the mat-vec path, or q8_0 and the k-quant tiles on the sorted kernel (kernel_mul_mm_id_srt_glu)
        if (mm->op == GGML_OP_MUL_MAT_ID && mm->ne[2] != 1 && !ggml_metal_fusion_mul_mv_id_glu_tokens_ok(mm) &&
            !((src0->type == GGML_TYPE_Q8_0 || ggml_metal_tensor_is_r32(src0)) && ggml_metal_op_mul_mat_id_use_srt(mm))) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_mul_mv_glu_swiglu_ok(const ggml_tensor * glu) {
    return glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU &&
           glu->type == GGML_TYPE_F32 && ggml_get_op_params_i32(glu, 1) == 0;
}

static bool ggml_metal_fusion_mul_mv_glu_overlaps(const ggml_tensor * glu, const ggml_tensor * mm) {
    return ggml_metal_fusion_overlap(glu, mm->src[0]) ||
           ggml_metal_fusion_overlap(glu, mm->src[1]) ||
           (mm->op == GGML_OP_MUL_MAT_ID && ggml_metal_fusion_overlap(glu, mm->src[2]));
}

// split weights: MUL_MAT(_ID) x2 + GLU, with the two matmuls in either order
static bool ggml_metal_fusion_check_mul_mv_glu(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(mode);

    const ggml_tensor * glu = nodes[2];
    if (!ggml_metal_fusion_mul_mv_glu_swiglu_ok(glu)) {
        return false;
    }

    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];

    if (!((gate == nodes[0] && up == nodes[1]) || (gate == nodes[1] && up == nodes[0]))) {
        return false;
    }

    if (up->src[0]->type != gate->src[0]->type ||
        !ggml_are_same_shape (up->src[0], gate->src[0]) ||
        !ggml_are_same_stride(up->src[0], gate->src[0])) {
        return false;
    }
    if (up->src[1] != gate->src[1]) {
        return false;
    }
    if (up->op == GGML_OP_MUL_MAT_ID && up->src[2] != gate->src[2]) {
        return false;
    }
    // the kernel reads both weights in the same layout: both repacked into tiles or neither
    if (ggml_metal_tensor_is_r32(up->src[0]) != ggml_metal_tensor_is_r32(gate->src[0])) {
        return false;
    }

    if (!ggml_metal_fusion_mul_mv_glu_decode_ok(up, mode) || !ggml_metal_fusion_mul_mv_glu_decode_ok(gate, mode)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL &&
        (ggml_metal_fusion_mul_mv_glu_overlaps(glu, up) || ggml_metal_fusion_mul_mv_glu_overlaps(glu, gate))) {
        return false;
    }

    if (up->op == GGML_OP_MUL_MAT_ID && !ggml_is_contiguous(glu)) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 2] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 3, fusion->ops.data(), outputs, 1);
}

// the weight types of the sorted MUL_MAT_ID passes (ggml_metal_op_mul_mat_id_use_srt) and kernel_moe_sp
// (ggml_metal_op_moe_sp_ok), without the token counts they take
static bool ggml_metal_fusion_moe_srt_type(const ggml_tensor * w) {
    switch (w->type) {
        case GGML_TYPE_IQ4_NL:
        case GGML_TYPE_Q8_0:
            return true;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_Q6_K:
        case GGML_TYPE_IQ4_XS:
            return w->ne[0] % 256 == 0;
        default:
            return false;
    }
}

static bool ggml_metal_fusion_check_mul_mv_id_mul(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode);

// a graph of one token (decode of one sequence): the token count of its first MUL_MAT_ID, as the last layer's count is the
// ubatch's output count, which can be 0 or 1 in a graph of many tokens
static bool ggml_metal_fusion_graph_one_token(const ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op == GGML_OP_MUL_MAT_ID) {
            return gf->nodes[i]->src[2]->ne[1] <= 1;
        }
    }
    return true;
}

// MUL_MAT_ID (gate) + MUL_MAT_ID (up) + GLU + MUL_MAT_ID (down): the MoE experts of several tokens on the sorted
// matrix-unit kernels. The down projection reads the GLU output with the same ids, so it takes the tile list that the
// gate/up pass sorted (after the GLU output) instead of sorting the pairs again
static bool ggml_metal_fusion_check_moe_srt(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    static const ggml_metal_fusion glu_fusion(GGML_METAL_FUSION_MUL_MV_GLU,
            { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, {}, true, ggml_metal_fusion_check_mul_mv_glu);
    static const ggml_metal_fusion id_mul_fusion(GGML_METAL_FUSION_MUL_MV_ID_MUL,
            { GGML_OP_MUL_MAT_ID, GGML_OP_MUL }, {}, true, ggml_metal_fusion_check_mul_mv_id_mul);

    if (!ggml_metal_fusion_check_mul_mv_glu(&glu_fusion, nodes, gf, node_idxs, idx, mode)) {
        return false;
    }

    const ggml_tensor * glu  = nodes[2];
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * down = nodes[3];

    // the down pass reads the gate/up pass's tile list and grids at offsets sized by its own expert count
    // (ggml_metal_op_mul_mat_id_max_tiles): the weights must hold the same number of experts (TENSOR_PAD_EXPERT pads each
    // weight on its own buffer type, so the shared expert slot can be on gate/up and not on down)
    if (down->src[1] != glu || down->src[2] != gate->src[2] || down->ne[2] != gate->ne[2] ||
        down->src[0]->ne[2] != gate->src[0]->ne[2]) {
        return false;
    }
    // whether the sorted kernels or kernel_moe_sp take the group depends on the token count, and the last layer's token
    // count is the ubatch's output count. the reorder packs the group without reading it, so that ubatches of any size
    // and output count share the node order of the graph the scheduler reserved (a 106-token prompt ubatch without
    // outputs, planned against a reserve with 8 outputs, was planned anew: GGML_SCHED_NO_REALLOC aborted)
    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        // a one-token graph never takes the group, and packing it there cost 2.5% in tg128 (Qwen4-35B-A3B UD-Q4_K_M, M5
        // Ultra): such graphs keep the packing they had
        if (ggml_metal_fusion_graph_one_token(gf) || !ggml_metal_has_tensor_mmid() || !ggml_metal_fusion_moe_srt_type(gate->src[0]) ||
            !ggml_metal_fusion_moe_srt_type(down->src[0])) {
            return false;
        }
        // the gate/up/GLU pair chained with the down projection and its routing-weight MUL (GGML_METAL_FUSION_MUL_MV_GLU +
        // GGML_METAL_FUSION_MUL_MV_ID_MUL) packs these nodes and the MUL as one unit, as for one token, where the
        // MUL_MV_ID_MUL fusion needs the MUL right after the down projection: leave the group to that chain
        const int i_down = node_idxs[idx + 3];
        for (int i = i_down + 1; i < gf->n_nodes; ++i) {
            if (ggml_op_is_empty(gf->nodes[i]->op)) {
                continue;
            }
            const int           idxs_mul[2]  = { i_down, i };
            const ggml_tensor * nodes_mul[2] = { down, gf->nodes[i] };
            if (nodes_mul[1]->op == GGML_OP_MUL &&
                ggml_metal_fusion_check_mul_mv_id_mul(&id_mul_fusion, nodes_mul, gf, idxs_mul, 0, GGML_METAL_FUSION_STRUCTURAL)) {
                return false;
            }
            break;
        }
    } else if (gate->ne[2] <= 1 ||
               (!(ggml_metal_op_mul_mat_id_use_srt(gate) && ggml_metal_op_mul_mat_id_use_srt(down)) &&
                !ggml_metal_op_moe_sp_ok(glu, down))) {
        return false;
    }
    // the down pass reads the gate/up pass's tile list: both weights in tiles or neither (a tiled q4_K gate with a q6_K
    // down in rows gave garbage)
    if (ggml_metal_tensor_is_r32(gate->src[0]) != ggml_metal_tensor_is_r32(down->src[0])) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL && (ggml_metal_fusion_overlap(down, glu) || ggml_metal_fusion_overlap(down, down->src[2]))) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 3] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 4, fusion->ops.data(), outputs, 1);
}

// GGML_OP_MUL_MAT_ID_X gate + up + GLU + down: only on the expert tiles (ggml_metal_op_moe_sp_ok)
static bool ggml_metal_fusion_check_moe_srt_x(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_tensor * glu  = nodes[2];
    const ggml_tensor * down = nodes[3];
    if (!ggml_metal_fusion_mul_mv_glu_swiglu_ok(glu) || !ggml_is_contiguous(glu)) {
        return false;
    }
    const ggml_tensor * gate = glu->src[0];
    const ggml_tensor * up   = glu->src[1];
    if (!((gate == nodes[0] && up == nodes[1]) || (gate == nodes[1] && up == nodes[0])) ||
        up->src[1] != gate->src[1] || up->src[2] != gate->src[2] ||
        down->src[1] != glu || down->src[2] != gate->src[2] || !ggml_metal_op_moe_sp_ok(glu, down)) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL &&
        (ggml_metal_fusion_mul_mv_glu_overlaps(glu, up) || ggml_metal_fusion_mul_mv_glu_overlaps(glu, gate) ||
         ggml_metal_fusion_overlap(down, glu) || ggml_metal_fusion_overlap(down, down->src[2]))) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 3] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 4, fusion->ops.data(), outputs, 1);
}

// stacked ffn_gate_up_exps: MUL_MAT_ID -> VIEW (gate half) -> VIEW (up half) -> GLU
static bool ggml_metal_fusion_check_mul_mv_glu_stacked(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(mode);

    const std::vector<ggml_op> & ops_all = fusion->ops_all;

    const int raw_start = node_idxs[idx];
    const int raw_end   = node_idxs[idx + 1];
    const int raw_count = raw_end - raw_start + 1;

    if (raw_count != (int) ops_all.size()) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    for (int i = 0; i < raw_count; ++i) {
        raw_idxs[i] = raw_start + i;
        if (gf->nodes[raw_start + i]->op != ops_all[i]) {
            return false;
        }
    }

    const ggml_tensor * gate_up = nodes[0];
    const ggml_tensor * v0      = gf->nodes[raw_start + 1];
    const ggml_tensor * v1      = gf->nodes[raw_start + 2];
    const ggml_tensor * glu     = nodes[1];

    if (!ggml_metal_fusion_mul_mv_glu_swiglu_ok(glu) ||
        glu->src[0] != v0 || glu->src[1] != v1 ||
        v0->view_src != gate_up || v1->view_src != gate_up ||
        gate_up->ne[0] % 2 != 0) {
        return false;
    }

    const int64_t n_ff = gate_up->ne[0] / 2;
    // weights repacked into tiles of GGML_METAL_R32_ROWS rows: the up half, at row n_ff, must start a tile, as the tile
    // mat-vec reads its weights from a tile boundary
    if (ggml_metal_tensor_is_r32(gate_up->src[0]) && n_ff % GGML_METAL_R32_ROWS != 0) {
        return false;
    }
    if (v0->ne[0] != n_ff || v1->ne[0] != n_ff ||
        v0->ne[1] != gate_up->ne[1] || v0->ne[2] != gate_up->ne[2] || v0->ne[3] != gate_up->ne[3] ||
        v1->ne[1] != gate_up->ne[1] || v1->ne[2] != gate_up->ne[2] || v1->ne[3] != gate_up->ne[3] ||
        v0->view_offs != 0 ||
        v1->view_offs != (size_t) n_ff * gate_up->nb[0]) {
        return false;
    }

    if (!ggml_metal_fusion_mul_mv_glu_decode_ok(gate_up, mode)) {
        return false;
    }
    // several tokens on the sorted kernel: only the split weights have a fused kernel there (kernel_mul_mm_id_srt_glu)
    if (mode == GGML_METAL_FUSION_FULL && gate_up->op == GGML_OP_MUL_MAT_ID && gate_up->ne[2] != 1 &&
        !ggml_metal_fusion_mul_mv_id_glu_tokens_ok(gate_up)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_FULL && ggml_metal_fusion_mul_mv_glu_overlaps(glu, gate_up)) {
        return false;
    }

    if (!ggml_is_contiguous(glu)) {
        return false;
    }

    const int outputs[1] = { raw_end };
    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, ops_all.data(), outputs, 1);
}

// true if the MUL_MAT + MUL_MAT + GLU fusion takes the mat-vecs at raw graph indices i0 and i1 together with the GLU that
// reads them. the GLU need not follow the pair yet: packing the pair with the norm would let the graph optimizer place
// other nodes between the pair and the GLU, which that fusion needs adjacent
static bool ggml_metal_fusion_glu_takes_pair(
        const ggml_cgraph * gf, int i0, int i1, ggml_metal_fusion_mode mode) {
    static const ggml_metal_fusion glu_fusion(GGML_METAL_FUSION_MUL_MV_GLU, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU }, {},
            true, ggml_metal_fusion_check_mul_mv_glu);

    const ggml_tensor * a = gf->nodes[i0];
    const ggml_tensor * b = gf->nodes[i1];

    int ig = -1;
    for (int i = i1 + 1; i < gf->n_nodes && i <= i1 + 32; ++i) {
        const ggml_tensor * glu = gf->nodes[i];
        if (glu->op == GGML_OP_GLU && ((glu->src[0] == a && glu->src[1] == b) || (glu->src[0] == b && glu->src[1] == a))) {
            ig = i;
            break;
        }
    }
    if (ig < 0) {
        return false;
    }

    const int           idxs[3]  = { i0, i1, ig };
    const ggml_tensor * nodes[3] = { gf->nodes[i0], gf->nodes[i1], gf->nodes[ig] };

    return ggml_metal_fusion_check_mul_mv_glu(&glu_fusion, nodes, gf, idxs, 0, mode);
}

// RMS_NORM + MUL + MUL_MAT x N: the normed and weighted row feeds only N single-row Q4_0/MXFP4 mat-vecs, which read the
// norm input and the norm weight and apply the norm themselves (unsafe = true). the norm and the MUL are elided, so the N
// mat-vecs must be their only consumers; a gate/up pair that the GLU fusion takes right after is left to that fusion
static bool ggml_metal_fusion_check_rms_norm_mul_mv(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const int n_ops = (int) fusion->ops.size();

    const ggml_tensor * norm = nodes[0];
    const ggml_tensor * mul  = nodes[1];
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * w    = mul->src[1];

    if (mul->src[0] != norm || x->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(mul, norm) || !ggml_is_contiguous(x) || !ggml_is_contiguous(norm) || !ggml_is_contiguous(mul)) {
        return false;
    }

    // a single weight row of the norm width
    if (w->type != GGML_TYPE_F32 || w->ne[0] != norm->ne[0] || ggml_nrows(w) != 1 || !ggml_is_contiguous(w)) {
        return false;
    }

    for (int j = 2; j < n_ops; ++j) {
        const ggml_tensor * mm = nodes[j];
        const ggml_tensor * a  = mm->src[0];

        if (mm->src[1] != mul || mm->type != GGML_TYPE_F32 ||
            (a->type != GGML_TYPE_Q4_0 && a->type != GGML_TYPE_MXFP4) || a->ne[0] != norm->ne[0] ||
            a->ne[2] != 1 || a->ne[3] != 1 || ggml_is_transposed(a) ||
            ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            return false;
        }
    }

    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion->ops.data(), node_idxs + idx + 2, n_ops - 2)) {
        return false;
    }

    if (n_ops == 4 && ggml_metal_fusion_glu_takes_pair(gf, node_idxs[idx + 2], node_idxs[idx + 3], mode)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    // a single row takes the plain mat-vec path (MMA and the multi-row kernels start at 2 rows); the mat-vecs read the
    // norm input while they write their outputs, so these must not overlap it
    if (ggml_nrows(x) != 1) {
        return false;
    }

    for (int j = 2; j < n_ops; ++j) {
        if (ggml_metal_fusion_overlap(x, nodes[j]) || ggml_metal_fusion_overlap(w, nodes[j])) {
            return false;
        }
    }

    return true;
}

// RMS_NORM + MUL + MUL_MAT + MUL_MAT + GLU: the decode gate/up pair and its SWIGLU (MUL_MV_GLU) read the normed and
// weighted row, which feeds nothing else; as in RMS_NORM_MUL_MV the Q4_0 kernel reads the norm input and the norm weight
// and normalizes the row itself, so the norm and the MUL are elided (unsafe = true)
static bool ggml_metal_fusion_check_rms_norm_mul_mv_glu(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_tensor * norm = nodes[0];
    const ggml_tensor * mul  = nodes[1];
    const ggml_tensor * glu  = nodes[4];
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * w    = mul->src[1];

    if (mul->src[0] != norm || x->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(mul, norm) || !ggml_is_contiguous(x) || !ggml_is_contiguous(norm) || !ggml_is_contiguous(mul)) {
        return false;
    }

    if (w->type != GGML_TYPE_F32 || w->ne[0] != norm->ne[0] || ggml_nrows(w) != 1 || !ggml_is_contiguous(w)) {
        return false;
    }

    if (!ggml_metal_fusion_mul_mv_glu_swiglu_ok(glu) ||
        !((glu->src[0] == nodes[2] && glu->src[1] == nodes[3]) || (glu->src[0] == nodes[3] && glu->src[1] == nodes[2]))) {
        return false;
    }

    const ggml_tensor * a0 = nodes[2]->src[0];
    const ggml_tensor * a1 = nodes[3]->src[0];

    for (int j = 2; j < 4; ++j) {
        const ggml_tensor * mm = nodes[j];
        const ggml_tensor * a  = mm->src[0];

        if (mm->src[1] != mul || mm->type != GGML_TYPE_F32 || a->type != GGML_TYPE_Q4_0 || a->ne[0] != norm->ne[0] ||
            a->ne[2] != 1 || a->ne[3] != 1 || ggml_is_transposed(a) ||
            ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) {
            return false;
        }
    }

    if (!ggml_are_same_shape(a0, a1) || !ggml_are_same_stride(a0, a1)) {
        return false;
    }

    const int outputs[1] = { node_idxs[idx + 4] };
    if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 5, fusion->ops.data(), outputs, 1)) {
        return false;
    }

    if (mode == GGML_METAL_FUSION_STRUCTURAL) {
        return true;
    }

    // a single row: the decode mat-vec
    if (ggml_nrows(x) != 1 || nodes[2]->ne[1] != 1) {
        return false;
    }

    return !ggml_metal_fusion_overlap(x, glu) && !ggml_metal_fusion_overlap(w, glu) &&
           !ggml_metal_fusion_overlap(a0, glu) && !ggml_metal_fusion_overlap(a1, glu);
}

// RMS_NORM + MUL + ROPE (+ SET_ROWS): rows normalized over their width, weighted and rotated over the full width, as the
// per-head Q/K norms of Qwen3; with SET_ROWS, the rotated rows are written straight into the cache rows given by the
// indices, through a contiguous view of the ROPE output (unsafe = true). the norm, the MUL and, with SET_ROWS, the ROPE
// and any view between ROPE and SET_ROWS are elided, so none of them may have consumers outside the group
static bool ggml_metal_fusion_check_rms_norm_rope(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {

    const int n_ops = (int) fusion->ops.size();
    GGML_ASSERT(n_ops == 3 || n_ops == 4);

    const int * idxs = node_idxs + idx;

    const ggml_tensor * norm = nodes[0];
    const ggml_tensor * mul  = nodes[1];
    const ggml_tensor * rope = nodes[2];
    const ggml_tensor * x    = norm->src[0];
    const ggml_tensor * w    = mul->src[1];

    if (mul->src[0] != norm || rope->src[0] != mul ||
        x->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(norm, mul) || !ggml_are_same_shape(mul, rope)) {
        return false;
    }

    // rows up to 256 wide, see kernel_rms_norm_rope
    const int64_t ne0 = norm->ne[0];
    if (ne0 % 2 != 0 || ne0 > 256 || x->nb[0] != sizeof(float) || x->ne[3] != 1 || rope->nb[0] != sizeof(float)) {
        return false;
    }

    if (w->type != GGML_TYPE_F32 || w->ne[0] != ne0 || ggml_nrows(w) != 1 || !ggml_is_contiguous(w)) {
        return false;
    }

    // NEOX or normal rotation over the full row, or the multi-section modes over the first n_dims (kernel_rms_norm_rope_multi:
    // rows a multiple of 32 wide, n_dims 64, 128 or 256 (the instantiated q1, q2, q4: each rotation pair in one lane), no
    // offset)
    const int32_t * rp = (const int32_t *) rope->op_params;
    const int rmode  = rp[2];
    const int n_dims = rp[1];
    const bool multi = rmode == GGML_ROPE_TYPE_MROPE || rmode == GGML_ROPE_TYPE_IMROPE;
    if (multi) {
        if (ne0 % 32 != 0 || (n_dims != 64 && n_dims != 128 && n_dims != 256) || n_dims > ne0 || rp[15] != 0 ||
            rp[11] + rp[12] + rp[13] + rp[14] <= 0) {
            return false;
        }
    } else if ((rmode != GGML_ROPE_TYPE_NEOX && rmode != GGML_ROPE_TYPE_NORMAL) || n_dims != ne0) {
        return false;
    }

    // one position per token, four for the multi-section modes
    const ggml_tensor * pos = rope->src[1];
    const ggml_tensor * ff  = rope->src[2];
    if (pos->type != GGML_TYPE_I32 || pos->ne[0] != (multi ? 4 : 1)*rope->ne[2] || !ggml_is_contiguous(pos)) {
        return false;
    }
    if (ff && (ff->type != GGML_TYPE_F32 || ff->ne[0] < n_dims/2 || !ggml_is_contiguous(ff))) {
        return false;
    }

    if (n_ops == 3) {
        if (!ggml_can_fuse_subgraph_ext(gf, idxs, 3, fusion->ops.data(), idxs + 2, 1)) {
            return false;
        }

        // each row is read whole before it is written, so only an exact alias of the input is safe
        return mode != GGML_METAL_FUSION_FULL || (!ggml_metal_fusion_partial_overlap(x, rope) && !ggml_metal_fusion_overlap(w, rope));
    }

    // SET_ROWS of the rotated rows, one dst row per token
    const ggml_tensor * sr  = nodes[3];
    const ggml_tensor * src = sr->src[0];
    const ggml_tensor * ids = sr->src[1];

    if (src != rope && (src->view_src != rope || src->view_offs != 0)) {
        return false;
    }
    if (!ggml_is_contiguous(rope) || !ggml_is_contiguous(src) || ggml_nelements(src) != ggml_nelements(rope) ||
        src->ne[0] != ne0*rope->ne[1] || src->ne[1] != rope->ne[2] || src->ne[2] != 1 || src->ne[3] != 1) {
        return false;
    }
    if ((ids->type != GGML_TYPE_I64 && ids->type != GGML_TYPE_I32) || ids->ne[0] != src->ne[1] ||
        ggml_nrows(ids) != 1 || !ggml_is_contiguous(ids)) {
        return false;
    }
    if ((sr->type != GGML_TYPE_F16 && sr->type != GGML_TYPE_F32) || sr->ne[0] != src->ne[0] ||
        sr->nb[0] != ggml_type_size(sr->type) || sr->ne[2] != 1 || sr->ne[3] != 1) {
        return false;
    }

    if (src == rope) {
        if (!ggml_can_fuse_subgraph_ext(gf, idxs, 4, fusion->ops.data(), idxs + 3, 1)) {
            return false;
        }
    } else {
        // the SET_ROWS reads the ROPE through a view, which is not one of the matched nodes
        int gi_view = -1;
        for (int i = idxs[2] + 1; i < idxs[3]; ++i) {
            if (gf->nodes[i] == src) {
                gi_view = i;
                break;
            }
        }
        if (gi_view < 0) {
            return false;
        }

        const ggml_op ops[5] = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, src->op, GGML_OP_SET_ROWS };
        const int     gis[5] = { idxs[0], idxs[1], idxs[2], gi_view, idxs[3] };

        if (!ggml_can_fuse_subgraph_ext(gf, gis, 5, ops, &gis[4], 1)) {
            return false;
        }
    }

    return mode != GGML_METAL_FUSION_FULL || !ggml_metal_fusion_overlap(x, sr);
}

// ---- patterns ------------------------------------------------------------

static const std::vector<ggml_op> ops_norm_mul         = { GGML_OP_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_norm_mul_add     = { GGML_OP_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_norm_scale       = { GGML_OP_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_mul     = { GGML_OP_RMS_NORM, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_mul_add = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD };
static const std::vector<ggml_op> ops_rms_norm_scale   = { GGML_OP_RMS_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_rms_norm_gate    = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_UNARY, GGML_OP_MUL };
// the UNARY reads the gate through a RESHAPE that the graph places right before it
static const std::vector<ggml_op> ops_rms_norm_rs_gate = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_MUL };
// or through one or two VIEWs: qwen4exp's z is a slice of the qkvz matmul, viewed per head
static const std::vector<ggml_op> ops_rms_norm_v_gate  = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };
static const std::vector<ggml_op> ops_rms_norm_vv_gate = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL };

static const std::vector<ggml_op> ops_l2_clip       = { GGML_OP_L2_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_l2_clip_f     = { GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_MUL };
static const std::vector<ggml_op> ops_mul_l2_clip   = { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_mul_l2_clip_f = { GGML_OP_MUL, GGML_OP_L2_NORM, GGML_OP_SCALE, GGML_OP_MUL };

// an L2 clip weight (rows as wide as x) or row factor (one value per row) that repeats over x
static bool ggml_metal_fusion_l2_clip_input_ok(const ggml_tensor * t, const ggml_tensor * x, int64_t ne0) {
    return t->type == GGML_TYPE_F32 && t->ne[0] == ne0 && ggml_is_contiguous_rows(t) && ggml_can_repeat(t, x);
}

// [MUL +] L2_NORM + SCALE [+ MUL]: the factor MUL reads the SCALE as src0; a SCALE with a bias keeps the separate
// passes, as on Vulkan, since only the bias-free form is checked byte for byte
static bool ggml_metal_fusion_check_l2_clip(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);

    const int  n     = (int) fusion->ops.size();
    const bool has_w = fusion->ops[0] == GGML_OP_MUL;
    const bool has_f = fusion->ops[n - 1] == GGML_OP_MUL;

    const ggml_tensor * l2    = nodes[has_w ? 1 : 0];
    const ggml_tensor * scale = nodes[has_w ? 2 : 1];
    const ggml_tensor * dst   = nodes[n - 1];
    const ggml_tensor * x     = has_w ? nodes[0]->src[0] : l2->src[0];
    const ggml_tensor * w     = has_w ? nodes[0]->src[1] : nullptr;
    const ggml_tensor * f     = has_f ? dst->src[1]      : nullptr;

    const bool ok =
        x->type == GGML_TYPE_F32 && l2->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32 &&
        (!has_w || nodes[0]->type == GGML_TYPE_F32) && ggml_is_contiguous_rows(x) && ggml_is_contiguous_rows(dst) &&
        ggml_get_op_params_f32(scale, 1) == 0.0f &&
        (!has_w || ggml_metal_fusion_l2_clip_input_ok(w, x, x->ne[0])) &&
        (!has_f || (dst->src[0] == scale && ggml_metal_fusion_l2_clip_input_ok(f, x, 1)));

    if (!ok || mode != GGML_METAL_FUSION_FULL || x->ne[0] % 4 != 0) {
        return ok;
    }

    // the kernel reads x and the weight and writes dst as float4 rows when the rows are a multiple of 4 wide
    return ggml_metal_fusion_float4_rows(x) && ggml_metal_fusion_float4_rows(dst) && (!has_w || ggml_metal_fusion_float4_rows(w));
}

static const std::vector<ggml_op> ops_add_2 = { GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_3 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_4 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_5 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_6 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_add_7 = { GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD };
static const std::vector<ggml_op> ops_snake = { GGML_OP_MUL, GGML_OP_SIN, GGML_OP_SQR, GGML_OP_MUL, GGML_OP_ADD };

static const std::vector<ggml_op> ops_gdn_cache = { GGML_OP_GATED_DELTA_NET, GGML_OP_CPY };
static const std::vector<ggml_op> ops_gdn_deferred_cache = { GGML_OP_GATED_DELTA_NET_DEFERRED, GGML_OP_CPY };
// the raw sequences as the qwen35 graphs build them, with the state read in place or gathered
static const std::vector<ggml_op> ops_gdn_gates_inplace = {
    GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_VIEW, GGML_OP_RESHAPE,
    GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY };
static const std::vector<ggml_op> ops_gdn_gates = {
    GGML_OP_ADD, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_UNARY, GGML_OP_RESHAPE,
    GGML_OP_GATED_DELTA_NET, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY };

// the RESHAPE is an empty op: it is part of the raw pattern (alloc deps) but not of the fused chain
static const std::vector<ggml_op> ops_fwht_signed = { GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_rms_norm_fwht = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };
// the MUL reads the CONT directly or through a RESHAPE
static const std::vector<ggml_op> ops_cont_fwht    = { GGML_OP_CONT, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_cont_rs_fwht = { GGML_OP_CONT, GGML_OP_RESHAPE, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_MUL_MAT };

// the norm folded into 1-4 mat-vecs
static const std::vector<ggml_op> ops_rms_norm_mul_mv_glu = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
static const std::vector<ggml_op> ops_rms_norm_mul_mv_1 = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_rms_norm_mul_mv_2 = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_rms_norm_mul_mv_3 = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };
static const std::vector<ggml_op> ops_rms_norm_mul_mv_4 = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT };

// per-head Q/K norm + rotation; the SET_ROWS variant writes the K rows straight into the cache, usually through a
// reshape or view of the ROPE output
static const std::vector<ggml_op> ops_rms_norm_rope        = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE };
static const std::vector<ggml_op> ops_rms_norm_rope_set    = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_rms_norm_rope_rs_set = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_RESHAPE, GGML_OP_SET_ROWS };
static const std::vector<ggml_op> ops_rms_norm_rope_vw_set = { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

static const std::vector<ggml_op> ops_ssm_conv_silu = { GGML_OP_SSM_CONV, GGML_OP_UNARY };
// the views are the tail of the concat and the cache rows; they make the raw sequence the alloc deps match
static const std::vector<ggml_op> ops_ssm_conv_state = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY };
// the conv output reaches the add through a reshape
static const std::vector<ggml_op> ops_ssm_conv_state_resid = {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE };
static const std::vector<ggml_op> ops_ssm_conv_state_resid_add = {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_SCALE, GGML_OP_ADD };
// the views are the windows of the concat and the slot rows of the cache; the slot view stays where it is when it is
// not a node of the graph
static const std::vector<ggml_op> ops_ssm_conv_verify = {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_SET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_ssm_conv_verify_nv = {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_SET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY };
// the view is the silu input (the down rows of the scaled output), the reshape the gates as [n_embd, hc, n_t]
static const std::vector<ggml_op> ops_hc_pre_mm = {
    GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
static const std::vector<ggml_op> ops_glu_mul_mat = { GGML_OP_GLU, GGML_OP_MUL_MAT };
// the down projection of the mixer, then ops_hc_pre_mm
static const std::vector<ggml_op> ops_hc_mix = {
    GGML_OP_MUL_MAT, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_UNARY, GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
// a tree verify gathers the windows: the reshapes view the concat as single columns and the gather as windows
static const std::vector<ggml_op> ops_ssm_conv_verify_tree = {
    GGML_OP_CONCAT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_SET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_ssm_conv_verify_tree_nv = {
    GGML_OP_CONCAT, GGML_OP_RESHAPE, GGML_OP_GET_ROWS, GGML_OP_RESHAPE, GGML_OP_SET_ROWS, GGML_OP_SSM_CONV, GGML_OP_UNARY };
static const std::vector<ggml_op> ops_ssm_conv_state_norm = {
    GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY,
    GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE, GGML_OP_VIEW, GGML_OP_RMS_NORM, GGML_OP_SCALE };

static const std::vector<ggml_op> ops_mul_mv_glu         = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };
static const std::vector<ggml_op> ops_mul_mv_id_glu      = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
static const std::vector<ggml_op> ops_mul_mv_id_glu_stkd = { GGML_OP_MUL_MAT_ID, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_GLU };
static const std::vector<ggml_op> ops_moe_srt            = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID };
static const std::vector<ggml_op> ops_moe_srt_x          = { GGML_OP_MUL_MAT_ID_X, GGML_OP_MUL_MAT_ID_X, GGML_OP_GLU, GGML_OP_MUL_MAT_ID_X };

static const std::vector<ggml_op> ops_moe_reduce_2 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_3 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_4 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_5 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_6 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_7 = {
    GGML_OP_MUL, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};
static const std::vector<ggml_op> ops_moe_reduce_8 = {
    GGML_OP_MUL,
    GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW, GGML_OP_VIEW,
    GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD, GGML_OP_ADD
};

static const std::vector<ggml_op> ops_mul_mat_add = { GGML_OP_MUL_MAT, GGML_OP_ADD };

static const std::vector<ggml_op> ops_mul_mv_id_mul = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL };

// MUL_MAT_ID + routing-weight MUL on the mat-vec path. the MUL is also the head of the
// MOE_REDUCE pattern; when that matches, MOE_REDUCE wins and this fusion declines
static bool ggml_metal_fusion_check_mul_mv_id_mul(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(mode);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * mul = nodes[1];

    if (mul->src[0] != mm && mul->src[1] != mm) {
        return false;
    }

    // mul(mm, mm) would read the matvec result that the fusion skips
    if (mul->src[0] == mul->src[1]) {
        return false;
    }

    const ggml_tensor * scale = mul->src[0] == mm ? mul->src[1] : mul->src[0];
    if (!scale || scale->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        mm->src[1]->type != GGML_TYPE_F32) {
        return false;
    }

    if (!ggml_are_same_shape(mm, mul) || !ggml_is_contiguous(mul) || mul->ne[3] != 1) {
        return false;
    }

    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (scale->ne[i] != 1 && scale->ne[i] != mul->ne[i]) {
            return false;
        }
    }

    // the kernel reads scale after writing dst, so dst must not be able to alias scale (inplace mul)
    if (ggml_are_same_layout(scale, mul)) {
        return false;
    }

    // gate mat-vec fusion as in ggml_metal_op_mul_mat_id_use_mm; ignore row counts when packing to keep pp and tg node order stable.
    if (mode == GGML_METAL_FUSION_FULL && mm->src[0]->ne[0] >= 64 && mm->src[2]->ne[1] >= 32) {
        return false;
    }

    const int raw_mul = node_idxs[idx + 1];

    int n_views = 0;
    while (raw_mul + 1 + n_views < gf->n_nodes && n_views <= GGML_METAL_MOE_REDUCE_MAX_EXPERTS &&
           gf->nodes[raw_mul + 1 + n_views]->op == GGML_OP_VIEW) {
        n_views++;
    }

    static const std::vector<ggml_op> * ops_moe_reduce[GGML_METAL_MOE_REDUCE_MAX_EXPERTS + 1] = {
        nullptr, nullptr,
        &ops_moe_reduce_2, &ops_moe_reduce_3, &ops_moe_reduce_4, &ops_moe_reduce_5,
        &ops_moe_reduce_6, &ops_moe_reduce_7, &ops_moe_reduce_8,
    };

    if (n_views >= 2 && n_views <= GGML_METAL_MOE_REDUCE_MAX_EXPERTS) {
        ggml_metal_moe_reduce_match match;
        if (ggml_metal_fusion_match_moe_reduce(gf, raw_mul, *ops_moe_reduce[n_views], &match)) {
            return false;
        }
    }

    const int outputs[1] = { raw_mul };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, 2, fusion->ops.data(), outputs, 1);
}

static const std::vector<ggml_op> ops_unary_mul = { GGML_OP_UNARY, GGML_OP_MUL };

// UNARY (silu/sigmoid/softplus) + MUL: the fused kernel writes unary(src0) * other
static bool ggml_metal_fusion_check_unary_mul(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(gf);
    GGML_UNUSED(node_idxs);
    GGML_UNUSED(idx);
    GGML_UNUSED(mode);

    const ggml_tensor * unary = nodes[0];
    const ggml_tensor * mul   = nodes[1];

    const ggml_unary_op uop = ggml_get_unary_op(unary);
    if (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID && uop != GGML_UNARY_OP_SOFTPLUS) {
        return false;
    }

    if (mul->src[0] != unary && mul->src[1] != unary) {
        return false;
    }

    // mul(unary, unary) would read the unary result that the fusion skips
    if (mul->src[0] == mul->src[1]) {
        return false;
    }

    const ggml_tensor * src0  = unary->src[0];
    const ggml_tensor * other = mul->src[0] == unary ? mul->src[1] : mul->src[0];
    if (!src0 || !other) {
        return false;
    }

    if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
        return false;
    }
    if (src0->type != unary->type || other->type != unary->type || mul->type != unary->type) {
        return false;
    }
    if (!ggml_is_contiguous_rows(src0) || !ggml_is_contiguous_rows(other) || !ggml_is_contiguous_rows(mul)) {
        return false;
    }
    // unary must match dst so we do not recompute it while broadcasting
    if (!ggml_are_same_shape(src0, mul) || !ggml_can_repeat(other, mul)) {
        return false;
    }

    return true;
}

// UNARY(sigmoid) + SCALE + DSV4_HC_POST: a hyper-connection combine of qwen4exp, whose scatter weights are
// 2*sigmoid(inject). the combine kernel reads the raw [hc, T] weights (a strided view of the mixer matmul) and activates
// them with the arithmetic of the SIGMOID and SCALE kernels; the sigmoid and the scale have no other readers. the
// combine output [n_embd, hc, T] is not the shape of the weights, so the chain is checked here (unsafe = true)
static const std::vector<ggml_op> ops_hc_post_gate = { GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST };

static bool ggml_metal_fusion_check_hc_post_gate(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);
    GGML_UNUSED(mode);

    const ggml_tensor * sig   = nodes[0];
    const ggml_tensor * scale = nodes[1];
    const ggml_tensor * post  = nodes[2];
    const ggml_tensor * w     = sig->src[0];

    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || scale->src[0] != sig || post->src[2] != scale ||
        post->op != GGML_OP_DSV4_HC_POST) {
        return false;
    }

    // the combine reads only the weights through the group
    for (int i : { 0, 1, 3 }) {
        if (post->src[i] == sig || post->src[i] == scale) {
            return false;
        }
    }

    if (!w || w->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(w, sig) || !ggml_are_same_shape(w, scale) || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->nb[0] % sizeof(float) != 0 || w->nb[1] % sizeof(float) != 0) {
        return false;
    }

    // the sigmoid and the scale are elided: only the combine may be read outside the group
    const int raw_idxs[3] = { node_idxs[idx], node_idxs[idx + 1], node_idxs[idx + 2] };
    const int outputs[1]  = { raw_idxs[2] };

    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, 3, ops_hc_post_gate.data(), outputs, 1);
}

// HC_POST_GATE followed by the RMS_NORM + MUL of the mixer that reads the combine (qwen4exp: every hyper-connection
// combine but the PLE layer's feeds the next mixer's grouped norm, a norm per stream of n_embd scaled by w [n_embd, hc]).
// one kernel per (stream, token) writes the combine and the normed rows, so the norm does not read the combine back.
// the combine stays an output (the next combine reads it as its residual); the norm is elided
static const std::vector<ggml_op> ops_hc_post_norm = {
    GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL };

// the n_embd of a row a threadgroup of the fused kernel keeps in registers, 8 values a thread
static constexpr int64_t GGML_METAL_HC_POST_NORM_MAX = 8*1024;

static bool ggml_metal_fusion_check_hc_post_norm(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * sig   = nodes[0];
    const ggml_tensor * scale = nodes[1];
    const ggml_tensor * post  = nodes[2];
    const ggml_tensor * norm  = nodes[3];
    const ggml_tensor * mul   = nodes[4];
    const ggml_tensor * w     = sig->src[0];

    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || scale->src[0] != sig || post->src[2] != scale ||
        post->op != GGML_OP_DSV4_HC_POST || post->src[3] != nullptr) {
        return false;
    }
    for (int i : { 0, 1 }) {
        if (post->src[i] == sig || post->src[i] == scale) {
            return false;
        }
    }
    if (!w || w->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 || scale->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(w, sig) || !ggml_are_same_shape(w, scale) || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->nb[0] % sizeof(float) != 0 || w->nb[1] % sizeof(float) != 0) {
        return false;
    }

    // the norm of each stream row of the combine, scaled by an [n_embd, hc] weight
    const ggml_tensor * gamma = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (norm->src[0] != post || (mul->src[0] != norm && mul->src[1] != norm) || gamma == norm ||
        post->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 ||
        gamma->type != GGML_TYPE_F32 || !ggml_is_contiguous(post) || !ggml_is_contiguous(mul) ||
        post->ne[0] > GGML_METAL_HC_POST_NORM_MAX || post->ne[3] != 1 ||
        !ggml_are_same_shape(post, mul) || gamma->ne[0] != post->ne[0] || gamma->ne[1] != post->ne[1] ||
        gamma->ne[2] != 1 || gamma->ne[3] != 1 || gamma->nb[0] != sizeof(float)) {
        return false;
    }

    // the sigmoid, the scale and the norm are elided: the combine and the scaled norm may be read outside the group
    const int raw_idxs[5] = { node_idxs[idx], node_idxs[idx + 1], node_idxs[idx + 2], node_idxs[idx + 3], node_idxs[idx + 4] };
    const int outputs[2]  = { raw_idxs[4], raw_idxs[2] };

    if (!ggml_can_fuse_subgraph_ext(gf, raw_idxs, 5, ops_hc_post_norm.data(), outputs, 2)) {
        return false;
    }

    // a threadgroup writes its normed rows while the others still read the combine's inputs, the weights and gamma:
    // the normed rows may not lie over any of them (ggml_metal_fusion_add_alloc_deps keeps the recognised runs apart)
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const ggml_tensor * t : { (const ggml_tensor *) post->src[0], (const ggml_tensor *) post->src[1], w, gamma }) {
            if (ggml_metal_fusion_overlap(mul, t)) {
                return false;
            }
        }
    }

    return true;
}

// MUL_MAT(f32 [K, 1]) + UNARY(sigmoid) + MUL + ADD: a shared expert gated per token and added to the MoE output (qwen4exp,
// the Qwen3Next reference): dst = moe + sh*sigmoid(dot(w, x)). One kernel computes the gate of its token and applies it,
// four kernels and three barriers less a layer. The gate, its sigmoid and the product are elided
static const std::vector<ggml_op> ops_shexp_gate = { GGML_OP_MUL_MAT, GGML_OP_UNARY, GGML_OP_MUL, GGML_OP_ADD };

static bool ggml_metal_fusion_check_shexp_gate(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(fusion);

    const ggml_tensor * mm  = nodes[0];
    const ggml_tensor * sig = nodes[1];
    const ggml_tensor * mul = nodes[2];
    const ggml_tensor * add = nodes[3];
    const ggml_tensor * w   = mm->src[0];
    const ggml_tensor * x   = mm->src[1];

    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || sig->src[0] != mm ||
        (mul->src[0] == sig) == (mul->src[1] == sig) || (add->src[0] == mul) == (add->src[1] == mul)) {
        return false;
    }
    const ggml_tensor * sh  = mul->src[0] == sig ? mul->src[1] : mul->src[0];
    const ggml_tensor * moe = add->src[0] == mul ? add->src[1] : add->src[0];

    // the gate: one f32 row over the K inputs of each token
    const int64_t K = w->ne[0];
    const int64_t T = x->ne[1];
    if (w->type != GGML_TYPE_F32 || w->ne[1] != 1 || w->ne[2] != 1 || w->ne[3] != 1 || !ggml_is_contiguous(w) ||
        x->type != GGML_TYPE_F32 || x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 || x->nb[0] != sizeof(float) ||
        x->nb[1] % 16 != 0 || K % 4 != 0 || mm->type != GGML_TYPE_F32 || sig->type != GGML_TYPE_F32 ||
        mm->ne[0] != 1 || mm->ne[1] != T || ggml_nelements(mm) != T) {
        return false;
    }

    // the shared expert output, the MoE output and the sum: [N, T], f32, contiguous rows
    const int64_t N = add->ne[0];
    for (const ggml_tensor * t : { sh, moe, (const ggml_tensor *) mul, (const ggml_tensor *) add }) {
        if (t->type != GGML_TYPE_F32 || t->ne[0] != N || t->ne[1] != T || t->ne[2] != 1 || t->ne[3] != 1 ||
            t->nb[0] != sizeof(float) || t->nb[1] % 16 != 0) {
            return false;
        }
    }
    if (N % 4 != 0) {
        return false;
    }

    // the kernel reads and writes float4: every row must start 16-byte aligned, which a view at an offset may not
    if (mode == GGML_METAL_FUSION_FULL) {
        for (const ggml_tensor * t : { w, x, sh, moe, (const ggml_tensor *) add }) {
            if (!ggml_metal_fusion_float4_rows(t)) {
                return false;
            }
        }
    }

    const int raw_idxs[4] = { node_idxs[idx], node_idxs[idx + 1], node_idxs[idx + 2], node_idxs[idx + 3] };
    const int outputs[1]  = { raw_idxs[3] };

    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, 4, ops_shexp_gate.data(), outputs, 1);
}

// situ(gate, up) as build_moe_ffn emits it: the gate chain and its sigmoid product, the VIEW of the up half, the up
// chain and the final product
static const std::vector<ggml_op> ops_situ = {
    GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_MUL,
    GGML_OP_VIEW,  GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE, GGML_OP_MUL,
};

static bool ggml_metal_fusion_is_mul_of(const ggml_tensor * mul, const ggml_tensor * a, const ggml_tensor * b) {
    return (mul->src[0] == a && mul->src[1] == b) || (mul->src[0] == b && mul->src[1] == a);
}

static bool ggml_metal_fusion_situ_edges_ok(const ggml_tensor * const * nodes) {
    const ggml_tensor * gate_in  = nodes[0];
    const ggml_tensor * gate_th  = nodes[1];
    const ggml_tensor * gate_out = nodes[2];
    const ggml_tensor * gate_sg  = nodes[3];
    const ggml_tensor * gate_act = nodes[4];
    const ggml_tensor * up_in    = nodes[5];
    const ggml_tensor * up_th    = nodes[6];
    const ggml_tensor * up_out   = nodes[7];
    const ggml_tensor * out      = nodes[8];

    return ggml_get_unary_op(gate_th) == GGML_UNARY_OP_TANH && gate_th->src[0] == gate_in && gate_out->src[0] == gate_th &&
        ggml_get_unary_op(gate_sg) == GGML_UNARY_OP_SIGMOID && gate_sg->src[0] == gate_in->src[0] &&
        ggml_metal_fusion_is_mul_of(gate_act, gate_out, gate_sg) &&
        ggml_get_unary_op(up_th) == GGML_UNARY_OP_TANH && up_th->src[0] == up_in && up_out->src[0] == up_th &&
        ggml_metal_fusion_is_mul_of(out, gate_act, up_out);
}

static bool ggml_metal_fusion_all_f32_like(const ggml_tensor * const * nodes, int n_nodes, const ggml_tensor * ref) {
    for (int j = 0; j < n_nodes; ++j) {
        if (nodes[j]->type != GGML_TYPE_F32 || !ggml_are_same_shape(nodes[j], ref)) {
            return false;
        }
    }
    return true;
}

// the fused kernel reads F32 gate and up rows and writes the last MUL: every node keeps the gate's shape
static bool ggml_metal_fusion_situ_layout_ok(const ggml_tensor * const * nodes, int n_nodes) {
    const ggml_tensor * gate = nodes[0]->src[0];
    const ggml_tensor * up   = nodes[5]->src[0];

    return gate->type == GGML_TYPE_F32 && up->type == GGML_TYPE_F32 && ggml_are_same_shape(gate, up) &&
        ggml_is_contiguous_rows(gate) && ggml_is_contiguous_rows(up) && ggml_is_contiguous_rows(nodes[n_nodes - 1]) &&
        ggml_metal_fusion_all_f32_like(nodes, n_nodes, gate);
}

static bool ggml_metal_fusion_check_situ(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(mode);

    const int n_nodes = (int) fusion->ops.size();

    if (!ggml_metal_fusion_situ_edges_ok(nodes) || !ggml_metal_fusion_situ_layout_ok(nodes, n_nodes)) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    if (ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs) == 0) {
        return false;
    }

    // the VIEW of the up half reads an outside tensor, so only the non-empty nodes are checked for consumers
    const int outputs[1] = { node_idxs[idx + n_nodes - 1] };
    return ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_nodes, fusion->ops.data(), outputs, 1);
}

// ---- depth mix ------------------------------------------------------------

// Inkling 2's depth mix as mix() builds it: [RMS_NORM of the last state] [CONCAT] [REPEAT of the queries], the scores
// MUL_MAT, SOFT_MAX, the CONT of the transposed states, the weighted-sum MUL_MAT [+ the CONT of a permute or a view]
enum ggml_metal_depth_mix_head { GGML_METAL_DEPTH_MIX_HEAD_STATES, GGML_METAL_DEPTH_MIX_HEAD_CONCAT, GGML_METAL_DEPTH_MIX_HEAD_NORM };
enum ggml_metal_depth_mix_tail { GGML_METAL_DEPTH_MIX_TAIL_NONE, GGML_METAL_DEPTH_MIX_TAIL_PERMUTE, GGML_METAL_DEPTH_MIX_TAIL_VIEW };

// the raw op sequence of one pattern, views included, in the order the graph builds it
static std::vector<ggml_op> ops_depth_mix(ggml_metal_depth_mix_head head, bool repeat, ggml_metal_depth_mix_tail tail) {
    std::vector<ggml_op> ops;
    if (head == GGML_METAL_DEPTH_MIX_HEAD_NORM) {
        ops.push_back(GGML_OP_RMS_NORM);
    }
    if (head != GGML_METAL_DEPTH_MIX_HEAD_STATES) {
        ops.push_back(GGML_OP_CONCAT);
    }
    if (repeat) {
        ops.push_back(GGML_OP_REPEAT);
    }
    ops.insert(ops.end(), { GGML_OP_MUL_MAT, GGML_OP_SOFT_MAX, GGML_OP_TRANSPOSE, GGML_OP_CONT, GGML_OP_MUL_MAT });
    if (tail == GGML_METAL_DEPTH_MIX_TAIL_PERMUTE) {
        ops.insert(ops.end(), { GGML_OP_PERMUTE, GGML_OP_CONT });
    } else if (tail == GGML_METAL_DEPTH_MIX_TAIL_VIEW) {
        ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_CONT });
    }
    return ops;
}

struct ggml_metal_depth_mix_nodes ggml_metal_fusion_depth_mix_nodes(const ggml_tensor * const * nodes, int n) {
    ggml_metal_depth_mix_nodes m = {};
    int j = 0;
    m.norm     = nodes[j]->op == GGML_OP_RMS_NORM ? nodes[j++] : nullptr;
    m.concat   = nodes[j]->op == GGML_OP_CONCAT   ? nodes[j++] : nullptr;
    m.repeat   = nodes[j]->op == GGML_OP_REPEAT   ? nodes[j++] : nullptr;
    m.scores   = nodes[j++];
    m.soft_max = nodes[j++];
    m.cont     = nodes[j++];
    m.out      = nodes[j++];
    m.tail     = j < n ? nodes[j] : nullptr;
    return m;
}

static const ggml_tensor * ggml_metal_depth_mix_states(const ggml_metal_depth_mix_nodes & m) {
    return m.concat ? m.concat : m.scores->src[0];
}

static const ggml_tensor * ggml_metal_depth_mix_query(const ggml_metal_depth_mix_nodes & m) {
    return m.repeat ? m.repeat->src[0] : m.scores->src[1];
}

static bool ggml_metal_depth_mix_all_f32(const ggml_metal_depth_mix_nodes & m) {
    for (const ggml_tensor * t : { m.norm, m.concat, m.repeat, m.scores, m.soft_max, m.cont, m.out, m.tail }) {
        if (t && (t->type != GGML_TYPE_F32 || (t->src[0] && t->src[0]->type != GGML_TYPE_F32) ||
                  (t->src[1] && t->src[1]->type != GGML_TYPE_F32))) {
            return false;
        }
    }
    return ggml_metal_depth_mix_query(m)->type == GGML_TYPE_F32;
}

// the states [n_embd, n_states, n_tokens], the stack and the last state of the concat, and the [n_embd, n_queries] queries
static bool ggml_metal_depth_mix_inputs_ok(const ggml_metal_depth_mix_nodes & m) {
    const ggml_tensor * states = ggml_metal_depth_mix_states(m);
    const ggml_tensor * query  = ggml_metal_depth_mix_query(m);
    const int64_t n_embd = states->ne[0];

    if (n_embd % 4 != 0 || states->ne[1] > GGML_METAL_DEPTH_MIX_MAX_STATES || states->ne[3] != 1 ||
        query->ne[0] != n_embd || query->ne[1] > GGML_METAL_DEPTH_MIX_MAX_QUERIES || query->ne[2] != 1 || query->ne[3] != 1 ||
        query->nb[0] != sizeof(float) || states->nb[0] != sizeof(float)) {
        return false;
    }
    if (m.repeat && (m.repeat->ne[0] != n_embd || m.repeat->ne[1] != query->ne[1] || m.repeat->ne[2] != states->ne[2] || m.repeat->ne[3] != 1)) {
        return false;
    }
    if (!m.concat) {
        return true;
    }

    const ggml_tensor * stack = m.concat->src[0];
    const ggml_tensor * last  = m.concat->src[1];
    if (ggml_get_op_params_i32(m.concat, 0) != 1 || stack->nb[0] != sizeof(float) || last->nb[0] != sizeof(float) ||
        last->ne[1] != 1 || stack->ne[2] != states->ne[2] || last->ne[2] != states->ne[2]) {
        return false;
    }
    return !m.norm || (m.norm == last && m.norm->src[0]->nb[0] == sizeof(float) && ggml_are_same_shape(m.norm->src[0], last));
}

// scores = MUL_MAT(states, queries), softmax without mask or sinks, out = MUL_MAT(softmax, CONT(states^T)) [n_queries, n_embd, n_tokens]
static bool ggml_metal_depth_mix_core_ok(const ggml_metal_depth_mix_nodes & m) {
    const ggml_tensor * states = ggml_metal_depth_mix_states(m);
    const ggml_tensor * tr     = m.cont->src[0];

    if (m.scores->src[0] != states || m.scores->src[1] != (m.repeat ? m.repeat : ggml_metal_depth_mix_query(m))) {
        return false;
    }
    if (m.soft_max->src[0] != m.scores || m.soft_max->src[1] || m.soft_max->src[2] || ggml_get_op_params_f32(m.soft_max, 1) != 0.0f) {
        return false;
    }
    if (tr->op != GGML_OP_TRANSPOSE || tr->src[0] != states || !ggml_are_same_shape(m.cont, tr)) {
        return false;
    }
    return m.out->src[0] == m.soft_max && m.out->src[1] == m.cont && ggml_is_contiguous(m.out);
}

// the last node holds the mix as [n_embd, n_queries, n_tokens] with contiguous channels: the one-query output itself,
// the CONT of its permute, or the CONT of a whole contiguous view of the one-query output
static bool ggml_metal_depth_mix_tail_ok(const ggml_metal_depth_mix_nodes & m) {
    const int64_t n_queries = m.out->ne[0];
    if (!m.tail) {
        return n_queries == 1;
    }

    const ggml_tensor * v = m.tail->src[0];
    if (!ggml_is_contiguous(m.tail) || v->view_src != m.out) {
        return false;
    }
    if (v->op == GGML_OP_PERMUTE) {
        const int32_t * axes = (const int32_t *) v->op_params;
        return v->src[0] == m.out && axes[0] == 1 && axes[1] == 0 && axes[2] == 2 && axes[3] == 3;
    }
    return v->op == GGML_OP_VIEW && n_queries == 1 && v->src[0]->op == GGML_OP_RESHAPE && v->src[0]->src[0] == m.out &&
        v->view_offs == 0 && ggml_is_contiguous(v) && ggml_nelements(v) == ggml_nelements(m.out);
}

// the elided nodes may have no consumers outside the group; the transpose is a node of the group only when it views
// the concat (an external states tensor is read directly)
static bool ggml_metal_depth_mix_subgraph_ok(
        const ggml_metal_fusion      * fusion,
        const ggml_metal_depth_mix_nodes & m,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx) {
    int raw_idxs[GGML_METAL_FUSION_MAX];
    const int n_raw = ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs);
    if (n_raw == 0) {
        return false;
    }

    int     idxs[GGML_METAL_FUSION_MAX];
    ggml_op ops [GGML_METAL_FUSION_MAX];
    int n = 0;
    for (int i = 0; i < n_raw; ++i) {
        if (gf->nodes[raw_idxs[i]] == m.cont->src[0] && !m.concat) {
            continue;
        }
        idxs[n] = raw_idxs[i];
        ops [n] = fusion->ops_all[i];
        n++;
    }

    const int outputs[1] = { raw_idxs[n_raw - 1] };
    return ggml_can_fuse_subgraph_ext(gf, idxs, n, ops, outputs, 1);
}

// the kernel reads float4 channels of the stack, the last state and the queries and writes float4 channels; the
// one-query out [1, n_embd, n_tokens] keeps its channels in dim 1, so only its start and token stride matter
static bool ggml_metal_depth_mix_memory_ok(const ggml_metal_depth_mix_nodes & m) {
    const ggml_tensor * stack = m.concat ? m.concat->src[0] : ggml_metal_depth_mix_states(m);
    const ggml_tensor * last  = m.norm ? m.norm->src[0] : m.concat ? m.concat->src[1] : nullptr;

    for (const ggml_tensor * t : { stack, last, ggml_metal_depth_mix_query(m), m.tail }) {
        if (t && !ggml_metal_fusion_float4_rows(t)) {
            return false;
        }
    }
    if (m.tail) {
        return true;
    }

    constexpr size_t align = 4*sizeof(float);
    ggml_backend_buffer_t buf = m.out->view_src ? m.out->view_src->buffer : m.out->buffer;
    const ggml_metal_buffer_id bid = ggml_metal_buffer_get_id((ggml_metal_buffer_t) buf->context, m.out);
    return bid.offs % align == 0 && m.out->nb[2] % align == 0;
}

static bool ggml_metal_fusion_check_depth_mix(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    const ggml_metal_depth_mix_nodes m = ggml_metal_fusion_depth_mix_nodes(nodes, (int) fusion->ops.size());

    if (!ggml_metal_depth_mix_all_f32(m) || !ggml_metal_depth_mix_inputs_ok(m) || !ggml_metal_depth_mix_core_ok(m) ||
        !ggml_metal_depth_mix_tail_ok(m) || !ggml_metal_depth_mix_subgraph_ok(fusion, m, gf, node_idxs, idx)) {
        return false;
    }

    // the graph is not allocated in the structural phase
    return mode == GGML_METAL_FUSION_STRUCTURAL || ggml_metal_depth_mix_memory_ok(m);
}

// Inkling 2's loop controller as control() builds it: the rms_norm of [cur; msg], the down projection (the gate), the
// forget and gain projections and the mix. Two kernels run it for up to GGML_METAL_LOOP_CTRL_MAX_TOKENS tokens.
static const std::vector<ggml_op> ops_loop_ctrl = {
    GGML_OP_CONCAT, GGML_OP_RMS_NORM, GGML_OP_RESHAPE, GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_UNARY,
    GGML_OP_MUL,    GGML_OP_SUB,      GGML_OP_MUL_MAT, GGML_OP_UNARY,   GGML_OP_MUL,     GGML_OP_ADD,
};

static constexpr int64_t GGML_METAL_LOOP_CTRL_MAX_TOKENS = 8;

// the down projection in ops_loop_ctrl: pass 1 writes it and pass 2 reads it while writing the mix
static constexpr int GGML_METAL_LOOP_CTRL_GATE_RAW = 3;

// nodes are the non-empty nodes of ops_loop_ctrl; the RESHAPE between the norm and the down projection is skipped
static bool ggml_metal_fusion_loop_ctrl_edges_ok(const ggml_tensor * const * nodes) {
    const ggml_tensor * concat = nodes[0];
    const ggml_tensor * cur    = concat->src[0]->src[0];
    const ggml_tensor * msg    = concat->src[1]->src[0];

    return ggml_get_op_params_i32(concat, 0) == 1 && concat->src[0]->op == GGML_OP_RESHAPE && concat->src[1]->op == GGML_OP_RESHAPE &&
        nodes[1]->src[0] == concat && nodes[2]->src[1]->op == GGML_OP_RESHAPE && nodes[2]->src[1]->src[0] == nodes[1] &&
        nodes[3]->src[1] == nodes[2] && ggml_get_unary_op(nodes[4]) == GGML_UNARY_OP_TANH && nodes[4]->src[0] == nodes[3] &&
        nodes[5]->src[0] == nodes[4] && nodes[5]->src[1] == cur && nodes[6]->src[0] == cur && nodes[6]->src[1] == nodes[5] &&
        nodes[7]->src[1] == nodes[2] && ggml_get_unary_op(nodes[8]) == GGML_UNARY_OP_TANH && nodes[8]->src[0] == nodes[7] &&
        nodes[9]->src[0] == nodes[8] && nodes[9]->src[1] == msg && nodes[10]->src[0] == nodes[6] && nodes[10]->src[1] == nodes[9];
}

static bool ggml_metal_fusion_is_f32_matrix(const ggml_tensor * t) {
    return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) && t->ne[2] == 1 && t->ne[3] == 1;
}

// a RESHAPE feeding the CONCAT: one [n] row per token, the row the RMS_NORM and the first kernel normalize
static bool ggml_metal_fusion_loop_ctrl_rows_ok(const ggml_tensor * rows, int64_t n, int64_t n_tokens) {
    return ggml_is_contiguous(rows) && rows->ne[0] == n && rows->ne[1] == 1 && rows->ne[2] == n_tokens && rows->ne[3] == 1;
}

// the kernels index cur and msg [n, T], the down weight [2n, rank], gain and forget [rank, n] and the gate [rank, T]
static bool ggml_metal_fusion_loop_ctrl_shapes_ok(const ggml_tensor * const * nodes) {
    const ggml_tensor * cur  = nodes[0]->src[0]->src[0];
    const ggml_tensor * msg  = nodes[0]->src[1]->src[0];
    const ggml_tensor * wd   = nodes[2]->src[0];
    const ggml_tensor * wf   = nodes[3]->src[0];
    const ggml_tensor * wg   = nodes[7]->src[0];
    const ggml_tensor * gate = nodes[2];
    const ggml_tensor * dst  = nodes[10];

    const int64_t n    = cur->ne[0];
    const int64_t rank = wd->ne[1];

    return ggml_metal_fusion_is_f32_matrix(cur) && ggml_metal_fusion_is_f32_matrix(msg) && ggml_metal_fusion_is_f32_matrix(wd) &&
        ggml_metal_fusion_is_f32_matrix(wf) && ggml_metal_fusion_is_f32_matrix(wg) && ggml_metal_fusion_is_f32_matrix(gate) &&
        ggml_metal_fusion_is_f32_matrix(dst) && ggml_are_same_shape(cur, msg) && ggml_are_same_shape(cur, dst) &&
        ggml_metal_fusion_loop_ctrl_rows_ok(nodes[0]->src[0], n, cur->ne[1]) &&
        ggml_metal_fusion_loop_ctrl_rows_ok(nodes[0]->src[1], n, cur->ne[1]) &&
        wd->ne[0] == 2*n && wf->ne[0] == rank && wg->ne[0] == rank && wf->ne[1] == n && wg->ne[1] == n &&
        gate->ne[0] == rank && gate->ne[1] == cur->ne[1];
}

static bool ggml_metal_fusion_check_loop_ctrl(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    if (!ggml_metal_fusion_loop_ctrl_edges_ok(nodes) || !ggml_metal_fusion_loop_ctrl_shapes_ok(nodes)) {
        return false;
    }

    // larger batches keep the separate nodes; packing ignores the token count to keep pp and tg node order stable
    if (mode == GGML_METAL_FUSION_FULL && nodes[0]->ne[2] > GGML_METAL_LOOP_CTRL_MAX_TOKENS) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    const int raw_count = ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs);
    if (raw_count == 0) {
        return false;
    }

    const int outputs[1] = { raw_idxs[raw_count - 1] };
    return ggml_can_fuse_subgraph_ext(gf, raw_idxs, raw_count, fusion->ops_all.data(), outputs, 1);
}

// the DFlash2 drafter's dynamic short conv of kernel 2 as build_dflash2_conv builds it, from the REPEAT of the tokens'
// coefficients: the tap weights (coefficients + base weights), each token times tap 0, the previous token of its block
// (a PAD of the tokens shifted by one) times tap 1, and their sum. one kernel replaces six dependent ones
static const std::vector<ggml_op> ops_dflash2_conv = {
    GGML_OP_REPEAT, GGML_OP_VIEW, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_VIEW, GGML_OP_MUL, GGML_OP_RESHAPE,
    GGML_OP_VIEW,   GGML_OP_PAD,  GGML_OP_RESHAPE, GGML_OP_VIEW, GGML_OP_MUL, GGML_OP_RESHAPE, GGML_OP_ADD,
};

// every node of the raw span but the last is a graph output of none and has no reader outside the span. the views in
// the span may view tensors from before it (the conv input), so ggml_can_fuse_subgraph_ext does not apply
static bool ggml_metal_fusion_span_closed(const ggml_cgraph * gf, const int * raw_idxs, int n) {
    for (int i = 0; i + 1 < n; ++i) {
        const ggml_tensor * node = gf->nodes[raw_idxs[i]];
        if (node->flags & GGML_TENSOR_FLAG_OUTPUT) {
            return false;
        }
        int uses = 0;
        for (int j = i + 1; j < n; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                uses += gf->nodes[raw_idxs[j]]->src[s] == node;
            }
        }
        if (uses != ggml_node_get_use_count(gf, raw_idxs[i])) {
            return false;
        }
    }
    return true;
}

// the shapes of the conv nodes, nodes[0..5]
static bool ggml_metal_fusion_dflash2_conv_shapes_ok(const ggml_tensor * const * nodes) {
    const ggml_tensor * rep  = nodes[0];
    const ggml_tensor * wall = nodes[1];
    const ggml_tensor * mul0 = nodes[2];
    const ggml_tensor * pad  = nodes[3];
    const ggml_tensor * mul1 = nodes[4];
    const ggml_tensor * out  = nodes[5];

    for (const ggml_tensor * t : { rep, wall, mul0, pad, mul1, out }) {
        if (t->type != GGML_TYPE_F32) {
            return false;
        }
    }

    // the tap weights [gs, ng, 2, T]: the token's coefficient of each group, repeated over the group, plus the base weights
    const int64_t gs = rep->ne[0];
    const int64_t ng = rep->ne[1];
    const int64_t T  = rep->ne[3];
    const int64_t H  = gs*ng;
    if (rep->ne[2] != 2 || gs % 4 != 0) {
        return false;
    }
    const ggml_tensor * coef = rep->src[0];
    if (coef->type != GGML_TYPE_F32 || coef->ne[0] != 1 || coef->ne[1] != ng || coef->ne[2] != 2 || coef->ne[3] != T ||
            coef->nb[1] != sizeof(float)) {
        return false;
    }
    const ggml_tensor * base = wall->src[1];
    if (wall->src[0] != rep || !ggml_are_same_shape(wall, rep) || base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base) ||
            base->ne[0] != gs || base->ne[1] != ng || base->ne[2] != 2 || base->ne[3] != 1) {
        return false;
    }

    // tap 0 times the tokens, tap 1 times the tokens shifted by one in their block
    const ggml_tensor * w0 = mul0->src[1];
    const ggml_tensor * w1 = mul1->src[1];
    for (const ggml_tensor * w : { w0, w1 }) {
        if (w->op != GGML_OP_VIEW || w->view_src != wall || w->ne[0] != gs || w->ne[1] != ng || w->ne[2] != 1 || w->ne[3] != T ||
                w->nb[1] != wall->nb[1] || w->nb[3] != wall->nb[3]) {
            return false;
        }
    }
    if (w0->view_offs != 0 || w1->view_offs != wall->nb[2]) {
        return false;
    }

    const ggml_tensor * x = mul0->src[0];
    if (x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x) || x->ne[0] != gs || x->ne[1] != ng || x->ne[2] != 1 || x->ne[3] != T) {
        return false;
    }

    // the PAD prepends one zero token to each block of the tokens without their last one
    const int64_t bs = pad->ne[1];
    const ggml_tensor * prev = pad->src[0];
    if (pad->ne[0] != H || bs < 2 || bs*pad->ne[2] != T || pad->ne[3] != 1 ||
            ggml_get_op_params_i32(pad, 2) != 1 || ggml_get_op_params_i32(pad, 8) != 0) {
        return false;
    }
    for (int i = 0; i < 8; ++i) {
        if (i != 2 && ggml_get_op_params_i32(pad, i) != 0) {
            return false;
        }
    }
    const ggml_tensor * x_base = x->view_src ? x->view_src : x;
    if (prev->type != GGML_TYPE_F32 || prev->view_src != x_base || prev->view_offs != x->view_offs ||
            prev->ne[0] != H || prev->ne[1] != bs - 1 || prev->ne[2] != pad->ne[2] ||
            prev->nb[1] != H*sizeof(float) || prev->nb[2] != bs*H*sizeof(float)) {
        return false;
    }
    if (mul1->src[0]->view_src != pad || !ggml_are_same_shape(mul1->src[0], x)) {
        return false;
    }

    if (out->src[0]->view_src != mul0 || out->src[1]->view_src != mul1 || out->ne[0] != H || out->ne[1] != T ||
            !ggml_is_contiguous(out)) {
        return false;
    }

    return true;
}

static bool ggml_metal_fusion_check_dflash2_conv(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
        int                            idx,
        ggml_metal_fusion_mode         mode) {
    GGML_UNUSED(mode);

    if (!ggml_metal_fusion_dflash2_conv_shapes_ok(nodes)) {
        return false;
    }

    int raw_idxs[GGML_METAL_FUSION_MAX];
    const int raw_count = ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs);
    return raw_count != 0 && ggml_metal_fusion_span_closed(gf, raw_idxs, raw_count);
}

// the residual ADD after the conv, nodes[6]
static bool ggml_metal_fusion_dflash2_conv_add_ok(const ggml_tensor * const * nodes, ggml_metal_fusion_mode mode) {
    const ggml_tensor * out = nodes[5];
    const ggml_tensor * add = nodes[6];
    if (add->op != GGML_OP_ADD || add->src[0] == add->src[1] || (add->src[0] != out && add->src[1] != out)) {
        return false;
    }
    const ggml_tensor * res = add->src[0] == out ? add->src[1] : add->src[0];
    return add->type == GGML_TYPE_F32 && res->type == GGML_TYPE_F32 && ggml_are_same_shape(res, out) &&
        ggml_are_same_shape(add, out) && res->nb[0] == sizeof(float) && res->nb[1] % 16 == 0 && ggml_is_contiguous(add) &&
        (mode != GGML_METAL_FUSION_FULL || !ggml_metal_fusion_overlap(add, res) || add->data == res->data);
}

// the conv and the residual ADD after it (cur + inp, as the drafter layers build it): the kernel adds the residual row
// as it stores. the conv output must have no other reader (ggml_metal_fusion_span_closed covers it)
static const std::vector<ggml_op> ops_dflash2_conv_add = [] {
    std::vector<ggml_op> ops = ops_dflash2_conv;
    ops.push_back(GGML_OP_ADD);
    return ops;
}();

static bool ggml_metal_fusion_check_dflash2_conv_add(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
        int                            idx,
        ggml_metal_fusion_mode         mode) {
    // GGML_METAL_DFLASH2_CONV_ADD=0 leaves the ADD to its own kernel
    static const bool enabled = !getenv("GGML_METAL_DFLASH2_CONV_ADD") || atoi(getenv("GGML_METAL_DFLASH2_CONV_ADD")) != 0;
    return enabled && ggml_metal_fusion_check_dflash2_conv(fusion, nodes, gf, node_idxs, idx, mode) &&
        ggml_metal_fusion_dflash2_conv_add_ok(nodes, mode);
}

// the conv, the residual ADD and the RMS_NORM + MUL of its sum (the next block's input norm), as one kernel per token:
// the ADD stays an output (the next residual), only the norm reads it inside the span
static const std::vector<ggml_op> ops_dflash2_conv_add_norm = [] {
    std::vector<ggml_op> ops = ops_dflash2_conv_add;
    ops.push_back(GGML_OP_RMS_NORM);
    ops.push_back(GGML_OP_MUL);
    return ops;
}();

static bool ggml_metal_fusion_check_dflash2_conv_add_norm(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
        int                            idx,
        ggml_metal_fusion_mode         mode) {
    // GGML_METAL_DFLASH2_CONV_NORM=0 leaves the norm to its own kernel
    static const bool enabled = !getenv("GGML_METAL_DFLASH2_CONV_NORM") || atoi(getenv("GGML_METAL_DFLASH2_CONV_NORM")) != 0;
    static const bool add_on  = !getenv("GGML_METAL_DFLASH2_CONV_ADD")  || atoi(getenv("GGML_METAL_DFLASH2_CONV_ADD"))  != 0;
    if (!enabled || !add_on || !ggml_metal_fusion_dflash2_conv_shapes_ok(nodes) || !ggml_metal_fusion_dflash2_conv_add_ok(nodes, mode)) {
        return false;
    }

    const ggml_tensor * add  = nodes[6];
    const ggml_tensor * norm = nodes[7];
    const ggml_tensor * mul  = nodes[8];
    const ggml_tensor * w    = mul->src[0] == norm ? mul->src[1] : mul->src[0];
    if (norm->src[0] != add || norm->type != GGML_TYPE_F32 || !ggml_is_contiguous(norm) ||
        (mul->src[0] != norm && mul->src[1] != norm) || mul->src[0] == mul->src[1] || mul->type != GGML_TYPE_F32 ||
        !ggml_are_same_shape(mul, add) || !ggml_is_contiguous(mul) || !w || w->type != GGML_TYPE_F32 ||
        w->ne[0] != add->ne[0] || ggml_nrows(w) != 1 || !ggml_is_contiguous(w) || add->ne[0] % 4 != 0 || add->ne[0] > 4096) {
        return false;
    }
    if (mode == GGML_METAL_FUSION_FULL && (ggml_metal_fusion_overlap(mul, add) || ggml_metal_fusion_overlap(mul, w))) {
        return false;
    }

    // the raw span: the conv nodes and the norm read only inside it; the ADD is an output
    int raw_idxs[GGML_METAL_FUSION_MAX];
    const int raw_count = ggml_metal_fusion_raw_span(fusion, gf, node_idxs, idx, raw_idxs);
    if (raw_count < 3 || !ggml_metal_fusion_span_closed(gf, raw_idxs, raw_count - 2)) {
        return false;
    }
    const ggml_tensor * raw_norm = gf->nodes[raw_idxs[raw_count - 2]];
    return raw_norm == norm && !(norm->flags & GGML_TENSOR_FLAG_OUTPUT) && ggml_node_get_use_count(gf, raw_idxs[raw_count - 2]) == 1;
}


// ---- qwen4exp k-pool upkeep ------------------------------------------------

// GET_ROWS of the pools' member rows (f16 key cache) + the sum of its kpool slices (ADD x (kpool - 1), or a CONT of
// the one slice) + RMS_NORM + MUL + multi-section ROPE + SET_ROWS of the f16 result into the pooled slots, see
// kernel_kpool_rope_multi. The slices are VIEWs of the gathered rows, kpool rows apart; nothing else reads the chain
static bool ggml_metal_fusion_check_kpool_rope(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        const ggml_cgraph            * gf,
        const int                    * node_idxs,
              int                      idx,
              ggml_metal_fusion_mode   mode) {
    GGML_UNUSED(mode);

    static const bool on = getenv("GGML_METAL_KPOOL_ROPE") == nullptr || atoi(getenv("GGML_METAL_KPOOL_ROPE")) != 0;
    if (!on) {
        return false;
    }

    const int n_ops = (int) fusion->ops.size();
    const int * idxs = node_idxs + idx;

    const ggml_tensor * g = nodes[0];
    const ggml_tensor * c = g->src[0];

    const int64_t D = c->ne[0];
    if (c->type != GGML_TYPE_F16 || g->type != GGML_TYPE_F32 || D % 32 != 0 || D > 256 ||
            c->nb[0] != sizeof(ggml_fp16_t) || c->ne[2] != 1 || c->ne[3] != 1 ||
            (g->src[1]->type != GGML_TYPE_I32 && g->src[1]->type != GGML_TYPE_I64) || !ggml_is_contiguous(g->src[1]) ||
            g->ne[2] != 1 || g->ne[3] != 1 || !ggml_is_contiguous(g)) {
        return false;
    }

    const bool    cont  = nodes[1]->op == GGML_OP_CONT;
    const int64_t kpool = cont ? 1 : n_ops - 4;
    if (g->ne[1] % kpool != 0) {
        return false;
    }
    const int64_t n_pool = g->ne[1]/kpool;

    const auto is_slice = [&](const ggml_tensor * t, int64_t m) {
        return t->view_src == g && t->type == GGML_TYPE_F32 && t->ne[0] == D && t->ne[1] == n_pool && t->ne[2] == 1 && t->ne[3] == 1 &&
            t->nb[1] == (size_t) kpool*g->nb[1] && t->view_offs == (size_t) m*g->nb[1];
    };

    // the gathered rows are read only through the kpool slices (directly, or through one RESHAPE that is only sliced),
    // each intermediate only by the next node (the use counts here; the closed-chain check below covers the RESHAPEs)
    const int n_use = ggml_node_get_use_count(gf, idxs[0]);
    if (n_use != 1 && n_use != kpool) {
        return false;
    }
    const int n_sum = cont ? 1 : (int) kpool - 1;
    const ggml_tensor * acc = nullptr;
    for (int i = 1; i <= n_sum; ++i) {
        const ggml_tensor * a = nodes[i];
        if (cont) {
            if (!is_slice(a->src[0], 0)) {
                return false;
            }
        } else if (!(i == 1 ? is_slice(a->src[0], 0) : a->src[0] == acc) || !is_slice(a->src[1], i) ||
                !ggml_are_same_shape(a, a->src[0]) || a->type != GGML_TYPE_F32) {
            return false;
        }
        if (ggml_node_get_use_count(gf, idxs[i]) != 1) {
            return false;
        }
        acc = a;
    }

    const ggml_tensor * norm = nodes[n_sum + 1];
    const ggml_tensor * mul  = nodes[n_sum + 2];
    const ggml_tensor * rope = nodes[n_sum + 3];
    const ggml_tensor * sr   = nodes[n_sum + 4];

    if ((norm->src[0] != acc && (norm->src[0]->view_src != acc || norm->src[0]->view_offs != 0)) || !ggml_is_contiguous(acc) ||
            norm->ne[0] != D || norm->ne[1] != 1 || norm->ne[2] != n_pool || norm->ne[3] != 1 ||
            mul->src[0] != norm || rope->src[0] != mul || !ggml_are_same_shape(norm, mul) || !ggml_are_same_shape(mul, rope) ||
            norm->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32 || rope->type != GGML_TYPE_F32 ||
            (sr->src[0] != rope && (sr->src[0]->view_src != rope || sr->src[0]->view_offs != 0)) ||
            sr->type != GGML_TYPE_F16 || sr->ne[0] != D || sr->nb[0] != sizeof(ggml_fp16_t) || sr->ne[2] != 1 || sr->ne[3] != 1 ||
            sr->src[0]->ne[0] != D || sr->src[0]->ne[1] != n_pool ||
            (sr->src[1]->type != GGML_TYPE_I32 && sr->src[1]->type != GGML_TYPE_I64) || sr->src[1]->ne[0] != n_pool ||
            ggml_nrows(sr->src[1]) != 1 || !ggml_is_contiguous(sr->src[1]) ||
            ggml_node_get_use_count(gf, idxs[n_sum + 1]) != 1 ||
            ggml_node_get_use_count(gf, idxs[n_sum + 2]) != 1 ||
            ggml_node_get_use_count(gf, idxs[n_sum + 3]) != 1) {
        return false;
    }

    const ggml_tensor * w = mul->src[1];
    if (w->type != GGML_TYPE_F32 || w->ne[0] != D || ggml_nrows(w) != 1 || !ggml_is_contiguous(w)) {
        return false;
    }

    const int32_t * rp = (const int32_t *) rope->op_params;
    const int rmode  = rp[2];
    const int n_dims = rp[1];
    if ((rmode != GGML_ROPE_TYPE_MROPE && rmode != GGML_ROPE_TYPE_IMROPE) || (n_dims != 64 && n_dims != 128 && n_dims != 256) ||
            n_dims > D || rp[15] != 0 || rp[11] + rp[12] + rp[13] + rp[14] <= 0) {
        return false;
    }
    const ggml_tensor * pos = rope->src[1];
    const ggml_tensor * ff  = rope->src[2];
    if (pos->type != GGML_TYPE_I32 || pos->ne[0] != 4*n_pool || !ggml_is_contiguous(pos) ||
            (ff && (ff->type != GGML_TYPE_F32 || ff->ne[0] < n_dims/2 || !ggml_is_contiguous(ff)))) {
        return false;
    }

    // the chain is closed: the fused nodes and the views in between that view one of them (the kpool slices and the
    // RESHAPEs of the gathered rows, before RMS_NORM and after ROPE) are read only inside the chain and are no graph
    // outputs, except the SET_ROWS. The use counts above count a RESHAPE as one use whatever reads it
    {
        const int raw_start = idxs[0];
        const int raw_end   = idxs[n_ops - 1];
        // kpool 8: GET_ROWS, 8 slices, 7 ADDs, 4 more ops and 3 RESHAPEs
        constexpr int chain_max = 64;
        if (raw_end - raw_start + 1 > chain_max) {
            return false;
        }
        int chain[chain_max];
        int n_chain = 0;
        for (int r = raw_start, j = 0; r <= raw_end; ++r) {
            const ggml_tensor * t = gf->nodes[r];
            bool in_chain = j < n_ops && r == idxs[j];
            if (in_chain) {
                ++j;
            } else if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) {
                for (int i = 0; i < n_chain; ++i) {
                    in_chain |= t->src[0] == gf->nodes[chain[i]];
                }
            }
            if (in_chain) {
                chain[n_chain++] = r;
            }
        }
        if (!ggml_metal_fusion_span_closed(gf, chain, n_chain)) {
            return false;
        }
    }

    // the gathered keys and the written pooled slots are different columns of the indexer cache rows (key | pooled,
    // see llama_memory_hybrid_idx_context::kpool_access), so the kernel never reads what another pool writes
    return true;
}

static std::vector<ggml_op> ops_kpool_rope(int n_add) {
    std::vector<ggml_op> ops = { GGML_OP_GET_ROWS };
    if (n_add == 0) {
        ops.push_back(GGML_OP_CONT);
    }
    for (int i = 0; i < n_add; ++i) {
        ops.push_back(GGML_OP_ADD);
    }
    for (ggml_op op : { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ROPE, GGML_OP_SET_ROWS }) {
        ops.push_back(op);
    }
    return ops;
}

static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {
    // qwen4exp's pooled indexer keys, kpool 1-8 (before ADD_CHAIN and RMS_NORM_ROPE, which match parts of it)
    { GGML_METAL_FUSION_KPOOL_ROPE, ops_kpool_rope(7), {}, true, ggml_metal_fusion_check_kpool_rope },
    { GGML_METAL_FUSION_KPOOL_ROPE, ops_kpool_rope(3), {}, true, ggml_metal_fusion_check_kpool_rope },
    { GGML_METAL_FUSION_KPOOL_ROPE, ops_kpool_rope(1), {}, true, ggml_metal_fusion_check_kpool_rope },
    { GGML_METAL_FUSION_KPOOL_ROPE, ops_kpool_rope(0), {}, true, ggml_metal_fusion_check_kpool_rope },
    { GGML_METAL_FUSION_NORM_MUL,     ops_norm_mul,         {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_norm_mul_add,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_norm_scale,       {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL,     ops_rms_norm_mul,     {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_MUL_ADD, ops_rms_norm_mul_add, {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_NORM_SCALE,   ops_rms_norm_scale,   {}, false, ggml_metal_fusion_check_norm },
    { GGML_METAL_FUSION_L2_CLIP,      ops_l2_clip,          {}, false, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_L2_CLIP,      ops_l2_clip_f,        {}, false, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_L2_CLIP,      ops_mul_l2_clip,      {}, false, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_L2_CLIP,      ops_mul_l2_clip_f,    {}, false, ggml_metal_fusion_check_l2_clip },
    { GGML_METAL_FUSION_RMS_NORM_GATE, ops_rms_norm_gate,    {}, true,  ggml_metal_fusion_check_rms_norm_gate },
    { GGML_METAL_FUSION_RMS_NORM_GATE, ops_rms_norm_rs_gate, {}, true,  ggml_metal_fusion_check_rms_norm_gate },
    { GGML_METAL_FUSION_RMS_NORM_GATE, ops_rms_norm_v_gate,  {}, true,  ggml_metal_fusion_check_rms_norm_gate },
    { GGML_METAL_FUSION_RMS_NORM_GATE, ops_rms_norm_vv_gate, {}, true,  ggml_metal_fusion_check_rms_norm_gate },

    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_2, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_3, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_4, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_5, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_6, {}, false, ggml_metal_fusion_check_add_chain },
    { GGML_METAL_FUSION_ADD_CHAIN, ops_add_7, {}, false, ggml_metal_fusion_check_add_chain },

    { GGML_METAL_FUSION_SNAKE, ops_snake, {}, false, ggml_metal_fusion_check_snake },

    { GGML_METAL_FUSION_GDN_CACHE, ops_gdn_cache, {}, true, ggml_metal_fusion_check_gdn_cache },
    { GGML_METAL_FUSION_GDN_DEFERRED_CACHE, ops_gdn_deferred_cache, {},     true,  ggml_metal_fusion_check_gdn_deferred_cache },
    { GGML_METAL_FUSION_GDN_GATES,      ops_gdn_gates_inplace,      {},     true,  ggml_metal_fusion_check_gdn_gates },
    { GGML_METAL_FUSION_GDN_GATES,      ops_gdn_gates,              {},     true,  ggml_metal_fusion_check_gdn_gates },

    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe,                     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_scale,               {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm,                {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale,          {1}, true, ggml_metal_fusion_check_topk_moe },
    // the weights (the DIV, or the SCALE) are an output too: the concat ends these
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_cat,            {1, 5}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_cat,      {1, 6}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_bias,           {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_norm_scale_bias,     {1}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp,                  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_scale,            {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm,             {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale,       {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_bias,        {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sp_norm_scale_bias,  {3}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig,                 {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_scale,           {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm,            {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale,      {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_bias,       {2}, true, ggml_metal_fusion_check_topk_moe },
    { GGML_METAL_FUSION_TOPK_MOE, ops_topk_moe_sig_norm_scale_bias, {2}, true, ggml_metal_fusion_check_topk_moe },

    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_2, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_3, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_4, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_5, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_6, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_7, {}, true, ggml_metal_fusion_check_moe_reduce },
    { GGML_METAL_FUSION_MOE_REDUCE, ops_moe_reduce_8, {}, true, ggml_metal_fusion_check_moe_reduce },

    { GGML_METAL_FUSION_SSM_CONV_SILU, ops_ssm_conv_silu, {}, false, ggml_metal_fusion_check_ssm_conv_silu },
    { GGML_METAL_FUSION_SSM_CONV_STATE, ops_ssm_conv_state, {1}, true, ggml_metal_fusion_check_ssm_conv_state },
    { GGML_METAL_FUSION_SSM_CONV_STATE_NORM, ops_ssm_conv_state_norm, {1, 3, 5}, true, ggml_metal_fusion_check_ssm_conv_state_norm },
    { GGML_METAL_FUSION_SSM_CONV_STATE_RESID, ops_ssm_conv_state_resid,     {1}, true, ggml_metal_fusion_check_ssm_conv_state_resid },
    { GGML_METAL_FUSION_SSM_CONV_STATE_RESID, ops_ssm_conv_state_resid_add, {1}, true, ggml_metal_fusion_check_ssm_conv_state_resid },
    { GGML_METAL_FUSION_SSM_CONV_VERIFY, ops_ssm_conv_verify,    {1}, true, ggml_metal_fusion_check_ssm_conv_verify },
    { GGML_METAL_FUSION_SSM_CONV_VERIFY, ops_ssm_conv_verify_nv, {1}, true, ggml_metal_fusion_check_ssm_conv_verify },
    { GGML_METAL_FUSION_HC_PRE_MM,       ops_hc_pre_mm,          {0}, true, ggml_metal_fusion_check_hc_pre_mm },
    { GGML_METAL_FUSION_HC_MIX,          ops_hc_mix,             {1}, true, ggml_metal_fusion_check_hc_mix },
    { GGML_METAL_FUSION_GLU_MUL_MAT,     ops_glu_mul_mat,        {},  true, ggml_metal_fusion_check_glu_mul_mat },
    { GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE, ops_ssm_conv_verify_tree,    {2}, true, ggml_metal_fusion_check_ssm_conv_verify_tree },
    { GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE, ops_ssm_conv_verify_tree_nv, {2}, true, ggml_metal_fusion_check_ssm_conv_verify_tree },

    { GGML_METAL_FUSION_MUL_MAT_ADD, ops_mul_mat_add, {}, false, ggml_metal_fusion_check_mul_mat_add },

    { GGML_METAL_FUSION_MOE_SRT,       ops_moe_srt,            {}, true, ggml_metal_fusion_check_moe_srt },
    { GGML_METAL_FUSION_MOE_SRT,       ops_moe_srt_x,          {}, true, ggml_metal_fusion_check_moe_srt_x },
    { GGML_METAL_FUSION_MUL_MV_GLU,    ops_mul_mv_glu,         {}, true, ggml_metal_fusion_check_mul_mv_glu },
    { GGML_METAL_FUSION_MUL_MV_GLU,    ops_mul_mv_id_glu,      {}, true, ggml_metal_fusion_check_mul_mv_glu },
    { GGML_METAL_FUSION_MUL_MV_GLU,    ops_mul_mv_id_glu_stkd, {}, true, ggml_metal_fusion_check_mul_mv_glu_stacked },
    { GGML_METAL_FUSION_MUL_MV_ID_MUL, ops_mul_mv_id_mul,      {}, true, ggml_metal_fusion_check_mul_mv_id_mul },
    { GGML_METAL_FUSION_UNARY_MUL,     ops_unary_mul,          {}, false, ggml_metal_fusion_check_unary_mul },
    { GGML_METAL_FUSION_HC_POST_NORM,  ops_hc_post_norm,       {}, true,  ggml_metal_fusion_check_hc_post_norm },
    { GGML_METAL_FUSION_HC_POST_GATE,  ops_hc_post_gate,       {}, true,  ggml_metal_fusion_check_hc_post_gate },
    { GGML_METAL_FUSION_SHEXP_GATE,    ops_shexp_gate,         {}, true,  ggml_metal_fusion_check_shexp_gate },
    { GGML_METAL_FUSION_FWHT_SIGNED,   ops_fwht_signed,        {}, true,  ggml_metal_fusion_check_fwht_signed },
    { GGML_METAL_FUSION_RMS_NORM_FWHT, ops_rms_norm_fwht,      {}, true,  ggml_metal_fusion_check_rms_norm_fwht },
    { GGML_METAL_FUSION_CONT_FWHT,     ops_cont_fwht,          {}, true,  ggml_metal_fusion_check_cont_fwht },
    { GGML_METAL_FUSION_CONT_FWHT,     ops_cont_rs_fwht,       {}, true,  ggml_metal_fusion_check_cont_fwht },
    { GGML_METAL_FUSION_RMS_NORM_MUL_MV_GLU, ops_rms_norm_mul_mv_glu, {}, true, ggml_metal_fusion_check_rms_norm_mul_mv_glu },

    // the norm folded into 1-4 mat-vecs; every mat-vec of the group is an output
    { GGML_METAL_FUSION_RMS_NORM_MUL_MV, ops_rms_norm_mul_mv_4,     {2, 3, 4}, true, ggml_metal_fusion_check_rms_norm_mul_mv },
    { GGML_METAL_FUSION_RMS_NORM_MUL_MV, ops_rms_norm_mul_mv_3,     {2, 3}, true,  ggml_metal_fusion_check_rms_norm_mul_mv },
    { GGML_METAL_FUSION_RMS_NORM_MUL_MV, ops_rms_norm_mul_mv_2,     {2},    true,  ggml_metal_fusion_check_rms_norm_mul_mv },
    { GGML_METAL_FUSION_RMS_NORM_MUL_MV, ops_rms_norm_mul_mv_1,     {},     true,  ggml_metal_fusion_check_rms_norm_mul_mv },
    { GGML_METAL_FUSION_RMS_NORM_ROPE,   ops_rms_norm_rope_rs_set,  {},     true,  ggml_metal_fusion_check_rms_norm_rope },
    { GGML_METAL_FUSION_RMS_NORM_ROPE,   ops_rms_norm_rope_vw_set,  {},     true,  ggml_metal_fusion_check_rms_norm_rope },
    { GGML_METAL_FUSION_RMS_NORM_ROPE,   ops_rms_norm_rope_set,     {},     true,  ggml_metal_fusion_check_rms_norm_rope },
    { GGML_METAL_FUSION_RMS_NORM_ROPE,   ops_rms_norm_rope,         {},     true,  ggml_metal_fusion_check_rms_norm_rope },
    { GGML_METAL_FUSION_SITU,            ops_situ,                  {},     true,  ggml_metal_fusion_check_situ },
    // the depth mix: each head (norm + concat, concat, plain states) with and without the queries' REPEAT and each tail
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_NORM, false, GGML_METAL_DEPTH_MIX_TAIL_VIEW), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_NORM, false, GGML_METAL_DEPTH_MIX_TAIL_PERMUTE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_NORM, false, GGML_METAL_DEPTH_MIX_TAIL_NONE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_NORM, true, GGML_METAL_DEPTH_MIX_TAIL_VIEW), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_NORM, true, GGML_METAL_DEPTH_MIX_TAIL_PERMUTE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_NORM, true, GGML_METAL_DEPTH_MIX_TAIL_NONE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_CONCAT, false, GGML_METAL_DEPTH_MIX_TAIL_VIEW), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_CONCAT, false, GGML_METAL_DEPTH_MIX_TAIL_PERMUTE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_CONCAT, false, GGML_METAL_DEPTH_MIX_TAIL_NONE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_CONCAT, true, GGML_METAL_DEPTH_MIX_TAIL_VIEW), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_CONCAT, true, GGML_METAL_DEPTH_MIX_TAIL_PERMUTE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_CONCAT, true, GGML_METAL_DEPTH_MIX_TAIL_NONE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_STATES, false, GGML_METAL_DEPTH_MIX_TAIL_VIEW), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_STATES, false, GGML_METAL_DEPTH_MIX_TAIL_PERMUTE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_STATES, false, GGML_METAL_DEPTH_MIX_TAIL_NONE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_STATES, true, GGML_METAL_DEPTH_MIX_TAIL_VIEW), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_STATES, true, GGML_METAL_DEPTH_MIX_TAIL_PERMUTE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DEPTH_MIX, ops_depth_mix(GGML_METAL_DEPTH_MIX_HEAD_STATES, true, GGML_METAL_DEPTH_MIX_TAIL_NONE), {}, true, ggml_metal_fusion_check_depth_mix },
    { GGML_METAL_FUSION_DFLASH2_CONV_NORM, ops_dflash2_conv_add_norm, {6},  true,  ggml_metal_fusion_check_dflash2_conv_add_norm },
    { GGML_METAL_FUSION_DFLASH2_CONV_ADD, ops_dflash2_conv_add,     {},     true,  ggml_metal_fusion_check_dflash2_conv_add },
    { GGML_METAL_FUSION_DFLASH2_CONV,    ops_dflash2_conv,          {},     true,  ggml_metal_fusion_check_dflash2_conv },
    { GGML_METAL_FUSION_LOOP_CTRL,       ops_loop_ctrl,             {},     true,  ggml_metal_fusion_check_loop_ctrl },
};

ggml_metal_fusion_id ggml_metal_fusion_id_at(int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) ggml_metal_fusions.size());
    return ggml_metal_fusions[idx].id;
}

// ---- conv state sink ------------------------------------------------------

// the graph builder emits the state copy of a short conv apart from its SSM_CONV; the copy moves down to the conv
// when no node it hops over touches its bytes, so GGML_METAL_FUSION_SSM_CONV_STATE_RESID matches

struct ggml_metal_byte_range {
    const ggml_tensor * base;
    size_t              lo;
    size_t              hi;
};

static ggml_metal_byte_range ggml_metal_fusion_byte_range(const ggml_tensor * t) {
    const size_t lo = t->view_src ? t->view_offs : 0;

    return { t->view_src ? t->view_src : t, lo, lo + ggml_nbytes(t) };
}

static bool ggml_metal_fusion_ranges_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const ggml_metal_byte_range ra = ggml_metal_fusion_byte_range(a);
    const ggml_metal_byte_range rb = ggml_metal_fusion_byte_range(b);

    return ra.base == rb.base && ra.lo < rb.hi && rb.lo < ra.hi;
}

// the nodes that move: the concat, its tail view, the cache row view, the copy; cell is null when the view is not between them
struct ggml_metal_conv_copy {
    ggml_tensor * concat;
    ggml_tensor * tail;
    ggml_tensor * cell;
    ggml_tensor * cpy;
};

static int ggml_metal_fusion_node_index(const ggml_cgraph * gf, const ggml_tensor * t, int lo, int hi) {
    for (int i = lo; i < hi; ++i) {
        if (gf->nodes[i] == t) {
            return i;
        }
    }
    return -1;
}

// the copy of the conv at conv_idx, or false when the conv is not a decode step followed by RESHAPE, ADD, SCALE
static bool ggml_metal_fusion_find_conv_copy(
        const ggml_cgraph * gf, int conv_idx, ggml_metal_conv_copy * res, int * first_idx) {
    if (conv_idx + 3 >= gf->n_nodes) {
        return false;
    }

    const ggml_tensor * conv = gf->nodes[conv_idx];
    const ggml_tensor * rs   = gf->nodes[conv_idx + 1];
    const ggml_tensor * add  = gf->nodes[conv_idx + 2];
    const ggml_tensor * sc   = gf->nodes[conv_idx + 3];

    ggml_tensor * cc = conv->src[0];
    if (cc->op != GGML_OP_CONCAT || cc->src[1]->ne[0] != 1 || cc->ne[0] != 4 ||
        rs->op != GGML_OP_RESHAPE || rs->src[0] != conv || add->op != GGML_OP_ADD || sc->op != GGML_OP_SCALE) {
        return false;
    }

    const int idx_cc = ggml_metal_fusion_node_index(gf, cc, 0, conv_idx);
    if (idx_cc < 0) {
        return false;
    }

    for (int i = idx_cc + 1; i < conv_idx; ++i) {
        ggml_tensor * n = gf->nodes[i];
        if (n->op == GGML_OP_CPY && n->src[0]->view_src == cc && n->src[0]->op == GGML_OP_VIEW) {
            ggml_tensor * cell = n->src[1];
            res->concat = cc;
            res->tail   = n->src[0];
            res->cell   = ggml_metal_fusion_node_index(gf, cell, idx_cc, i) >= 0 ? cell : nullptr;
            res->cpy    = n;
            *first_idx  = idx_cc;
            return ggml_metal_fusion_node_index(gf, res->tail, idx_cc, i) >= 0;
        }
    }

    return false;
}

static bool ggml_metal_conv_copy_has(const ggml_metal_conv_copy & c, const ggml_tensor * t) {
    return t == c.concat || t == c.tail || t == c.cell || t == c.cpy;
}

// true if the node h, which the copy hops over, neither uses a node of the copy nor shares bytes with what it reads or writes
static bool ggml_metal_fusion_hop_ok(const ggml_metal_conv_copy & c, const ggml_tensor * h) {
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (h->src[s] && ggml_metal_conv_copy_has(c, h->src[s])) {
            return false;
        }
    }

    if (ggml_op_is_empty(h->op)) {
        return true;
    }

    const ggml_tensor * reads[2] = { c.concat->src[0], c.concat->src[1] };
    for (const ggml_tensor * r : reads) {
        if (ggml_metal_fusion_ranges_overlap(h, r)) {
            return false;
        }
    }
    if (ggml_metal_fusion_ranges_overlap(h, c.cpy)) {
        return false;
    }

    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (h->src[s] && ggml_metal_fusion_ranges_overlap(h->src[s], c.cpy)) {
            return false;
        }
    }

    return true;
}

static bool ggml_metal_fusion_hops_ok(const ggml_cgraph * gf, const ggml_metal_conv_copy & c, int first_idx, int conv_idx) {
    for (int i = first_idx; i < conv_idx; ++i) {
        const ggml_tensor * n = gf->nodes[i];
        if (!ggml_metal_conv_copy_has(c, n) && !ggml_metal_fusion_hop_ok(c, n)) {
            return false;
        }
    }
    return true;
}

// rewrite nodes [first_idx, conv_idx) with the nodes of the copy last, in their order
static void ggml_metal_fusion_sink_conv_copy(ggml_cgraph * gf, const ggml_metal_conv_copy & c, int first_idx, int conv_idx) {
    std::vector<ggml_tensor *> moved;
    std::vector<ggml_tensor *> kept;

    for (int i = first_idx; i < conv_idx; ++i) {
        ggml_tensor * n = gf->nodes[i];
        (ggml_metal_conv_copy_has(c, n) ? moved : kept).push_back(n);
    }

    int j = first_idx;
    for (ggml_tensor * n : kept) {
        gf->nodes[j++] = n;
    }
    for (ggml_tensor * n : moved) {
        gf->nodes[j++] = n;
    }
}

// the conv of a verify batch: the graph builder emits its concat and the SET_ROWS of its rollback slots before the
// gather of the ssm states (and builds the slot order between them); they move down to the conv when the nodes they hop
// over neither use them nor touch the concat inputs or the slot rows, so GGML_METAL_FUSION_SSM_CONV_VERIFY matches
struct ggml_metal_conv_verify {
    ggml_tensor * concat;
    ggml_tensor * win;   // the windows of the concat that the SET_ROWS writes (a tree: the reshape of the gather)
    ggml_tensor * slots; // the slot rows of the cache; null when the view is not a node before the SET_ROWS
    ggml_tensor * sr;
    // a tree verify (GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE): the single-column view of the concat and the gather of the
    // windows, null otherwise
    ggml_tensor * cols = nullptr;
    ggml_tensor * gr   = nullptr;
};

static bool ggml_metal_conv_verify_has(const ggml_metal_conv_verify & v, const ggml_tensor * t) {
    return t == v.concat || t == v.win || (v.slots && t == v.slots) || t == v.sr || (v.gr && (t == v.cols || t == v.gr));
}

static bool ggml_metal_fusion_find_conv_verify(
        const ggml_cgraph * gf, int conv_idx, ggml_metal_conv_verify * res, int * first_idx, int * cc_idx) {
    if (conv_idx + 1 >= gf->n_nodes) {
        return false;
    }

    const ggml_tensor * conv = gf->nodes[conv_idx];
    const ggml_tensor * un   = gf->nodes[conv_idx + 1];

    ggml_tensor * cc = conv->src[0];
    // no token count here: the sink has to give the same order for every ubatch size (see the fusion check)
    if (cc->op != GGML_OP_CONCAT || un->op != GGML_OP_UNARY || un->src[0] != conv) {
        return false;
    }

    const int idx_cc = ggml_metal_fusion_node_index(gf, cc, 0, conv_idx);
    if (idx_cc < 0) {
        return false;
    }

    for (int i = idx_cc + 1; i < conv_idx; ++i) {
        ggml_tensor * n = gf->nodes[i];
        // ggml_set_rows: src[0] the rows, src[1] their indices, src[2] the destination
        if (conv->src[2] && n->op == GGML_OP_SET_ROWS && n->src[0]->op == GGML_OP_RESHAPE && n->src[0]->view_src &&
            n->src[0]->view_src->op == GGML_OP_GET_ROWS && n->src[0]->view_src->src[0]->op == GGML_OP_RESHAPE &&
            n->src[0]->view_src->src[0]->view_src == cc) {
            // a tree: the windows are a gather of single columns of the concat
            ggml_tensor * rw   = n->src[0];
            ggml_tensor * gr   = rw->view_src;
            ggml_tensor * cols = gr->src[0];
            const int idx_cols = ggml_metal_fusion_node_index(gf, cols, idx_cc, i);
            const int idx_gr   = ggml_metal_fusion_node_index(gf, gr,   idx_cc, i);
            const int idx_rw   = ggml_metal_fusion_node_index(gf, rw,   idx_cc, i);
            if (idx_cols < 0 || idx_gr < 0 || idx_rw < 0 || !(idx_cols < idx_gr && idx_gr < idx_rw)) {
                return false;
            }

            ggml_tensor * slots = n->src[2];
            const int idx_slots = slots->op == GGML_OP_VIEW ? ggml_metal_fusion_node_index(gf, slots, 0, i) : -1;

            res->concat = cc;
            res->cols   = cols;
            res->gr     = gr;
            res->win    = rw;
            res->slots  = idx_slots >= 0 ? slots : nullptr;
            res->sr     = n;

            *cc_idx    = idx_cc;
            *first_idx = idx_slots >= 0 ? std::min(idx_cc, idx_slots) : idx_cc;
            return true;
        }
        if (n->op != GGML_OP_SET_ROWS || n->src[0]->op != GGML_OP_VIEW || n->src[0]->view_src != cc) {
            continue;
        }
        if (ggml_metal_fusion_node_index(gf, n->src[0], idx_cc, i) < 0) {
            return false;
        }

        ggml_tensor * slots = n->src[2];
        const int idx_slots = slots->op == GGML_OP_VIEW ? ggml_metal_fusion_node_index(gf, slots, 0, i) : -1;

        res->concat = cc;
        res->win    = n->src[0];
        res->slots  = idx_slots >= 0 ? slots : nullptr;
        res->sr     = n;

        *cc_idx    = idx_cc;
        *first_idx = idx_slots >= 0 ? std::min(idx_cc, idx_slots) : idx_cc;
        return true;
    }

    return false;
}

// true if the node h neither uses a moved node nor, when the concat or the SET_ROWS hops over it (from the concat on),
// shares bytes with the concat inputs or the slot rows
static bool ggml_metal_fusion_verify_hop_ok(const ggml_metal_conv_verify & v, const ggml_tensor * h, bool bytes) {
    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (h->src[s] && ggml_metal_conv_verify_has(v, h->src[s])) {
            return false;
        }
    }

    if (!bytes || ggml_op_is_empty(h->op)) {
        return true;
    }

    if (ggml_metal_fusion_ranges_overlap(h, v.concat->src[0]) || ggml_metal_fusion_ranges_overlap(h, v.concat->src[1]) ||
        ggml_metal_fusion_ranges_overlap(h, v.sr)) {
        return false;
    }

    for (int s = 0; s < GGML_MAX_SRC; ++s) {
        if (h->src[s] && ggml_metal_fusion_ranges_overlap(h->src[s], v.sr)) {
            return false;
        }
    }

    return true;
}

// rewrite nodes [first_idx, conv_idx) with the concat, the views and the SET_ROWS last
static void ggml_metal_fusion_sink_conv_verify(ggml_cgraph * gf, const ggml_metal_conv_verify & v, int first_idx, int conv_idx) {
    std::vector<ggml_tensor *> kept;

    for (int i = first_idx; i < conv_idx; ++i) {
        if (!ggml_metal_conv_verify_has(v, gf->nodes[i])) {
            kept.push_back(gf->nodes[i]);
        }
    }

    int j = first_idx;
    for (ggml_tensor * n : kept) {
        gf->nodes[j++] = n;
    }
    gf->nodes[j++] = v.concat;
    if (v.gr) {
        gf->nodes[j++] = v.cols;
        gf->nodes[j++] = v.gr;
    }
    gf->nodes[j++] = v.win;
    if (v.slots) {
        gf->nodes[j++] = v.slots;
    }
    gf->nodes[j++] = v.sr;

    GGML_ASSERT(j == conv_idx);
}

void ggml_metal_fusion_sink_conv_copies(ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op != GGML_OP_SSM_CONV) {
            continue;
        }

        ggml_metal_conv_copy c = {};
        int first_idx = 0;
        if (ggml_metal_fusion_find_conv_copy(gf, i, &c, &first_idx) && ggml_metal_fusion_hops_ok(gf, c, first_idx, i)) {
            ggml_metal_fusion_sink_conv_copy(gf, c, first_idx, i);
            continue;
        }

        ggml_metal_conv_verify v = {};
        int cc_idx = 0;
        if (ggml_metal_fusion_find_conv_verify(gf, i, &v, &first_idx, &cc_idx)) {
            bool ok = true;
            for (int k = first_idx; k < i && ok; ++k) {
                const ggml_tensor * h = gf->nodes[k];
                ok = ggml_metal_conv_verify_has(v, h) || ggml_metal_fusion_verify_hop_ok(v, h, k > cc_idx);
            }
            if (ok) {
                ggml_metal_fusion_sink_conv_verify(gf, v, first_idx, i);
            }
        }
    }
}

// ---- alloc deps -----------------------------------------------------------

static bool ggml_metal_fusion_match_raw_pattern(
        const ggml_cgraph * gf, int node_idx, const std::vector<ggml_op> & ops) {
    if (node_idx < 0 || node_idx + (int) ops.size() > gf->n_nodes) {
        return false;
    }

    for (int i = 0; i < (int) ops.size(); ++i) {
        if (gf->nodes[node_idx + i]->op != ops[i]) {
            return false;
        }
    }

    return true;
}

static void ggml_metal_fusion_add_pattern_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf,
        const ggml_metal_fusion * fusion,
        int node_idx) {
    const int last_node = node_idx + (int) fusion->ops_all.size() - 1;

    // keep all external inputs alive until the fused output
    std::set<ggml_tensor *> seen;
    for (int j = 0; j < (int) fusion->ops_all.size(); ++j) {
        ggml_tensor * node = gf->nodes[node_idx + j];
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            ggml_tensor * src = node->src[s];
            if (src && seen.insert(src).second) {
                add_alloc_dep(user_data, src, gf->nodes[last_node]);
            }
        }
        seen.insert(node);
    }
}

void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, ggml_tensor *, ggml_tensor *),
        ggml_cgraph * gf) {
    // the combine + norm (GGML_METAL_FUSION_HC_POST_NORM) reads the combine's inputs until it writes the normed rows, and
    // the encoder matches it past views. qwen4exp's last combine is also read through a view placed between it and the
    // norm (h_nextn, the drafters' hidden state), which breaks the raw run the walk below matches: a plan could put the
    // normed rows over the mixer output, and whether the last combine fused then depended on the plan. these runs get the
    // walk's deps here
    for (int i = 0; i < gf->n_nodes; ++i) {
        if (gf->nodes[i]->op != GGML_OP_UNARY || ggml_get_unary_op(gf->nodes[i]) != GGML_UNARY_OP_SIGMOID) {
            continue;
        }
        int idxs[5];
        int n_idxs = 0;
        for (int j = i; j < gf->n_nodes && n_idxs < 5; ++j) {
            if (!ggml_op_is_empty(gf->nodes[j]->op)) {
                idxs[n_idxs++] = j;
            }
        }
        // a run without views is matched by the walk below
        if (n_idxs < 5 || idxs[4] - i == 4) {
            continue;
        }
        ggml_tensor * nodes[5];
        bool ok = true;
        for (int j = 0; j < 5 && ok; ++j) {
            nodes[j] = gf->nodes[idxs[j]];
            ok = nodes[j]->op == ops_hc_post_norm[j];
        }
        if (!ok || nodes[1]->src[0] != nodes[0] || nodes[2]->src[2] != nodes[1] || nodes[3]->src[0] != nodes[2] ||
            (nodes[4]->src[0] != nodes[3] && nodes[4]->src[1] != nodes[3])) {
            continue;
        }
        std::set<ggml_tensor *> seen;
        for (ggml_tensor * node : nodes) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                ggml_tensor * src = node->src[s];
                if (src && seen.insert(src).second) {
                    add_alloc_dep(user_data, src, nodes[4]);
                }
            }
            seen.insert(node);
        }
    }

    // the fused convs (GGML_METAL_FUSION_SSM_CONV_STATE*, _VERIFY) read the conv state and the new input that their elided
    // CONCAT reads until they write the silu output. the raw patterns below only match a consecutive run, and the reorder can
    // interleave views and other nodes into it (seen with 4 sequences of one token on Qwen4-35B-A3B: 16 of 30 decode convs
    // got their gathered state's memory reused for the output, and did not fuse), so these get their deps here too
    for (int i = 0; i + 1 < gf->n_nodes; ++i) {
        ggml_tensor * conv = gf->nodes[i];
        ggml_tensor * un   = gf->nodes[i + 1];
        if (conv->op != GGML_OP_SSM_CONV || conv->src[0]->op != GGML_OP_CONCAT ||
            un->op != GGML_OP_UNARY || un->src[0] != conv) {
            continue;
        }
        ggml_tensor * cc = conv->src[0];
        add_alloc_dep(user_data, cc->src[0], un);
        add_alloc_dep(user_data, cc->src[1], un);
    }

    // the gated norm (GGML_METAL_FUSION_RMS_NORM_GATE) reads the norm input, its weight and the gate until it writes the
    // gated output. a gate made after the norm (kimi-linear's sigmoid of g_b(g_a(x))) puts its projections between them
    // in the build order and only the reorder brings the pattern together, so the raw walk below did not see it: a plan
    // could then place the output over the norm input, and the fusion fell back to separate kernels
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * gated = gf->nodes[i];
        if (gated->op != GGML_OP_MUL || gated->src[0]->op != GGML_OP_MUL || gated->src[1]->op != GGML_OP_UNARY) {
            continue;
        }
        ggml_tensor * mul = gated->src[0];
        ggml_tensor * act = gated->src[1];
        const ggml_unary_op uop = ggml_get_unary_op(act);
        if (mul->src[0]->op != GGML_OP_RMS_NORM || (uop != GGML_UNARY_OP_SILU && uop != GGML_UNARY_OP_SIGMOID)) {
            continue;
        }
        add_alloc_dep(user_data, mul->src[0]->src[0], gated);
        add_alloc_dep(user_data, mul->src[1], gated);
        add_alloc_dep(user_data, act->src[0], gated);
    }

    // the gated RMS norm of a deferred GDN's output heads, which the GDN kernel makes (FC_gdn_deferred_norm, see
    // ggml_metal_op_gated_delta_net_deferred): its output is written while the kernel still reads the GDN's inputs and
    // writes its outputs, so they stay alive until it (the encoder also checks that their memory is apart)
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * gdn = gf->nodes[i];
        if (gdn->op != GGML_OP_GATED_DELTA_NET_DEFERRED) {
            continue;
        }
        for (int j = i + 1; j < gf->n_nodes && j < i + 24; ++j) {
            ggml_tensor * nrm = gf->nodes[j];
            if (nrm->op != GGML_OP_RMS_NORM || (nrm->src[0] != gdn && nrm->src[0]->view_src != gdn)) {
                continue;
            }
            // the MUL by the gate of the MUL by the weight
            ggml_tensor * out = nullptr;
            for (int k = j + 1; k < gf->n_nodes && k < j + 8 && out == nullptr; ++k) {
                ggml_tensor * m = gf->nodes[k];
                if (m->op == GGML_OP_MUL && m->src[0]->op == GGML_OP_MUL && m->src[0]->src[0] == nrm) {
                    out = m;
                }
            }
            if (out) {
                for (int s = 0; s < GGML_MAX_SRC; ++s) {
                    if (gdn->src[s]) {
                        add_alloc_dep(user_data, gdn->src[s], out);
                    }
                }
                add_alloc_dep(user_data, gdn, out);
            }
            break;
        }
    }

    for (int i = 0; i < gf->n_nodes; ++i) {
        const ggml_metal_fusion * best = nullptr;
        int best_raw = 0;

        for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
            if ((int) fusion.ops_all.size() <= best_raw) {
                continue;
            }
            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {
                if (fusion.id == GGML_METAL_FUSION_RMS_NORM_MUL_MV || fusion.id == GGML_METAL_FUSION_RMS_NORM_MUL_MV_GLU) {
                    const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];
                    int idxs[GGML_METAL_FUSION_MAX];
                    for (int j = 0; j < (int) fusion.ops.size(); ++j) {
                        nodes[j] = gf->nodes[i + j];
                        idxs[j] = i + j;
                    }
                    // An unrelated matmul can move before the norm and end its input lifetime too early.
                    if (!fusion.check(&fusion, nodes, gf, idxs, 0, GGML_METAL_FUSION_STRUCTURAL)) {
                        continue;
                    }
                }
                best = &fusion;
                best_raw = (int) fusion.ops_all.size();
            }
        }

        if (best) {
            ggml_metal_fusion_add_pattern_alloc_deps(user_data, add_alloc_dep, gf, best, i);
            if (best->id == GGML_METAL_FUSION_LOOP_CTRL) {
                add_alloc_dep(user_data, gf->nodes[i + GGML_METAL_LOOP_CTRL_GATE_RAW], gf->nodes[i + best_raw - 1]);
            }
            // the mixer tail reads the down projection (or its K slices, in its allocation) until it writes the mixer
            // output, as GGML_METAL_FUSION_HC_PRE_MM keeps its input alive
            if (best->id == GGML_METAL_FUSION_HC_MIX) {
                add_alloc_dep(user_data, gf->nodes[i], gf->nodes[i + best_raw - 1]);
            }
            // the mat-vecs of RMS_NORM + MUL + MUL_MAT x N can head their own patterns (MUL_MAT + MUL_MAT + GLU),
            // which also fire when this one does not: rescan from the first mat-vec so they get their deps
            if (best->id == GGML_METAL_FUSION_RMS_NORM_MUL_MV || best->id == GGML_METAL_FUSION_RMS_NORM_MUL_MV_GLU) {
                i += 1;
                continue;
            }
            // the decode conv step holds SSM_CONV + UNARY and NORM + SCALE, which fire in prefill: rescan so they get their deps
            if (best->id == GGML_METAL_FUSION_SSM_CONV_STATE || best->id == GGML_METAL_FUSION_SSM_CONV_STATE_NORM) {
                continue;
            }
            // the decode gates hold UNARY + MUL and GATED_DELTA_NET + CPY, which fire in prefill: rescan likewise
            if (best->id == GGML_METAL_FUSION_GDN_GATES) {
                continue;
            }
            // the last node of a match can head another pattern, which fires when this one's check fails: the MUL of
            // MUL_MAT_ID + MUL, UNARY + MUL or RMS_NORM + MUL heads MOE_REDUCE or SNAKE (muse-spark's post-expert norm
            // weighs the experts in the MUL of an RMS_NORM + MUL), the mat-mul of GLU + MUL_MAT heads MUL_MAT + ADD, and
            // the down projection of a MoE pair (whose deps cover MUL_MAT_ID + MUL_MAT_ID + GLU, which fires at the other
            // token counts) heads MUL_MAT_ID + MUL: rescan it so both get their deps
            i += best_raw - 2;
        }
    }
}

// ---- shared fusion info ---------------------------------------------------

static std::string ggml_metal_fusion_label(const ggml_metal_fusion * fusion) {
    GGML_ASSERT(fusion != nullptr);

    std::string label;
    for (int j = 0; j < (int) fusion->ops.size(); j++) {
        if (j > 0) {
            label += '+';
        }
        label += ggml_op_name(fusion->ops[j]);
    }
    return label;
}

struct ggml_metal_fusion_info {
    std::vector<std::string> labels;
    std::vector<uint64_t>    counts;
    bool enabled;
    bool stats;
    bool labels_set;
    int  debug;
};

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug) {
    ggml_metal_fusion_info * finfo = new ggml_metal_fusion_info;
    finfo->enabled    = enabled;
    finfo->stats      = debug > 0;
    finfo->labels_set = false;
    finfo->debug      = debug;

    if (finfo->stats) {
        ggml_metal_fusion_info_labels_init(finfo);
    }

    return finfo;
}

void ggml_metal_fusion_info_free(ggml_metal_fusion_info * finfo) {
    delete finfo;
}

bool ggml_metal_fusion_info_enabled(const ggml_metal_fusion_info * finfo) {
    return finfo->enabled;
}

bool ggml_metal_fusion_info_stats(const ggml_metal_fusion_info * finfo) {
    return finfo->stats;
}

int ggml_metal_fusion_info_debug(const ggml_metal_fusion_info * finfo) {
    return finfo->debug;
}

int ggml_metal_fusion_info_n_fusions(const ggml_metal_fusion_info * finfo) {
    return (int) finfo->labels.size();
}

const char * ggml_metal_fusion_info_label(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->labels.size());
    return finfo->labels[idx].c_str();
}

uint64_t ggml_metal_fusion_info_count(const ggml_metal_fusion_info * finfo, int idx) {
    GGML_ASSERT(idx >= 0 && idx < (int) finfo->counts.size());
    return finfo->counts[idx];
}

void ggml_metal_fusion_info_count_fusion(ggml_metal_fusion_info * finfo, const ggml_metal_fusion * fusion) {
    if (!finfo->stats || fusion == nullptr) {
        return;
    }

    const ptrdiff_t idx = fusion - ggml_metal_fusions.data();
    if (idx >= 0 && idx < (ptrdiff_t) finfo->counts.size()) {
        finfo->counts[idx]++;
    }
}

void ggml_metal_fusion_info_set_enabled(ggml_metal_fusion_info * finfo, bool enabled) {
    finfo->enabled = enabled;
}

void ggml_metal_fusion_info_labels_init(ggml_metal_fusion_info * finfo) {
    if (finfo->labels_set) {
        return;
    }

    finfo->labels.clear();
    finfo->counts.assign(ggml_metal_fusions.size(), 0);
    finfo->labels.reserve(ggml_metal_fusions.size());

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        finfo->labels.emplace_back(ggml_metal_fusion_label(&fusion));
    }

    finfo->labels_set = true;
}

void ggml_metal_fusion_info_stats_init(ggml_metal_fusion_info * finfo) {
    finfo->stats = true;
    ggml_metal_fusion_info_labels_init(finfo);
}

void ggml_metal_fusion_info_stats_reset(ggml_metal_fusion_info * finfo) {
    std::fill(finfo->counts.begin(), finfo->counts.end(), 0);
}

int ggml_metal_fusion_info_stats_get(const ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n) {
    const int n_fusions = (int) finfo->labels.size();

    if (labels == nullptr) {
        return n_fusions;
    }

    const int n_fill = std::min(n, n_fusions);
    for (int i = 0; i < n_fill; i++) {
        labels[i] = finfo->labels[i].c_str();
        if (counts != nullptr) {
            counts[i] = finfo->counts[i];
        }
    }

    return n_fill;
}

// ---- memory-range checks -------------------------------------------------

// reject fusions where an external source overlaps any fused output. the fused
// kernels elide intermediate nodes, so only sources that are not part of the
// fused subgraph can cause read/write races with the output.
static bool ggml_metal_fusion_check_memory_ranges(
        const ggml_metal_fusion      * fusion,
        const ggml_tensor * const    * nodes,
        int                            node_count) {
    // some fused kernels write through a tensor that also appears as a source (e.g. the gdn
    // cache cpy): the output and the source are views of one tensor at the same offset, or one
    // is a view of the other. Only that structural identity makes the source a non-external
    // read. An equal data pointer alone does not: the allocator reuses dead storage, so an
    // unrelated source (e.g. a scheduler weight copy) can start where the fused output starts
    // and the fused kernel would overwrite it while still reading it
    auto same_memory = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (a->view_src && a->view_src == b->view_src && a->view_offs == b->view_offs) {
            return true;
        }
        for (const ggml_tensor * v = a; v; v = v->view_src) {
            if (v == b) {
                return true;
            }
        }
        for (const ggml_tensor * v = b; v; v = v->view_src) {
            if (v == a) {
                return true;
            }
        }
        return false;
    };

    auto nodes_overlap = [](const ggml_tensor * a, const ggml_tensor * b) {
        if (!a || !b || !a->data || !b->data || !a->buffer || !b->buffer) {
            return false;
        }

        if (a->buffer != b->buffer) {
            return false;
        }

        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);
        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        return (b_start <= a_start && a_start < b_end) ||
               (a_start <= b_start && b_start < a_end);
    };

    auto is_intermediate = [](const ggml_tensor * src, const ggml_tensor * const * nodes, int j) {
        for (int k = 0; k < j; ++k) {
            if (src == nodes[k]) {
                return true;
            }
            for (const ggml_tensor * view_src = src->view_src; view_src; view_src = view_src->view_src) {
                if (view_src == nodes[k]) {
                    return true;
                }
            }
        }
        return false;
    };

    auto check_dst = [&](const ggml_tensor * dst) {
        for (int j = 0; j < node_count; ++j) {
            for (int s = 0; s < GGML_MAX_SRC; ++s) {
                const ggml_tensor * src = nodes[j]->src[s];
                // Scheduler copies are OP_NONE tensors too. Their storage can be
                // reused after the original operation, but fusion keeps it live.
                if (!src || same_memory(src, dst)) {
                    continue;
                }

                if (nodes_overlap(dst, src) && !is_intermediate(src, nodes, j)) {
                    // An exact alias is safe when each thread writes only the elements it read: the
                    // ADD chain, and the signed FWHT, whose RESHAPE keeps the element order.
                    const bool inplace_ok =
                        (fusion->id == GGML_METAL_FUSION_ADD_CHAIN   && ggml_are_same_layout(src, dst)) ||
                        (fusion->id == GGML_METAL_FUSION_FWHT_SIGNED && ggml_metal_fusion_same_linear_layout(src, dst)) ||
                        ((fusion->id == GGML_METAL_FUSION_SSM_CONV_STATE || fusion->id == GGML_METAL_FUSION_SSM_CONV_STATE_NORM) &&
                         ggml_metal_fusion_same_linear_layout(src, dst)) ||
                        (fusion->id == GGML_METAL_FUSION_SSM_CONV_STATE_RESID &&
                         (ggml_metal_fusion_same_linear_layout(src, dst) || ggml_metal_fusion_conv_state_in_place(src, dst))) ||
                        ((fusion->id == GGML_METAL_FUSION_SSM_CONV_VERIFY || fusion->id == GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE) &&
                         ggml_metal_fusion_conv_verify_in_place(src, dst));
                    if (src->data == dst->data && inplace_ok) {
                        continue;
                    }
                    // the k-pool gather reads the key columns of the indexer cache rows, the SET_ROWS writes their
                    // pooled columns (different bytes of the same rows)
                    if (fusion->id == GGML_METAL_FUSION_KPOOL_ROPE && j == 0 && s == 0 && dst == nodes[node_count - 1] &&
                        src->view_src && src->view_src == dst->view_src && src->nb[1] == dst->nb[1] &&
                        (src->view_offs + src->ne[0]*src->nb[0] <= dst->view_offs || dst->view_offs + dst->ne[0]*dst->nb[0] <= src->view_offs)) {
                        continue;
                    }
                    return false;
                }
            }
        }
        return true;
    };

    if (!check_dst(nodes[node_count - 1])) {
        return false;
    }

    for (int offset : fusion->outs) {
        GGML_ASSERT(offset >= 0 && offset < node_count);
        if (!check_dst(nodes[offset])) {
            return false;
        }
    }

    return true;
}

// ---- queries -------------------------------------------------------------

// find the longest pattern matching the node sequence starting at idx
// (idx is a position in node_idxs, which maps to graph node indices)
const ggml_metal_fusion * ggml_metal_fusion_next(
        const ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out) {
    const ggml_metal_fusion * res = nullptr;
    int best = 1;

    // GGML_METAL_FUSION_SKIP: comma-separated ggml_metal_fusion_id values left unfused, to measure one fusion at a time
    static const uint64_t skip = [] {
        uint64_t mask = 0;
        const char * env = getenv("GGML_METAL_FUSION_SKIP");
        for (const char * p = env; p && *p; ) {
            char * end = nullptr;
            const long id = strtol(p, &end, 10);
            if (end == p) {
                break;
            }
            if (id > 0 && id < 64) {
                mask |= 1ull << id;
            }
            p = *end == ',' ? end + 1 : end;
        }
        return mask;
    }();

    for (const ggml_metal_fusion & fusion : ggml_metal_fusions) {
        const int n_ops = (int) fusion.ops.size();

        if (skip && (skip >> fusion.id) & 1) {
            continue;
        }

        // only look for a longer match than the current best
        if (n_ops <= best) {
            continue;
        }
        if (idx + n_ops > n_idxs) {
            continue;
        }

        const ggml_tensor * nodes[GGML_METAL_FUSION_MAX];

        // the op sequence must match exactly
        bool ok = true;
        for (int j = 0; j < n_ops; j++) {
            nodes[j] = gf->nodes[node_idxs[idx + j]];
            if (nodes[j]->op != fusion.ops[j]) {
                ok = false;
                break;
            }
        }
        if (!ok) {
            continue;
        }

        if (!fusion.unsafe) {
            // common element-wise chain constraints: each node reads the previous one,
            // and all nodes have the same shape
            for (int j = 1; j < n_ops && ok; j++) {
                if (nodes[j]->src[0] != nodes[j - 1] && nodes[j]->src[1] != nodes[j - 1]) {
                    ok = false;
                    break;
                }
                if (!ggml_are_same_shape(nodes[j], nodes[j - 1])) {
                    ok = false;
                    break;
                }
            }
            if (!ok) {
                continue;
            }

            // primary output is the last node; additional outputs come from fusion.outs
            int outputs_buf[GGML_METAL_FUSION_MAX];
            outputs_buf[0] = node_idxs[idx + n_ops - 1];
            for (size_t i = 0; i < fusion.outs.size(); ++i) {
                const int out_offset = fusion.outs[i];
                GGML_ASSERT(out_offset >= 0 && out_offset < n_ops);
                outputs_buf[i + 1] = node_idxs[idx + out_offset];
            }

            const int n_outputs = 1 + (int) fusion.outs.size();

            // structural subgraph checks (op sequence, elidable uses, view containment)
            if (!ggml_can_fuse_subgraph_ext(gf, node_idxs + idx, n_ops, fusion.ops.data(), outputs_buf, n_outputs)) {
                continue;
            }
        }

        // a MUL_MAT or GET_ROWS of an r32 LM head (ggml_metal_mul_mat_r32_head) runs only its own kernel: no fused kernel
        // reads the tiles
        {
            bool r32_mm = false;
            for (int j = 0; j < n_ops; ++j) {
                r32_mm |= (nodes[j]->op == GGML_OP_MUL_MAT || nodes[j]->op == GGML_OP_GET_ROWS) && ggml_metal_tensor_is_r32(nodes[j]->src[0]);
            }
            if (r32_mm) {
                continue;
            }
        }

        // pattern-specific checks (the sole validator for unsafe patterns)
        if (fusion.check && !fusion.check(&fusion, nodes, gf, node_idxs, idx, mode)) {
            continue;
        }

        // the compute phase has allocated tensors and can detect aliasing between
        // external sources and fused outputs; the optimizer phase cannot do this yet
        if (mode == GGML_METAL_FUSION_FULL &&
                !ggml_metal_fusion_check_memory_ranges(&fusion, nodes, n_ops)) {
            continue;
        }

        best = n_ops;
        res = &fusion;
    }

    *n_out = best;

    return res;
}

// collects the non-view node indices starting at raw index idx, at most GGML_METAL_FUSION_MAX; 0-element tensors are
// included so that empty graphs pack like their non-empty counterparts (see ggml_metal_fusion_filter_ops)
static int ggml_metal_fusion_collect(const ggml_cgraph * gf, int idx, int * idxs) {
    int n_idxs = 0;
    for (int i = idx; i < gf->n_nodes && n_idxs < GGML_METAL_FUSION_MAX; i++) {
        if (!ggml_op_is_empty(gf->nodes[i]->op)) {
            idxs[n_idxs++] = i;
        }
    }
    return n_idxs;
}

// true if a pattern of len nodes, matched at raw index idx near the end of a chained window, is the cut-short head of
// a longer one: the encoder matches from a window that starts at idx, so it would fuse the longer pattern
static bool ggml_metal_fusion_cut_short(const ggml_cgraph * gf, int idx, int len) {
    int idxs[GGML_METAL_FUSION_MAX];
    const int n_idxs = ggml_metal_fusion_collect(gf, idx, idxs);

    int len_own = 1;
    ggml_metal_fusion_next(gf, idxs, n_idxs, 0, GGML_METAL_FUSION_STRUCTURAL, &len_own);
    return len_own > len;
}

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused, chaining patterns back-to-back. matching runs on the same filtered (view
// transparent) node sequence that the compute phase uses, so the returned count is the raw index
// span from idx to the last matched node (intermediate views are packed along).
int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {
    // a view node cannot start a pattern - pack it alone
    if (ggml_op_is_empty(gf->nodes[idx]->op)) {
        return 1;
    }

    int idxs[GGML_METAL_FUSION_MAX];
    const int n_idxs = ggml_metal_fusion_collect(gf, idx, idxs);
    if (n_idxs == 0) {
        return 1;
    }

    int total = 0;
    int i_f = 0;

    while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {
        int len = 1;
        const ggml_metal_fusion * fusion = ggml_metal_fusion_next(gf, idxs, n_idxs, i_f, GGML_METAL_FUSION_STRUCTURAL, &len);
        // the packed raw span (views included) is capped too: a pattern that does not fit whole is not chained, so the
        // cap never splits it and lets the reorder place other nodes inside it
        if (!fusion || total + len > GGML_METAL_FUSION_MAX || idxs[i_f + len - 1] - idx + 1 > GGML_METAL_FUSION_MAX) {
            break;
        }
        if (i_f > 0 && n_idxs == GGML_METAL_FUSION_MAX && ggml_metal_fusion_cut_short(gf, idxs[i_f], len)) {
            break;
        }

        total += len;
        i_f += len;
    }

    if (i_f == 0) {
        return 1;
    }

    // map the matched non-empty nodes back to the raw index span (views are included)
    return std::min(GGML_METAL_FUSION_MAX, idxs[i_f - 1] - idx + 1);
}
