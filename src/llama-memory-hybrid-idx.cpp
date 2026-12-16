#include "llama-memory-hybrid-idx.h"
#include "llama-graph.h"

#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <numeric>
#include <cassert>
#include <cmath>
#include <iterator>
#include <stdexcept>
#include <type_traits>

//
// llama_memory_hybrid_idx
//

namespace {

// Private rows (see kpool_layout_update): kv_size/kpool for each sequence but the
// lowest, and only in a unified cache, since that's the only one that shares cells.
uint32_t kpool_n_priv(const llama_hparams & hparams, uint32_t kv_size, uint32_t n_seq_max, bool unified) {
    if (hparams.indexer_kpool == 0 || !unified || n_seq_max < 2) {
        return 0;
    }

    return (n_seq_max - 1) * (kv_size / hparams.indexer_kpool);
}

// Extra idx K streams for the private rows and the padded entries. Pools take at most
// n_pool_max rows and a ubatch pads at most min(kv_size/kpool + n_seq_max, n_pool_max).
uint32_t kpool_n_stream_spare(const llama_hparams & hparams, uint32_t kv_size, uint32_t n_seq_max, bool unified) {
    if (hparams.indexer_kpool == 0) {
        return 0;
    }

    const uint64_t n_cells    = (uint64_t) kv_size * (unified ? 1 : n_seq_max);
    const uint64_t n_pool_max = (uint64_t) (kv_size / hparams.indexer_kpool) * n_seq_max;
    const uint64_t n_pad_max  = std::min<uint64_t>(kv_size / hparams.indexer_kpool + n_seq_max, n_pool_max);
    const uint64_t n_rows     = n_pool_max + n_pad_max;

    const uint64_t n_spare = std::max<uint64_t>(kpool_n_priv(hparams, kv_size, n_seq_max, unified),
            n_rows > n_cells ? n_rows - n_cells : 0);

    return (uint32_t) ((n_spare + kv_size - 1) / kv_size);
}

}

llama_memory_hybrid_idx::llama_memory_hybrid_idx(
        const llama_model & model,
                     bool   no_alloc,
                            /* attn */
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                 uint32_t   kv_size,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
                            /* recurrent */
                ggml_type   type_r,
                ggml_type   type_s,
                 uint32_t   rs_size,
                            /* common */
                 uint32_t   n_seq_max,
                 uint32_t   n_rs_seq,
                     bool   offload,
                     bool   unified,
                            /* layer filters */
    const layer_filter_cb & filter_attn,
    const layer_filter_cb & filter_recr,
    const layer_filter_cb & filter_idx) :
    llama_memory_hybrid(
        model,
        no_alloc,
        type_k, type_v, v_trans, kv_size, n_swa, swa_type,
        type_r, type_s, rs_size,
        n_seq_max, n_rs_seq, offload, unified,
        filter_attn, filter_recr),
    hparams_idx(model.hparams),
    mem_idx(filter_idx == nullptr ? nullptr : [&] {
        // MQA with a single key head of indexer_head_size, as llama_kv_cache_dsa shapes its own
        std::fill(hparams_idx.n_head_kv_arr.begin(), hparams_idx.n_head_kv_arr.end(), 1);
        // a k-pool indexer caches its per-token rows and the pooled key side by side
        // (glm5-next: key | gate | pooled, qwen4exp: key | pooled)
        hparams_idx.n_embd_head_k_full = model.hparams.indexer_head_size * (model.hparams.indexer_kpool > 0 ? model.hparams.indexer_kpool_row : 1);

        // the cached indexer keys are raw, rotation happens after pooling at read time, so a
        // K-shift must not rotate them while the stream copies in the same update still apply
        hparams_idx.rope_type = LLAMA_ROPE_TYPE_NONE;

        // fool llama_kv_cache into thinking this is a MLA cache, so it won't cache V tensors
        hparams_idx.n_embd_head_k_mla_impl = model.hparams.indexer_head_size;
        hparams_idx.n_embd_head_v_mla_impl = model.hparams.indexer_head_size;

        LLAMA_LOG_INFO("%s: creating indexer KV cache, size = %u cells\n", __func__, kv_size);

        return new llama_kv_cache(
            model, no_alloc, hparams_idx, type_k, type_v, v_trans, offload, unified,
            kv_size, n_seq_max, n_swa, swa_type,
            nullptr, filter_idx, nullptr, nullptr, "idx_", false, kpool_n_stream_spare(model.hparams, kv_size, n_seq_max, unified));
    }()),
    n_kpool_priv(filter_idx == nullptr ? 0 : kpool_n_priv(model.hparams, kv_size, n_seq_max, unified)),
    n_kpool_spare(filter_idx == nullptr ? 0 : kv_size*kpool_n_stream_spare(model.hparams, kv_size, n_seq_max, unified)) {}

llama_memory_context_ptr llama_memory_hybrid_idx::init_batch(llama_batch_allocr & balloc, uint32_t n_ubatch, bool embd_all) {
    // note: repeats llama_memory_hybrid::init_batch, as the indexer needs the attention slot infos that the base context hides
    do {
        balloc.split_reset();

        // follow the recurrent pattern for creating the ubatch splits
        std::vector<llama_ubatch> ubatches;

        while (true) {
            llama_ubatch ubatch;

            if (embd_all) {
                // if all tokens are output, split by sequence
                ubatch = balloc.split_seq(n_ubatch);
            } else {
                // Use non-sequential split when KV cache is unified (needed for hellaswag/winogrande/multiple-choice)
                const bool unified = (get_mem_attn()->get_n_stream() == 1);

                // [TAG_RECURRENT_ROLLBACK_SPLITS]
                // the trailing (1 + n_rs_seq) tokens of each seq must stay in the same ubatch
                //   so that the rollback snapshots remain valid
                const uint32_t n_rs_seq = get_mem_recr()->n_rs_seq;

                if (unified && get_mem_recr()->rs_ragged) {
                    // sequences of different lengths share a ubatch (the attention cache takes any ubatch when unified)
                    ubatch = balloc.split_ragged(n_ubatch, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
                } else {
                    ubatch = balloc.split_equal(n_ubatch, !unified, n_rs_seq > 0 ? n_rs_seq + 1 : 0);
                }
            }

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        // prepare the recurrent batches first
        if (!get_mem_recr()->prepare(ubatches)) {
            // TODO: will the recurrent cache be in an undefined context at this point?
            LLAMA_LOG_ERROR("%s: failed to prepare recurrent ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // prepare the attention cache
        auto heads_attn = get_mem_attn()->prepare(ubatches);
        if (heads_attn.empty()) {
            LLAMA_LOG_ERROR("%s: failed to prepare attention ubatches\n", __func__);
            return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
        }

        // the indexer uses the attention cache's slot layout; a separate one can drift from it
        llama_kv_cache::slot_info_vec_t heads_idx;
        if (mem_idx) {
            heads_idx = heads_attn;
        }

        return std::make_unique<llama_memory_hybrid_idx_context>(
                this, std::move(heads_attn), std::move(heads_idx), std::move(ubatches));
    } while(false);

    return std::make_unique<llama_memory_hybrid_idx_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_full() {
    return std::make_unique<llama_memory_hybrid_idx_context>(this);
}

llama_memory_context_ptr llama_memory_hybrid_idx::init_update(llama_context * lctx, bool optimize) {
    return std::make_unique<llama_memory_hybrid_idx_context>(this, lctx, optimize);
}

void llama_memory_hybrid_idx::clear(bool data) {
    llama_memory_hybrid::clear(data);

    if (mem_idx) {
        mem_idx->clear(data);
        mem_idx_stale_set(-1, 0);
    }
}

// A pooled key is only valid while the grouping that produced it holds. Grouping is sequence relative,
// so an edit at p0 leaves every pool that ends before p0 alone.
void llama_memory_hybrid_idx::mem_idx_stale_set(llama_seq_id seq_id, llama_pos p0) {
    p0 = std::max<llama_pos>(p0, 0);

    if (seq_id < 0) {
        for (auto & p : mem_idx_stale) {
            p = std::min(p, p0);
        }

        return;
    }

    GGML_ASSERT(seq_id < (llama_seq_id) LLAMA_MAX_SEQ);

    mem_idx_stale[seq_id] = std::min(mem_idx_stale[seq_id], p0);
}

// An edit at or below the first position moves pos_min, which regroups the whole sequence.
llama_pos llama_memory_hybrid_idx::mem_idx_stale_pos(llama_seq_id seq_id, llama_pos p0) const {
    if (seq_id < 0 || p0 <= mem_idx->seq_pos_min(seq_id)) {
        return 0;
    }

    return p0;
}

bool llama_memory_hybrid_idx::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // same order as llama_memory_hybrid::seq_rm: the recurrent cache can refuse, so try it first
    if (!get_mem_recr()->seq_rm(seq_id, p0, p1)) {
        return false;
    }

    if (mem_idx) {
        const llama_pos stale = mem_idx_stale_pos(seq_id, p0);
        mem_idx->seq_rm(seq_id, p0, p1);
        mem_idx_stale_set(seq_id, stale);
    }

    return get_mem_attn()->seq_rm(seq_id, p0, p1);
}

bool llama_memory_hybrid_idx::tree_fix(llama_seq_id seq_id, const std::vector<llama_token> & tok, const std::vector<llama_pos> & pos) {
    if (mem_idx && !mem_idx->tree_fix(seq_id, tok, pos)) {
        return false;
    }
    return get_mem_attn()->tree_fix(seq_id, tok, pos);
}

bool llama_memory_hybrid_idx::tree_accept_check(llama_seq_id seq_id, const std::vector<bool> & keep, llama_pos pos_last) const {
    return get_mem_recr()->tree_accept_check(seq_id, keep, pos_last) &&
        (!mem_idx || mem_idx->tree_accept_check(seq_id, keep, pos_last)) &&
        get_mem_attn()->tree_accept_check(seq_id, keep, pos_last);
}

bool llama_memory_hybrid_idx::tree_accept(llama_seq_id seq_id, const std::vector<bool> & keep, llama_pos pos_last) {
    // every part is checked first, so that a failure leaves the memory as it was
    if (!tree_accept_check(seq_id, keep, pos_last)) {
        return false;
    }

    GGML_ASSERT(get_mem_recr()->tree_accept(seq_id, keep, pos_last));

    if (mem_idx) {
        GGML_ASSERT(mem_idx->tree_accept(seq_id, keep, pos_last));
        // the tree pooled along its paths, the layout groups the accepted path from its root on again
        int32_t n_keep = 0;
        for (const bool k : keep) {
            n_keep += k;
        }
        const llama_pos pos_root = pos_last - (n_keep - 1);
        mem_idx_stale_set(seq_id, mem_idx_stale_pos(seq_id, pos_root));
    }

    GGML_ASSERT(get_mem_attn()->tree_accept(seq_id, keep, pos_last));
    return true;
}

bool llama_memory_hybrid_idx::can_tree_accept() const {
    return llama_memory_hybrid::can_tree_accept() && (!mem_idx || mem_idx->can_tree_accept());
}

void llama_memory_hybrid_idx::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // only whole sequences are copied: the recurrent state ignores the range, and a shared cell holds a single pool grouping
    GGML_ASSERT(p0 <= 0 && p1 < 0 && "partial seq_cp is not supported");

    llama_memory_hybrid::seq_cp(seq_id_src, seq_id_dst, p0, p1);

    if (mem_idx) {
        mem_idx->seq_cp(seq_id_src, seq_id_dst, p0, p1);
        // a whole sequence copy gives the destination the source's pools, rep rows included: the source keeps its
        // pooled keys, the destination rebuilds its layout and re-pools into the same rows
        mem_idx_stale_set(seq_id_dst, 0);
    }
}

void llama_memory_hybrid_idx::seq_keep(llama_seq_id seq_id) {
    llama_memory_hybrid::seq_keep(seq_id);

    if (mem_idx) {
        mem_idx->seq_keep(seq_id);
        // every other sequence loses its cells, so their layouts must rebuild
        mem_idx_stale_set(-1, 0);
    }
}

void llama_memory_hybrid_idx::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    llama_memory_hybrid::seq_add(seq_id, p0, p1, shift);

    if (mem_idx) {
        // a negative shift moves the cells below p0, so they regroup as well
        const llama_pos stale = mem_idx_stale_pos(seq_id, shift < 0 ? p0 + shift : p0);
        mem_idx->seq_add(seq_id, p0, p1, shift);
        mem_idx_stale_set(seq_id, stale);
    }
}

void llama_memory_hybrid_idx::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    llama_memory_hybrid::seq_div(seq_id, p0, p1, d);

    if (mem_idx) {
        mem_idx->seq_div(seq_id, p0, p1, d);
        mem_idx_stale_set(seq_id, 0);
    }
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_hybrid_idx::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> mb = llama_memory_hybrid::memory_breakdown();

    if (mem_idx) {
        for (const auto & buft_size : mem_idx->memory_breakdown()) {
            mb[buft_size.first] += buft_size.second;
        }
    }

    return mb;
}

void llama_memory_hybrid_idx::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    llama_memory_hybrid::state_write(io, seq_id, flags);

    // [TAG_HYBRID_IDX_STATE] the indexer section goes last, so it is a pure suffix: an old reader stops early instead of misparsing it
    if (mem_idx) {
        mem_idx->state_write(io, seq_id, flags);
    }
}

void llama_memory_hybrid_idx::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    // note: repeats llama_memory_hybrid::state_read
    // the indexer needs the attention cache's cells, and a half-failed restore must leave all three caches alike

    // [TAG_HYBRID_IDX_SINFO]
    // the indexer restore adopts the attention cache's layout instead of searching for cells of its own
    // two find_slot calls agree only while both caches see the same occupancy, which a restore cannot promise
    llama_kv_cache::slot_info_vec_t sinfos_attn;

    try {
        // the indexer cache has the SWA type of the attention cache, so both read the same partial state
        get_mem_attn()->state_read_sinfo(io, seq_id, flags, mem_idx ? &sinfos_attn : nullptr, nullptr);

        get_mem_recr()->state_read(io, seq_id, flags);

        // [TAG_HYBRID_IDX_STATE] must mirror the write order in state_write
        if (mem_idx) {
            mem_idx->state_read_sinfo(io, seq_id, flags, nullptr, &sinfos_attn);
            // a restore that rewrites cells does it behind the pool layout's back
            if (!sinfos_attn.empty()) {
                mem_idx_stale_set(seq_id, 0);
            }
        }

    } catch (...) {
        // a half-restored context is the one state the indexer cannot fix by itself: attention holds new cells, the indexer old ones
        // drop what was being restored from all of them, which is a state they do agree on.
        state_drop(seq_id);

        throw;
    }
}

void llama_memory_hybrid_idx::state_drop(llama_seq_id seq_id) {
    // dropped directly, not via seq_rm: the recurrent cache may refuse it and then only the other two get cleared
    if (seq_id < 0) {
        clear(true);

        return;
    }

    get_mem_attn()->state_clear(seq_id);
    get_mem_recr()->seq_rm(seq_id, -1, -1);

    if (mem_idx) {
        mem_idx->state_clear(seq_id);
        mem_idx_stale_set(seq_id, 0);
    }
}

llama_kv_cache * llama_memory_hybrid_idx::get_mem_idx() const {
    return mem_idx.get();
}

//
// llama_memory_hybrid_idx_context
//

// streams in each ubatch's slot info, matching get_k/get_v's `ns`
static std::vector<uint32_t> llama_memory_hybrid_idx_ns(const llama_kv_cache::slot_info_vec_t & sinfos) {
    std::vector<uint32_t> res;
    res.reserve(sinfos.size());

    for (const auto & sinfo : sinfos) {
        res.push_back(sinfo.s1 - sinfo.s0 + 1);
    }

    return res;
}

// Which cells of a sequence make up which pool, for the whole cache.
struct llama_memory_hybrid_idx::kpool_layout {
    struct seq {
        llama_pos pos_min = 0;
        uint32_t  strm    = 0; // Stream holding this sequence's cells
        std::vector<std::pair<llama_pos, uint32_t>> cells; // Position and stream local cell pairs, sorted by position.
        std::vector<uint32_t> pools;

        // idx K row of each pooled key
        std::vector<int64_t> rows;

        // rows after the last good ubatch; a pool that moves re-pools
        mutable std::vector<int64_t> rows_built;

        // Where the pool scan stopped, so an append resumes instead of starting over.
        size_t j_next = 0;
    };

    std::array<seq, LLAMA_MAX_SEQ> seqs;

    uint32_t n_pool_real = 0;

    // first (seq, pool) on each rep in this update, valid if own_gen == gen
    std::vector<std::pair<llama_seq_id, uint32_t>> own;
    std::vector<uint32_t> own_gen;
    uint32_t gen = 0;
};

// Which pools of the layout the current ubatch must re-pool, in the layout's pool order.
struct llama_memory_hybrid_idx_context::kpool_state {
    std::vector<uint32_t> is_new;
    std::vector<uint32_t> rep_gen; // per global cell, the generation that last marked a pool with that rep
    uint32_t generation = 0;

    uint32_t n_pool_real = 0;
    uint32_t n_pool_ub   = 0; // pools of the ubatch's sequences, the only ones the indexer scores
    uint32_t n_pool_seq_max = 0; // the most pools one token can see: its sequence's, with that sequence's tree pools
    uint32_t n_new       = 0;
    uint32_t n_new_g     = 1; // graph size of the new pool list, stable across decode steps
    uint32_t n_pool_g    = 64; // the graphs' pool count: n_pool_ub padded, further for decode-size ubatches (kpool_pad)

    // tree verify (llama_ubatch::is_tree, a tree per sequence, order mode): the layout holds the cells before the trees,
    // and a tree's own pools end at its tokens, pooled along their paths. each is new, its pooled key lives in the row of
    // its last member, and only the descendants of that member see it
    struct tree_pool {
        int32_t               tok       = 0; // ubatch index of the last member
        llama_seq_id          seq       = 0;
        std::vector<uint32_t> members;       // stream local cells, oldest first
        llama_pos             pos_first = 0; // position of the first member
        int64_t               row       = 0; // the last member's cell
    };
    bool                   tree = false;
    std::vector<tree_pool> tree_pools;
    std::vector<int64_t>   tree_rank;    // per ubatch token, its rank along its path (the cells before the tree, then its depth)
    std::vector<int32_t>   tree_pool_of; // per ubatch token, the tree pool ending at it or -1
    std::vector<uint32_t>  tree_cell;    // per ubatch token, its stream local cell
};

namespace {

// The last padded pool is always unused.
uint32_t kpool_pad_base(uint32_t n_pool) {
    return std::max<uint32_t>(64u, GGML_PAD(n_pool + 1, 64u));
}

// The pool count of the decode-size graphs. Each change of it rebuilt every cached graph (2.5-4.5 ms each for
// Qwen4-35B-A3B's tree verify on an M5 Ultra), and the count of a ubatch is the sum over its sequences, which moves
// every few steps with many of them. So it pads to steps of at least LLAMA_KPOOL_PAD_STEP pools (default 256), growing
// like the pad of n_kv to the first power of two that reaches 1/16 of the pools (under 1/8 of them padded), and to
// at least the picks of a token plus one (LLAMA_KPOOL_PAD_MIN, 0 for none), so that the picks and the length of the
// cell lists stay the same at any cache size below that. The indexer scores the padded pools as -inf, the lists hold
// -1 for the dead picks and the attention skips their blocks: on an M5 Ultra no change of the verify's GPU time at 1
// and 8 sequences. Never past the base pad of the pools the cache can hold.
uint32_t kpool_pad(uint32_t n_pool, uint32_t n_pool_max, uint32_t n_top) {
    static const uint32_t step_min = [] {
        const char * e = getenv("LLAMA_KPOOL_PAD_STEP");
        return e ? std::max(64u, (uint32_t) GGML_PAD(std::max(0, atoi(e)), 64)) : 256u;
    }();
    static const int32_t pmin_env = [] {
        const char * e = getenv("LLAMA_KPOOL_PAD_MIN");
        return e ? std::max(0, atoi(e)) : -1;
    }();

    uint32_t step = step_min;
    while ((step & (step - 1)) == 0 && step < (n_pool + 1)/16) {
        step *= 2;
    }

    const uint32_t pmin = pmin_env >= 0 ? (uint32_t) pmin_env : n_top + 1;

    const uint32_t base = kpool_pad_base(n_pool);

    return std::max(base, std::min(std::max((uint32_t) GGML_PAD(pmin, 64), GGML_PAD(n_pool + 1, step)), kpool_pad_base(n_pool_max)));
}

// Rank of (pos, cell) in a sequence's cells sorted by position then cell, or -1 when absent.
// In order mode the rank alone places a token: cells sharing a position (M-RoPE images) have distinct ranks.
int64_t kpool_rank(const std::vector<std::pair<llama_pos, uint32_t>> & cells, llama_pos pos, uint32_t cell) {
    auto it = std::lower_bound(cells.begin(), cells.end(), std::make_pair(pos, cell));
    return it != cells.end() && it->second == cell && it->first == pos ? it - cells.begin() : -1;
}

}

llama_memory_hybrid_idx::~llama_memory_hybrid_idx() = default;

const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_get() const {
    GGML_ASSERT(kpool_lay != nullptr);

    return *kpool_lay;
}

// Pools follow cell rank (or position from the first cell), so appends keep the layout and
// edits regroup it (mem_idx_stale). Ranks keep every live cell in a pool or the tail, gaps or not.
// A pooled key lives in its last member's row (the rep). When two sequences end different pools on
// the same rep, the lowest one keeps the row and the other gets a private row past the cells.
const llama_memory_hybrid_idx::kpool_layout & llama_memory_hybrid_idx::kpool_layout_update(const std::array<llama_pos, LLAMA_MAX_SEQ> * pos_end) {
    GGML_ASSERT(mem_idx != nullptr);

    if (!kpool_lay) {
        kpool_lay = std::make_unique<kpool_layout>();
    }

    auto & lay = *kpool_lay;

    const uint32_t kpool       = get_kpool();
    const uint32_t n_stream_kv = mem_idx->get_n_stream();
    const bool     unified     = n_stream_kv == 1;

    lay.n_pool_real = 0;

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];

        // a non unified cache gives each sequence its own stream, with stream local cell indices
        if (!unified && s >= (llama_seq_id) n_stream_kv) {
            sq = kpool_layout::seq();
            continue;
        }

        const auto & cells = mem_idx->get_cells(unified ? 0 : s);
        const auto & sp    = cells.seq_pos_get(s);

        // the cells before pos_end[s]: a tree verify ubatch stays out
        const llama_pos lim     = pos_end ? (*pos_end)[s] : POS_CLEAN;
        const auto      sp_end  = lim == POS_CLEAN ? sp.end() : sp.lower_bound(std::make_pair(lim, uint32_t(0)));
        const size_t    sp_size = sp.size() - (size_t) std::distance(sp_end, sp.end());
        const bool      sp_none = sp_size == 0;

        sq.strm = unified ? 0 : mem_idx->get_stream(s);

        // an append (POS_CLEAN) or an edit after pos_min keeps every cell and pool before the stale position
        // speculative decoding edits the end of the sequence on each rejected draft, a full rebuild there costs O(n_ctx) per step
        const llama_pos stale = mem_idx_stale[s];
        bool keep = !sq.cells.empty() && !sp_none && sq.pos_min == sp.begin()->first && stale > sq.pos_min;
        if (keep) {
            if (stale != POS_CLEAN) {
                const auto cut = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(stale, uint32_t(0)));
                sq.cells.erase(cut, sq.cells.end());
                while (!sq.pools.empty() && sq.pools.back() + kpool > sq.cells.size()) {
                    sq.pools.pop_back();
                }
                sq.j_next = sq.pools.empty() ? 0 : sq.pools.back() + kpool;
            }
            auto it = stale == POS_CLEAN ? sp.upper_bound(sq.cells.back()) : sp.lower_bound(std::make_pair(stale, uint32_t(0)));
            for (; it != sp.end() && it->first < lim; ++it) {
                sq.cells.push_back(*it);
            }
            keep = sq.cells.size() == sp_size;
        }

        // a new sequence, an edit at or before pos_min, or cells that do not match: group the whole sequence again
        if (!keep) {
            sq.cells.assign(sp.begin(), sp_end);
            sq.pools.clear();
            sq.j_next  = 0;
            sq.pos_min = sp_none ? 0 : sp.begin()->first;
        }

        // Pools start at the first valid token
        size_t j = sq.j_next;
        if (hparams_idx.indexer_kpool_by_order) {
            // consecutive cells, whatever the positions
            for (; j + kpool <= sq.cells.size(); j += kpool) {
                sq.pools.push_back((uint32_t) j);
            }
        } else {
            while (j + kpool <= sq.cells.size()) {
                const llama_pos p0 = sq.cells[j].first;
                if ((p0 - sq.pos_min) % (llama_pos) kpool != 0) {
                    ++j;
                    continue;
                }
                bool ok = true;
                for (uint32_t k = 1; k < kpool; ++k) {
                    if (sq.cells[j + k].first != p0 + (llama_pos) k) {
                        ok = false;
                        break;
                    }
                }
                if (ok) {
                    sq.pools.push_back((uint32_t) j);
                    j += kpool;
                } else {
                    ++j;
                }
            }
        }
        sq.j_next = j;

        lay.n_pool_real += (uint32_t) sq.pools.size();
    }

    // assign rows, lowest sequence first so it owns the rep
    const uint32_t kv_size = mem_idx->get_size();
    const int64_t  n_cells = (int64_t) kv_size*n_stream_kv;
    const uint32_t n_pps   = kv_size / kpool; // private rows per sequence

    if (++lay.gen == 0) {
        std::fill(lay.own_gen.begin(), lay.own_gen.end(), 0);
        lay.gen = 1;
    }
    lay.own.resize(n_cells);
    lay.own_gen.resize(n_cells, 0);

    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        auto & sq = lay.seqs[s];
        sq.rows.resize(sq.pools.size());

        for (size_t k = 0; k < sq.pools.size(); ++k) {
            const uint32_t j   = sq.pools[k];
            const int64_t  rep = (int64_t) sq.strm*kv_size + sq.cells[j + kpool - 1].second;

            if (lay.own_gen[rep] != lay.gen) {
                lay.own_gen[rep] = lay.gen;
                lay.own[rep]     = { s, j };
                sq.rows[k]       = rep;
                continue;
            }

            const auto &   so = lay.seqs[lay.own[rep].first];
            const uint32_t jo = lay.own[rep].second;

            bool same = true;
            for (uint32_t m = 0; m < kpool && same; ++m) {
                same = so.cells[jo + m].second == sq.cells[j + m].second;
            }

            if (same) {
                sq.rows[k] = rep;
                continue;
            }

            // the owner is a lower sequence, so s >= 1
            const int64_t row = n_cells + (int64_t) (s - 1)*n_pps + (int64_t) k;
            GGML_ASSERT(k < n_pps && row < n_cells + (int64_t) n_kpool_priv);
            sq.rows[k] = row;
        }
    }

    return lay;
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_status status) :
    llama_memory_hybrid_context(status) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(llama_memory_hybrid_idx * mem) :
    llama_memory_hybrid_context(mem),
    mem(mem),
    // graph reservation walks a full context, and qwen4exp builds the sparse attention only when this is set
    // without it the reserved worst case is the dense graph, so ggml-alloc must grow the buffer on the first decode
    ns_ubatch(mem->get_mem_idx() == nullptr ?
        std::vector<uint32_t>() : std::vector<uint32_t>{ mem->get_mem_idx()->get_n_stream() }),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx())) {
    if (kpool_track()) {
        // the reserve takes the largest pool count whatever the layout holds, so it only builds a layout when there is none:
        // a re-plan in the middle of a decode (a new graph shape) would otherwise group the cells of a tree verify, which
        // apply() keeps out of the layout, and set_input_kpool() would then find more pools than kpool_build_state() counted
        if (!mem->kpool_layout_ready()) {
            mem->kpool_layout_update();
        }
        auto st = kpool_build_sizes();
        const auto * idx = mem->get_mem_idx();
        const uint64_t n_pool_max = uint64_t(idx->get_size() / mem->get_kpool()) * idx->get_n_seq_max();
        GGML_ASSERT(n_pool_max <= UINT32_MAX - 64);
        st.n_pool_real = std::max(st.n_pool_real, uint32_t(n_pool_max));
        st.n_pool_ub   = st.n_pool_real;
        // never a dense step (qwen4exp), whose graph lacks the indexer: the reserve sizes the buffers for the larger graph,
        // and the fused-op probes look for the indexer nodes in it
        st.n_pool_seq_max = UINT32_MAX;
        // the largest graph pool count: a decode-size ubatch pads its count up to this (kpool_pad)
        st.n_pool_g    = kpool_pad_base(st.n_pool_ub);
        st.n_new   = st.n_pool_real;
        st.n_new_g = std::max(st.n_new, 1u);
        kpool_st = std::make_unique<kpool_state>(std::move(st));
        i_kpool  = 0;
    }
}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                  llama_context * lctx,
                           bool   optimize) :
    llama_memory_hybrid_context(mem, lctx, optimize),
    mem(mem),
    // update() applies a pending cross-stream seq_cp, else the copy keeps stale indexer keys
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        mem->get_mem_idx()->init_update(lctx, optimize)) {}

llama_memory_hybrid_idx_context::llama_memory_hybrid_idx_context(
        llama_memory_hybrid_idx * mem,
                slot_info_vec_t   sinfos_attn,
                slot_info_vec_t   sinfos_idx,
      std::vector<llama_ubatch>   ubatches) :
    // note: the base copies the ubatches; ctx_idx gets a copy of its own
    llama_memory_hybrid_context(mem, std::move(sinfos_attn), ubatches),
    mem(mem),
    ns_ubatch(llama_memory_hybrid_idx_ns(sinfos_idx)),
    sinfos_kpool(mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && mem->get_kpool_by_order() ? sinfos_idx : slot_info_vec_t()),
    ctx_idx(mem->get_mem_idx() == nullptr ? nullptr :
        new llama_kv_cache_context(mem->get_mem_idx(), std::move(sinfos_idx), ubatches)) {
    // Sequence edits force the touched positions to re-pool.
    mem_idx_stale_batch = mem->mem_idx_stale_get();
}

llama_memory_hybrid_idx_context::~llama_memory_hybrid_idx_context() = default;

bool llama_memory_hybrid_idx_context::next() {
    // Clear only after a successful ubatch.
    if (i_cur == 0 && mem != nullptr) {
        mem->mem_idx_stale_clear();
    }

    // the ubatch wrote its pooled rows
    if (kpool_track() && kpool_st && i_kpool == i_cur) {
        for (const auto & sq : mem->kpool_layout_get().seqs) {
            sq.rows_built = sq.rows;
        }
    }

    if (ctx_idx) {
        ctx_idx->next();
    }

    ++i_cur;

    return llama_memory_hybrid_context::next();
}

bool llama_memory_hybrid_idx_context::apply() {
    bool res = llama_memory_hybrid_context::apply();

    if (ctx_idx) {
        res = res & ctx_idx->apply();
    }

    // Extend the pool layout with this ubatch's cells, then pick what it must re-pool.
    if (res && kpool_track()) {
        const llama_ubatch & ub = get_ubatch();
        if (ub.is_tree()) {
            // a tree stays out of the layout, kpool_build_state pools it along its paths
            std::array<llama_pos, LLAMA_MAX_SEQ> pos_end;
            pos_end.fill(llama_memory_hybrid_idx::POS_CLEAN);
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                const llama_seq_id s = ub.seq_id[i][0];
                pos_end[s] = std::min(pos_end[s], ub.pos[i]);
            }
            mem->kpool_layout_update(&pos_end);
        } else {
            mem->kpool_layout_update();
        }
        if (!kpool_st) {
            kpool_st = std::make_unique<kpool_state>();
        }
        kpool_build_state(get_ubatch());
        i_kpool  = i_cur;
    }

    return res;
}

bool llama_memory_hybrid_idx_context::kpool_track() const {
    // Derived from mem instead of being cached.
    return mem != nullptr && mem->get_mem_idx() != nullptr && mem->get_kpool() > 0 && !ns_ubatch.empty();
}

const llama_kv_cache_context * llama_memory_hybrid_idx_context::get_idx() const {
    return static_cast<const llama_kv_cache_context *>(ctx_idx.get());
}

uint32_t llama_memory_hybrid_idx_context::get_n_stream() const {
    GGML_ASSERT(i_cur < ns_ubatch.size());

    return ns_ubatch[i_cur];
}

llama_memory_hybrid_idx_context::kpool_access::kpool_access(ggml_context * ctx, ggml_tensor * k, int64_t n_embd) : ctx(ctx) {
    // rows are the per-token part (glm5-next: key | gate, qwen4exp: key), then the pooled key
    const int64_t n_tok = k->ne[0] - n_embd;
    GGML_ASSERT(n_tok > 0 && n_tok % n_embd == 0);

    const int64_t n_cells = k->ne[1]*k->ne[2];

    // Pool indices can refer to other streams. Revisit these full-storage views if that changes:
    // https://github.com/ggml-org/llama.cpp/pull/27773#discussion_r4130905603
    key_gate = ggml_view_2d(ctx, k, n_tok,  n_cells, k->nb[1], 0);
    pooled   = ggml_view_2d(ctx, k, n_embd, n_cells, k->nb[1], ggml_row_size(k->type, n_tok));
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_key_gate(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, key_gate, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_key(ggml_tensor * values, ggml_tensor * idxs) const {
    GGML_ASSERT(values->ne[0] == key_gate->ne[0]);
    return ggml_set_rows(ctx, key_gate, ggml_reshape_2d(ctx, values, values->ne[0], ggml_nelements(values)/values->ne[0]), idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::scatter_pooled(ggml_tensor * values, ggml_tensor * idxs) const {
    return ggml_set_rows(ctx, pooled, values, idxs);
}

ggml_tensor * llama_memory_hybrid_idx_context::kpool_access::gather_pooled(ggml_tensor * idxs) const {
    return ggml_get_rows(ctx, pooled, idxs);
}

llama_memory_hybrid_idx_context::kpool_access llama_memory_hybrid_idx_context::get_kpool_access(
        ggml_context * ctx, int32_t il, int64_t n_embd) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);

    return kpool_access(ctx, mem->get_mem_idx()->get_k_storage(il), n_embd);
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_seq_max() const {
    return kpool_cur().n_pool_seq_max;
}

// k-pool DSA indexer (glm5-next, qwen4exp QSA)

// Sizes only, used by the full cache context so get_n_kpool() works during graph reserve.
llama_memory_hybrid_idx_context::kpool_state llama_memory_hybrid_idx_context::kpool_build_sizes() const {
    const auto & lay = mem->kpool_layout_get();

    kpool_state st;
    st.n_pool_real = lay.n_pool_real;
    st.n_pool_g    = kpool_pad_base(st.n_pool_ub);

    return st;
}

// Which pools this ubatch must re-pool.
// Pool cache lifecycle:
// 1. cpy_k writes each token's key | gate into its idx cache row, pooled slot are zeroed (qwen4exp: scatter_key writes the
//    key only, the slot keeps what it held).
// 2. This marks the pools the ubatch touches or completes as new, during decode that's one pool every kpool tokens, zero elsewise.
// 3. The graph pools only the new pools and set_rows each result into the pooled slot of the pool's last member row.
// 4. All pools are gathered in one get_rows via pool_cells, fresh ones just written, older ones from whatever batch last wrote them.
// A seq_* edit regroups the pools from the edited position on, so it stales them and the first ubatch of the next batch
// rebuilds them from the still-valid key | gate rows, rewriting the (possibly different) rep rows.
// Orphaned pooled slots are never cleared, a slot is only ever read through pool_cells, which follows the current grouping.
void llama_memory_hybrid_idx_context::kpool_build_state(const llama_ubatch & ubatch) {
    const auto & lay = mem->kpool_layout_get();
    auto & st = *kpool_st;

    const auto *   idx     = mem->get_mem_idx();
    const uint32_t kv_size = idx->get_size();
    const uint32_t kpool   = mem->get_kpool();

    st.n_pool_real = lay.n_pool_real;
    st.n_new       = 0;
    if (++st.generation == 0) {
        std::fill(st.is_new.begin(),  st.is_new.end(),  0);
        std::fill(st.rep_gen.begin(), st.rep_gen.end(), 0);
        st.generation = 1;
    }
    st.is_new.resize(lay.n_pool_real, 0);
    st.rep_gen.resize(mem->get_kpool_n_rows(), 0);

    std::array<uint32_t, LLAMA_MAX_SEQ> pool_start;

    // mark each row once: sequences with the same pool read one row, so scatter rows stay unique
    auto mark = [&](llama_seq_id s, size_t k) {
        const size_t row = (size_t) lay.seqs[s].rows[k];
        if (st.rep_gen[row] != st.generation) {
            st.rep_gen[row] = st.generation;
            st.is_new[pool_start[s] + k] = st.generation;
            ++st.n_new;
        }
    };

    uint32_t ip = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        pool_start[s] = ip;
        ip += (uint32_t) sq.pools.size();

        // A pool that moved rows has to fill the new one. next() commits the rows,
        // so a failed ubatch leaves them for the retry.
        for (size_t k = 0; k < std::min(sq.rows.size(), sq.rows_built.size()); ++k) {
            if (sq.rows[k] != sq.rows_built[k]) {
                mark(s, k);
            }
        }

        // A sequence edit invalidates only pools ending after the edited position.
        const llama_pos stale_from = i_cur == 0 ?
            mem_idx_stale_batch[s] : llama_memory_hybrid_idx::POS_CLEAN;
        if (stale_from == llama_memory_hybrid_idx::POS_CLEAN) {
            continue;
        }

        auto first = std::lower_bound(sq.pools.begin(), sq.pools.end(), stale_from,
                [&](uint32_t j, llama_pos p) { return sq.cells[j + kpool - 1].first < p; });
        for (auto it = first; it != sq.pools.end(); ++it) {
            mark(s, it - sq.pools.begin());
        }
    }
    GGML_ASSERT(ip == st.is_new.size());

    // the indexer scores only the pools of the ubatch's sequences
    st.n_pool_ub = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        st.n_pool_ub += (uint32_t) lay.seqs[ubatch.seq_id_unq[i]].pools.size();
    }

    // in order mode a token's cell gives its rank, and the rank its pool: positions cannot, as an image shares one
    const bool by_order = mem->get_kpool_by_order();
    const auto *   sinfo = by_order ? &sinfos_kpool[i_cur] : nullptr;
    const uint32_t n_tps = by_order ? (uint32_t) sinfo->size() : 0;

    st.tree = ubatch.is_tree();
    st.tree_pools.clear();
    if (st.tree) {
        GGML_ASSERT(by_order && "tree verify: k-pools in order mode");

        const uint32_t nt = ubatch.n_tokens;

        st.tree_rank   .assign(nt, 0);
        st.tree_pool_of.assign(nt, -1);
        st.tree_cell   .assign(nt, 0);

        // the rank of a root is the count of its seq's cells before the tree, in the layout
        for (uint32_t i = 0; i < nt; ++i) {
            GGML_ASSERT(ubatch.n_seq_id[i] == 1);
            const llama_seq_id s = ubatch.seq_id[i][0];
            st.tree_cell[i] = sinfo->idxs[i / n_tps][i % n_tps];
            const int32_t p = ubatch.tree_parent[i];
            GGML_ASSERT(p < 0 || ubatch.seq_id[p][0] == s);
            st.tree_rank[i] = p >= 0 ? st.tree_rank[p] + 1 : (int64_t) lay.seqs[s].cells.size();
        }

        for (uint32_t i = 0; i < nt; ++i) {
            // the tree on the device: any row may end a pool, the graph masks the ones that do not
            if (!(ubatch.tree_dev && !(llama_tree_dev_off() & 64)) && (st.tree_rank[i] + 1) % kpool != 0) {
                continue;
            }
            const llama_seq_id s  = ubatch.seq_id[i][0];
            const auto &       sq = lay.seqs[s];
            const int64_t      r0 = (int64_t) sq.cells.size();

            kpool_state::tree_pool tp;
            tp.tok = (int32_t) i;
            tp.seq = s;
            tp.row = (int64_t) sq.strm*kv_size + st.tree_cell[i];
            tp.members.resize(kpool);
            // walk back kpool members: the path to the root, then the layout's last cells
            int32_t e = (int32_t) i;
            int64_t j = r0;
            for (int32_t m = (int32_t) kpool - 1; m >= 0; --m) {
                if (e >= 0) {
                    tp.members[m] = st.tree_cell[e];
                    tp.pos_first  = ubatch.pos[e];
                    e = ubatch.tree_parent[e];
                } else {
                    --j;
                    GGML_ASSERT(j >= 0);
                    tp.members[m] = sq.cells[j].second;
                    tp.pos_first  = sq.cells[j].first;
                }
            }
            st.tree_pool_of[i] = (int32_t) st.tree_pools.size();
            st.tree_pools.push_back(std::move(tp));
            ++st.n_new;
        }
    }

    for (uint32_t i = 0; i < ubatch.n_tokens && !st.tree; ++i) {
        const llama_pos p = ubatch.pos[i];
        for (int32_t k = 0; k < ubatch.n_seq_id[i]; ++k) {
            const llama_seq_id s = ubatch.seq_id[i][k];
            const auto & sq = lay.seqs[s];
            if (by_order) {
                const int64_t r = kpool_rank(sq.cells, p, sinfo->idxs[i / n_tps][i % n_tps]);
                GGML_ASSERT(r >= 0);
                if ((size_t) r / kpool < sq.pools.size()) {
                    mark(s, (size_t) r / kpool);
                }
                continue;
            }
            auto it = std::upper_bound(sq.pools.begin(), sq.pools.end(), p,
                    [&](llama_pos pos, uint32_t j) { return pos < sq.cells[j].first; });
            if (it == sq.pools.begin()) {
                continue;
            }
            --it;
            if (p <= sq.cells[*it + kpool - 1].first) {
                mark(s, it - sq.pools.begin());
            }
        }
    }

    st.n_pool_ub += (uint32_t) st.tree_pools.size();

    // a token sees the pools of its own sequence only, the tree's among them
    st.n_pool_seq_max = 0;
    for (uint32_t i = 0; i < ubatch.n_seqs_unq; ++i) {
        const llama_seq_id s = ubatch.seq_id_unq[i];
        const uint32_t n_tree = (uint32_t) std::count_if(st.tree_pools.begin(), st.tree_pools.end(),
                [s](const kpool_state::tree_pool & tp) { return tp.seq == s; });
        st.n_pool_seq_max = std::max(st.n_pool_seq_max, (uint32_t) lay.seqs[s].pools.size() + n_tree);
    }

    // a ubatch touches at most t_s/kpool + 1 pools per sequence, pad to that bound so the graph keeps its shape
    // as the count moves; reserve sizes the list for every pool the cache can hold, so never pad past n_pool_max
    // a tree ends at most a pool per token, after the pools its accepted predecessor re-pools
    const uint32_t n_pool_max = kv_size / kpool * idx->get_n_seq_max();
    const uint32_t bound = ubatch.n_tokens/kpool + ubatch.n_seqs_unq + (st.tree ? ubatch.n_tokens + ubatch.n_seqs_unq : 0);
    st.n_new_g = std::max({st.n_new, 1u, std::min({bound, kpool_pad_base(st.n_pool_real) - 1, n_pool_max})});

    // the decode-size ubatches, whose graphs the context caches, pad the pool count further (kpool_pad); a prompt's
    // dense selection grows with the picks, and a prompt-size graph is built anew at each ubatch anyway
    const bool small = ubatch.n_tokens <= 8*ubatch.n_seqs_unq && ubatch.n_tokens <= 64;
    st.n_pool_g = small ? kpool_pad(st.n_pool_ub, n_pool_max, mem->get_kpool_top()) : kpool_pad_base(st.n_pool_ub);
}

const llama_memory_hybrid_idx_context::kpool_state & llama_memory_hybrid_idx_context::kpool_cur() const {
    GGML_ASSERT(kpool_st != nullptr && i_kpool == i_cur && "k-pool state read before apply()");

    return *kpool_st;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool() const {
    return kpool_cur().n_pool_g;
}

uint32_t llama_memory_hybrid_idx_context::get_n_kpool_new() const {
    return kpool_cur().n_new_g;
}

void llama_memory_hybrid_idx_context::set_input_kpool(ggml_tensor * pool_cells, ggml_tensor * pool_idxs, ggml_tensor * pool_mask, ggml_tensor * tail_idxs,
        ggml_tensor * sel_mask, ggml_tensor * new_pool_idxs, ggml_tensor * new_pool_rep,
        const llama_ubatch * ubatch, ggml_tensor * new_pool_pos, uint32_t n_kv_graph, ggml_tensor * dense_top_k,
        ggml_tensor * tree_aux) const {
    GGML_ASSERT(mem != nullptr && mem->get_mem_idx() != nullptr);
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_cells->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_idxs->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(pool_mask->buffer));
    GGML_ASSERT(ggml_backend_buffer_is_host(tail_idxs->buffer));

    const uint32_t kpool = mem->get_kpool();
    // the sentinel: the n_kv of the graph's lists (the whole cache with kv_view_all)
    const uint32_t n_kv  = n_kv_graph > 0 ? n_kv_graph : get_idx()->get_n_kv();
    GGML_ASSERT(n_kv >= get_idx()->get_n_kv());

    const auto & st  = kpool_cur();
    const auto & lay = mem->kpool_layout_get();

    const uint32_t n_tokens = ubatch->n_tokens;
    const uint32_t n_pool   = (uint32_t) pool_cells->ne[0];
    const uint32_t n_new    = st.n_new;
    // the graph always pools at least one entry, padded to a stable bound, see kpool_build_state
    const uint32_t n_new_g  = st.n_new_g;

    const bool by_order = mem->get_kpool_by_order();

    GGML_ASSERT(n_pool == st.n_pool_g && n_pool >= kpool_pad_base(st.n_pool_ub));
    GGML_ASSERT(st.is_new.size() == st.n_pool_real);
    GGML_ASSERT(pool_mask->ne[0] == (int64_t) n_pool && pool_mask->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(tail_idxs->ne[0] == (int64_t) kpool - 1 && tail_idxs->ne[1] == (int64_t) n_tokens);
    GGML_ASSERT(pool_idxs->ne[0] == (int64_t) kpool && pool_idxs->ne[1] == (int64_t) n_pool);
    GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_idxs->buffer));
    GGML_ASSERT(ggml_nelements(new_pool_idxs) == (int64_t) kpool*n_new_g);
    // the graph always scatters the fresh pooled keys back into the cache, see build_qsa_sel
    GGML_ASSERT(new_pool_rep != nullptr && ggml_backend_buffer_is_host(new_pool_rep->buffer));
    GGML_ASSERT(new_pool_rep->ne[0] == (int64_t) n_new_g);
    if (new_pool_pos != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(new_pool_pos->buffer));
        GGML_ASSERT(new_pool_pos->ne[0] == 4*(int64_t) n_new_g);
    }

    const uint32_t kv_size = mem->get_mem_idx()->get_size();

    auto gcell = [&](const llama_memory_hybrid_idx::kpool_layout::seq & sq, uint32_t cell) {
        return (int64_t) sq.strm*kv_size + cell;
    };

    // Sequences present in this ubatch, only their pools are scored.
    std::vector<uint8_t> seq_in_ub(LLAMA_MAX_SEQ, 0);
    for (uint32_t i = 0; i < n_tokens; ++i) {
        for (int32_t k = 0; k < ubatch->n_seq_id[i]; ++k) {
            seq_in_ub[ubatch->seq_id[i][k]] = 1;
        }
    }

    // a cell of this ubatch, written before any read, so the padded pools read a finite K row
    int64_t dummy_cell = 0;
    if (st.tree) {
        dummy_cell = gcell(lay.seqs[ubatch->seq_id[0][0]], st.tree_cell[0]);
    } else {
        const llama_seq_id s = ubatch->seq_id[0][0];
        const auto & sq = lay.seqs[s];
        auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(ubatch->pos[0], 0u));
        GGML_ASSERT(it != sq.cells.end() && it->first == ubatch->pos[0]);
        dummy_cell = gcell(sq, it->second);
    }

    // in order mode a token sees the pools and the tail up to its own rank in the sequence, which its cell pins down
    std::vector<int64_t> rank;
    if (st.tree) {
        rank = st.tree_rank;
    } else if (by_order) {
        const auto &   sinfo = sinfos_kpool[i_cur];
        const uint32_t n_tps = (uint32_t) sinfo.size();

        rank.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            rank[i] = kpool_rank(lay.seqs[ubatch->seq_id[i][0]].cells, ubatch->pos[i], sinfo.idxs[i / n_tps][i % n_tps]);
            GGML_ASSERT(rank[i] >= 0);
        }
    }

    // padding and absent cells point at the n_kv sentinel row, one past the live cells
    const int32_t sentinel = (int32_t) n_kv;

    float *  gm    = nullptr;
    uint32_t n_sel = 0;
    uint32_t n_top = 0; // Pools per token in the selection.
    if (sel_mask != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(sel_mask->buffer));
        GGML_ASSERT(sel_mask->type == GGML_TYPE_F32);
        GGML_ASSERT(sel_mask->ne[3] == (int64_t) n_tokens && sel_mask->ne[1] == 1 && sel_mask->ne[2] == 1);
        n_sel = (uint32_t) sel_mask->ne[0];
        // The tail slots, when selected, are the n_sel % kpool != 0 remainder.
        n_top = n_sel / kpool;
        GGML_ASSERT(n_sel % kpool == 0 || n_sel % kpool == kpool - 1);
        gm = (float *) sel_mask->data;
    }

    // pools are laid out per sequence
    std::vector<uint32_t>  seq_pool_start(LLAMA_MAX_SEQ, 0);
    std::vector<llama_pos> pool_end;
    pool_end.reserve(n_pool);

    int32_t * pcell = (int32_t *) pool_cells->data;
    int32_t * pidx  = (int32_t *) pool_idxs->data;
    int32_t * nidx  = (int32_t *) new_pool_idxs->data;
    int64_t * nrep  = (int64_t *) new_pool_rep->data;
    int32_t * npos  = new_pool_pos != nullptr ? (int32_t *) new_pool_pos->data : nullptr;

    if (npos != nullptr) {
        std::fill(npos, npos + 4*n_new_g, 0);
    }

    // the rows of all pools, the padded new entries must not write them
    const int64_t n_rows = (int64_t) mem->get_kpool_n_rows();
    std::vector<uint8_t> is_row(n_new_g > n_new ? n_rows : 0, 0);

    uint32_t i_new  = 0;
    uint32_t ip_all = 0;
    for (llama_seq_id s = 0; s < LLAMA_MAX_SEQ; ++s) {
        const auto & sq = lay.seqs[s];
        seq_pool_start[s] = (uint32_t) pool_end.size();

        for (size_t pi = 0; pi < sq.pools.size(); ++pi, ++ip_all) {
            const uint32_t j = sq.pools[pi];

            // rep row or private row, see kpool_layout_update
            const int64_t row = sq.rows[pi];
            GGML_ASSERT(row <= INT32_MAX);
            if (!is_row.empty()) {
                is_row[row] = 1;
            }

            if (st.is_new[ip_all] == st.generation) {
                GGML_ASSERT(i_new < n_new);
                for (uint32_t k = 0; k < kpool; ++k) {
                    nidx[(size_t) i_new*kpool + k] = (int32_t) gcell(sq, sq.cells[j + k].second);
                }
                nrep[i_new] = row;
                if (npos != nullptr) {
                    // a pooled key is rotated to the M-RoPE position of its first member
                    const uint32_t c = sq.cells[j].second;
                    const auto &   e = mem->get_mem_idx()->get_cells(s).ext_get(c);
                    npos[0*n_new_g + i_new] = sq.cells[j].first;
                    npos[1*n_new_g + i_new] = e.y;
                    npos[2*n_new_g + i_new] = e.x;
                    npos[3*n_new_g + i_new] = sq.cells[j].first;
                }
                ++i_new;
            }

            if (!seq_in_ub[s]) {
                continue;
            }

            const uint32_t ip = (uint32_t) pool_end.size();
            GGML_ASSERT(ip + 1 < n_pool);

            pcell[ip] = (int32_t) row;
            for (uint32_t k = 0; k < kpool; ++k) {
                pidx[(size_t) ip*kpool + k] = (int32_t) sq.cells[j + k].second;
            }

            pool_end.push_back(sq.cells[j + kpool - 1].first);
        }
    }
    // the tree's own pools, after all the others: new, and visible to the descendants of their last member only
    std::vector<uint32_t> tree_ip(st.tree_pools.size());
    const uint32_t i_new_tree0 = i_new;
    for (size_t k = 0; k < st.tree_pools.size(); ++k) {
        const auto & tp = st.tree_pools[k];
        const auto & sq = lay.seqs[tp.seq];

        GGML_ASSERT(i_new < n_new);
        for (uint32_t m = 0; m < kpool; ++m) {
            nidx[(size_t) i_new*kpool + m] = (int32_t) gcell(sq, tp.members[m]);
        }
        nrep[i_new] = tp.row;
        if (!is_row.empty()) {
            is_row[tp.row] = 1;
        }
        if (npos != nullptr) {
            const auto & e = mem->get_mem_idx()->get_cells(tp.seq).ext_get(tp.members[0]);
            npos[0*n_new_g + i_new] = tp.pos_first;
            npos[1*n_new_g + i_new] = e.y;
            npos[2*n_new_g + i_new] = e.x;
            npos[3*n_new_g + i_new] = tp.pos_first;
        }
        ++i_new;

        const uint32_t ip = (uint32_t) pool_end.size();
        GGML_ASSERT(ip + 1 < n_pool);
        pcell[ip] = (int32_t) tp.row;
        for (uint32_t m = 0; m < kpool; ++m) {
            pidx[(size_t) ip*kpool + m] = (int32_t) tp.members[m];
        }
        pool_end.push_back(ubatch->pos[tp.tok]);
        tree_ip[k] = ip;
    }

    GGML_ASSERT(i_new == n_new);
    GGML_ASSERT(ip_all == st.n_pool_real && pool_end.size() == st.n_pool_ub);

    // Padded entries write rows nobody reads, one row each so the scatter does not race.
    // kpool_n_stream_spare makes enough room. Their key | gate part stays zero.
    if (n_new_g > n_new) {
        int64_t pad_cell = 0;
        for (uint32_t i = n_new; i < n_new_g; ++i, ++pad_cell) {
            while (pad_cell < n_rows && is_row[pad_cell]) {
                ++pad_cell;
            }
            GGML_ASSERT(pad_cell < n_rows && pad_cell <= INT32_MAX);
            for (uint32_t k = 0; k < kpool; ++k) {
                nidx[(size_t) i*kpool + k] = (int32_t) pad_cell;
            }
            nrep[i] = pad_cell;
        }
    }

    const uint32_t n_pool_real = (uint32_t) pool_end.size();
    for (uint32_t ip = n_pool_real; ip < n_pool; ++ip) {
        pcell[ip] = (int32_t) dummy_cell; // pool_cells always addresses the K storage
        for (uint32_t k = 0; k < kpool; ++k) {
            pidx[(size_t) ip*kpool + k] = sentinel;
        }
    }

    // the dense picks: every visible pool, then n_pool, which no pool index reaches
    int32_t * dtop  = nullptr;
    uint32_t  n_dtop = 0;
    if (dense_top_k != nullptr) {
        GGML_ASSERT(ggml_backend_buffer_is_host(dense_top_k->buffer));
        GGML_ASSERT(dense_top_k->type == GGML_TYPE_I32 && dense_top_k->ne[1] == (int64_t) n_tokens);
        GGML_ASSERT(dense_top_k->nb[1] == dense_top_k->ne[0]*sizeof(int32_t));
        dtop   = (int32_t *) dense_top_k->data;
        n_dtop = (uint32_t) dense_top_k->ne[0];
    }

    // a pool is visible when it belongs to the token's sequence and ends at or before it
    auto fill_mask = [&](auto * data) {
        using T = std::remove_pointer_t<decltype(data)>;
        const T keep = llama_cast<T>(0.0f);
        const T drop = llama_cast<T>(-INFINITY);

        for (uint32_t i = 0; i < n_tokens; ++i) {
            const llama_seq_id s = ubatch->seq_id[i][0];
            const llama_pos    p = ubatch->pos[i];

            T * row = data + (size_t) i*n_pool;
            std::fill(row, row + n_pool, drop);

            const uint32_t p0 = seq_pool_start[s];
            const uint32_t p1 = p0 + (uint32_t) lay.seqs[s].pools.size();
            uint32_t nv = by_order ? std::min(p1 - p0, (uint32_t) ((rank[i] + 1)/kpool)) :
                (uint32_t) (std::upper_bound(pool_end.begin() + p0, pool_end.begin() + p1, p) - (pool_end.begin() + p0));
            std::fill(row + p0, row + p0 + nv, keep);

            int32_t * drow = dtop != nullptr ? dtop + (size_t) i*n_dtop : nullptr;
            if (drow != nullptr) {
                GGML_ASSERT(nv <= n_dtop && "a dense step's token sees more pools than the indexer picks");
                std::iota(drow, drow + nv, (int32_t) p0);
            }

            // a tree token also sees the tree pools that end on its path
            for (int32_t a = st.tree ? (int32_t) i : -1; a >= 0; a = ubatch->tree_parent[a]) {
                if (st.tree_pool_of[a] >= 0) {
                    row[tree_ip[st.tree_pool_of[a]]] = keep;
                    if (drow != nullptr) {
                        GGML_ASSERT(nv < n_dtop && "a dense step's token sees more pools than the indexer picks");
                        drow[nv] = (int32_t) tree_ip[st.tree_pool_of[a]];
                    }
                    ++nv;
                }
            }
            if (drow != nullptr) {
                std::fill(drow + nv, drow + n_dtop, (int32_t) n_pool);
            }

            // Finite visible pools occupy the first min(nv, n_top) ranked slots.
            if (gm != nullptr) {
                const uint32_t nvc = std::min(nv, n_top);
                float * grow = gm + (size_t) i*n_sel;
                std::fill(grow,                        grow + (size_t) nvc*kpool,  0.0f);
                std::fill(grow + (size_t) nvc*kpool,   grow + (size_t) n_top*kpool, -INFINITY);
            }
        }
    };
    if (pool_mask->type == GGML_TYPE_F16) {
        fill_mask((ggml_fp16_t *) pool_mask->data);
    } else {
        fill_mask((float *) pool_mask->data);
    }

    int32_t * tidx = (int32_t *) tail_idxs->data;
    for (uint32_t i = 0; i < n_tokens; ++i) {
        const llama_seq_id s = ubatch->seq_id[i][0];
        const llama_pos    p = ubatch->pos[i];
        const auto & sq = lay.seqs[s];

        const uint32_t n_tail = st.tree && ubatch->tree_dev && !(llama_tree_dev_off() & 64) ? kpool - 1 : by_order ?
            (uint32_t) ((rank[i] + 1) % kpool) :
            (uint32_t) ((p - sq.pos_min + 1) % (llama_pos) kpool);

        // a tree token's tail runs down its path, then the layout's last cells
        int32_t e = st.tree ? (int32_t) i : -1;
        int64_t j = st.tree ? (int64_t) sq.cells.size() : 0;

        for (uint32_t k = 0; k < kpool - 1; ++k) {
            int32_t cell = sentinel;
            bool    real = false;
            if (k < n_tail && st.tree) {
                if (e >= 0) {
                    cell = (int32_t) st.tree_cell[e];
                    e = ubatch->tree_parent[e];
                } else {
                    --j;
                    GGML_ASSERT(j >= 0);
                    cell = (int32_t) sq.cells[j].second;
                }
                real = true;
            } else if (k < n_tail && by_order) {
                const uint32_t c = sq.cells[rank[i] - k].second;
                cell = (int32_t) c;
                real = true;
            } else if (k < n_tail) {
                const llama_pos pt = p - (llama_pos) k;
                auto it = std::lower_bound(sq.cells.begin(), sq.cells.end(), std::make_pair(pt, 0u));
                if (it != sq.cells.end() && it->first == pt) {
                    cell = (int32_t) it->second;
                    real = true;
                }
            }
            tidx[(size_t) i*(kpool - 1) + k] = cell;

            if (gm != nullptr && n_sel % kpool != 0) {
                gm[(size_t) i*n_sel + (size_t) n_top*kpool + k] = real ? 0.0f : -INFINITY;
            }
        }
    }

    if (tree_aux != nullptr) {
        // the tree on the device: one sequence, every row a pool slot (see kpool_build_state)
        GGML_ASSERT(st.tree && ubatch->tree_dev && ggml_backend_buffer_is_host(tree_aux->buffer));
        GGML_ASSERT(st.tree_pools.size() == n_tokens && dense_top_k == nullptr && gm == nullptr);
        GGML_ASSERT(ggml_nelements(tree_aux) == llama_memory_hybrid_idx_context::kpool_tree_aux_size(n_tokens, kpool));
        const llama_seq_id s  = ubatch->seq_id[0][0];
        const auto &       sq = lay.seqs[s];
        const int64_t      r0 = (int64_t) sq.cells.size();
        const uint32_t     n  = n_tokens;
        const uint32_t     k1 = kpool - 1;

        int32_t * a = (int32_t *) tree_aux->data;
        for (uint32_t i = 0; i < n; ++i) {
            GGML_ASSERT(ubatch->seq_id[i][0] == s && st.tree_pools[i].tok == (int32_t) i);
            a[0*n + i] = (int32_t) st.tree_cell[i];
            a[1*n + i] = (int32_t) gcell(sq, st.tree_cell[i]);
            a[2*n + i] = ubatch->pos[0] - (llama_pos) kpool + 1;
            a[3*n + i] = (int32_t) tree_ip[i];
        }
        for (uint32_t k = 0; k < k1; ++k) {
            const int64_t j = r0 - (int64_t) k1 + k;
            a[4*n + k]      = j >= 0 ? (int32_t) sq.cells[j].second : -1;
            a[4*n + k1 + k] = j >= 0 ? (int32_t) gcell(sq, sq.cells[j].second) : -1;
        }
        int32_t * ph = a + 4*n + 2*k1;
        ph[0] = (int32_t) (r0 + 1); ph[1] = (int32_t) (tree_ip[0]*kpool);
        ph[2] = (int32_t) (r0 + 1); ph[3] = (int32_t) (i_new_tree0*kpool);
        ph[4] = (int32_t) (r0 + 1); ph[5] = (int32_t) i_new_tree0;
    }
}
