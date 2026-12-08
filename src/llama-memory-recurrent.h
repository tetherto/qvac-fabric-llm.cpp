#pragma once

#include "llama-batch.h"
#include "llama-graph.h"
#include "llama-memory.h"

#include <map>
#include <set>
#include <vector>

//
// llama_memory_recurrent
//

// TODO: extract the cache state used for graph computation into llama_memory_recurrent_context_i
//       see the implementation of llama_kv_cache_context_i for an example how to do it
class llama_memory_recurrent : public llama_memory_i {
public:
    llama_memory_recurrent(
            const llama_model & model,
                         bool   no_alloc,
                    ggml_type   type_r,
                    ggml_type   type_s,
                         bool   offload,
                     uint32_t   mem_size,
                     uint32_t   n_seq_max,
                     uint32_t   n_rs_seq,
        const layer_filter_cb & filter);

    ~llama_memory_recurrent() = default;

    //
    // llama_memory_i
    //

    llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) override;

    llama_memory_context_ptr init_full() override;

    llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) override;

    void clear(bool data) override;

    bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) override;
    bool tree_accept(llama_seq_id seq_id, const std::vector<bool> & keep, llama_pos pos_last) override;
    bool tree_accept_check(llama_seq_id seq_id, const std::vector<bool> & keep, llama_pos pos_last) const override;
    // a tree rolls back to the snapshot of its accepted path's last token, or the deferred commit replays the accepted
    // path where its ops take the tree layout (gdn_tree)
    bool can_tree_accept() const override { return n_rs_seq > 0 && (!gdn_deferred || gdn_tree); }
    void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) override;
    void seq_keep(llama_seq_id seq_id)                                                          override;
    void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) override;
    void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) override;

    llama_pos seq_pos_min(llama_seq_id seq_id) const override;
    llama_pos seq_pos_max(llama_seq_id seq_id) const override;
    uint32_t  seq_token_count(llama_seq_id seq_id) const override;

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override;

    bool prepare(const std::vector<llama_ubatch> & ubatches);

    // find a contiguous slot of memory cells and emplace the ubatch there
    bool find_slot(const llama_ubatch & ubatch);

    bool get_can_shift() const override;

    // state write/load

    void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const override;
    void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) override;

    // undo a state_read() of seq_id (-1 for the whole cache) that another memory module failed to complete
    void state_clear(llama_seq_id seq_id);

    uint32_t head = 0; // the location where the batch will be placed in the cache (see find_slot())
    uint32_t size = 0; // total number of cells, shared across all sequences
    uint32_t used = 0; // used cells (i.e. at least one seq_id)

    // number of recurrent-state snapshots per seq for rollback; tensors are widened to (1 + n_rs_seq) groups
    uint32_t n_rs_seq = 0;

    // per-seq rollback index
    std::vector<uint32_t> rs_idx;

    void set_rs_idx(llama_seq_id seq_id, uint32_t idx);

    // deferred state commit for gated delta net layers (see ggml_gated_delta_net_deferred): instead of
    // a state snapshot per rollback position, the s rows hold the committed base state and d_l holds
    // the rows recorded by the last ubatch. each cell has two record slots so that a ubatch never
    // overwrites the slot it replays from. rollback then only changes how many rows get replayed.
    bool    gdn_deferred = false;
    bool    gdn_inplace  = false; // update the base states in place (single cell only)
    // tree verify on the deferred commit: the ops take the tree layout of rec_idx (the replay path and the parents of the
    // block's tokens), and a tree's accepted path (tree_accept) is what the next ubatch replays
    bool    gdn_tree     = false;

    // a PLE conv history row (qwen4exp) with its rollback planes: it keeps them with the deferred gdn commit too
    bool    ple_planes   = false;

    // the graph takes ragged ubatches (llama_batch_allocr::split_ragged): the conv and gated delta net ops
    // get per-sequence token ranges, so one ubatch can mix sequences of different lengths
    bool    rs_ragged    = false;

    // without rollback snapshots or the deferred commit, a single cell always reads and writes its own row,
    // so the graphs can use the cache rows in place instead of gathering them
    bool    rs_inplace   = false;
    int64_t gdn_rec_size = 0; // floats per record slot

    int64_t gdn_conv_channels() const { return hparams.ssm_d_inner + 2*hparams.ssm_n_group*hparams.ssm_d_state; }

    std::vector<uint8_t>  rec_slot; // per cell: the record slot holding the current rows
    std::vector<uint32_t> rec_rows; // per cell: rows recorded by the last ubatch

    // gdn_tree only (empty otherwise), per cell: the rows of the last ubatch form a tree, its parents, and the accepted
    // path that tree_accept() keeps of it (rec_plen rows of rec_path, -1 before tree_accept())
    std::vector<uint8_t>  rec_tree;
    std::vector<int32_t>  rec_plen;
    std::vector<int32_t>  rec_path; // [size * (n_rs_seq + 1)]
    std::vector<int32_t>  rec_par;  // [size * (n_rs_seq + 1)]

    // the rollback that tree_accept() set up for the accepted tree of a cell: back to its path's last token
    int32_t gdn_tree_rollback(uint32_t cell_id) const;

    // the recorded rows to replay into the base of a cell, in order: the accepted path of a tree, else the first
    // rec_rows - rollback rows
    std::vector<int32_t> gdn_replay_rows(uint32_t cell_id, uint32_t rollback) const;

    // the rec_idx row of a sequence: {pending, read_row, write_row}, with gdn_tree also path[K] and parents[K]
    int64_t gdn_n_idx() const { return gdn_tree ? 3 + 2*(int64_t) (n_rs_seq + 1) : 3; }

    // fills the base-state copy indices and the rec_idx rows of a ubatch (tree_parent: the parents of a tree verify
    // ubatch, else null), then advances the record metadata. must run before s_copy() consumes the rollback indices.
    // seq_off: the token offsets of the seqs of a ragged ubatch (llama_ubatch::seq_off), else null: each row then ends with
    // {tok_off, n_tok} (see ggml_gated_delta_net_deferred_ragged)
    void set_input_gdn_deferred(int32_t * s_copy_base, int32_t * rec_idx, uint32_t n_rs, uint32_t n_seqs, uint32_t n_seq_tokens,
            const int32_t * tree_parent, const int32_t * seq_off = nullptr);

    // computed before each graph build
    uint32_t n = 0;

    // first zero-ed state
    int32_t rs_z = -1;

    // TODO: optimize for recurrent state needs
    struct mem_cell {
        llama_pos pos  = -1;
        int32_t   src  = -1; // used to know where states should be copied from
        int32_t   src0 = -1; // like src, but only used when setting the inputs (allowing to copy once)
        int32_t   tail = -1;

        // largest rollback whose snapshot the last ubatch guarantees: a ubatch of n <= n_rs_seq + 1 tokens
        // writes snapshots 0..n-1, a longer one only guarantees the final state (ggml_gated_delta_net)
        uint32_t rs_max = 0;

        // after llama_memory_tree_accept(): the only rollback whose snapshot holds the accepted path's state (-1: any
        // up to rs_max). a deeper one would read the snapshot of the token before it in batch order, maybe a sibling
        int32_t rs_tree = -1;

        std::set<llama_seq_id> seq_id;

        bool has_seq_id(const llama_seq_id & id) const {
            return seq_id.find(id) != seq_id.end();
        }

        bool is_empty() const {
            return seq_id.empty();
        }

        bool is_same_seq(const mem_cell & other) const {
            return seq_id == other.seq_id;
        }
    };

    std::vector<mem_cell> cells;

    // per layer
    std::vector<ggml_tensor *> r_l;
    std::vector<ggml_tensor *> s_l;
    // a second conv history that must stay replicated across devices, so it cannot share the r row
    std::vector<ggml_tensor *> p_l;
    // gated delta net records, [gdn_rec_size, 2*size] (gdn_deferred only)
    std::vector<ggml_tensor *> d_l;
    // conv input histories, [(n_rs_seq + d_conv) * conv channels, 2*size] (gdn_deferred only): the conv
    // window of a cell starts at its pending row count, the r rows are only used for state save/load
    std::vector<ggml_tensor *> h_l;

private:
    //const llama_model & model;
    const llama_hparams & hparams;

    const uint32_t n_seq_max = 1;

    // ggml contexts for the RS cache along with the allocated backend buffers:
    llama_memory_bufs ctxs_bufs;

    // true if no layers - can happen if the layer filter removes all layers
    bool is_empty() const;

    size_t total_size() const;

    size_t size_r_bytes() const;
    size_t size_s_bytes() const;
    size_t size_p_bytes() const;
    size_t size_d_bytes() const;

    // the base state of a cell brought up to date with its pending recorded rows (gdn_deferred, see gdn_replay_rows)
    std::vector<float> gdn_deferred_state(int32_t il, uint32_t cell_id, const std::vector<int32_t> & rows) const;

    // conv state <-> conv input history of a cell (gdn_deferred), in the r row layout
    std::vector<float> gdn_deferred_conv_state(int32_t il, uint32_t cell_id, const std::vector<int32_t> & rows) const;
    void               gdn_deferred_set_conv_state(int32_t il, uint32_t cell_id, const float * conv_state);

    void state_write_meta(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges, llama_seq_id seq_id = -1) const;
    // s_cells/s_rows: per written cell, the s row and the rows still to replay into it (gdn_deferred only)
    void state_write_data(llama_io_write_i & io, const std::vector<std::pair<uint32_t, uint32_t>> & cell_ranges,
            const std::vector<uint32_t> & s_cells = {}, const std::vector<std::vector<int32_t>> & s_rows = {}) const;

    bool state_read_meta(llama_io_read_i & io, uint32_t cell_count, llama_seq_id dest_seq_id = -1);
    bool state_read_data(llama_io_read_i & io, uint32_t cell_count);

    void state_clear(llama_seq_id seq_id, uint32_t cell_head, uint32_t cell_count);
};

class llama_memory_recurrent_context : public llama_memory_context_i {
public:
    // used for errors
    llama_memory_recurrent_context(llama_memory_status status);

    // used to create a full-cache or update context
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem);

    // used to create a batch processing context from a batch
    llama_memory_recurrent_context(
            llama_memory_recurrent * mem,
            std::vector<llama_ubatch> ubatches);

    virtual ~llama_memory_recurrent_context();

    //
    // llama_memory_context_i
    //

    bool next()  override;
    bool apply() override;

    llama_memory_status  get_status() const override;
    const llama_ubatch & get_ubatch() const override;

    //
    // llama_memory_recurrent_context specific API
    //

    uint32_t get_n_rs() const;
    uint32_t get_head() const;
    int32_t  get_rs_z() const;
    uint32_t get_size() const;

    ggml_tensor * get_r_l(int32_t il) const;
    ggml_tensor * get_s_l(int32_t il) const;
    ggml_tensor * get_p_l(int32_t il) const;
    ggml_tensor * get_d_l(int32_t il) const;
    ggml_tensor * get_h_l(int32_t il) const;

    bool    get_gdn_deferred() const;
    int64_t get_gdn_n_idx() const; // the rec_idx row (see llama_memory_recurrent::gdn_n_idx)
    int64_t get_gdn_k() const; // record rows per slot (n_rs_seq + 1)

    int32_t s_copy(int i) const;

    // planes of size rows in the r and s states: 1 + n_rs_seq with rollback snapshots, else 1
    uint32_t get_n_planes() const;

    // planes of the states that keep rollback snapshots: as get_n_planes(), and with the deferred gdn commit 1 + n_rs_seq
    // for the PLE conv history (the only state then read through s_copy)
    uint32_t get_n_snap_planes() const;

    // the rollback snapshot rows that the extra states moved out by the ubatch take along (see build_rs); the full
    // (reserve) context reports every snapshot of every extra state
    uint32_t get_n_snapshot_rows(uint32_t n_seqs) const;

    // the source and destination rows of those snapshots, get_n_snapshot_rows(n_seqs) of each
    void set_input_snapshot_rows(uint32_t n_seqs, int32_t * src, int32_t * dst) const;

    // rows [i0, i1) of the ubatch whose state is not in its own cell yet (s_copy(i) != head + i, with the deferred gdn
    // commit the base state), empty when every state is in place. unlike s_copy, it leaves a pending rollback index
    // in place. the full (reserve) context reports every row, so the reserved graph sizes the buffers for all of them
    void get_moved_range(uint32_t n_seqs, uint32_t & i0, uint32_t & i1) const;

    void set_input_gdn_deferred(int32_t * s_copy_base, int32_t * rec_idx, const llama_ubatch & ubatch) const;

    // true when the deferred gdn op updates the base states in place instead of gathering them,
    // which needs every cell to keep its own base state (no copies, no extra cells)
    bool get_s_base_inplace(uint32_t n_seqs) const;

private:
    // the source of s_copy(i), without consuming the pending rollback index
    int32_t s_copy_src(int i) const;

    // snapshots 1..rs_max of state i when the ubatch moved its cell out, else none: a rollback reads no other one
    uint32_t n_moved_snapshots(uint32_t i) const;

    // writes the snapshot rows of state i, returns how many
    uint32_t set_input_cell_snapshot_rows(uint32_t i, int32_t * src, int32_t * dst) const;

    const llama_memory_status status;

    llama_memory_recurrent * mem;

    size_t i_next = 0;

    std::vector<llama_ubatch> ubatches;

    //
    // data needed for building the compute graph for the current ubatch:
    // TODO: extract all the state like `head` and `n` here
    //

    const bool is_full = false;
};
