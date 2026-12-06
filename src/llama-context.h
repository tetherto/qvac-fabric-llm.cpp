#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <atomic>
#include <map>
#include <memory>
#include <set>
#include <vector>

struct llama_model;
struct llama_coreml_embedding;
struct llama_coreml_ffn;
struct llama_coreml_ffn_params;
class llama_batch_allocr;
class llama_moe_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_compute_state {
    ggml_backend_sched_t sched = nullptr;
    uint64_t generation = 0;
};

// graph slots of a context when LLAMA_GRAPH_SLOTS is not set
inline constexpr uint32_t LLAMA_GRAPH_SLOTS_DEFAULT = 12;

uint32_t llama_graph_slots_from_env();

// env LLAMA_GRAPH_SLOT_PREWARM: 0 = off, on by default with a backend that computes asynchronously,
// force = also on a synchronous backend and without a time budget (tests)
enum class llama_graph_prewarm_mode {
    off,
    on,
    force,
};

// what the graph slot prewarm did: slot graphs rebuilt, later used with a hit or a miss (or rebuilt again before a
// use), rebuilds that did not fit the slot's plan, and slots skipped without a memory plan (an uncertain placement or a
// memory that cannot plan) or for the time budget
// late: syncs after a prewarm that did not wait for the device, so the host may have come back after the device was done
struct llama_graph_prewarm_stats {
    int32_t n_built       = 0;
    int32_t n_hit         = 0;
    int32_t n_miss        = 0;
    int32_t n_stale       = 0;
    int32_t n_refused     = 0;
    int32_t n_unplanned   = 0;
    int32_t n_over_budget = 0;
    int32_t n_late        = 0;
};

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const { return cparams; }

    const llama_graph_prewarm_stats & get_graph_prewarm_stats() const { return graph_prewarm_stats; }
    int32_t get_graph_slot_plans() const { return n_graph_slot_plans; }
    int32_t get_output_allocs()    const { return n_output_allocs; }

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_h_nextn_dev()   const { return h_nextn_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    bool set_coreml_model(const char * directory, int32_t max_inflight);
    bool set_coreml_ffn(const llama_coreml_ffn_params * params, char * error, size_t error_size);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, llama_layer_input source);
    void set_embeddings_layer_inp_dev(bool value);
    void set_embeddings_layer_inp_pos_min(llama_seq_id seq_id, llama_pos pos_min);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;

    // h_nextn device buffer, see llama_set_embeddings_nextn_dev()
    bool set_embeddings_nextn_dev(bool value);
    bool get_h_nextn_rows(int64_t row0, int64_t n_rows, float * out);
    bool set_h_nextn_rows(int64_t row0, int64_t n_rows, const float * data);

    // state rows read from the h_nextn device buffer of ctx_src, see llama_set_ctx_state_src()
    bool set_ctx_state_src(llama_context * ctx_src);
    bool supports_state_row() const;
    int32_t graph_slots_warm(uint32_t n_tokens);
    void set_nextn_layer_offset(int32_t offset);
    bool set_draft_vocab(const int32_t * ranges, int32_t n_ranges);
    bool enable_head_shortlist();
    void set_causal_attn(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    // the sequence state before position pos_end, 0 when the memory cannot rebuild it
    size_t state_seq_get_size_at(llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos pos_end);
    size_t state_seq_get_data_at(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags, llama_pos pos_end);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval,
            int64_t                 resume_from_batch = -1);

    // Optimizer state access for checkpointing (delegated to ggml_opt API)
    int64_t opt_get_iter();

    // Optimizer state persistence
    bool opt_save_state(const char* filename);
    bool opt_load_state(const char* filename);

    // Clean up optimizer context to free memory and allow reinitialization
    void opt_cleanup();

    // Request early exit from training epoch (thread-safe)
    void opt_request_stop();

    // Reset the stop flag to allow training to continue
    void opt_reset_stop();

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            const std::vector<int32_t>     & masks_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, const llama_ubatch & ubatch, size_t token_offset);

    // first ubatch row whose layer inputs are read, rows before it are not copied
    uint32_t layer_inp_first_row(const llama_ubatch & ubatch) const;
    bool     layer_inp_row_read (const llama_ubatch & ubatch, uint32_t i) const;

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    // (re)allocate the device buffer for cparams.embeddings_nextn_dev, false if it does not fit
    bool h_nextn_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes() const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr,
        bool ragged = false, bool * needs_growth = nullptr);

    // plan the compute buffers for the worst-case graph of ragged (or equal-split) ubatches
    bool sched_plan_ragged(bool ragged, bool * needs_growth = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);
    bool set_sampler_active(llama_seq_id seq_id, bool active);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // parameters defining the backend scheduler instance
    struct sched_params {
        size_t max_nodes  = 0;
        bool   parallel   = false;
        bool   op_offload = false;

        // a scheduler can serve any graph of up to max_nodes nodes
        bool can_reuse(const sched_params & other) const {
            return parallel   == other.parallel
                && op_offload == other.op_offload
                && max_nodes  <= other.max_nodes;
        }
    };

    // create a new backend scheduler with the given parameters, unless the current one can be reused
    void sched_new(const sched_params & params);
    // a scheduler for the given parameters with the callbacks below registered, for graph slots and sched_new
    ggml_backend_sched_ptr sched_make(const sched_params & params);

    struct graph_slot_shape;

    // graph slots: whether a ubatch uses one, the slot planned for a ubatch shape (-1: none), the slot for a new shape
    // (a new or the least recently used one), adding a slot (-1 if its scheduler cannot share the main one's compute
    // buffers), making a slot's scheduler (or the main one, -1) the active one, and dropping the slot graphs
    bool    graph_slot_eligible(const llama_ubatch & ubatch, llm_graph_type gtype, const llama_memory_context_i * mctx) const;
    int32_t graph_slot_of(const graph_slot_shape & shape) const;
    int32_t graph_slot_victim();
    int32_t graph_slot_add();
    void    graph_slot_activate(int32_t i);
    void    graph_slots_clear();

    // the main scheduler whichever one is active, and the slot schedulers that hold buffers of their own
    ggml_backend_sched_t              graph_sched_main() const;
    bool                              graph_slot_owns_buffers(ggml_backend_sched_t s) const;
    std::vector<ggml_backend_sched_t> graph_slot_private_scheds() const;

    // a slot is planned for its shape over the full memory, so later graphs of that shape fit without a new plan
    bool    graph_slot_reserve(const llama_ubatch & ubatch, llm_graph_type gtype);
    // the slots of one-sequence ubatches of 1..graph_slot_warm_tokens tokens with every output, planned before use
    int32_t graph_slots_warm_all();
    bool    graph_slot_warm(uint32_t n_tokens);
    bool    graph_slot_plan_shape(const llama_ubatch & ubatch, llm_graph_type gtype, const llama_memory_context_i * mctx);
    graph_slot_shape graph_slot_shape_of(const llama_ubatch & ubatch, llm_graph_type gtype) const;

    // build the graph of a ubatch in res, for the active scheduler
    ggml_cgraph * graph_build(llm_graph_result * res, const llm_graph_params & gparams);

    // the prewarm: after a slot's decode with outputs, while the device computes, rebuild the idle slots of its
    // sequence for their next placement when it is certain, so that the next step finds its graph
    // p_hi: the next position if no output position is rejected, n_back: how far back it moves if all are
    void graph_slots_prewarm(const llama_batch & batch);
    void graph_slots_prewarm_each(llama_seq_id seq_id, llama_pos p_hi, uint32_t n_back);
    std::vector<int32_t> graph_slots_by_recency() const;
    bool graph_slot_prewarmable(int32_t i, llama_seq_id seq_id) const;
    // false when the time budget is spent
    bool graph_slot_prewarm(int32_t i, llama_pos p_hi, uint32_t n_back);
    // the slot's ubatch moved to the next placement, with a memory plan for it or none when the placement is uncertain
    struct graph_slot_plan {
        llama_ubatch             ubatch;
        llama_memory_context_ptr mctx;
    };
    graph_slot_plan graph_slot_plan_next(int32_t i, llama_pos p_hi, uint32_t n_back);
    bool graph_slot_needs_rebuild(int32_t i, const graph_slot_plan & plan);
    void graph_slot_rebuild(int32_t i, const graph_slot_plan & plan);
    bool graph_prewarm_within_budget() const;
    void graph_slot_prewarm_outcome(int32_t i, bool hit);
    void graph_prewarm_report() const;

    // the time from a graph submit to its completion, measured at the next synchronize()
    void graph_submit_note(int32_t slot, const llama_ubatch & ubatch);
    void graph_sync_note(int64_t t_sync_us, int64_t t_done_us);
    void graph_slots_clear_submitted();

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // state reads and writes see the memory after its pending updates (cross-stream copies, K-shifts), which the
    // next decode would otherwise apply after them
    void state_memory_update();

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_write_data_at(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags, llama_pos pos_end);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    std::unique_ptr<llama_coreml_embedding, void (*)(llama_coreml_embedding *)> coreml{nullptr, nullptr};
    std::unique_ptr<llama_coreml_ffn, void (*)(llama_coreml_ffn *)> coreml_ffn{nullptr, nullptr};
    bool coreml_contract_matches() const;
    bool coreml_ubatch_eligible() const;
    bool run_coreml_probe(llama_coreml_embedding * candidate);
    bool encode_coreml(const llama_ubatch & ubatch);
    llama_moe_cache_ptr moe_cache;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    // per sequence: layer input rows at lower positions are not read (-1 = all rows are read)
    std::vector<llama_pos> embd_layer_inp_pos_min;

    struct sampling_info {
        // !samplers.empty() to check if any samplers are attached, paused ones included
        std::map<llama_seq_id, llama_sampler *> samplers;
        std::set<llama_seq_id>                  paused;
        bool needs_single_graph = false;

        // row strides of the buffers below, from the reserve graph: zero before the first reserve
        llm_sampling_row_size row_size;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    // decoder graphs of small ubatches, one per shape, each kept allocated by a scheduler of its own in the main
    // scheduler's compute buffers, so that steps alternating between shapes (speculative verify widths, draft absorb
    // and block) reuse their graphs instead of rebuilding them
    struct graph_slot_shape {
        uint32_t n_tokens   = 0;
        uint32_t n_seqs     = 0;
        uint32_t n_seqs_unq = 0;
        uint32_t n_outputs  = 0;
        bool     embd       = false;
        bool     embd_row   = false; // rows of ctx_other's layer input device buffer, a draft absorb
        llm_graph_type gtype = LLM_GRAPH_TYPE_DEFAULT;

        bool operator==(const graph_slot_shape & other) const {
            return n_tokens == other.n_tokens && n_seqs == other.n_seqs && n_seqs_unq == other.n_seqs_unq &&
                   n_outputs == other.n_outputs && embd == other.embd && embd_row == other.embd_row &&
                   gtype == other.gtype;
        }
    };

    struct graph_slot {
        ggml_backend_sched_ptr sched;             // empty while this slot's scheduler is the active one in sched
        llm_graph_result_ptr   res;
        graph_slot_shape       shape;             // the ubatch shape the scheduler is planned for
        llama_ubatch           ubatch = {};       // the ubatch res was built for
        bool                   planned   = false;
        bool                   built     = false; // res is built and allocated in the slot's scheduler
        bool                   submitted = false; // its graph was submitted since the last synchronize()
        bool                   prewarmed = false; // res was rebuilt by the prewarm and not used since
        double                 est_us    = 0.0;   // submit to completion of its graph, 0 until measured
        uint64_t               last_used = 0;
    };

    std::vector<graph_slot> graph_slots;
    ggml_backend_sched_ptr  sched_main;          // the main scheduler while a slot's scheduler is active
    int32_t                 graph_slot_cur = -1; // the slot whose scheduler is in sched, -1 for the main one
    uint64_t                graph_slot_tick = 0;

    // the last ubatch submitted by process_ubatch
    struct graph_submit {
        int64_t      t_us      = 0;
        int32_t      slot      = -1;    // -1 for the main scheduler
        llama_seq_id seq_id    = -1;    // -1 for several sequences
        bool         pending   = false; // no synchronize() since
        bool         prewarmed = false; // a slot was rebuilt since
    };

    graph_submit graph_last_submit;
    double       graph_prewarm_us       = 0.0; // the time spent rebuilding slots
    double       graph_prewarm_probe_us = 0.0; // the time spent planning and checking slots
    int32_t      graph_prewarm_n_probes = 0;

    llama_graph_prewarm_mode  graph_prewarm = llama_graph_prewarm_mode::off;
    llama_graph_prewarm_stats graph_prewarm_stats;

    std::shared_ptr<llama_compute_state> compute_state = std::make_shared<llama_compute_state>();
    std::weak_ptr<llama_compute_state> ctx_compute;
    uint64_t compute_generation = 0;
    bool compute_share_source = false;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        // the experts of each weight copy uploaded so far in this graph compute
        std::map<const ggml_tensor *, std::vector<bool>> uploaded;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
            uploaded.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    // the compute buffers are planned for the worst-case graph of ragged ubatches (else of equal-split ones)
    bool sched_ragged = false;
    bool sched_plan_for_ubatch = false; // main scheduler replaced its full-memory plan at allocation time

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;
    uint32_t original_n_ctx_train = 0;

    // optimizer state loading (deferred until after ggml_opt_build)
    std::string pending_optimizer_checkpoint_path;
    bool should_load_optimizer_tensors = false;
    bool optimizer_tensors_loaded = false;
    ggml_opt_loss_type opt_loss_type = GGML_OPT_LOSS_TYPE_CROSS_ENTROPY;

    // early exit flag for training epochs (thread-safe)
    std::atomic<bool> training_should_stop{ false };

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // the model's Hadamard transforms plus the target's when tensors are borrowed through ctx_other
    std::unique_ptr<llama_hadamard> hdmd; // llama_hadamard is incomplete here

    // owns cparams.head_shortlist
    ggml_context_ptr        head_shortlist_ctx;
    ggml_backend_buffer_ptr head_shortlist_buf;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // reader side: this context recorded ctx_other's read event since its last synchronize
    bool layer_inp_read_pending = false;

    // device buffer with the h_nextn rows, F32 [n_embd_out, n_batch + n_seq_max]:
    // row r < n_batch is the token at batch index r of the last decode, row n_batch + s is set by the host for seq s
    // ordered with the reader context like the layer input buffer
    ggml_context_ptr        ctx_h_nextn_dev;
    ggml_backend_buffer_ptr buf_h_nextn_dev;
    ggml_tensor *           h_nextn_dev = nullptr;
    ggml_backend_dev_t      h_nextn_dev_dev = nullptr;
    ggml_backend_t          h_nextn_backend = nullptr;
    ggml_backend_event_ptr  ev_h_nextn_written;
    ggml_backend_event_ptr  ev_h_nextn_read;
    bool ev_h_nextn_written_recorded = false;
    bool ev_h_nextn_read_recorded    = false;

    // the output buffer allocations, and the outputs every later allocation keeps room for (llama_graph_slots_warm)
    int32_t n_output_allocs  = 0;
    int32_t n_outputs_warmed = 0;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // env: LLAMA_GRAPH_SLOTS, the number of graph slots (0 = off)
    uint32_t n_graph_slots = 0;

    // the widest one-sequence ubatch whose slot is planned ahead, 0 = none (llama_graph_slots_warm)
    uint32_t graph_slot_warm_tokens = 0;

    // the compute buffer plans made for graph slots
    int32_t n_graph_slot_plans = 0;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    // work was submitted to the scheduler since the last synchronize()
    bool sync_pending = false;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};

// qvac: defined in llama-context.cpp but was missing a declaration after the rebase
// onto upstream b9341 — llama.cpp calls it for debug-log memory accounting.
void llama_memory_breakdown_print(const struct llama_context * ctx);
