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
    const llama_cparams & get_cparams() const;

    // a reserve of the compute buffers is due before the next graph
    bool sched_reserve_pending() const;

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

    // the arg-max of output i's logits row (cparams.output_argmax), -1 if the batch has none
    int32_t get_argmax_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }
    ggml_tensor * get_argmax_dev()    const { return argmax_dev; }
    ggml_tensor * get_tok_embd_dev()  const { return tok_embd_dev; }
    int32_t       get_argmax_dev_rows() const { return argmax_dev_rows; }

    bool set_argmax_dev(bool value);

    // a tree verify whose tree is on the device (llama_set_tree_dev): tree_dev, written by a draft context's graph (or
    // llama_tree_dev_upload), and tree_last, the verify's copy of it that the host and the next drafter steps read
    bool set_tree_dev(int32_t n_nodes);
    ggml_tensor * get_tree_dev()  const { return tree_dev; }
    ggml_tensor * get_tree_last() const { return tree_last; }

    // a draft context's deferred draft batch writes the target's next tree there (llama_set_spec_tree)
    ggml_tensor * spec_tree_dst_get() const {
        llama_context * tgt = cparams.ctx_other;
        // one sequence: the server verifies a device tree only when one slot generates
        return spec_accept.shape.n_seq == 1 && spec_tree_cfg.n_nodes > 0 && tgt != nullptr && tgt->get_tree_dev() != nullptr &&
            tgt->get_tree_dev_n_out() == 1 + spec_tree_cfg.n_nodes ? tgt->get_tree_dev() : nullptr;
    }
    ggml_tensor * get_tree_probe() const { return tree_probe; }
    int32_t       get_tree_dev_n_out() const { return tree_dev_n_out; }

    // a draft context: its deferred draft batches build the target's next tree (llama_set_spec_tree)
    llama_spec_tree_cfg spec_tree_cfg;
    void          set_tree_dev_next(bool value) { tree_dev_next = value; }

    // device-side acceptance of ctx_other's last batch for the next batches, see llama_spec_accept_set()
    bool spec_accept_set(const llama_spec_accept_seq * seqs, int32_t n_seq, const int32_t * tree, int32_t n_rows,
            int32_t k1, int32_t nb, llama_token mask_token);
    void spec_accept_clear();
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
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);
    void set_embeddings_layer_inp_mix(bool value);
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
    void set_nextn_layer_offset(int32_t offset);
    void set_output_argmax(bool value);
    bool set_draft_vocab(const int32_t * ranges, int32_t n_ranges);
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
    ggml_status graph_compute(ggml_cgraph * gf, bool batched, ggml_backend_sched_t sched_gf = nullptr);

    // reserve a graph with a dummy ubatch of the specified size (of the kind reserve_lists asks for)
    // keep_cache: only the main scheduler's previous graphs are dropped; the graph cache and the embd stream keep theirs,
    // which stay valid while the shared compute buffers do not grow (the caller checks)
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr,
        bool ragged = false, bool keep_cache = false);

    // plan the compute buffers for the worst-case graph of ragged (or equal-split) ubatches, of those that take the QSA
    // row lists (or the others)
    bool sched_plan_kind(bool ragged, bool lists);

    // qwen4exp's decode-size ubatches take the QSA row lists where the prompt-size ones take the dense mask (Metal):
    // graphs of two topologies
    bool qsa_lists_graph() const;
    bool qsa_lists_possible() const;

    // a ubatch of this shape takes the row lists (llama_qsa_lists_shape)
    bool ubatch_lists(uint32_t n_tokens, uint32_t n_seqs_unq) const;

    // the shape of the worst-case reserve of the row-list (or dense) kind, built as that kind (reserve_lists)
    void sched_kind_shape(bool lists, uint32_t & n_tokens, uint32_t & n_seqs) const;

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);
    bool set_sampler_active(llama_seq_id seq_id, bool active);

private:
    llm_graph_result * get_gf_res_prev();

    // DFlash drafts alternate the target-feature injection (embd batch) with the noise block (token batch).
    // The embd graphs get their own scheduler, compute buffers and GPU backend, so both graphs stay allocated
    // for reuse and a noise block does not wait for the injection queued before it to copy its inputs.
    struct graph_stream {
        std::vector<ggml_backend_ptr> backends;     // the GPU backends of the stream, owned
        std::vector<ggml_backend_t>   backend_ptrs; // the stream's GPU backends + the context's ACCEL and CPU backends
        ggml_backend_sched_ptr        sched;
        llm_graph_result_ptr          res;
        bool                          active  = false; // res holds the graph allocated in sched
        bool                          planned = false; // sched has planned a graph (see process_ubatch, draft vocabularies)

        // the stream and the main scheduler compute on two instances of the GPU backend, which need not share a queue
        // (one CUDA stream each): each side records an event after its graphs, and the other side's next graph waits
        // for it on the device (nullptr events: the device has none, wait on the host)
        ggml_backend_t         gpu      = nullptr; // the stream's GPU backend
        ggml_backend_t         gpu_main = nullptr; // the context's backend of the same device
        ggml_backend_event_ptr ev_stream;
        ggml_backend_event_ptr ev_main;
        bool                   pending_stream = false; // a stream graph was queued since the main side last waited
        bool                   pending_main   = false; // a main graph was queued since the stream last waited
    };

    // nullptr if the context does not use an embd stream
    graph_stream * get_embd_stream();

    // order a graph of the stream (on_stream) or of the main scheduler after the other side's last graph, and mark it
    // queued after its compute, see graph_stream
    void embd_stream_order(bool on_stream);
    void embd_stream_mark(bool on_stream);

    // the backend that computes an embd-row batch on dev: the stream's when the context has one
    ggml_backend_t embd_row_backend(ggml_backend_dev_t dev);

    // the scheduler that computed the last ubatch, its outputs are read through it
    ggml_backend_sched_t get_sched_ubatch() const;

    // the previous graphs are not reused after this
    void graph_res_prev_reset();
    void reset_cohere_kv();
    void prepare_cohere_kv(uint32_t frames);

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype,
                    ggml_backend_sched_t   sched_gf = nullptr) const;

    llm_graph_cb graph_get_cb(ggml_backend_sched_t sched_gf) const;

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

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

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

    // the arg-max of each output's logits row (cparams.output_argmax), valid while output_argmax_ok
    std::vector<int32_t> output_argmax;
    bool                 output_argmax_ok = false;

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

        // the graph built last with the samplers (llm_graph_params::samplers_graph); the const graph_params() hands
        // out its address
        mutable const llm_graph_result * graph = nullptr;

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
    std::shared_ptr<llama_compute_state> compute_state = std::make_shared<llama_compute_state>();
    std::weak_ptr<llama_compute_state> ctx_compute;
    uint64_t compute_generation = 0;
    bool compute_share_source = false;

    sched_params sched_params_cur;

    bool sched_need_reserve = true;

    // the draft vocabulary the compute buffers were reserved for. set_draft_vocab switches to one of as many ranges and
    // no more tokens without a reserve (the DFlash2 drafter's vocabulary tiers, which change per step), and
    // graph_reserve sizes the buffers for this one, whichever is set
    std::vector<int32_t> draft_vocab_reserve;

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

    // the compute buffers are planned for the worst-case graph of ragged ubatches (else of equal-split ones), of the
    // ubatches that take the QSA row lists (else of the others)
    bool sched_ragged = false;
    bool sched_lists  = false;

    // the kind of graph that graph_reserve builds where both kinds occur: -1 the kind that the shape takes, else the
    // graph of the QSA row lists (1) or of the dense mask (0) whatever the shape (see sched_kind_shape)
    int reserve_lists = -1;

    struct reserve_lists_scope {
        int & v;
        const int prev;
        reserve_lists_scope(int & v, int lists) : v(v), prev(v) { v = lists; }
        ~reserve_lists_scope() { v = prev; }
    };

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

    std::unique_ptr<graph_stream> embd_stream;
    bool embd_stream_enabled   = false;
    bool ubatch_on_embd_stream = false;

    // small ubatches of the main scheduler keep the graph of their shape allocated: each entry has its own scheduler,
    // which shares the compute buffers of the main one (one graph of the context runs at a time), so ubatches of
    // alternating sizes, as speculative verify batches of varying length, reuse their graphs instead of rebuilding and
    // reallocating one graph at every size change. LLAMA_GRAPH_CACHE_TOKENS: largest ubatch (0 = off; default 64 with
    // Metal layers, else off), LLAMA_GRAPH_CACHE_N: number of entries, the least recently used one is replaced
    // the shape that selects an entry; its graph is reused only if res->can_reuse() agrees
    struct graph_cache_key {
        uint32_t n_tokens   = 0;
        uint32_t n_outputs  = 0;
        uint32_t n_seqs_unq = 0;
        bool     ragged     = false;
        bool     token      = false;
        bool     embd       = false;

        bool operator==(const graph_cache_key & o) const {
            return n_tokens == o.n_tokens && n_outputs == o.n_outputs && n_seqs_unq == o.n_seqs_unq &&
                   ragged == o.ragged && token == o.token && embd == o.embd;
        }
    };

    // defaults: with Metal layers, ubatches of up to 64 tokens (verify batches: tree or chain drafts of up to 8 slots at the
    // sizes n-auto picks there), 16 shapes (the decode shapes at 8 requests: 5 tree sizes, ragged or not, fewer slots near
    // a round's end)
    static constexpr uint32_t graph_cache_tokens_metal = 64;
    static constexpr uint32_t graph_cache_n_default    = 16;

    struct graph_cache_entry {
        graph_cache_key        key;
        ggml_backend_sched_ptr sched;
        llm_graph_result_ptr   res;
        bool                   active   = false; // res holds the graph allocated in sched
        bool                   planned  = false; // sched has planned a graph (see process_ubatch, draft vocabularies)
        uint64_t               last_use = 0;
    };

    std::vector<graph_cache_entry> graph_cache;

    uint32_t graph_cache_tokens = 0;
    uint32_t graph_cache_n      = graph_cache_n_default;
    uint64_t graph_cache_tick   = 0;

    // LLAMA_LOG_DEBUG counts of graph_cache_get: a shape found, a new entry, an entry replaced, a ubatch too large
    uint64_t graph_cache_n_hit   = 0;
    uint64_t graph_cache_n_miss  = 0;
    uint64_t graph_cache_n_evict = 0;
    uint64_t graph_cache_n_large = 0;

    // the scheduler of the cache entry that computed the last ubatch, nullptr for the main scheduler or the embd stream
    ggml_backend_sched_t sched_cache_ub = nullptr;

    // the entry for the shape of ubatch, nullptr if it does not use the cache
    graph_cache_entry * graph_cache_get(const llama_ubatch & ubatch);

    // drop the entries (before the main scheduler or its buffers change), or forget their graphs
    void graph_cache_clear();
    void graph_cache_reset();

    // the model's Hadamard transforms plus the target's when tensors are borrowed through ctx_other
    std::unique_ptr<llama_hadamard> hdmd; // llama_hadamard is incomplete here

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // tree verify from the device: I32 [n_out, 6] each, n_out = 1 + n_nodes, the layout of ggml_spec_tree
    ggml_context_ptr        ctx_tree_dev;
    ggml_backend_buffer_ptr buf_tree_dev;
    ggml_tensor *           tree_dev       = nullptr;
    ggml_tensor *           tree_last      = nullptr;
    ggml_tensor *           tree_probe     = nullptr;
    int32_t                 tree_dev_n_out = 0;
    bool                    tree_dev_next  = false; // the next decode's tree comes from tree_dev
    // tables the tree verify gathers on the device: the token and the per-layer token embeddings as the device reads them
    std::vector<ggml_context_ptr>        ctx_tree_views;
    std::vector<ggml_backend_buffer_ptr> buf_tree_views;
    ggml_tensor *           tok_embd_tree  = nullptr;
    ggml_tensor *           ple_embd_tree  = nullptr;

    // device buffer with the arg-max of a batch whose rows are all outputs (llama_set_argmax_dev), [n_batch]
    ggml_context_ptr        ctx_argmax_dev;
    ggml_backend_buffer_ptr buf_argmax_dev;
    ggml_tensor *           argmax_dev      = nullptr;
    int32_t                 argmax_dev_rows = 0; // rows of the last batch it holds

    // the token embeddings as the device reads them, for the anchors a draft context takes from argmax_dev: the model's
    // table itself, or a device buffer over the host memory of the table (no copy)
    ggml_context_ptr        ctx_tok_embd_dev;
    ggml_backend_buffer_ptr buf_tok_embd_dev;
    ggml_tensor *           tok_embd_dev = nullptr;

    // device-side acceptance of ctx_other's last batch (llama_spec_accept_set), shape.n_seq == 0 when off
    llama_spec_accept_state spec_accept;

    // records the cells of the inject batch of a deferred acceptance
    void spec_accept_capture(const llama_ubatch & ubatch, const llama_memory_context_i * mctx);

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

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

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
