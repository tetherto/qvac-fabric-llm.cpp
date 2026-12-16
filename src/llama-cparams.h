#pragma once

#include "llama.h"

#include <cstdint>
#include <vector>

#define LLAMA_MAX_SEQ 256

// qwen4exp's QSA row lists without fused_kv_rows_grp (Metal): a ubatch of at most LLAMA_QSA_LISTS_SEQ_TOKENS tokens a
// sequence and LLAMA_QSA_LISTS_MAX_TOKENS in all (decode, drafts, verify blocks) gives each token its own list, the
// others take the dense mask. the two are graphs of different topologies, which the compute buffers plan per kind
#define LLAMA_QSA_LISTS_SEQ_TOKENS 8
#define LLAMA_QSA_LISTS_MAX_TOKENS 64

static inline bool llama_qsa_lists_shape(uint32_t n_tokens, uint32_t n_seqs_unq) {
    return n_tokens <= LLAMA_QSA_LISTS_SEQ_TOKENS*n_seqs_unq && n_tokens <= LLAMA_QSA_LISTS_MAX_TOKENS;
}

struct llama_cparams {
    uint32_t n_ctx;           // context size used during inference
    uint32_t n_ctx_seq;       // context for a single sequence
    uint32_t n_batch;
    uint32_t n_ubatch;
    uint32_t n_seq_max;
    uint32_t n_rs_seq;        // number of recurrent-state snapshots per seq for rollback
    uint32_t n_outputs_max;   // max outputs supported by the context
    uint32_t n_outputs_max_per_seq;
    int32_t  n_threads;       // number of threads to use for generation
    int32_t  n_threads_batch; // number of threads to use for batch processing

    int32_t  nextn_layer_offset = 0;
    bool     output_argmax      = false; // also output the arg-max of every logits row (llama_get_argmax_ith)

    std::vector<int32_t> draft_vocab; // [begin, end) token id pairs a DFlash2 drafter may propose, empty = all

    float rope_freq_base;
    float rope_freq_scale;

    uint32_t n_ctx_orig_yarn;
    // These hyperparameters are not exposed in GGUF, because all
    // existing YaRN models use the same values for them.
    float yarn_ext_factor;
    float yarn_attn_factor;
    float yarn_beta_fast;
    float yarn_beta_slow;

    bool embeddings;
    bool embeddings_nextn;        // also extract the hidden state before the final output norm
    bool embeddings_nextn_masked; // extract for only rows where batch.logits != 0
    bool causal_attn;
    bool offload_kqv;
    bool flash_attn;
    bool auto_fa;
    bool fused_lid;          // use fused lightning indexer
    bool auto_flid;
    bool fused_dsv4_hc_pre;
    bool fused_dsv4_hc_comb;
    bool fused_dsv4_hc_post;
    bool auto_fhc;
    bool fused_top_k_mask;   // use fused top-k sparse attention mask
    bool auto_ftkm;
    bool fused_top_k_sel;    // per-token cell lists that select their picks (ggml_top_k_rows_sel): no top_k pass
    bool auto_ftks;
    bool fused_moe_x;        // a shared expert of its own type run by the routed experts' pass (ggml_mul_mat_id_x)
    bool auto_fmx;
    bool fused_kv_rows;      // unified cache: attend to the cells of each sequence only (ggml_flash_attn_ext_rows)
    bool fused_kv_rows_grp;  // with fused_kv_rows: lists shared by groups of kv_rows_grp_n tokens for prompt-size
                             // ubatches, else those take the dense mask (Metal's vec kernel is compute-bound there)
    uint32_t kv_rows_grp_n;  // tokens of a shared list: 8, or on Metal 2 (matrix-unit row-list kernel) or 4 (M1-M4's
                             // simdgroup-matrix row-list kernel, GGML_METAL_FA_ROWS_SG_GRP)
    int8_t qsa_lists_reserve; // -1, else a graph reserve forces the kind of the lists (1) or of the dense mask (0)
                              // whatever its shape (see llama_qsa_lists_shape, llama_context::graph_reserve)
    bool kv_view_all;        // with fused_kv_rows: attention over cell lists views the whole cache, so its graph keeps
                             // its shape as the cache grows (llama_kv_cache_context::get_k_all)
    bool auto_fkvr;
    bool fused_fa_idx_bias;  // relative-position bias as an indexed bias of flash attention (ggml_flash_attn_ext_add_indexed_bias)
    bool auto_ffib;
    bool no_perf;
    bool op_offload;
    bool kv_unified;
    bool pipeline_parallel;
    bool training;           // set by llama_opt_init()
    bool training_ctx;       // from llama_context_params: the context is built for training

    size_t moe_cache_size;
    float  moe_cache_cpu_share;
    bool   prefetch_weights;
    bool   moe_cache_auto;

    std::vector<bool> embeddings_layer_inp; // [n_layer()] extract input embeddings for layer
    bool embeddings_layer_inp_dev; // write enabled layer inputs to a device buffer instead of host
    bool embeddings_layer_inp_mix; // hyper-connected models: a layer input is the mix its mixer reads, not the stream mean
    bool embeddings_nextn_dev;     // write the unmasked h_nextn rows to a device buffer instead of host, see llama_set_embeddings_nextn_dev()

    enum llama_context_type ctx_type;
    enum llama_rope_scaling_type rope_scaling_type;
    enum llama_pooling_type pooling_type;

    ggml_backend_sched_eval_callback cb_eval;
    void * cb_eval_user_data;

    llama_context * ctx_other;

    // context whose h_nextn device buffer holds the state rows of a batch, see llama_set_ctx_state_src()
    llama_context * ctx_state_src;
};

// true if ranges is empty, or holds non-empty, ascending, disjoint [begin, end) token id pairs within [0, n_vocab)
// that cover at least n_min_ids ids
bool llama_draft_vocab_is_valid(const std::vector<int32_t> & ranges, int32_t n_vocab, int32_t n_min_ids);
// number of token ids the [begin, end) pairs hold
int32_t llama_draft_vocab_n_ids(const std::vector<int32_t> & ranges);
// the token ids of the [begin, end) pairs, in draft-logit column order
std::vector<int32_t> llama_draft_vocab_ids(const std::vector<int32_t> & ranges);
// graph nodes a draft vocabulary adds per range: a view of the head, its mat-mul and a concat
static constexpr uint32_t LLAMA_DRAFT_VOCAB_NODES_PER_RANGE = 3;
