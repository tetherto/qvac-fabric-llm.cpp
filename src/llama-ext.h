#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

//
// llama architecture queries
//

// all the LLM architectures known to the library
LLAMA_API std::vector<llm_arch> llama_arch_all();

// the canonical name of an architecture (e.g. "llama"), or "unknown"
LLAMA_API const char * llama_arch_name(llm_arch arch);

// the architecture with the given canonical name, or LLM_ARCH_UNKNOWN
LLAMA_API llm_arch llama_arch_from_string(const std::string & name);

// the arch-resolved GGUF key of a KV id, e.g. LLM_KV_CONTEXT_LENGTH -> "llama.context_length"
LLAMA_API std::string llama_arch_kv_name(llm_arch arch, llm_kv key);

LLAMA_API bool llama_arch_supports_sm_tensor(llm_arch arch);

LLAMA_API bool llama_arch_supports_mixed_batch(llm_arch arch);

// FIXME temporary function for better error messages
LLAMA_API bool llama_arch_supports_save(llm_arch arch);

// Reserve a new compute graph. It is valid until the next call to llama_graph_reserve.
LLAMA_API struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs);

// Get the default ggml_type for a given ftype.
LLAMA_API ggml_type llama_ftype_get_default_type(llama_ftype ftype);

struct quantize_state_impl;

LLAMA_API quantize_state_impl * llama_quant_init(
        const llama_model * model,
        const llama_model_quantize_params * params);

LLAMA_API void llama_quant_free(quantize_state_impl * qs);

// Descriptor for constructing a mock model for quantization testing.
struct llama_quant_model_desc {
    const char * architecture;
    uint32_t n_embd;
    uint32_t n_ff;
    uint32_t n_layer;
    uint32_t n_head;
    uint32_t n_head_kv;
    uint32_t n_expert;
    uint32_t n_embd_head_k;
    uint32_t n_embd_head_v;
};

// Create a mock model from a metadata descriptor (for testing).
// The returned model must be freed with llama_model_free().
LLAMA_API llama_model * llama_quant_model_from_metadata(const llama_quant_model_desc * desc);

// Returns true if this tensor should be quantized (based on name, dims, params).
LLAMA_API bool llama_quant_tensor_allows_quantization(
        const quantize_state_impl * qs,
        const ggml_tensor * tensor);

// Compute quantization type assignments for a list of tensors.
// All tensors should be quantizable (use llama_quant_tensor_allows_quantization to filter).
// result_types: caller-allocated array of n_tensors elements, filled with assigned types.
LLAMA_API void llama_quant_compute_types(
        quantize_state_impl * qs,
        llama_ftype ftype,
        ggml_tensor ** tensors,
        ggml_type * result_types,
        size_t n_tensors);

//
// device memory querying
//

// "memory" as in physical memory for a buffer type, in bytes
struct llama_memory_breakdown_data {
    size_t model   = 0; // memory allocated for the model
    size_t context = 0; // memory allocated for the context
    size_t compute = 0; // memory allocated for temporary compute buffers

    size_t total() const {
        return model + context + compute;
    }
};

struct llama_device_memory_data {
    int64_t total;
    int64_t free;
    llama_memory_breakdown_data mb;
};

// TODO: convert to C-style data structure
using llama_memory_breakdown = std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data>;

LLAMA_API int32_t llama_model_n_expert (const struct llama_model * model);
LLAMA_API int32_t llama_model_n_devices(const struct llama_model * model);

LLAMA_API ggml_backend_dev_t llama_model_get_device(const struct llama_model * model, int i);

// The weight ranges a load that maps the model file wraps in buffers of this type, one buffer per range,
// as a load with no_alloc records them: it maps nothing itself. Weights such a load holds on the CPU are
// recorded under the CPU's buffer type, whatever host buffer type the no_alloc load gave them.
// max_tensor_size is the largest weight of the range's context. llama_model_mapped_range returns false for an
// index out of range.
LLAMA_API int32_t llama_model_n_mapped_ranges(const struct llama_model * model, ggml_backend_buffer_type_t buft);
LLAMA_API bool    llama_model_mapped_range(
        const struct llama_model * model, ggml_backend_buffer_type_t buft, int32_t i, size_t * size, size_t * max_tensor_size);

// bytes of the weights mapped in buffers of this type that a buffer of another type wraps too, such as a
// tied token embedding, recorded by a load with no_alloc
LLAMA_API size_t  llama_model_mapped_shared_size(const struct llama_model * model, ggml_backend_buffer_type_t buft);

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// whether the recurrent states run the deferred gated delta net commit; init turns a request off where a device lacks its ops
LLAMA_API bool llama_memory_gdn_deferred(const llama_memory_t mem);
// the deferred gdn commit also verifies trees (llama_batch_ext_set_tree_parent)
LLAMA_API bool llama_memory_gdn_tree(const llama_memory_t mem);

// a seq state split into the bytes the memory writes itself and the tensor rows it copies, decoded to F32
LLAMA_API bool llama_memory_seq_state_split(const llama_memory_t mem, llama_seq_id seq_id, llama_state_seq_flags flags,
        std::vector<uint8_t> & meta, std::vector<float> & values);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

// Also compute the arg-max of every logits row on the backend (a greedy sampler then skips its pass over the vocabulary)
LLAMA_API void    llama_set_output_argmax(struct llama_context * ctx, bool value);
// The arg-max of the logits row of output i of the last batch, -1 when the context did not compute it
LLAMA_API int32_t llama_get_argmax_ith   (struct llama_context * ctx, int32_t i);

// Device-side acceptance of greedy token trees (Metal). A target context keeps the arg-max of a batch whose rows are all
// outputs in a device buffer too, which a draft context's next batches read before the host has the target's results
LLAMA_API bool    llama_set_argmax_dev (struct llama_context * ctx, bool value);
// Rows of the last batch of ctx whose arg-max is in the device buffer: all of them for one ubatch of outputs, else 0
LLAMA_API int32_t llama_argmax_dev_rows(struct llama_context * ctx);

// Tree verify with the tree on the device (one sequence): a target context keeps tree_dev, I32 [n_out, 6] with
// n_out = 1 + n_nodes in the layout of ggml_spec_tree, which a draft context's graph writes (or the host, with
// llama_tree_dev_upload). After llama_tree_dev_next(ctx, true) the next decode is a batch of n_out tree entries of one
// sequence (the root, then placeholders) whose tokens, parents and positions (root position + depth) the graph reads
// from tree_dev; it copies tree_dev to tree_last, which llama_tree_last_get reads after the decode
LLAMA_API bool    llama_set_tree_dev    (struct llama_context * ctx, int32_t n_nodes); // 0: off
// whether dev runs the ops a tree built and verified on the device needs (GGML_OP_SPEC_TREE, _TREE_WALK, _TREE_MASK,
// _NGRAM_HASH): the server's default for one greedy DFlash2 slot
LLAMA_API bool    llama_tree_dev_supported(ggml_backend_dev_t dev);
LLAMA_API int32_t llama_tree_dev_n_out  (const struct llama_context * ctx);
LLAMA_API void    llama_tree_dev_next   (struct llama_context * ctx, bool value);
LLAMA_API bool    llama_tree_dev_upload (struct llama_context * ctx, const int32_t * planes);
LLAMA_API bool    llama_tree_last_get   (struct llama_context * ctx, int32_t * planes);
LLAMA_API bool    llama_tree_probe_get  (struct llama_context * ctx, int32_t * data, int32_t n); // debug, LLAMA_TREE_PROBE

struct llama_spec_accept_seq {
    llama_seq_id seq_id;
    int32_t      root;   // target batch row of the token sampled before the tree
    int32_t      n_rows; // the root and the tree's nodes, consecutive rows
};

// For a draft context whose target (ctx_other) has just submitted a batch of token trees (tree: token and parent row of
// each of its first n_rows rows, parent -1 at a root): its next two batches are an inject of k1 rows a sequence (embd
// rows, placeholders) and a draft of nb rows a sequence (the tokens are placeholders, the positions continue after the
// k1 inject rows), both in the order of seqs. They take the accepted path's rows, the next token, the positions, cells
// and mask entries from the target's arg-max on the device (ggml_spec_accept), with no host step between the batches.
// After the draft batch, the cells past each accepted path belong to that sequence until the caller removes them
// (llama_memory_seq_rm from the root position + path length). Cleared by the draft batch.
// tree NULL: the target batch was a tree verify from the device (llama_tree_dev_next, one sequence of
// llama_tree_dev_n_out rows): the acceptance reads its tree there (tree_last)
LLAMA_API bool llama_spec_accept_set  (struct llama_context * ctx, const struct llama_spec_accept_seq * seqs, int32_t n_seq,
        const int32_t * tree, int32_t n_rows, int32_t k1, int32_t nb, llama_token mask_token);

// A draft context (DFlash2) whose deferred draft batches (llama_spec_accept_set) also build the tree of the target's next
// verify on the device, n_nodes nodes from the block's lattice (ggml_spec_tree, cal: its calibration), into the target's
// tree_dev (llama_set_tree_dev with the same n_nodes). n_nodes 0: off
LLAMA_API bool llama_set_spec_tree    (struct llama_context * ctx, int32_t n_nodes, const float * cal, int32_t n_cal);
LLAMA_API void llama_spec_accept_clear(struct llama_context * ctx);

// Marks the entries that a decision head (clef, vllm-decision2) reads, the default is 0
// See https://github.com/ggml-org/llama.cpp/pull/29831 for details
// A run of entries with the same value is one span, spans must be separated by entries with value 0
// An option belongs to the last question before it
enum llama_decision_order {
    LLAMA_DECISION_ORDER_NONE            = 0, // not read by the head
    LLAMA_DECISION_ORDER_QUESTION_NOUL   = 1, // text of a question
    LLAMA_DECISION_ORDER_QUESTION_CHOICE = 2,
    LLAMA_DECISION_ORDER_QUESTION_SCORE  = 3,
    LLAMA_DECISION_ORDER_OPTION          = 4, // text of an option
};
// The embeddings output has one value per entry: row i is the score of option i
LLAMA_API bool llama_batch_ext_set_decision_order(struct llama_batch_ext * batch, int32_t idx, enum llama_decision_order order);

// Tree verify: entry idx follows entry parent (a batch index below idx) instead of the entry before it, -1 for an entry
// that follows the last token before the batch. The entries of a tree share positions (pos = depth): each one attends to
// its ancestors only, and the models with token convolutions read their windows along the path. Only for a context where
// llama_tree_verify_supported(), llama_decode rejects the batch otherwise. A tree batch holds only the tree: one sequence,
// every entry with a parent, the roots at one position and a child one past its parent, at most n_ubatch entries and, with
// recurrent states, n_rs_seq + 1; llama_decode returns -1 for any other. After the verify, llama_memory_tree_accept()
// keeps the accepted path
LLAMA_API bool llama_batch_ext_set_tree_parent(struct llama_batch_ext * batch, int32_t idx, int32_t parent);

// Whether ctx verifies trees: every op of its model's graph that mixes tokens reads along the tree paths (qwen4exp, the
// Qwen4-35B-A3B arch), and every part of its memory implements llama_memory_tree_accept() (a KV cache; recurrent states
// with rollback slots, n_rs_seq > 0, on the deferred gated delta net commit only where llama_memory_gdn_tree())
LLAMA_API bool llama_tree_verify_supported(const struct llama_context * ctx);

// Whether one verify batch can hold the trees of several sequences: the memory keeps the cells of a tree ubatch for
// llama_memory_tree_accept() and the trees of a step must share one ubatch, which only the ragged split of a unified cache
// does (each tree whole). The batch must also fit n_ubatch. Otherwise verify one sequence's tree at a time
LLAMA_API bool llama_tree_verify_multi_seq(const struct llama_context * ctx);

// After a tree verify of seq_id: keep[i] (n_tokens entries, in batch order) tells whether entry i is on the accepted
// path, pos_last is the position of the last accepted entry. Call before llama_memory_seq_rm(mem, seq_id, pos_last + 1, -1).
// Returns false, with the memory unchanged, if a part of the memory cannot keep the path (no rollback slot for it, or the
// last ubatch was not a tree of n_tokens)
LLAMA_API bool llama_memory_tree_accept(llama_memory_t mem, llama_seq_id seq_id, const bool * keep, int32_t n_tokens, llama_pos pos_last);

// After a tree verify of seq_id whose tree was on the device (llama_tree_dev_next): the tokens and positions of its
// entries (n_tokens, in batch order), which replace the batch's placeholders. Call before llama_memory_tree_accept
LLAMA_API bool llama_memory_tree_fix(llama_memory_t mem, llama_seq_id seq_id, const llama_token * tok, const llama_pos * pos, int32_t n_tokens);

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

//
// model/context data extraction
//

// true for a DSpine draft, whose lattice the DFlash2 lattice walk consumes
LLAMA_API bool llama_model_is_dspine(const struct llama_model * model);

// retrieves the whole token embedding matrix in F32 format (n_embd * n_vocab)
// returns total number of elements or 0 on error
// if out is nullptr, returns the number of tokens without writing to out
// caller must allocate enough memory for out before calling
LLAMA_API uint32_t llama_model_get_tok_embd(const struct llama_model * model, float * out);

// same as above, but only the rows of the given tokens, in order (n_tokens * n_embd elements)
// returns the number of elements written or 0 on error
LLAMA_API uint32_t llama_model_get_tok_embd_rows(const struct llama_model * model, const llama_token * tokens, uint32_t n_tokens, float * out);

// realtime models: number of tokens the output lags behind the audio input, used by mtmd; 0 if not applicable
LLAMA_API uint32_t llama_model_n_tokens_delay(const struct llama_model * model);

// each sequence is paired with an unconditional one at n_seq_max / 2 + seq_id, in a unified KV cache
LLAMA_API bool llama_model_classifier_free_guidance(const struct llama_model * model);
