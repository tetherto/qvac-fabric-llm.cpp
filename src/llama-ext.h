#pragma once

// this is a staging header for new llama.cpp API
// breaking changes and C++ are allowed. everything here should be considered WIP
// try as much as possible to not include this header in the rest of the codebase

#include "llama.h"
#include "llama-arch.h"

#include <cstdint>
#include <map>
#include <memory>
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

LLAMA_API llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx);

// the backend buffers that a state write of this memory would touch - empty caches report none
LLAMA_API std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem);

// whether the recurrent states run the deferred gated delta net commit; init turns a request off where a device lacks its ops
LLAMA_API bool llama_memory_gdn_deferred(const llama_memory_t mem);

// a seq state split into the bytes the memory writes itself and the tensor rows it copies, decoded to F32
LLAMA_API bool llama_memory_seq_state_split(const llama_memory_t mem, llama_seq_id seq_id, llama_state_seq_flags flags,
        std::vector<uint8_t> & meta, std::vector<float> & values);

// Turn the KV cache attention rotation on or off for the contexts created from this model.
// Useful for testing purposes.
LLAMA_API void llama_model_set_attn_rot(struct llama_model * model, bool value);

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

// Label of option i of a decision model ("<arch>.decision.labels"), nullptr past the last one
LLAMA_API const char * llama_model_decision_label(const struct llama_model * model, uint32_t i);

// Allocate 1..llama_n_batch(ctx) fixed embedding rows. Returns nullptr for invalid capacity or input width.
// The batch owns the rows until llama_batch_ext_free(); do not modify or free them while llama_process() uses them.
LLAMA_API llama_batch_ext * llama_batch_ext_init_embd_rows(llama_context * ctx, size_t n_rows, size_t n_embd);

// Start 1..capacity embedding tokens for one sequence; invalid input returns nullptr without changing the batch.
// Fill all returned rows and set each position with llama_batch_ext_set_pos() before calling llama_process().
LLAMA_API float * llama_batch_ext_embd_rows_begin(llama_batch_ext * batch, llama_seq_id seq_id, size_t n_rows);

// Like llama_batch_ext_embd_rows_begin(), but keeps the rows already started and adds the new ones after them.
LLAMA_API float * llama_batch_ext_embd_rows_append(llama_batch_ext * batch, llama_seq_id seq_id, size_t n_rows);


// Let a DFlash2 drafter that borrows the target's head rank candidates on a Q2_K copy of it and rescore the best rows on
// the real head. Returns false, with the context unchanged, when the drafter or the head cannot use such a copy.
LLAMA_API bool llama_enable_head_shortlist(struct llama_context * ctx);

// Whether this drafter and target head can shortlist, independent of available memory.
LLAMA_API bool llama_supports_head_shortlist(const struct llama_context * ctx);

// The coarse copy follows the target head's buffer type in a memory fit.
LLAMA_API ggml_backend_buffer_type_t llama_model_output_buft(const struct llama_model * model);


// Plan the graph slots of one-sequence ubatches of 1..n_tokens tokens that output every token (speculative verify
// widths) now, after any reserve that a context setting left pending, and again after each later reserve.
// n_tokens is capped at the number of graph slots. The output buffer keeps room for n_tokens outputs from now on.
// Returns the number of planned slots.
LLAMA_API int32_t llama_graph_slots_warm(struct llama_context * ctx, int32_t n_tokens);


LLAMA_API bool llama_get_kv_unified(const struct llama_context * ctx);

// Preserve KV row dependencies and STANDARD SWA removal history. Pass on both checkpoint write and restore.
static constexpr llama_state_seq_flags LLAMA_STATE_SEQ_FLAGS_CHECKPOINT = 1u << 31;

// Export seq_id as if positions >= pos_end had not been decoded; restore with llama_state_seq_set_data_ext.
// Return 0 if the prefix cannot be reconstructed or the flags request on-device state.
LLAMA_API size_t llama_state_seq_get_size_at(
        struct llama_context * ctx,
                llama_seq_id   seq_id,
       llama_state_seq_flags   flags,
                   llama_pos   pos_end);

LLAMA_API size_t llama_state_seq_get_data_at(
        struct llama_context * ctx,
                     uint8_t * dst,
                      size_t   size,
                llama_seq_id   seq_id,
       llama_state_seq_flags   flags,
                   llama_pos   pos_end);

//
// model/context data extraction
//

// Whether the draft graph groups rows by block for convolution, lattice scoring or a Markov head.
LLAMA_API bool llama_model_dflash_needs_whole_block(const struct llama_model * model);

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
