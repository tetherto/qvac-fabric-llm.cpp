#pragma once

#include "llama.h"
#include "common.h"

#include <random>

struct common_speculative;
struct common_spec_draft_rate;

// comma separated list the provided types
std::string common_speculative_type_name_str(const std::vector<enum common_speculative_type> & types);

// comma separated list of all types
const char * common_speculative_all_types_str();

// parse user provided types
std::vector<enum common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names);

// infer the spec types from the GGUF metadata of a draft model; empty if unknown
std::vector<enum common_speculative_type> common_speculative_types_from_gguf(const std::string & path);

// why the draft model of params cannot draft for the model at path_target, read from both GGUF headers, or empty:
// a DFlash/DSpark model with another vocabulary (a d2t map does not change it), another n_embd, a target layer past
// the model's last, or a DSpark Markov head without a positive block size; an external MTP head with another output
// width or vocabulary. Empty for other speculative types and for unreadable headers, which the load reports itself.
std::string common_speculative_draft_mismatch(const common_params & params, const std::string & path_target);

// convert string to type
enum common_speculative_type common_speculative_type_from_name(const std::string & name);

// convert type to string
std::string common_speculative_type_to_str(enum common_speculative_type type);

// return the max number of draft tokens based on the speculative parameters
int32_t common_speculative_n_max(const common_params_speculative * spec, bool include_prompt_copy = true);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec, bool include_prompt_copy = true);

// Stateful drafters that consume their own verification rows cannot follow a prompt-copy draft.
bool common_speculative_supports_prompt_copy(const common_params_speculative & spec, const llama_model * draft = nullptr);

// true if every drafter of spec can draft a tree for a caller that asks for one (result_parents): DFlash2
bool common_speculative_drafts_trees(const common_speculative * spec);

// maximum initialized model draft length, or -1 unless the chain also has a non-model drafter
int32_t common_speculative_n_max_mixed_model(const common_speculative * spec);

// whether the initialized chain includes a DFlash2 selector (not the DSpine lattice)
bool common_speculative_has_dflash2(const common_speculative * spec);

// Maximum draft that needs no checkpoint; a missing draft context imposes no limit.
inline uint32_t common_speculative_rollback_limit(common_context_seq_rm_type rm, llama_context * ctx) {
    if (rm == COMMON_CONTEXT_SEQ_RM_TYPE_FULL) {
        return 0;
    }
    return rm == COMMON_CONTEXT_SEQ_RM_TYPE_RS ? llama_n_rs_seq(ctx) : UINT32_MAX;
}

// draft-dflash, draft-dflash2 and draft-lilicorr draft n_max_dflash tokens unless n_max is explicit or the draft has a Markov
// head (DSpark); call once the spec types and the draft model path are final
void common_speculative_set_default_n_max(common_params_speculative & spec);

// how many of the n drafts of a lattice path to keep: n_short when the expected accepted tokens of all n drafts do not
// pay for long_cost, the cost of any step past n_short drafts relative to one with n_short. path_p[i] is the probability
// of the path's transition i
size_t common_speculative_lattice_keep(const float * path_p, size_t n, int32_t n_short, float long_cost);

// walk a DFlash2 or LiliCorr candidate lattice into result. Row i of rows (row_stride floats apart, row 0 unused) holds
// top_k candidate token ids, then top_k transition scores per predecessor candidate; the walk starts from candidate 0.
// A greedy walk takes each step's argmax. With rng and result_q, each step samples softmax(scores / temp_sample) and
// appends its candidates and their probabilities to result_q. params.p_min stops the walk, params.n_short and
// params.long_cost shorten a greedy draft (common_speculative_lattice_keep), and a greedy draft below params.n_min is
// dropped. A sampled draft is never shortened or dropped after it is drawn.
void common_speculative_lattice_walk(const float * rows, size_t row_stride, int32_t n_rows, int32_t top_k,
        const common_params_speculative_draft & params, std::mt19937 * rng, float temp_sample, llama_tokens & result,
        std::vector<std::vector<llama_token_data>> * result_q);

// a tree of n_nodes draft tokens from the same lattice: the nodes most likely to be accepted (the product along their
// path of a calibrated estimate from softmax(scores), see the definition), parents before children, sorted by depth.
// parents[i] is an index into result or -1
// est (optional) receives each node's estimate, the product along its path: any set of the nodes of the largest
// estimates is a tree, and their sum is the expected number of accepted drafts
void common_speculative_lattice_tree(const float * rows, size_t row_stride, int32_t n_rows, int32_t top_k, int32_t n_nodes,
        llama_tokens & result, std::vector<int32_t> & parents, std::vector<float> * est = nullptr);

// common_speculative_process for the rows rows[i] of the target's last batch instead of rows 0 .. batch.size() - 1, e.g.
// the accepted path of a tree verify
bool common_speculative_process_rows(common_speculative * spec, const common_batch & batch, const std::vector<int32_t> & rows);

// a sequence's tree in the target batch just submitted, see common_speculative_draft_deferred
struct common_speculative_deferred_seq {
    llama_seq_id seq_id;
    int32_t      root;   // target batch row of the token sampled before the tree
    int32_t      n_rows; // the root and the nodes, consecutive rows
    llama_pos    pos;    // the root's position
};

// greedy trees in the target batch just submitted (tree: token and parent row of each target batch row, -1 at a root):
// the drafter injects each accepted path and drafts the next block (n_draft tokens) from the target's arg-max on the
// device, queued behind the target batch with no host step between them (llama_spec_accept_set). The next
// common_speculative_draft() reads those drafts instead of decoding. The caller removes the draft context's cells past
// each accepted path, and does not inject the paths itself. Returns false when the drafter cannot (nothing submitted)
bool common_speculative_draft_deferred(common_speculative * spec, const std::vector<common_speculative_deferred_seq> & seqs,
        const std::vector<int32_t> & tree, int32_t n_draft);

// validate and resolve the unconditional synthetic acceptance rates
std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max);

// return the conditional synthetic acceptance probabilities
const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec);

common_params common_base_params_to_speculative(const common_params & params);

struct common_speculative_output_limits {
    int32_t total;
    int32_t per_seq;
};

// return the output limits needed for speculative decoding
common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft);

// return true if the target and draft models have compatible vocabs
bool common_speculative_are_compatible(const llama_model * model_tgt, const llama_model * model_dft);

common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq);

void common_speculative_free(common_speculative * spec);

struct common_speculative_draft_params {
    // this flag is used to chain the drafts through all the available implementations
    // after the first successful draft from an implementation, we set it
    //   to false to prevent further drafts for that sequence
    // at the end of the draft() call, all drafting flags will be reset to false
    bool drafting = false;

    // overrides individual configurations (-1 disabled)
    // can be used to constraint the max draft based on the remaining context size
    int32_t n_max = -1;

    llama_pos   pos0;
    llama_token id_last;

    // TODO: remove in the future by keeping track of the prompt from the _begin() call and the consecutive accept calls
    const llama_tokens * prompt;

    // the generated draft from the last _draft() call
    llama_tokens * result;

    // candidate distribution per drafted token; set it to make draft-simple, draft-mtp and draft-dflash2 sample
    std::vector<std::vector<llama_token_data>> * result_q = nullptr;

    // target temperature and seed
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // borrowed for this call; clear probs before drafting, observe the returned prefix after verification
    common_spec_draft_rate * rate_policy = nullptr;

    // materialize the match found for this sequence instead of an ordinary draft
    bool prompt_copy = false;

    // tree drafts (DFlash2 greedy, unless LLAMA_SPEC_TREE=0): set to receive the parent of each token of result, an
    // index into result or -1 for the token after id_last. Tokens come by depth (positions pos0 + 1 + depth). Left empty
    // for a chain
    std::vector<int32_t> * result_parents = nullptr;

    // tree drafts: set to receive the estimate that the target accepts each token's path (see common_speculative_lattice_tree)
    std::vector<float> * result_est = nullptr;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation; prompt_copy is false for a request that cannot draft
// from its prompt, so ngram-copy does not index it
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt, bool prompt_copy = true);

// optionally call before a prompt is processed: pos_end is the position right after the prompt, the first draft's
// anchor. Implementations may skip prompt rows no draft can attend.
void common_speculative_set_prompt_end(common_speculative * spec, llama_seq_id seq_id, llama_pos pos_end);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// Probe the configured prompt-copy producer, without invoking a drafter or modifying its result.
bool common_speculative_match_prompt(common_speculative * spec, llama_seq_id seq_id,
        const llama_tokens & history, llama_token anchor, int32_t cap, float temp);

// generate drafts for the requested sequences; n_max_model caps only model drafters (0 skips them, -1 has no effect)
void common_speculative_draft(common_speculative * spec, int32_t n_max_model = -1);

// whether the most recent draft attempt for this sequence produced a nonempty model draft
bool common_speculative_drafted_by_model(const common_speculative * spec, llama_seq_id seq_id);

// Producer of the current draft, including when it is replayed after a checkpoint restore.
common_speculative_type common_speculative_last_type(const common_speculative * spec, llama_seq_id seq_id);

// informs the speculative context that n_accepted tokens were accepted by the target model
void common_speculative_accept(common_speculative * spec, llama_seq_id, uint16_t n_accepted);

// (optional) get/set internal state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data);
void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data);

// print statistics about the speculative decoding
void common_speculative_print_stats(const common_speculative * spec);

struct common_speculative_deleter {
    void operator()(common_speculative * s) { common_speculative_free(s); }
};

typedef std::unique_ptr<common_speculative, common_speculative_deleter> common_speculative_ptr;

struct common_speculative_init_result {
    common_speculative_init_result(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
    ~common_speculative_init_result();

    llama_model   * model();
    llama_context * context();

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using common_speculative_init_result_ptr = std::unique_ptr<common_speculative_init_result>;

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt);
