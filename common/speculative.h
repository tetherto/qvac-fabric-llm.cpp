#pragma once

#include "llama.h"
#include "common.h"

#include <random>

struct common_speculative;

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
int32_t common_speculative_n_max(const common_params_speculative * spec);

// return the max number of draft tokens from the initialized implementations
int32_t common_speculative_n_max(const common_speculative * spec);

// return true if an initialized implementation fills result_p for its greedy drafts
bool common_speculative_has_draft_p(const common_speculative * spec);

// draft-dflash, draft-dflash2 and draft-lilicorr draft n_max_dflash tokens unless n_max is explicit or the draft has a Markov
// head (DSpark), and a greedy DFlash2 drafter with no draft width option gets auto_width with its block up to
// n_max_dflash2; call once the spec types and the draft model path are final
void common_speculative_set_default_n_max(common_params_speculative & spec);

// the lattice walk's params: with auto_width, a caller that does not pick the draft width per step cuts at
// p_cum_min_dflash2
common_params_speculative_draft common_speculative_walk_params(const common_params_speculative_draft & params, bool picks_width);

// how many of the n drafts of a lattice path to keep: n_short when the expected accepted tokens of all n drafts do not
// pay for long_cost, the cost of any step past n_short drafts relative to one with n_short. path_p[i] is the probability
// of the path's transition i
size_t common_speculative_lattice_keep(const float * path_p, size_t n, int32_t n_short, float long_cost);

// walk a DFlash2 or LiliCorr candidate lattice into result. Row i of rows (row_stride floats apart, row 0 unused) holds
// top_k candidate token ids, then top_k transition scores per predecessor candidate; the walk starts from candidate 0.
// A greedy walk takes each step's argmax. With rng and result_q, each step samples softmax(scores / temp_sample) and
// appends its candidates and their probabilities to result_q. params.p_min stops the walk, params.p_cum_min stops a
// greedy walk before the token that takes the product of its probabilities below it, params.n_short and
// params.long_cost shorten a greedy draft (common_speculative_lattice_keep), and a greedy draft below params.n_min is
// dropped. A sampled draft is never shortened or dropped after it is drawn. A greedy walk with result_p (empty on
// entry, like result) leaves there the probability of each token it keeps.
void common_speculative_lattice_walk(const float * rows, size_t row_stride, int32_t n_rows, int32_t top_k,
        const common_params_speculative_draft & params, std::mt19937 * rng, float temp_sample, llama_tokens & result,
        std::vector<std::vector<llama_token_data>> * result_q, std::vector<float> * result_p = nullptr);

// cut a draft to at most n tokens, with its candidates and probabilities when the drafter filled them
void common_speculative_cut_draft(llama_tokens & draft, std::vector<std::vector<llama_token_data>> * draft_q,
        std::vector<float> * draft_p, size_t n);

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

    // the target's temp and seed, read only when the drafter samples probabilistically
    float    temp = 1.0f;
    uint32_t seed = LLAMA_DEFAULT_SEED;

    // the drafter's probability of each greedy drafted token; lattice drafters fill it when set
    std::vector<float> * result_p = nullptr;
};

common_speculative_draft_params & common_speculative_get_draft_params(common_speculative * spec, llama_seq_id seq_id);

// optionally call once at the beginning of a new generation
void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt);

// optionally call before a prompt is processed: pos_end is the position right after the prompt, the first draft's
// anchor. Implementations may skip prompt rows no draft can attend.
void common_speculative_set_prompt_end(common_speculative * spec, llama_seq_id seq_id, llama_pos pos_end);

// process the batch and update the internal state of the speculative context
bool common_speculative_process(common_speculative * spec, const common_batch & batch);

// generate drafts for the sequences specified with `common_speculative_get_draft_params`
void common_speculative_draft(common_speculative * spec);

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
