#include "speculative.h"

#include "common.h"
#include "ggml.h"
#include "ggml-cpp.h"
#include "llama.h"
#include "log.h"
#include "ngram-cache.h"
#include "ngram-copy.h"
#include "ngram-map.h"
#include "ngram-mod.h"
#include "sampling.h"
#include "spec-draft-rate.h"

#include "../src/llama-ext.h" // staging API: llama_model_is_dspine

#include <algorithm>
#include <cassert>
#include <cmath>
#include <queue>
#include <tuple>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <cinttypes>

#define SPC_DBG(fmt, ...) LOG_DBG("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_TRC(fmt, ...) LOG_TRC("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_INF(fmt, ...) LOG_INF("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_WRN(fmt, ...) LOG_WRN("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_ERR(fmt, ...) LOG_ERR("spec %12.*s: " fmt, 12, __func__, __VA_ARGS__)
#define SPC_CNT(fmt, ...) LOG_CNT(""              fmt,               __VA_ARGS__)

#define SPEC_VOCAB_MAX_SIZE_DIFFERENCE  128
#define SPEC_VOCAB_CHECK_START_TOKEN_ID 5

// Rebuild seq_id's draft sampler at the target's temperature: rejection weighs q against p, so
// both have to sample alike. Only temp and seed carry over; the draft keeps its own top_k.
static void spec_retune(
        std::vector<common_sampler_ptr> & smpls,
        std::vector<common_params_sampling> & cfg,
        const llama_model * model,
        llama_seq_id seq_id,
        float temp,
        uint32_t seed) {
    if (cfg.size() != smpls.size()) {
        const size_t n_old = cfg.size();
        cfg.resize(smpls.size());

        // the initial sampler has no temperature, so no request may match the cache and skip a rebuild
        for (size_t i = n_old; i < cfg.size(); ++i) {
            cfg[i].temp = NAN;
        }
    }

    auto & cur = cfg[seq_id];

    if (cur.temp == temp && cur.seed == seed) {
        return;
    }

    cur.temp = temp;
    cur.seed = seed;

    common_params_sampling sparams;
    sparams.no_perf  = false;
    sparams.top_k    = 10;
    sparams.temp     = cur.temp;
    // must be explicit, the default reseeds at random; mixed so it differs from the target's
    sparams.seed     = cur.seed == LLAMA_DEFAULT_SEED ? cur.seed : cur.seed ^ 0x85ebca6bu;
    sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K, COMMON_SAMPLER_TYPE_TEMPERATURE };

    smpls[seq_id].reset(common_sampler_init(model, sparams));
}

const std::map<std::string, common_speculative_type> common_speculative_type_from_name_map = {
    {"none",           COMMON_SPECULATIVE_TYPE_NONE},
    {"draft-simple",   COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE},
    {"draft-eagle3",   COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3},
    {"draft-mtp",      COMMON_SPECULATIVE_TYPE_DRAFT_MTP},
    {"draft-dflash",   COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH},
    {"draft-dspark",   COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK},
    {"draft-dflash2",  COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2},
    {"draft-lilicorr", COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR},
    {"ngram-simple",   COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE},
    {"ngram-map-k",    COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K},
    {"ngram-map-k4v",  COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V},
    {"ngram-mod",      COMMON_SPECULATIVE_TYPE_NGRAM_MOD},
    {"ngram-cache",    COMMON_SPECULATIVE_TYPE_NGRAM_CACHE},
    {"ngram-copy",     COMMON_SPECULATIVE_TYPE_NGRAM_COPY},
};

static std::string common_speculative_get_devices_str(const std::vector<ggml_backend_dev_t> & devices) {
    std::string result;
    for (size_t i = 0; i < devices.size(); i++) {
        if (devices[i] == nullptr) {
            continue;
        }
        if (!result.empty()) result += ", ";
        result += ggml_backend_dev_name(devices[i]);
    }
    return result.empty() ? "default" : result;
}

struct common_speculative_config {
    common_speculative_type type;
    common_params_speculative params;

    common_speculative_config(common_speculative_type t,
            const common_params_speculative & p = common_params_speculative{}) : type(t), params(p) {}
};

bool common_speculative_are_compatible(
    const llama_model * model_tgt,
    const llama_model * model_dft) {
    const llama_vocab * vocab_tgt = llama_model_get_vocab(model_tgt);
    const llama_vocab * vocab_dft = llama_model_get_vocab(model_dft);

    const auto vocab_type_tgt = llama_vocab_type(vocab_tgt);
    SPC_DBG("vocab_type tgt: %d\n", vocab_type_tgt);

    const auto vocab_type_dft = llama_vocab_type(vocab_dft);
    SPC_DBG("vocab_type dft: %d\n", vocab_type_dft);

    if (vocab_type_tgt != vocab_type_dft) {
        SPC_WRN("draft model vocab type must match target model to use speculation but "
                "vocab_type_dft = %d while vocab_type_tgt = %d\n", vocab_type_dft, vocab_type_tgt);
        return false;
    }

    if (llama_vocab_get_add_bos(vocab_tgt) != llama_vocab_get_add_bos(vocab_dft) ||
        (llama_vocab_get_add_bos(vocab_tgt) && llama_vocab_bos(vocab_tgt) != llama_vocab_bos(vocab_dft))) {
        SPC_WRN("draft model bos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_bos(vocab_tgt), llama_vocab_get_add_bos(vocab_dft),
                llama_vocab_bos(vocab_tgt), llama_vocab_bos(vocab_dft));
        return false;
    }

    if (llama_vocab_get_add_eos(vocab_tgt) != llama_vocab_get_add_eos(vocab_dft) ||
        (llama_vocab_get_add_eos(vocab_tgt) && llama_vocab_eos(vocab_tgt) != llama_vocab_eos(vocab_dft))) {
        SPC_WRN("draft model eos tokens must match target model to use speculation. add: %d - %d, id: %d - %d)\n",
                llama_vocab_get_add_eos(vocab_tgt), llama_vocab_get_add_eos(vocab_dft),
                llama_vocab_eos(vocab_tgt), llama_vocab_eos(vocab_dft));
        return false;
    }

    {
        const int n_vocab_tgt = llama_vocab_n_tokens(vocab_tgt);
        const int n_vocab_dft = llama_vocab_n_tokens(vocab_dft);
        const int vocab_diff  = n_vocab_tgt > n_vocab_dft
            ? n_vocab_tgt - n_vocab_dft
            : n_vocab_dft - n_vocab_tgt;

        if (vocab_diff > SPEC_VOCAB_MAX_SIZE_DIFFERENCE) {
            SPC_DBG("draft model vocab must closely match target model to use speculation but "
                    "target vocab size %d does not match draft vocab size %d - difference %d, max allowed %d\n",
                    n_vocab_tgt, llama_vocab_n_tokens(vocab_dft), vocab_diff, SPEC_VOCAB_MAX_SIZE_DIFFERENCE);
            return false;
        }

        for (int i = SPEC_VOCAB_CHECK_START_TOKEN_ID; i < std::min(n_vocab_tgt, n_vocab_dft); ++i) {
            const char * token_text_tgt = llama_vocab_get_text(vocab_tgt, i);
            const char * token_text_dft = llama_vocab_get_text(vocab_dft, i);

            if (std::strcmp(token_text_tgt, token_text_dft) != 0) {
                SPC_DBG("draft model vocab must match target model to use speculation but "
                        "token %d content differs - target '%s', draft '%s'\n", i,
                        common_token_to_piece(vocab_tgt, i).c_str(),
                        common_token_to_piece(vocab_dft, i).c_str());
                return false;
            }
        }
    }

    return true;
}

using common_speculative_draft_params_vec = std::vector<common_speculative_draft_params>;

// state of an implementation of speculative decoding
//
// each implementation has a unique type and a state that is implementation-specific
// in a subclass of common_speculative_impl
struct common_speculative_impl {
    const common_speculative_type type;

    uint32_t n_seq;
    int32_t n_max; // maximum draft length after implementation-specific limits
    bool is_dflash2 = false; // DSpine shares the DFlash2 implementation but has a different lattice

    size_t n_call_begin  = 0; // number of times this implementation was called for refresh.
    size_t n_call_draft  = 0; // number of times this implementation was called for generation.
    size_t n_call_accept = 0; // number of times this implementation was called for accumulation.

    size_t n_gen_drafts = 0; // number of times a draft or part was generated by this implementation.
    size_t n_acc_drafts = 0; // number of times a draft or part was accepted by the target model.
    size_t n_gen_tokens = 0; // number of tokens generated by this implementation.
    size_t n_acc_tokens = 0; // number of tokens accepted by the target model.

    std::vector<size_t> n_acc_tokens_per_pos; // number of tokens accepted per draft position.

    // TODO: track performance of most recent calls
    const bool gen_perf = true; // whether to generate performance stats.

    int64_t t_begin_us  = 0; // total time spent in refresh of this implementation in microseconds.
    int64_t t_draft_us  = 0; // total time spent in generating drafts in this implementation in microseconds.
    int64_t t_accept_us = 0; // total time spent in accumulation of this implementation in microseconds.

    common_speculative_impl(common_speculative_type type, uint32_t n_seq, int32_t n_max) : type(type), n_seq(n_seq), n_max(n_max) {}

    virtual ~common_speculative_impl() = default;

    virtual void begin(llama_seq_id seq_id, const llama_tokens & prompt) = 0;

    // prompt_copy is false when the request can never draft from its prompt
    virtual void begin_request(llama_seq_id seq_id, const llama_tokens & prompt, bool /*prompt_copy*/) {
        begin(seq_id, prompt);
    }

    virtual bool process(const common_batch & batch) = 0;

    // set by common_speculative_process_rows: the target row of batch entry i is (*rows_map)[i]
    const std::vector<int32_t> * rows_map = nullptr;

    virtual void draft(common_speculative_draft_params_vec & dparams, int32_t n_draft_max) = 0;

    virtual void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) = 0;

    // see common_speculative_draft_deferred
    virtual bool draft_deferred(const std::vector<common_speculative_deferred_seq> & /*seqs*/, const std::vector<int32_t> & /*tree*/,
            int32_t /*n_draft*/) { return false; }

    // (optional) serialize/restore per-seq internal state (e.g. eagle3's deferred boundary).
    virtual bool get_state(llama_seq_id /*seq_id*/, std::vector<uint8_t> & /*data*/) const { return false; }
    virtual void set_state(llama_seq_id /*seq_id*/, const std::vector<uint8_t> & /*data*/) {}

    // (optional) position right after the prompt about to be processed for seq_id
    virtual void set_prompt_end(llama_seq_id /*seq_id*/, llama_pos /*pos_end*/) {}
};

struct common_speculative_impl_draft_simple : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;

    // zero row at the draft input width, stands in for target embeddings the draft cannot read
    std::vector<float> zeros;
    bool zeros_warned = false; // the substitution is reported once

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    common_speculative_impl_draft_simple(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_dft = this->params.ctx_dft;
        auto * ctx_tgt = this->params.ctx_tgt;

        if (!ctx_dft) {
            throw std::runtime_error("draft-simple requires a draft context");
        }

        zeros.assign(llama_model_n_embd_inp(llama_get_model(ctx_dft)), 0.0f);

        SPC_TRC("%s", "adding speculative implementation 'draft-simple'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f\n", this->params.n_max, this->params.n_min, this->params.p_min);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        // TODO: optimize or pass from outside?
        // {
        //     common_params_sampling params;
        //     params.no_perf = false;
        //
        //     params.top_k = 40;
        //     params.top_p = 0.9;
        //
        //     params.samplers = {
        //         COMMON_SAMPLER_TYPE_TOP_K,
        //         COMMON_SAMPLER_TYPE_TOP_P,
        //         COMMON_SAMPLER_TYPE_INFILL,
        //     };
        //
        //     result->smpl = common_sampler_init(llama_get_model(ctx_dft), params);
        // }

        smpls.resize(n_seq);
        for (auto & smpl : smpls) {
            common_params_sampling params;
            params.no_perf = false;
            params.top_k = 10;
            params.samplers.assign(1, COMMON_SAMPLER_TYPE_TOP_K);

            smpl.reset(common_sampler_init(llama_get_model(ctx_dft), params));
        }

        const bool vocab_cmpt = common_speculative_are_compatible(llama_get_model(ctx_tgt), llama_get_model(ctx_dft));
        SPC_DBG("vocab_cmpt = %d\n", vocab_cmpt);

        if (!vocab_cmpt) {
            SPC_ERR("%s", "the target and draft vocabs are not compatible\n");

            throw std::runtime_error("draft model vocab type must match target model to use speculation");
        }

        if (n_seq != llama_n_seq_max(ctx_dft)) {
            SPC_ERR("n_seq mismatch: %d != %d\n", n_seq, llama_n_seq_max(ctx_dft));

            throw std::runtime_error("the draft model number of sequences is incompatible with the speculative n_seq");
        }
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());
    }

    bool process(const common_batch & batch_in) override {
        auto * ctx_dft = params.ctx_dft;

        // copy the entries to a batch owned by the draft context, only the last token is output
        batch.clear();
        const int32_t n_tokens = batch_in.size();
        for (int32_t k = 0; k < n_tokens; ++k) {
            const auto & t = batch_in.tokens[k];
            const bool output = k == n_tokens - 1;
            if (t.id != LLAMA_TOKEN_NULL) {
                const int32_t idx = batch.add(t.id, t.pos[0], t.seq_id, output);
                if (t.embd.data) {
                    batch.set_embd(idx, t.embd);
                }
            } else {
                // mtmd input is projected by the target encoder, a draft with a different width cannot read it
                // it gets zeros instead, keeping its positions contiguous
                // ref: https://github.com/ggml-org/llama.cpp/pull/29385#discussion_r4124743243
                const size_t n_embd = t.embd.n_rows * t.embd.n_embd;
                const bool same_width = n_embd == zeros.size();
                if (!same_width && !zeros_warned) {
                    SPC_WRN("target embeddings of size %zu do not fit the draft input width %zu, "
                            "the draft receives zero rows for them and drafts after multimodal input will be poor\n",
                            n_embd, zeros.size());
                    zeros_warned = true;
                }
                const llama_embd embd = same_width ? t.embd : llama_embd{ zeros.data(), 1, zeros.size() };
                batch.add_embd(embd, t.pos.data(), t.seq_id, output);
            }
        }

        if (batch.size() == 0) {
            return true;
        }

        const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());

        if (ret != 0) {
            SPC_ERR("failed to decode draft batch, ret = %d\n", ret);

            return false;
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t n_draft_max) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            batch.add(dp.id_last, dp.pos0, seq_id, true);
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_batch, true);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                if ((n_draft_max <= (int) result.size()) ||
                    (dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                batch.add(id, dp.pos0 + i + 1, seq_id, true);
            }

            if (batch.size() == 0) {
                break;
            }

            // evaluate the drafted tokens on the draft model
            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (auto & dp : dparams) {
            if (!dp.drafting) {
                continue;
            }

            // a sampled draft keeps its prefix: where p_min stops it depends on the tokens it sampled, so dropping a
            // short one would hand the verifier drafts whose tokens no longer follow their q
            if (!dp.result_q && dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};


// EAGLE3 speculative decoding state
//
// Input of draft decoder: (This is different compared to MTP)
//   At "pos P", the decoder takes input pair (t_{P+1}, g_P), with RoPE at P.
//     - t_{P+1} = token at sequence pos P+1 (the *next* token after P)
//     - g_P     = encoder output = projection of target's extracted hidden states at P
//
// Deferred boundary (MTP doesn't have this issue):
//   Within a single process() call with n_tokens, we can only write decoder KV for
//   training pos 0..n_tokens-2. The last training pos (n_tokens-1) needs t_{n_tokens}
//   which lies *outside* this batch — it is the token target will sample next or the first token from next ubatch.
//   So the last training pos of each process() call is *deferred* to whichever next call has
//   the missing token in hand:
//     - multi-ubatch prefill: the next process()'s first token completes the pair
//                              (handled by the per-seq "cross-ubatch bridge")
//     - single-ubatch prefill / after verify: draft()'s seed step uses "dp.id_last"
//                              (target's freshest sample) to complete the pair
//
// Per-seq carry-over state:
//   pending_g_last    [n_embd_dec]  ┐  the deferred boundary's (g, pos). Set by
//   pending_pos_last  llama_pos     ┘  process() at end of ubatch (= last row);
//                                       rebased by accept() to first-non-accepted pos.
//   verify_g          [N × n_embd_dec] snapshot of process()'s encoder output;
//   verify_pos_first  llama_pos         consumed by accept() to recover the right
//   verify_g_rows     int32_t           pending_g_last row for any n_accepted value.
//
// Performance is overall good but there is waste in verify cycle:
//   process() runs encoder + decoder on the *full* verify batch including rows for
//   rejected drafts. The KV at those positions is then dropped.
//
// TODO: Not sure if we need optimization for this waste?
// If so we may need hybrid stash:
//      in verify mode, have process() only stash features and let draft() seed run
//      encoder+decoder on n_accepted+1 rows).
struct common_speculative_impl_draft_eagle3 : public common_speculative_impl {
    common_params_speculative_draft params;
    common_batch batch;     // decoder input, (token, g_embd) pairs
    common_batch batch_enc; // encoder input, built from the extracted target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;       // draft hidden size
    int32_t n_embd_enc = 0;       // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;       // target model hidden size
    int32_t n_layer_tgt = 0;      // target model layer count

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // [per-seq] deferred boundary state
    std::vector<std::vector<float>> pending_g_last;
    std::vector<llama_pos>          pending_pos_last;

    // [per-seq] snapshot of the most recent process()'s encoder output
    std::vector<std::vector<float>> verify_g;         // [n_seq][n_rows * n_embd_dec]
    std::vector<llama_pos>          verify_pos_first; // [n_seq] — pos of verify_g[seq][0]
    std::vector<int32_t>            verify_g_rows;    // [n_seq] — number of rows

    // scratch buffer for concatenated target features [n_tokens, n_embd_enc]
    std::vector<float> features_buf;
    std::vector<float> g_embd_buf;

    common_speculative_impl_draft_eagle3(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        SPC_TRC("%s", "adding speculative implementation 'draft-eagle3'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%f, backend_sampling=%d\n", params.draft.n_max, params.draft.n_min, params.draft.p_min, (int) params.draft.backend_sampling);

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "EAGLE3 requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        if (target_layer_ids_n != 3) {
            throw std::runtime_error("draft model is not eagle3 (expected 3 extract layers, got " +
                                     std::to_string(target_layer_ids_n) + ")");
        }

        n_embd_tgt = llama_model_n_embd(model_tgt);
        n_embd_dec = llama_model_n_embd(model_dft);
        n_embd_enc = (int32_t) target_layer_ids_n * n_embd_tgt;
        n_layer_tgt = llama_model_n_layer(model_tgt);

        batch     = common_batch(ctx_dft);
        batch_enc = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' hidden states
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            if (target_layer_ids[k] < n_layer_tgt) {
                llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
            } else if (target_layer_ids[k] == n_layer_tgt) {
                llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ false);
            } else {
                GGML_ABORT("EAGLE3: target layer id %d exceeds target n_layer %d", target_layer_ids[k], n_layer_tgt);
            }
        }

        // turn on extraction of the draft model's pre-norm hidden state
        // (used both for the encoder output g_embd and the decoder pre-norm output).
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        pending_g_last.assign(n_seq, std::vector<float>(n_embd_dec, 0.0f));
        pending_pos_last.assign(n_seq, -1);

        verify_g.assign(n_seq, std::vector<float>());
        verify_pos_first.assign(n_seq, -1);
        verify_g_rows.assign(n_seq, 0);
    }

    ~common_speculative_impl_draft_eagle3() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }
        // expected state after prefill: ctx_dft has pos 0..N-2 (last position is deferred to
        // draft()'s seed step). Warn only if more than one position is missing.
        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
        if (pos_max < N - 2) {
            SPC_WRN("ctx_dft pos_max=%d < N-2=%d — process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 2);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() || batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // i_batch_beg[seq] / i_batch_end[seq]: inclusive batch indices of this seq's
        // first/last token in batch_in. Assumes per-seq tokens are contiguous within
        // the ubatch (server's default ordering).
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        // Interleave each extract_layer's hidden state into a contiguous buffer of
        // shape [n_tokens, target_layer_ids_n * n_embd_tgt]. Then run EAGLE3 encoder
        // to get one g_embd row per token.
        features_buf.resize((size_t) n_tokens * n_embd_enc, 0.0f);

        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            const float * layer = target_layer_ids[k] < n_layer_tgt
                ? llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k])
                : llama_get_embeddings_nextn(ctx_tgt);
            if (!layer) {
                GGML_ABORT("EAGLE3: target layer %d input not extracted.", target_layer_ids[k]);
            }
            for (int32_t i = 0; i < n_tokens; ++i) {
                float * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                const float * src = layer + (size_t) i * n_embd_tgt;
                std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
            }
        }

        g_embd_buf.resize((size_t) n_tokens * n_embd_dec);

        // llama_process() requires the full encoder batch to fit in n_ubatch.
        // Allow batch > ubatch: eagle3's per-token encoder can be chunked safely.
        const int32_t n_ubatch_dft = (int32_t) llama_n_ubatch(ctx_dft);
        for (int32_t i = 0; i < n_tokens; i += n_ubatch_dft) {
            const int32_t n_chunk = std::min(n_ubatch_dft, n_tokens - i);

            // the per-token encoder does not use positions, generate placeholder ones from the memory state
            batch_enc.clear();
            llama_pos pos = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), 0) + 1;
            for (int32_t j = 0; j < n_chunk; ++j) {
                batch_enc.add_embd({ features_buf.data() + (size_t) (i + j) * n_embd_enc, 1, (size_t) n_embd_enc }, &pos, 0, true);
                pos++;
            }

            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_ENCODE, batch_enc.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                        rc, (int) n_chunk, (int) i);
                return false;
            }

            // g_embd has shape [n_chunk, n_embd_dec] in ctx_dft's pre-norm embeddings buffer.
            const float * g_embd_chunk = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(g_embd_chunk && "EAGLE3 encoder produced no output.");
            std::memcpy(g_embd_buf.data() + (size_t) i * n_embd_dec,
                        g_embd_chunk,
                        (size_t) n_chunk * n_embd_dec * sizeof(float));
        }

        const float * g_embd = g_embd_buf.data();

        const size_t row_bytes = (size_t) n_embd_dec * sizeof(float);

        // EAGLE3 decoder input convention: at memory pos P the input pair is
        // (token[P+1], g_embd[P]). This shifts the token index "left by one" relative to g_embd.
        //
        // Per seq, in order:
        //   (a) cross-ubatch bridge — when applicable, write the previously-deferred
        //       pos using this ubatch's first token + pending_g_last.
        //   (b) main write loop — for k in [beg, end-1], write (token[k+1], g_embd[k])
        //       at pos[k]. The last training pos (k=end) is left unwritten = new
        //       deferred boundary, completed by the next process() or draft() call.
        //   (c) refresh deferred state — stash this ubatch's full g_embd into verify_g,
        //       update pending_g_last / pending_pos_last to the last row.
        batch.clear();

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            const int32_t beg = i_batch_beg[seq_id];
            const int32_t end = i_batch_end[seq_id];
            if (beg < 0 || end < 0) {
                continue;
            }

            // cross-ubatch bridge — complete the prior ubatch's deferred boundary.
            // Fires iff all three preconditions hold:
            //   1) pending_pos_last >= 0
            //   2) pending_pos_last + 1 == pos[beg]
            //   3) pending_pos_last > dft_pos_max // TODO: is this check needed?
            const llama_pos pending_pos = pending_pos_last[seq_id];
            if (pending_pos >= 0 && pending_pos + 1 == batch_in.tokens[beg].pos[0]) {
                const llama_pos dft_pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);
                if (pending_pos > dft_pos_max) {
                    const int32_t idx = batch.add(batch_in.tokens[beg].id, pending_pos, seq_id, /*output=*/ false);
                    batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
                }
            }

            for (int32_t k = beg; k < end; ++k) {
                const int32_t idx = batch.add(batch_in.tokens[k + 1].id, batch_in.tokens[k].pos[0], seq_id, /*output=*/ false);
                batch.set_embd(idx, { g_embd + (size_t) k * n_embd_dec, 1, (size_t) n_embd_dec });
            }

            // refresh deferred state
            const int32_t n_rows = end - beg + 1;
            verify_pos_first[seq_id] = batch_in.tokens[beg].pos[0];
            pending_pos_last[seq_id] = batch_in.tokens[end].pos[0];
            verify_g_rows[seq_id]    = n_rows;
            verify_g[seq_id].resize((size_t) n_rows * n_embd_dec, 0.0f);
            std::memcpy(verify_g[seq_id].data(),       g_embd + (size_t) beg * n_embd_dec, row_bytes * n_rows);
            std::memcpy(pending_g_last[seq_id].data(), g_embd + (size_t) end * n_embd_dec, row_bytes);
        }

        if (batch.size() > 0) {
            const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (rc != 0) {
                SPC_ERR("llama_process(ctx_dft) failed rc=%d (n_tokens=%d, ubatch_pos[0]=%d)\n",
                        rc, (int) batch.size(), (int) batch_in.tokens[0].pos[0]);
                return false;
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t n_draft_max) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        // Complete the deferred boundary pair (dp.id_last, pending_g_last) at memory
        // pos pending_pos_last. dp.id_last is target's freshest sample (= corrected
        // token after verify, or first generated token after prefill), matching the
        // EAGLE3 input convention (token[P+1], g_embd[P]) at pos P.
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }
            if (pending_pos_last[seq_id] < 0) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            common_sampler_reset(smpls[seq_id].get());

            llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, pending_pos_last[seq_id], -1);

            const int32_t idx = batch.add(dp.id_last, pending_pos_last[seq_id], seq_id, true);
            batch.set_embd(idx, { pending_g_last[seq_id].data(), 1, (size_t) n_embd_dec });
        }

        if (batch.size() == 0) {
            return;
        }

        int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
        if (ret != 0) {
            SPC_ERR("llama_process returned %d\n", ret);
            return;
        }

        int i = 0;

        while (n_drafting > 0) {
            int i_batch = 0;

            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                common_sampler_sample(smpl, ctx_dft, i_batch, true);
                // pre-norm hidden state of this position becomes g_embd for the next step
                const float * prenorm = llama_get_embeddings_nextn_ith(ctx_dft, i_batch);
                ++i_batch;

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                const llama_token id = cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                // (configurable via --spec-draft-p-min, set to 0.0 to disable early-stop)
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (n_draft_max <= (int) result.size()) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                const int32_t idx = batch.add(id, pending_pos_last[seq_id] + (i + 1), seq_id, true);
                batch.set_embd(idx, { prenorm, 1, (size_t) n_embd_dec });
            }

            if (batch.size() == 0) {
                break;
            }

            ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            ++i;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            if (dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_g_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_g = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos_last[seq_id] = verify_pos_first[seq_id] + i_g;
        std::memcpy(pending_g_last[seq_id].data(),
                    verify_g[seq_id].data() + (size_t) i_g * n_embd_dec,
                    (size_t) n_embd_dec * sizeof(float));
    }

    // we only need to stash the deferred boundary's g_embd row for recurrent/hybrid targets:
    // their single-position checkpoints drop it on restore
    bool need_boundary_stash() const {
        const llama_model * model_tgt = llama_get_model(params.ctx_tgt);
        return llama_model_is_recurrent(model_tgt) || llama_model_is_hybrid(model_tgt);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (!need_boundary_stash()) {
            return false;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq || pending_pos_last[seq_id] < 0) {
            return false;
        }

        const llama_pos          pos = pending_pos_last[seq_id];
        const std::vector<float> & g = pending_g_last[seq_id];

        data.resize(sizeof(llama_pos) + g.size() * sizeof(float));
        std::memcpy(data.data(),                     &pos,     sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), g.data(), g.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (!need_boundary_stash()) {
            return;
        }
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }
        if (data.size() != sizeof(llama_pos) + (size_t) n_embd_dec * sizeof(float)) {
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));

        pending_pos_last[seq_id] = pos;
        pending_g_last[seq_id].resize(n_embd_dec);
        std::memcpy(pending_g_last[seq_id].data(), data.data() + sizeof(llama_pos), (size_t) n_embd_dec * sizeof(float));
    }
};

// softmax of a lattice row's transition scores at its argmax, i.e. 1 / sum(exp(s_k - s_max))
static float lattice_argmax_prob(const float * scores, int32_t n, int32_t i_max) {
    float sum = 0.0f;
    for (int32_t k = 0; k < n; ++k) {
        sum += std::exp(scores[k] - scores[i_max]);
    }
    return 1.0f / sum;
}

// expected accepted drafts among the first n transitions of a lattice path
static float lattice_expected_accepted(const float * path_p, size_t n) {
    float p_all = 1.0f;
    float sum   = 0.0f;
    for (size_t i = 0; i < n; ++i) {
        p_all *= path_p[i];
        sum   += p_all;
    }
    return sum;
}

size_t common_speculative_lattice_keep(const float * path_p, size_t n, int32_t n_short, float long_cost) {
    if (n_short <= 0 || n <= (size_t) n_short) {
        return n;
    }
    // every step also yields the target's own next token
    const float tokens_long  = 1.0f + lattice_expected_accepted(path_p, n);
    const float tokens_short = 1.0f + lattice_expected_accepted(path_p, (size_t) n_short);
    return tokens_long >= long_cost * tokens_short ? n : (size_t) n_short;
}

static double lattice_draw(std::mt19937 & rng) {
    return std::uniform_real_distribution<double>(0.0, 1.0)(rng);
}

static void lattice_walk(const float * rows, size_t row_stride, int32_t n_rows, int32_t top_k, int32_t n_min,
        const common_params_speculative_draft & params, std::mt19937 * rng, float temp_sample, llama_tokens & result,
        std::vector<std::vector<llama_token_data>> * result_q, common_spec_draft_rate * rate_policy) {
    const bool sample = rng && result_q;

    // greedy keeps temperature 1, sampling uses the target's
    const float temp = sample ? temp_sample : 1.0f;

    std::vector<float>   probs;
    std::vector<int32_t> sorted_idx;

    // the keep rule reads transitions past the drafts it keeps, so on a sampled draft it would keep a token
    // depending on the token's own continuation, and the verifier's q would no longer be its distribution
    const bool save_p = rate_policy || (params.n_short > 0 && !sample);
    const bool read_p = save_p || params.p_min > 0.0f;

    int32_t predecessor = 0;
    std::vector<float> scratch;
    auto & path_p = rate_policy ? rate_policy->probs : scratch;
    if (save_p && n_rows > 1) {
        path_p.reserve(n_rows - 1);
    }
    for (int32_t i = 1; i < n_rows; ++i) {
        const float * row = rows + (size_t) i * row_stride;
        const float * scores = row + top_k + (size_t) predecessor * top_k;

        predecessor = (int32_t) std::distance(scores,
                std::max_element(scores, scores + top_k));
        float p = 0.0f;
        if (sample) {
            // softmax(scores / temp) at the argmax, i.e. 1 / sum(exp((s_k - s_max) / temp))
            probs.resize(top_k);
            float sum = 0.0f;
            for (int32_t k = 0; k < top_k; ++k) {
                probs[k] = std::exp((scores[k] - scores[predecessor]) / temp);
                sum += probs[k];
            }
            p = 1.0f / sum;
            for (int32_t k = 0; k < top_k; ++k) {
                probs[k] /= sum;
            }
        } else if (read_p) {
            p = lattice_argmax_prob(scores, top_k, predecessor);
        }
        if (read_p) {
            if (!rate_policy && p < params.p_min) {
                break;
            }
            if (save_p) {
                path_p.push_back(p);
            }
        }
        if (sample) {
            // ggml_top_k leaves candidates unordered, so walk them by token id to keep a seed's draft stable
            sorted_idx.resize(top_k);
            for (int32_t k = 0; k < top_k; ++k) {
                sorted_idx[k] = k;
            }
            std::sort(sorted_idx.begin(), sorted_idx.end(), [row](int32_t a, int32_t b) { return row[a] < row[b]; });

            // a round-off overshoot keeps the argmax, which has q > 0
            double u = lattice_draw(*rng);
            for (const int32_t k : sorted_idx) {
                u -= probs[k];
                if (u < 0.0) {
                    predecessor = k;
                    break;
                }
            }

            auto & q = result_q->emplace_back();
            q.reserve(top_k);
            for (int32_t k = 0; k < top_k; ++k) {
                q.push_back({ (llama_token) row[k], scores[k], probs[k] });
            }
        }
        result.push_back((llama_token) row[predecessor]);
    }
    if (rate_policy) {
        // Price the full proposal after all walks in the draft batch.
        return;
    }
    if (save_p) {
        result.resize(common_speculative_lattice_keep(path_p.data(), result.size(), params.n_short, params.long_cost));
    }

    // where p_min stops a sampled walk depends on the tokens it sampled, so dropping a short sampled draft would hand
    // the verifier drafts whose tokens no longer follow their q; it keeps the sampled prefix instead
    if (!sample && result.size() < (size_t) n_min) {
        result.clear();
    }
}

void common_speculative_lattice_tree(const float * rows, size_t row_stride, int32_t n_rows, int32_t top_k, int32_t n_nodes,
        llama_tokens & result, std::vector<int32_t> & parents, std::vector<float> * est) {
    result.clear();
    parents.clear();
    if (est) {
        est->clear();
    }

    // a candidate of draft probability q at depth d is accepted, once its parent is, with probability
    // p = sigmoid(slope * logit(q) + b_d) (the last b for deeper rows), capped by what the siblings before it leave of 1.
    // The nodes are the largest products of p along their paths. The default is a fit for one pair only, the target's
    // greedy choices on Qwen4-35B-A3B with the RadixArk DFlash2 draft (3,532 steps of 16 essays): there the draft's top
    // candidate at q 0.70 is accepted at 0.63 at depth 1, at q 0.58 only at 0.35 at depth 7, so trusting q builds chains
    // too deep. Other targets and drafts need their own fit: LLAMA_SPEC_TREE_CAL="slope,b_1,..,b_n" ('/' also
    // separates) overrides it, a single value ranks by q. A list that does not parse keeps the default
    static const std::vector<float> cal = [] {
        const std::vector<float> cal_qwen4_35b_a3b_dflash2 = { 0.829f, -0.44f, -0.71f, -0.90f, -0.98f, -1.10f, -1.16f, -1.09f };
        const char * e = getenv("LLAMA_SPEC_TREE_CAL");
        if (e == nullptr) {
            return cal_qwen4_35b_a3b_dflash2;
        }
        std::string str = e;
        std::replace(str.begin(), str.end(), '/', ','); // '/' also separates, for env lists split at commas
        std::vector<float> v;
        for (const auto & x : string_split<std::string>(str, ',')) {
            const std::string s = string_strip(x);
            char * end = nullptr;
            const float f = std::strtof(s.c_str(), &end);
            if (s.empty() || end != s.c_str() + s.size() || !std::isfinite(f)) {
                LOG_WRN("%s: LLAMA_SPEC_TREE_CAL=\"%s\" is not a list of numbers, the default is kept\n",
                        "common_speculative_lattice_tree", e);
                return cal_qwen4_35b_a3b_dflash2;
            }
            v.push_back(f);
        }
        return v;
    }();

    // q is kept this far inside (0, 1), so that logit(q) stays finite at q = 0 or 1
    static constexpr float q_eps = 1e-7f;

    // log estimates of the candidates of row i (1 .. n_rows - 1) after candidate pred of row i - 1 (row 1: the anchor, pred 0)
    std::vector<float> lp(top_k);
    std::vector<int32_t> by_q(top_k);
    auto log_probs = [&](int32_t i, int32_t pred) {
        const float * s = rows + (size_t) i * row_stride + top_k + (size_t) pred * top_k;
        const float m = *std::max_element(s, s + top_k);
        float sum = 0.0f;
        for (int32_t k = 0; k < top_k; ++k) {
            sum += std::exp(s[k] - m);
        }
        const float lse = m + std::log(sum);
        for (int32_t k = 0; k < top_k; ++k) {
            lp[k] = s[k] - lse;
        }
        if (cal.size() < 2) {
            return;
        }
        const float b = cal[std::min<size_t>(i, cal.size() - 1)];
        for (int32_t k = 0; k < top_k; ++k) {
            by_q[k] = k;
        }
        std::sort(by_q.begin(), by_q.end(), [&](int32_t a, int32_t c) { return lp[a] > lp[c]; });
        float left = 1.0f;
        for (const int32_t k : by_q) {
            const float q  = std::min(std::max(std::exp(lp[k]), q_eps), 1.0f - q_eps);
            const float pk = std::min(left, 1.0f / (1.0f + std::exp(-(cal[0] * std::log(q / (1.0f - q)) + b))));
            left  -= pk;
            lp[k]  = pk > 0.0f ? std::log(pk) : -INFINITY;
        }
    };

    struct node { int32_t row, k, parent; float lp; };
    std::vector<node> sel;

    // best first: a child's path probability never exceeds its parent's, so parents come out first
    using item = std::tuple<float, int32_t, int32_t, int32_t>; // path log prob, row, candidate, parent (index into sel)
    std::priority_queue<item> heap;
    if (n_rows > 1) {
        log_probs(1, 0);
        for (int32_t k = 0; k < top_k; ++k) {
            heap.emplace(lp[k], 1, k, -1);
        }
    }
    while (!heap.empty() && (int32_t) sel.size() < n_nodes) {
        const auto [p, row, k, parent] = heap.top();
        heap.pop();
        sel.push_back({ row, k, parent, p });
        if (row + 1 < n_rows) {
            log_probs(row + 1, k);
            for (int32_t k2 = 0; k2 < top_k; ++k2) {
                heap.emplace(p + lp[k2], row + 1, k2, (int32_t) sel.size() - 1);
            }
        }
    }

    // by depth (stable: within a depth, the selection order), parents keep coming first
    std::vector<int32_t> order(sel.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = (int32_t) i;
    }
    std::stable_sort(order.begin(), order.end(), [&](int32_t a, int32_t b) { return sel[a].row < sel[b].row; });
    std::vector<int32_t> new_idx(sel.size());
    for (size_t i = 0; i < order.size(); ++i) {
        new_idx[order[i]] = (int32_t) i;
    }
    for (const int32_t i : order) {
        const node & n = sel[i];
        result.push_back((llama_token) rows[(size_t) n.row * row_stride + n.k]);
        parents.push_back(n.parent < 0 ? -1 : new_idx[n.parent]);
        if (est) {
            est->push_back(std::exp(n.lp));
        }
    }
}

void common_speculative_lattice_walk(const float * rows, size_t row_stride, int32_t n_rows, int32_t top_k,
        const common_params_speculative_draft & params, std::mt19937 * rng, float temp_sample, llama_tokens & result,
        std::vector<std::vector<llama_token_data>> * result_q) {
    lattice_walk(rows, row_stride, n_rows, top_k, params.n_min, params, rng, temp_sample, result, result_q, nullptr);
}

static constexpr const char * LATTICE_N_SHORT_ERROR =
        "--spec-draft-n-short needs --spec-type draft-dflash with a lattice draft (DFlash2, DSpine or LiliCorr)";

// DFlash: block-diffusion drafting with a draft-side KV cache injection
struct common_speculative_impl_draft_dflash : public common_speculative_impl {
    common_params_speculative_draft params;

    common_batch batch;        // noise tokens
    common_batch batch_inject; // target features for KV cache injection

    std::vector<float> features_buf; // [n_rows, n_embd_enc] gathered target features

    std::vector<common_sampler_ptr> smpls;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd_dec = 0;  // draft hidden size
    int32_t n_embd_enc = 0;  // target_layer_ids_n * target_hidden_size
    int32_t n_embd_tgt = 0;  // target model hidden size

    int32_t     block_size    = 0;
    llama_token mask_token_id = 0;

    // block-internal attention
    bool causal_attn = false;
    int32_t n_decode_max = 0; // tokens of one draft decode: n_batch, and n_ubatch for non-causal attention

    const int32_t * target_layer_ids   = nullptr; // model_dft's extract layer indices
    uint32_t        target_layer_ids_n = 0;

    // inject target features from the target's device buffer instead of host copies (env LLAMA_DFLASH_DEV=0 disables)
    bool use_dev_features = false;

    // prompt rows more than attn_window positions before a seq's prompt end are never attended (0 = all are)
    int32_t                attn_window = 0;
    std::vector<llama_pos> prompt_pos_end;

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)
    {
        // DFlash input is [id_last, <mask> * (block_size-1)]: in-place denoising yields at most block_size-1 draft tokens
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ true,
        });
        check_block_fits(this->params.n_max + 1);
    }

protected:
    // what init() sets up, per draft type
    struct dflash_options {
        int32_t n_draft_max;      // longest draft a block yields, n_max and n_min are clamped to it
        bool    backend_sampling; // the block logits can be sampled on the backend
        bool    dev_features;     // the target features can come from the target's device buffer
        bool    nextn_masked;     // h_nextn is only read at the output rows
    };

    common_speculative_impl_draft_dflash(const common_params_speculative & params, uint32_t n_seq,
            common_speculative_type type)
        : common_speculative_impl(type, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "DFlash requires ctx_tgt and ctx_dft to be set");

        const llama_model * model_dft = llama_get_model(ctx_dft);
        const llama_model * model_tgt = llama_get_model(ctx_tgt);

        target_layer_ids   = llama_model_target_layer_ids  (model_dft);
        target_layer_ids_n = llama_model_target_layer_ids_n(model_dft);
        GGML_ASSERT(target_layer_ids_n > 0 && "DFlash model has no target_layer_ids");

        n_embd_tgt    = llama_model_n_embd(model_tgt);
        n_embd_dec    = llama_model_n_embd(model_dft);
        n_embd_enc    = (int32_t) target_layer_ids_n * n_embd_tgt;

        // read the trained block size from the dflash.block_size metadata key
        block_size = 16;
        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.block_size", buf, sizeof(buf)) >= 0) {
                block_size = std::atoi(buf);
            }
            if (llama_model_meta_val_str(model_dft, "dflash.attention.causal", buf, sizeof(buf)) >= 0) {
                causal_attn = std::strcmp(buf, "true") == 0;
            }
        }

        mask_token_id = llama_vocab_mask(llama_model_get_vocab(model_dft));

        // only the DFlash2 (and DSpine, routed to it) and LiliCorr implementations walk a lattice
        if (this->params.n_short > 0 && type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 && type != COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) {
            throw std::runtime_error(LATTICE_N_SHORT_ERROR);
        }

        LOG_INF("%s: adding speculative implementation '%s'\n", __func__, common_speculative_type_to_str(type).c_str());
        LOG_INF("%s: - n_max=%d, n_min=%d, p_min=%.2f, n_short=%d, long_cost=%.2f\n", __func__, this->params.n_max,
                this->params.n_min, this->params.p_min, this->params.n_short, this->params.long_cost);
        LOG_INF("%s: - block_size=%d, mask_token_id=%d, n_extract=%u\n", __func__,
                block_size, mask_token_id, target_layer_ids_n);
    }

    void init(const dflash_options & opt) {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const llama_model * model_dft = llama_get_model(ctx_dft);

        const int32_t n_draft_max = opt.n_draft_max;
        if (this->params.n_max > n_draft_max || this->params.n_min > n_draft_max) {
            LOG_WRN("%s: requested draft size (n_max=%d, n_min=%d) exceeds the trained block size %d -- clamping to %d\n",
                    __func__, this->params.n_max, this->params.n_min, block_size, n_draft_max);
            this->params.n_max = std::min(this->params.n_max, n_draft_max);
            this->params.n_min = std::min(this->params.n_min, n_draft_max);
        }
        this->n_max = this->params.n_max;

        // the DSpine code bridge and lattice need whole blocks, so the blocks of all sequences must fit one draft ubatch
        if (llama_model_is_dspine(model_dft) && (int64_t) n_seq * (this->params.n_max + 1) > (int64_t) llama_n_ubatch(ctx_dft)) {
            throw std::runtime_error("DSpine draft needs --spec-draft-n-ubatch >= n_parallel * (--spec-draft-n-max + 1)");
        }

        // the blocks of a step are decoded in groups of whole blocks that fit one decode, a non-causal draft needs the
        // decode in one ubatch; one block must fit, see check_block_fits()
        n_decode_max = (int32_t) llama_n_batch(ctx_dft);
        if (!causal_attn) {
            n_decode_max = std::min(n_decode_max, (int32_t) llama_n_ubatch(ctx_dft));
        }

        batch        = common_batch(ctx_dft);
        batch_inject = common_batch(ctx_dft);

        attn_window = llama_model_attn_window(model_dft);
        prompt_pos_end.assign(n_seq, -1);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(model_dft, sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling && opt.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        // turn on extraction of the target layers' input embeddings
        for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
            llama_set_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k], true);
        }
        // a hyper-connected target's streams as the draft was trained on them (stream mean or the next layer's mix)
        llama_set_embeddings_layer_inp_mix(ctx_tgt, llama_model_target_hidden_next_mix(model_dft));
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            set_prompt_end(seq_id, -1);
        }

        // the device buffer keeps layers in ascending id order, the fc input expects target_layer_ids order
        {
            const char * env = getenv("LLAMA_DFLASH_DEV");
            const bool ascending = std::adjacent_find(target_layer_ids, target_layer_ids + target_layer_ids_n,
                    [](int32_t a, int32_t b) { return a >= b; }) == target_layer_ids + target_layer_ids_n;

            use_dev_features = opt.dev_features && ascending && (env == nullptr || atoi(env) != 0);
            if (use_dev_features) {
                llama_set_embeddings_layer_inp_dev(ctx_tgt, true);
                use_dev_features = llama_supports_embd_row(ctx_dft);
                if (!use_dev_features) {
                    llama_set_embeddings_layer_inp_dev(ctx_tgt, false);
                }
            }
            LOG_INF("%s: DFlash target features via %s\n", __func__, use_dev_features ? "device buffer" : "host copies");
        }

        llama_set_embeddings_nextn(ctx_dft, true, opt.nextn_masked);
        llama_set_causal_attn(ctx_dft, causal_attn); // DFlash needs non-causal attention unless the model says otherwise
    }

    // LiliCorr and the Inkling2 DSpark keep context features from h_nextn; the other heads only need the KV cache
    // called after the injection of a chunk, while h_nextn still holds the context features of batch_inject
    virtual void store_context_features(llama_seq_id /*seq_id*/, int32_t /*n_chunk*/) {}

    // whether store_context_features() reads the projected features back per sequence, so each sequence injects alone
    virtual bool injects_per_seq() const { return false; }

public:
    ~common_speculative_impl_draft_dflash() override {
        auto * ctx_dft = this->params.ctx_dft;
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        set_prompt_end(seq_id, -1);

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(params.ctx_dft), seq_id);
        if (pos_max < N - 1) {
            LOG_WRN("%s: ctx_dft pos_max=%d < N-1=%d - process() did not run on every prefill ubatch. "
                    "Drafts may degrade.\n",
                    __func__, (int) pos_max, N - 1);
        }
    }

    void set_prompt_end(llama_seq_id seq_id, llama_pos pos_end) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            prompt_pos_end[seq_id] = pos_end;
            // the target skips the device-to-host copy of the rows that are never injected
            llama_set_embeddings_layer_inp_pos_min(params.ctx_tgt, seq_id, attended_pos_min(seq_id));
        }
    }

    // lowest position a draft anchored at the prompt end can attend (-1 = all)
    llama_pos attended_pos_min(llama_seq_id seq_id) const {
        if (attn_window <= 0 || prompt_pos_end[seq_id] < 0) {
            return -1;
        }
        return prompt_pos_end[seq_id] - attn_window + 1;
    }

    // one block must fit one draft decode; call after init() clamps n_max
    void check_block_fits(int32_t n_block_tokens) const {
        if (n_block_tokens > n_decode_max) {
            // the draft inherits the logical batch (-b / --batch-size); only the physical batch has a draft option
            const char * fix = causal_attn ? "the logical batch; raise -b / --batch-size" :
                    "one physical batch of the draft; raise --spec-draft-n-ubatch, and -b / --batch-size if it is smaller";
            throw std::runtime_error(string_format("the draft decodes blocks of %d tokens, which do not fit "
                    "%s (%d tokens)", n_block_tokens, fix, n_decode_max));
        }
    }

    // first row of [beg, end] that a draft anchored at the prompt end can attend
    // prompt positions increase, so every row read from here on is at or above attended_pos_min()
    int32_t first_attended_row(const common_batch & batch_in, llama_seq_id seq_id, int32_t beg, int32_t end) const {
        const llama_pos pos_min = attended_pos_min(seq_id);
        while (beg <= end && batch_in.tokens[beg].pos[0] < pos_min) {
            ++beg;
        }
        return beg;
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        // Target prefill may contain token IDs or multimodal embeddings. Both
        // produce the target-layer features used to seed the draft KV cache, so
        // embeddings are injected too, except the pinned ones skipped below.
        // TODO: revisit after https://github.com/ggml-org/llama.cpp/pull/24669 is merged
        const bool has_tokens     = batch_in.has_token();
        const bool has_embeddings = batch_in.has_embd();
        if (has_tokens == has_embeddings) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // per-seq inclusive batch range (assumes each seq's tokens are contiguous in the batch)
        std::vector<int32_t> i_batch_beg(n_seq, -1);
        std::vector<int32_t> i_batch_end(n_seq, -1);
        for (int32_t k = 0; k < n_tokens; ++k) {
            const llama_seq_id seq_id = batch_in.tokens[k].seq_id;
            if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
                continue;
            }
            i_batch_end[seq_id] = k;
            if (i_batch_beg[seq_id] < 0) {
                i_batch_beg[seq_id] = k;
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const int32_t n_ubatch = (int32_t) llama_n_ubatch(ctx_dft);

        // ordinary DFlash only writes the draft K/V cache, so the rows of all sequences go in one decode (up to a ubatch:
        // the draft attends non-causally); one decode per sequence cost ~0.2 ms each, 16 a step at 16 requests on an
        // M5 Ultra. Drafts that read the projected features back per sequence keep the per-sequence loop below
        if (!injects_per_seq()) {
            // (sequence, batch row) of every row to inject, a sequence's rows together
            std::vector<std::pair<llama_seq_id, int32_t>> rows;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_batch_beg[seq_id] < 0) {
                    continue;
                }
                const int32_t beg = first_attended_row(batch_in, seq_id, i_batch_beg[seq_id], i_batch_end[seq_id]);
                const int32_t end = i_batch_end[seq_id];
                if (beg > end) {
                    continue;
                }
                // an M-RoPE image pins all its rows to one position, so a windowed draft
                // cache cannot free cells for it - skip it, the draft can jump over the gap
                if (has_embeddings && end > beg && batch_in.tokens[beg].pos[0] == batch_in.tokens[end].pos[0]) {
                    continue;
                }
                for (int32_t r = beg; r <= end; ++r) {
                    rows.emplace_back(seq_id, r);
                }
            }

            for (size_t off = 0; off < rows.size(); off += n_ubatch) {
                const int32_t n_chunk = (int32_t) std::min(rows.size() - off, (size_t) n_ubatch);

                batch_inject.clear();
                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = rows[off + i].second;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(rows_map ? (*rows_map)[row] : row, pos_arr, rows[off + i].first, false);
                    }
                } else {
                    features_buf.resize((size_t) n_chunk * n_embd_enc);
                    for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                        const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                        if (!layer) {
                            GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                        }
                        for (int32_t i = 0; i < n_chunk; ++i) {
                            float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                            const int32_t row = rows[off + i].second;
                            const float * src = layer + (size_t) (rows_map ? (*rows_map)[row] : row) * n_embd_tgt;
                            std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                        }
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const llama_pos p          = batch_in.tokens[rows[off + i].second].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, rows[off + i].first, false);
                    }
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) off);
                    return false;
                }
            }

            return true;
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_beg[seq_id] < 0) {
                continue;
            }
            i_batch_beg[seq_id] = first_attended_row(batch_in, seq_id, i_batch_beg[seq_id], i_batch_end[seq_id]);
            if (i_batch_beg[seq_id] > i_batch_end[seq_id]) {
                continue;
            }
            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;

            // an M-RoPE image pins all its rows to one position, so a windowed draft
            // cache cannot free cells for it - skip it, the draft can jump over the gap
            const bool pos_pinned = batch_in.tokens[i_batch_beg[seq_id]].pos[0] == batch_in.tokens[i_batch_end[seq_id]].pos[0];
            if (has_embeddings && n_rows > 1 && pos_pinned) {
                continue;
            }

            for (int32_t offset = 0; offset < n_rows; offset += n_ubatch) {
                const int32_t n_chunk = std::min(n_ubatch, n_rows - offset);

                if (use_dev_features) {
                    // the features are the target batch rows in the target's device buffer
                    batch_inject.clear();
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        const int32_t   row        = i_batch_beg[seq_id] + offset + i;
                        const llama_pos p          = batch_in.tokens[row].pos[0];
                        const llama_pos pos_arr[4] = { p, p, p, 0 };
                        batch_inject.add_embd_row(rows_map ? (*rows_map)[row] : row, pos_arr, seq_id, false);
                    }

                    const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                    if (rc != 0) {
                        LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                                __func__, rc, (int) n_chunk, (int) offset);
                        return false;
                    }
                    store_context_features(seq_id, n_chunk);
                    continue;
                }

                // gather target features per extract layer; the fused decode encodes and
                // injects them into the K/V cache at the target positions
                features_buf.resize((size_t) n_chunk * n_embd_enc);
                for (uint32_t k = 0; k < target_layer_ids_n; ++k) {
                    const float * layer = llama_get_embeddings_layer_inp(ctx_tgt, (uint32_t) target_layer_ids[k]);
                    if (!layer) {
                        GGML_ABORT("DFlash: target layer %d input not extracted.", target_layer_ids[k]);
                    }
                    for (int32_t i = 0; i < n_chunk; ++i) {
                        float       * dst = features_buf.data() + (size_t) i * n_embd_enc + k * (size_t) n_embd_tgt;
                        const int32_t row = i_batch_beg[seq_id] + offset + i;
                        const float * src = layer + (size_t) (rows_map ? (*rows_map)[row] : row) * n_embd_tgt;
                        std::memcpy(dst, src, (size_t) n_embd_tgt * sizeof(float));
                    }
                }

                batch_inject.clear();
                for (int32_t i = 0; i < n_chunk; ++i) {
                    const llama_pos p = batch_in.tokens[i_batch_beg[seq_id] + offset + i].pos[0];
                    const llama_pos pos_arr[4] = { p, p, p, 0 };
                    batch_inject.add_embd({ features_buf.data() + (size_t) i * n_embd_enc, 1, (size_t) n_embd_enc }, pos_arr, seq_id, false);
                }
                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get());
                if (rc != 0) {
                    LOG_ERR("%s: llama_process(ctx_dft) failed rc=%d (n_tokens=%d, offset=%d)\n",
                            __func__, rc, (int) n_chunk, (int) offset);
                    return false;
                }
                store_context_features(seq_id, n_chunk);
            }
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t n_draft_max) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        // n_auto: shrink the noise blocks to the longest draft of the step
        int32_t n_draft = n_draft_max;
        if (params.n_auto) {
            n_draft = 0;
            for (const auto & dp : dparams) {
                if (dp.drafting) {
                    n_draft = std::max(n_draft, dp.n_max > 0 ? std::min(n_draft_max, dp.n_max) : n_draft_max);
                }
            }
        }

        // decodes the blocks in the batch and reads back their drafts
        auto decode_blocks = [&]() -> bool {
            if (batch.size() == 0) {
                return true;
            }
            const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
                return false;
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                auto & dp = dparams[seq_id];

                const int32_t beg            = i_block_beg[seq_id];
                const int32_t n_block_tokens = n_block[seq_id];

                auto * smpl = smpls[seq_id].get();

                auto & result = *dp.result;

                // greedily read the predicted block at this sequence's noise positions 1..n_block_tokens-1
                for (int32_t i = 1; i < n_block_tokens; ++i) {
                    common_sampler_sample(smpl, ctx_dft, beg + i, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i - 1, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    if (cur_p->data[0].p < params.p_min) {
                        break;
                    }

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
            }

            std::fill(i_block_beg.begin(), i_block_beg.end(), -1);
            batch.clear();
            return true;
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_block_tokens = n_draft + 1;
            if (batch.size() + n_block_tokens > n_decode_max && !decode_blocks()) {
                return;
            }
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
            }
        }

        decode_blocks();
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

// DSpark: a semi-autoregressive Markov head (+ Confidence head) on the block, anchor-first block layout
struct common_speculative_impl_draft_dspark final : public common_speculative_impl_draft_dflash {
    // bonus anchor (SpecForge exports) when false: slot 0 is a bonus token, not a prediction slot
    bool sample_from_anchor = true;

    // the Markov head reads the context state of the last committed token (Inkling2 f_rnn)
    // it comes back from the injection as h_nextn, kept for the last ctx_rows positions of each sequence
    bool has_markov_context = false;
    size_t ctx_rows = 0;
    std::vector<float>     ctx_embd;
    std::vector<llama_pos> ctx_pos;

    // per-token state of the block tokens, n_embd_dec wide: the context state on the anchor row, [uniform | 1/temp] on the draft rows, see llama_batch_ext_select_n_embd_state
    // with probabilistic drafting the graph draws each block token from it and returns [token, k, ids, probs] in h_nextn
    std::vector<float>        block_state;
    std::vector<std::mt19937> draw_rng;
    std::vector<int64_t>      draw_seed; // the seed each generator was last seeded with (-1: reseed)

    common_speculative_impl_draft_dspark(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)
    {
        const llama_model * model_dft = llama_get_model(this->params.ctx_dft);

        {
            char buf[32] = {};
            if (llama_model_meta_val_str(model_dft, "dflash.sample_from_anchor", buf, sizeof(buf)) >= 0) {
                sample_from_anchor = std::strcmp(buf, "true") == 0;
            }
            if (llama_model_meta_val_str(model_dft, "dflash.has_markov_context", buf, sizeof(buf)) >= 0) {
                has_markov_context = std::strcmp(buf, "true") == 0;
            }
        }

        if (has_markov_context) {
            ctx_rows = (size_t) block_size + 1;
            ctx_embd.resize((size_t) n_seq * ctx_rows * (size_t) n_embd_dec);
            ctx_pos.assign((size_t) n_seq * ctx_rows, -1);
            block_state.reserve((size_t) n_seq * block_size * n_embd_dec);
            draw_rng.resize(n_seq);
            draw_seed.assign(n_seq, -1);
        }

        if (this->params.p_min > 0.0f) {
            char buf[16] = {};
            const bool has_conf =
                llama_model_meta_val_str(model_dft, "dflash.has_confidence_head", buf, sizeof(buf)) < 0 ||
                std::strcmp(buf, "true") == 0;
            if (!has_conf) {
                throw std::runtime_error("DSpark draft has no confidence head: please set --spec-draft-p-min 0");
            }
        }

        LOG_INF("%s: - sample_from_anchor=%s, has_markov_context=%s\n", __func__,
                sample_from_anchor ? "true" : "false", has_markov_context ? "true" : "false");

        // anchor-first DSpark yields a full block_size draft tokens
        // the context state is read back from h_nextn at every injected row
        init({
            /* .n_draft_max      = */ sample_from_anchor ? block_size : block_size - 1,
            /* .backend_sampling = */ true,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ !has_markov_context,
        });
        check_block_fits(this->params.n_max + (sample_from_anchor ? 0 : 1));
    }

protected:
    bool injects_per_seq() const override { return has_markov_context; }

    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        if (!has_markov_context) {
            return;
        }
        const float * state = llama_get_embeddings_nextn(params.ctx_dft);
        if (!state) {
            return;
        }
        const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
        for (int32_t i = 0; i < n_chunk; ++i) {
            const llama_pos pos = batch_inject.tokens[i].pos[0];
            if (pos < pos_min) {
                continue;
            }
            const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
            std::memcpy(ctx_embd.data() + slot * (size_t) n_embd_dec, state + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
            ctx_pos[slot] = pos;
        }
    }

    // context state of the token before the block, nullptr if it was not injected
    const float * get_context_state(llama_seq_id seq_id, llama_pos pos) const {
        if (pos < 0) {
            return nullptr;
        }
        const size_t slot = (size_t) seq_id * ctx_rows + (size_t) pos % ctx_rows;
        return ctx_pos[slot] == pos ? ctx_embd.data() + slot * (size_t) n_embd_dec : nullptr;
    }

public:
    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // the markov context draws: reseed per request rather than per round, or two identical requests differ
        if (has_markov_context && seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            draw_seed[seq_id] = -1;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t /*n_draft_max*/) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);
        std::vector<bool>    sampled    (n_seq,  false);

        block_state.clear();

        // decodes the blocks in the batch and reads back their drafts
        auto decode_blocks = [&]() -> bool {
            if (batch.size() == 0) {
                return true;
            }
            const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
                return false;
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                auto & dp = dparams[seq_id];

                const int32_t beg            = i_block_beg[seq_id];
                const int32_t n_block_tokens = n_block[seq_id];

                auto * smpl = smpls[seq_id].get();

                auto & result = *dp.result;

                // bonus-anchor drafts read the mask positions only, like DFlash
                const int32_t i_draft_beg = sample_from_anchor ? 0 : 1;

                if (sampled[seq_id]) {
                    // the tokens the graph drew, and the distribution q each one was drawn from
                    const float * draws = llama_get_embeddings_nextn(ctx_dft);
                    GGML_ASSERT(draws && "DSpark draws missing from h_nextn");
                    for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                        const float * row = draws + (size_t) (beg + i) * n_embd_dec;
                        const int32_t n_cand = (int32_t) row[1];

                        auto & q = dp.result_q->emplace_back();
                        q.reserve(n_cand);
                        for (int32_t k = 0; k < n_cand; ++k) {
                            const float p = row[2 + n_cand + k];
                            q.push_back({ (llama_token) row[2 + k], std::log(p), p });
                        }
                        result.push_back((llama_token) row[0]);
                    }
                    if (result.size() < (size_t) params.n_min) {
                        result.clear();
                        dp.result_q->clear();
                    }
                    continue;
                }

                // DSpark: read from the first draft slot, truncate below the confidence threshold
                const float * conf = params.p_min > 0.0f ? llama_get_embeddings_nextn(ctx_dft) : nullptr;
                for (int32_t i = i_draft_beg; i < n_block_tokens; ++i) {
                    const int32_t idx = beg + i;

                    if (conf && conf[(size_t) idx * n_embd_dec] < params.p_min) {
                        break;
                    }

                    common_sampler_sample(smpl, ctx_dft, idx, true);

                    const auto * cur_p = common_sampler_get_candidates(smpl, true);

                    for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                        LOG_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                                seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                                common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                    }

                    const llama_token id = cur_p->data[0].id;

                    common_sampler_accept(smpl, id, true);

                    result.push_back(id);
                }

                if (result.size() < (size_t) params.n_min) {
                    result.clear();
                }
            }

            std::fill(i_block_beg.begin(), i_block_beg.end(), -1);
            batch.clear();
            block_state.clear();
            return true;
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // the Markov head reads the context state of the token before the block, no draft without it
            const float * state = has_markov_context ? get_context_state(seq_id, dp.pos0 - 1) : nullptr;
            if (has_markov_context && !state) {
                continue;
            }

            // the graph draws the block at the target's temperature, the verifier then does rejection sampling with q
            sampled[seq_id] = has_markov_context && params.probabilistic && dp.result_q && dp.temp > 0.0f;
            if (sampled[seq_id] && draw_seed[seq_id] != dp.seed) {
                draw_seed[seq_id] = dp.seed;
                // the default seed means random; mixed so it differs from the target's, as in spec_retune
                draw_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_draft = params.n_max;
            const int32_t n_block_tokens = n_draft + (sample_from_anchor ? 0 : 1);

            // a block that does not fit in the draft context fails the decode of its whole group
            if ((uint64_t) dp.pos0 + n_block_tokens > llama_n_ctx_seq(ctx_dft)) {
                continue;
            }
            if (batch.size() + n_block_tokens > n_decode_max && !decode_blocks()) {
                return;
            }

            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, true);
                if (state) {
                    // reserved up front, so the views of the earlier tokens stay valid
                    GGML_ASSERT(block_state.size() + n_embd_dec <= block_state.capacity());
                    float * row = block_state.data() + block_state.size();
                    if (i == 0) {
                        block_state.insert(block_state.end(), state, state + n_embd_dec);
                    } else {
                        block_state.resize(block_state.size() + n_embd_dec, 0.0f);
                        if (sampled[seq_id]) {
                            // u in [0, 1): a draw in double can round up to 1 in float
                            const float u = (float) std::uniform_real_distribution<double>(0.0, 1.0)(draw_rng[seq_id]);
                            row[0] = std::min(u, std::nextafter(1.0f, 0.0f));
                            row[1] = 1.0f / dp.temp;
                        }
                    }
                    batch.set_embd_state(idx, { row, 1, (size_t) n_embd_dec });
                }
            }
        }

        decode_blocks();
    }
};

// the default DFlash2 draft vocabulary of a 248320-token vocabulary (Qwen3.5 and later): tokens [0, 148288) and the
// special tokens from 248000, Splash's kQwenDraftVocabulary. Its narrower tier is Splash's kQwenNarrowDraftVocabulary:
// the tokens below 95744 hold every Latin-script and code token of it, 95744 to 148288 are CJK, so the tier's head has
// 35% fewer rows. A step drafts from the tier while every drafting sequence's last QWEN_DRAFT_VOCAB_WINDOW tokens lie in
// it. The window is Splash's (DFlashDraft::kVocabularyWindow, 64, runtime/model/DFlashDraft.hpp of Splash 1.8.0,
// https://github.com/incoai/splash, Apache 2.0), not tuned here
static constexpr int32_t QWEN_DRAFT_VOCAB[4]        = { 0, 148288, 248000, 248320 };
static constexpr int32_t QWEN_DRAFT_VOCAB_NARROW[4] = { 0,  95744, 248000, 248320 };
static constexpr size_t  QWEN_DRAFT_VOCAB_WINDOW    = 64;

// the ranges above are token ids of the Qwen3.5 tokenizer (pre-tokenizer qwen35, qwen4 for Qwen4), not of any
// 248320-token vocabulary: its pre-tokenizer and the first chat tokens where that tokenizer has them
static bool common_qwen_draft_vocab_layout(const llama_model * model) {
    const llama_vocab * vocab = llama_model_get_vocab(model);
    if (llama_vocab_n_tokens(vocab) != 248320) {
        return false;
    }
    char pre[32] = {};
    if (llama_model_meta_val_str(model, "tokenizer.ggml.pre", pre, sizeof(pre)) < 0 ||
            (strcmp(pre, "qwen35") != 0 && strcmp(pre, "qwen4") != 0)) {
        return false;
    }
    const char * eot = llama_vocab_get_text(vocab, 248044);
    const char * ims = llama_vocab_get_text(vocab, 248045);
    return eot != nullptr && ims != nullptr && strcmp(eot, "<|endoftext|>") == 0 && strcmp(ims, "<|im_start|>") == 0;
}

// the drafter runs on Metal, where the narrower tier was measured (and Splash, Metal only, drafts from it)
static bool common_model_has_metal_device(const llama_model * model) {
    for (int32_t i = 0; i < llama_model_n_devices(model); ++i) {
        ggml_backend_dev_t dev = llama_model_get_device(model, i);
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg != nullptr && strcmp(ggml_backend_reg_name(reg), "MTL") == 0) {
            return true;
        }
    }
    return false;
}

// DFlash2: walks the lattice of the selector over the top-k candidates of the block
struct common_speculative_impl_draft_dflash2 final : public common_speculative_impl_draft_dflash {
    int32_t selector_top_k = 0;
    bool full_vocab = false;
    std::vector<bool> needs_full_vocab;

    // probabilistic drafting: one generator per sequence and the seed it was last seeded with (-1: reseed)
    std::vector<std::mt19937> dflash2_rng;
    std::vector<int64_t>      dflash2_seed;
    bool                      split_draft_warned = false; // the split-draft warning is logged once per context
    bool                      radv_gfx1151 = false;       // the fixed packed step costs are fitted on this device only

    // the narrower tier of the default draft vocabulary (QWEN_DRAFT_VOCAB_NARROW): on while every sequence of the
    // step's draft can take it, by its tokens at its last draft() call. The target verifies every proposal, so a tier
    // that misses a token costs acceptance, never output; llama_set_draft_vocab switches without a reserve
    bool vocab_tiers  = false;
    bool vocab_narrow = false;
    std::vector<uint8_t> vocab_narrow_ok;

    static bool in_narrow_vocab(llama_token t) {
        return (t >= QWEN_DRAFT_VOCAB_NARROW[0] && t < QWEN_DRAFT_VOCAB_NARROW[1]) ||
               (t >= QWEN_DRAFT_VOCAB_NARROW[2] && t < QWEN_DRAFT_VOCAB_NARROW[3]);
    }

    // the token a sequence drafts from and the ones before it, QWEN_DRAFT_VOCAB_WINDOW in all, lie in the narrower tier
    static bool narrow_vocab_ok(const common_speculative_draft_params & dp) {
        if (!in_narrow_vocab(dp.id_last)) {
            return false;
        }
        if (dp.prompt) {
            const auto & p = *dp.prompt;
            const size_t n = std::min(p.size(), QWEN_DRAFT_VOCAB_WINDOW - 1);
            return std::all_of(p.end() - n, p.end(), in_narrow_vocab);
        }
        return true;
    }

    void set_vocab_tier(bool narrow) {
        if (!vocab_tiers || narrow == vocab_narrow) {
            return;
        }
        if (llama_set_draft_vocab(params.ctx_dft, narrow ? QWEN_DRAFT_VOCAB_NARROW : QWEN_DRAFT_VOCAB, 2)) {
            vocab_narrow = narrow;
            return;
        }
        vocab_tiers = false;
        if (narrow) {
            LOG_WRN("%s: the draft context refused the narrower draft vocabulary, keeping the default\n", __func__);
            return;
        }
        // never stay on the narrower tier: the whole vocabulary, which every drafter takes
        const bool full = llama_set_draft_vocab(params.ctx_dft, nullptr, 0);
        GGML_ASSERT(full);
        vocab_narrow = false;
        LOG_WRN("%s: the draft context refused the default draft vocabulary after the narrower one, drafting from the whole vocabulary\n", __func__);
    }

    common_speculative_impl_draft_dflash2(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2)
    {
        radv_gfx1151 = params.radv_gfx1151.value_or(false);
        // DSpine also reports its lattice width here and reuses the DFlash2 lattice path
        is_dflash2 = !llama_model_is_dspine(llama_get_model(this->params.ctx_dft));
        selector_top_k = llama_model_dflash_selector_top_k(llama_get_model(this->params.ctx_dft));
        dflash2_rng.resize(n_seq);
        dflash2_seed.assign(n_seq, -1);
        vocab_tiers = params.draft.vocab_tiers;
        vocab_narrow_ok.assign(n_seq, 0);
        needs_full_vocab.assign(n_seq, false);
        if (this->params.probabilistic && this->params.n_short > 0) {
            LOG_WRN("%s: --spec-draft-n-short applies to greedy drafts only, a sampled draft is never shortened by it\n", __func__);
        }

        // DFlash2 reads its selector lattice from h_nextn and never consumes raw logits
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ true,
            /* .nextn_masked     = */ false,
        });
        check_block_fits(this->params.n_max + 1);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        if (seq_id >= 0 && seq_id < (llama_seq_id) n_seq) {
            // reseed per request rather than per round, or two identical requests differ
            dflash2_seed[seq_id] = -1;
            if (seq_id < (llama_seq_id) deferred_beg.size()) {
                deferred_beg[seq_id] = -1;
            }
            needs_full_vocab[seq_id] = false;
        }

        common_speculative_impl_draft_dflash::begin(seq_id, prompt);
    }

    // the blocks of a deferred draft (draft_deferred): row of each sequence's block in the draft batch, -1 for none.
    // Another decode of the draft context replaces its outputs, and a new request of a sequence does not take them
    std::vector<int32_t> deferred_beg;
    int32_t              deferred_nb = 0;

    void deferred_drop() {
        deferred_beg.assign(n_seq, -1);
        deferred_nb = 0;
    }

    bool process(const common_batch & batch_in) override {
        deferred_drop();
        return common_speculative_impl_draft_dflash::process(batch_in);
    }

    bool draft_deferred(const std::vector<common_speculative_deferred_seq> & seqs, const std::vector<int32_t> & tree,
            int32_t n_draft) override {
        auto * ctx_dft = params.ctx_dft;

        deferred_drop();

        // a causal draft (each block row sees the rows before it: the path's cells, then the block's) whose inject reads
        // the target's rows on the device, greedy
        if (!causal_attn || !use_dev_features || injects_per_seq() || params.probabilistic || seqs.empty()) {
            return false;
        }

        // the inject rows a sequence: the longest path a tree allows
        int32_t k1 = 1;
        {
            const int32_t n_rows = (int32_t) tree.size()/2;
            std::vector<int32_t> depth(n_rows, 0);
            for (const auto & sq : seqs) {
                for (int32_t r = sq.root; r < sq.root + sq.n_rows; ++r) {
                    const int32_t p = tree[2*r + 1];
                    depth[r] = p < 0 ? 0 : depth[p] + 1;
                    k1 = std::max(k1, depth[r] + 1);
                }
            }
        }

        // the inject and the draft are one ubatch each (llama_context::spec_accept_capture, build_spec_accept_draft)
        const int32_t nb = std::max(1, std::min(params.n_max, n_draft)) + 1;
        const int64_t n_rows_max = std::min<int64_t>(n_decode_max, llama_n_ubatch(ctx_dft));
        if ((int64_t) std::max(k1, nb)*(int64_t) seqs.size() > n_rows_max) {
            return false;
        }

        std::vector<llama_spec_accept_seq> sa(seqs.size());
        for (size_t i = 0; i < seqs.size(); ++i) {
            sa[i] = { seqs[i].seq_id, seqs[i].root, seqs[i].n_rows };
            if (i > 0 && seqs[i].seq_id <= seqs[i - 1].seq_id) {
                return false; // the batches hold the sequences in ascending order
            }
        }
        if (!llama_spec_accept_set(ctx_dft, sa.data(), (int32_t) sa.size(), tree.data(), (int32_t) tree.size()/2, k1, nb, mask_token_id)) {
            return false;
        }

        // the inject: k1 rows a sequence at the path's positions, their target rows from the device
        batch_inject.clear();
        for (const auto & sq : seqs) {
            for (int32_t k = 0; k < k1; ++k) {
                const llama_pos p          = sq.pos + k;
                const llama_pos pos_arr[4] = { p, p, p, 0 };
                batch_inject.add_embd_row(0, pos_arr, sq.seq_id, false);
            }
        }
        // the draft memory is a KV cache (llama_spec_accept_capture aborts otherwise), whose seq_rm of a tail never
        // fails: the host path then processes the accepted rows from sq.pos as for any step
        const auto rollback = [&]() {
            for (const auto & sq : seqs) {
                GGML_ASSERT(llama_memory_seq_rm(llama_get_memory(ctx_dft), sq.seq_id, sq.pos, -1));
            }
        };
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch_inject.get()) != 0) {
            llama_spec_accept_clear(ctx_dft);
            rollback();
            return false;
        }

        // the draft: nb rows a sequence, placed after the inject rows; the device moves them after the accepted path.
        // The accepted path's tokens are the tree's, the token after it is not known yet
        if (vocab_tiers) {
            bool narrow = true;
            for (const auto & sq : seqs) {
                narrow = narrow && vocab_narrow_ok[sq.seq_id];
                for (int32_t r = sq.root; narrow && r < sq.root + sq.n_rows; ++r) {
                    narrow = in_narrow_vocab(tree[2*r]);
                }
            }
            set_vocab_tier(narrow);
        }
        batch.clear();
        for (const auto & sq : seqs) {
            deferred_beg[sq.seq_id] = batch.size();
            for (int32_t i = 0; i < nb; ++i) {
                batch.add(mask_token_id, sq.pos + k1 + i, sq.seq_id, false);
            }
        }
        if (llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            LOG_ERR("%s: the deferred draft failed\n", __func__);
            llama_spec_accept_clear(ctx_dft);
            deferred_drop();
            rollback();
            return false;
        }
        batch.clear();

        deferred_nb = nb;

        return true;
    }

    common_spec_draft_rate * greedy_rate_policy(const common_speculative_draft_params & dp) const {
        return is_dflash2 && !(params.probabilistic && dp.result_q) ? dp.rate_policy : nullptr;
    }

    // the longest proposal a request that the rate policy sizes may make
    int32_t rate_width(const common_speculative_draft_params & dp, int32_t n_draft_max) const {
        return dp.n_max >= 0 ? std::min(dp.n_max, n_draft_max) : n_draft_max;
    }

    // A prefix can miss much of a language's vocabulary. After three misses
    // in the last 64 tokens, keep the full head for this request to avoid
    // oscillating between graph shapes. Exclude chat template control tokens.
    void select_vocab(const common_speculative_draft_params_vec & dparams) {
        const auto * vocab = llama_model_get_vocab(llama_get_model(params.ctx_tgt));
        const int32_t limit = params.vocab_ranges[1];
        const auto missed = [&](llama_token id) {
            return id >= limit && id < llama_vocab_n_tokens(vocab) &&
                    (llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_NONE || !llama_vocab_is_control(vocab, id));
        };
        // The draft head is shared by all sequences in a batch.
        bool want_full = false;
        for (uint32_t seq = 0; seq < n_seq; ++seq) {
            const auto & dp = dparams[seq];
            if (!dp.drafting) {
                continue;
            }
            if (!needs_full_vocab[seq] && dp.prompt) {
                const auto & history = *dp.prompt;
                const size_t n = std::min<size_t>(63, history.size());
                int misses = missed(dp.id_last);
                for (size_t i = 0; i < n && misses < 3; ++i) {
                    misses += missed(history[history.size() - 1 - i]);
                }
                needs_full_vocab[seq] = misses >= 3;
            }
            want_full |= needs_full_vocab[seq];
        }
        if (want_full != full_vocab) {
            GGML_ASSERT(llama_set_draft_vocab(params.ctx_dft, params.vocab_ranges.data(), want_full ? 0 : 1));
            full_vocab = want_full;
        }
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t n_draft_max) override {
        auto & ctx_dft = params.ctx_dft;

        if (params.vocab_auto) {
            select_vocab(dparams);
        }
        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts and its size
        std::vector<int32_t> i_block_beg(n_seq, -1);
        std::vector<int32_t> n_block    (n_seq,  0);

        if (vocab_tiers) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (dparams[seq_id].drafting) {
                    vocab_narrow_ok[seq_id] = narrow_vocab_ok(dparams[seq_id]);
                }
            }
        }

        // a tree of the most likely draft tokens instead of the greedy chain for the sequences whose caller asks for one
        // (result_parents: the server picks them, see common_spec_tree_env), of LLAMA_SPEC_TREE_N nodes (default: as many
        // as the chain)
        const int32_t spec_tree_n = common_spec_tree_env_get().n;

        // a causal draft computes each row of a block from the rows before it only (the attention and the convs look
        // back), so a block of the step's longest draft yields the same lattice rows as a full block, from fewer rows
        // of the draft and its LM head. the blocks of a step have one size, and a tree reads the whole lattice
        int32_t n_draft = params.n_max;
        if (causal_attn) {
            int32_t n_need = 0;
            for (const auto & dp : dparams) {
                if (!dp.drafting) {
                    continue;
                }
                // a tree grows from the lattice of its block: the caller sizes it with n_max too (the depth it keeps)
                n_need = std::max(n_need, dp.n_max <= 0 ? params.n_max : std::min(params.n_max, dp.n_max));
            }
            n_draft = std::max(1, std::min(n_draft, n_need));
        }

        // the sequences whose block a deferred draft holds (draft_deferred) read it, the others decode below. a causal
        // block's first rows are those of a shorter block, so the step's block size takes the first rows of it
        if (deferred_nb > 0) {
            const float * lattice = llama_get_embeddings_nextn(ctx_dft);
            GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");
            const int32_t n_block_tokens = n_draft + 1;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                auto & dp = dparams[seq_id];
                if (!dp.drafting || deferred_beg[seq_id] < 0 || !dp.result_parents || n_block_tokens > deferred_nb ||
                        params.probabilistic) {
                    continue;
                }
                // drafted: the caller reads the non-empty result
                common_speculative_lattice_tree(lattice + (size_t) deferred_beg[seq_id] * n_embd_dec, n_embd_dec, n_block_tokens,
                        selector_top_k, spec_tree_n > 0 ? spec_tree_n : n_block_tokens - 1, *dp.result, *dp.result_parents, dp.result_est);
            }
            deferred_drop();
        }

        int32_t packed_chunks = 0; // decode calls of this draft that priced a packed batch on their own

        // decodes the blocks in the batch and reads back their drafts
        auto decode_blocks = [&]() -> bool {
            if (batch.size() == 0) {
                return true;
            }
            if (vocab_tiers) {
                bool narrow = true;
                for (llama_seq_id seq_id = 0; narrow && seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    narrow = i_block_beg[seq_id] < 0 || vocab_narrow_ok[seq_id];
                }
                set_vocab_tier(narrow);
            }
            const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
                return false;
            }

            std::vector<common_spec_draft_rate *> policies;
            std::vector<llama_tokens *> proposals;
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                auto & dp = dparams[seq_id];

                const int32_t beg            = i_block_beg[seq_id];
                const int32_t n_block_tokens = n_block[seq_id];

                auto & result = *dp.result;

                const float * lattice = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(lattice && "DFlash2 selector produced no lattice");

                // DFlash2 can instead sample each step and hand q to the verifier for rejection sampling
                const bool sample = params.probabilistic && dp.result_q;

                if (sample && dflash2_seed[seq_id] != dp.seed) {
                    dflash2_seed[seq_id] = dp.seed;
                    // the default seed means random; mixed so it differs from the target's, as in spec_retune
                    dflash2_rng[seq_id].seed(dp.seed == LLAMA_DEFAULT_SEED ? std::random_device{}() : dp.seed ^ 0x85ebca6bu);
                }

                if (!sample && dp.result_parents) {
                    common_speculative_lattice_tree(lattice + (size_t) beg * n_embd_dec, n_embd_dec, n_block_tokens, selector_top_k,
                            spec_tree_n > 0 ? spec_tree_n : n_block_tokens - 1, result, *dp.result_parents, dp.result_est);
                } else {
                    // a request that the rate policy sizes reads only the rows of its own limit from the step's block
                    const int32_t n_rows = greedy_rate_policy(dp) ? std::min(n_block_tokens, rate_width(dp, n_draft_max) + 1) : n_block_tokens;
                    // Some models decode a full block even when the verifier can only take its prefix.
                    const int32_t n_min  = params.n_min <= params.n_max ? std::min(params.n_min, n_rows - 1) : params.n_min;
                    lattice_walk(lattice + (size_t) beg * n_embd_dec, n_embd_dec, n_rows, selector_top_k, n_min,
                            params, sample ? &dflash2_rng[seq_id] : nullptr, dp.temp, result, sample ? dp.result_q : nullptr,
                            greedy_rate_policy(dp));
                    if (auto * rate = greedy_rate_policy(dp)) {
                        if (!common_spec_draft_rate::prices_jointly(radv_gfx1151, n_seq, params.widths)) {
                            const size_t k = rate->choose(params.widths);
                            result.resize(k);
                            rate->probs.resize(k);
                        } else {
                            policies.push_back(rate);
                            proposals.push_back(&result);
                        }
                    }
                }
            }

            if (policies.size() == 1) {
                const size_t k = policies.front()->choose(params.widths);
                proposals.front()->resize(k);
                policies.front()->probs.resize(k);
            } else if (!policies.empty()) {
                ++packed_chunks;
                const auto widths = common_spec_draft_rate::choose_packed(policies);
                for (size_t i = 0; i < widths.size(); ++i) {
                    proposals[i]->resize(widths[i]);
                    policies[i]->probs.resize(widths[i]);
                }
            }

            std::fill(i_block_beg.begin(), i_block_beg.end(), -1);
            batch.clear();
            return true;
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting || !dp.result->empty()) {
                continue;
            }

            if (greedy_rate_policy(dp) && rate_width(dp, n_draft_max) < (params.widths.empty() ? 1 : params.widths.front())) {
                continue; // no legal verification prefix; do not spend a drafter pass
            }
            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            const int32_t n_block_tokens = n_draft + 1;
            if (batch.size() + n_block_tokens > n_decode_max && !decode_blocks()) {
                return;
            }
            i_block_beg[seq_id] = batch.size();
            n_block    [seq_id] = n_block_tokens;
            for (int32_t i = 0; i < n_block_tokens; ++i) {
                batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
            }
        }

        decode_blocks();
        if (common_spec_draft_rate::note_split_draft(split_draft_warned, packed_chunks)) {
            LOG_WRN("%s: the drafter batch was split into %d decode calls; each call priced its own packed widths\n", __func__, packed_chunks);
        }
    }
};

// LiliCorr: walks the lattice of the scorer over the top-k candidates of the block, which reads the
// context features of the anchor; they come back from the injection and are kept per sequence
struct common_speculative_impl_draft_lilicorr final : public common_speculative_impl_draft_dflash {
    int32_t lilicorr_top_k = 0;

    // context features of the last lilicorr_rows positions of each sequence, indexed by position
    size_t lilicorr_rows = 0;
    std::vector<float> lilicorr_embd;
    std::vector<llama_pos> lilicorr_pos;

    common_speculative_impl_draft_lilicorr(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl_draft_dflash(params, n_seq, COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR)
    {
        char lilicorr_meta[32] = {};
        lilicorr_top_k = llama_model_meta_val_str(llama_get_model(this->params.ctx_dft), "lilicorr.candidate_topk", lilicorr_meta, sizeof(lilicorr_meta)) >= 0
                ? std::atoi(lilicorr_meta) : 0;
        lilicorr_rows = (size_t) block_size + 1;
        const size_t lilicorr_slots = (size_t) n_seq * lilicorr_rows;
        lilicorr_embd.resize(lilicorr_slots * (size_t) n_embd_dec);
        lilicorr_pos.assign(lilicorr_slots, -1);

        // the context features are read back from h_nextn after a host copy injection
        init({
            /* .n_draft_max      = */ block_size - 1,
            /* .backend_sampling = */ false,
            /* .dev_features     = */ false,
            /* .nextn_masked     = */ false,
        });
        check_block_fits(block_size);
    }

protected:
    bool injects_per_seq() const override { return true; }

    void store_context_features(llama_seq_id seq_id, int32_t n_chunk) override {
        // Ordinary DFlash can write to the KV cache, but LiliCorr needs to store embeddings across sequences.
        const float * projected = llama_get_embeddings_nextn(params.ctx_dft);
        if (projected) {
            const size_t seq_offset = (size_t) seq_id * lilicorr_rows;
            const llama_pos pos_min = std::max(0, batch_inject.tokens.back().pos[0] - block_size);
            for (int32_t i = 0; i < n_chunk; ++i) {
                const llama_pos pos = batch_inject.tokens[i].pos[0];
                if (pos < pos_min) {
                    continue;
                }
                const size_t slot = seq_offset + (size_t) pos % lilicorr_rows;
                std::memcpy(lilicorr_embd.data() + slot * (size_t) n_embd_dec,
                        projected + (size_t) i * n_embd_dec, (size_t) n_embd_dec * sizeof(float));
                lilicorr_pos[slot] = pos;
            }
        }
    }

public:
    void draft(common_speculative_draft_params_vec & dparams, int32_t /*n_draft_max*/) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // build one batch holding every drafting sequence's noise block into a single decode
        // record where each block starts, all blocks have the same size
        std::vector<int32_t> i_block_beg(n_seq, -1);

        // decodes the blocks in the batch and reads back their drafts
        auto decode_blocks = [&]() -> bool {
            if (batch.size() == 0) {
                return true;
            }
            const int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                LOG_WRN("%s: llama_process returned %d\n", __func__, ret);
                return false;
            }

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (i_block_beg[seq_id] < 0) {
                    continue;
                }
                auto & dp = dparams[seq_id];

                const int32_t beg = i_block_beg[seq_id];

                auto & result = *dp.result;

                const float * lattice = llama_get_embeddings_nextn(ctx_dft);
                GGML_ASSERT(lattice && "LiliCorr scorer produced no lattice");

                // LiliCorr never samples
                common_speculative_lattice_walk(lattice + (size_t) beg * n_embd_dec, n_embd_dec, params.n_max + 1, lilicorr_top_k,
                        params, nullptr, 1.0f, result, nullptr);
            }

            std::fill(i_block_beg.begin(), i_block_beg.end(), -1);
            batch.clear();
            return true;
        };

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_sampler_reset(smpls[seq_id].get());

            const int32_t n = (int32_t) dp.pos0;

            // the scorer reads a full block
            if (batch.size() + block_size > n_decode_max && !decode_blocks()) {
                return;
            }
            i_block_beg[seq_id] = batch.size();
            for (int32_t i = 0; i < block_size; ++i) {
                const int32_t idx = batch.add(i == 0 ? dp.id_last : mask_token_id, n + i, seq_id, false);
                // For LiliCorr drafting batch, set state embeddings for use in the associated transformer head.
                const llama_pos pos = dp.pos0 - 1;
                const size_t slot = (size_t) seq_id * lilicorr_rows + (size_t) pos % lilicorr_rows;
                batch.set_embd_state(idx, { lilicorr_embd.data() + slot * (size_t) n_embd_dec, 1, (size_t) n_embd_dec });
            }
        }

        decode_blocks();
    }
};

struct common_speculative_impl_draft_mtp : public common_speculative_impl {
    common_params_speculative_draft params; // reuses the draft-model params slot (ctx_tgt/ctx_dft)

    common_batch batch;

    std::vector<common_sampler_ptr> smpls;

    std::vector<common_params_sampling> smpls_cfg;

    // backend sampler chain per seq, attached to ctx_dft
    std::vector<llama_sampler *> backend_chains;

    int32_t n_embd = 0;

    // One MTP draft driver, three modes (set once in the ctor):
    //   is_mem_shared (gemma4): shares the target KV, runs all heads in one graph.
    //   chain_heads (step35): n_mtp_layers trained heads, one per draft step.
    //   neither (qwen35 / qwen35moe): a single trained MTP head.
    int32_t n_mtp_layers  = 1;
    bool    is_mem_shared = false;   // gemma4
    bool    chain_heads   = false;   // derived in the ctor: n_mtp_layers > 1 && !is_mem_shared

    // Per-sequence cross-batch carryover: pair (h_p, x_{p+1}) at MTP pos p+1.
    // The last h-row of one process() call needs the first token of the NEXT
    // call to pair with, so it's stashed here until that next call fires.
    std::vector<std::vector<float>> pending_h;   // [n_seq][n_embd]
    std::vector<llama_pos>          pending_pos;
    std::vector<llama_pos>          verify_pos_first;
    std::vector<float>              h_zero;      // [n_embd] row for a first token with no pending pair

    // the first token of a sequence pairs with the pending embedding of a
    // previous run only when that run ended at the preceding position;
    // otherwise (state reset / rewind) the row is zeroed
    const float * pending_row(llama_seq_id seq_id, llama_pos pos_beg) const {
        return pending_pos[seq_id] >= 0 && pending_pos[seq_id] + 1 == pos_beg
            ? pending_h[seq_id].data()
            : h_zero.data();
    }

    std::vector<int32_t> i_batch_beg;
    std::vector<int32_t> i_batch_end;

    // Hidden rows from the most recent target verification batch, grouped by seq.
    // Row 0 corresponds to the sampled token, row N to the Nth accepted draft token.
    std::vector<std::vector<float>> verify_h;
    std::vector<int32_t> verify_h_rows;

    std::vector<int>                i_last;
    std::vector<std::vector<float>> chain_h;

    // target h rows on the device (llama_set_embeddings_nextn_dev): the catch-up in process() reads row k - 1 of the last
    // target decode in place, and row n_batch_tgt + seq_id for the first token of seq_id, uploaded from pending_h
    // pending_h stays on the host: process() and accept() fetch it before the next target decode overwrites the rows
    bool    dev_rows    = false;
    int32_t n_batch_tgt = 0;
    std::vector<int32_t> verify_row0; // [n_seq] device row of the first verify row, see verify_h_rows

    common_speculative_impl_draft_mtp(const common_params_speculative & params, uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_DRAFT_MTP, n_seq, params.draft.n_max)
        , params(params.draft)
    {
        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;
        GGML_ASSERT(ctx_tgt && ctx_dft && "MTP requires ctx_tgt and ctx_dft to be set");

        n_embd = llama_model_n_embd_out(llama_get_model(ctx_dft));
        GGML_ASSERT(n_embd == llama_model_n_embd_out(llama_get_model(ctx_tgt)) &&
                "MTP input row width must match the target h_nextn width");
        n_mtp_layers = std::max(1, (int) llama_model_n_layer_nextn(llama_get_model(ctx_dft)));

        SPC_TRC("%s", "adding speculative implementation 'draft-mtp'\n");
        SPC_TRC("- n_max=%d, n_min=%d, p_min=%.2f, n_embd=%d, backend_sampling=%d\n", this->params.n_max, this->params.n_min, this->params.p_min, n_embd, (int) this->params.backend_sampling);
        SPC_TRC("- gpu_layers=%d, cache_k=%s, cache_v=%s, ctx_tgt=%s, ctx_dft=%s, devices=[%s]\n",
                this->params.n_gpu_layers,
                ggml_type_name(this->params.cache_type_k),
                ggml_type_name(this->params.cache_type_v),
                ctx_tgt ? "yes" : "no",
                ctx_dft ? "yes" : "no",
                common_speculative_get_devices_str(this->params.devices).c_str());

        batch = common_batch(ctx_dft);

        smpls.resize(n_seq);
        for (auto & s : smpls) {
            common_params_sampling sparams;
            sparams.no_perf  = false;
            sparams.top_k    = 10;
            sparams.samplers = { COMMON_SAMPLER_TYPE_TOP_K };
            s.reset(common_sampler_init(llama_get_model(ctx_dft), sparams));
        }

        // offload draft sampling to the backend
        backend_chains.assign(n_seq, nullptr);
        if (this->params.backend_sampling) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                llama_sampler * chain = llama_sampler_chain_init(llama_sampler_chain_default_params());
                llama_sampler_chain_add(chain, llama_sampler_init_top_k(10));

                if (!llama_set_sampler(ctx_dft, seq_id, chain)) {
                    SPC_WRN("backend offload failed for seq_id=%d; using CPU sampler\n", (int) seq_id);
                    llama_sampler_free(chain);
                    chain = nullptr;
                }
                backend_chains[seq_id] = chain;
            }
        }

        is_mem_shared = llama_get_ctx_other(ctx_dft) == ctx_tgt;
        chain_heads   = n_mtp_layers > 1 && !is_mem_shared;

        llama_set_embeddings_nextn(ctx_tgt, true, /*masked*/ is_mem_shared);
        llama_set_embeddings_nextn(ctx_dft, true, /*masked*/ true);

        if (chain_heads) {
            this->params.n_max = std::min(this->params.n_max, n_mtp_layers);

            chain_h.assign(n_seq, {});
            for (auto & c : chain_h) {
                c.reserve((size_t) (this->params.n_max + 1) * n_embd);
            }
        }
        this->n_max = this->params.n_max;

        pending_h.assign(n_seq, std::vector<float>(n_embd, 0.0f));
        pending_pos.assign(n_seq, -1);
        verify_pos_first.assign(n_seq, -1);
        h_zero.assign(n_embd, 0.0f);

        i_last.assign(n_seq, -1);
        i_batch_beg.assign(n_seq, -1);
        i_batch_end.assign(n_seq, -1);

        verify_h.assign(n_seq, {});
        verify_h_rows.assign(n_seq, 0);

        n_batch_tgt = (int32_t) llama_n_batch(ctx_tgt);
        verify_row0.assign(n_seq, -1);

        // shared memory and chained heads keep the host rows
        if (!is_mem_shared && !chain_heads) {
            dev_rows = llama_set_embeddings_nextn_dev(ctx_tgt, true) && llama_set_ctx_state_src(ctx_dft, ctx_tgt);
            if (!dev_rows) {
                llama_set_ctx_state_src(ctx_dft, nullptr);
                llama_set_embeddings_nextn_dev(ctx_tgt, false);
            }
        }
        SPC_TRC("- target h rows on the device: %s\n", dev_rows ? "yes" : "no");
    }

    ~common_speculative_impl_draft_mtp() override {
        auto * ctx_dft = this->params.ctx_dft;
        if (dev_rows) {
            llama_set_ctx_state_src(ctx_dft, nullptr);
            llama_set_embeddings_nextn_dev(this->params.ctx_tgt, false);
        }
        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) backend_chains.size(); ++seq_id) {
            if (backend_chains[seq_id] == nullptr) {
                continue;
            }
            if (ctx_dft) {
                llama_set_sampler(ctx_dft, seq_id, nullptr);
            }
            llama_sampler_free(backend_chains[seq_id]);
        }
        backend_chains.clear();
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        // reset here rather than per round, or two identical requests differ
        common_sampler_reset(smpls[seq_id].get());

        const int32_t N = (int32_t) prompt.size();
        if (N <= 0) {
            return;
        }

        auto * ctx_dft = this->params.ctx_dft;
        const llama_pos pos_max = llama_memory_seq_pos_max(llama_get_memory(ctx_dft), seq_id);

        if (pos_max < N - 1 && !is_mem_shared) {
            SPC_WRN("ctx_dft pos_max=%d < N-1=%d - "
                    "process() hook may not have run on every prefill ubatch "
                    "(need_embd / output flag on every prompt position?). "
                    "Drafts may degrade.\n",
                    (int) pos_max, N - 1);
        }
    }

    bool process(const common_batch & batch_in) override {
        if (batch_in.size() <= 0) {
            return true;
        }

        if (!batch_in.has_token() && !batch_in.has_embd()) {
            return true;
        }

        const int32_t n_tokens = batch_in.size();

        // remember the first and last batch index for each sequence
        std::fill(i_batch_beg.begin(), i_batch_beg.end(), -1);
        std::fill(i_batch_end.begin(), i_batch_end.end(), -1);

        for (int k = 0; k < n_tokens; ++k) {
            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (batch_in.tokens[k].seq_id == seq_id) {
                    i_batch_end[seq_id] = k;
                    if (i_batch_beg[seq_id] < 0) {
                        i_batch_beg[seq_id] = k;
                    }
                }
            }
        }

        auto * ctx_tgt = this->params.ctx_tgt;
        auto * ctx_dft = this->params.ctx_dft;

        const size_t row_bytes = (size_t) n_embd * sizeof(float);

        // if kv is shared with target (e.g Gemma4), then we can skip this catch-up decode
        if (!is_mem_shared) {
            batch.clear();

            // pair each token with the tgt embedding shifted right by one position, and
            // the first token of each sequence with the pending embedding from a previous run
            // assumes that the tokens in the batch are sequential for each sequence
            // i.e. we cannot have seq_id like this: [0, 0, 0, 1, 1, 0, 1, 1]
            //                                                       ^--- this is a problem
            // TODO:this is generally true, but would be nice to assert it
            if (dev_rows) {
                GGML_ASSERT(n_tokens <= n_batch_tgt && "the target batch exceeds the h_nextn device buffer");
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (i_batch_beg[seq_id] >= 0) {
                        const llama_pos pos_beg = batch_in.tokens[i_batch_beg[seq_id]].pos[0];
                        llama_set_embeddings_nextn_rows(ctx_tgt, n_batch_tgt + seq_id, 1, pending_row(seq_id, pos_beg));
                    }
                }
            }

            const float * h_tgt = dev_rows ? nullptr : llama_get_embeddings_nextn(ctx_tgt);

            for (int k = 0; k < n_tokens; ++k) {
                const auto & t = batch_in.tokens[k];

                const llama_seq_id seq_id = t.seq_id;

                // vision tokens carry an embedding instead of an id
                const int32_t idx = t.id != LLAMA_TOKEN_NULL
                    ? batch.add(t.id, t.pos[0], seq_id, false)
                    : batch.add_embd(t.embd, t.pos.data(), seq_id, false);

                if (dev_rows) {
                    batch.set_embd_state_row(idx, k == i_batch_beg[seq_id] ? n_batch_tgt + seq_id : k - 1);
                    continue;
                }

                const float * h_row = k == i_batch_beg[seq_id]
                    ? pending_row(seq_id, t.pos[0])
                    : h_tgt + (size_t) (k - 1) * n_embd;

                batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
            }

            auto * mem_dft = llama_get_memory(ctx_dft);

            bool ok = true;
            for (int head = 0; head < n_mtp_layers; ++head) {
                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340/changes#r3413498544
                    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                        if (i_batch_beg[seq_id] < 0) {
                            continue;
                        }
                        llama_memory_seq_rm(mem_dft, seq_id, batch_in.tokens[i_batch_beg[seq_id]].pos[0], -1);
                    }
                    llama_set_nextn_layer_offset(ctx_dft, head);
                }

                const int32_t rc = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (rc != 0) {
                    SPC_ERR("llama_process(ctx_dft) head=%d failed rc=%d (pos=%d)\n",
                            head, (int) rc, (int) batch_in.tokens[0].pos[0]);
                    ok = false;
                    break;
                }
            }

            if (chain_heads) {
                llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
            }
            // Catch-up decode is async; finish before the target reuses shared compute buffers.
            llama_synchronize(ctx_dft);
            if (!ok) {
                return false;
            }
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            if (i_batch_end[seq_id] < 0) {
                continue;
            }

            const int32_t n_rows = i_batch_end[seq_id] - i_batch_beg[seq_id] + 1;
            if (is_mem_shared && !batch_in.tokens[i_batch_end[seq_id]].output) {
                verify_h_rows[seq_id] = 0;
                continue;
            }

            const bool all_rows_output = std::all_of(
                    batch_in.tokens.begin() + i_batch_beg[seq_id],
                    batch_in.tokens.begin() + i_batch_end[seq_id] + 1,
                    [](const common_batch::token & token) { return token.output; });
            const int32_t h_rows = is_mem_shared && !all_rows_output ? 1 : n_rows;
            const int32_t h_offset = is_mem_shared && !all_rows_output ? i_batch_end[seq_id] : i_batch_beg[seq_id];

            verify_h_rows[seq_id] = h_rows;
            verify_pos_first[seq_id] = batch_in.tokens[h_offset].pos[0];
            pending_pos[seq_id]      = batch_in.tokens[i_batch_end[seq_id]].pos[0];

            if (dev_rows) {
                // the rows stay on the device until the next target decode, only the pending row comes to the host
                verify_row0[seq_id] = h_offset;
                llama_get_embeddings_nextn_rows(ctx_tgt, h_offset + h_rows - 1, 1, pending_h[seq_id].data());
                continue;
            }

            verify_h[seq_id].resize((size_t) h_rows * n_embd);

            for (int32_t i = 0; i < h_rows; ++i) {
                const float * h = llama_get_embeddings_nextn_ith(ctx_tgt, h_offset + i);
                std::memcpy(verify_h[seq_id].data() + (size_t) i * n_embd, h, row_bytes);
            }

            std::memcpy(pending_h[seq_id].data(),
                    verify_h[seq_id].data() + (size_t) (h_rows - 1) * n_embd, row_bytes);
        }

        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t n_draft_max) override {
        auto & ctx_dft = params.ctx_dft;

        batch.clear();

        // keep track of which sequences are still drafting
        int n_drafting = 0;
        std::vector<bool> drafting(n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            n_drafting++;
            drafting[seq_id] = true;
            // greedy drafting leaves no candidates behind, so the verifier falls back to sample-and-match
            if (!params.probabilistic) {
                dp.result_q = nullptr;
            }

            // result_q is only set when the caller wants rejection, so it also gates the retune
            if (dp.result_q) {
                spec_retune(smpls, smpls_cfg, llama_get_model(ctx_dft), seq_id, dp.temp, dp.seed);
            }

            // a reset reseeds the chain, which breaks probabilistic drafting
            if (!dp.result_q) {
                common_sampler_reset(smpls[seq_id].get());
            }

            const int32_t idx = batch.add(dp.id_last, dp.pos0, seq_id, true);
            batch.set_embd_state(idx, { pending_h[seq_id].data(), 1, (size_t) n_embd });

            i_last[seq_id] = idx;

            if (chain_heads) {
                chain_h[seq_id].assign(pending_h[seq_id].begin(), pending_h[seq_id].end());
            }
        }

        int i = 0;

        while (n_drafting > 0) {
            // each step decodes under a different head, i.e. a different decoder layer, and
            // KV is per layer. process() filled this layer's KV only for positions < pos0
            // (prompt + accepted prefix) — nothing in the draft region yet. so reset the
            // draft region (the seq_rm lower bound is pos0, leaving the prompt KV intact)
            // and select head i so it rebuilds its own layer's KV there; decoding just the
            // latest token would leave its attention reading cells only another head wrote.
            if (chain_heads) {
                auto * mem_dft = llama_get_memory(ctx_dft);
                for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                    if (drafting[seq_id]) {
                        llama_memory_seq_rm(mem_dft, seq_id, dparams[seq_id].pos0, -1);
                    }
                }
                llama_set_nextn_layer_offset(ctx_dft, i);
            }

            int ret = llama_process(ctx_dft, LLAMA_PROCESS_TYPE_DECODE, batch.get());
            if (ret != 0) {
                SPC_ERR("llama_process[%d] returned %d\n", i, ret);
                break;
            }

            // rebuild the batch for the next step: the growing-KV paths re-add only the
            // new token (the KV already holds the prefix), while chained heads re-add the
            // whole prefix at the next head. dropped sequences are simply not re-added.
            batch.clear();

            for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
                if (!drafting[seq_id]) {
                    continue;
                }

                auto * smpl = smpls[seq_id].get();

                const llama_token id_sampled = common_sampler_sample(smpl, ctx_dft, i_last[seq_id], true);
                const float * h_row = llama_get_embeddings_nextn_ith(ctx_dft, i_last[seq_id]);

                const auto * cur_p = common_sampler_get_candidates(smpl, true);

                for (int k = 0; k < std::min(3, (int) cur_p->size); ++k) {
                    SPC_DBG(" - seq_id %d, draft candidate %3d, pos %3d: %6d (%8.3f) '%s'\n",
                            seq_id, k, i, cur_p->data[k].id, cur_p->data[k].p,
                            common_token_to_piece(ctx_dft, cur_p->data[k].id).c_str());
                }

                // add drafted token for each sequence
                const llama_token id = dparams.at(seq_id).result_q ? id_sampled : cur_p->data[0].id;

                // only collect very high-confidence draft tokens
                if (cur_p->data[0].p < params.p_min) {
                    drafting[seq_id] = false;
                    n_drafting--;

                    continue;
                }

                common_sampler_accept(smpl, id, true);

                auto & dp = dparams.at(seq_id);
                auto & result = *dp.result;

                result.push_back(id);

                if (dp.result_q) {
                    dp.result_q->emplace_back(cur_p->data, cur_p->data + cur_p->size);
                }

                // n_auto: stop at the step's draft length
                if (n_draft_max <= (int) result.size() || (params.n_auto && dp.n_max > 0 && dp.n_max <= (int) result.size())) {
                    drafting[seq_id] = false;
                    n_drafting--;
                    continue;
                }

                if (chain_heads) {
                    // ref: https://github.com/ggml-org/llama.cpp/pull/24340#discussion_r3448031546
                    chain_h[seq_id].insert(chain_h[seq_id].end(), h_row, h_row + n_embd);

                    const int n_rows = (int) result.size() + 1; // id_last + tokens drafted so far
                    for (int t = 0; t < n_rows; ++t) {
                        const llama_token tok = (t == 0) ? dp.id_last : result[t - 1];
                        const int32_t idx = batch.add(tok, dp.pos0 + t, seq_id, t == n_rows - 1);
                        batch.set_embd_state(idx, { chain_h[seq_id].data() + (size_t) t * n_embd, 1, (size_t) n_embd });
                        i_last[seq_id] = idx;
                    }
                } else if (is_mem_shared) {
                    // note: with shared memory (e.g. Gemma4 assistants) we use the same position for all draft tokens
                    // ref: https://github.com/huggingface/transformers/blob/effde20942e3f82a1b97449f60b3a48c5ff96145/docs/source/en/model_doc/gemma4_assistant.md?plain=1#L36-L37
                    const int32_t idx = batch.add(id, dp.pos0, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                } else {
                    const int32_t idx = batch.add(id, dp.pos0 + i + 1, seq_id, true);
                    batch.set_embd_state(idx, { h_row, 1, (size_t) n_embd });
                    i_last[seq_id] = idx;
                }
            }

            if (batch.size() == 0) {
                break;
            }

            ++i;
        }

        if (chain_heads) {
            llama_set_nextn_layer_offset(ctx_dft, 0); // restore default for non-draft decodes
        }

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            // a sampled draft keeps its prefix, as in the draft-model drafter
            if (!dp.result_q && dp.result->size() < (size_t) params.n_min) {
                dp.result->clear();
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool /*is_other*/) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        const int32_t n_rows = verify_h_rows[seq_id];
        if (n_rows <= 0) {
            return;
        }

        const int32_t i_h = std::min<int32_t>(n_accepted, n_rows - 1);
        pending_pos[seq_id] = verify_pos_first[seq_id] + i_h;
        if (dev_rows) {
            // process() already fetched the last row
            if (i_h != n_rows - 1) {
                llama_get_embeddings_nextn_rows(params.ctx_tgt, verify_row0[seq_id] + i_h, 1, pending_h[seq_id].data());
            }
            return;
        }
        const size_t row_bytes = (size_t) n_embd * sizeof(float);
        std::memcpy(pending_h[seq_id].data(), verify_h[seq_id].data() + (size_t) i_h * n_embd, row_bytes);
    }

    bool get_state(llama_seq_id seq_id, std::vector<uint8_t> & data) const override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return false;
        }

        if (pending_pos[seq_id] < 0) {
            return false;
        }

        const auto & h = pending_h[seq_id];
        const llama_pos pos = pending_pos[seq_id];
        data.resize(sizeof(llama_pos) + h.size() * sizeof(float));
        std::memcpy(data.data(), &pos, sizeof(llama_pos));
        std::memcpy(data.data() + sizeof(llama_pos), h.data(), h.size() * sizeof(float));
        return true;
    }

    void set_state(llama_seq_id seq_id, const std::vector<uint8_t> & data) override {
        if (seq_id < 0 || seq_id >= (llama_seq_id) n_seq) {
            return;
        }

        auto & h = pending_h[seq_id];
        if (data.empty()) {
            std::fill(h.begin(), h.end(), 0.0f);
            pending_pos[seq_id] = -1;
            return;
        }
        const size_t expected_size = sizeof(llama_pos) + h.size() * sizeof(float);
        if (data.size() != expected_size) {
            SPC_WRN("bad MTP state: seq=%d, size=%zu/%zu; ignoring\n", (int) seq_id, data.size(), expected_size);
            return;
        }

        llama_pos pos = -1;
        std::memcpy(&pos, data.data(), sizeof(llama_pos));
        if (pos < 0) {
            SPC_WRN("invalid MTP state position for seq_id=%d: got %d - ignoring\n", (int) seq_id, (int) pos);
            return;
        }

        pending_pos[seq_id] = pos;
        std::memcpy(h.data(), data.data() + sizeof(llama_pos), h.size() * sizeof(float));
    }
};

struct common_speculative_impl_ngram_copy final : common_speculative_impl {
    std::vector<common_ngram_copy> lookups;

    explicit common_speculative_impl_ngram_copy(uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_COPY, n_seq, common_ngram_copy::max_rows - 1)
        , lookups(n_seq) {
        n_acc_tokens_per_pos.reserve(n_max);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        lookups[seq_id].begin(prompt);
    }

    void begin_request(llama_seq_id seq_id, const llama_tokens & prompt, bool prompt_copy) override {
        lookups[seq_id].begin(prompt_copy ? prompt : llama_tokens());
    }

    bool process(const common_batch &) override { return true; }

    void draft(common_speculative_draft_params_vec & dparams, int32_t /*n_draft_max*/) override {
        for (size_t i = 0; i < dparams.size(); ++i) {
            auto & dp = dparams[i];
            if (dp.drafting && dp.prompt_copy) {
                lookups[i].draft(*dp.result);
            }
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (!is_other) {
            lookups[seq_id].accept(n_accepted);
        }
    }
};

// state of self-speculation (simple implementation, not ngram-map)
struct common_speculative_impl_ngram_simple : public common_speculative_impl {
    common_params_speculative_ngram_map params;

    // shared across all sequences
    common_ngram_simple_config config;
    llama_tokens digits;

    common_speculative_impl_ngram_simple(
            const common_params_speculative & params, uint32_t n_seq,
            common_ngram_simple_config config)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE, n_seq, params.ngram_simple.size_m)
        , params(params.ngram_simple)
        , config(config)
    {
        if (params.ngram_simple_series && params.draft.ctx_tgt) {
            // Only tokenizers that encode each digit separately are supported.
            auto * ctx = params.draft.ctx_tgt;
            digits = common_tokenize(ctx, "0123456789", false);
            if (digits.size() == 10) {
                for (size_t i = 0; i < digits.size(); ++i) {
                    const auto token = common_tokenize(ctx, std::to_string(i), false);
                    if (token.size() != 1 || token.front() != digits[i] ||
                            std::find(digits.begin(), digits.begin() + i, digits[i]) != digits.begin() + i) {
                        digits.clear();
                        break;
                    }
                }
            } else {
                digits.clear();
            }
        }

        SPC_TRC("%s", "adding speculative implementation 'ngram-simple'\n");
        SPC_TRC("- size_n=%d, size_m=%d, min_hits=%d\n",
                this->params.size_n, this->params.size_m, this->params.min_hits);
    }

    void begin(llama_seq_id /*seq_id*/, const llama_tokens & /*prompt*/) override {
        // noop
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t /*n_draft_max*/) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            *dp.result = common_ngram_simple_draft(config, *dp.prompt, dp.id_last);
            if (dp.result->empty() && !digits.empty()) {
                *dp.result = common_ngram_series_draft(config, digits, *dp.prompt, dp.id_last);
            }
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative_impl_ngram_map_k : public common_speculative_impl {
    // n_seq configs
    std::vector<common_ngram_map> config;

    common_speculative_impl_ngram_map_k(
            const common_ngram_map & config,
            uint32_t n_seq)
        : common_speculative_impl(config.key_only ? COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K
            : COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V, n_seq, config.size_value)
    {
        for (uint32_t i = 0; i < n_seq; i++) {
            this->config.push_back(config);
        }

        SPC_TRC("adding speculative implementation '%s'\n", common_speculative_type_to_str(this->type).c_str());
        SPC_TRC("- size_key=%d, size_value=%d, key_only=%d, min_hits=%d\n",
                config.size_key, config.size_value, config.key_only, config.min_hits);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        GGML_ASSERT(seq_id < (llama_seq_id) n_seq);

        common_ngram_map_begin(config[seq_id], prompt);
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t /*n_draft_max*/) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            common_ngram_map_draft(config[seq_id], *dp.prompt, dp.id_last, *dp.result);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        GGML_ASSERT((seq_id < (llama_seq_id) config.size()));

        if (is_other) {
            return;
        }

        common_ngram_map_accept(config[seq_id], n_accepted);
    }
};

struct common_speculative_impl_ngram_mod : public common_speculative_impl {
    common_params_speculative_ngram_mod params;

    // shared across all sequences
    common_ngram_mod mod;

    // enable trace logging if LLAMA_TRACE is set
    const bool verbose;

    struct seq_info {
        // the last position in the prompt that was added to the ngram container
        size_t i_last = 0;

        // length of the last drafted n-gram (number of tokens returned by draft)
        size_t n_draft_last = 0;

        // consecutive accept rounds with low acceptance fraction (< 0.5)
        int n_low = 0;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_mod(
            const common_params_speculative & params,
            uint32_t n_seq)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_MOD, n_seq, params.ngram_mod.n_max)
        , params(params.ngram_mod)
        , mod(params.ngram_mod.n_match, 4*1024*1024)
        , verbose(std::getenv("LLAMA_TRACE") != nullptr) {
        static_assert(sizeof(llama_token) == sizeof(common_ngram_mod::entry_t));

        SPC_TRC("%s", "adding speculative implementation 'ngram-mod'\n");
        SPC_TRC("- n_match=%d, n_max=%d, n_min=%d\n",
                this->params.n_match, this->params.n_max, this->params.n_min);
        SPC_TRC("- mod size=%zu (%.3f MB)\n",
                mod.size(), (float)(mod.size_bytes())/1024/1024);

        if (this->params.n_match < 16) {
            SPC_WRN("ngram_mod n_match=%d is too small - poor quality is possible, "
                    "see: https://github.com/ggml-org/llama.cpp/pull/19164\n", this->params.n_match);
        }

        sinfos.resize(n_seq);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & prompt) override {
        auto & sinfo = sinfos[seq_id];

        sinfo.i_last = 0;
        sinfo.n_draft_last = 0;

        const size_t n = mod.get_n();
        if (prompt.size() < n) {
            return;
        }

        for (size_t i = 0; i < prompt.size() - n; ++i) {
            mod.add(prompt.data() + i);
        }

        sinfo.i_last = prompt.size() - n;

        const double f = (double)mod.get_used() / (double)mod.size();
        SPC_TRC("ngram_mod occupancy = %zu/%zu (%.2f)\n", mod.get_used(), mod.size(), f);

        constexpr double f_thold = 0.25;
        if (f > f_thold) {
            SPC_WRN("ngram_mod occupancy %.2f exceeds threshold (%.2f) - resetting\n", f, f_thold);

            mod.reset();
        }
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        sinfo.n_draft_last = 0;

        const size_t cur_len = prompt.size();
        if (cur_len < mod.get_n()) {
            return;
        }

        const size_t n = mod.get_n();

        // add new ngrams in chunks
        if (sinfo.i_last + 32 < cur_len) {
            for (size_t i = sinfo.i_last; i < cur_len - n; ++i) {
                mod.add(prompt.data() + i);
            }

            sinfo.i_last = cur_len - n;
        }

        result.resize(n + params.n_max);
        for (size_t i = 0; i < n - 1; ++i) {
            result[i] = prompt.at(cur_len - n + 1 + i);
        }
        result[n - 1] = dparams.id_last;

        for (int i = 0; i < params.n_max; ++i) {
            const llama_token token = mod.get(result.data() + i);
            if (token == common_ngram_mod::EMPTY) {
                if (i < params.n_min) {
                    result.clear();
                    return;
                }

                result.resize(n + i);
                break;
            }
            result[n + i] = token;
        }

        // only return the m tokens that were drafted
        for (size_t i = 0; n + i < result.size(); ++i) {
            result[i] = result[n + i];
        }
        result.resize(result.size() - n);

        // store length of drafted n-gram for later acceptance analysis
        sinfo.n_draft_last = result.size();
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t /*n_draft_max*/) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id seq_id, uint16_t n_accepted, bool is_other) override {
        if (is_other) {
            return;
        }

        auto & sinfo = sinfos[seq_id];

        // compute acceptance fraction if we have a recorded draft length
        if (sinfo.n_draft_last > 0) {
            const double f_acc = (double)n_accepted / (double)sinfo.n_draft_last;
            if (f_acc < 0.25) {
                sinfo.n_low++;
                if (sinfo.n_low >= 5) {
                    if (verbose) {
                        SPC_TRC("low acceptance streak (%d) - resetting ngram_mod\n", sinfo.n_low);
                    }

                    mod.reset();
                    sinfo.n_low = 0;
                    sinfo.i_last = 0;
                }
            } else {
                sinfo.n_low = 0;
            }
        }
    }
};

struct common_speculative_impl_ngram_cache : public common_speculative_impl {
    common_params_speculative_ngram_cache params;

    uint16_t n_draft;

    struct seq_info {
        size_t cache_size = 0; // number of tokens in n-gram cache

        common_ngram_cache ngram_cache_context;
        common_ngram_cache ngram_cache_dynamic;
        common_ngram_cache ngram_cache_static;
    };

    std::vector<seq_info> sinfos;

    common_speculative_impl_ngram_cache(
            const common_params_speculative & params,
            uint32_t n_seq,
            uint16_t n_draft)
        : common_speculative_impl(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE, n_seq, n_draft)
        , params(params.ngram_cache)
        , n_draft(n_draft)
    {
        const auto & ngram = params.ngram_cache;

        SPC_TRC("%s", "adding speculative implementation 'ngram-cache'\n");
        SPC_TRC("- n_draft=%d, cache_static=%s, cache_dynamic=%s\n",
                n_draft,
                ngram.lookup_cache_static.empty() ? "none" : ngram.lookup_cache_static.c_str(),
                ngram.lookup_cache_dynamic.empty() ? "none" : ngram.lookup_cache_dynamic.c_str());

        sinfos.resize(n_seq);

        if (!ngram.lookup_cache_static.empty()) {
            try {
                auto ngram_cache_static = common_ngram_cache_load(ngram.lookup_cache_static);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_static = ngram_cache_static;
                }
            } catch (const std::ifstream::failure &) {
                SPC_ERR("failed to open static lookup cache: %s\n", ngram.lookup_cache_static.c_str());
                GGML_ABORT("Couldn't read static lookup cache");
            }
        }

        if (!ngram.lookup_cache_dynamic.empty()) {
            try {
                auto ngram_cache_dynamic = common_ngram_cache_load(ngram.lookup_cache_dynamic);

                for (auto & sinfo : sinfos) {
                    sinfo.ngram_cache_dynamic = ngram_cache_dynamic;
                }
            } catch (const std::ifstream::failure &) {
                std::error_code ec;
                const bool exists = std::filesystem::exists(ngram.lookup_cache_dynamic, ec);
                if (!exists && !ec) {
                    // missing file is created on destruction
                    SPC_WRN("dynamic lookup cache file does not exist: %s, starting with empty cache\n",
                            ngram.lookup_cache_dynamic.c_str());
                } else {
                    SPC_ERR("failed to open dynamic lookup cache: %s\n", ngram.lookup_cache_dynamic.c_str());
                    GGML_ABORT("Couldn't read dynamic lookup cache");
                }
            }
        }
    }

    ~common_speculative_impl_ngram_cache() override {
        if (params.lookup_cache_dynamic.empty() || sinfos.empty()) {
            return;
        }

        auto & dynamic_cache = sinfos.front().ngram_cache_dynamic;
        for (auto & sinfo : sinfos) {
            common_ngram_cache_merge(dynamic_cache, sinfo.ngram_cache_context);
        }

        SPC_INF("saving dynamic lookup cache at %s\n", params.lookup_cache_dynamic.c_str());
        common_ngram_cache_save(dynamic_cache, params.lookup_cache_dynamic);
    }

    void begin(llama_seq_id seq_id, const llama_tokens & /*prompt*/) override {
        sinfos[seq_id].cache_size = 0;
    }

    void draft_one(
            llama_seq_id seq_id,
            common_speculative_draft_params & dparams) {
        auto & sinfo = sinfos[seq_id];
        auto & result = *dparams.result;

        const auto & prompt = *dparams.prompt;

        llama_tokens inp;
        inp.reserve(prompt.size() + 1);
        for (size_t j = 0; j < prompt.size(); ++j) {
            inp.push_back(prompt[j]);
        }
        inp.push_back(dparams.id_last);

        if (sinfo.cache_size < inp.size()) {
            // Update context ngram cache with the full history so n-grams
            // ending at the new tokens have their preceding context
            common_ngram_cache_update(
                    sinfo.ngram_cache_context,
                    LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                    inp, inp.size() - sinfo.cache_size, false);
            sinfo.cache_size = inp.size();
        }

        result.push_back(dparams.id_last);

        common_ngram_cache_draft(
                inp, result, n_draft, LLAMA_NGRAM_MIN, LLAMA_NGRAM_MAX,
                sinfo.ngram_cache_context,
                sinfo.ngram_cache_dynamic,
                sinfo.ngram_cache_static);

        if (result.size() > 0) {
            // delete first token in result (which is the id_last token)
            result.erase(result.begin());
        }
    }

    bool process(const common_batch & /*batch*/) override {
        // TODO: implement
        return true;
    }

    void draft(common_speculative_draft_params_vec & dparams, int32_t /*n_draft_max*/) override {
        assert(dparams.size() == n_seq);

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) n_seq; ++seq_id) {
            auto & dp = dparams[seq_id];
            if (!dp.drafting) {
                continue;
            }

            draft_one(seq_id, dp);
        }
    }

    void accept(llama_seq_id /*seq_id*/, uint16_t /*n_accepted*/, bool /*is_other*/) override {
        // noop
    }
};

struct common_speculative {
    common_speculative_draft_params_vec dparams;

    // list of implementations to use and their states
    std::vector<std::unique_ptr<common_speculative_impl>> impls;

    // which implementaion was used for a given seq_id
    std::vector<common_speculative_impl *> impl_last;

    std::vector<double> synth_probs;
};

static common_ngram_map get_common_ngram_map(
        common_speculative_type type,
        const common_params_speculative_ngram_map & config) {
    uint16_t size_key   = config.size_n;
    uint16_t size_value = config.size_m;
    bool     key_only   = type == COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K;
    uint16_t min_hits   = config.min_hits;

    return common_ngram_map(size_key, size_value, key_only, min_hits);
}

static constexpr int32_t NGRAM_CACHE_DRAFT_SIZE = 8;

static std::unique_ptr<common_speculative_impl_ngram_cache> create_state_ngram_cache(
        const common_speculative_config & config,
        uint32_t n_seq) {
    return std::make_unique<common_speculative_impl_ngram_cache>(config.params, n_seq, NGRAM_CACHE_DRAFT_SIZE);
}

std::string common_speculative_type_name_str(const std::vector<common_speculative_type> & types) {
    std::string result;

    for (size_t i = 0; i < types.size(); i++) {
        if (i > 0) {
            result += ",";
        }
        result += common_speculative_type_to_str(types[i]);
    }
    return result;
}

const char * common_speculative_all_types_str() {
    static std::string all_types_str = []() {
        std::vector<common_speculative_type> types;
        types.reserve(COMMON_SPECULATIVE_TYPE_COUNT);
        for (int i = 0; i < COMMON_SPECULATIVE_TYPE_COUNT; i++) {
            types.push_back((common_speculative_type) i);
        }
        return common_speculative_type_name_str(types);
    }();
    return all_types_str.c_str();
}

std::string common_speculative_type_to_str(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_NONE:           return "none";
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:   return "draft-simple";
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:   return "draft-eagle3";
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:      return "draft-mtp";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:   return "draft-dflash";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:   return "draft-dspark";
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:  return "draft-dflash2";
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: return "draft-lilicorr";
        case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:   return "ngram-simple";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:    return "ngram-map-k";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:  return "ngram-map-k4v";
        case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:      return "ngram-mod";
        case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:    return "ngram-cache";
        case COMMON_SPECULATIVE_TYPE_NGRAM_COPY:     return "ngram-copy";
        default:                                     return "unknown";
    }
}

std::vector<common_speculative_type> common_speculative_types_from_names(const std::vector<std::string> & names) {
    std::vector<common_speculative_type> types;
    types.reserve(names.size());

    for (const auto & name : names) {
        auto type = common_speculative_type_from_name_map.find(name);
        if (type != common_speculative_type_from_name_map.end()) {
            if (type->second == COMMON_SPECULATIVE_TYPE_NONE) {
                return std::vector<common_speculative_type> { COMMON_SPECULATIVE_TYPE_NONE };
            }
            types.push_back(type->second);
            continue;
        }
        throw std::invalid_argument("unknown speculative type: " + name);
    }

    return types;
}

common_speculative_type common_speculative_type_from_name(const std::string & name) {
    const auto it = common_speculative_type_from_name_map.find(name);
    if (it == common_speculative_type_from_name_map.end()) {
        return COMMON_SPECULATIVE_TYPE_COUNT;
    }
    return it->second;
}

std::vector<common_speculative_type> common_speculative_types_from_gguf(const std::string & path) {
    struct gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };

    gguf_context_ptr gguf_ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!gguf_ctx) {
        return {};
    }

    const int64_t arch_id = gguf_find_key(gguf_ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(gguf_ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return {};
    }

    const std::string arch = gguf_get_val_str(gguf_ctx.get(), arch_id);
    if (arch != "dflash") {
        const int64_t block_count_id = gguf_find_key(gguf_ctx.get(), (arch + ".block_count").c_str());
        if (block_count_id < 0 || gguf_get_kv_type(gguf_ctx.get(), block_count_id) != GGUF_TYPE_UINT32 ||
                gguf_get_val_u32(gguf_ctx.get(), block_count_id) == 0) {
            return {};
        }
        const uint32_t block_count = gguf_get_val_u32(gguf_ctx.get(), block_count_id);

        if (gguf_find_tensor(gguf_ctx.get(), ("blk." + std::to_string(block_count - 1) + ".nextn.eh_proj.weight").c_str()) >= 0) {
            return { COMMON_SPECULATIVE_TYPE_DRAFT_MTP };
        }

        return {};
    }

    // draft-dflash runs every DFlash family draft, the head of the loaded draft picks the driver
    const auto type = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;

    SPC_INF("auto-detected speculative type '%s' from the draft model metadata\n", common_speculative_type_to_str(type).c_str());

    return { type };
}

// the header values the draft/model match depends on; 0 or empty when absent
struct common_speculative_gguf_header {
    std::string          arch;
    int64_t              n_embd     = 0; // <arch>.embedding_length
    int64_t              n_embd_out = 0; // <arch>.embedding_length_out, else n_embd, as llama_hparams::n_embd_out()
    int64_t              n_layer    = 0; // <arch>.block_count without the nextn layers, as llama_hparams::n_layer()
    int64_t              n_vocab    = 0; // the tokenizer's tokens, else <arch>.vocab_size, as the vocab loader
    int64_t              block_size = 0; // <arch>.block_size if a u32 within int32, as the loader and the graph read it
    bool                 has_markov = false;
    std::vector<int64_t> target_layers;
};

// a scalar of any integer type; negative values read as 0
static int64_t common_speculative_gguf_int(const gguf_context * ctx, const std::string & key) {
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0) {
        return 0;
    }
    switch (gguf_get_kv_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  return gguf_get_val_u8 (ctx, id);
        case GGUF_TYPE_UINT16: return gguf_get_val_u16(ctx, id);
        case GGUF_TYPE_UINT32: return gguf_get_val_u32(ctx, id);
        case GGUF_TYPE_UINT64: return (int64_t) std::min<uint64_t>(gguf_get_val_u64(ctx, id), INT64_MAX);
        case GGUF_TYPE_INT8:   return std::max<int64_t>(0, gguf_get_val_i8 (ctx, id));
        case GGUF_TYPE_INT16:  return std::max<int64_t>(0, gguf_get_val_i16(ctx, id));
        case GGUF_TYPE_INT32:  return std::max<int64_t>(0, gguf_get_val_i32(ctx, id));
        case GGUF_TYPE_INT64:  return std::max<int64_t>(0, gguf_get_val_i64(ctx, id));
        default:               return 0;
    }
}

// an array of any integer type; gguf_get_arr_data asserts on a string array, so other element types read as empty
static std::vector<int64_t> common_speculative_gguf_int_array(const gguf_context * ctx, const std::string & key) {
    std::vector<int64_t> values;
    const int64_t id = gguf_find_key(ctx, key.c_str());
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY) {
        return values;
    }
    const size_t n = gguf_get_arr_n(ctx, id);
    const auto read = [&](auto typed) {
        using T = decltype(typed);
        const T * items = static_cast<const T *>(gguf_get_arr_data(ctx, id));
        for (size_t i = 0; i < n; ++i) {
            values.push_back((int64_t) items[i]);
        }
    };
    switch (gguf_get_arr_type(ctx, id)) {
        case GGUF_TYPE_UINT8:  read(uint8_t {}); break;
        case GGUF_TYPE_INT8:   read(int8_t  {}); break;
        case GGUF_TYPE_UINT16: read(uint16_t{}); break;
        case GGUF_TYPE_INT16:  read(int16_t {}); break;
        case GGUF_TYPE_UINT32: read(uint32_t{}); break;
        case GGUF_TYPE_INT32:  read(int32_t {}); break;
        case GGUF_TYPE_UINT64: read(uint64_t{}); break; // past INT64_MAX reads as negative, which is no layer either
        case GGUF_TYPE_INT64:  read(int64_t {}); break;
        default: break;
    }
    return values;
}

// whether tensor is in another file of the split model whose file split_no of split_count is path, named as the
// model loader finds the files
static bool common_speculative_tensor_in_other_splits(const std::string & path, int64_t split_no, int64_t split_count, const char * tensor) {
    if (split_no < 0 || split_no >= split_count || split_count > UINT16_MAX) {
        return false;
    }
    std::vector<char> buf(path.size() + 64);
    if (llama_split_prefix(buf.data(), buf.size(), path.c_str(), (int32_t) split_no, (int32_t) split_count) <= 0) {
        return false;
    }
    const std::string prefix(buf.data());
    for (int64_t i = 0; i < split_count; ++i) {
        if (i == split_no || llama_split_path(buf.data(), buf.size(), prefix.c_str(), (int32_t) i, (int32_t) split_count) <= 0) {
            continue;
        }
        const gguf_init_params gguf_params = {
            /* .no_alloc = */ true,
            /* .ctx      = */ nullptr,
        };
        gguf_context_ptr ctx(gguf_init_from_file(buf.data(), gguf_params));
        if (ctx && gguf_find_tensor(ctx.get(), tensor) >= 0) {
            return true;
        }
    }
    return false;
}

static bool common_speculative_read_header(const std::string & path, common_speculative_gguf_header & hdr) {
    const gguf_init_params gguf_params = {
        /* .no_alloc = */ true,
        /* .ctx      = */ nullptr,
    };
    gguf_context_ptr ctx(gguf_init_from_file(path.c_str(), gguf_params));
    if (!ctx) {
        return false;
    }
    const int64_t arch_id = gguf_find_key(ctx.get(), "general.architecture");
    if (arch_id < 0 || gguf_get_kv_type(ctx.get(), arch_id) != GGUF_TYPE_STRING) {
        return false;
    }
    hdr.arch = gguf_get_val_str(ctx.get(), arch_id);
    const std::string p = hdr.arch + ".";

    hdr.n_embd     = common_speculative_gguf_int(ctx.get(), p + "embedding_length");
    hdr.n_embd_out = common_speculative_gguf_int(ctx.get(), p + "embedding_length_out");
    if (hdr.n_embd_out == 0) {
        hdr.n_embd_out = hdr.n_embd;
    }
    const int64_t n_layer_all   = common_speculative_gguf_int(ctx.get(), p + "block_count");
    const int64_t n_layer_nextn = common_speculative_gguf_int(ctx.get(), p + "nextn_predict_layers");
    hdr.n_layer = n_layer_all > n_layer_nextn ? n_layer_all - n_layer_nextn : 0;

    // a looped model (Inkling 2 Mini) runs layers [loop.start, loop.end) loop.count times, its layer inputs are indexed by visit
    const int64_t loop_count = common_speculative_gguf_int(ctx.get(), p + "loop.count");
    const int64_t loop_start = common_speculative_gguf_int(ctx.get(), p + "loop.start");
    const int64_t loop_end   = common_speculative_gguf_int(ctx.get(), p + "loop.end");
    if (loop_count > 1 && loop_start < loop_end && loop_end <= hdr.n_layer && loop_count <= 64) {
        hdr.n_layer += (loop_count - 1)*(loop_end - loop_start);
    }

    const int64_t tokens_id = gguf_find_key(ctx.get(), "tokenizer.ggml.tokens");
    if (tokens_id >= 0 && gguf_get_kv_type(ctx.get(), tokens_id) == GGUF_TYPE_ARRAY) {
        hdr.n_vocab = (int64_t) gguf_get_arr_n(ctx.get(), tokens_id);
    } else {
        hdr.n_vocab = common_speculative_gguf_int(ctx.get(), p + "vocab_size");
    }

    // the loader reads it into a uint32_t, refusing any other type, and the Markov head parses it with std::stoi
    const int64_t block_size_id = gguf_find_key(ctx.get(), (p + "block_size").c_str());
    if (block_size_id >= 0 && gguf_get_kv_type(ctx.get(), block_size_id) == GGUF_TYPE_UINT32 &&
            gguf_get_val_u32(ctx.get(), block_size_id) <= (uint32_t) INT32_MAX) {
        hdr.block_size = gguf_get_val_u32(ctx.get(), block_size_id);
    }
    hdr.has_markov    = gguf_find_tensor(ctx.get(), "markov_w1.weight") >= 0;
    hdr.target_layers = common_speculative_gguf_int_array(ctx.get(), p + "target_layers");
    // a draft of a looped model names the layer visits it reads in target_visits, which the loader uses instead
    if (auto visits = common_speculative_gguf_int_array(ctx.get(), p + "target_visits"); !visits.empty()) {
        hdr.target_layers = std::move(visits);
    }

    // the loader assembles every file's tensors into one model, while the metadata is only in the first
    const int64_t split_count = common_speculative_gguf_int(ctx.get(), "split.count");
    if (!hdr.has_markov && split_count > 1) {
        hdr.has_markov = common_speculative_tensor_in_other_splits(path, common_speculative_gguf_int(ctx.get(), "split.no"), split_count, "markov_w1.weight");
    }
    return true;
}

std::string common_speculative_draft_mismatch(const common_params & params, const std::string & path_target) {
    const auto & spec = params.speculative;
    const auto has_type = [&](common_speculative_type type) {
        return std::find(spec.types.begin(), spec.types.end(), type) != spec.types.end();
    };
    const bool is_dflash = has_type(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) || has_type(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK);
    const bool is_mtp    = has_type(COMMON_SPECULATIVE_TYPE_DRAFT_MTP);
    if (spec.draft.mparams.path.empty() || (!is_dflash && !is_mtp)) {
        return "";
    }

    common_speculative_gguf_header dft;
    common_speculative_gguf_header tgt;
    if (!common_speculative_read_header(spec.draft.mparams.path, dft) || !common_speculative_read_header(path_target, tgt)) {
        return "";
    }

    std::string reason;
    const auto add = [&reason](const std::string & part) {
        reason += reason.empty() ? "" : "; ";
        reason += part;
    };
    // the draft vocabulary sizes the draft model's token embeddings and Markov head, which are indexed with the
    // model's token ids; a d2t map only shrinks the output head and scatters it back to that vocabulary
    if (dft.n_vocab > 0 && tgt.n_vocab > 0 && dft.n_vocab != tgt.n_vocab) {
        add(std::to_string(dft.n_vocab) + " tokens, the model's " + std::to_string(tgt.n_vocab));
    }

    if (dft.arch == "dflash") {
        if (!is_dflash) {
            return reason;
        }
        // the input projection takes each target layer's hidden state at the draft model's own width
        if (dft.n_embd > 0 && tgt.n_embd > 0 && dft.n_embd != tgt.n_embd) {
            add("hidden width " + std::to_string(dft.n_embd) + ", the model's " + std::to_string(tgt.n_embd));
        }
        // the layer inputs 0 through n_layer are extracted, the last being the final hidden state
        if (tgt.n_layer > 0) {
            for (const int64_t il : dft.target_layers) {
                if (il < 0 || il > tgt.n_layer) {
                    add("it reads target layer " + std::to_string(il) + ", the model has " + std::to_string(tgt.n_layer) + " layers");
                    break;
                }
            }
        }
        // the Markov head is built under draft-dspark and draft-dflash alike and asserts a positive block size
        if (dft.has_markov && dft.block_size <= 0) {
            add("it has a DSpark Markov head but no positive dflash.block_size");
        }
    } else if (is_mtp) {
        // an external MTP head reads the model's output hidden state
        if (dft.n_embd_out > 0 && tgt.n_embd_out > 0 && dft.n_embd_out != tgt.n_embd_out) {
            add("hidden width " + std::to_string(dft.n_embd_out) + ", the model's " + std::to_string(tgt.n_embd_out));
        }
    }
    return reason;
}

static uint32_t common_get_enabled_speculative_configs(const std::vector<common_speculative_type> & configs) {
    uint32_t result = 0;
    for (size_t i = 0; i < configs.size(); i++) {
        result |= (1u << configs[i]);
    }
    return result;
}

static bool is_model_drafter(common_speculative_type type) {
    switch (type) {
        case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
        case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
        case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
        case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
        case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
            return true;
        default:
            return false;
    }
}

bool common_speculative_supports_prompt_copy(const common_params_speculative & spec, const llama_model * draft) {
    const auto variant = draft ? llama_model_dflash_variant(draft) : LLAMA_DFLASH_VARIANT_NONE;
    return variant != LLAMA_DFLASH_VARIANT_DSPARK && variant != LLAMA_DFLASH_VARIANT_LILICORR &&
        std::none_of(spec.types.begin(), spec.types.end(), [](common_speculative_type type) {
            return type == COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3 || type == COMMON_SPECULATIVE_TYPE_DRAFT_MTP ||
                   type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK || type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
}

struct configured_draft_limits {
    int32_t model = -1; // no model drafter configured; an explicit n_max of zero is distinct
    int32_t ngram = 0;
    int32_t copy  = 0; // verified in one pass, so it never sizes the recurrent snapshots
};

static configured_draft_limits get_configured_draft_limits(const common_params_speculative & spec) {
    configured_draft_limits limits;

    for (const auto type : spec.types) {
        switch (type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3:
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                limits.model = std::max(0, spec.draft.n_max);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
                limits.ngram = std::max(limits.ngram, (int32_t) spec.ngram_simple.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
                limits.ngram = std::max(limits.ngram, (int32_t) spec.ngram_map_k.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
                limits.ngram = std::max(limits.ngram, (int32_t) spec.ngram_map_k4v.size_m);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
                limits.ngram = std::max(limits.ngram, spec.ngram_mod.n_max);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
                limits.ngram = std::max(limits.ngram, NGRAM_CACHE_DRAFT_SIZE);
                break;
            case COMMON_SPECULATIVE_TYPE_NGRAM_COPY:
                limits.copy = common_ngram_copy::max_rows - 1;
                break;
            case COMMON_SPECULATIVE_TYPE_NONE:
            case COMMON_SPECULATIVE_TYPE_COUNT:
                break;
        }
    }

    return limits;
}

uint32_t common_params_speculative::need_n_rs_seq() const {
    const auto limits = get_configured_draft_limits(*this);
    if (limits.model < 0) {
        return 0;
    }

    // a tree draft of LLAMA_SPEC_TREE_N nodes needs a rollback slot per node (trees are off with LLAMA_SPEC_TREE=0)
    const common_spec_tree_env & tree = common_spec_tree_env_get();
    const int32_t n_tree = tree.mode != 0 ? tree.n : 0;

    return (uint32_t) std::max({ limits.model, std::min(limits.ngram, ngram_rs_max), n_tree });
}

int32_t common_speculative_n_max(const common_params_speculative * spec, bool include_prompt_copy) {
    const auto limits = get_configured_draft_limits(*spec);
    return std::max({limits.model, limits.ngram, include_prompt_copy ? limits.copy : 0});
}

bool common_speculative_drafts_trees(const common_speculative * spec) {
    if (spec == nullptr || spec->impls.empty()) {
        return false;
    }

    // the DFlash2 lattice is the only one that grows trees (common_speculative_lattice_tree)
    for (const auto & impl : spec->impls) {
        if (impl->type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) {
            return false;
        }
    }

    return true;
}

int32_t common_speculative_n_max(const common_speculative * spec, bool include_prompt_copy) {
    int32_t n_max = 0;

    if (spec == nullptr) {
        return n_max;
    }

    for (const auto & impl : spec->impls) {
        if (!include_prompt_copy && impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_COPY) {
            continue;
        }
        n_max = std::max(n_max, std::max(0, impl->n_max));
    }

    return n_max;
}

int32_t common_speculative_n_max_mixed_model(const common_speculative * spec) {
    if (spec == nullptr || spec->impls.size() < 2) {
        return -1;
    }

    int32_t n_max_model = -1;
    bool has_non_model = false;
    for (const auto & impl : spec->impls) {
        if (is_model_drafter(impl->type)) {
            n_max_model = std::max(n_max_model, std::max(0, impl->n_max));
        } else {
            has_non_model = true;
        }
    }
    return has_non_model ? n_max_model : -1;
}

bool common_speculative_has_dflash2(const common_speculative * spec) {
    return spec && std::any_of(spec->impls.begin(), spec->impls.end(), [](const auto & impl) {
        return impl->is_dflash2;
    });
}

void common_speculative_set_default_n_max(common_params_speculative & spec) {
    const auto has_type = [&](common_speculative_type type) {
        return std::find(spec.types.begin(), spec.types.end(), type) != spec.types.end();
    };
    // draft-dspark keeps the generic default: its draft length has not been measured. draft-dflash runs a draft with a
    // Markov head as DSpark, so that draft keeps it too
    const auto has_markov = [&]() {
        common_speculative_gguf_header hdr;
        return !spec.draft.mparams.path.empty() && common_speculative_read_header(spec.draft.mparams.path, hdr) && hdr.has_markov;
    };
    // DFlash2 and LiliCorr drafts ran as draft-dflash before they had their own types
    const bool is_dflash = has_type(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) || has_type(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR) ||
                           (has_type(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH) && !has_markov());
    if (is_dflash && !spec.draft.n_max_explicit) {
        spec.draft.n_max = common_params_speculative_draft::n_max_dflash;
    }
}

std::vector<double> common_speculative_synth_rates_resolve(const common_params_speculative * spec, int32_t n_max) {
    const bool has_length = spec->synth_len != -1.0;
    const bool has_rates  = !spec->synth_rates.empty();

    if (!has_length && !has_rates) {
        return {};
    }
    if (has_length && has_rates) {
        throw std::invalid_argument("synthetic acceptance length and rates are mutually exclusive");
    }

    if (n_max <= 0) {
        throw std::invalid_argument("synthetic acceptance requires at least one speculative token");
    }

    if (has_rates) {
        const auto & rates = spec->synth_rates;
        if (rates.size() != (size_t) n_max) {
            throw std::invalid_argument(string_format(
                    "synthetic acceptance rates must contain %d values, got %zu", n_max, rates.size()));
        }

        for (size_t i = 0; i < rates.size(); ++i) {
            if (!std::isfinite(rates[i]) || rates[i] < 0.0 || rates[i] > 1.0) {
                throw std::invalid_argument("synthetic acceptance rates must be finite and within [0, 1]");
            }
            if (i > 0 && rates[i] > rates[i - 1]) {
                throw std::invalid_argument("synthetic acceptance rates must be monotonically non-increasing");
            }
        }

        return rates;
    }

    const double length = spec->synth_len;
    const double length_max = (double) n_max + 1.0;
    if (!std::isfinite(length) || length < 1.0 || length > length_max) {
        throw std::invalid_argument(string_format(
                "synthetic acceptance length must be finite and within [1, %.0f]", length_max));
    }

    double p = 0.0;
    if (length == length_max) {
        p = 1.0;
    } else if (length > 1.0) {
        double p_min = 0.0;
        double p_max = 1.0;
        for (int i = 0; i < 32; ++i) {
            const double p_mid = 0.5 * (p_min + p_max);
            double sum = 0.0;
            double term = p_mid;
            for (int32_t j = 0; j < n_max; ++j) {
                sum += term;
                term *= p_mid;
            }

            if (sum < length - 1.0) {
                p_min = p_mid;
            } else {
                p_max = p_mid;
            }
        }
        p = 0.5 * (p_min + p_max);
    }

    std::vector<double> rates;
    rates.reserve(n_max);
    double rate = p;
    for (int32_t i = 0; i < n_max; ++i) {
        rates.push_back(rate);
        rate *= p;
    }

    return rates;
}

const std::vector<double> & common_speculative_get_synth_probs(const common_speculative * spec) {
    GGML_ASSERT(spec);
    return spec->synth_probs;
}

common_params common_base_params_to_speculative(const common_params & params) {
    const bool has_draft = params.speculative.has_dft();

    const auto & params_spec = params.speculative.draft;
    common_params result = params;

    result.embedding    = false;
    result.pooling_type = LLAMA_POOLING_TYPE_UNSPECIFIED;

    if (has_draft) {
        // default to global devices value
        if (!params_spec.devices.empty()) {
            result.devices           = params_spec.devices;
        }
        result.model                 = params_spec.mparams;
        result.n_gpu_layers          = params_spec.n_gpu_layers;
        result.tensor_buft_overrides = params_spec.tensor_buft_overrides;

        // a draft pinned to a single device doesn't need the meta wrapper an inherited -sm tensor would give it
        // (the device list is null-terminated, so a single device means size 2)
        const size_t n_devs = std::count_if(params_spec.devices.begin(), params_spec.devices.end(),
                [](ggml_backend_dev_t d) { return d != nullptr; });
        if (n_devs == 1) {
            result.split_mode = LLAMA_SPLIT_MODE_LAYER;
        }

        if (params_spec.cpuparams.n_threads > 0) {
            result.cpuparams.n_threads       = params_spec.cpuparams.n_threads;
            result.cpuparams_batch.n_threads = params_spec.cpuparams_batch.n_threads;
        }
    }

    result.cache_type_k  = params_spec.cache_type_k;
    result.cache_type_v  = params_spec.cache_type_v;
    result.n_outputs_max = params.n_parallel;
    result.n_outputs_max_per_seq = 1;

    if (params_spec.n_ubatch > 0) {
        result.n_ubatch = params_spec.n_ubatch;
    }

    // the MoE cache is only used by the target context
    result.moe_cache_size = 0;

    // dflash/dspark decode the whole noise block in a single pass and sample every block position on the backend
    // TODO: refactor such properties to be announced by the speculative types
    //       something like `struct common_speculative_type_props common_speculative_type_get_props(...);`
    const bool has_block_draft = std::any_of(
        params.speculative.types.begin(), params.speculative.types.end(),
        [](common_speculative_type t) {
            return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK  ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 ||
                   t == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
        });
    if (has_block_draft) {
        // per-seq output positions: DFlash decodes anchor + n_max masks (n_max + 1); DSpark n_max -> +1 covers both
        const int32_t per_seq = std::max(1, params_spec.n_max + 1);
        result.n_outputs_max = params.n_parallel * per_seq;
        if (params_spec.backend_sampling) {
            result.n_outputs_max_per_seq = per_seq;
        }
    }

    return result;
}

struct common_speculative_init_result::impl {
    impl() = default;
    ~impl() = default;

    // note: the order in which model, context, etc. are declared matters because their destructors will be called bottom-to-top
    llama_model_ptr   model;
    llama_context_ptr context;
};

common_speculative_init_result::common_speculative_init_result(
    common_params & params,
      llama_model * model_tgt,
    llama_context * ctx_tgt) :
    pimpl(new impl{}) {
    const bool has_draft = params.speculative.has_dft();
    const bool spec_mtp = std::find(params.speculative.types.begin(),
                                    params.speculative.types.end(),
                                    COMMON_SPECULATIVE_TYPE_DRAFT_MTP) != params.speculative.types.end();

    auto mparams = common_model_params_to_llama(params);
    auto cparams = common_context_params_to_llama(params);

    if (spec_mtp) {
        cparams.ctx_type = LLAMA_CONTEXT_TYPE_MTP;
        cparams.ctx_other_share_compute = true;
    }

    // the draft context holds as many tokens per sequence as the target context
    cparams.n_ctx = llama_n_ctx(ctx_tgt);

    // note: for small models maybe we can set this to the maximum possible draft from all speculative types
    //       the extra memory for small models is likely negligible?
    cparams.n_rs_seq  = 0;
    cparams.ctx_other = ctx_tgt;

    std::string model_path;
    if (has_draft) {
        model_path = params.speculative.draft.mparams.path;
        LOG_INF("%s: loading draft model '%s'\n", __func__, model_path.c_str());

        llama_model * model_dft = common_model_load(params.speculative.draft.mparams.get_paths(), mparams);
        if (model_dft == NULL) {
            LOG_ERR("%s: failed to load draft model, '%s'\n", __func__, model_path.c_str());
            return;
        }

        pimpl->model.reset(model_dft);

        llama_context * ctx_dft = llama_init_from_model(model_dft, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    } else if (spec_mtp) {
        model_path = params.model.path;

        LOG_INF("%s: creating MTP draft context against the target model '%s'\n", __func__, model_path.c_str());

        llama_context * ctx_dft = llama_init_from_model(model_tgt, cparams);
        if (ctx_dft == nullptr) {
            LOG_ERR("%s: failed to create MTP context\n", __func__);
            return;
        }

        pimpl->context.reset(ctx_dft);
    }
}

common_speculative_init_result::~common_speculative_init_result() = default;

llama_model * common_speculative_init_result::model() {
    return pimpl->model.get();
}

llama_context * common_speculative_init_result::context() {
    return pimpl->context.get();
}

common_speculative_init_result_ptr common_speculative_init_from_params(common_params & params, llama_model * model_tgt, llama_context * ctx_tgt) {
    return std::make_unique<common_speculative_init_result>(params, model_tgt, ctx_tgt);
}

common_speculative_output_limits common_speculative_get_output_limits(
        int32_t n_batch, int32_t n_parallel, int32_t n_draft) {
    const int64_t per_seq = 1 + (int64_t) std::max(0, n_draft);
    const int64_t total   = (int64_t) n_parallel * per_seq;

    return {
        /* .total   = */ (int32_t) std::min<int64_t>(n_batch, total),
        /* .per_seq = */ (int32_t) std::min<int64_t>(n_batch, per_seq),
    };
}

// --spec-draft-vocab restricts a DFlash2 drafter only; it is applied before any speculative state changes, so a rejected value leaves the contexts as they were
static void common_speculative_apply_draft_vocab(common_params_speculative & params) {
    // draft-dflash runs DFlash2 drafts too (the head of the draft picks the driver)
    const bool has_dflash = std::any_of(params.types.begin(), params.types.end(), [](common_speculative_type t) {
        return t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH || t == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;
    });

    // the default for the 248320-token vocabulary of Qwen3.5 and later: tokens [0, 148288) and the special tokens from
    // 248000, Splash's draft vocabulary (kQwenDraftVocabulary). The head then scores ~60% of the vocabulary: Qwen4-35B-A3B
    // + DFlash2 on an M5 Ultra +0.8-1.6% client t/s at 4-8 requests. A rejected default keeps the whole vocabulary
    if (params.draft.vocab_ranges.empty()) {
        if (params.draft.vocab_full || !has_dflash || params.draft.ctx_dft == nullptr) {
            return;
        }
        // the Qwen tokenizer only (its pre-tokenizer, as the GGUF names it), not just any vocabulary of that size, and the
        // end-of-generation tokens kept, or the draft could never propose the end of a reply
        const llama_model * model = llama_get_model(params.draft.ctx_dft);
        const llama_vocab * vocab = llama_model_get_vocab(model);
        if (llama_vocab_n_tokens(vocab) != 248320) {
            return;
        }
        char pre[32] = {};
        if (llama_model_meta_val_str(model, "tokenizer.ggml.pre", pre, sizeof(pre)) < 0 ||
                (strcmp(pre, "qwen35") != 0 && strcmp(pre, "qwen4") != 0)) {
            return;
        }
        for (const llama_token t : { llama_vocab_eos(vocab), llama_vocab_eot(vocab) }) {
            if (t != LLAMA_TOKEN_NULL && t >= 148288 && t < 248000) {
                return;
            }
        }
        if (llama_set_draft_vocab(params.draft.ctx_dft, QWEN_DRAFT_VOCAB, 2)) {
            // the narrower tier: measured with Qwen4-35B-A3B + DFlash2 on an M5 Ultra (see the commit that added it), so
            // on by default only for a drafter on Metal and the Qwen tokenizer whose ids the tiers name;
            // LLAMA_SPEC_DRAFT_NARROW=1 elsewhere (still the Qwen tokenizer), 0 never
            const char * env = getenv("LLAMA_SPEC_DRAFT_NARROW");
            params.draft.vocab_tiers = common_qwen_draft_vocab_layout(model) &&
                    (env ? atoi(env) != 0 : common_model_has_metal_device(model));
            LOG_INF("%s: draft vocabulary: tokens [0, 148288) and [248000, 248320)%s (default, --spec-draft-vocab all for every token)\n",
                    __func__, params.draft.vocab_tiers ? ", [0, 95744) while the recent tokens lie in it" : "");
        }
        return;
    }

    const auto & ranges = params.draft.vocab_ranges;

    if (params.draft.vocab_auto && (ranges.size() != 2 || ranges[0] != 0)) {
        throw std::runtime_error("automatic draft vocabulary needs a prefix starting at token 0");
    }
    if (!has_dflash || params.draft.ctx_dft == nullptr) {
        throw std::runtime_error("--spec-draft-vocab needs --spec-type draft-dflash or draft-dflash2 and a draft model");
    }

    if (ranges.size() % 2 != 0 || !llama_set_draft_vocab(params.draft.ctx_dft, ranges.data(), (int32_t) ranges.size()/2)) {
        const llama_model * model = llama_get_model(params.draft.ctx_dft);
        throw std::runtime_error("--spec-draft-vocab needs a DFlash2 drafter with a full-vocabulary head and non-empty, ascending, disjoint ranges within its " +
                std::to_string(llama_vocab_n_tokens(llama_model_get_vocab(model))) + "-token vocabulary that cover at least its " +
                std::to_string(llama_model_dflash_selector_top_k(model)) + " selector candidates");
    }

    LOG_INF("%s: draft vocabulary: %zu token id ranges\n", __func__, ranges.size()/2);
}

// only the DFlash family can walk a lattice; the implementation's constructor checks that the draft has one
static bool common_speculative_has_dflash_config(const std::vector<common_speculative_config> & configs) {
    return std::any_of(configs.begin(), configs.end(), [](const common_speculative_config & config) {
        return config.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH  || config.type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ||
               config.type == COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 || config.type == COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR;
    });
}

// initialization of the speculative decoding system
//
common_speculative * common_speculative_init(common_params_speculative & params, uint32_t n_seq) {
    common_speculative_apply_draft_vocab(params);
    if (!params.radv_gfx1151.has_value()) {
        params.radv_gfx1151 = params.draft.ctx_tgt != nullptr && common_model_is_radv_gfx1151(llama_get_model(params.draft.ctx_tgt));
    }

    // Compute the implementations to use based on the config and their order of preference
    std::vector<common_speculative_config> configs = {}; // list of speculative configs to try
    {
        uint32_t enabled_configs = common_get_enabled_speculative_configs(params.types);

        // the DFlash family types share the draft context, so one run uses at most one of them
        const uint32_t dflash_configs = enabled_configs & (
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)  | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK) |
                (1u << COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2) | (1u << COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR));
        if (dflash_configs & (dflash_configs - 1)) {
            throw std::runtime_error("draft-dflash, draft-dflash2, draft-dspark and draft-lilicorr cannot be combined");
        }

        auto add_config_if_enabled = [&](common_speculative_type type, bool available = true) {
            if (available && (enabled_configs & (1u << type))) {
                configs.emplace_back(type, params);
            }
        };

        // when adding a new type - update here the logic above
        static_assert(COMMON_SPECULATIVE_TYPE_COUNT == 14);

        // this list here defines the priority of the speculators
        // the one with highest priority are listed first
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_COPY);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_MOD);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_NGRAM_CACHE);

        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_MTP,      params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK,   params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2,  params.draft.ctx_dft != nullptr);
        add_config_if_enabled(COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR, params.draft.ctx_dft != nullptr);
    }

    if (params.draft.n_short > 0 && !configs.empty() && !common_speculative_has_dflash_config(configs)) {
        throw std::runtime_error(LATTICE_N_SHORT_ERROR);
    }

    std::vector<std::unique_ptr<common_speculative_impl>> impls = {};

    for (const common_speculative_config & config : configs) {
        switch (config.type) {
            case COMMON_SPECULATIVE_TYPE_NONE:
                break;
            case COMMON_SPECULATIVE_TYPE_DRAFT_SIMPLE: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_simple>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_EAGLE3: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_eagle3>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_MTP: {
                impls.push_back(std::make_unique<common_speculative_impl_draft_mtp>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
            case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR: {
                common_speculative_type type_model = COMMON_SPECULATIVE_TYPE_NONE;
                switch (llama_model_dflash_variant(llama_get_model(config.params.draft.ctx_dft))) {
                    case LLAMA_DFLASH_VARIANT_DFLASH:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH;   break;
                    case LLAMA_DFLASH_VARIANT_DFLASH2:  type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2;  break;
                    case LLAMA_DFLASH_VARIANT_DSPARK:   type_model = COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK;   break;
                    case LLAMA_DFLASH_VARIANT_LILICORR: type_model = COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR; break;
                    case LLAMA_DFLASH_VARIANT_NONE:     break;
                }
                if (type_model == COMMON_SPECULATIVE_TYPE_NONE) {
                    throw std::runtime_error(string_format("--spec-type %s requires a DFlash draft model",
                            common_speculative_type_to_str(config.type).c_str()));
                }

                // draft-dflash runs every DFlash family draft, the other types must match the head of the draft
                if (config.type != COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH && config.type != type_model) {
                    throw std::runtime_error(string_format("--spec-type %s does not match the draft model: use %s",
                            common_speculative_type_to_str(config.type).c_str(), common_speculative_type_to_str(type_model).c_str()));
                }

                // a DSpine draft runs the plain DFlash decoder but packs a DFlash2 lattice, which the DFlash2 walk consumes
                const bool is_dspine = llama_model_is_dspine(llama_get_model(config.params.draft.ctx_dft));
                switch (is_dspine ? COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 : type_model) {
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dspark>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash2>(config.params, n_seq));
                        break;
                    case COMMON_SPECULATIVE_TYPE_DRAFT_LILICORR:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_lilicorr>(config.params, n_seq));
                        break;
                    default:
                        impls.push_back(std::make_unique<common_speculative_impl_draft_dflash>(config.params, n_seq));
                        break;
                }
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE: {
                common_ngram_map ngram_map = get_common_ngram_map(config.type, config.params.ngram_simple);

                uint16_t ngram_size_key   = ngram_map.size_key;
                uint16_t mgram_size_value = ngram_map.size_value;

                auto config_simple = common_ngram_simple_config {
                    /* .size_ngram   = */ ngram_size_key,
                    /* .size_mgram   = */ mgram_size_value,
                    /* .strix_period = */ config.params.radv_gfx1151.value_or(false)
                };
                auto state = std::make_unique<common_speculative_impl_ngram_simple>(
                    /* .params = */ config.params,
                    /* .n_seq  = */ n_seq,
                    /* .state  = */ config_simple
                );
                impls.push_back(std::move(state));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_map_k>(
                            get_common_ngram_map(config.type, config.params.ngram_map_k4v), n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD: {
                impls.push_back(
                        std::make_unique<common_speculative_impl_ngram_mod>(config.params, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE: {
                impls.push_back(create_state_ngram_cache(config, n_seq));
                break;
            }
            case COMMON_SPECULATIVE_TYPE_NGRAM_COPY: {
                impls.push_back(std::make_unique<common_speculative_impl_ngram_copy>(n_seq));
                break;
            }
            default:
                break;
        }
    }

    if (impls.empty()) {
        SPC_TRC("%s", "no implementations specified for speculative decoding\n");
        return nullptr;
    }

    // the n-gram drafters ignore p_min, and DSpark uses it as the cutoff of its confidence head
    const bool uses_p_min = std::any_of(impls.begin(), impls.end(), [](const auto & impl) {
        switch (impl->type) {
            case COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK:
            case COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MAP_K4V:
            case COMMON_SPECULATIVE_TYPE_NGRAM_MOD:
            case COMMON_SPECULATIVE_TYPE_NGRAM_CACHE:
            case COMMON_SPECULATIVE_TYPE_NGRAM_COPY:
                return false;
            default:
                return true;
        }
    });

    if (params.draft.probabilistic && params.draft.p_min > 0.0f && uses_p_min) {
        LOG_WRN("%s: --spec-draft-p-min %.2f stops sampled drafts early, consider setting it to 0 with --spec-draft-sampling probabilistic\n",
                __func__, (double) params.draft.p_min);
    }

    common_speculative_ptr result(new common_speculative {
        /* .dparams     = */ common_speculative_draft_params_vec(n_seq),
        /* .impls       = */ std::move(impls),
        /* .impl_last   = */ std::vector<common_speculative_impl *>(n_seq, nullptr),
        /* .synth_probs = */ {},
    });

    const int32_t n_max_configured = common_speculative_n_max(&params);
    const int32_t n_max_effective  = common_speculative_n_max(result.get());
    const auto rates = common_speculative_synth_rates_resolve(&params, n_max_effective);

    std::vector<std::string> rates_str;
    rates_str.reserve(rates.size());
    result->synth_probs.reserve(rates.size());
    double rate_prev = 1.0;
    double acceptance_length = 1.0;
    for (const double rate : rates) {
        result->synth_probs.push_back(rate_prev > 0.0 ? rate / rate_prev : 0.0);
        rates_str.push_back(string_format("%.6g", rate));
        rate_prev = rate;
        acceptance_length += rate;
    }
    if (!result->synth_probs.empty()) {
        SPC_WRN("%s", "synthetic speculative acceptance is enabled for benchmarking; generated output is not valid\n");
        if (n_max_effective != n_max_configured) {
            SPC_WRN("synthetic acceptance draft limit was reduced from %d to %d by the initialized speculative implementations\n",
                    n_max_configured, n_max_effective);
        }
        SPC_INF("synthetic acceptance: n_max = %zu, mean length = %.6f, rates = [%s]\n",
                rates.size(), acceptance_length, string_join(rates_str, ", ").c_str());
    }

    return result.release();
}

void common_speculative_free(common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    delete spec;
}

common_speculative_draft_params & common_speculative_get_draft_params(
        common_speculative * spec,
        llama_seq_id seq_id) {
    GGML_ASSERT(spec);
    GGML_ASSERT(seq_id < (llama_seq_id) spec->dparams.size());

    return spec->dparams[seq_id];
}

void common_speculative_begin(common_speculative * spec, llama_seq_id seq_id, const llama_tokens & prompt, bool prompt_copy) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        common_time_meas tm(impl->t_begin_us, !impl->gen_perf);
        impl->begin_request(seq_id, prompt, prompt_copy);
        impl->n_call_begin++;
    }
}

void common_speculative_set_prompt_end(common_speculative * spec, llama_seq_id seq_id, llama_pos pos_end) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_prompt_end(seq_id, pos_end);
    }
}

bool common_speculative_process_rows(common_speculative * spec, const common_batch & batch, const std::vector<int32_t> & rows) {
    if (spec == nullptr) {
        return true;
    }
    GGML_ASSERT((int32_t) rows.size() == batch.size());

    bool result = true;
    for (auto & impl : spec->impls) {
        impl->rows_map = &rows;
        result = result && impl->process(batch);
        impl->rows_map = nullptr;
    }

    return result;
}

bool common_speculative_draft_deferred(common_speculative * spec, const std::vector<common_speculative_deferred_seq> & seqs,
        const std::vector<int32_t> & tree, int32_t n_draft) {
    if (spec == nullptr || spec->impls.size() != 1) {
        return false;
    }

    return spec->impls[0]->draft_deferred(seqs, tree, n_draft);
}

bool common_speculative_process(common_speculative * spec, const common_batch & batch) {
    bool result = true;

    if (spec == nullptr) {
        return result;
    }

    for (auto & impl : spec->impls) {
        result = result && impl->process(batch);
    }

    return result;
}

bool common_speculative_match_prompt(common_speculative * spec, llama_seq_id seq_id,
        const llama_tokens & history, llama_token anchor, int32_t cap, float temp) {
    auto & first = *spec->impls.front(); // copy has highest priority when configured
    GGML_ASSERT(first.type == COMMON_SPECULATIVE_TYPE_NGRAM_COPY);
    auto & copy = static_cast<common_speculative_impl_ngram_copy &>(first);
    common_time_meas tm(copy.t_draft_us, !copy.gen_perf);
    const bool matched = copy.lookups[seq_id].match(history, anchor, cap, temp);
    if (!matched) {
        ++copy.n_call_draft; // successful probes are counted by normal producer dispatch
    }
    return matched;
}

void common_speculative_draft(common_speculative * spec, int32_t n_max_model) {
    if (spec == nullptr) {
        return;
    }

    auto & dparams = spec->dparams;

    bool visit_copy = false;
    {
        int n_drafting = 0;

        for (auto & dp : dparams) {
            GGML_ASSERT(!dp.drafting || dp.result->empty());

            if (dp.drafting) {
                n_drafting++;
                visit_copy |= dp.prompt_copy;
            }
        }

        if (n_drafting == 0) {
            return;
        }
    }

    for (auto & impl : spec->impls) {
        if (impl->type == COMMON_SPECULATIVE_TYPE_NGRAM_COPY && !visit_copy) {
            continue;
        }

        const bool cap_model = n_max_model >= 0 && is_model_drafter(impl->type);
        const int32_t n_draft_max = cap_model ? std::min(impl->n_max, n_max_model) : impl->n_max;
        if (cap_model && n_draft_max <= 0) {
            continue;
        }

        {
            common_time_meas tm(impl->t_draft_us, !impl->gen_perf);
            impl->draft(dparams, n_draft_max);
            impl->n_call_draft++;
        }

        int n_drafting = 0;

        for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
            auto & dp = dparams[seq_id];

            if (!dp.drafting) {
                continue;
            }

            auto & result = *dp.result;

            // a new draft has been sampled
            if (dp.drafting && !result.empty()) {
                dp.drafting = false;

                int32_t n_max = dp.n_max;
                if (cap_model) {
                    n_max = n_max > 0 ? std::min(n_max, n_draft_max) : n_draft_max;
                }
                if (n_max > 0 && impl->type != COMMON_SPECULATIVE_TYPE_NGRAM_COPY) {
                    if (!result.empty() && (int) result.size() > n_max) {
                        SPC_DBG("truncating draft to %d tokens\n", n_max);
                        result.resize(n_max);

                        // trim the candidates only if the drafter produced them (n-gram drafters do not)
                        if (dp.result_q && !dp.result_q->empty()) {
                            dp.result_q->resize(n_max);
                        }
                        // a tree comes by depth, so its first n_max nodes are a tree too
                        if (dp.result_parents && !dp.result_parents->empty()) {
                            dp.result_parents->resize(dp.n_max);
                        }
                        if (dp.result_est && !dp.result_est->empty()) {
                            dp.result_est->resize(dp.n_max);
                        }
                    }
                }

                if (!result.empty()) {
                    SPC_DBG("called impl %s, hist size = %zu, call_count = %zu, gen = %zu\n",
                            common_speculative_type_to_str(impl.get()->type).c_str(), dp.prompt->size(),
                            impl.get()->n_call_draft, result.size());

                    // remember which implementation was used
                    spec->impl_last[seq_id] = impl.get();

                    impl->n_gen_drafts++;
                    impl->n_gen_tokens += result.size();
                }
            }

            if (dp.drafting) {
                n_drafting++;
            }
        }

        if (n_drafting == 0) {
            break;
        }
    }

    // these sequences failed to generate a draft
    for (llama_seq_id seq_id = 0; seq_id < (llama_seq_id) dparams.size(); ++seq_id) {
        auto & dp = dparams[seq_id];
        dp.rate_policy = nullptr;

        if (dp.drafting) {
            dp.drafting = false;
            spec->impl_last[seq_id] = nullptr;
        }
    }
}

bool common_speculative_drafted_by_model(const common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return false;
    }
    const auto * impl = spec->impl_last.at(seq_id);
    return impl != nullptr && is_model_drafter(impl->type);
}

common_speculative_type common_speculative_last_type(const common_speculative * spec, llama_seq_id seq_id) {
    if (spec == nullptr) {
        return COMMON_SPECULATIVE_TYPE_NONE;
    }
    const auto * impl = spec->impl_last.at(seq_id);
    return impl ? impl->type : COMMON_SPECULATIVE_TYPE_NONE;
}

void common_speculative_accept(common_speculative * spec, llama_seq_id seq_id, uint16_t n_accepted) {
    common_speculative_impl * impl = spec->impl_last[seq_id];

    if (impl == nullptr) {
        GGML_ASSERT(n_accepted == 0);
        return;
    }

    {
        common_time_meas tm(impl->t_accept_us, !impl->gen_perf);

        if (impl->n_acc_tokens_per_pos.size() < n_accepted) {
            impl->n_acc_tokens_per_pos.resize(n_accepted, 0);
        }

        for (size_t i = 0; i < n_accepted; ++i) {
            impl->n_acc_tokens_per_pos[i]++;
        }

        if (n_accepted > 0) {
            impl->n_acc_drafts++;
            impl->n_acc_tokens += n_accepted;
        }

        impl->accept(seq_id, n_accepted, false);
        impl->n_call_accept++;
    }

    // accept with the rest of the implementations, using is_other == true
    for (auto & impl_other : spec->impls) {
        if (impl_other.get() != impl) {
            impl_other->accept(seq_id, n_accepted, true);
        }
    }
}

// TODO: support the case of more than one speculative implementations having a state
bool common_speculative_get_state(common_speculative * spec, llama_seq_id seq_id, std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return false;
    }

    for (auto & impl : spec->impls) {
        if (impl->get_state(seq_id, data)) {
            return true;
        }
    }

    return false;
}

void common_speculative_set_state(common_speculative * spec, llama_seq_id seq_id, const std::vector<uint8_t> & data) {
    if (spec == nullptr) {
        return;
    }

    for (auto & impl : spec->impls) {
        impl->set_state(seq_id, data);
    }
}

void common_speculative_print_stats(const common_speculative * spec) {
    if (spec == nullptr) {
        return;
    }

    for (const auto & impl : spec->impls) {
        std::string str_perf;
        if (impl->gen_perf) {
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(3) << impl->t_begin_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_draft_us / 1000.0 << ", ";
            oss << std::fixed << std::setprecision(3) << impl->t_accept_us / 1000.0;
            str_perf = ", dur(b,g,a) = " + oss.str() + " ms";
        } else {
            str_perf = "";
        }

        std::string str_stats;
        if (impl->n_call_accept > 0) {
            const double mean =
                1.0 + (double) impl->n_acc_tokens / (double) impl->n_call_accept;
            std::ostringstream tmp;
            tmp << std::fixed << std::setprecision(3);
            for (size_t i = 0; i < impl->n_acc_tokens_per_pos.size(); ++i) {
                if (i > 0) {
                    tmp << ", ";
                }
                tmp << (double) impl->n_acc_tokens_per_pos[i] / (double) impl->n_call_accept;
            }
            std::ostringstream oss;
            oss << std::fixed << std::setprecision(2) << mean;
            str_stats = ", #mean acc len = " + oss.str() + ", #acc rate/pos = (" + tmp.str() + ")";
        }

        SPC_TRC("statistics %16s: #calls(b,g,a) = %4zu %6zu %6zu, #gen drafts = %6zu, #acc drafts = %5zu, #gen tokens = %6zu, #acc tokens = %5zu%s%s\n",
                common_speculative_type_to_str(impl->type).c_str(),
                impl->n_call_begin, impl->n_call_draft, impl->n_call_accept,
                impl->n_gen_drafts,
                impl->n_acc_drafts,
                impl->n_gen_tokens,
                impl->n_acc_tokens,
                str_stats.c_str(),
                str_perf.c_str());
    }
}
