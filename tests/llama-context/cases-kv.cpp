// KV cache state cases
//
#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"
#include "speculative.h"

#include "../../src/llama-ext.h" // llama_model_set_attn_rot, llama_arch_from_string
#include "../../src/llama-context.h"
#include "../../src/llama-kv-cache.h"
#include "../../src/llama-kv-cache-iswa.h"
#include "../../src/llama-memory-hybrid-iswa.h"
#include "../../src/llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

static bool restore_kv_state(llama_context * src, llama_context * dst, uint32_t flags, bool whole) {
    std::vector<uint8_t> state;
    if (!whole || (flags & LLAMA_STATE_SEQ_FLAGS_CHECKPOINT)) {
        const llama_seq_id seq = whole ? -1 : 0;
        return get_seq_state(src, seq, flags, state) && set_seq_state(dst, seq, flags, state);
    }
    state.resize(llama_state_get_size(src));
    return !state.empty() && llama_state_get_data(src, state.data(), state.size()) == state.size() &&
        llama_state_set_data(dst, state.data(), state.size()) == state.size();
}

struct case_swa_bounded : ctx_test {
    std::string skip_reason(model_run & mr) const override {
        if (mr.model->arch != LLM_ARCH_GEMMA2) {
            return "requires the Gemma 2 sliding-window KV fixture";
        }
        if (ggml_is_quantized(mr.params.cache_type_k) || ggml_is_quantized(mr.params.cache_type_v)) {
            return "requires scalar KV";
        }
        return {};
    }

    static constexpr llama_seq_id src = 0, dst = 1;
    static constexpr llama_pos length = 16, end = length - 2;

    static llama_context_ptr make_context(model_run & mr) {
        ctx_opts opts;
        opts.n_seq_max  = 2;
        opts.kv_unified = 0;
        opts.n_ctx      = 512;
        opts.n_batch    = opts.n_ubatch = length;
        return mr.ctx(opts);
    }

};

struct case_bounded_pending : case_swa_bounded {
    explicit case_bounded_pending(bool copy) : copy(copy) {}
    bool copy;

    const char * name() const override { return copy ? "wa-copy" : "wa-shift"; }
    const char * description() const override {
        return copy ? "bounded reads refuse an unapplied cross-stream copy"
                    : "bounded reads refuse an unapplied K-shift";
    }

    static bool refused(llama_context * ctx, llama_seq_id seq, std::vector<uint8_t> & buf) {
        const size_t size = llama_state_seq_get_size_at(ctx, seq, tail_flags, end);
        const size_t used = llama_state_seq_get_data_at(ctx, buf.data(), buf.size(), seq, tail_flags, end);
        TLOG_INF("pending seq %d: host size %zu, host write %zu\n", seq, size, used);
        return size == 0 && used == 0;
    }

    case_result run(model_run & mr) const override {
        auto ctx = make_context(mr);
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        CTX_REQUIRE(ctx && decode_gen(ctx.get(), n_vocab, src, 0, length) &&
                    decode_gen(ctx.get(), n_vocab, dst, 0, length), "two-stream prefill failed");
        std::vector<uint8_t> before;
        CTX_REQUIRE(get_seq_state_at(ctx.get(), dst, tail_flags, end, before),
                "destination boundary was not readable before the update");
        auto mem = llama_get_memory(ctx.get());
        std::vector<uint8_t> buf(before.size());
        if (copy) {
            llama_memory_seq_cp(mem, src, dst, -1, -1);
        } else {
            CTX_REQUIRE(llama_memory_can_shift(mem), "fixture does not support K-shift");
            constexpr llama_pos shift = 1;
            llama_memory_seq_add(mem, src, 0, -1, shift);
            CTX_REQUIRE(llama_memory_seq_pos_max(mem, src) == length - 1 + shift &&
                        refused(ctx.get(), src, buf), "shifted sequence metadata or refusal is incorrect");
        }
        // The untouched destination in the shift case has no removal history to mask a missing pending-update check.
        const bool pending_refused = refused(ctx.get(), dst, buf);
        const bool read_old_rows = buf == before;
        const llama_pos next = llama_memory_seq_pos_max(mem, src) + 1;
        CTX_REQUIRE(decode_one(ctx.get(), gen_token(n_vocab, src, next), next, src), "update decode failed");
        CTX_REQUIRE(get_seq_state_at(ctx.get(), dst, tail_flags, end, buf),
                "destination read did not recover after the update");
        CTX_REQUIRE(copy ? buf != before : buf == before, "update did not preserve or replace the destination rows as expected");
        CTX_REQUIRE(pending_refused, read_old_rows ? "pending read returned the old destination rows"
                                                  : "pending update allowed a bounded destination read");
        return case_result::pass();
    }
};

struct case_state_write_at_noncausal : ctx_test {
    const char * name() const override { return "wa-nc"; }

    const char * description() const override {
        return "normal serving and tagged bidirectional restores preserve the endpoint; a plain slot restore needs replay";
    }

    std::string skip_reason(model_run & mr) const override {
        constexpr int min_layers = 2;
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_LLAMA && llama_model_n_layer(mr.model) >= min_layers
                ? "" : "requires a multi-layer Llama decoder";
    }

    case_result run(model_run & mr) const override {
        constexpr llama_pos n_prefix = 2;
        constexpr llama_pos n_prompt = 4;
        constexpr uint32_t flags = LLAMA_STATE_SEQ_FLAGS_NONE;
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;
        opts.n_ctx      = opts.n_seq_max*n_prompt;
        opts.n_batch    = n_prompt;
        opts.n_ubatch   = n_prompt;
        auto full       = mr.ctx(opts);
        auto prefix     = mr.ctx(opts);
        CTX_REQUIRE(full && prefix, "could not create both contexts");
        llama_set_causal_attn(full.get(), false);
        llama_set_causal_attn(prefix.get(), false);
        CTX_REQUIRE(decode_gen(full.get(), n_vocab, 0, 0, n_prompt) && decode_gen(prefix.get(), n_vocab, 0, 0, n_prefix),
                "bidirectional decode failed");

        std::vector<uint8_t> state, endpoint, tagged;
        CTX_REQUIRE(get_seq_state(full.get(), 0, flags, state) && get_seq_state_at(full.get(), 0, flags, n_prompt, endpoint) &&
                    blobs_equal(state, endpoint), "the bidirectional endpoint differs from the unbounded state");
        CTX_REQUIRE(get_seq_state_at(full.get(), 0, LLAMA_STATE_SEQ_FLAGS_CHECKPOINT, n_prompt, tagged),
                "could not checkpoint the bidirectional endpoint");
        CTX_REQUIRE(get_seq_state_at(full.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, n_prefix, state),
                "a partial read that writes no KV was refused");
        state.resize(endpoint.size());

        const auto refused_at = [&](llama_context * ctx, llama_seq_id seq, llama_pos end) {
            const size_t size = llama_state_seq_get_size_at(ctx, seq, flags, end);
            const size_t used = llama_state_seq_get_data_at(ctx, state.data(), state.size(), seq, flags, end);
            return size == 0 && used == 0;
        };
        const bool refused = refused_at(full.get(), 0, n_prefix);
        llama_set_causal_attn(full.get(), true);
        const bool refused_after_switch = refused_at(full.get(), 0, n_prefix);
        llama_set_causal_attn(prefix.get(), true);

        // Cropping the suffix leaves the right positions, but replay from those rows differs from a genuine prefix.
        const llama_token next = gen_token(n_vocab, 0, n_prefix);
        std::vector<float> cropped_logits, prefix_logits;
        CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(full.get()), 0, n_prefix, -1) &&
                    decode_one(full.get(), next, n_prefix) && decode_one(prefix.get(), next, n_prefix) &&
                    get_current_logits(full.get(), cropped_logits) && get_current_logits(prefix.get(), prefix_logits),
                "could not replay from the cropped and independently decoded prefixes");
        CTX_REQUIRE(cropped_logits != prefix_logits, "the suffix did not affect replay from the retained KV");
        CTX_REQUIRE(refused, "accepted a bidirectional prefix whose KV differs from an independent decode");
        CTX_REQUIRE(refused_after_switch, "switching back to causal attention made a bidirectional prefix readable");

        CTX_REQUIRE(decode_gen(full.get(), n_vocab, 1, 0, n_prompt) && get_seq_state_at(full.get(), 1, flags, n_prefix, state),
                "a bidirectional decode disabled bounded reads on an independent causal sequence");
        llama_memory_clear(llama_get_memory(full.get()), true);
        CTX_REQUIRE(decode_gen(full.get(), n_vocab, 0, 0, n_prompt) && get_seq_state_at(full.get(), 0, flags, n_prefix, state),
                "clearing the cache did not restore bounded causal reads");

        auto imported = mr.ctx(opts);
        CTX_REQUIRE(imported && set_seq_state(imported.get(), 0, LLAMA_STATE_SEQ_FLAGS_CHECKPOINT, tagged),
                "could not restore the bidirectional checkpoint");
        state.resize(endpoint.size());
        CTX_REQUIRE(refused_at(imported.get(), 0, n_prefix) && get_seq_state_at(imported.get(), 0, flags, n_prompt, state) &&
                    blobs_equal(endpoint, state), "tagged sequence restore lost the dependency or changed the endpoint");
        llama_memory_seq_cp(llama_get_memory(imported.get()), 0, 1, -1, -1);
        CTX_REQUIRE(refused_at(imported.get(), 1, n_prefix), "copying bidirectional KV made its interior readable");

        CTX_REQUIRE(restore_kv_state(imported.get(), full.get(), LLAMA_STATE_SEQ_FLAGS_CHECKPOINT, true) &&
                    refused_at(full.get(), 1, n_prefix) && get_seq_state_at(full.get(), 0, flags, n_prompt, state) &&
                    blobs_equal(endpoint, state), "tagged whole restore lost the dependency or changed the endpoint");
        CTX_REQUIRE(restore_kv_state(imported.get(), full.get(), flags, true) &&
                    refused_at(full.get(), 1, n_prefix) && refused_at(full.get(), 0, n_prompt),
                "plain whole restore must require replay for both the prefix and the original endpoint");
        CTX_REQUIRE(restore_kv_state(full.get(), imported.get(), LLAMA_STATE_SEQ_FLAGS_CHECKPOINT, false) &&
                    refused_at(imported.get(), 0, n_prompt), "re-checkpointing plain KV made its endpoint readable");
        return case_result::pass();
    }
};

//
// reference run
//

// - decode all but the last token, saving the state to disk
// - decode the last token
// - generate n_predict tokens
// the logits it produces are the reference of every case with needs_baseline()
struct case_baseline : ctx_test {
    const char * name() const override { return "baseline"; }

    const char * description() const override {
        return "reference generation over the whole prompt, saves the state before the last token";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        auto n_past = 0;
        if (!common_prompt_batch_decode(ctx.get(), mr.tokens, (int) mr.tokens.size(), n_past, mr.params.n_batch, mr.params.out_file, true)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }

        generation_result result;
        if (!generate_tokens(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 0, result)) {
            return case_result::fail();
        }
        if (result.empty()) {
            return case_result::fail();
        }

        mr.baseline      = std::move(result);
        mr.have_baseline = true;

        return case_result::pass();
    }
};

//
// sequences
//

// - decode the same prefix into two sequences
// - remove sequence 0
// - verify that sequence 1 remains unchanged
struct case_seq_rm_isolated : ctx_test {
    const char * name() const override { return "seq_rm"; }

    const char * description() const override {
        return "removing one sequence leaves the state of the other sequences untouched";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        const size_t n_tokens = std::min<size_t>(mr.tokens.size(), 128);
        for (llama_seq_id seq_id = 0; seq_id < 2; ++seq_id) {
            if (!decode_seq(ctx.get(), mr.tokens, 0, (llama_pos) n_tokens, seq_id, true)) {
                TLOG_ERR("%s: failed to decode the prompt for sequence %d\n", __func__, seq_id);
                return case_result::fail();
            }
        }

        std::vector<uint8_t> before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, before)) {
            return case_result::fail();
        }

        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        std::vector<uint8_t> after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, after)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(before, after), "removing seq 0 changed the state of seq 1");

        return case_result::pass();
    }
};

// - load the state saved by the baseline case
// - replay its last token
// - generate again and compare against the baseline logits
struct case_state_load : ctx_test {
    const char * name() const override { return "state_load"; }

    const char * description() const override {
        return "a saved session replays to the same logits as the run that saved it";
    }

    bool needs_baseline() const override { return true; }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        int n_past = 0;
        if (!load_state_replay_last(ctx.get(), mr.params.out_file, mr.tokens, n_past)) {
            return case_result::fail();
        }

        if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 0, mr.baseline, NMSE_THRESHOLD)) {
            return case_result::fail();
        }

        return case_result::pass();
    }
};

// - load the state saved by the baseline case and replay its last token
// - copy sequence 0 to sequence 1 over the given io path, clearing the cache in between
// - continue on sequence 1 and compare against the baseline logits
struct case_seq_cp : ctx_test {
    explicit case_seq_cp(bool on_device_) : on_device(on_device_) {}

    const char * name() const override { return on_device ? "cp_d" : "cp_h"; }

    const char * description() const override {
        return on_device ? "copying a sequence over the device io path keeps its state"
                         : "copying a sequence over the host io path keeps its state";
    }

    bool needs_baseline() const override { return true; }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 2;

        auto ctx  = mr.ctx(opts);
        auto smpl = mr.sampler();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t flags = on_device ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE;
        TLOG_INF("io path: %s\n", on_device ? "device" : "host");

        int n_past = 0;
        if (!load_state_replay_last(ctx.get(), mr.params.out_file, mr.tokens, n_past)) {
            return case_result::fail();
        }

        {
            std::vector<uint8_t> seq_store;
            if (!get_seq_state(ctx.get(), 0, flags, seq_store)) {
                return case_result::fail();
            }
            TLOG_TRC("%s: seq 0 copied, %zu bytes\n", __func__, seq_store.size());

            llama_memory_clear(llama_get_memory(ctx.get()), true);
            TLOG_TRC("%s: kv cache cleared\n", __func__);

            if (!set_seq_state(ctx.get(), 1, flags, seq_store)) {
                return case_result::fail();
            }
            TLOG_TRC("%s: seq 1 restored, %zu bytes\n", __func__, seq_store.size());
        }

        if (!generate_tokens_compare(ctx.get(), smpl.get(), n_past, mr.params.n_predict, 1, mr.baseline, NMSE_THRESHOLD)) {
            return case_result::fail();
        }

        return case_result::pass();
    }

private:
    bool on_device;
};

// - decode all but the last prompt token on seq 0
// - copy seq 0 to seq 1 across KV streams and save seq 1 before any decode, which has not applied the copy yet
// - restore that state into a fresh context and decode the last token there
// - compare its generation with seq 1 of a reference context that decoded the same tokens in the same two steps
struct case_state_after_seq_cp : ctx_test {
    const char * name() const override { return "cp_pend"; }

    const char * description() const override {
        return "a sequence saved right after a cross-stream copy, before any decode, holds the copied state";
    }

    // the destination stream holds the fill pattern until the copy runs, so a stale save cannot pass
    bool uses_fill() const override { return true; }

    std::string skip_reason(model_run & mr) const override {
        return llama_model_is_diffusion(mr.model) ? "a diffusion model keeps no memory" : ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max     = 2;
        opts.kv_unified    = 0;
        opts.realloc_check = !has_metal_backend();

        auto src      = mr.ctx(opts);
        auto dst      = mr.ctx(opts);
        auto ref      = mr.ctx(opts);
        auto smpl     = mr.sampler();
        auto smpl_ref = mr.sampler();
        if (!src || !dst || !ref) {
            return case_result::fail();
        }

        const llama_pos n_prefix = (llama_pos) mr.tokens.size() - 1;

        int               n_past_ref = n_prefix + 1;
        generation_result expected;
        CTX_REQUIRE(decode_seq(ref.get(), mr.tokens, 0, n_prefix, 1, true) &&
                    decode_seq(ref.get(), mr.tokens, n_prefix, n_prefix + 1, 1, true) &&
                    generate_tokens(ref.get(), smpl_ref.get(), n_past_ref, mr.params.n_predict, 1, expected),
                "the reference did not generate");

        CTX_REQUIRE(decode_seq(src.get(), mr.tokens, 0, n_prefix, 0, true), "the prompt prefix was not decoded");

        llama_memory_seq_cp(llama_get_memory(src.get()), 0, 1, -1, -1);

        std::vector<uint8_t> state;
        CTX_REQUIRE(get_seq_state(src.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state), "the copied sequence was not saved");
        CTX_REQUIRE(set_seq_state(dst.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state), "the saved copy was not restored");
        CTX_REQUIRE(decode_seq(dst.get(), mr.tokens, n_prefix, n_prefix + 1, 1, true), "the last prompt token was not decoded");

        int n_past = n_prefix + 1;
        CTX_REQUIRE(generate_tokens_compare(dst.get(), smpl.get(), n_past, mr.params.n_predict, 1, expected, NMSE_THRESHOLD),
                "the restored copy does not continue like the reference");

        return case_result::pass();
    }
};

// - decode generated tokens on seq 1 of a reference context and save that sequence
// - decode the prompt prefix on seq 0, copy it to seq 1 across KV streams, and load the saved state into seq 1
//   before any decode, which has not applied the copy yet
// - decode the next prompt token on seq 0, which applies any copy still queued, then save seq 1 again: it matches the load
struct case_state_load_after_seq_cp : ctx_test {
    const char * name() const override { return "load_pend"; }

    const char * description() const override {
        return "a sequence loaded right after a cross-stream copy into it, before any decode, keeps the loaded state";
    }

    bool uses_fill() const override { return true; }

    std::string skip_reason(model_run & mr) const override {
        return llama_model_is_diffusion(mr.model) ? "a diffusion model keeps no memory" : ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max     = 2;
        opts.kv_unified    = 0;
        opts.realloc_check = !has_metal_backend();

        auto ref = mr.ctx(opts);
        auto ctx = mr.ctx(opts);
        if (!ref || !ctx) {
            return case_result::fail();
        }

        const int32_t   n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const llama_pos n_prefix = (llama_pos) mr.tokens.size() - 1;

        std::vector<uint8_t> loaded;
        CTX_REQUIRE(decode_gen(ref.get(), n_vocab, 1, 0, n_prefix), "the generated prefix was not decoded");
        CTX_REQUIRE(get_seq_state(ref.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, loaded), "the generated prefix was not saved");

        CTX_REQUIRE(decode_seq(ctx.get(), mr.tokens, 0, n_prefix, 0, true), "the prompt prefix was not decoded");
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);
        CTX_REQUIRE(set_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, loaded), "the generated prefix was not loaded");
        CTX_REQUIRE(decode_one(ctx.get(), mr.tokens.back(), n_prefix, 0), "seq 0 did not decode the next token");

        std::vector<uint8_t> kept;
        CTX_REQUIRE(get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, kept), "the loaded sequence was not saved again");
        CTX_REQUIRE(blobs_equal(loaded, kept), "the loaded sequence changed at the next decode");

        return case_result::pass();
    }
};

// - decode all but the last prompt token, then drop a middle chunk and shift the tail down, which the next decode applies
// - save the sequence before that decode
// - decode the last token, which applies any shift still pending, remove it again and save once more: both saves match
struct case_state_after_shift : ctx_test {
    const char * name() const override { return "shift_pend"; }

    const char * description() const override {
        return "a sequence saved right after a K-shift, before any decode, holds the shifted keys";
    }

    std::string skip_reason(model_run & mr) const override {
        if (llama_model_is_recurrent(mr.model) || llama_model_is_hybrid(mr.model)) {
            return "a recurrent state cannot drop the decoded token";
        }
        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        constexpr llama_pos SHIFT_PARTS = 4; // keep the first quarter of the prefix, drop the second

        auto ctx = mr.ctx();
        if (!ctx) {
            return case_result::fail();
        }

        llama_memory_t mem = llama_get_memory(ctx.get());
        if (!llama_memory_can_shift(mem)) {
            return case_result::skip("the memory cannot shift");
        }

        const llama_pos n_prefix  = (llama_pos) mr.tokens.size() - 1;
        const llama_pos n_keep    = n_prefix / SHIFT_PARTS;
        const llama_pos n_discard = n_prefix / SHIFT_PARTS;
        const llama_pos pos_last  = n_prefix - n_discard;
        CTX_REQUIRE(decode_seq(ctx.get(), mr.tokens, 0, n_prefix, 0, true), "the prompt prefix was not decoded");
        CTX_REQUIRE(llama_memory_seq_rm(mem, 0, n_keep, n_keep + n_discard), "the middle chunk was not removed");
        llama_memory_seq_add(mem, 0, n_keep + n_discard, -1, -n_discard);

        std::vector<uint8_t> saved;
        CTX_REQUIRE(get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, saved), "the shifted sequence was not saved");

        CTX_REQUIRE(decode_one(ctx.get(), mr.tokens.back(), pos_last, 0), "the last token was not decoded");
        CTX_REQUIRE(llama_memory_seq_rm(mem, 0, pos_last, -1), "the last token was not removed");

        std::vector<uint8_t> applied;
        CTX_REQUIRE(get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, applied), "the sequence was not saved again");
        CTX_REQUIRE(blobs_equal(applied, saved), "the save before the decode differs from the one after it");

        return case_result::pass();
    }
};

// - decode the same prefix on two sequences, interleaving seq 0 cells between the seq 1 cells
// - save the seq 1 state, free the interleaved seq 0 cells, and restore via the given io path
// - the restore destination is non-contiguous: scatter reads are batched per contiguous run
// - save again on the host and compare the two blobs byte for byte
struct case_seq_cp_scatter : ctx_test {
    explicit case_seq_cp_scatter(bool on_device_) : on_device(on_device_) {}

    const char * name() const override { return on_device ? "cp_d_s" : "cp_h_s"; }

    const char * description() const override {
        return "saving and restoring a sequence with a fragmented (scattered) cell range";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t flags = on_device ? LLAMA_STATE_SEQ_FLAGS_ON_DEVICE : LLAMA_STATE_SEQ_FLAGS_NONE;
        TLOG_INF("io path: %s\n", on_device ? "device" : "host");

        // seq 0 cells 0,1,4 interleave the seq 1 cells 2,3,5
        if (!decode_one(ctx.get(), mr.tokens[0], 0, 0) ||
            !decode_one(ctx.get(), mr.tokens[1], 1, 0) ||
            !decode_one(ctx.get(), mr.tokens[0], 0, 1) ||
            !decode_one(ctx.get(), mr.tokens[1], 1, 1) ||
            !decode_one(ctx.get(), mr.tokens[2], 2, 0) ||
            !decode_one(ctx.get(), mr.tokens[2], 2, 1)) {
            TLOG_ERR("%s: failed to build the interleaved state\n", __func__);
            return case_result::fail();
        }

        // host blob: contains the KV data, used for the byte-for-byte comparison
        std::vector<uint8_t> state_before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            return case_result::fail();
        }

        // save via the io path under test
        std::vector<uint8_t> state_save;
        if (!get_seq_state(ctx.get(), 1, flags, state_save)) {
            return case_result::fail();
        }
        TLOG_TRC("%s: seq 1 saved via %s, %zu bytes\n", __func__, on_device ? "device" : "host", state_save.size());

        // free seq 0's cells so the ring is fragmented: the restore destination (seq 1's interleaved cells) stays non-contiguous
        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        // restore via the io path under test
        if (!set_seq_state(ctx.get(), 1, flags, state_save)) {
            return case_result::fail();
        }
        TLOG_TRC("%s: seq 1 restored via %s, %zu bytes\n", __func__, on_device ? "device" : "host", state_save.size());

        std::vector<uint8_t> state_after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_after)) {
            return case_result::fail();
        }

        // the blob is serialized in sequence cell order, so identical bytes iff the restore wrote the same KV
        CTX_REQUIRE(blobs_equal(state_before, state_after), "the restored KV state is not byte-identical to the saved state");

        return case_result::pass();
    }

private:
    bool on_device;
};

//
// sessions
//

// - save a sequence, erase it, restore it, save it again
// - the two blobs must be identical
// compares blobs rather than generated text: a partially restored cell still decodes to plausible tokens
struct case_state_roundtrip : ctx_test {
    const char * name() const override { return "rt"; }

    const char * description() const override {
        return "save, erase, restore, save again - the two blobs must be identical";
    }

    case_result run(model_run & mr) const override {
        auto ctx = mr.ctx();
        if (!ctx) {
            return case_result::fail();
        }

        common_batch batch = common_batch_get_one(ctx.get(), mr.tokens);
        if (llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get())) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }

        std::vector<uint8_t> blob_a;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_a)) {
            return case_result::fail();
        }

        if (!seq_rm(ctx.get(), 0)) {
            return case_result::fail();
        }

        if (!set_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_a)) {
            TLOG_ERR("%s: failed to restore seq 0\n", __func__);
            return case_result::fail();
        }

        std::vector<uint8_t> blob_b;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, blob_b)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(blob_a, blob_b), "the state changed across a save / erase / restore cycle");

        return case_result::pass();
    }
};

// the partial state holds what seq_rm cannot roll back: recurrent states and SWA windows
struct case_state_partial_size : ctx_test {
    const char * name() const override { return "ps"; }

    const char * description() const override {
        return "the partial state is not larger than the full state";
    }

    case_result run(model_run & mr) const override {
        auto ctx = mr.ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const llama_pos n_tokens = mr.tokens.size();
        const llama_pos n_half   = n_tokens / 2;

        if (!decode_seq(ctx.get(), mr.tokens, 0, n_half, 0, true)) {
            return case_result::fail();
        }

        const size_t partial_a = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const size_t full_a    = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        if (!decode_seq(ctx.get(), mr.tokens, n_half, n_tokens, 0, true)) {
            return case_result::fail();
        }

        const size_t partial_b = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        const size_t full_b    = llama_state_seq_get_size_ext(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE);

        TLOG_INF("%s: partial %zu -> %zu, full %zu -> %zu\n", __func__, partial_a, partial_b, full_a, full_b);

        CTX_REQUIRE(partial_a <= full_a && partial_b <= full_b, "the partial state is larger than the full state");

        return case_result::pass();
    }
};

struct case_partial_state : ctx_test {
    std::string skip_reason(model_run & mr) const override {
        return mr.model->hparams.swa_type == LLAMA_SWA_TYPE_NONE && !mr.is_recurrent()
            ? "neither an SWA nor a recurrent cache" : "";
    }
};

struct case_tail_restore : case_partial_state {
    static constexpr llama_pos n_prompt = 24;
    static constexpr llama_pos n_tail   = 4;
    static constexpr llama_pos pos_end  = n_prompt - n_tail;

    const char * name() const override { return "tail_restore"; }
    const char * description() const override { return "a tagged bounded prompt checkpoint restores the exact target and optional draft bytes"; }

    static bool process_prompt(llama_context * tgt, common_speculative * spec) {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(tgt)));
        common_batch batch(tgt);
        for (llama_pos pos = 0; pos < n_prompt; ++pos) {
            batch.add(gen_token(n_vocab, 0, pos), pos, 0, pos == n_prompt - 1);
        }
        return llama_process(tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 && common_speculative_process(spec, batch);
    }

    static case_result check_arm(llama_context * ctx, const char * arm, bool required) {
        auto mem = llama_get_memory(ctx);
        CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == n_prompt - 1, string_format("%s prompt did not reach its endpoint", arm));
        std::vector<uint8_t> saved, restored;
        if (!get_seq_state_at(ctx, 0, tail_flags, pos_end, saved)) {
            CTX_REQUIRE(!required && saved.empty() && !llama_state_seq_get_size_at(ctx, 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, pos_end),
                    string_format("%s failed to write the tagged tail", arm));
            return case_result::skip(string_format("%s refused the bounded read at %d", arm, pos_end));
        }

        // Restore into the live sequence: partial checkpoints leave the full-attention suffix to be trimmed.
        CTX_REQUIRE(set_seq_state(ctx, 0, tail_flags, saved), string_format("%s tagged restore failed", arm));
        CTX_REQUIRE(llama_memory_seq_rm(mem, 0, pos_end, -1) && llama_memory_seq_pos_max(mem, 0) == pos_end - 1,
                string_format("%s trim did not restore the cut", arm));
        CTX_REQUIRE(get_seq_state(ctx, 0, tail_flags, restored) && blobs_equal(saved, restored),
                string_format("%s readback differs from the tagged tail", arm));
        CTX_REQUIRE(get_seq_state_at(ctx, 0, tail_flags, pos_end, restored) && blobs_equal(saved, restored),
                string_format("%s restored tail cannot be checkpointed again", arm));
        TLOG_INF("tail_restore: %s at %d: %zu bytes match\n", arm, pos_end, saved.size());
        return case_result::pass();
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx = opts.n_batch = opts.n_ubatch = n_prompt;
        opts.n_seq_max = 1;
        opts.n_rs_seq = n_tail;
        auto tgt = mr.ctx(opts);
        CTX_REQUIRE(tgt, "target context init failed");

        common_speculative_init_result_ptr draft;
        common_speculative_ptr spec;
        if (mr.params.speculative.has_dft()) {
            auto params = common_base_params_to_speculative(mr.params);
            params.n_parallel = opts.n_seq_max;
            params.n_batch = params.n_ubatch = n_prompt;
            draft = common_speculative_init_from_params(params, mr.model, tgt.get());
            CTX_REQUIRE(draft->context(), "draft context init failed");
            params.speculative.draft.ctx_tgt = tgt.get();
            params.speculative.draft.ctx_dft = draft->context();
            spec.reset(common_speculative_init(params.speculative, opts.n_seq_max));
            CTX_REQUIRE(spec, "speculative init failed");
            common_speculative_set_prompt_end(spec.get(), 0, n_prompt);
        }

        CTX_REQUIRE(process_prompt(tgt.get(), spec.get()), "prompt processing failed");
        const auto result = check_arm(tgt.get(), "target", draft != nullptr);
        return result.status == test_status::PASS && draft ? check_arm(draft->context(), "draft", true) : result;
    }
};

struct case_spec_restore : case_partial_state {
    explicit case_spec_restore(llama_state_seq_flags flags) : flags(flags) {}

    static constexpr llama_pos n_draft = 8;
    static constexpr llama_pos n_accept = 2;
    const llama_state_seq_flags flags;

    const char * name() const override { return flags == tail_flags ? "spec_restore_ckpt" : "spec_restore"; }

    const char * description() const override {
        return "a partial speculative checkpoint replays accepted tokens like a context that never drafted";
    }

    static bool prefill(llama_context * ctx, int32_t n_vocab, llama_pos end, llama_pos token_offset = 0) {
        const llama_pos chunk = llama_n_batch(ctx);
        for (llama_pos pos = 0; pos < end; pos += chunk) {
            common_batch batch(ctx);
            for (llama_pos p = pos; p < std::min(end, pos + chunk); ++p) {
                batch.add(gen_token(n_vocab, 0, p + token_offset), p, 0, false);
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return false;
            }
        }
        return true;
    }

    static bool decode_draft(llama_context * ctx, int32_t n_vocab, llama_pos end, llama_pos pos, llama_pos count) {
        common_batch batch(ctx);
        for (llama_pos i = 0; i < count; ++i) {
            batch.add(gen_token(n_vocab, 0, end + i), pos + i, 0, true);
        }
        return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
    }

    enum restore_mode { correct, rm_only, wrong_prompt };

    case_result probe(model_run & mr, const ctx_opts & opts, int32_t n_vocab, llama_pos end,
                      const float * ref, const common_prompt_checkpoint & wrong, restore_mode mode, bool & match) const {
        auto ctx = mr.ctx(opts);
        CTX_REQUIRE(ctx && prefill(ctx.get(), n_vocab, end), "speculative prefill failed");
        const auto mem = llama_get_memory(ctx.get());
        common_prompt_checkpoint ckpt;
        ckpt.update_pos(end, llama_memory_seq_pos_min(mem, 0), llama_memory_seq_pos_max(mem, 0));
        CTX_REQUIRE(ckpt.pos_max + 1 == end && llama_n_rs_seq(ctx.get()) < n_draft, "invalid checkpoint or rollback bound");
        ckpt.update_tgt(ctx.get(), 0, flags);
        CTX_REQUIRE(!ckpt.data_tgt.empty() && decode_draft(ctx.get(), n_vocab, end, end, n_draft), "save or verify failed");

        if (mode != rm_only) {
            CTX_REQUIRE((mode == correct ? ckpt : wrong).load_tgt(ctx.get(), 0, flags), "checkpoint restore failed");
        }
        const bool removed = llama_memory_seq_rm(mem, 0, ckpt.pos_max + 1, -1);
        const llama_pos pos = llama_memory_seq_pos_max(mem, 0) + 1;
        CTX_REQUIRE(removed ? pos == end : (mode == rm_only && pos == end + n_draft), "unexpected tail after seq_rm");
        // If seq_rm refused, replaying at end is illegal. Measure the same token IDs at the surviving tail instead.
        CTX_REQUIRE(decode_draft(ctx.get(), n_vocab, end, pos, n_accept), "accepted batch failed");
        const float * got = llama_get_logits(ctx.get());
        CTX_REQUIRE(got, "missing replay logits");
        const size_t count = (size_t) n_vocab * n_accept;
        const auto diff = compare_logits(ref, got, count);
        match = diff.nmse() <= NMSE_THRESHOLD;
        const char * label = mode == correct ? "restore" : mode == rm_only ? "rm_only" : "wrong_prompt";
        TLOG_INF("%s [%s]: %s %s bitwise=%s max_abs=%.9g nmse=%.9g rm=%s pos=%d n_rs_seq=%u\n",
                 name(), flags == tail_flags ? "PARTIAL_ONLY|CHECKPOINT" : "PARTIAL_ONLY", label, match ? "PASS" : "FAIL",
                 memcmp(ref, got, count*sizeof(float)) == 0 ? "yes" : "no", (double) diff.diff_max, diff.nmse(),
                 removed ? "ok" : "refused", pos, llama_n_rs_seq(ctx.get()));
        CTX_REQUIRE(diff.n_nan == 0, "non-finite reference or replay logits");
        return case_result::pass();
    }

    case_result run(model_run & mr) const override {
        // The public n_swa accessor hides the raw window on DeepSeek 4.
        const llama_pos end = (llama_pos) mr.model->hparams.n_swa + n_draft;
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        ctx_opts opts;
        opts.n_ctx = end + n_draft + n_accept;
        opts.n_seq_max = 1;
        opts.n_rs_seq = n_accept;
        constexpr llama_pos max_batch = 128;
        opts.n_batch = opts.n_ubatch = std::min(end, max_batch);

        auto ref = mr.ctx(opts);
        CTX_REQUIRE(ref && prefill(ref.get(), n_vocab, end, 1), "wrong-prompt prefill failed");
        common_prompt_checkpoint wrong;
        wrong.update_tgt(ref.get(), 0, flags);
        CTX_REQUIRE(!wrong.data_tgt.empty(), "empty wrong-prompt checkpoint");
        llama_memory_clear(llama_get_memory(ref.get()), true);
        CTX_REQUIRE(prefill(ref.get(), n_vocab, end) && decode_draft(ref.get(), n_vocab, end, end, n_accept),
                    "reference prefill or accepted batch failed");
        const float * logits = llama_get_logits(ref.get());
        CTX_REQUIRE(logits, "missing reference logits");

        bool matches[3] = {};
        for (const auto mode : { correct, rm_only, wrong_prompt }) {
            const auto result = probe(mr, opts, n_vocab, end, logits, wrong, mode, matches[mode]);
            if (result.status != test_status::PASS) {
                return result;
            }
        }
        CTX_REQUIRE(matches[correct], "restored logits differ from reference");
        if (mr.model->arch == LLM_ARCH_INKLING2 || mr.model->arch == LLM_ARCH_INKLING2_LOOP) {
            CTX_REQUIRE(!matches[rm_only] && !matches[wrong_prompt], "an Inkling red control matched the reference");
        }
        return case_result::pass();
    }
};

// a failed restore must leave the sequence empty and must not change the logits of other sequences
struct case_state_restore_failure : ctx_test {
    const char * name() const override { return "rf"; }

    const char * description() const override {
        return "restoring a corrupted state fails and leaves the other sequences untouched";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 4;
        opts.kv_unified = 1;

        // without flash attention, corrupted data left behind by the restore shows up as NaN logits on the other sequences
        opts.fa = LLAMA_FLASH_ATTN_TYPE_DISABLED;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        llama_memory_t mem = llama_get_memory(ctx.get());
        if (mem == nullptr) {
            TLOG_INF("no memory to test\n");
            return case_result::pass();
        }

        const auto decode = [&](const llama_tokens & inp, llama_seq_id seq_id, std::vector<float> * logits_out) {
            if (!decode_tokens(ctx.get(), inp, seq_id)) {
                TLOG_ERR("%s: failed to decode on sequence %d\n", __func__, seq_id);
                return false;
            }

            if (logits_out && !get_current_logits(ctx.get(), *logits_out)) {
                TLOG_ERR("%s: failed to get logits\n", __func__);
                return false;
            }

            return true;
        };

        const llama_tokens tokens_save  (mr.tokens.begin(), mr.tokens.begin() + std::min<size_t>(24, mr.tokens.size()));
        const llama_tokens tokens_verify(mr.tokens.end() - std::min<size_t>(8, mr.tokens.size()), mr.tokens.end());

        // the cases share a working directory, so the state file is named after the model
        const std::string path = "state-restore-failure." + mr.name + ".tmp.bin";

        llama_memory_clear(mem, true);

        std::vector<float> baseline;
        if (!decode(tokens_verify, 1, &baseline)) {
            return case_result::fail();
        }

        const std::vector<std::pair<const char *, std::function<bool()>>> sub_cases = {
            { "buffer", [&]() {
                std::vector<uint8_t> state(llama_state_seq_get_size(ctx.get(), 0));
                GGML_ASSERT(llama_state_seq_get_data(ctx.get(), state.data(), state.size(), 0) == state.size());
                llama_memory_seq_rm(mem, 0, -1, -1);

                if (!corrupt_state(state)) {
                    return false;
                }

                return llama_state_seq_set_data(ctx.get(), state.data(), state.size(), 0) == 0;
            }},
            { "file", [&]() {
                GGML_ASSERT(llama_state_seq_save_file(ctx.get(), path.c_str(), 0, tokens_save.data(), tokens_save.size()) > 0);
                llama_memory_seq_rm(mem, 0, -1, -1);

                std::vector<uint8_t> data;
                {
                    std::ifstream f(path, std::ios::binary);
                    data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
                }

                if (!corrupt_state(data)) {
                    std::remove(path.c_str());
                    return false;
                }

                {
                    std::ofstream f(path, std::ios::binary);
                    f.write((const char *) data.data(), data.size());
                }

                llama_tokens tokens_out(tokens_save.size());
                size_t n_token_count = 0;
                const size_t nread = llama_state_seq_load_file(ctx.get(), path.c_str(), 0, tokens_out.data(), tokens_out.size(), &n_token_count);
                std::remove(path.c_str());

                return nread == 0;
            }},
        };

        for (const auto & [name, restore_failed] : sub_cases) {
            llama_memory_clear(mem, true);

            if (!decode(tokens_save, 0, nullptr)) {
                return case_result::fail();
            }

            CTX_REQUIRE(restore_failed(), std::string(name) + ": restoring a corrupted state did not fail");

            CTX_REQUIRE(llama_memory_seq_pos_max(mem, 0) == -1,
                    std::string(name) + ": the sequence is not empty after a failed restore");

            std::vector<float> logits;
            if (!decode(tokens_verify, 1, &logits)) {
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(baseline.data(), logits.data(), logits.size());

            CTX_REQUIRE(diff.n_nan == 0 && diff.diff_max <= 1e-6f,
                    std::string(name) + ": the logits changed after a failed restore (max diff = " +
                        std::to_string(diff.diff_max) + ", nan = " + std::to_string(diff.n_nan) + ")");

            TLOG_TRC("%s: %s: logits match (max diff = %g)\n", __func__, name, (double) diff.diff_max);
        }

        return case_result::pass();
    }
};

// a composite memory restores its parts one after the other, and a failure in a later part must not
// leave the earlier ones restored: the sequence ends up either untouched or empty in every part
// - decode A on seq 0 and save its full and partial states
// - decode B, a prefix of A, on seq 0 instead
// - restore each state of A cut off so that it fails partway: where its partial parts begin, on its first read, and on its last read
struct case_state_restore_failure_part : ctx_test {
    const char * name() const override { return "rf_part"; }

    const char * description() const override {
        return "a restore that fails in a later part of the memory leaves the sequence untouched or empty";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 2;
        opts.kv_unified = 1;

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        llama_memory_t mem = llama_get_memory(ctx.get());
        if (mem == nullptr) {
            TLOG_INF("no memory to test\n");
            return case_result::pass();
        }

        const llama_pos n_a = std::min<llama_pos>(mr.tokens.size(), 24);
        const llama_pos n_b = n_a / 2;
        if (n_b == 0) {
            TLOG_INF("the prompt is too short\n");
            return case_result::pass();
        }

        llama_memory_clear(mem, true);

        if (!decode_seq(ctx.get(), mr.tokens, 0, n_a, 0, true)) {
            return case_result::fail();
        }

        std::vector<uint8_t> full_a;
        std::vector<uint8_t> partial_a;
        if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, full_a) ||
            !get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, partial_a)) {
            return case_result::fail();
        }

        // the magic and the sequence id
        const size_t n_header = sizeof(uint32_t) + sizeof(llama_seq_id);

        struct sub_case {
            const char * name;
            uint32_t flags;
            const std::vector<uint8_t> * state;
            size_t n_keep;
        };

        std::vector<sub_case> sub_cases;

        // a composite writes the parts only the full state holds (non-SWA attention) before the parts the
        // partial state holds as well (SWA, recurrent), so the full state cut at this length fails where the
        // latter begin
        if (partial_a.size() > n_header && partial_a.size() < full_a.size()) {
            sub_cases.push_back({ "full", LLAMA_STATE_SEQ_FLAGS_NONE, &full_a, n_header + full_a.size() - partial_a.size() });
        }

        // the parts only the full state holds are skipped, so the first part read fails
        if (partial_a.size() > n_header) {
            sub_cases.push_back({ "partial", LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, &partial_a, n_header });
        }

        // the full state cut after the header fails on the first read, while every part still holds B
        // cut one byte short, it fails on the last read, after every earlier part was restored; neither depends on where the parts begin
        if (full_a.size() > n_header + 1) {
            sub_cases.push_back({ "full, first read", LLAMA_STATE_SEQ_FLAGS_NONE, &full_a, n_header });
            sub_cases.push_back({ "full, last read",  LLAMA_STATE_SEQ_FLAGS_NONE, &full_a, full_a.size() - 1 });
        }

        // seq 1 is never used
        const size_t n_empty = llama_state_seq_get_size(ctx.get(), 1);

        for (const auto & sc : sub_cases) {
            llama_memory_clear(mem, true);

            if (!decode_seq(ctx.get(), mr.tokens, 0, n_b, 0, true)) {
                return case_result::fail();
            }

            std::vector<uint8_t> before;
            if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, before)) {
                return case_result::fail();
            }

            CTX_REQUIRE(llama_state_seq_set_data_ext(ctx.get(), sc.state->data(), sc.n_keep, 0, sc.flags) == 0,
                    std::string(sc.name) + ": restoring a cut-off state did not fail");

            std::vector<uint8_t> after;
            if (!get_seq_state(ctx.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, after)) {
                return case_result::fail();
            }

            CTX_REQUIRE(after == before || after.size() == n_empty,
                    std::string(sc.name) + ": the failed restore left the sequence half restored (" +
                        std::to_string(after.size()) + " bytes, " + std::to_string(before.size()) + " before, " +
                        std::to_string(n_empty) + " empty)");
        }

        return case_result::pass();
    }
};

// a KV state saved with attention rotation enabled must restore only into a context with the
// same setting
// note: rotation is only active for quantized KV caches with a head size that is a multiple of
//       64, for other models the restore into the rotation-disabled context is valid and the
//       test passes vacuously
struct case_state_rotation : ctx_test {
    const char * name() const override { return "rot"; }

    const char * description() const override {
        return "a state saved with attention rotation restores only into a matching context";
    }

    case_result run(model_run & mr) const override {
        const auto make_context = [&](ggml_type type_k, ggml_type type_v, bool disable_rotation) {
            // a setting of the model, not of the process - a sweep that runs several models at a
            //   time must not let this leak into the contexts of another model
            llama_model_set_attn_rot(mr.model, !disable_rotation);

            ctx_opts opts;
            opts.n_ctx    = 32;
            opts.n_batch  = 1;
            opts.n_ubatch = 1;
            opts.type_k   = type_k;
            opts.type_v   = type_v;
            opts.fa       = LLAMA_FLASH_ATTN_TYPE_ENABLED;

            // probing whether this KV type is supported is expected to fail for some models
            opts.quiet = true;

            return mr.ctx(opts);
        };

        std::vector<std::pair<ggml_type, ggml_type>> type_pairs;
        for (const auto & types : { std::pair{GGML_TYPE_Q8_0, GGML_TYPE_Q8_0} }) {
            if (make_context(types.first, types.second, false)) {
                type_pairs.push_back(types);
            }
        }
        if (type_pairs.empty()) {
            return case_result::skip("no supported quantized KV cache type combination");
        }

        bool success = true;
        for (const auto & types : type_pairs) {
            auto src = make_context(types.first, types.second, false);
            if (!src) {
                TLOG_ERR("%s: failed to create the source context\n", __func__);
                success = false;
                break;
            }

            llama_token token = 0;
            if (llama_decode(src.get(), llama_batch_get_one(&token, 1))) {
                TLOG_ERR("%s: failed to decode a token\n", __func__);
                success = false;
                break;
            }

            std::vector<uint8_t> state;
            if (!get_seq_state(src.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
                if (state.empty()) {
                    continue; // no KV state to test
                }
                success = false;
                break;
            }

            auto matching = make_context(types.first, types.second, false);
            if (!matching || !set_seq_state(matching.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
                TLOG_ERR("%s: failed to restore a matching rotation\n", __func__);
                success = false;
                break;
            }

            auto mismatched = make_context(types.first, types.second, true);
            if (!mismatched) {
                TLOG_ERR("%s: failed to create a mismatched rotation context\n", __func__);
                success = false;
                break;
            }
            // a model that does not use attention rotation accepts the mismatched restore
            if (set_seq_state(mismatched.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state)) {
                TLOG_TRC("%s: state restored into rotation-disabled context, model does not use attention rotation\n", __func__);
            }
        }

        llama_model_set_attn_rot(mr.model, true); // the default, the cases that follow rely on it

        if (!success) {
            return case_result::fail();
        }

        return case_result::pass();
    }
};

// restore a sequence into a fragmented cache: the slots freed by the removed sequence are
// scattered between live cells of the other sequences, so the restore cannot claim one
// contiguous block
// the restored state must come back byte for byte, and the sequence must continue to behave
// exactly as the same sequence in a context where it was never removed
// ref: https://github.com/ggml-org/llama.cpp/issues/17527
struct case_state_restore_fragmented : ctx_test {
    const char * name() const override { return "frag"; }

    const char * description() const override {
        return "restore a sequence into a cache fragmented by the removal of another sequence";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the interleaved batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_seq_max  = 3;
        opts.kv_unified = 1;
        opts.n_batch    = 3*70;
        opts.n_ubatch   = 3*70; // the interleaved prompt is a single multi-seq batch

        // ctx removes and restores seq 1, ctx_keep keeps it untouched as the reference
        llama_context_ptr ctx      = mr.ctx(opts);
        llama_context_ptr ctx_keep = mr.ctx(opts);
        if (!ctx || !ctx_keep) {
            return case_result::fail();
        }

        const llama_pos n_tokens = (llama_pos) std::min<size_t>(70, mr.tokens.size());

        // interleave the 3 sequences: 01201230123... - seq 1 owns every third cell
        const auto decode_interleaved = [&](llama_context * cur) {
            common_batch batch(cur);
            for (llama_pos i = 0; i < n_tokens; i++) {
                for (llama_seq_id s = 0; s < 3; ++s) {
                    batch.add(mr.tokens[i], i, s, false);
                }
            }
            batch.set_output(batch.size() - 1, true);

            return llama_process(cur, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        if (!decode_interleaved(ctx.get()) || !decode_interleaved(ctx_keep.get())) {
            TLOG_ERR("%s: failed to decode the interleaved prompt\n", __func__);
            return case_result::fail();
        }

        TLOG_INF("%s: processed the prompt on seq 0, 1, 2 (%d tokens each)\n", __func__, n_tokens);

        std::vector<uint8_t> state_before;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            return case_result::fail();
        }

        // clearing seq 1 leaves holes where its cells were - no contiguous block large enough
        // for the seq 1 state is left in the cache
        llama_memory_seq_rm(llama_get_memory(ctx.get()), 1, -1, -1);

        if (!set_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_before)) {
            TLOG_ERR("%s: failed to restore the seq state into a fragmented cache\n", __func__);
            return case_result::fail();
        }

        TLOG_INF("%s: restored seq 1 into a fragmented cache, %zu bytes\n", __func__, state_before.size());

        // the restore has to be lossless - the cells the sequence ends up in are irrelevant, its
        //   state has to come back exactly as it was saved
        std::vector<uint8_t> state_after;
        if (!get_seq_state(ctx.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_after)) {
            return case_result::fail();
        }

        CTX_REQUIRE(blobs_equal(state_before, state_after), "restoring into a fragmented cache changed the state of seq 1");

        // the restored sequence must continue exactly as the untouched one - decode the same token
        //   on seq 1 in both contexts and compare the logits they produce
        const llama_token token = gen_token(n_vocab, 1, n_tokens);

        if (!decode_one(ctx.get(), token, n_tokens, 1) || !decode_one(ctx_keep.get(), token, n_tokens, 1)) {
            TLOG_ERR("%s: failed to decode with the restored state\n", __func__);
            return case_result::fail();
        }

        const float * logits      = llama_get_logits(ctx.get());
        const float * logits_keep = llama_get_logits(ctx_keep.get());
        if (!logits || !logits_keep) {
            TLOG_ERR("%s: missing logits after the restore\n", __func__);
            return case_result::fail();
        }

        const logits_diff diff = compare_logits(logits, logits_keep, n_vocab);

        CTX_REQUIRE(diff.nmse() <= NMSE_THRESHOLD,
                "the logits of the restored seq 1 differ from the reference: nmse " + std::to_string(diff.nmse()));

        TLOG_INF("%s: restored seq 1 continued identically to the reference, nmse %g\n", __func__, diff.nmse());

        return case_result::pass();
    }
};

//
// no_alloc
//

// - load a second instance of the model with no_alloc, so the tensor data stays on disk
// - create a context from it, which reserves the compute graphs over the dummy buffers
// - the memory use must still be reported, and nothing real may be allocated for the memory
struct case_noalloc : ctx_test {
    const char * name() const override { return "noalloc"; }

    const char * description() const override {
        return "with no_alloc the memory use is simulated: non-zero breakdown, null buffer bases";
    }

    case_result run(model_run & mr) const override {
        const std::string & path = mr.params.model.path;
        CTX_REQUIRE(!path.empty(), "the model path is not known");

        llama_model_params mparams = llama_model_default_params();
        mparams.no_alloc  = true;
        mparams.load_mode = LLAMA_LOAD_MODE_NONE;

        llama_model_ptr model(llama_model_load_from_file(path.c_str(), mparams));
        CTX_REQUIRE(model, "failed to load the model with no_alloc");

        auto ctx = init_ctx(model.get(), common_context_params_to_llama(mr.params), 0);
        CTX_REQUIRE(ctx, "failed to create the context with no_alloc");

        size_t n_ctx_mem = 0;
        for (const auto & [_, data] : llama_get_memory_breakdown(ctx.get())) {
            n_ctx_mem += data.context;
        }

        // models without a memory module (BERT, diffusion) have a null memory
        if (llama_get_memory(ctx.get()) != nullptr) {
            CTX_REQUIRE(n_ctx_mem > 0, "the simulated memory breakdown is zero");
        } else {
            CTX_REQUIRE(n_ctx_mem == 0, "a model without memory reported context memory");
        }

        for (ggml_backend_buffer_t buf : llama_memory_get_buffers(llama_get_memory(ctx.get()))) {
            CTX_REQUIRE(ggml_backend_buffer_get_base(buf) == nullptr, "a memory buffer was really allocated");
        }

        return case_result::pass();
    }
};

struct case_dsv4 : ctx_test {
    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        return arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ? "" : "requires DeepSeek V4 or V4.1";
    }
};

struct case_graph_slots_dsv4 : case_dsv4 {
    explicit case_graph_slots_dsv4(bool shared) : shared(shared) {}

    const char * name() const override {
        return shared ? "graph_slots_dsv4_shared" : "graph_slots_dsv4";
    }

    const char * description() const override {
        return shared ? "a shared DeepSeek prefix matches slots off when both sequence IDs use one graph stream"
                      : "a DeepSeek prefix on one of two streams matches slots off with unified KV requested";
    }

    case_result run(model_run & mr) const override {
        constexpr uint32_t n_streams = 2;
        constexpr uint32_t n_ctx = 256;
        constexpr uint32_t n_batch = 32;
        ctx_opts opts;
        opts.n_ctx       = n_ctx;
        opts.n_seq_max   = n_streams;
        opts.n_batch     = n_batch;
        opts.n_ubatch    = n_batch;
        opts.kv_unified  = 1;
        opts.graph_slots = 0;
        auto ref = mr.ctx(opts);
        opts.graph_slots = 1;
        auto ctx = mr.ctx(opts);
        CTX_REQUIRE(ctx && ref, "failed to create the two-stream contexts");

        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        common_batch batch(ctx.get());
        add_prefix(batch, n_vocab, shared);
        CTX_REQUIRE(llama_process(ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "reference prefix failed");
        CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "slotted prefix failed");
        const float * expected = llama_get_logits_ith(ref.get(), -1);
        const float * actual   = llama_get_logits_ith(ctx.get(), -1);
        CTX_REQUIRE(actual && expected, "missing prefix logits");
        const auto diff = compare_logits(expected, actual, n_vocab);
        CTX_REQUIRE(diff.n_nan == 0 && diff.diff_max == 0.0f, "prefix logits differ from slots off");
        return case_result::pass();
    }

private:
    const bool shared;

    static void add_prefix(common_batch & batch, int32_t n_vocab, bool shared) {
        constexpr llama_pos width = 4;
        constexpr llama_seq_id active = 1;
        for (llama_pos pos = 0; pos < width; ++pos) {
            const int32_t idx = batch.add(gen_token(n_vocab, active, pos), pos, active, pos + 1 == width);
            if (shared) {
                batch.add_seq(idx, 0);
            }
        }
    }
};

struct case_comp_padding : case_dsv4 {
    const char * name() const override { return "comp_padding"; }

    const char * description() const override {
        return "fixed-sized DeepSeek batches reuse the compressed-cache graph";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        for (const uint32_t n_seq : { 1u, 2u }) {
            ctx_opts opts;
            opts.n_ctx      = 256*n_seq;
            opts.n_batch    = 64;
            // Reserve the DSV4.1 small-batch attention graph when n_seq == 1.
            opts.n_ubatch   = 32;
            opts.n_seq_max  = n_seq;
            opts.kv_unified = n_seq == 1;

            for (const uint32_t n_tokens : { 3u, 5u, 6u, 7u }) {
                auto ctx = mr.ctx(opts);
                CTX_REQUIRE(ctx, "failed to create the context");
                std::vector<llama_pos> pos(n_seq);
                for (uint32_t s = 0; s < n_seq; ++s) {
                    pos[s] = 32 + s;
                    CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, s, 0, pos[s]), "prefill failed");
                }

                // Stay inside the same attention-cache size while crossing compressor boundaries.
                for (int step = 0; step < 3; ++step) {
                    common_batch batch(ctx.get());
                    // Equal lengths keep multiple sequences in one ubatch.
                    for (uint32_t s = 0; s < n_seq; ++s) {
                        for (uint32_t i = 0; i < n_tokens; ++i, ++pos[s]) {
                            batch.add(gen_token(n_vocab, s, pos[s]), pos[s], s, true);
                        }
                    }
                    const int32_t n_reused = llama_perf_context(ctx.get()).n_reused;
                    CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "decode failed");
                    if (step > 0) {
                        CTX_REQUIRE(llama_perf_context(ctx.get()).n_reused == n_reused + 1,
                                "compressed-cache graph was rebuilt for " + std::to_string(n_tokens) + " tokens and " + std::to_string(n_seq) + " sequences");
                    }
                }
            }
        }

        return case_result::pass();
    }
};

static constexpr llama_pos SAMPLE_WIDE = 16;

static llama_context_ptr sampling_context(model_run & mr, llama_sampler * sampler, int32_t slots) {
    constexpr uint32_t n_ctx = 256;
    llama_sampler_seq_config config{0, sampler};
    auto params = common_context_params_to_llama(mr.params);
    params.n_ctx = n_ctx;
    params.n_seq_max = 1;
    params.n_batch = params.n_ubatch = SAMPLE_WIDE;
    params.n_outputs_max = params.n_outputs_max_per_seq = 1;
    params.samplers = &config;
    params.n_samplers = 1;
    return init_ctx(mr.model, params, 0, true, slots);
}

static llama_sampler_ptr slot_sampler(bool greedy) {
    constexpr uint32_t seed = 1234;
    if (!greedy) {
        return make_dist_sampler(seed);
    }
    llama_sampler_ptr sampler(llama_sampler_chain_init(llama_sampler_chain_default_params()));
    llama_sampler_chain_add(sampler.get(), llama_sampler_init_greedy());
    return sampler;
}

static case_result compare_slot_samples(model_run & mr, bool greedy) {
    constexpr int32_t slots = 2;
    auto sampler = slot_sampler(greedy);
    auto sampler_ref = slot_sampler(greedy);
    auto ctx = sampling_context(mr, sampler.get(), slots);
    auto ref = sampling_context(mr, sampler_ref.get(), 0);
    CTX_REQUIRE(ctx && ref, "failed to create the backend sampling contexts");

    constexpr llama_pos narrow = 1;
    const llama_tokens tokens(narrow + SAMPLE_WIDE + narrow, 0);
    llama_pos pos = 0;
    const int32_t reused = llama_perf_context(ctx.get()).n_reused;
    for (const llama_pos width : {narrow, SAMPLE_WIDE, narrow}) {
        const llama_pos end = pos + width;
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, pos, end, 0, true) &&
                    decode_seq(ref.get(), tokens, pos, end, 0, true), "backend sampling decode failed");
        const llama_token token = llama_get_sampled_token_ith(ctx.get(), -1);
        const llama_token expected = llama_get_sampled_token_ith(ref.get(), -1);
        CTX_REQUIRE(token != LLAMA_TOKEN_NULL && expected != LLAMA_TOKEN_NULL, "missing backend sampled token");
        CTX_REQUIRE(token == expected, string_format("width %d at pos %d: slots sampled %d, slots off sampled %d",
                                                     width, pos, token, expected));
        pos = end;
    }
    CTX_REQUIRE(!greedy || llama_perf_context(ctx.get()).n_reused == reused + 1,
                "the stateless greedy sampler did not reuse the first width's graph");
    return case_result::pass();
}

struct case_graph_slot_sampler : ctx_test {
    const char * name() const override { return "graph_slot_sampler"; }

    const char * description() const override {
        return "seeded backend sampled tokens match slots off across width changes; stateless sampling retains reuse";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_LLAMA ? "" : "requires the Llama fixture";
    }

    case_result run(model_run & mr) const override {
        auto res = compare_slot_samples(mr, false);
        return res.status == test_status::PASS ? compare_slot_samples(mr, true) : res;
    }
};

// steps alternating between small ubatch widths, like speculative verifies of changing draft lengths, reuse the graph
// each width built before and match a context with the same KV padding that rebuilds every graph; a context without
// graph slots pads small ubatches less, so it is compared within an nmse bound
static constexpr int32_t GRAPH_SLOT_WIDTHS[] = { 3, 1, 3, 1, 3, 2, 1, 2 };

// The other n_kv can change a device backend's attention reduction (Vulkan splits the KQV K from 2048 cells): on
// qwen3-0.6B that moves the logits by an nmse of up to 5.6e-4, and unmasked padded cells by 5e-2 in the first steps.
static constexpr double GRAPH_SLOTS_OFF_NMSE_DEVICE = 5e-3;

static constexpr llama_pos GRAPH_SLOTS_SMALL_UBATCH_PAD = 1024;

// At the lengths probed here there is one ordinary KV boundary. A compact SWA-only
// cache can fit entirely in the first bucket, even as logical positions grow past it.
static bool crosses_raw_kv_pad(const llama_context * ctx, bool swa_full) {
    const auto * model = llama_get_model(ctx);
    const auto & hp = model->hparams;
    if (llama_model_is_recurrent(model)) {
        return false;
    }
    if (swa_full || hp.swa_type == LLAMA_SWA_TYPE_NONE || int64_t(hp.n_swa) + llama_n_ubatch(ctx) > GRAPH_SLOTS_SMALL_UBATCH_PAD) {
        return true;
    }
    for (int il = 0, n = llama_model_n_layer(model); il < n; ++il) {
        if (!hp.is_recr_impl[il] && !hp.is_swa_impl[il]) {
            return true;
        }
    }
    return false;
}

// Compare graph axes for a contiguous, single-sequence decode, independently of the slot's reuse decision.
static bool same_slot_axes(const llama_context * ctx, bool growing_kv, llama_pos a, llama_pos b) {
    const auto * model = llama_get_model(ctx);
    if (growing_kv && (a - 1) / GRAPH_SLOTS_SMALL_UBATCH_PAD != (b - 1) / GRAPH_SLOTS_SMALL_UBATCH_PAD) {
        return false;
    }

    const auto & hp = model->hparams;
    // K-pool masks have 64-pool buckets, with one reserved sentinel pool.
    constexpr int64_t pool_pad = 64;
    if (hp.indexer_head_size && hp.indexer_kpool) {
        const int64_t span = pool_pad * hp.indexer_kpool;
        if (a / span != b / span) {
            return false;
        }
    }

    // MSA masks span positions, padded first to 256 and then to a whole indexer block.
    constexpr llama_pos position_pad = 256;
    if (hp.indexer_block_size && ctx->get_cparams().flash_attn) {
        const auto extent = [&](llama_pos n) { return GGML_PAD(GGML_PAD(n, position_pad), hp.indexer_block_size); };
        if (extent(a) != extent(b)) {
            return false;
        }
    }

    // Each compressor sees floor(length / ratio) rows, padded to at least one block of 256.
    constexpr llama_pos compressed_pad = 256;
    for (int il = 0, n = llama_model_n_layer(model); il < n; ++il) {
        if (model->layers[il].attn_comp_wkv) {
            const llama_pos ratio = hp.dsv4_compress_ratios[il];
            if (std::max(a / ratio - 1, 0) / compressed_pad != std::max(b / ratio - 1, 0) / compressed_pad) {
                return false;
            }
        }
    }
    return true;
}

// GPU backends can fuse kernels differently under another allocation plan, so only a CPU run matches bit for bit
static bool cpu_only(const llama_model * model) {
    return llama_model_n_devices(model) == 0;
}

// the slot context, one with the same KV padding that rebuilds every graph, and one without graph slots
struct graph_slot_ctxs {
    llama_context * slots;
    llama_context * rebuilt;
    llama_context * off;
    bool rebuilt_exact;

    bool decode(const llama_tokens & tokens, llama_pos p_begin, llama_pos p_end) const {
        return decode_seq(slots, tokens, p_begin, p_end, 0, true) && decode_seq(rebuilt, tokens, p_begin, p_end, 0, true) &&
            decode_seq(off, tokens, p_begin, p_end, 0, true);
    }
};

static logits_diff last_logits_compare(llama_context * ctx, llama_context * ctx_ref, int32_t n_vocab) {
    const float * logits     = llama_get_logits_ith(ctx, -1);
    const float * logits_ref = llama_get_logits_ith(ctx_ref, -1);
    if (logits == nullptr || logits_ref == nullptr) {
        logits_diff missing;
        missing.n_nan = 1;
        return missing;
    }
    return compare_logits(logits_ref, logits, n_vocab);
}

static case_result step_widths(const graph_slot_ctxs & c, const llama_tokens & tokens, llama_pos & pos,
                               bool growing_kv, std::vector<llama_pos> & last_end, int32_t & n_reused_pass,
                               double & nmse_off_max) {
    llama_context * ctx = c.slots;
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const bool has_slots = llama_get_memory(ctx) != nullptr;
    n_reused_pass = 0;
    for (const int32_t w : GRAPH_SLOT_WIDTHS) {
        const int32_t n_reused = llama_perf_context(ctx).n_reused;
        CTX_REQUIRE(c.decode(tokens, pos, pos + w), "a step failed");
        pos += w;

        const bool reused = llama_perf_context(ctx).n_reused > n_reused;
        n_reused_pass += reused ? 1 : 0;
        const bool expected = has_slots && last_end[w] && same_slot_axes(ctx, growing_kv, last_end[w], pos);
        CTX_REQUIRE(reused == expected, string_format("width %d, previous end %d, new end %d: expected a %s",
                                                      w, last_end[w], pos, expected ? "hit" : "miss"));
        last_end[w] = pos;

        const logits_diff diff = last_logits_compare(ctx, c.rebuilt, n_vocab);
        const bool same = c.rebuilt_exact ? diff.diff_max == 0.0f : diff.nmse() <= NMSE_THRESHOLD;
        CTX_REQUIRE(diff.n_nan == 0 && same, string_format("a step of %d tokens differs from the rebuilt graph "
                "(max diff %g, nmse %g)", w, (double) diff.diff_max, diff.nmse()));

        const logits_diff diff_off = last_logits_compare(ctx, c.off, n_vocab);
        nmse_off_max = std::max(nmse_off_max, diff_off.nmse());
        const double nmse_off_bound = c.rebuilt_exact ? NMSE_THRESHOLD : GRAPH_SLOTS_OFF_NMSE_DEVICE;
        CTX_REQUIRE(diff_off.n_nan == 0 && diff_off.nmse() <= nmse_off_bound, string_format("a step of %d tokens differs from "
                "the context without graph slots (max diff %g, nmse %g)", w, (double) diff_off.diff_max, diff_off.nmse()));
    }
    return case_result::pass();
}

// compute buffer bytes of a context, summed over buffer types
static size_t compute_bytes(const llama_context * ctx) {
    size_t total = 0;
    for (const auto & [_, data] : llama_get_memory_breakdown(ctx)) {
        total += data.compute;
    }
    return total;
}

// Compare slots on/off before and after growing the cache. A position table can bound the last pass
// before the ordinary KV pad; an auxiliary attention input can resize before that pad.
static case_result run_graph_slots(model_run & mr, uint32_t n_ctx, size_t & slot_bytes) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

    constexpr llama_pos n_prefill = 8;
    const int32_t n_widths = std::accumulate(std::begin(GRAPH_SLOT_WIDTHS), std::end(GRAPH_SLOT_WIDTHS), 0);
    const llama_pos n_steps = n_prefill + 3 * n_widths;

    ctx_opts opts;
    opts.n_seq_max = 1;
    opts.n_ctx     = n_ctx;

    auto ctx = mr.ctx(opts);
    opts.graph_reuse = false;
    auto ctx_rebuilt = mr.ctx(opts);
    opts.graph_reuse = true;
    opts.graph_slots = 0;
    auto ctx_ref = mr.ctx(opts);
    CTX_REQUIRE(ctx && ctx_rebuilt && ctx_ref, "failed to create the contexts");
    const graph_slot_ctxs c = { ctx.get(), ctx_rebuilt.get(), ctx_ref.get(), cpu_only(mr.model) };
    const bool has_memory = llama_get_memory(ctx.get()) != nullptr;
    const llama_pos capacity = mr.model->pos_embd ? std::min<int64_t>(n_ctx, mr.model->pos_embd->ne[1]) : n_ctx;
    if (capacity < n_steps) {
        return case_result::skip("not enough positions for three passes of alternating widths");
    }
    // No memory means decode runs an encoder: it has neither decoder slots nor a cache to grow.
    const llama_pos n_within = std::min(capacity, GRAPH_SLOTS_SMALL_UBATCH_PAD);
    const llama_pos n_fill_within = has_memory ? n_within - n_steps : 0;
    const llama_pos n_fill_past = has_memory ? std::min(capacity - n_within, GRAPH_SLOTS_SMALL_UBATCH_PAD / 2) : 0;

    llama_tokens tokens(n_steps + n_fill_within + n_fill_past);
    for (llama_pos pos = 0; pos < (llama_pos) tokens.size(); ++pos) {
        tokens[pos] = gen_token(n_vocab, 0, pos);
    }

    CTX_REQUIRE(c.decode(tokens, 0, n_prefill), "the prefill failed");

    llama_pos pos = n_prefill;
    int32_t n_reused = 0;
    double nmse_off_max = 0.0;
    std::vector<llama_pos> last_end(*std::max_element(std::begin(GRAPH_SLOT_WIDTHS), std::end(GRAPH_SLOT_WIDTHS)) + 1);
    const bool growing_kv = crosses_raw_kv_pad(ctx.get(), mr.params.swa_full);
    const auto step = [&]() { return step_widths(c, tokens, pos, growing_kv, last_end, n_reused, nmse_off_max); };
    if (case_result res = step(); res.status != test_status::PASS) {
        return res;
    }

    CTX_REQUIRE(!n_fill_within || c.decode(tokens, pos, pos + n_fill_within), "the prompt within the pad failed");
    pos += n_fill_within;

    if (case_result res = step(); res.status != test_status::PASS) {
        return res;
    }

    CTX_REQUIRE(!n_fill_past || c.decode(tokens, pos, pos + n_fill_past), "the prompt past the pad failed");
    pos += n_fill_past;

    if (case_result res = step(); res.status != test_status::PASS) {
        return res;
    }
    CTX_REQUIRE(llama_perf_context(ctx_rebuilt.get()).n_reused == 0, "the context with graph reuse disabled reused a graph");
    TLOG_INF("%s: n_ctx %u, end position %d, %d of %zu final steps reused their graph, nmse vs slots off %g\n", __func__,
             n_ctx, pos, n_reused, std::size(GRAPH_SLOT_WIDTHS), nmse_off_max);

    const size_t bytes = compute_bytes(ctx.get());
    const size_t bytes_ref = compute_bytes(ctx_ref.get());
    slot_bytes = bytes > bytes_ref ? bytes - bytes_ref : 0;
    return case_result::pass();
}

// bounded context sizes: the model's default context can be far too large for a shared host
static constexpr uint32_t GRAPH_SLOTS_N_CTX_SMALL = 8192;
static constexpr uint32_t GRAPH_SLOTS_N_CTX_LARGE = 32768;

struct case_graph_slots : ctx_test {
    const char * name() const override { return "graph_slots"; }

    const char * description() const override {
        return "alternating widths hit only with compatible decoder graph inputs, match slots-off logits, and add no compute memory";
    }

    case_result run(model_run & mr) const override {
        size_t slot_bytes_small = 0;
        size_t slot_bytes_large = 0;
        for (const auto & [n_ctx, slot_bytes] : { std::pair<uint32_t, size_t *>(GRAPH_SLOTS_N_CTX_SMALL, &slot_bytes_small),
                                                  std::pair<uint32_t, size_t *>(GRAPH_SLOTS_N_CTX_LARGE, &slot_bytes_large) }) {
            if (case_result res = run_graph_slots(mr, n_ctx, *slot_bytes); res.status != test_status::PASS) {
                return res;
            }
        }
        CTX_REQUIRE(slot_bytes_small == 0 && slot_bytes_large == 0, string_format(
                "the graph slots hold %zu bytes of their own at n_ctx %u and %zu at n_ctx %u", slot_bytes_small,
                GRAPH_SLOTS_N_CTX_SMALL, slot_bytes_large, GRAPH_SLOTS_N_CTX_LARGE));
        return case_result::pass();
    }
};

// verify-like steps that cross the small-ubatch pad: width 1 leaves nothing to reject, so the prewarm after it is
// certain; the other widths reject some tokens before the next step, as a rejected draft would
static constexpr int32_t   GRAPH_PREWARM_WIDTHS[]  = { 3, 1, 4, 1, 2, 1, 3, 1 };
static constexpr int32_t   GRAPH_PREWARM_REJECTS[] = { 2, 0, 1, 0, 1, 0, 0, 0 };
static constexpr int32_t   GRAPH_PREWARM_PASSES    = 4;
static constexpr llama_pos GRAPH_PREWARM_LEAD      = 16; // the steps start this far before the pad

// the memories that can plan the next placement of a ubatch
static bool memory_plans(llama_memory_t mem) {
    return dynamic_cast<llama_kv_cache *>(mem) || dynamic_cast<llama_kv_cache_iswa *>(mem) ||
        dynamic_cast<llama_memory_hybrid_iswa *>(mem);
}

static bool reject_tail(llama_context * ctx, llama_pos pos_end, int32_t n_reject) {
    return llama_memory_seq_rm(llama_get_memory(ctx), 0, pos_end - n_reject, -1);
}

// the prewarm only plans: the sequence keeps the positions of the context without the prewarm
static bool same_seq_bounds(llama_context * ctx, llama_context * ctx_ref) {
    llama_memory_t mem     = llama_get_memory(ctx);
    llama_memory_t mem_ref = llama_get_memory(ctx_ref);
    return llama_memory_seq_pos_min(mem, 0) == llama_memory_seq_pos_min(mem_ref, 0) &&
        llama_memory_seq_pos_max(mem, 0) == llama_memory_seq_pos_max(mem_ref, 0);
}

// the largest difference of the last output row's logits, infinite if one is missing or NaN
static float last_logits_diff(llama_context * ctx, llama_context * ctx_ref) {
    const int32_t n_vocab    = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    const float * logits     = llama_get_logits_ith(ctx, -1);
    const float * logits_ref = llama_get_logits_ith(ctx_ref, -1);
    if (!logits || !logits_ref) {
        return INFINITY;
    }
    const logits_diff diff = compare_logits(logits_ref, logits, n_vocab);
    return diff.n_nan > 0 ? INFINITY : diff.diff_max;
}

static bool decode_seq_all_outputs(llama_context * ctx, const llama_tokens & tokens, llama_pos p_begin, llama_pos p_end) {
    common_batch batch(ctx);
    for (llama_pos pos = p_begin; pos < p_end; ++pos) {
        batch.add(tokens[pos], pos, 0, true);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

// a verify-like step: every token has an output, as a draft does, so any of them can be rejected after
static case_result step_prewarm(llama_context * ctx, llama_context * ctx_ref, const llama_tokens & tokens, llama_pos & pos,
                                int32_t w, int32_t n_reject) {
    const int32_t reused     = llama_perf_context(ctx).n_reused;
    const int32_t reused_ref = llama_perf_context(ctx_ref).n_reused;
    CTX_REQUIRE(decode_seq_all_outputs(ctx, tokens, pos, pos + w) && decode_seq_all_outputs(ctx_ref, tokens, pos, pos + w),
                "a step failed");
    CTX_REQUIRE(same_seq_bounds(ctx, ctx_ref), string_format("width %d at %d: the prewarm moved the sequence's positions", w, pos));

    const bool hit     = llama_perf_context(ctx).n_reused > reused;
    const bool hit_ref = llama_perf_context(ctx_ref).n_reused > reused_ref;
    CTX_REQUIRE(hit || !hit_ref, string_format("width %d at %d: a graph that hit without the prewarm missed with it", w, pos));

    const float diff_max = last_logits_diff(ctx, ctx_ref);
    CTX_REQUIRE(diff_max == 0.0f, string_format("width %d at %d differs from the context without the prewarm (max diff %g)",
            w, pos, (double) diff_max));

    pos += w;
    if (n_reject > 0) {
        CTX_REQUIRE(reject_tail(ctx, pos, n_reject) && reject_tail(ctx_ref, pos, n_reject), "the rejection failed");
        pos -= n_reject;
    }
    return case_result::pass();
}

static case_result step_prewarm_pass(llama_context * ctx, llama_context * ctx_ref, const llama_tokens & tokens, llama_pos & pos,
                                     bool can_reject) {
    for (size_t i = 0; i < std::size(GRAPH_PREWARM_WIDTHS); ++i) {
        const int32_t n_reject = can_reject ? GRAPH_PREWARM_REJECTS[i] : 0;
        if (case_result res = step_prewarm(ctx, ctx_ref, tokens, pos, GRAPH_PREWARM_WIDTHS[i], n_reject); res.status != test_status::PASS) {
            return res;
        }
    }
    return case_result::pass();
}

static case_result step_prewarm_passes(llama_context * ctx, llama_context * ctx_ref, const llama_tokens & tokens, llama_pos & pos,
                                       bool can_reject) {
    for (int32_t pass = 0; pass < GRAPH_PREWARM_PASSES; ++pass) {
        if (case_result res = step_prewarm_pass(ctx, ctx_ref, tokens, pos, can_reject); res.status != test_status::PASS) {
            return res;
        }
    }
    return case_result::pass();
}

struct case_graph_slot_prewarm : ctx_test {
    const char * name() const override { return "graph_slot_prewarm"; }

    const char * description() const override {
        return "prewarmed slot graphs give the logits of a context without the prewarm, never turn a hit into a miss, "
               "and hit after a pad crossing";
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int32_t n_width = std::accumulate(std::begin(GRAPH_PREWARM_WIDTHS), std::end(GRAPH_PREWARM_WIDTHS), 0);
        const llama_pos n_prefill = GRAPH_SLOTS_SMALL_UBATCH_PAD - GRAPH_PREWARM_LEAD;
        const llama_pos n_tokens  = n_prefill + GRAPH_PREWARM_PASSES * n_width;

        ctx_opts opts;
        opts.n_seq_max = 1;
        opts.n_ctx     = GRAPH_SLOTS_N_CTX_SMALL;
        opts.graph_slot_prewarm = "force";
        auto ctx = mr.ctx(opts);
        opts.graph_slot_prewarm = "0";
        auto ctx_ref = mr.ctx(opts);
        CTX_REQUIRE(ctx && ctx_ref, "failed to create the contexts");

        if (llama_get_memory(ctx.get()) == nullptr) {
            return case_result::skip("no decoder memory");
        }
        const llama_pos capacity = mr.model->pos_embd ? std::min<int64_t>(opts.n_ctx, mr.model->pos_embd->ne[1]) : opts.n_ctx;
        if (capacity < n_tokens) {
            return case_result::skip("not enough positions to cross the small-ubatch pad");
        }

        llama_tokens tokens(n_tokens);
        for (llama_pos pos = 0; pos < n_tokens; ++pos) {
            tokens[pos] = gen_token(n_vocab, 0, pos);
        }
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, 0, n_prefill, 0, true) &&
                    decode_seq(ctx_ref.get(), tokens, 0, n_prefill, 0, true), "the prefill failed");

        // removing a recurrent state's tail needs rollback snapshots, which these contexts do not keep
        const bool can_reject = !llama_model_is_recurrent(mr.model) && !llama_model_is_hybrid(mr.model);

        llama_pos pos = n_prefill;
        if (case_result res = step_prewarm_passes(ctx.get(), ctx_ref.get(), tokens, pos, can_reject); res.status != test_status::PASS) {
            return res;
        }

        const auto & st = ctx->get_graph_prewarm_stats();
        TLOG_INF("%s: end position %d, prewarm: %d built, %d hit, %d missed, %d stale, %d refused, %d unplanned\n", __func__,
                 pos, st.n_built, st.n_hit, st.n_miss, st.n_stale, st.n_refused, st.n_unplanned);
        CTX_REQUIRE(ctx_ref->get_graph_prewarm_stats().n_built == 0, "the context without the prewarm rebuilt a slot");
        const bool crosses = memory_plans(llama_get_memory(ctx.get())) && crosses_raw_kv_pad(ctx.get(), mr.params.swa_full);
        CTX_REQUIRE(!crosses || (st.n_built > 0 && st.n_hit > 0), "no prewarmed graph hit after the pad crossing");
        return case_result::pass();
    }
};

// verify widths planned ahead by llama_graph_slots_warm, stepped in an order unlike the warm's
static constexpr int32_t   GRAPH_WARM_WIDTHS[]  = { 3, 1, 4, 2 };
static constexpr int32_t   GRAPH_WARM_N         = 4;
static constexpr int32_t   GRAPH_WARM_FEW_SLOTS = 4;
static constexpr int32_t   GRAPH_WARM_MAX_WIDTH = 16; // the widest ubatch a graph slot takes
static constexpr llama_pos GRAPH_WARM_PREFILL   = 8;
static constexpr llama_pos GRAPH_WARM_PROMPT    = 17; // more tokens than a graph slot takes
static constexpr uint32_t  GRAPH_WARM_LAYER_INP = 1; // a layer input output, as DFlash2 sets after the context exists

static case_result step_warm_widths(llama_context * ctx, llama_context * ctx_cold, const llama_tokens & tokens, llama_pos & pos,
                                    bool exact) {
    const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx)));
    for (const int32_t w : GRAPH_WARM_WIDTHS) {
        CTX_REQUIRE(decode_seq_all_outputs(ctx, tokens, pos, pos + w) && decode_seq_all_outputs(ctx_cold, tokens, pos, pos + w),
                    "a step failed");
        pos += w;
        const logits_diff diff = last_logits_compare(ctx, ctx_cold, n_vocab);
        const bool same = exact ? diff.diff_max == 0.0f : diff.nmse() <= NMSE_THRESHOLD;
        CTX_REQUIRE(diff.n_nan == 0 && same, string_format("a step of %d tokens differs from the cold context (max diff %g, "
                "nmse %g)", w, (double) diff.diff_max, diff.nmse()));
    }
    return case_result::pass();
}

// the steps' slot plans and output buffer allocations in the warmed and the cold context: none in the warmed one, one
// plan per width and an allocation for each wider step in the cold one
static case_result step_warm_plans(llama_context * ctx, llama_context * ctx_cold, const llama_tokens & tokens, llama_pos & pos,
                                   bool exact, const char * when) {
    const int32_t plans       = ctx->get_graph_slot_plans();
    const int32_t plans_cold  = ctx_cold->get_graph_slot_plans();
    const int32_t allocs      = ctx->get_output_allocs();
    const int32_t allocs_cold = ctx_cold->get_output_allocs();
    if (case_result res = step_warm_widths(ctx, ctx_cold, tokens, pos, exact); res.status != test_status::PASS) {
        return res;
    }
    CTX_REQUIRE(ctx_cold->get_graph_slot_plans() - plans_cold == GRAPH_WARM_N,
                string_format("%s: the cold context did not plan each width at its first use", when));
    CTX_REQUIRE(ctx->get_graph_slot_plans() == plans, string_format("%s: a warmed width was planned at its first use", when));
    CTX_REQUIRE(ctx_cold->get_output_allocs() > allocs_cold,
                string_format("%s: the cold context's steps never grew its output buffer", when));
    CTX_REQUIRE(ctx->get_output_allocs() == allocs, string_format("%s: a warmed width grew the output buffer", when));
    return case_result::pass();
}

// a draft as wide as a graph slot takes, warmed with fewer slots: every width the warm planned stays planned
static case_result check_warm_slot_count(llama_context * ctx, const llama_tokens & tokens) {
    const int32_t n_planned = llama_graph_slots_warm(ctx, GRAPH_WARM_MAX_WIDTH);
    const int32_t plans     = ctx->get_graph_slot_plans();
    llama_pos pos = 0;
    for (int32_t w = 1; w <= GRAPH_WARM_FEW_SLOTS; ++w) {
        CTX_REQUIRE(decode_seq_all_outputs(ctx, tokens, pos, pos + w), "a step with few graph slots failed");
        pos += w;
    }
    CTX_REQUIRE(ctx->get_graph_slot_plans() == plans, "the warm evicted a slot it had planned");
    CTX_REQUIRE(n_planned == GRAPH_WARM_FEW_SLOTS, "the warm did not stop at the slot count");
    return case_result::pass();
}

struct case_graph_slots_warm : ctx_test {
    const char * name() const override { return "graph_slots_warm"; }

    const char * description() const override {
        return "warmed verify widths plan nothing and grow no output buffer at their first use, match a cold context, are "
               "planned again by a pending reserve, and stop at the slot count";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        return arch == LLM_ARCH_LLAMA || arch == LLM_ARCH_QWEN35 ? "" : "requires a fixture with layer input outputs";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max = 1;
        opts.n_ctx     = GRAPH_SLOTS_N_CTX_SMALL;
        auto ctx      = mr.ctx(opts);
        auto ctx_cold = mr.ctx(opts);
        opts.graph_slots = GRAPH_WARM_FEW_SLOTS;
        auto ctx_few = mr.ctx(opts);
        opts.graph_slots = 0;
        auto ctx_off = mr.ctx(opts);
        CTX_REQUIRE(ctx && ctx_cold && ctx_few && ctx_off, "failed to create the contexts");

        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const int32_t n_width = std::accumulate(std::begin(GRAPH_WARM_WIDTHS), std::end(GRAPH_WARM_WIDTHS), 0);
        llama_tokens tokens(GRAPH_WARM_PREFILL + GRAPH_WARM_PROMPT + 2 * n_width);
        for (llama_pos pos = 0; pos < (llama_pos) tokens.size(); ++pos) {
            tokens[pos] = gen_token(n_vocab, 0, pos);
        }

        CTX_REQUIRE(llama_graph_slots_warm(ctx_off.get(), GRAPH_WARM_N) == 0, "a context without graph slots planned some");
        if (case_result res = check_warm_slot_count(ctx_few.get(), tokens); res.status != test_status::PASS) {
            return res;
        }
        const int32_t allocs_load = ctx->get_output_allocs();
        CTX_REQUIRE(llama_graph_slots_warm(ctx.get(), GRAPH_WARM_N) == GRAPH_WARM_N, "the warm did not plan every width");
        CTX_REQUIRE(ctx->get_graph_slot_plans() == GRAPH_WARM_N, "the warm planned a width more than once");
        CTX_REQUIRE(ctx->get_output_allocs() - allocs_load == 1, "the warm did not size the outputs in one allocation");
        CTX_REQUIRE(ctx_cold->get_output_allocs() == allocs_load, "a context that is not warmed sized its outputs ahead");
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, 0, GRAPH_WARM_PREFILL, 0, true) &&
                    decode_seq(ctx_cold.get(), tokens, 0, GRAPH_WARM_PREFILL, 0, true), "the prefill failed");

        const bool exact = cpu_only(mr.model);
        llama_pos pos = GRAPH_WARM_PREFILL;
        if (case_result res = step_warm_plans(ctx.get(), ctx_cold.get(), tokens, pos, exact, "after the warm");
                res.status != test_status::PASS) {
            return res;
        }

        // the pending reserve runs in a prompt that uses no slot: it clears every slot and plans the warmed widths again
        llama_set_embeddings_layer_inp(ctx.get(), GRAPH_WARM_LAYER_INP, true);
        llama_set_embeddings_layer_inp(ctx_cold.get(), GRAPH_WARM_LAYER_INP, true);
        const int32_t plans      = ctx->get_graph_slot_plans();
        const int32_t plans_cold = ctx_cold->get_graph_slot_plans();
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, pos, pos + GRAPH_WARM_PROMPT, 0, true) &&
                    decode_seq(ctx_cold.get(), tokens, pos, pos + GRAPH_WARM_PROMPT, 0, true), "the prompt after the setting failed");
        pos += GRAPH_WARM_PROMPT;
        CTX_REQUIRE(ctx->get_graph_slot_plans() - plans == GRAPH_WARM_N, "the reserve did not plan the warmed widths again");
        CTX_REQUIRE(ctx_cold->get_graph_slot_plans() == plans_cold, "the prompt planned a slot in the cold context");
        return step_warm_plans(ctx.get(), ctx_cold.get(), tokens, pos, exact, "after the reserve");
    }
};

// a width-1 step under the small-ubatch pad, a verify wider than a graph slot that crosses the pad, all but its first
// token rejected: the next width-1 step is back under the pad, where its graph from before the verify fits again
static constexpr int32_t   GRAPH_PREWARM_VERIFY_WIDTH = 17; // more tokens than a graph slot takes
static constexpr llama_pos GRAPH_PREWARM_VERIFY_LEAD  = 10; // the prefill ends this far before the pad

struct case_graph_slot_prewarm_wide_verify : ctx_test {
    const char * name() const override { return "graph_slot_prewarm_wide_verify"; }

    const char * description() const override {
        return "a verify wider than a graph slot, rejected back under the small-ubatch pad, keeps the hit of the next "
               "width-1 step";
    }

    case_result run(model_run & mr) const override {
        const int32_t   n_vocab   = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const llama_pos n_prefill = GRAPH_SLOTS_SMALL_UBATCH_PAD - GRAPH_PREWARM_VERIFY_LEAD;
        const llama_pos n_tokens  = n_prefill + 1 + GRAPH_PREWARM_VERIFY_WIDTH;

        ctx_opts opts;
        opts.n_seq_max = 1;
        opts.n_ctx     = GRAPH_SLOTS_N_CTX_SMALL;
        opts.graph_slot_prewarm = "force";
        auto ctx = mr.ctx(opts);
        opts.graph_slot_prewarm = "0";
        auto ctx_ref = mr.ctx(opts);
        CTX_REQUIRE(ctx && ctx_ref, "failed to create the contexts");

        if (llama_get_memory(ctx.get()) == nullptr) {
            return case_result::skip("no decoder memory");
        }
        if (llama_model_is_recurrent(mr.model) || llama_model_is_hybrid(mr.model)) {
            return case_result::skip("removing a recurrent state's tail needs rollback snapshots");
        }
        const llama_pos capacity = mr.model->pos_embd ? std::min<int64_t>(opts.n_ctx, mr.model->pos_embd->ne[1]) : opts.n_ctx;
        if (capacity < n_tokens) {
            return case_result::skip("not enough positions to cross the small-ubatch pad");
        }

        llama_tokens tokens(n_tokens);
        for (llama_pos pos = 0; pos < n_tokens; ++pos) {
            tokens[pos] = gen_token(n_vocab, 0, pos);
        }
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, 0, n_prefill, 0, true) &&
                    decode_seq(ctx_ref.get(), tokens, 0, n_prefill, 0, true), "the prefill failed");

        llama_pos pos = n_prefill;
        if (case_result res = step_prewarm(ctx.get(), ctx_ref.get(), tokens, pos, 1, 0); res.status != test_status::PASS) {
            return res;
        }
        const llama_pos end_before = pos;
        if (case_result res = step_prewarm(ctx.get(), ctx_ref.get(), tokens, pos, GRAPH_PREWARM_VERIFY_WIDTH,
                                           GRAPH_PREWARM_VERIFY_WIDTH - 1); res.status != test_status::PASS) {
            return res;
        }

        const int32_t reused_ref = llama_perf_context(ctx_ref.get()).n_reused;
        if (case_result res = step_prewarm(ctx.get(), ctx_ref.get(), tokens, pos, 1, 0); res.status != test_status::PASS) {
            return res;
        }
        const bool hit_ref = llama_perf_context(ctx_ref.get()).n_reused > reused_ref;

        const auto & st = ctx->get_graph_prewarm_stats();
        TLOG_INF("%s: width-1 hit without the prewarm %d, prewarm: %d built, %d hit, %d missed, %d unplanned\n", __func__,
                 hit_ref, st.n_built, st.n_hit, st.n_miss, st.n_unplanned);
        const bool growing_kv = crosses_raw_kv_pad(ctx.get(), mr.params.swa_full);
        CTX_REQUIRE(hit_ref || !same_slot_axes(ctx.get(), growing_kv, end_before, pos),
                    "the width-1 step missed without the prewarm, so the case checks nothing");
        return case_result::pass();
    }
};

// rows of one sequence at one position, each with an output: legal in a batch, and nothing before the position can be
// rejected, so the next step's plan never moves before the sequence's start
static constexpr int32_t GRAPH_PREWARM_EQUAL_ROWS = 4;

static bool decode_equal_pos(llama_context * ctx, int32_t n_vocab, llama_pos pos) {
    common_batch batch(ctx);
    for (int32_t i = 0; i < GRAPH_PREWARM_EQUAL_ROWS; ++i) {
        batch.add(gen_token(n_vocab, 0, pos + i), pos, 0, true);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

struct case_graph_slot_prewarm_equal_pos : ctx_test {
    const char * name() const override { return "graph_slot_prewarm_equal_pos"; }

    const char * description() const override {
        return "after a step of several rows at one position the prewarm keeps the sequence's positions and the logits "
               "of a context without the prewarm";
    }

    case_result run(model_run & mr) const override {
        const int32_t   n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const llama_pos n_tokens = 3;

        ctx_opts opts;
        opts.n_seq_max = 1;
        opts.n_ctx     = GRAPH_SLOTS_N_CTX_SMALL;
        opts.graph_slot_prewarm = "force";
        auto ctx = mr.ctx(opts);
        opts.graph_slot_prewarm = "0";
        auto ctx_ref = mr.ctx(opts);
        CTX_REQUIRE(ctx && ctx_ref, "failed to create the contexts");

        if (llama_get_memory(ctx.get()) == nullptr) {
            return case_result::skip("no decoder memory");
        }

        llama_tokens tokens(n_tokens);
        for (llama_pos pos = 0; pos < n_tokens; ++pos) {
            tokens[pos] = gen_token(n_vocab, 0, pos);
        }

        llama_pos pos = 0;
        if (case_result res = step_prewarm(ctx.get(), ctx_ref.get(), tokens, pos, 1, 0); res.status != test_status::PASS) {
            return res;
        }
        if (!decode_equal_pos(ctx_ref.get(), n_vocab, pos)) {
            return case_result::skip("the memory refuses rows at one position");
        }
        CTX_REQUIRE(decode_equal_pos(ctx.get(), n_vocab, pos), "the rows at one position failed");
        CTX_REQUIRE(same_seq_bounds(ctx.get(), ctx_ref.get()), "the prewarm after the rows moved the sequence's positions");
        CTX_REQUIRE(last_logits_diff(ctx.get(), ctx_ref.get()) == 0.0f, "the rows differ from the context without the prewarm");

        pos += 1;
        return step_prewarm(ctx.get(), ctx_ref.get(), tokens, pos, 1, 0);
    }
};

// a decode wider than a graph slot that crosses the small-ubatch pad, as a prompt chunk does: it runs on the main
// scheduler, and the slots stay as they were for the next slot-sized step to prewarm
static constexpr int32_t GRAPH_PREWARM_PROMPT_WIDTH = 24; // more tokens than a graph slot takes

static bool same_prewarm_work(const llama_graph_prewarm_stats & a, const llama_graph_prewarm_stats & b) {
    return a.n_built == b.n_built && a.n_refused == b.n_refused && a.n_unplanned == b.n_unplanned &&
        a.n_over_budget == b.n_over_budget;
}

struct case_graph_slot_prewarm_after_prompt : ctx_test {
    const char * name() const override { return "graph_slot_prewarm_after_prompt"; }

    const char * description() const override {
        return "a decode wider than a graph slot leaves the slots to the next slot-sized step";
    }

    case_result run(model_run & mr) const override {
        const int32_t   n_vocab   = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const llama_pos n_prefill = GRAPH_SLOTS_SMALL_UBATCH_PAD - GRAPH_PREWARM_VERIFY_LEAD;
        const llama_pos n_tokens  = n_prefill + 1 + GRAPH_PREWARM_PROMPT_WIDTH;

        ctx_opts opts;
        opts.n_seq_max = 1;
        opts.n_ctx     = GRAPH_SLOTS_N_CTX_SMALL;
        opts.graph_slot_prewarm = "force";
        auto ctx = mr.ctx(opts);
        CTX_REQUIRE(ctx, "failed to create the context");

        if (llama_get_memory(ctx.get()) == nullptr) {
            return case_result::skip("no decoder memory");
        }
        if (!memory_plans(llama_get_memory(ctx.get())) || !crosses_raw_kv_pad(ctx.get(), mr.params.swa_full)) {
            return case_result::skip("no slot graph changes across the small-ubatch pad");
        }
        if (llama_n_ubatch(ctx.get()) < (uint32_t) GRAPH_PREWARM_PROMPT_WIDTH) {
            return case_result::skip("the wide decode would split into slot-sized ubatches");
        }
        const llama_pos capacity = mr.model->pos_embd ? std::min<int64_t>(opts.n_ctx, mr.model->pos_embd->ne[1]) : opts.n_ctx;
        if (capacity < n_tokens) {
            return case_result::skip("not enough positions to cross the small-ubatch pad");
        }

        llama_tokens tokens(n_tokens);
        for (llama_pos pos = 0; pos < n_tokens; ++pos) {
            tokens[pos] = gen_token(n_vocab, 0, pos);
        }
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, 0, n_prefill, 0, true), "the prefill failed");
        CTX_REQUIRE(decode_seq_all_outputs(ctx.get(), tokens, n_prefill, n_prefill + 1), "the width-1 step failed");
        // the step's outputs are read, as a sampler does, so its slot is idle and prewarmable again
        llama_synchronize(ctx.get());

        const llama_graph_prewarm_stats before = ctx->get_graph_prewarm_stats();
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, n_prefill + 1, n_tokens, 0, true), "the wide decode failed");
        const llama_graph_prewarm_stats & after = ctx->get_graph_prewarm_stats();
        TLOG_INF("%s: prewarm before the wide decode: %d built, %d unplanned; after it: %d built, %d unplanned\n", __func__,
                 before.n_built, before.n_unplanned, after.n_built, after.n_unplanned);
        CTX_REQUIRE(same_prewarm_work(before, after), "the prewarm ran after a decode wider than a graph slot");
        return case_result::pass();
    }
};

// several sequences stepping one width together, like N users verifying one draft length: their ubatches pass the
// one-sequence limit of a graph slot, still reuse the graph each width built before, and give the logits of a context
// forced to LLAMA_GRAPH_SLOTS=0, which (the control) rebuilds every step since no two consecutive widths are equal:
// bit for bit on the CPU, within NMSE_THRESHOLD on a device backend that fuses the two graphs differently
static constexpr uint32_t  GRAPH_SLOT_N_SEQ          = 4;
static constexpr int32_t   GRAPH_SLOT_SEQ_WIDTHS[]   = { 5, 2, 5, 2, 6, 5, 6 };
static constexpr llama_pos GRAPH_SLOT_SEQ_N_PREFILL  = 8;
static constexpr uint32_t  GRAPH_SLOT_SEQ_N_CTX      = 256; // per sequence

static void add_seq_steps(common_batch & batch, int32_t n_vocab, const std::vector<llama_pos> & pos, int32_t w) {
    for (llama_seq_id s = 0; s < (llama_seq_id) pos.size(); ++s) {
        for (int32_t i = 0; i < w; ++i) {
            batch.add(gen_token(n_vocab, s, pos[s] + i), pos[s] + i, s, true);
        }
    }
}

// the logits of the batch's rows against the reference, summed over the rows; none when a row is missing
static std::optional<logits_diff> rows_compare(llama_context * ctx, llama_context * ctx_ref, int32_t n_rows, int32_t n_vocab) {
    logits_diff diff;
    for (int32_t i = 0; i < n_rows; ++i) {
        const float * logits     = llama_get_logits_ith(ctx, i);
        const float * logits_ref = llama_get_logits_ith(ctx_ref, i);
        if (!logits || !logits_ref) {
            return std::nullopt;
        }
        diff.add(logits_ref, logits, n_vocab);
    }
    return diff;
}

static bool prefill_seqs(llama_context * ctx, llama_context * ctx_ref, int32_t n_vocab) {
    for (llama_seq_id s = 0; s < (llama_seq_id) GRAPH_SLOT_N_SEQ; ++s) {
        if (!decode_gen(ctx, n_vocab, s, 0, GRAPH_SLOT_SEQ_N_PREFILL) ||
            !decode_gen(ctx_ref, n_vocab, s, 0, GRAPH_SLOT_SEQ_N_PREFILL)) {
            return false;
        }
    }
    return true;
}

static void advance_seqs(std::vector<llama_pos> & pos, int32_t w) {
    for (auto & p : pos) {
        p += w;
    }
}

// one step of w tokens per sequence in both contexts; seen: whether this width ran before, so its graph is reused;
// exact: the logits match bit for bit, else within NMSE_THRESHOLD
static case_result step_seqs(llama_context * ctx, llama_context * ctx_ref, int32_t n_vocab, std::vector<llama_pos> & pos,
                             int32_t w, bool seen, bool exact) {
    common_batch batch(ctx);
    common_batch batch_ref(ctx_ref);
    add_seq_steps(batch, n_vocab, pos, w);
    add_seq_steps(batch_ref, n_vocab, pos, w);

    const int32_t n_reused = llama_perf_context(ctx).n_reused;
    CTX_REQUIRE(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 &&
                llama_process(ctx_ref, LLAMA_PROCESS_TYPE_DECODE, batch_ref.get()) == 0, "a step failed");
    advance_seqs(pos, w);

    const bool reused = llama_perf_context(ctx).n_reused > n_reused;
    const bool expected = llama_get_memory(ctx) != nullptr && seen;
    CTX_REQUIRE(reused == expected, string_format("a step of %u x %d tokens: expected a %s", GRAPH_SLOT_N_SEQ, w,
                                                 expected ? "hit" : "miss"));

    const auto diff = rows_compare(ctx, ctx_ref, (int32_t) GRAPH_SLOT_N_SEQ * w, n_vocab);
    CTX_REQUIRE(diff, string_format("a step of %u x %d tokens is missing logits", GRAPH_SLOT_N_SEQ, w));
    const bool same = exact ? diff->diff_max == 0.0f : diff->nmse() <= NMSE_THRESHOLD;
    CTX_REQUIRE(diff->n_nan == 0 && same, string_format("a step of %u x %d tokens differs from the rebuilt graph "
            "(max diff %g, nmse %g)", GRAPH_SLOT_N_SEQ, w, (double) diff->diff_max, diff->nmse()));
    return case_result::pass();
}

static case_result step_widths(llama_context * ctx, llama_context * ctx_ref, int32_t n_vocab, bool exact) {
    std::vector<llama_pos> pos(GRAPH_SLOT_N_SEQ, GRAPH_SLOT_SEQ_N_PREFILL);
    std::vector<bool> seen(*std::max_element(std::begin(GRAPH_SLOT_SEQ_WIDTHS), std::end(GRAPH_SLOT_SEQ_WIDTHS)) + 1, false);
    for (const int32_t w : GRAPH_SLOT_SEQ_WIDTHS) {
        if (case_result res = step_seqs(ctx, ctx_ref, n_vocab, pos, w, seen[w], exact); res.status != test_status::PASS) {
            return res;
        }
        seen[w] = true;
    }
    return case_result::pass();
}

struct case_graph_slots_seqs : ctx_test {
    const char * name() const override { return "graph_slots_seqs"; }

    const char * description() const override {
        return "several sequences stepping equal widths reuse their graphs past the one-sequence slot size and match "
               "a context without graph slots (bit for bit on the CPU)";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the steps are multi-seq graphs";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        ctx_opts opts;
        opts.n_seq_max  = GRAPH_SLOT_N_SEQ;
        opts.n_ctx      = GRAPH_SLOT_N_SEQ * GRAPH_SLOT_SEQ_N_CTX;
        opts.kv_unified = 0;

        auto ctx = mr.ctx(opts);
        opts.graph_slots = 0;
        auto ctx_ref = mr.ctx(opts);
        CTX_REQUIRE(ctx && ctx_ref, "failed to create the contexts");
        CTX_REQUIRE(prefill_seqs(ctx.get(), ctx_ref.get(), n_vocab), "the prefill failed");

        const int32_t n_reused_ref = llama_perf_context(ctx_ref.get()).n_reused;
        if (case_result res = step_widths(ctx.get(), ctx_ref.get(), n_vocab, cpu_only(mr.model)); res.status != test_status::PASS) {
            return res;
        }
        CTX_REQUIRE(llama_perf_context(ctx_ref.get()).n_reused == n_reused_ref,
                "the context with LLAMA_GRAPH_SLOTS=0 reused a graph across different widths");

        return case_result::pass();
    }
};

static void add_prefill_range(common_batch & batch, int32_t n_vocab, llama_seq_id seq, int32_t width) {
    for (llama_pos pos = 0; pos < width; ++pos) {
        batch.add(gen_token(n_vocab, seq, pos), pos, seq, pos + 1 == width);
    }
}

struct case_graph_slot_width_limit : ctx_test {
    static constexpr int32_t max_width = 16;
    static constexpr uint32_t capacity = 32;
    static constexpr int32_t prefill = capacity * max_width;

    const char * name() const override { return "graph_slot_width_limit"; }

    const char * description() const override {
        return "a unified prefill evicts a cached decode graph only when every active sequence fits the slot";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_LLAMA ? "" : "requires the Llama unified KV fixture";
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_seq_max   = capacity;
        opts.n_ubatch    = prefill;
        opts.n_batch     = prefill;
        opts.n_ctx       = GRAPH_SLOTS_SMALL_UBATCH_PAD;
        opts.kv_unified  = 1;
        opts.graph_slots = 1;
        auto ctx = mr.ctx(opts);
        CTX_REQUIRE(ctx, "failed to create the unified context");
        CTX_REQUIRE(decode_one(ctx.get(), 0, 0), "failed to warm the decode graph");

        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        return check_eviction(ctx.get(), n_vocab);
    }

private:
    static case_result check_eviction(llama_context * ctx, int32_t n_vocab) {
        struct probe {
            int32_t first, second;
            bool evicts;
        };
        constexpr probe widths[] = { { prefill, 0, false }, { max_width + 1, max_width - 1, false },
                                     { max_width, max_width, true } };
        llama_pos pos = 0;
        llama_seq_id seq = 1;
        for (const auto & w : widths) {
            common_batch batch(ctx);
            add_prefill_range(batch, n_vocab, seq++, w.first);
            add_prefill_range(batch, n_vocab, seq++, w.second);
            CTX_REQUIRE(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0, "prefill failed");
            const auto before = llama_perf_context(ctx).n_reused;
            CTX_REQUIRE(decode_one(ctx, 0, ++pos), "decode after prefill failed");
            const bool reused = llama_perf_context(ctx).n_reused > before;
            CTX_REQUIRE(reused != w.evicts, string_format("prefill (%d, %d) %s the cached decode graph",
                        w.first, w.second, reused ? "retained" : "evicted"));
        }
        return case_result::pass();
    }
};

// a restored sequence continues as one decoded directly: the same next token gives the same logits
static bool continues_as(llama_context * restored, llama_seq_id seq_restored, llama_context * reference, llama_seq_id seq_reference,
                         llama_token token, llama_pos pos, double threshold, const std::string & what) {
    if (!decode_one(restored, token, pos, seq_restored) || !decode_one(reference, token, pos, seq_reference)) {
        TLOG_ERR("%s: %s: failed to decode after the restore\n", __func__, what.c_str());
        return false;
    }

    const float * logits     = llama_get_logits(restored);
    const float * logits_ref = llama_get_logits(reference);
    if (!logits || !logits_ref) {
        TLOG_ERR("%s: %s: missing logits after the restore\n", __func__, what.c_str());
        return false;
    }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(restored)));

    const logits_diff diff = compare_logits(logits, logits_ref, n_vocab);
    if (diff.nmse() > threshold) {
        TLOG_ERR("%s: %s: the logits differ from the reference: nmse %g\n", __func__, what.c_str(), diff.nmse());
        return false;
    }

    return true;
}

// a sequence saved from a per-sequence cache restores into a unified one next to a live sequence, and back; the round trip saves back byte for byte
// edited, invalid and truncated states are rejected, and no restore into seq 0 changes seq 1
struct case_state_stream_count : ctx_test {
    const char * name() const override { return "streams"; }

    const char * description() const override {
        return "a sequence restores across a change of kv_unified, in both directions, next to another sequence, and bad states are rejected";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        // metal re-reserves a per-sequence cache when a one-sequence decode changes the graph order, so those contexts skip the realloc check
        const bool metal = has_metal_backend();

        // the unified restore takes cells decoded in the per-sequence layout, which differs by rounding on some backends (vulkan without flash attention)
        // the byte-exact round trip below checks the restored cells themselves
        const double nmse_threshold_layout = 1e-3;

        const auto make = [&](int kv_unified) {
            ctx_opts opts;
            opts.n_ctx         = 256;
            opts.n_seq_max     = 2;
            opts.kv_unified    = kv_unified;
            opts.realloc_check = kv_unified != 0 || !metal;

            return mr.ctx(opts);
        };

        llama_context_ptr split       = make(0);
        llama_context_ptr split_back  = make(0);
        llama_context_ptr unified     = make(1);
        llama_context_ptr unified_ref = make(1);
        if (!split || !split_back || !unified || !unified_ref) {
            return case_result::fail();
        }

        const llama_pos n_tokens = (llama_pos) std::min<size_t>(64, mr.tokens.size());

        // seq 1 of both unified contexts is a neighbour with other tokens than the restored sequence, so a restore that writes over it shows
        llama_tokens tokens_neighbour(n_tokens);
        for (llama_pos pos = 0; pos < n_tokens; ++pos) {
            tokens_neighbour[pos] = gen_token(n_vocab, 1, pos);
        }

        if (!decode_seq(split.get(),       mr.tokens,        0, n_tokens, 1, true) ||
            !decode_seq(unified.get(),     tokens_neighbour, 0, n_tokens, 1, true) ||
            !decode_seq(unified_ref.get(), tokens_neighbour, 0, n_tokens, 1, true) ||
            !decode_seq(unified_ref.get(), mr.tokens,        0, n_tokens, 0, true)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }

        std::vector<uint8_t> state_split;
        std::vector<uint8_t> state_neighbour;
        if (!get_seq_state(split.get(),   1, LLAMA_STATE_SEQ_FLAGS_NONE, state_split) ||
            !get_seq_state(unified.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_neighbour)) {
            return case_result::fail();
        }

        std::vector<uint8_t> state;

        const auto neighbour_kept = [&]() {
            return get_seq_state(unified.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state) && blobs_equal(state_neighbour, state);
        };

        // where a KV cache comes first, the sequence state holds a magic, the seq id, the stream count, then each stream's cell count and cells
        // seq 1 of the per-sequence cache is in saved stream 1, so stream 0 is empty; DSV4 (its own magic) and recurrent caches skip these checks
        const size_t n_stream_offset = 2*sizeof(uint32_t);
        const size_t stream_0_offset = n_stream_offset + sizeof(uint32_t);
        const size_t stream_1_offset = stream_0_offset + sizeof(uint32_t);

        uint32_t n_stream_saved  = 0;
        uint32_t n_cells_saved_0 = 0;
        if (state_split.size() > stream_1_offset) {
            memcpy(&n_stream_saved,  state_split.data() + n_stream_offset, sizeof(n_stream_saved));
            memcpy(&n_cells_saved_0, state_split.data() + stream_0_offset, sizeof(n_cells_saved_0));
        }

        if (n_stream_saved == 2 && n_cells_saved_0 == 0) {
            // called directly rather than through set_seq_state, which logs the expected failures as errors
            const auto rejected = [&](const std::vector<uint8_t> & state_bad) {
                return llama_state_seq_set_data_ext(unified.get(), state_bad.data(), state_bad.size(), 0, LLAMA_STATE_SEQ_FLAGS_NONE) == 0;
            };

            std::vector<uint8_t> state_empty;
            if (!get_seq_state(unified.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_empty)) {
                return case_result::fail();
            }

            // seq 1's cells in both saved streams: the first is restored, the second is rejected, and the first is cleared again
            // what follows the first copy starts with a non-zero count (the second copy's, or the next cache's), so the rejection comes before it is read
            std::vector<uint8_t> state_spans(state_split.begin(), state_split.begin() + stream_0_offset);
            state_spans.insert(state_spans.end(), state_split.begin() + stream_1_offset, state_split.end());
            state_spans.insert(state_spans.end(), state_split.begin() + stream_1_offset, state_split.end());

            CTX_REQUIRE(rejected(state_spans), "a sequence state spanning two saved streams was not rejected");
            CTX_REQUIRE(get_seq_state(unified.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state) && blobs_equal(state_empty, state),
                    "a sequence state rejected after one of its streams was restored left cells in seq 0");
            CTX_REQUIRE(neighbour_kept(), "a sequence state spanning two saved streams changed seq 1");

            // seq 0 holds the prompt, so a rejection shows whether it keeps the sequence or clears it
            std::vector<uint8_t> state_seed;
            if (!decode_seq(unified.get(), mr.tokens, 0, n_tokens, 0, true) ||
                !get_seq_state(unified.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_seed)) {
                TLOG_ERR("%s: failed to decode the prompt into seq 0\n", __func__);
                return case_result::fail();
            }

            // a stream count no writer produces is rejected before any cell is read: seq 0 is kept, or cleared by a cache that rolls back a failed restore
            for (const uint32_t n_stream_bad : { 0u, (uint32_t) llama_max_parallel_sequences() + 1 }) {
                std::vector<uint8_t> state_bad = state_split;
                memcpy(state_bad.data() + n_stream_offset, &n_stream_bad, sizeof(n_stream_bad));

                const std::string what = "a sequence state with " + std::to_string(n_stream_bad) + " streams";

                CTX_REQUIRE(rejected(state_bad), what + " was not rejected");
                CTX_REQUIRE(get_seq_state(unified.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state) && (state == state_seed || blobs_equal(state_empty, state)),
                        what + " left seq 0 neither kept nor empty");
                CTX_REQUIRE(neighbour_kept(), what + " changed seq 1");
            }

            // a state cut short fails on its last read
            const std::vector<uint8_t> state_cut(state_split.begin(), state_split.end() - 1);

            CTX_REQUIRE(rejected(state_cut), "a truncated sequence state was not rejected");
            CTX_REQUIRE(neighbour_kept(), "a truncated sequence state changed seq 1");
        } else {
            TLOG_INF("%s: the sequence state does not start with a KV stream count, skipping the edited states\n", __func__);
        }

        CTX_REQUIRE(set_seq_state(unified.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_split),
                "a per-sequence state did not restore into a unified cache");
        CTX_REQUIRE(neighbour_kept(), "the restore into seq 0 changed seq 1");

        std::vector<uint8_t> state_unified;
        if (!get_seq_state(unified.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_unified)) {
            return case_result::fail();
        }

        CTX_REQUIRE(set_seq_state(split_back.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_unified),
                "a unified state did not restore into a per-sequence cache");

        // per-sequence -> unified -> per-sequence loses nothing: the state saves back byte for byte
        std::vector<uint8_t> state_back;
        if (!get_seq_state(split_back.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_back)) {
            return case_result::fail();
        }
        CTX_REQUIRE(blobs_equal(state_split, state_back), "the round trip through a unified cache changed the sequence state");

        const llama_token token = gen_token(n_vocab, 1, n_tokens);

        // split still holds seq 1 as decoded, so it is the reference of split_back
        CTX_REQUIRE(continues_as(unified.get(), 0, unified_ref.get(), 0, token, n_tokens, nmse_threshold_layout, "per-sequence -> unified"),
                "the sequence restored into the unified cache does not continue as the reference");
        CTX_REQUIRE(continues_as(unified.get(), 1, unified_ref.get(), 1, token, n_tokens, NMSE_THRESHOLD, "neighbour"),
                "the neighbour of the restored sequence does not continue as the reference");
        CTX_REQUIRE(continues_as(split_back.get(), 1, split.get(), 1, token, n_tokens, NMSE_THRESHOLD, "unified -> per-sequence"),
                "the sequence restored into the per-sequence cache does not continue as the reference");

        return case_result::pass();
    }
};

// a sequence restores across a change of n_seq_max, with kv_unified on and off: from seq 1 of 2 into seq 3 of 4, then into seq 0 of 2
// the stream count follows n_seq_max without kv_unified, and with it for DSV4, which keeps one stream per sequence
struct case_state_seq_max : ctx_test {
    const char * name() const override { return "seq-max"; }

    const char * description() const override {
        return "a sequence restores across a change of n_seq_max, in both directions, with kv_unified on and off";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        // see case_state_stream_count: on metal the per-sequence contexts skip the realloc check
        const bool metal = has_metal_backend();

        const llama_pos n_tokens = (llama_pos) std::min<size_t>(64, mr.tokens.size());

        const llama_token token = gen_token(n_vocab, 1, n_tokens);

        for (const int kv_unified : { 1, 0 }) {
            const auto make = [&](uint32_t n_seq_max) {
                ctx_opts opts;
                opts.n_ctx         = 256*n_seq_max;
                opts.n_seq_max     = n_seq_max;
                opts.kv_unified    = kv_unified;
                opts.realloc_check = kv_unified != 0 || !metal;

                return mr.ctx(opts);
            };

            llama_context_ptr two      = make(2);
            llama_context_ptr four     = make(4);
            llama_context_ptr four_ref = make(4);
            llama_context_ptr back     = make(2);
            llama_context_ptr back_ref = make(2);
            if (!two || !four || !four_ref || !back || !back_ref) {
                return case_result::fail();
            }

            if (!decode_seq(two.get(),      mr.tokens, 0, n_tokens, 1, true) ||
                !decode_seq(four_ref.get(), mr.tokens, 0, n_tokens, 3, true) ||
                !decode_seq(back_ref.get(), mr.tokens, 0, n_tokens, 0, true)) {
                TLOG_ERR("%s: kv_unified %d: failed to decode the prompt\n", __func__, kv_unified);
                return case_result::fail();
            }

            const std::string prefix = "kv_unified " + std::to_string(kv_unified) + ": ";

            std::vector<uint8_t> state_two;
            if (!get_seq_state(two.get(), 1, LLAMA_STATE_SEQ_FLAGS_NONE, state_two)) {
                return case_result::fail();
            }

            CTX_REQUIRE(set_seq_state(four.get(), 3, LLAMA_STATE_SEQ_FLAGS_NONE, state_two),
                    prefix + "a state saved with n_seq_max 2 did not restore with n_seq_max 4");

            std::vector<uint8_t> state_four;
            if (!get_seq_state(four.get(), 3, LLAMA_STATE_SEQ_FLAGS_NONE, state_four)) {
                return case_result::fail();
            }

            CTX_REQUIRE(set_seq_state(back.get(), 0, LLAMA_STATE_SEQ_FLAGS_NONE, state_four),
                    prefix + "a state saved with n_seq_max 4 did not restore with n_seq_max 2");

            CTX_REQUIRE(continues_as(four.get(), 3, four_ref.get(), 3, token, n_tokens, NMSE_THRESHOLD, prefix + "n_seq_max 2 -> 4"),
                    prefix + "the sequence restored with n_seq_max 4 does not continue as the reference");
            CTX_REQUIRE(continues_as(back.get(), 0, back_ref.get(), 0, token, n_tokens, NMSE_THRESHOLD, prefix + "n_seq_max 4 -> 2"),
                    prefix + "the sequence restored with n_seq_max 2 does not continue as the reference");

            // a whole-context state cannot change the stream count: only a single sequence moves between streams
            // the state holds the arch name, then the memory; where a KV cache comes first, its stream count follows, and recurrent caches skip this
            if (kv_unified == 0 && !llama_model_is_recurrent(mr.model)) {
                std::vector<uint8_t> state_ctx(llama_state_get_size(two.get()));
                if (llama_state_get_data(two.get(), state_ctx.data(), state_ctx.size()) != state_ctx.size()) {
                    TLOG_ERR("%s: failed to save the context state\n", __func__);
                    return case_result::fail();
                }

                uint32_t n_arch         = 0;
                uint32_t n_stream_saved = 0;
                if (state_ctx.size() >= sizeof(n_arch)) {
                    memcpy(&n_arch, state_ctx.data(), sizeof(n_arch));
                }
                const size_t n_stream_offset = sizeof(n_arch) + n_arch;
                if (state_ctx.size() >= n_stream_offset + sizeof(n_stream_saved)) {
                    memcpy(&n_stream_saved, state_ctx.data() + n_stream_offset, sizeof(n_stream_saved));
                }

                if (n_stream_saved == 2) {
                    CTX_REQUIRE(llama_state_set_data(four.get(), state_ctx.data(), state_ctx.size()) == 0,
                            "a whole-context state saved with n_seq_max 2 was not rejected with n_seq_max 4");
                }
            }
        }

        return case_result::pass();
    }
};

// decode seq 1 one token at a time until seq 0 has no cell below pos_min left, false if seq 1 reaches pos_max first
static bool decode_until_seq0_from(llama_context * ctx, int32_t n_vocab, llama_pos pos_min, llama_pos pos_max) {
    for (llama_pos pos = 0; pos < pos_max; ++pos) {
        if (llama_memory_seq_pos_min(llama_get_memory(ctx), 0) >= pos_min) {
            return true;
        }
        if (!decode_gen(ctx, n_vocab, 1, pos, pos + 1)) {
            return false;
        }
    }

    return llama_memory_seq_pos_min(llama_get_memory(ctx), 0) >= pos_min;
}

static case_result check_failed_window_plan(llama_context * ctx, int32_t n_vocab, llama_pos n_cells, bool shared_first) {
    const llama_pos n_ubatch = llama_n_ubatch(ctx);
    constexpr uint32_t flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
    llama_memory_t mem = llama_get_memory(ctx);
    llama_memory_clear(mem, false);
    CTX_REQUIRE(decode_gen(ctx, n_vocab, 0, 0, n_cells), "failed to fill the sliding-window cache");

    // Only one ubatch fits in the unshared range. A shared first cell is purged, not overwritten.
    const llama_pos first = shared_first ? 1 : 0;
    if (shared_first) {
        llama_memory_seq_cp(mem, 0, 1, 0, first);
    }
    llama_memory_seq_cp(mem, 0, 1, first + n_ubatch, -1);
    std::vector<uint8_t> before, after;
    constexpr llama_pos pos_end = 1;
    CTX_REQUIRE(get_seq_state_at(ctx, 0, flags, pos_end, before), "failed to save the first position");
    auto suffix = common_batch_get_one(ctx, llama_tokens(2*n_ubatch, 0));
    CTX_REQUIRE(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, suffix.get()) == 1,
            "expected the second ubatch to run out of KV cells");
    CTX_REQUIRE(llama_memory_seq_pos_min(mem, 0) == 0, "a rejected plan purged a position outside its slots");
    CTX_REQUIRE(get_seq_state_at(ctx, 0, flags, pos_end, after) && blobs_equal(before, after),
            "a rejected multi-ubatch plan changed the bounded state");

    CTX_REQUIRE(llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, suffix.get_sub_batch(0, n_ubatch)) == 0,
            "the first ubatch alone should fit");
    CTX_REQUIRE(llama_state_seq_get_size_at(ctx, 0, flags, pos_end) == 0,
            "committing the overwrite should invalidate the same bounded state");
    return case_result::pass();
}

// A model can advertise a window size without using a sliding-window KV cache.
static llama_pos kv_window_size(const llama_model * model) {
    return model->hparams.is_swa_any() ? llama_model_n_swa(model) : 0;
}

// another sequence overwrites the cells of seq 0 that are masked for its last position, the oldest first: the state of
// seq 0 before a past position is read while its window is intact and refused once a cell of that window is gone
struct case_state_write_at_window : ctx_test {
    const char * name() const override { return "wa"; }

    const char * description() const override {
        return "the state before a past position is refused once a cell of its sliding window was overwritten or removed";
    }

    std::string skip_reason(model_run & mr) const override {
        if (mr.model->hparams.swa_type == LLAMA_SWA_TYPE_NONE || kv_window_size(mr.model) <= 0) {
            return "no sliding window";
        }
        if (mr.is_recurrent()) {
            return "the recurrent case write_at covers the hybrid memories";
        }
        if (arch_reserves_single_seq(mr.model)) {
            return "the case decodes two sequences into one cache";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int       n_vocab  = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const llama_pos n_swa    = llama_model_n_swa(mr.model);
        const llama_pos n_prompt = 3*n_swa + 4; // seq 0 keeps cells that are masked for its last position
        const llama_pos pos_end  = n_prompt - 2;

        // the full-attention cache holds both sequences, the SWA cache only their windows and one ubatch
        constexpr uint32_t n_ctx = 512;
        constexpr uint32_t flags = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;

        if (2*n_prompt >= (llama_pos) n_ctx) {
            return case_result::skip("the sliding window is too wide for the context");
        }

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_ctx      = n_ctx;
            opts.n_batch    = n_ctx;
            opts.n_ubatch   = 32;
            opts.n_seq_max  = 2;
            opts.kv_unified = 1;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx       = make_ctx();
        llama_context_ptr ctx_split = make_ctx();
        // Compare serialized KV bytes from identical prefix batches, not different matrix shapes.
        CTX_REQUIRE(ctx && ctx_split && decode_gen(ctx.get(), n_vocab, 0, 0, pos_end) &&
                    decode_gen(ctx_split.get(), n_vocab, 0, 0, pos_end) &&
                    decode_gen(ctx.get(), n_vocab, 0, pos_end, n_prompt), "the decode of seq 0 failed");

        std::vector<uint8_t> state_at;
        std::vector<uint8_t> state_split;
        if (!get_seq_state_at(ctx.get(), 0, flags, n_prompt, state_at)) {
            return case_result::skip("the cache does not read the state at a position");
        }
        CTX_REQUIRE(get_seq_state_at(ctx.get(), 0, flags, pos_end, state_at) && get_seq_state(ctx_split.get(), 0, flags, state_split) &&
                    blobs_equal(state_at, state_split), "the state before pos_end differs from a context that stopped there");

        // a truncation that is decoded again keeps the window, a hole below the last position does not
        llama_memory_t mem_split = llama_get_memory(ctx_split.get());
        CTX_REQUIRE(llama_memory_seq_rm(mem_split, 0, pos_end - 1, -1) && decode_gen(ctx_split.get(), n_vocab, 0, pos_end - 1, pos_end) &&
                    llama_state_seq_get_size_at(ctx_split.get(), 0, flags, pos_end) > 0, "the state was refused after a truncation and its decode");
        CTX_REQUIRE(llama_memory_seq_rm(mem_split, 0, pos_end - 3, pos_end - 2) && llama_state_seq_get_size_at(ctx_split.get(), 0, flags, pos_end) == 0,
                "the state before pos_end was read with a hole in its window");

        // the first position of the window at pos_end - 1 is overwritten
        if (!decode_until_seq0_from(ctx.get(), n_vocab, pos_end - n_swa + 1, (llama_pos) n_ctx - n_prompt)) {
            return case_result::skip("seq 1 did not reach a cell of the window of seq 0");
        }
        CTX_REQUIRE(llama_state_seq_get_size_at(ctx.get(), 0, flags, pos_end) == 0, "the state before pos_end was read without a cell of its window");

        std::vector<uint8_t> state_last;
        CTX_REQUIRE(get_seq_state_at(ctx.get(), 0, flags, n_prompt, state_at) && get_seq_state(ctx.get(), 0, flags, state_last) &&
                    blobs_equal(state_at, state_last), "the state at the last position differs from the current state");

        TLOG_INF("%s: seq 0 from %d, the state before %d is refused, the one before %d is read\n", __func__,
                llama_memory_seq_pos_min(llama_get_memory(ctx.get()), 0), pos_end, n_prompt);

        if (n_swa > 1) {
            // Both sequences now fill the SWA cache, with a contiguous range of positions each.
            llama_memory_t mem = llama_get_memory(ctx.get());
            const llama_pos n_cells = n_prompt - llama_memory_seq_pos_min(mem, 0) + llama_memory_seq_pos_max(mem, 1) + 1;
            if (n_swa > 2) {
                const auto result = check_failed_window_plan(ctx_split.get(), n_vocab, n_cells, true);
                if (result.status == test_status::FAIL) {
                    return result;
                }
            }
            return check_failed_window_plan(ctx_split.get(), n_vocab, n_cells, false);
        }
        return case_result::pass();
    }
};

struct case_state_restore_history : ctx_test {
    explicit case_state_restore_history(bool whole) : whole(whole) {}

    const char * name() const override { return whole ? "wa-rctx" : "wa-rseq"; }

    const char * description() const override {
        return "tagged restores preserve safe rewinds; only plain slot restores require replay of otherwise intact KV";
    }

    case_result run(model_run & mr) const override {
        constexpr llama_pos n_ctx = 256;
        constexpr llama_pos hole = 1;
        constexpr llama_pos later_hole = 3;
        const llama_pos n_swa = kv_window_size(mr.model);
        if (mr.is_recurrent() || n_swa >= n_ctx - hole) {
            return case_result::skip("requires a KV cache with no recurrent memory and a window smaller than the test context");
        }

        ctx_opts opts;
        opts.n_ctx = opts.n_batch = opts.n_ubatch = n_ctx;
        opts.n_seq_max = 1;
        auto src = mr.ctx(opts);
        auto ref = mr.ctx(opts);
        CTX_REQUIRE(src && ref, "failed to create KV contexts");
        if (!llama_get_causal_attn(src.get())) {
            return case_result::skip("requires causal attention");
        }

        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));
        const uint32_t flags = n_swa ? LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY : LLAMA_STATE_SEQ_FLAGS_NONE;
        const llama_pos rewind_end = n_swa ? hole + n_swa : hole + 1;
        const llama_pos saved_end  = n_swa ? rewind_end + 1 : later_hole + 2;
        const llama_pos intact_end = n_swa ? saved_end : hole;
        CTX_REQUIRE(decode_gen(src.get(), n_vocab, 0, 0, rewind_end) && decode_gen(ref.get(), n_vocab, 0, 0, rewind_end) &&
                    decode_gen(src.get(), n_vocab, 0, rewind_end, saved_end), "failed to decode the reference histories");

        std::vector<uint8_t> expected, actual;
        if (!get_seq_state_at(src.get(), 0, flags, saved_end, actual)) {
            return case_result::skip("the cache does not support bounded state");
        }
        CTX_REQUIRE(get_seq_state(ref.get(), 0, flags, expected) && get_seq_state_at(src.get(), 0, flags, rewind_end, actual) &&
                    blobs_equal(actual, expected), "the intact rewind disagrees with the independently stopped sequence");
        CTX_REQUIRE(get_seq_state_at(src.get(), 0, flags, intact_end, expected), "failed to save the reconstructible endpoint");

        // A sequence save masks the oldest SWA rows. A whole-context save retains even row zero, so remove an interior row.
        auto mem = llama_get_memory(src.get());
        if (whole || !n_swa) {
            CTX_REQUIRE(llama_memory_seq_rm(mem, 0, hole, hole + 1), "failed to remove the required rewind row");
        }
        if (!n_swa) {
            CTX_REQUIRE(llama_memory_seq_rm(mem, 0, later_hole, later_hole + 1), "failed to create a second full-attention hole");
        }

        const uint32_t save_flags = whole ? LLAMA_STATE_SEQ_FLAGS_NONE : flags;
        CTX_REQUIRE(restore_kv_state(src.get(), ref.get(), save_flags | LLAMA_STATE_SEQ_FLAGS_CHECKPOINT, whole),
                "failed to restore the tagged KV");
        CTX_REQUIRE(get_seq_state_at(ref.get(), 0, flags, intact_end, actual) && blobs_equal(actual, expected),
                "restoring the KV changed or refused a reconstructible endpoint");
        CTX_REQUIRE(llama_state_seq_get_size_at(ref.get(), 0, flags, rewind_end) == 0,
                "restoring the KV allowed a rewind without its first required row");
        CTX_REQUIRE(restore_kv_state(src.get(), ref.get(), save_flags, whole), "failed to restore the plain KV");
        CTX_REQUIRE(llama_state_seq_get_size_at(ref.get(), 0, flags, rewind_end) == 0 &&
                    llama_state_seq_get_size_at(ref.get(), 0, flags, intact_end) == 0,
                "plain slot restore allowed a bounded read without replay");
        return case_result::pass();
    }

    bool whole;
};

// a batch whose seqs are out of id order, as when slot 0's step lands after the higher slots, gives each row read by
// batch index the same token's row in the ascending batch
static constexpr uint32_t  BATCH_ORDER_N_SEQ    = 4;
static constexpr llama_pos BATCH_ORDER_N_PROMPT = 6;
static constexpr int32_t   BATCH_ORDER_N_STEP   = 3;
static constexpr uint32_t  BATCH_ORDER_N_CTX    = 64; // per sequence

static const std::vector<llama_seq_id>              BATCH_ORDER_ASC   = { 0, 1, 2, 3 };
static const std::vector<std::vector<llama_seq_id>> BATCH_ORDER_PERMS = { { 1, 2, 3, 0 }, { 2, 0, 3, 1 } };

// LAST_OF_PAIR: the last rows of seqs 1 and 2 only; in order 1,2,3,0 they stay sorted after the regroup, so no output
// swap runs while the layer input rows still move
enum class batch_outputs { NONE, LAST, LAST_OF_PAIR, ALL };

static constexpr llama_seq_id BATCH_ORDER_PAIR[] = { 1, 2 };

static bool in_pair(llama_seq_id s) {
    return std::find(std::begin(BATCH_ORDER_PAIR), std::end(BATCH_ORDER_PAIR), s) != std::end(BATCH_ORDER_PAIR);
}

static bool is_output(batch_outputs outputs, llama_seq_id s, int32_t k, int32_t n) {
    const bool last = k == n - 1;
    return outputs == batch_outputs::ALL || (outputs == batch_outputs::LAST && last) ||
           (outputs == batch_outputs::LAST_OF_PAIR && last && in_pair(s));
}

static void add_order_seq(common_batch & batch, int32_t n_vocab, llama_seq_id s, llama_pos p0, int32_t n, batch_outputs outputs) {
    for (int32_t k = 0; k < n; ++k) {
        batch.add(gen_token(n_vocab, s, p0 + k), p0 + k, s, is_output(outputs, s, k, n));
    }
}

// n tokens of each seq from p0, the seqs in this batch order
static bool decode_in_order(llama_context * ctx, int32_t n_vocab, const std::vector<llama_seq_id> & order, llama_pos p0,
                            int32_t n, batch_outputs outputs) {
    common_batch batch(ctx);
    for (const llama_seq_id s : order) {
        add_order_seq(batch, n_vocab, s, p0, n, outputs);
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
}

static int32_t order_index(const std::vector<llama_seq_id> & order, llama_seq_id s, int32_t k, int32_t n) {
    return (int32_t) (std::find(order.begin(), order.end(), s) - order.begin()) * n + k;
}

static std::string order_str(const std::vector<llama_seq_id> & order) {
    std::string str;
    for (const llama_seq_id s : order) {
        str += (str.empty() ? "" : ",") + std::to_string(s);
    }
    return str;
}

// the row of a token by its batch index
using row_reader = std::function<const float * (llama_context * ctx, int32_t idx)>;

static row_reader logits_reader() {
    return [](llama_context * ctx, int32_t idx) -> const float * { return llama_get_logits_ith(ctx, idx); };
}

static row_reader layer_inp_reader(uint32_t lid, size_t n_embd) {
    return [lid, n_embd](llama_context * ctx, int32_t idx) -> const float * {
        const float * rows = llama_get_embeddings_layer_inp(ctx, lid);
        return rows ? rows + idx * n_embd : nullptr;
    };
}

struct batch_order_run {
    llama_context *           ctx; // decodes the seqs in order
    llama_context *           ref; // decodes the seqs in ascending order
    std::vector<llama_seq_id> order;
    int32_t                   n_vocab;
    size_t                    n_embd;
    std::vector<uint32_t>     layers; // the layers whose input rows are compared, none without layer input outputs
    bool                      exact = true; // false: rows match within NMSE_THRESHOLD
};

static bool rows_match(const batch_order_run & run, const float * a, const float * b, size_t n_floats) {
    if (run.exact) {
        return std::memcmp(a, b, n_floats * sizeof(float)) == 0;
    }
    return compare_logits(b, a, n_floats).nmse() <= NMSE_THRESHOLD;
}

static int count_seq_row_diffs(const batch_order_run & run, llama_seq_id s, int32_t n, batch_outputs rows,
                               const row_reader & read, size_t n_floats) {
    int n_diff = 0;
    for (int32_t k = 0; k < n; ++k) {
        if (!is_output(rows, s, k, n)) {
            continue;
        }
        const float * a = read(run.ctx, order_index(run.order, s, k, n));
        const float * b = read(run.ref, order_index(BATCH_ORDER_ASC, s, k, n));
        n_diff += !a || !b || !rows_match(run, a, b, n_floats);
    }
    return n_diff;
}

static int count_row_diffs(const batch_order_run & run, int32_t n, batch_outputs rows, const row_reader & read, size_t n_floats) {
    int n_diff = 0;
    for (const llama_seq_id s : BATCH_ORDER_ASC) {
        n_diff += count_seq_row_diffs(run, s, n, rows, read, n_floats);
    }
    return n_diff;
}

static int count_layer_inp_diffs(const batch_order_run & run, int32_t n) {
    int n_diff = 0;
    for (const uint32_t lid : run.layers) {
        n_diff += count_row_diffs(run, n, batch_outputs::ALL, layer_inp_reader(lid, run.n_embd), run.n_embd);
    }
    return n_diff;
}

static void enable_layer_inputs(const batch_order_run & run) {
    for (const uint32_t lid : run.layers) {
        llama_set_embeddings_layer_inp(run.ctx, lid, true);
        llama_set_embeddings_layer_inp(run.ref, lid, true);
    }
}

// one decode in both contexts; the logits are read before the layer inputs, as a speculative step reads them
static case_result check_order_step(const batch_order_run & run, llama_pos p0, int32_t n, batch_outputs outputs, const char * what) {
    CTX_REQUIRE(decode_in_order(run.ctx, run.n_vocab, run.order, p0, n, outputs) &&
                decode_in_order(run.ref, run.n_vocab, BATCH_ORDER_ASC, p0, n, outputs),
                string_format("the %s decode failed", what));
    const int logit_diffs = count_row_diffs(run, n, outputs, logits_reader(), run.n_vocab);
    const int layer_diffs = count_layer_inp_diffs(run, n);
    CTX_REQUIRE(logit_diffs == 0 && layer_diffs == 0,
                string_format("%s in order %s: %d logit rows and %d layer input rows differ from the ascending batch", what,
                              order_str(run.order).c_str(), logit_diffs, layer_diffs));
    return case_result::pass();
}

static std::vector<uint32_t> batch_order_layers(const llama_model * model) {
    char arch_name[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch_name, sizeof(arch_name));
    const llm_arch arch = llama_arch_from_string(arch_name);
    if (arch != LLM_ARCH_LLAMA && arch != LLM_ARCH_QWEN35) {
        return {};
    }
    const uint32_t n_layer = llama_model_n_layer(model);
    return n_layer > 1 ? std::vector<uint32_t>{ 0, n_layer - 1 } : std::vector<uint32_t>{ 0 };
}

// without memory the batch runs as one ubatch in batch order, so the attention sums its keys in that order; the CPU
// backend skips the masked keys and keeps the bits, GPU backends round by key position
static bool batch_order_exact(const model_run & mr, llama_context * ctx) {
    return llama_get_memory(ctx) != nullptr || cpu_only(mr.model);
}

static case_result check_batch_order(model_run & mr, const std::vector<llama_seq_id> & order) {
    ctx_opts opts;
    opts.n_seq_max  = BATCH_ORDER_N_SEQ;
    opts.n_ctx      = BATCH_ORDER_N_SEQ * BATCH_ORDER_N_CTX;
    opts.kv_unified = 0;
    auto ctx = mr.ctx(opts);
    auto ref = mr.ctx(opts);
    CTX_REQUIRE(ctx && ref, "failed to create the contexts");

    const batch_order_run run = { ctx.get(), ref.get(), order, llama_vocab_n_tokens(llama_model_get_vocab(mr.model)),
                                  (size_t) llama_model_n_embd(mr.model), batch_order_layers(mr.model),
                                  batch_order_exact(mr, ctx.get()) };
    enable_layer_inputs(run);

    case_result res = check_order_step(run, 0, BATCH_ORDER_N_PROMPT, batch_outputs::NONE, "prompt without outputs");
    if (res.status == test_status::PASS) {
        res = check_order_step(run, BATCH_ORDER_N_PROMPT, BATCH_ORDER_N_STEP, batch_outputs::ALL, "step with every row an output");
    }
    if (res.status == test_status::PASS) {
        res = check_order_step(run, BATCH_ORDER_N_PROMPT + BATCH_ORDER_N_STEP, BATCH_ORDER_N_STEP, batch_outputs::LAST,
                               "step with each seq's last row an output");
    }
    if (res.status == test_status::PASS) {
        res = check_order_step(run, BATCH_ORDER_N_PROMPT + 2 * BATCH_ORDER_N_STEP, BATCH_ORDER_N_STEP,
                               batch_outputs::LAST_OF_PAIR, "step with the last rows of seqs 1 and 2 the outputs");
    }
    return res;
}

static case_result check_batch_orders(model_run & mr) {
    for (const auto & order : BATCH_ORDER_PERMS) {
        if (case_result res = check_batch_order(mr, order); res.status != test_status::PASS) {
            return res;
        }
    }
    return case_result::pass();
}

struct case_batch_order : ctx_test {
    const char * name() const override { return "batch_order"; }

    const char * description() const override {
        return "seqs out of id order in a batch give the logits and layer input rows of the ascending batch by batch index, "
               "bit for bit (within the NMSE threshold without memory on a GPU backend)";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the batches are multi-seq graphs";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        return check_batch_orders(mr);
    }
};

static llama_context_ptr batch_order_sampling_context(model_run & mr, std::vector<llama_sampler_seq_config> & configs) {
    auto params = common_context_params_to_llama(mr.params);
    params.n_ctx                 = BATCH_ORDER_N_SEQ * BATCH_ORDER_N_CTX;
    params.n_seq_max             = BATCH_ORDER_N_SEQ;
    params.kv_unified            = false;
    params.n_outputs_max         = BATCH_ORDER_N_SEQ;
    params.n_outputs_max_per_seq = 1;
    params.samplers              = configs.data();
    params.n_samplers            = configs.size();
    return init_ctx(mr.model, params, 0);
}

static bool sampled_floats_equal(const float * a, uint32_t n_a, const float * b, uint32_t n_b) {
    return n_a == n_b && (n_a == 0 || (a && b && std::memcmp(a, b, n_a * sizeof(float)) == 0));
}

static bool sampled_row_equal(llama_context * ctx, int32_t i, llama_context * ref, int32_t j) {
    return llama_get_sampled_token_ith(ctx, i) != LLAMA_TOKEN_NULL &&
           llama_get_sampled_token_ith(ctx, i) == llama_get_sampled_token_ith(ref, j) &&
           sampled_floats_equal(llama_get_sampled_logits_ith(ctx, i), llama_get_sampled_logits_count_ith(ctx, i),
                                llama_get_sampled_logits_ith(ref, j), llama_get_sampled_logits_count_ith(ref, j)) &&
           sampled_floats_equal(llama_get_sampled_probs_ith(ctx, i), llama_get_sampled_probs_count_ith(ctx, i),
                                llama_get_sampled_probs_ith(ref, j), llama_get_sampled_probs_count_ith(ref, j));
}

// the seqs whose last-row sample differs between the contexts, read by batch index
static int count_sample_diffs(const batch_order_run & run, int32_t n) {
    int n_diff = 0;
    for (const llama_seq_id s : BATCH_ORDER_ASC) {
        n_diff += !sampled_row_equal(run.ctx, order_index(run.order, s, n - 1, n), run.ref, order_index(BATCH_ORDER_ASC, s, n - 1, n));
    }
    return n_diff;
}

static case_result check_sampled_step(const batch_order_run & run, llama_pos p0, int32_t n) {
    CTX_REQUIRE(decode_in_order(run.ctx, run.n_vocab, run.order, p0, n, batch_outputs::LAST) &&
                decode_in_order(run.ref, run.n_vocab, BATCH_ORDER_ASC, p0, n, batch_outputs::LAST),
                "the backend sampling decode failed");
    const int n_diff = count_sample_diffs(run, n);
    CTX_REQUIRE(n_diff == 0, string_format("in order %s at pos %d: %d seqs sampled differently from the ascending batch",
                                          order_str(run.order).c_str(), p0, n_diff));
    return case_result::pass();
}

static std::vector<llama_sampler_seq_config> greedy_seq_configs(std::vector<llama_sampler_ptr> & samplers) {
    std::vector<llama_sampler_seq_config> configs;
    for (const llama_seq_id s : BATCH_ORDER_ASC) {
        samplers.push_back(slot_sampler(true));
        configs.push_back({ s, samplers.back().get() });
    }
    return configs;
}

static case_result check_sampled_order(model_run & mr, const std::vector<llama_seq_id> & order) {
    std::vector<llama_sampler_ptr> samplers;
    std::vector<llama_sampler_ptr> samplers_ref;
    std::vector<llama_sampler_seq_config> configs     = greedy_seq_configs(samplers);
    std::vector<llama_sampler_seq_config> configs_ref = greedy_seq_configs(samplers_ref);
    auto ctx = batch_order_sampling_context(mr, configs);
    auto ref = batch_order_sampling_context(mr, configs_ref);
    CTX_REQUIRE(ctx && ref, "failed to create the backend sampling contexts");

    const batch_order_run run = { ctx.get(), ref.get(), order, llama_vocab_n_tokens(llama_model_get_vocab(mr.model)), 0, {} };
    case_result res = check_sampled_step(run, 0, BATCH_ORDER_N_PROMPT);
    return res.status == test_status::PASS ? check_sampled_step(run, BATCH_ORDER_N_PROMPT, BATCH_ORDER_N_STEP) : res;
}

static case_result check_sampled_orders(model_run & mr) {
    for (const auto & order : BATCH_ORDER_PERMS) {
        if (case_result res = check_sampled_order(mr, order); res.status != test_status::PASS) {
            return res;
        }
    }
    return case_result::pass();
}

struct case_batch_order_sampler : ctx_test {
    const char * name() const override { return "batch_order_sampler"; }

    const char * description() const override {
        return "seqs out of id order in a batch give the backend sampled rows of the ascending batch, by batch index";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        return llama_arch_from_string(arch_name) == LLM_ARCH_LLAMA ? "" : "requires the Llama fixture";
    }

    case_result run(model_run & mr) const override {
        return check_sampled_orders(mr);
    }
};

std::vector<ctx_test_ptr> make_kv_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_state_write_at_noncausal>());
    cases.push_back(std::make_unique<case_bounded_pending>(false));
    cases.push_back(std::make_unique<case_bounded_pending>(true));
    cases.push_back(std::make_unique<case_baseline>());
    cases.push_back(std::make_unique<case_seq_rm_isolated>());
    cases.push_back(std::make_unique<case_state_load>());
    cases.push_back(std::make_unique<case_seq_cp>(false));
    cases.push_back(std::make_unique<case_seq_cp>(true));
    cases.push_back(std::make_unique<case_seq_cp_scatter>(false));
    cases.push_back(std::make_unique<case_seq_cp_scatter>(true));
    cases.push_back(std::make_unique<case_state_after_seq_cp>());
    cases.push_back(std::make_unique<case_state_load_after_seq_cp>());
    cases.push_back(std::make_unique<case_state_after_shift>());
    cases.push_back(std::make_unique<case_state_roundtrip>());
    cases.push_back(std::make_unique<case_state_partial_size>());
    cases.push_back(std::make_unique<case_tail_restore>());
    cases.push_back(std::make_unique<case_spec_restore>(LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
    cases.push_back(std::make_unique<case_spec_restore>(tail_flags));
    cases.push_back(std::make_unique<case_state_restore_failure>());
    cases.push_back(std::make_unique<case_state_restore_failure_part>());
    cases.push_back(std::make_unique<case_state_rotation>());
    cases.push_back(std::make_unique<case_state_restore_fragmented>());
    cases.push_back(std::make_unique<case_noalloc>());
    cases.push_back(std::make_unique<case_comp_padding>());
    cases.push_back(std::make_unique<case_graph_slot_sampler>());
    cases.push_back(std::make_unique<case_graph_slots_dsv4>(false));
    cases.push_back(std::make_unique<case_graph_slots_dsv4>(true));
    cases.push_back(std::make_unique<case_state_stream_count>());
    cases.push_back(std::make_unique<case_state_seq_max>());
    cases.push_back(std::make_unique<case_graph_slots>());
    cases.push_back(std::make_unique<case_graph_slot_prewarm>());
    cases.push_back(std::make_unique<case_graph_slots_warm>());
    cases.push_back(std::make_unique<case_graph_slot_prewarm_wide_verify>());
    cases.push_back(std::make_unique<case_graph_slot_prewarm_equal_pos>());
    cases.push_back(std::make_unique<case_graph_slot_prewarm_after_prompt>());
    cases.push_back(std::make_unique<case_graph_slots_seqs>());
    cases.push_back(std::make_unique<case_batch_order>());
    cases.push_back(std::make_unique<case_batch_order_sampler>());
    cases.push_back(std::make_unique<case_graph_slot_width_limit>());
    cases.push_back(std::make_unique<case_state_write_at_window>());
    cases.push_back(std::make_unique<case_state_restore_history>(false));
    cases.push_back(std::make_unique<case_state_restore_history>(true));

    return cases;
}
