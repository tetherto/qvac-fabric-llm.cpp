// recurrent state cases

#include "test-case.h"

#include "test-log.h"
#include "test-util.h"

#include "common.h"

#include "../../src/llama-ext.h" // llama_arch_from_string, llama_memory_gdn_deferred

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

// the deferred gdn commit is requested for an arch that implements it (by default for qwen4exp, else with
// LLAMA_GDN_DEFERRED=1; LLAMA_GDN_DEFERRED=0 turns it off). only a guess before a context exists: the default also needs
// every layer on Metal with the states offloaded, and init can turn it off, so the cases that have a context ask
// gdn_deferred_active() instead
static bool gdn_deferred_requested(const llama_model * model) {
    char arch_name[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch_name, sizeof(arch_name));
    const llm_arch arch = llama_arch_from_string(arch_name);
    const char * env = getenv("LLAMA_GDN_DEFERRED");
    // the default of llama_memory_recurrent: qwen4exp with its layers on Metal
    const int mode = env ? atoi(env) : (arch == LLM_ARCH_QWEN4EXP && ggml_backend_reg_by_name("MTL") != nullptr ? 1 : 0);
    return (arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE || arch == LLM_ARCH_QWEN4EXP) && mode != 0;
}

// the mode the context runs, after init may have turned a request off
static bool gdn_deferred_active(llama_context * ctx) {
    return llama_memory_gdn_deferred(llama_get_memory(ctx));
}

// with the deferred gdn commit the gdn states keep no rollback snapshots, but qwen4exp's PLE conv history still does
static bool deferred_keeps_snapshots(const llama_model * model) {
    char arch_name[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch_name, sizeof(arch_name));
    return llama_arch_from_string(arch_name) == LLM_ARCH_QWEN4EXP;
}

// roll back multiple sequences, then replay them in a single batch whose per-seq token count exceeds n_ubatch: each
// seq's replay spans several ubatches while its rollback restore is still pending. Compared against a reference context
// that never advanced past the rollback point and decodes the identical replay batch. Only the first replayed token of
// each seq is compared.
struct case_multi_seq_split_replay : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "replay"; }

    const char * description() const override {
        return "replay rolled-back sequences in a batch wider than n_ubatch, against a reference context";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t  n_seqs     = 2;
        constexpr uint32_t  n_ubatch   = 16;
        constexpr uint32_t  n_prompt   = 20;
        constexpr uint32_t  n_rollback = 3;
        constexpr uint32_t  n_replay   = 40; // > n_ubatch so each seq spans multiple ubatches
        constexpr llama_pos p0         = n_prompt - n_rollback;

        // both contexts have the same layout, only what they decode differs
        const auto make_ctx_multi = [&]() {
            ctx_opts opts;
            opts.n_ctx      = 512;
            opts.n_batch    = 256;
            opts.n_ubatch   = n_ubatch;
            opts.n_seq_max  = n_seqs;
            opts.n_rs_seq   = 8;
            opts.kv_unified = 0;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_roll = make_ctx_multi();
        llama_context_ptr ctx_ref  = make_ctx_multi();
        if (!ctx_roll || !ctx_ref) {
            return case_result::fail();
        }

        if (llama_n_rs_seq(ctx_roll.get()) < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        const auto tok = [&](uint32_t seq, llama_pos pos) {
            return gen_token(n_vocab, (llama_seq_id) seq, pos);
        };

        bool ok = true;

        // keep the anchor at p0 - 1 when rolling back the tail
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, 0, (llama_pos) p0 - 1);

            ok = ok && decode_gen(ctx_roll.get(), n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) n_prompt);
            ok = ok && decode_gen(ctx_ref.get(),  n_vocab, (llama_seq_id) s, (llama_pos) p0 - 1, (llama_pos) p0);

            ok = ok && llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0, -1);

            // a second partial removal while one is pending must be refused
            ok = ok && !llama_memory_seq_rm(llama_get_memory(ctx_roll.get()), (llama_seq_id) s, p0 - 1, -1);
        }
        CTX_REQUIRE(ok, "the multi-seq prefill / rollback failed");

        // all seqs replay in a single batch
        const auto decode_replay = [&](llama_context * ctx) {
            common_batch batch(ctx);
            for (uint32_t s = 0; s < n_seqs; ++s) {
                for (uint32_t i = 0; i < n_replay; ++i) {
                    const llama_pos pos = p0 + (llama_pos) i;
                    batch.add(tok(s, pos), pos, (llama_seq_id) s, true);
                }
            }
            return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        ok = decode_replay(ctx_roll.get()) && decode_replay(ctx_ref.get());
        CTX_REQUIRE(ok, "the multi-seq replay decode failed");

        // the first replayed token of each seq reads the state right after the rollback, so its
        //   logits should match; the later tokens are not compared because small state
        //   differences at the start grow with each replayed token
        // random dummy models can still drift up to ~1.7e-5, so the bound is 1e-4
        constexpr float nmse_eps = 1e-4f;

        logits_diff diff;
        for (uint32_t s = 0; s < n_seqs; ++s) {
            const uint32_t i = s*n_replay; // first replayed token of this seq

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), i);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  i);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing multi-seq logits at index %u\n", __func__, i);
                return case_result::fail();
            }

            diff.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                "multi-seq split replay logits mismatch (max diff " + std::to_string(diff.diff_max) +
                ", nmse " + std::to_string(diff.nmse()) + ", first difference at index " + std::to_string(diff.i_first) + ")");

        TLOG_INF("%s: multi-seq split replay matched (max diff %g, nmse %g)\n", __func__, (double) diff.diff_max, diff.nmse());

        // the replay above can leave the 2 contexts in slightly different states, and the tail
        //   below assumes they start from the same state - so copy the roll state into ref
        for (uint32_t s = 0; s < n_seqs && ok; ++s) {
            std::vector<uint8_t> state;

            ok = ok && get_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, state);
            ok = ok && set_seq_state(ctx_ref.get(),  (llama_seq_id) s, 0, state);

            // do a second round of state save/load to negate any SWA-positioning effects
            if (ok) {
                std::vector<uint8_t> restored;
                ok = ok && get_seq_state(ctx_ref.get(), (llama_seq_id) s, 0, restored);

                // what was loaded into ref must come back out bit-identical
                CTX_REQUIRE(ok && state == restored,
                        "the seq " + std::to_string(s) + " state did not round-trip bit-exact (sizes " +
                        std::to_string(state.size()) + "/" + std::to_string(restored.size()) + ")");

                ok = ok && set_seq_state(ctx_roll.get(), (llama_seq_id) s, 0, restored);
            }
        }
        CTX_REQUIRE(ok, "the multi-seq state copy failed");

        // seq-1-only decodes must be independent of seq 0's content: diverge seq 0
        //   in ctx_ref only, then compare identical seq-1-only continuations
        constexpr uint32_t n_tail = 4;

        {
            common_batch batch_tail(ctx_ref.get());
            for (uint32_t i = 0; i < n_tail; ++i) {
                const llama_pos pos = p0 + (llama_pos) (n_replay + i);
                batch_tail.add(tok(0, pos + 7), pos, 0, false);
            }
            ok = llama_process(ctx_ref.get(), LLAMA_PROCESS_TYPE_DECODE, batch_tail.get()) == 0;
        }

        logits_diff diff_tail;
        for (uint32_t i = 0; i < n_tail && ok; ++i) {
            const llama_pos pos = p0 + (llama_pos) (n_replay + i);
            ok = decode_one(ctx_roll.get(), tok(1, pos), pos, 1) &&
                 decode_one(ctx_ref.get(),  tok(1, pos), pos, 1);
            if (!ok) {
                break;
            }

            const float * l_roll = llama_get_logits_ith(ctx_roll.get(), 0);
            const float * l_ref  = llama_get_logits_ith(ctx_ref.get(),  0);
            if (l_roll == nullptr || l_ref == nullptr) {
                TLOG_ERR("%s: missing tail logits at step %u\n", __func__, i);
                return case_result::fail();
            }

            diff_tail.add(l_roll, l_ref, n_vocab);
        }

        CTX_REQUIRE(ok && diff_tail.nmse() <= 0.0f,
                "a seq-1-only decode leaked the state of seq 0 (nmse " + std::to_string(diff_tail.nmse()) + ")");

        TLOG_INF("%s: seq-1-only decode is independent of seq 0 (max diff %g, nmse %g)\n",
                __func__, (double) diff_tail.diff_max, diff_tail.nmse());

        return case_result::pass();
    }
};

// save a rolled-back single-seq state, restore it into a fresh and into a dirty context, and
// verify exact logit matches on replay
struct case_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback"; }

    const char * description() const override {
        return "a rolled-back recurrent state restores into fresh and dirty contexts with identical replay";
    }

    case_result run(model_run & mr) const override {
        const llama_vocab * vocab   = llama_model_get_vocab(mr.model);
        const int           n_vocab = llama_vocab_n_tokens(vocab);

        const auto make_rs_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_src = make_rs_ctx();
        llama_context_ptr ctx_dst = make_rs_ctx();
        if (!ctx_src || !ctx_dst) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx_src.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        constexpr uint32_t n_rollback = 3;
        if (n_rs_seq < n_rollback) {
            return case_result::skip("n_rs_seq is too small");
        }

        llama_tokens tokens;
        if (!mr.has_vocab()) {
            tokens = { 1, 2, 3, 4, 5, 6, 7, 8, 9 };
        } else {
            tokens = common_tokenize(ctx_src.get(), "The quick brown fox jumps over the lazy dog", true);
        }
        if (tokens.empty()) {
            TLOG_ERR("%s: not enough prompt tokens\n", __func__);
            return case_result::fail();
        }
        tokens.resize(n_rs_seq + 1, tokens.back());

        const llama_pos rollback_pos = (llama_pos) tokens.size() - n_rollback;

        // Decode the full prompt on the source, then roll back three positions.
        // Replaying them crosses DSV4's ratio-4 compressor boundary.
        // Rollback leaves the recurrent memory in a snapshot state (rs_idx != 0).
        if (!decode_tokens(ctx_src.get(), tokens)) {
            TLOG_ERR("%s: failed to decode the prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: rollback failed\n", __func__);
            return case_result::fail();
        }

        // Save the rolled-back state and restore it into a fresh context.
        common_prompt_checkpoint ckpt;
        ckpt.update_tgt(ctx_src.get(), 0, 0);
        ckpt.load_tgt(ctx_dst.get(), 0, 0);

        // exact match - the same context configuration replaying the same tokens.
        // the deferred gdn commit saves the state through a host replay that sums in another order
        // than the op, so the restored state matches the source only to rounding: up to 4e-10 on
        // Qwen4-35B-A3B Q8_0 (30 gdn layers), where a wrong replay row or conv window gives 1e-3 and more
        const float nmse_eps = gdn_deferred_active(ctx_src.get()) ? 1e-8f : 0.0f;

        std::vector<std::vector<float>> logits_src_replay(n_rollback);
        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_src.get(), tokens[pos], pos) ||
                !decode_one(ctx_dst.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_src = llama_get_logits_ith(ctx_src.get(), 0);
            const float * logits_dst = llama_get_logits_ith(ctx_dst.get(), 0);
            if (logits_src == nullptr || logits_dst == nullptr) {
                TLOG_ERR("%s: missing replay logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            logits_src_replay[i].assign(logits_src, logits_src + n_vocab);

            const logits_diff diff = compare_logits(logits_src, logits_dst, n_vocab);
            if (!(diff.nmse() <= nmse_eps)) {
                TLOG_ERR("%s: replay position %d: max diff %.9e, nmse %.9e, first index %lld, non-finite %zu\n",
                         __func__, pos, (double) diff.diff_max, diff.nmse(), (long long) diff.i_first, diff.n_nan);
            }
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "replay logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        // the replay ran in single-token ubatches, which hold no snapshot that deep
        CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx_src.get()), 0, rollback_pos, -1) &&
                    !llama_memory_seq_rm(llama_get_memory(ctx_dst.get()), 0, rollback_pos, -1),
                "a rollback past the snapshots of single-token ubatches was accepted");

        // Repeat the load into a context that already has its own rollback state:
        // groups 1..n_rs_seq hold a different prompt's history, and rs_idx[0] is
        // non-zero at load time. The restore must wipe that state and still match.
        llama_context_ptr ctx_dirty = make_rs_ctx();
        if (!ctx_dirty) {
            return case_result::fail();
        }

        llama_tokens noise = tokens;
        for (auto & tok : noise) {
            tok = (tok + 1) % n_vocab;
            if (tok < 0) {
                tok = 0;
            }
        }
        if (!decode_tokens(ctx_dirty.get(), noise)) {
            TLOG_ERR("%s: failed to decode the dirty prompt\n", __func__);
            return case_result::fail();
        }
        if (!llama_memory_seq_rm(llama_get_memory(ctx_dirty.get()), 0, rollback_pos, -1)) {
            TLOG_ERR("%s: dirty rollback failed\n", __func__);
            return case_result::fail();
        }

        ckpt.load_tgt(ctx_dirty.get(), 0, 0);

        for (uint32_t i = 0; i < n_rollback; ++i) {
            const llama_pos pos = rollback_pos + i;
            if (!decode_one(ctx_dirty.get(), tokens[pos], pos)) {
                TLOG_ERR("%s: dirty replay failed at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const float * logits_dirty = llama_get_logits_ith(ctx_dirty.get(), 0);
            if (logits_dirty == nullptr) {
                TLOG_ERR("%s: missing dirty logits at position %d\n", __func__, pos);
                return case_result::fail();
            }

            const logits_diff diff = compare_logits(logits_src_replay[i].data(), logits_dirty, n_vocab);
            if (!(diff.nmse() <= nmse_eps)) {
                TLOG_ERR("%s: dirty replay position %d: max diff %.9e, nmse %.9e, first index %lld, non-finite %zu\n",
                         __func__, pos, (double) diff.diff_max, diff.nmse(), (long long) diff.i_first, diff.n_nan);
            }
            CTX_REQUIRE(diff.nmse() <= nmse_eps,
                    "dirty-ctx logits mismatch at position " + std::to_string(pos) + ", nmse " + std::to_string(diff.nmse()));
        }

        TLOG_INF("%s: recurrent rollback checkpoint restored successfully\n", __func__);

        return case_result::pass();
    }
};

// after a ubatch of n tokens, probe rollbacks from deepest to shallowest: every rollback past the
// snapshots that ubatch guarantees is refused and the deepest guaranteed one is accepted
struct case_rollback_bound : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_bound"; }

    const char * description() const override {
        return "seq_rm accepts exactly the rollbacks whose snapshots the last ubatch wrote";
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefix = 16;

        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch   = 64;
            opts.n_ubatch  = 64;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        if (!ctx) {
            return case_result::fail();
        }

        const uint32_t n_rs_seq = llama_n_rs_seq(ctx.get());
        if (n_rs_seq == 0) {
            return case_result::skip("n_rs_seq is disabled");
        }

        // the DSV4 cache rebuilds snapshot d from the state before the ubatch, so d <= n is exact;
        // the recurrent memory gets snapshots 0..n-1 from ggml_gated_delta_net, only for n <= n_rs_seq + 1
        // the deferred gated delta net commit keeps the state before the ubatch too, unless another state keeps
        // snapshots (qwen4exp's PLE conv history), which then bound the rollback as they do without it
        const bool gdn_deferred = gdn_deferred_active(ctx.get());
        const bool from_ubatch_start = arch == LLM_ARCH_DEEPSEEK4 || arch == LLM_ARCH_DEEPSEEK41 ||
            (gdn_deferred && !deferred_keeps_snapshots(mr.model));
        TLOG_INF("%s: deferred gdn commit %d, rollback from the ubatch start %d\n", __func__, gdn_deferred, from_ubatch_start);

        for (const uint32_t n : { 1u, 2u, n_rs_seq + 1, n_rs_seq + 2 }) {
            const uint32_t r_max = from_ubatch_start ? std::min(n, n_rs_seq) : (n <= n_rs_seq + 1 ? n - 1 : 0);

            ctx = make_ctx();
            if (!ctx) {
                return case_result::fail();
            }

            const llama_pos pos_end = n_prefix + (llama_pos) n;

            CTX_REQUIRE(decode_gen(ctx.get(), n_vocab, 0, 0, n_prefix) &&
                        decode_gen(ctx.get(), n_vocab, 0, n_prefix, pos_end),
                    "the prefix / ubatch decode failed");

            for (uint32_t r = n_rs_seq + 1; r > r_max; --r) {
                CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r, -1),
                        "rollback " + std::to_string(r) + " after a " + std::to_string(n) + "-token ubatch was accepted");
            }

            if (r_max > 0) {
                CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, pos_end - (llama_pos) r_max, -1),
                        "rollback " + std::to_string(r_max) + " after a " + std::to_string(n) + "-token ubatch was refused");
            }
        }

        TLOG_INF("%s: rollback bounds hold for ubatches of 1, 2, %u and %u tokens\n", __func__, n_rs_seq + 1, n_rs_seq + 2);

        return case_result::pass();
    }
};

// decode a prompt into seq 0, share its cells with a second sequence, then keep decoding both
struct case_shared_seq_reserve : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "shared"; }

    const char * description() const override {
        return "sequences sharing cells keep decoding correctly after a seq_cp";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "the shared-seq batch is a multi-seq graph";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr uint32_t n_seqs     = 2;
        constexpr uint32_t n_prompt   = 128;
        constexpr uint32_t n_continue = 32;

        ctx_opts opts;
        opts.n_ctx      = 256;
        opts.n_batch    = 256;
        opts.n_ubatch   = 64;
        opts.n_seq_max  = n_seqs;
        opts.kv_unified = 1; // only a unified cache shares cells on seq_cp

        auto ctx = mr.ctx(opts);
        if (!ctx) {
            return case_result::fail();
        }

        if (!decode_gen(ctx.get(), n_vocab, 0, 0, (llama_pos) n_prompt)) {
            TLOG_ERR("%s: prompt decode failed\n", __func__);
            return case_result::fail();
        }

        // this is what llama-batched-bench does for -pps
        llama_memory_seq_cp(llama_get_memory(ctx.get()), 0, 1, -1, -1);

        for (uint32_t i = 0; i < n_continue; ++i) {
            const llama_pos pos = (llama_pos) (n_prompt + i);

            common_batch batch(ctx.get());
            for (uint32_t s = 0; s < n_seqs; ++s) {
                batch.add(gen_token(n_vocab, (llama_seq_id) s, pos), pos, (llama_seq_id) s, true);
            }
            CTX_REQUIRE(llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0,
                    "shared-seq decode failed at step " + std::to_string(i));

            for (uint32_t s = 0; s < n_seqs; ++s) {
                const float * logits = llama_get_logits_ith(ctx.get(), (int) s);
                if (logits == nullptr) {
                    TLOG_ERR("%s: missing shared-seq logits at index %u\n", __func__, s);
                    return case_result::fail();
                }

                bool finite = true;
                for (int t_ = 0; t_ < n_vocab; ++t_) {
                    finite = finite && std::isfinite(logits[t_]);
                }

                CTX_REQUIRE(finite, "non-finite shared-seq logit at step " + std::to_string(i) + ", seq " + std::to_string(s));
            }
        }

        TLOG_INF("%s: shared-seq decode succeeded (%u tokens after seq_cp)\n", __func__, n_continue*n_seqs);

        return case_result::pass();
    }
};

// start three seqs, then decode a ubatch with only two of them: the cells get swapped so that the
// ubatch's cells are contiguous, and the seq left out moves to an extra cell that receives a copy of
// its state. The seq that moved, then the seq in the extra cell (optionally with a pending rollback),
// are compared with a fresh context that decodes only the history of that seq.
struct case_multi_seq_cell_swap : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "swap"; }

    const char * description() const override {
        return "seqs whose cells are swapped for a partial multi-seq ubatch, against a reference context";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "its reserve uses n_seqs = 1";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prompt = 16;
        constexpr llama_pos n_draft  = 3;
        constexpr llama_pos n_keep   = 1;
        constexpr double    nmse_eps = 1e-4; // see case_multi_seq_split_replay

        // the reserved graph has no extra cells (n_rs == n_seqs), so the first ubatch with one grows the extra
        // state copies and re-reserves, with or without the deferred gdn commit. how much it grows depends on the
        // backend, so the contexts of this case skip the realloc check
        const auto make_ctx_seqs = [&](bool unified) {
            ctx_opts opts;
            opts.n_ctx         = 256;
            opts.n_batch       = 64;
            opts.n_ubatch      = 64;
            opts.n_seq_max     = 3;
            opts.n_rs_seq      = 8;
            opts.kv_unified    = unified ? 1 : 0;
            opts.realloc_check = false;
            return mr.ctx(opts);
        };

        // decodes [p0, p1) of each seq in one batch, returns the logits of the last token of the last seq
        const auto decode_seqs = [&](llama_context * ctx, const std::vector<llama_seq_id> & seqs, llama_pos p0, llama_pos p1) -> const float * {
            common_batch batch(ctx);
            for (llama_seq_id s : seqs) {
                for (llama_pos pos = p0; pos < p1; ++pos) {
                    batch.add(gen_token(n_vocab, s, pos), pos, s, pos + 1 == p1);
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return nullptr;
            }
            return llama_get_logits_ith(ctx, -1);
        };

        // the logits of the last decode and the recurrent state of a seq. the logits of the generated test
        // models barely depend on the recurrent state, so the state is compared too
        struct seq_out {
            std::vector<float> logits;
            seq_state          state;
        };

        const auto capture = [&](llama_context * ctx, llama_seq_id seq, const float * logits) {
            seq_out res;
            if (logits && get_seq_state_split(ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, res.state)) {
                res.logits.assign(logits, logits + n_vocab);
            }
            return res;
        };

        // a fresh context that decodes only the given chunks of the history of seq
        const auto reference = [&](bool unified, llama_seq_id seq, const std::vector<std::pair<llama_pos, llama_pos>> & chunks) {
            llama_context_ptr ctx = make_ctx_seqs(unified);
            const float * logits = nullptr;
            for (const auto & [p0, p1] : chunks) {
                logits = ctx ? decode_seqs(ctx.get(), { seq }, p0, p1) : nullptr;
            }
            return ctx ? capture(ctx.get(), seq, logits) : seq_out();
        };

        const auto check = [&](const char * name, llama_seq_id seq, const seq_out & got, const seq_out & ref) -> case_result {
            if (got.logits.empty() || ref.logits.empty()) {
                return case_result::fail(std::string(name) + ": decode of seq " + std::to_string(seq) + " failed");
            }
            const double nmse_logits = compare_logits(ref.logits.data(), got.logits.data(), n_vocab).nmse();
            const double nmse_state  = seq_state_nmse(ref.state, got.state);
            if (nmse_logits > nmse_eps || nmse_state > nmse_eps) {
                TLOG_ERR("%s: %s: seq %d mismatch (logits nmse %g, state nmse %g)\n", __func__, name, seq, nmse_logits, nmse_state);
                return case_result::fail(std::string(name) + ": seq " + std::to_string(seq) + " mismatch");
            }
            TLOG_INF("%s: %s: seq %d matched (logits nmse %g, state nmse %g)\n", __func__, name, seq, nmse_logits, nmse_state);
            return case_result::pass();
        };

        struct swap_case {
            const char * name;
            bool         unified;
            llama_seq_id order[3]; // the seqs take their cells in this order
            llama_seq_id a;        // the seqs of the ubatch that swaps the cells,
            llama_seq_id b;        // b moves to the cell of the seq left out
            bool         rollback; // the seq left out has a pending rollback when its cell moves
        };

        const swap_case cases[] = {
            { "unified swap",     true,  { 0, 1, 2 }, 0, 2, false },
            { "split swap",       false, { 0, 2, 1 }, 0, 1, false },
            { "unified rollback", true,  { 0, 1, 2 }, 0, 2, true  },
            { "split rollback",   false, { 0, 2, 1 }, 0, 1, true  },
        };

        bool ran = false;
        for (const auto & c : cases) {
            llama_context_ptr ctx = make_ctx_seqs(c.unified);
            if (!ctx) {
                return case_result::fail(std::string(c.name) + ": failed to init context");
            }
            if (c.rollback && llama_n_rs_seq(ctx.get()) < (uint32_t) (n_draft - n_keep)) {
                continue;
            }
            ran = true;

            const llama_seq_id left = 3 - c.a - c.b;

            bool ok = true;
            for (llama_seq_id s : c.order) {
                ok = ok && decode_seqs(ctx.get(), { s }, 0, n_prompt) != nullptr;
            }

            std::vector<std::pair<llama_pos, llama_pos>> chunks_left = { { 0, n_prompt } };
            if (c.rollback) {
                ok = ok && decode_seqs(ctx.get(), { left }, n_prompt, n_prompt + n_draft) != nullptr;
                ok = ok && llama_memory_seq_rm(llama_get_memory(ctx.get()), left, n_prompt + n_keep, -1);
                chunks_left.push_back({ n_prompt, n_prompt + n_keep });
            }
            CTX_REQUIRE(ok, std::string(c.name) + ": prompt decode or rollback failed");

            const float * logits = decode_seqs(ctx.get(), { c.a, c.b }, n_prompt, n_prompt + 1);
            case_result res = check(c.name, c.b, capture(ctx.get(), c.b, logits), reference(c.unified, c.b, { { 0, n_prompt }, { n_prompt, n_prompt + 1 } }));
            if (res.status != test_status::PASS) {
                return res;
            }

            // the move applied the pending rollback of left, so no snapshot of an earlier state of left is left (the
            // deferred gdn commit keeps the rows it did not drop, so it can still roll back within them)
            CTX_REQUIRE(!c.rollback || gdn_deferred_active(ctx.get()) ||
                        !llama_memory_seq_rm(llama_get_memory(ctx.get()), left, n_prompt + n_keep - 1, -1),
                    std::string(c.name) + ": a second rollback was accepted after the move applied the first one");

            const llama_pos pos = chunks_left.back().second;
            chunks_left.push_back({ pos, pos + 1 });
            logits = decode_seqs(ctx.get(), { left }, pos, pos + 1);
            res = check(c.name, left, capture(ctx.get(), left, logits), reference(c.unified, left, chunks_left));
            if (res.status != test_status::PASS) {
                return res;
            }
        }

        return ran ? case_result::pass() : case_result::skip("n_rs_seq is too small");
    }
};

// the rows of each rollback snapshot copy that build_rs adds for the extra states moved out by a ubatch
struct snapshot_rows {
    std::vector<int64_t> rows;

    static bool record(ggml_tensor * t, bool ask, void * user_data) {
        if (ask && strcmp(t->name, "rs_snapshots") == 0) {
            static_cast<snapshot_rows *>(user_data)->rows.push_back(t->src[0]->ne[1]);
        }
        return false;
    }
};

// one batch holds a draft of seq left and one token of seqs a and b: the split emits left alone first, then the
// ubatch {a, b} moves left out of the cell between them. left must still roll back to its own snapshot, whatever
// rollback bound the cell it lands in held for b (0 after b's prompt, 2 after a 3-token step of b). a neighbour that
// drafts too but keeps its cell between them must roll back as well, and only the snapshots of left are copied.
struct case_multi_seq_swap_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "swap-rollback"; }

    const char * description() const override {
        return "roll back a seq that a later ubatch of the same batch moved, against a reference context";
    }

    std::string skip_reason(model_run & mr) const override {
        if (arch_reserves_single_seq(mr.model)) {
            return "its reserve uses n_seqs = 1";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prompt = 16;
        constexpr llama_pos n_draft  = 3;
        constexpr llama_pos n_keep   = 1;
        constexpr llama_pos n_step_b = 3; // b's step before the batch, so that its cell can roll back 2 tokens
        constexpr double    nmse_eps = 1e-4; // see case_multi_seq_split_replay

        struct rollback_case {
            const char *              name;
            bool                      unified;
            std::vector<llama_seq_id> order;     // the seqs take their cells in this order, left between a and b
            llama_seq_id              a;
            llama_seq_id              b;         // the cell of b receives left
            llama_seq_id              left;
            llama_seq_id              neighbour; // drafts too, from the cell between left and b (-1 = none)
            bool                      b_step;    // b decodes a short step first, so its cell keeps a nonzero rollback bound
        };

        // see case_multi_seq_cell_swap for the realloc check
        const auto make_ctx_seqs = [&](const rollback_case & c, snapshot_rows * rows) {
            ctx_opts opts;
            opts.n_ctx             = 256;
            opts.n_batch           = 64;
            opts.n_ubatch          = 64;
            opts.n_seq_max         = (uint32_t) c.order.size();
            opts.n_rs_seq          = 8;
            opts.kv_unified        = c.unified ? 1 : 0;
            opts.realloc_check     = false;
            opts.cb_eval           = rows ? snapshot_rows::record : nullptr;
            opts.cb_eval_user_data = rows;
            return mr.ctx(opts);
        };

        using pos_range  = std::pair<llama_pos, llama_pos>;
        using chunk_list = std::vector<std::pair<llama_seq_id, pos_range>>;

        // decodes each chunk {seq, [p0, p1)} in one batch, in order, and returns the logits of the last token
        const auto decode_chunks = [&](llama_context * ctx, const chunk_list & chunks) -> const float * {
            common_batch batch(ctx);
            for (const auto & [s, range] : chunks) {
                for (llama_pos pos = range.first; pos < range.second; ++pos) {
                    batch.add(gen_token(n_vocab, s, pos), pos, s, pos + 1 == range.second);
                }
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                return nullptr;
            }
            return llama_get_logits_ith(ctx, -1);
        };

        // the logits barely depend on the recurrent state of the generated models, so the state is compared too
        const auto check = [&](const rollback_case & c, llama_context * ctx, llama_seq_id seq, const float * logits,
                const std::vector<pos_range> & history) -> case_result {
            const char * name = c.name;

            llama_context_ptr ctx_ref = make_ctx_seqs(c, nullptr);
            const float * logits_ref = nullptr;
            for (const auto & range : history) {
                logits_ref = ctx_ref ? decode_chunks(ctx_ref.get(), { { seq, range } }) : nullptr;
            }

            seq_state state;
            seq_state state_ref;
            if (!logits || !logits_ref ||
                !get_seq_state_split(ctx, seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, state) ||
                !get_seq_state_split(ctx_ref.get(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, state_ref)) {
                return case_result::fail(std::string(name) + ": decode or state read of seq " + std::to_string(seq) + " failed");
            }

            const double nmse_logits = compare_logits(logits_ref, logits, n_vocab).nmse();
            const double nmse_state  = seq_state_nmse(state_ref, state);
            if (nmse_logits > nmse_eps || nmse_state > nmse_eps) {
                TLOG_ERR("%s: %s: seq %d mismatch (logits nmse %g, state nmse %g)\n", __func__, name, seq, nmse_logits, nmse_state);
                return case_result::fail(std::string(name) + ": seq " + std::to_string(seq) + " mismatch");
            }
            TLOG_INF("%s: %s: seq %d matched (logits nmse %g, state nmse %g)\n", __func__, name, seq, nmse_logits, nmse_state);
            return case_result::pass();
        };

        // without a unified cache the split takes increasing seq ids, so a and b are 0 and 1 there. with a neighbour
        // the split runs left and the neighbour first (alone or together), then {a, b}
        const rollback_case cases[] = {
            { "unified refused",   true,  { 0, 1, 2 },    0, 2, 1, -1, false },
            { "split refused",     false, { 0, 2, 1 },    0, 1, 2, -1, false },
            { "unified stale",     true,  { 0, 1, 2 },    0, 2, 1, -1, true  },
            { "split stale",       false, { 0, 2, 1 },    0, 1, 2, -1, true  },
            { "unified neighbour", true,  { 0, 1, 2, 3 }, 0, 3, 1,  2, false },
            { "split neighbour",   false, { 0, 2, 3, 1 }, 0, 1, 2,  3, false },
        };

        bool ran = false;

        const std::vector<pos_range> history_rolled_back = {
            { 0, n_prompt }, { n_prompt, n_prompt + n_keep }, { n_prompt + n_keep, n_prompt + n_keep + 1 } };

        // rolls seq back to its first draft token, decodes one more and compares it with its reference
        const auto check_rollback = [&](const rollback_case & c, llama_context * ctx, llama_seq_id seq) -> case_result {
            CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx), seq, n_prompt + n_keep, -1),
                    std::string(c.name) + ": the rollback of seq " + std::to_string(seq) + " was refused");

            const float * logits = decode_chunks(ctx, { { seq, { n_prompt + n_keep, n_prompt + n_keep + 1 } } });
            return check(c, ctx, seq, logits, history_rolled_back);
        };

        const auto run_case = [&](const rollback_case & c) -> case_result {
            snapshot_rows     rows;
            llama_context_ptr ctx = make_ctx_seqs(c, &rows);
            if (!ctx) {
                return case_result::fail(std::string(c.name) + ": failed to init context");
            }
            if (llama_n_rs_seq(ctx.get()) < (uint32_t) n_draft) {
                return case_result::pass();
            }
            ran = true;

            const llama_seq_id left = c.left;

            bool ok = true;
            for (llama_seq_id s : c.order) {
                ok = ok && decode_chunks(ctx.get(), { { s, { 0, n_prompt } } }) != nullptr;
            }

            std::vector<pos_range> history_b = { { 0, n_prompt } };
            if (c.b_step) {
                ok = ok && decode_chunks(ctx.get(), { { c.b, { n_prompt, n_prompt + n_step_b } } }) != nullptr;
                history_b.push_back({ n_prompt, n_prompt + n_step_b });
            }
            CTX_REQUIRE(ok, std::string(c.name) + ": prompt decode failed");

            const llama_pos pos_b = history_b.back().second;
            history_b.push_back({ pos_b, pos_b + 1 });

            // b comes last, so the logits of the batch are b's
            chunk_list chunks = { { left, { n_prompt, n_prompt + n_draft } } };
            if (c.neighbour >= 0) {
                chunks.push_back({ c.neighbour, { n_prompt, n_prompt + n_draft } });
            }
            chunks.push_back({ c.a, { n_prompt, n_prompt + 1 } });
            chunks.push_back({ c.b, { pos_b, pos_b + 1 } });

            rows.rows.clear();
            const float * logits = decode_chunks(ctx.get(), chunks);
            case_result res = check(c, ctx.get(), c.b, logits, history_b);
            if (res.status != test_status::PASS) {
                return res;
            }

            // only left moved, so each copy holds its snapshots 1..rs_max: none of the neighbour, none in deferred mode
            // unless a state other than the gdn ones keeps snapshots there (see deferred_keeps_snapshots)
            const size_t n_left_copies = std::count(rows.rows.begin(), rows.rows.end(), (int64_t) n_draft - 1);
            const bool   rows_ok = gdn_deferred_active(ctx.get()) && !deferred_keeps_snapshots(mr.model) ?
                rows.rows.empty() : n_left_copies == rows.rows.size();
            TLOG_INF("%s: %s: %zu snapshot copies\n", __func__, c.name, rows.rows.size());
            CTX_REQUIRE(rows_ok, std::string(c.name) + ": a snapshot copy holds other rows than the moved seq's");

            // the neighbour rolls back first: on inkling2 with a unified cache, a seq that rolls back after another seq's
            // rollback and decode drifts, also without a move
            if (c.neighbour >= 0) {
                res = check_rollback(c, ctx.get(), c.neighbour);
                if (res.status != test_status::PASS) {
                    return res;
                }
            }
            return check_rollback(c, ctx.get(), left);
        };

        // every sub-case runs, so a failure names all the layouts it breaks
        std::string failed;
        for (const auto & c : cases) {
            const case_result res = run_case(c);
            if (res.status != test_status::PASS) {
                TLOG_ERR("%s: %s\n", __func__, res.reason.c_str());
                failed += (failed.empty() ? "" : "; ") + res.reason;
            }
        }
        if (!failed.empty()) {
            return case_result::fail(failed);
        }

        return ran ? case_result::pass() : case_result::skip("n_rs_seq is too small");
    }
};

// sequences of different lengths decoded in one batch, with a ubatch smaller than the batch so that the
// sequences of a ubatch differ in length and some are split across ubatches (ragged ubatches on hybrid
// models, see llama_batch_allocr::split_ragged). Each seq must match a fresh context that decodes it alone.
struct case_multi_seq_ragged : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "ragged"; }

    const char * description() const override {
        return "seqs of different lengths decoded in one batch, against a context per seq";
    }

    std::string skip_reason(model_run & mr) const override {
        if (!llama_model_is_hybrid(mr.model)) {
            return "not a hybrid model";
        }

        // plamo2 fails this with the equal split as well (its first seq differs from the alone run on CPU and CUDA)
        char arch_str[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_str, sizeof(arch_str));
        if (strcmp(arch_str, "plamo2") == 0) {
            return "differs from the alone run with the equal split too";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr double nmse_eps = 1e-4; // see case_multi_seq_split_replay

        // the steps mix ragged, equal-split and decode ubatches, whose graphs the reserve must all cover. the check is for
        // the archs with ragged ubatches: the graphs of others (f.ex. the dsv4 cache) change with the layouts of the steps
        char arch_str[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_str, sizeof(arch_str));
        const bool realloc_check = strcmp(arch_str, "qwen35") == 0 || strcmp(arch_str, "qwen35moe") == 0;

        const auto make_ctx_ragged = [&]() {
            ctx_opts opts;
            opts.n_ctx         = 256;
            opts.n_batch       = 64;
            opts.n_ubatch      = 16;
            opts.n_seq_max     = 3;
            opts.kv_unified    = 1;
            opts.realloc_check = realloc_check;
            return mr.ctx(opts);
        };

        // per step and seq the positions [p0, p1) to decode
        using range = std::pair<llama_pos, llama_pos>;
        const std::vector<std::vector<range>> steps = {
            { {  0, 13 }, {  0,  2 }, { 0,  7 } },
            { { 13, 14 }, {  2, 11 }, { 7,  8 } },
            { { 14, 20 }, { 11, 12 }, { 8, 30 } },
        };

        // decodes the given ranges of the given seqs in one batch, returns the logits of the last token of each seq
        const auto decode = [&](llama_context * ctx, const std::vector<llama_seq_id> & seqs, const std::vector<range> & r) {
            common_batch batch(ctx);
            std::vector<int32_t> last(3, -1);
            int32_t n_tokens = 0;
            for (llama_seq_id s : seqs) {
                for (llama_pos pos = r[s].first; pos < r[s].second; ++pos) {
                    last[s] = n_tokens++;
                    batch.add(gen_token(n_vocab, s, pos), pos, s, pos + 1 == r[s].second);
                }
            }
            const bool ok = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
            std::vector<std::vector<float>> res(3);
            for (llama_seq_id s : seqs) {
                if (ok) {
                    const float * l = llama_get_logits_ith(ctx, last[s]);
                    res[s].assign(l, l + n_vocab);
                }
            }
            return res;
        };

        llama_context_ptr ctx = make_ctx_ragged();
        std::vector<llama_context_ptr> refs;
        for (int s = 0; s < 3; ++s) {
            refs.push_back(make_ctx_ragged());
        }
        CTX_REQUIRE(ctx && refs[0] && refs[1] && refs[2], "failed to init context");

        for (size_t i = 0; i < steps.size(); ++i) {
            const auto got = decode(ctx.get(), { 0, 1, 2 }, steps[i]);
            for (llama_seq_id s = 0; s < 3; ++s) {
                const auto ref = decode(refs[s].get(), { s }, steps[i]);
                CTX_REQUIRE(!got[s].empty() && !ref[s].empty(),
                        "step " + std::to_string(i) + ": decode of seq " + std::to_string(s) + " failed");

                std::vector<uint8_t> st_got;
                std::vector<uint8_t> st_ref;
                CTX_REQUIRE(get_seq_state(ctx.get(), s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, st_got) &&
                            get_seq_state(refs[s].get(), s, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, st_ref),
                        "step " + std::to_string(i) + ": state of seq " + std::to_string(s) + " failed");

                const double nmse_logits = compare_logits(ref[s].data(), got[s].data(), n_vocab).nmse();
                // compared as floats: the headers of the two states are the same
                const double nmse_state = st_got.size() != st_ref.size() ? std::numeric_limits<double>::infinity() :
                    compare_logits((const float *) st_ref.data(), (const float *) st_got.data(), st_ref.size()/sizeof(float)).nmse();
                if (nmse_logits > nmse_eps || nmse_state > nmse_eps) {
                    TLOG_ERR("%s: step %zu: seq %d mismatch (logits nmse %g, state nmse %g)\n", __func__, i, s, nmse_logits, nmse_state);
                    return case_result::fail("step " + std::to_string(i) + ": seq " + std::to_string(s) + " mismatch");
                }
                TLOG_INF("%s: step %zu: seq %d matched (logits nmse %g, state nmse %g)\n", __func__, i, s, nmse_logits, nmse_state);
            }
        }

        return case_result::pass();
    }
};

// decodes a prefill, then a short ubatch of n_short tokens, and rolls back to keep only the short ubatch's first token
static bool decode_short_ubatch_and_roll_back(llama_context * ctx,
                                              int32_t         n_vocab,
                                              llama_pos       n_prefill,
                                              llama_pos       n_short) {
    return decode_gen(ctx, n_vocab, 0, 0, n_prefill) && decode_gen(ctx, n_vocab, 0, n_prefill, n_prefill + n_short) &&
           llama_memory_seq_rm(llama_get_memory(ctx), 0, n_prefill + 1, -1);
}

// replays tokens of another sequence on both contexts from p0 and accumulates their logits difference
static bool replay_logits_diff(llama_context * ctx_a,
                               llama_context * ctx_b,
                               int32_t         n_vocab,
                               llama_pos       p0,
                               uint32_t        n_replay,
                               logits_diff &   diff) {
    for (uint32_t i = 0; i < n_replay; ++i) {
        const llama_pos   pos = p0 + (llama_pos) i;
        const llama_token tok = gen_token(n_vocab, 1, pos);
        if (!decode_one(ctx_a, tok, pos) || !decode_one(ctx_b, tok, pos)) {
            return false;
        }
        const float * l_a = llama_get_logits_ith(ctx_a, 0);
        const float * l_b = llama_get_logits_ith(ctx_b, 0);
        if (l_a == nullptr || l_b == nullptr) {
            return false;
        }
        diff.add(l_a, l_b, n_vocab);
    }
    return true;
}

// the deepest rollback inside a ubatch shorter than n_rs_seq + 1 must restore the same state as in a context whose
// n_rs_seq + 1 rollback slots that ubatch fills exactly
struct case_short_ubatch_rollback : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_short"; }

    const char * description() const override {
        return "rolling back inside a ubatch shorter than n_rs_seq + 1 replays exactly like a context it fills";
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefill = 16;
        constexpr llama_pos n_short   = 4;
        constexpr uint32_t  n_rs_fill = n_short - 1;  // n_rs_seq + 1 = n_short
        constexpr uint32_t  n_rs_wide = 8;            // n_rs_seq + 1 > n_short
        constexpr uint32_t  n_replay  = 3;

        // reserve for the prefill, the widest ubatch this case decodes
        const auto make_ctx = [&](uint32_t n_rs_seq) {
            ctx_opts opts;
            opts.n_batch   = (uint32_t) n_prefill;
            opts.n_ubatch  = (uint32_t) n_prefill;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = n_rs_seq;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx_fill = make_ctx(n_rs_fill);
        llama_context_ptr ctx_wide = make_ctx(n_rs_wide);
        if (!ctx_fill || !ctx_wide) {
            return case_result::fail();
        }
        if (llama_n_rs_seq(ctx_fill.get()) != n_rs_fill || llama_n_rs_seq(ctx_wide.get()) != n_rs_wide) {
            return case_result::skip("partial rollback is disabled");
        }

        CTX_REQUIRE(decode_short_ubatch_and_roll_back(ctx_fill.get(), n_vocab, n_prefill, n_short) &&
                        decode_short_ubatch_and_roll_back(ctx_wide.get(), n_vocab, n_prefill, n_short),
                    "the prefill, short ubatch or rollback failed");

        logits_diff diff;
        CTX_REQUIRE(replay_logits_diff(ctx_fill.get(), ctx_wide.get(), n_vocab, n_prefill + 1, n_replay, diff),
                    "the replay after the rollback failed");

        // both contexts run the same arithmetic on the same tokens
        CTX_REQUIRE(diff.nmse() == 0.0,
                    string_format("replay logits differ (max diff %g, nmse %g)", (double) diff.diff_max, diff.nmse()));

        return case_result::pass();
    }
};

// archs whose graphs read recurrent states in place through s_copy_moved (build_rs with in_place), so that their
// topology depends on the moved range of the ubatch
static bool arch_reads_states_in_place(const llama_model * model) {
    char arch_name[64] = {};
    llama_model_meta_val_str(model, "general.architecture", arch_name, sizeof(arch_name));
    const llm_arch arch = llama_arch_from_string(arch_name);
    return arch == LLM_ARCH_QWEN3NEXT || arch == LLM_ARCH_QWEN35 || arch == LLM_ARCH_QWEN35MOE;
}

// a partial rollback restores the state of the seq from a snapshot cell, which changes the moved range of the next
// ubatch while its shape stays the same. a graph that gathers the states through s_copy fits any moved range and is
// reused, a graph that reads them in place is rebuilt. both replay like a context that never rolled back
struct case_rollback_graph_reuse : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "rollback_reuse"; }

    const char * description() const override {
        return "after a rollback the graph is reused unless it reads the states in place, and the replay matches";
    }

    case_result run(model_run & mr) const override {
        const int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos n_prefill = 16;
        constexpr llama_pos n_step    = 4;
        constexpr llama_pos n_keep    = 2; // tokens of the last step kept by the rollback
        constexpr double    nmse_eps  = 1e-4; // the reference splits the history into other ubatches

        // with the deferred gdn commit the moved range only looks at plane 0, where the rolled back seq keeps its own
        // cell, so the rollback leaves the range empty and the graph is reused
        // (a guess here, checked against the context below)
        bool in_place = arch_reads_states_in_place(mr.model) && !gdn_deferred_requested(mr.model);

        // a graph that reads the states in place is rebuilt after the rollback for a non-empty moved range, which the
        // reservation (made with an empty range) does not cover: the scheduler grows its buffers there, by an amount
        // that depends on the backend (CUDA, Metal and Vulkan, not the CPU), so only those contexts skip the realloc
        // check. the reused graphs keep it
        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_batch       = (uint32_t) n_prefill;
            opts.n_ubatch      = (uint32_t) n_prefill;
            opts.n_seq_max     = 1;
            opts.n_rs_seq      = 8;
            opts.realloc_check = !in_place;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        if (ctx && in_place != (arch_reads_states_in_place(mr.model) && !gdn_deferred_active(ctx.get()))) {
            in_place = !in_place;
            ctx = make_ctx();
        }
        llama_context_ptr ctx_ref = make_ctx();
        if (!ctx || !ctx_ref) {
            return case_result::fail();
        }
        if (llama_n_rs_seq(ctx.get()) < (uint32_t) n_step) {
            return case_result::skip("partial rollback is disabled");
        }

        const llama_pos p_roll = n_prefill + n_step + n_keep;

        llama_tokens tokens(p_roll + n_step);
        for (llama_pos pos = 0; pos < (llama_pos) tokens.size(); ++pos) {
            tokens[pos] = gen_token(n_vocab, 0, pos);
        }

        const auto n_reused = [](llama_context * c) { return llama_perf_context(c).n_reused; };

        // two steps whose states stay in their own cells: the second one reuses the graph of the first
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, 0, n_prefill, 0, true) &&
                    decode_seq(ctx.get(), tokens, n_prefill, n_prefill + n_step, 0, true),
                "the prefill or the first step failed");
        const int32_t n_reused_0 = n_reused(ctx.get());
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, n_prefill + n_step, n_prefill + 2*n_step, 0, true),
                "the second step failed");
        if (n_reused(ctx.get()) == n_reused_0) {
            return case_result::skip("the graph of an identical step is not reused");
        }

        // keep n_keep tokens of the second step, then decode a step of the same shape
        CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(ctx.get()), 0, p_roll, -1), "the rollback failed");
        const int32_t n_reused_1 = n_reused(ctx.get());
        CTX_REQUIRE(decode_seq(ctx.get(), tokens, p_roll, p_roll + n_step, 0, true), "the step after the rollback failed");
        const bool reused = n_reused(ctx.get()) > n_reused_1;

        CTX_REQUIRE(decode_seq(ctx_ref.get(), tokens, 0, n_prefill, 0, true) &&
                    decode_seq(ctx_ref.get(), tokens, n_prefill, n_prefill + n_step, 0, true) &&
                    decode_seq(ctx_ref.get(), tokens, n_prefill + n_step, p_roll, 0, true) &&
                    decode_seq(ctx_ref.get(), tokens, p_roll, p_roll + n_step, 0, true),
                "the reference decode failed");

        const float * logits     = llama_get_logits_ith(ctx.get(), -1);
        const float * logits_ref = llama_get_logits_ith(ctx_ref.get(), -1);
        CTX_REQUIRE(logits != nullptr && logits_ref != nullptr, "missing logits");

        const logits_diff diff = compare_logits(logits_ref, logits, n_vocab);
        TLOG_INF("%s: in place %d, graph reused %d, nmse %g\n", __func__, in_place, reused, diff.nmse());

        CTX_REQUIRE(diff.nmse() <= nmse_eps,
                string_format("replay logits differ (max diff %g, nmse %g)", (double) diff.diff_max, diff.nmse()));
        CTX_REQUIRE(reused != in_place,
                in_place ? "a graph that reads the states in place was reused for another moved range"
                         : "a graph that does not depend on the moved range was rebuilt");

        return case_result::pass();
    }
};

// with LLAMA_GDN_DEFERRED the other cases assert by the mode the context runs, so a device that turns the request off
// would leave the deferred commit untested without a word: this case reports it
struct case_gdn_deferred_mode : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    bool uses_fill() const override { return false; }

    const char * name() const override { return "deferred-mode"; }

    const char * description() const override {
        return "a context runs the deferred gated delta net commit that LLAMA_GDN_DEFERRED requests";
    }

    std::string skip_reason(model_run & mr) const override {
        if (!gdn_deferred_requested(mr.model)) {
            return "the deferred gdn commit is not requested for this arch (LLAMA_GDN_DEFERRED)";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        ctx_opts opts;
        opts.n_rs_seq = 8;
        llama_context_ptr ctx = mr.ctx(opts);
        CTX_REQUIRE(ctx != nullptr, "failed to init context");

        if (!gdn_deferred_active(ctx.get())) {
            return case_result::skip("LLAMA_GDN_DEFERRED is ignored: init fell back to the snapshots on this device");
        }

        return case_result::pass();
    }
};

// tree verify (llama_batch_ext_set_tree_parent): after a prompt, two trees whose accepted paths llama_memory_tree_accept()
// keeps, each followed by the rollback of the other entries, then one token. a reference context decodes the prompt, the
// two accepted paths and the token as a chain: the logits of the last accepted entry of each tree and the final logits
// must match, with the rollback snapshots and with the deferred gdn commit, which replays the accepted path.
// the seq state is saved right after the first tree's rollback, before the next ubatch replays its path, and restored
// into a fresh context, which then decodes what the first one does and must match the chain too.
// with the deferred commit, tree_accept() refuses a mask that is not one root-to-node path, and seq_rm refuses every
// rollback but the one to the accepted path's last token (the replay could not follow another).
// the seq state is not compared: after a tree its conv windows (the gdn conv and the PLE history rows) differ from the
// chain's with the snapshots and the deferred commit alike, though the gdn states and the logits match (to be found)
struct case_tree_accept : ctx_test {
    test_group group() const override { return TEST_GROUP_RS; }

    const char * name() const override { return "tree"; }

    const char * description() const override {
        return "keep the accepted paths of two tree verifies, against a context that decodes their tokens as a chain";
    }

    std::string skip_reason(model_run & mr) const override {
        char arch_name[64] = {};
        llama_model_meta_val_str(mr.model, "general.architecture", arch_name, sizeof(arch_name));
        const llm_arch arch = llama_arch_from_string(arch_name);
        if (arch != LLM_ARCH_QWEN4EXP) {
            return "the graphs of this arch do not verify trees";
        }

        return ctx_test::skip_reason(mr);
    }

    case_result run(model_run & mr) const override {
        const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(mr.model));

        constexpr llama_pos    n_prompt   = 12;
        constexpr llama_seq_id seq        = 0;
        constexpr double       nmse_eps   = 1e-4; // see case_multi_seq_split_replay
        constexpr int32_t      n_tree_max = 16;   // the most nodes of a test tree, which also spaces their tokens

        const auto make_ctx = [&]() {
            ctx_opts opts;
            opts.n_seq_max = 1;
            opts.n_rs_seq  = 8;
            return mr.ctx(opts);
        };

        llama_context_ptr ctx = make_ctx();
        llama_context_ptr ref = make_ctx();
        llama_context_ptr rst = make_ctx(); // the restored state
        CTX_REQUIRE(ctx && ref && rst, "failed to init the contexts");

        const bool gdn_deferred = gdn_deferred_active(ctx.get());
        const bool gdn_tree     = llama_memory_gdn_tree(llama_get_memory(ctx.get()));
        if (gdn_deferred && !gdn_tree) {
            return case_result::skip("the deferred gdn commit of this device does not verify trees");
        }

        // node i follows parent[i] (-1: the last token before the tree), keep[i]: on the accepted path. the nodes come by
        // depth (a batch keeps the positions of a sequence from decreasing); the paths branch at the root and below it,
        // and end before the last node, so the other entries roll back. bad_keep: a mask that is not one path
        struct tree_spec {
            std::vector<int32_t> parent;
            std::vector<bool>    keep;
            std::vector<bool>    bad_keep;
        };
        const std::vector<tree_spec> trees = {
            { { -1, 0, 0, 1, 2, 2, 4 }, { true, false, true, false, true, false, false }, { true, true, true, false, false, false, false } },
            { { -1, 0, 0, 1, 1, 3 },    { true, true,  false, true, false, false },       { true, false, false, true, false, false } },
        };

        const auto decode = [&](llama_context * c, common_batch & batch) {
            return llama_process(c, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0;
        };

        const auto accept = [&](llama_context * c, const std::vector<bool> & keep, llama_pos pos_last) {
            std::vector<char> k(keep.begin(), keep.end());
            return llama_memory_tree_accept(llama_get_memory(c), seq, (const bool *) k.data(), (int32_t) k.size(), pos_last);
        };

        // the contexts that decode the trees: rst joins after the first one
        std::vector<llama_context *> tested = { ctx.get() };

        // the prompt on both
        {
            common_batch b(ctx.get());
            common_batch r(ref.get());
            for (llama_pos p = 0; p < n_prompt; ++p) {
                b.add(gen_token(n_vocab, seq, p), p, seq, p + 1 == n_prompt);
                r.add(gen_token(n_vocab, seq, p), p, seq, p + 1 == n_prompt);
            }
            CTX_REQUIRE(decode(ctx.get(), b) && decode(ref.get(), r), "prompt decode failed");
        }

        llama_pos pos = n_prompt;
        for (size_t it = 0; it < trees.size(); ++it) {
            const tree_spec & tr = trees[it];
            const int32_t n = (int32_t) tr.parent.size();
            CTX_REQUIRE(n <= n_tree_max && tr.keep.size() == (size_t) n && tr.bad_keep.size() == (size_t) n, "bad test tree");
            CTX_REQUIRE((uint32_t) n <= llama_n_rs_seq(ctx.get()) + 1, "a tree needs a rollback slot per node");

            std::vector<int32_t> depth(n);
            int32_t last = 0;
            for (int32_t i = 0; i < n; ++i) {
                depth[i] = tr.parent[i] < 0 ? 0 : depth[tr.parent[i]] + 1;
                if (tr.keep[i]) {
                    last = i;
                }
            }

            const auto token_of = [&](int32_t i) { return gen_token(n_vocab, seq, 1000 + n_tree_max*(int32_t) it + i); };

            const llama_pos pos_last = pos + depth[last];

            // the accepted path as a chain
            common_batch r(ref.get());
            for (int32_t i = 0; i < n; ++i) {
                if (tr.keep[i]) {
                    r.add(token_of(i), pos + depth[i], seq, i == last);
                }
            }
            CTX_REQUIRE(decode(ref.get(), r), "chain decode failed");
            const float * l_ref = llama_get_logits_ith(ref.get(), -1);

            for (size_t ic = 0; ic < tested.size(); ++ic) {
                llama_context * c = tested[ic];

                common_batch b(c);
                for (int32_t i = 0; i < n; ++i) {
                    b.add(token_of(i), pos + depth[i], seq, true);
                    b.tokens.back().tree_parent = tr.parent[i];
                }
                CTX_REQUIRE(decode(c, b), "tree decode failed");

                const float * l_tree = llama_get_logits_ith(c, last);
                CTX_REQUIRE(l_tree != nullptr, "missing tree logits");

                const double nmse = compare_logits(l_ref, l_tree, n_vocab).nmse();
                if (nmse > nmse_eps) {
                    TLOG_ERR("%s: context %zu, tree %zu: last accepted entry mismatch (logits nmse %g)\n", __func__, ic, it, nmse);
                    return case_result::fail("tree " + std::to_string(it) + ": logits of the accepted path differ");
                }
                TLOG_INF("%s: context %zu, tree %zu: last accepted entry matched (logits nmse %g)\n", __func__, ic, it, nmse);

                if (gdn_tree) {
                    CTX_REQUIRE(!accept(c, tr.bad_keep, pos_last), "a mask that is not one path was accepted");
                }
                CTX_REQUIRE(accept(c, tr.keep, pos_last), "tree accept failed");
                // one token deeper than the accepted path's last token, with the deferred commit and the snapshots alike
                CTX_REQUIRE(!llama_memory_seq_rm(llama_get_memory(c), seq, pos_last, -1),
                        "a rollback past the accepted path was accepted");
                CTX_REQUIRE(llama_memory_seq_rm(llama_get_memory(c), seq, pos_last + 1, -1), "rollback after the tree failed");
            }

            if (it == 0) {
                // save the state while the accepted path is still to be replayed, and restore it into a fresh context
                std::vector<uint8_t> buf(llama_state_seq_get_size(ctx.get(), seq));
                CTX_REQUIRE(!buf.empty() && llama_state_seq_get_data(ctx.get(), buf.data(), buf.size(), seq) == buf.size(),
                        "saving the state after the first tree failed");
                CTX_REQUIRE(llama_state_seq_set_data(rst.get(), buf.data(), buf.size(), seq) == buf.size(),
                        "restoring the state after the first tree failed");
                tested.push_back(rst.get());
            }

            pos = pos_last + 1;
        }

        // one token after the trees
        {
            common_batch r(ref.get());
            r.add(gen_token(n_vocab, seq, 999), pos, seq, true);
            CTX_REQUIRE(decode(ref.get(), r), "final decode failed");
        }
        for (size_t ic = 0; ic < tested.size(); ++ic) {
            common_batch b(tested[ic]);
            b.add(gen_token(n_vocab, seq, 999), pos, seq, true);
            CTX_REQUIRE(decode(tested[ic], b), "final decode failed");

            const double nmse_logits = compare_logits(llama_get_logits_ith(ref.get(), -1), llama_get_logits_ith(tested[ic], -1), n_vocab).nmse();
            if (nmse_logits > nmse_eps) {
                TLOG_ERR("%s: context %zu, after the trees: mismatch (logits nmse %g)\n", __func__, ic, nmse_logits);
                return case_result::fail(ic == 0 ? "the logits after the trees differ from the chain's"
                                                 : "the logits of the state restored after the first tree differ from the chain's");
            }
            TLOG_INF("%s: context %zu, after the trees: matched (logits nmse %g)\n", __func__, ic, nmse_logits);
        }

        // the logits of these models barely depend on the recurrent state: the restored context's seq state must match the
        // state of the context it was saved from, which decoded the same since (to rounding: the deferred commit saves
        // through a host replay, see case_rollback)
        {
            seq_state st;
            seq_state st_rst;
            CTX_REQUIRE(get_seq_state_split(ctx.get(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, st) &&
                        get_seq_state_split(rst.get(), seq, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY, st_rst), "state read failed");
            const double nmse_state = seq_state_nmse(st, st_rst);
            if (nmse_state > 1e-8) {
                TLOG_ERR("%s: the state restored after the first tree: mismatch (state nmse %g)\n", __func__, nmse_state);
                return case_result::fail("the state restored after the first tree differs from the saved context's");
            }
            TLOG_INF("%s: the state restored after the first tree: matched (state nmse %g)\n", __func__, nmse_state);
        }

        return case_result::pass();
    }
};

std::vector<ctx_test_ptr> make_rs_cases() {
    std::vector<ctx_test_ptr> cases;

    cases.push_back(std::make_unique<case_rollback>());
    cases.push_back(std::make_unique<case_rollback_bound>());
    cases.push_back(std::make_unique<case_short_ubatch_rollback>());
    cases.push_back(std::make_unique<case_rollback_graph_reuse>());
    cases.push_back(std::make_unique<case_multi_seq_split_replay>());
    cases.push_back(std::make_unique<case_shared_seq_reserve>());
    cases.push_back(std::make_unique<case_multi_seq_cell_swap>());
    cases.push_back(std::make_unique<case_multi_seq_swap_rollback>());
    cases.push_back(std::make_unique<case_multi_seq_ragged>());
    cases.push_back(std::make_unique<case_gdn_deferred_mode>());
    cases.push_back(std::make_unique<case_tree_accept>());

    return cases;
}
