#include "testing.h"

#include "llama.h"

#include "../src/llama-batch.h"
#include "../src/llama-arch.h"
#include "../src/llama-ext.h"
#include "../src/llama-hparams.h"
#include "../src/llama-memory.h"
#include "../src/llama-model.h"
#include "../src/llama-vocab.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <string>
#include <utility>
#include <vector>

// mock memory that only provides per-sequence position ranges
struct mock_memory : public llama_memory_i {
    std::map<llama_seq_id, std::pair<llama_pos, llama_pos>> ranges; // seq_id -> [pos_min, pos_max]

    llama_memory_context_ptr init_batch(llama_batch_allocr &, uint32_t, bool) override {  GGML_ASSERT(false && "not implemented"); }
    llama_memory_context_ptr init_full() override {  GGML_ASSERT(false && "not implemented"); }
    llama_memory_context_ptr init_update(llama_context *, bool) override { GGML_ASSERT(false && "not implemented"); }

    bool get_can_shift() const override { GGML_ASSERT(false && "not implemented"); }

    void clear(bool) override { GGML_ASSERT(false && "not implemented"); }

    bool seq_rm  (llama_seq_id, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_cp  (llama_seq_id, llama_seq_id, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_keep(llama_seq_id) override { GGML_ASSERT(false && "not implemented"); }
    void seq_add (llama_seq_id, llama_pos, llama_pos, llama_pos) override { GGML_ASSERT(false && "not implemented"); }
    void seq_div (llama_seq_id, llama_pos, llama_pos, int) override { GGML_ASSERT(false && "not implemented");  }

    llama_pos seq_pos_min(llama_seq_id seq_id) const override {
        auto it = ranges.find(seq_id);
        return it == ranges.end() ? -1 : it->second.first;
    }

    llama_pos seq_pos_max(llama_seq_id seq_id) const override {
        auto it = ranges.find(seq_id);
        return it == ranges.end() ? -1 : it->second.second;
    }

    uint32_t seq_token_count(llama_seq_id) const override { GGML_ASSERT(false && "not implemented"); }

    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const override { return {}; }

    void state_write(llama_io_write_i &, llama_seq_id, llama_state_seq_flags) const override { GGML_ASSERT(false && "not implemented"); }
    void state_read (llama_io_read_i &,  llama_seq_id, llama_state_seq_flags) override { GGML_ASSERT(false && "not implemented"); }
};

// builds a llama_batch_ext without a llama_context
// n_vocab = 0 by default, so every token id is invalid and the tests use embeddings unless stated otherwise
struct batch_builder {
    const uint32_t n_embd;

    llama_batch_ext b;

    batch_builder(
            uint32_t n_embd = 2,
            llama_memory_i * mem = nullptr,
            llama_seq_id n_seq_max = 4,
            uint32_t n_pos_per_embd = 1,
            llama_token n_vocab = 0,
            uint32_t n_embd_inp_enc = 0)
        : n_embd(n_embd),
          b(/*n_tokens_max*/ 64, n_embd, n_embd_inp_enc > 0 ? n_embd_inp_enc : n_embd, n_seq_max, mem, n_vocab, n_pos_per_embd) {}

    // one embedding row for batch index i, values 100*i + k so ubatch contents can be traced back
    std::vector<float> row(int32_t i, uint32_t width) const {
        std::vector<float> r(width);
        for (uint32_t k = 0; k < width; ++k) {
            r[k] = 100.0f*i + k;
        }
        return r;
    }

    // embedding entry with full M-RoPE positions
    int32_t add_embd(const llama_pos * pos, std::initializer_list<llama_seq_id> seq_ids, bool output, uint32_t width = 0) {
        width = width > 0 ? width : n_embd;

        auto it = seq_ids.begin();
        const int32_t idx = b.add_token(*it);
        GGML_ASSERT(idx >= 0);
        for (++it; it != seq_ids.end(); ++it) {
            GGML_ASSERT(b.add_seq(idx, *it));
        }

        const auto r = row(idx, width);
        GGML_ASSERT(b.set_token_embd(idx, { r.data(), 1, width }));
        GGML_ASSERT(b.set_token_pos(idx, pos));
        GGML_ASSERT(b.set_output(idx, output));

        return idx;
    }

    // embedding entry with a single sequential position
    int32_t add(llama_pos p, std::initializer_list<llama_seq_id> seq_ids, bool output) {
        const llama_pos pos[GGML_MROPE_SECTIONS] = { p, 0, 0, 0 };
        return add_embd(pos, seq_ids, output);
    }

    int32_t add_tok(llama_token id, llama_pos p, llama_seq_id seq_id, bool output) {
        const int32_t idx = b.add_token(seq_id);
        GGML_ASSERT(idx >= 0);
        GGML_ASSERT(b.set_token_id(idx, id));
        GGML_ASSERT(b.set_token_pos(idx, &p));
        GGML_ASSERT(b.set_output(idx, output));
        return idx;
    }
};

static void test_init(testing & t) {
    llama_vocab vocab;

    t.test("rejects_n_seq_max_too_large", [&](testing & t) {
        batch_builder bb(2, nullptr, LLAMA_MAX_SEQ + 1);
        bb.add(0, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_invalid_token", [&](testing & t) {
        // n_vocab = 0 -> every token id is out of range
        // set_token_id() refuses such ids, so the token is poked directly to reach the init() check
        batch_builder bb;
        const int32_t idx = bb.b.add_token(0);
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);

        t.assert_true("set_token_id refuses out of range id", !bb.b.set_token_id(idx, 0));

        bb.b.tokens[idx].id = 0;
        t.assert_true("token id >= n_vocab", !ba.init(bb.b, vocab, false));

        bb.b.tokens[idx].id = -1;
        t.assert_true("negative token id", !ba.init(bb.b, vocab, false));
    });

    t.test("rejects_invalid_seq_id", [&](testing & t) {
        llama_batch_allocr ba(1);

        {
            batch_builder bb;
            t.assert_true("add_token refuses seq_id >= n_seq_max", bb.b.add_token(4) == -3);
            t.assert_true("add_token refuses negative seq_id",   bb.b.add_token(-1) == -3);
        }
        {
            // poke the seq_ids directly to reach the init() check
            batch_builder bb;
            const int32_t idx = bb.add(0, {0}, true);
            bb.b.tokens[idx].seq_ids = { 4 };
            t.assert_true("seq_id >= n_seq_max", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb;
            const int32_t idx = bb.add(0, {0}, true);
            bb.b.tokens[idx].seq_ids = { -1 };
            t.assert_true("negative seq_id", !ba.init(bb.b, vocab, false));
        }
    });

    t.test("copies_pos_seq_output", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, i == 3);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();

        t.assert_equal(4u, ba.get_n_tokens());
        t.assert_true("embedding batch", batch.embd  != nullptr);
        t.assert_true("no token ids",    batch.token == nullptr);

        for (int i = 0; i < 4; ++i) {
            t.assert_equal(i, batch.pos[i]);
            t.assert_equal(1, batch.n_seq_id[i]);
            t.assert_equal(0, batch.seq_id[i][0]);
            t.assert_equal(100.0f*i, batch.embd[i*bb.n_embd]);
        }

        t.assert_equal("only the last token is an output", 1u, ba.get_n_outputs());
        t.assert_equal(0, (int) batch.logits[0]);
        t.assert_equal(1, (int) batch.logits[3]);

        t.assert_equal(0, ba.seq_pos_min(0));
        t.assert_equal(3, ba.seq_pos_max(0));
        t.assert_equal(-1, ba.seq_pos_min(1));
    });

    t.test("output_all", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, false);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, true));
        t.assert_equal(4u, ba.get_n_outputs());
    });

    t.test("explicit_logits", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, true);
        bb.add(1, {0}, false);
        bb.add(2, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        t.assert_equal(2u, ba.get_n_outputs());

        llama_ubatch ub = ba.split_simple(10);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1, (int) ub.output[0]);
        t.assert_equal(0, (int) ub.output[1]);
        t.assert_equal(1, (int) ub.output[2]);

        const auto & out_ids = ba.get_out_ids();
        t.assert_equal((size_t) 2, out_ids.size());
        t.assert_equal(0, out_ids[0]);
        t.assert_equal(2, out_ids[1]);
    });

    t.test("pos_after_memory", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        batch_builder bb(2, &mem);
        for (int i = 0; i < 3; ++i) {
            bb.add(10 + i, {0}, false);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        t.assert_equal("pos continues after memory", 10, ba.seq_pos_min(0));
        t.assert_equal(12, ba.seq_pos_max(0));
    });

    t.test("pos_continuity_with_memory", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(1);

        {
            batch_builder bb(2, &mem);
            bb.add(10, {0}, false);
            bb.add(11, {0}, true);
            t.assert_true("pos_max + 1 is accepted", ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, &mem);
            bb.add(11, {0}, false);
            bb.add(12, {0}, true);
            t.assert_true("gap after memory is rejected", !ba.init(bb.b, vocab, false));
        }
        {
            batch_builder bb(2, &mem);
            bb.add(9, {0}, false);
            bb.add(10, {0}, true);
            t.assert_true("overlap with memory is rejected", !ba.init(bb.b, vocab, false));
        }
    });

    t.test("rejects_non_continuous_positions", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, false);
        bb.add(1, {0}, false);
        bb.add(3, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_decreasing_positions", [&](testing & t) {
        batch_builder bb;
        const llama_pos    pos[7] = {4, 5, 0, 1, 6, 2, 3};
        const llama_seq_id seq[7] = {0, 0, 1, 1, 0, 1, 0};
        for (int i = 0; i < 7; ++i) {
            bb.add(pos[i], {seq[i]}, false);
        }
        // seq 0 sees positions 4,5,6,3 in batch order -> the trailing 3 decreases

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("allows_equal_positions_in_seq", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0}, false);
        bb.add(0, {0}, false);
        bb.add(1, {0}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
    });

    t.test("rejects_coupled_diverged_seqs", [&](testing & t) {
        llama_batch_allocr ba(1);

        mock_memory mem;
        mem.ranges[0] = {0, 5};
        mem.ranges[1] = {2, 5}; // same pos_max, different pos_min -> diverged
        {
            batch_builder bb(2, &mem);
            bb.add(6, {0, 1}, true);
            t.assert_true(!ba.init(bb.b, vocab, false));
        }

        mem.ranges[1] = {0, 5};
        {
            batch_builder bb(2, &mem);
            bb.add(6, {0, 1}, true);
            t.assert_true(ba.init(bb.b, vocab, false));
        }
    });
}

static void test_content_types(testing & t) {
    llama_vocab vocab;

    t.test("token_and_embd_together", [&](testing & t) {
        // e.g. MTP hook batches: a token id and its embedding on the same entry
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);

        const int32_t idx = bb.b.add_token(0);
        t.assert_true(bb.b.set_token_id(idx, 3));
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();
        t.assert_true("token ids are kept",   batch.token != nullptr);
        t.assert_true("embeddings are kept",  batch.embd  != nullptr);
        t.assert_equal(3, batch.token[0]);
        t.assert_equal(0.0f, batch.embd[0]);
        t.assert_equal(1.0f, batch.embd[1]);

        llama_ubatch ub = ba.split_simple(1);
        t.assert_true(ub.token != nullptr && ub.embd != nullptr);
        t.assert_equal(3, ub.token[0]);
    });

    t.test("rejects_mixed_content_types", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);

        // entry 0: token only, entry 1: token + embd
        const llama_pos p0 = 0;
        const llama_pos p1 = 1;

        int32_t i0 = bb.b.add_token(0);
        bb.b.set_token_id(i0, 1);
        bb.b.set_token_pos(i0, &p0);

        int32_t i1 = bb.b.add_token(0);
        bb.b.set_token_id(i1, 2);
        const auto r = bb.row(i1, bb.n_embd);
        bb.b.set_token_embd(i1, { r.data(), 1, bb.n_embd });
        bb.b.set_token_pos(i1, &p1);
        bb.b.set_output(i1, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_neither_token_nor_embd", [&](testing & t) {
        batch_builder bb;
        const int32_t idx = bb.b.add_token(0);
        const llama_pos pos = 0;
        bb.b.set_token_pos(idx, &pos);
        bb.b.set_output(idx, true);

        llama_batch_allocr ba(1);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("rejects_embd_size_mismatch", [&](testing & t) {
        batch_builder bb; // n_embd = 2, n_embd_inp_enc = 2
        const int32_t idx = bb.b.add_token(0);
        const auto r = bb.row(idx, 8);

        t.assert_true("too small", !bb.b.set_token_embd(idx, { r.data(), 1, 1 }));
        t.assert_true("too large", !bb.b.set_token_embd(idx, { r.data(), 1, 3 }));
        t.assert_true("zero rows", !bb.b.set_token_embd(idx, { r.data(), 0, 2 }));
        t.assert_true("null data", !bb.b.set_token_embd(idx, { nullptr,  1, 2 }));
        t.assert_true("same total via a different split is accepted", bb.b.set_token_embd(idx, { r.data(), 2, 1 }));
    });

    t.test("rejects_double_embd", [&](testing & t) {
        batch_builder bb;
        const int32_t idx = bb.add(0, {0}, true);
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(!bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));
    });

    t.test("encoder_width", [&](testing & t) {
        // e.g. eagle3/dflash: extracted features are wider than the decoder input
        const uint32_t n_embd_enc = 6;
        batch_builder bb(2, nullptr, 4, 1, 0, n_embd_enc);

        const llama_pos p0 = 0;
        const llama_pos p1 = 1;
        bb.add_embd(&p0, {0}, false, n_embd_enc);
        bb.add_embd(&p1, {0}, true,  n_embd_enc);

        t.assert_equal("batch width follows the first embedding", (size_t) n_embd_enc, bb.b.n_embd);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // the ubatch uses the encoder stride: token 1 starts at offset n_embd_enc
        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(100.0f, ub.embd[n_embd_enc]);
        t.assert_equal(105.0f, ub.embd[n_embd_enc + 5]);
    });

    t.test("rejects_mixing_widths", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, 0, /*n_embd_inp_enc*/ 6);

        const llama_pos p0 = 0;
        bb.add_embd(&p0, {0}, false, 2); // first entry fixes the batch width to 2

        const int32_t idx = bb.b.add_token(0);
        const auto r = bb.row(idx, 6);
        t.assert_true(!bb.b.set_token_embd(idx, { r.data(), 1, 6 }));
    });
}

static void test_mixed(testing & t) {
    llama_vocab vocab;

    t.test("rejected_unless_allowed", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, true);

        llama_batch_allocr ba_default(1);
        t.assert_true("rejected by default", !ba_default.init(bb.b, vocab, false));

        llama_batch_allocr ba_mixed(1, true);
        t.assert_true("accepted when allowed", ba_mixed.init(bb.b, vocab, false));
    });

    t.test("layout_and_split", [&](testing & t) {
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, false);
        bb.add(2, {0}, false);
        bb.add_tok(5, 3, 0, true);

        llama_batch_allocr ba(1, true);
        t.assert_true(ba.init(bb.b, vocab, false));

        const llama_batch & batch = ba.get_batch();
        t.assert_true(batch.token != nullptr && batch.embd != nullptr);

        const llama_token exp_tok[4]  = { 3, 0, 0, 5 };
        const float       exp_embd[8] = { 0, 0, 100, 101, 200, 201, 0, 0 };
        for (int i = 0; i < 4; ++i) {
            t.assert_equal(exp_tok[i], batch.token[i]);
        }
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(exp_embd[i], batch.embd[i]);
        }

        llama_ubatch ub0 = ba.split_simple(3);
        t.assert_equal(3u, ub0.n_tokens);
        t.assert_true(ub0.is_mixed());
        const int8_t exp_is_embd[3] = { 0, 1, 1 };
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(exp_is_embd[i], ub0.type[i]);
            t.assert_equal((llama_pos) i, ub0.pos[i]);
        }
        t.assert_equal(3, ub0.token[0]);
        t.assert_equal(0.0f, ub0.embd[0]);
        t.assert_equal(100.0f, ub0.embd[2]);

        // token rows only: a plain token ubatch
        llama_ubatch ub1 = ba.split_simple(3);
        t.assert_equal(1u, ub1.n_tokens);
        t.assert_true(!ub1.is_mixed());
        t.assert_true(ub1.embd == nullptr);
        t.assert_equal(5, ub1.token[0]);
        t.assert_equal((llama_pos) 3, ub1.pos[0]);

        t.assert_equal(0u, ba.split_simple(3).n_tokens);
    });

    t.test("rejects_entry_with_both", [&](testing & t) {
        // token + embd on one entry is the MTP layout
        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 10);
        bb.add_tok(3, 0, 0, false);
        bb.add(1, {0}, false);
        const int32_t idx = bb.add_tok(4, 2, 0, true);
        const auto r = bb.row(idx, bb.n_embd);
        t.assert_true(bb.b.set_token_embd(idx, { r.data(), 1, bb.n_embd }));

        llama_batch_allocr ba(1, true);
        t.assert_true(!ba.init(bb.b, vocab, false));
    });

    t.test("mrope_pos_expanded", [&](testing & t) {
        const uint32_t n_pos = 4;
        batch_builder bb(2, nullptr, 4, n_pos, /*n_vocab*/ 10);

        bb.add_tok(3, 10, 0, false);
        const llama_pos pos1[n_pos] = { 11, 5, 7, 0 };
        bb.add_embd(pos1, {0}, true);

        llama_batch_allocr ba(n_pos, true);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        const llama_pos expected[8] = { 10, 11, 10, 5, 10, 7, 0, 0 };
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("mrope_rule_follows_first_entry", [&](testing & t) {
        const uint32_t n_pos = 4;

        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(n_pos, true);

        // token first: must start after the memory
        {
            batch_builder bb(2, &mem, 4, n_pos, /*n_vocab*/ 10);
            bb.add_tok(3, 9, 0, false);
            const llama_pos pos[n_pos] = { 10, 1, 1, 0 };
            bb.add_embd(pos, {0}, true);
            t.assert_true("token overlapping the memory is rejected", !ba.init(bb.b, vocab, false));
        }

        // embd first: can overlap the memory
        {
            batch_builder bb(2, &mem, 4, n_pos, /*n_vocab*/ 10);
            const llama_pos pos[n_pos] = { 9, 1, 1, 0 };
            bb.add_embd(pos, {0}, false);
            bb.add_tok(3, 10, 0, true);
            t.assert_true("embd overlapping the memory is allowed", ba.init(bb.b, vocab, false));
        }
    });
}

// checks that the ubatch rows hold the batch_builder embeddings of the given batch indices
static void assert_embd_rows(testing & t, const llama_ubatch & ub, uint32_t n_embd, std::initializer_list<int32_t> rows) {
    t.assert_equal(rows.size(), (size_t) ub.n_tokens);
    uint32_t i = 0;
    for (const int32_t row : rows) {
        t.assert_equal(100.0f*row,     ub.embd[i*n_embd]);
        t.assert_equal(100.0f*row + 1, ub.embd[i*n_embd + 1]);
        ++i;
    }
}

static void test_split(testing & t) {
    llama_vocab vocab;

    t.test("split_simple_chunks", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 5; ++i) {
            bb.add(i, {0}, i == 4);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_true(!ub.equal_seqs());
        t.assert_equal(1u, ub.n_seqs_unq);
        t.assert_equal(0, ub.seq_id_unq[0]);
        t.assert_equal(0, ub.seq_idx[0]);
        for (int i = 0; i < 2; ++i) {
            t.assert_equal(i, ub.pos[i]);
            t.assert_equal(1, ub.n_seq_id[i]);
            t.assert_equal(0, ub.seq_id[i][0]);
            t.assert_equal(100.0f*i, ub.embd[i*bb.n_embd]);
            t.assert_equal(100.0f*i + 1, ub.embd[i*bb.n_embd + 1]);
        }

        ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(2, ub.pos[0]);
        t.assert_equal(3, ub.pos[1]);

        ub = ba.split_simple(2);
        t.assert_equal(1u, ub.n_tokens);
        t.assert_equal(4, ub.pos[0]);
        t.assert_equal(1, (int) ub.output[0]);

        t.assert_equal(5u, ba.get_n_used());

        ub = ba.split_simple(2);
        t.assert_equal("batch is consumed", 0u, ub.n_tokens);

        const auto & out_ids = ba.get_out_ids();
        t.assert_equal((size_t) 1, out_ids.size());
        t.assert_equal(4, out_ids[0]);
    });

    t.test("split_reset_allows_resplit", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 3; ++i) {
            bb.add(i, {0}, i == 2);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        while (ba.split_simple(1).n_tokens > 0) {
        }
        t.assert_equal(3u, ba.get_n_used());

        ba.split_reset();
        t.assert_equal(0u, ba.get_n_used());

        llama_ubatch ub = ba.split_simple(10);
        t.assert_equal(3u, ub.n_tokens);
    });

    t.test("split_equal_unequal_lengths", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, i == 3);
        }
        for (int i = 0; i < 2; ++i) {
            bb.add(i, {1}, i == 1);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(8, false, 0);
        t.assert_true(ub.equal_seqs());
        t.assert_equal("both seqs advance by the shorter length", 4u, ub.n_tokens);
        t.assert_equal(2u, ub.n_seq_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seqs_unq);
        // tokens are grouped per sequence set: [s0 s0 s1 s1]
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(0, ub.seq_id[1][0]);
        t.assert_equal(1, ub.seq_id[2][0]);
        t.assert_equal(1, ub.seq_id[3][0]);
        t.assert_equal(0, ub.pos[0]);
        t.assert_equal(1, ub.pos[1]);
        t.assert_equal(0, ub.pos[2]);
        t.assert_equal(1, ub.pos[3]);

        ub = ba.split_equal(8, false, 0);
        t.assert_equal("only seq 0 remains", 2u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(2, ub.pos[0]);
        t.assert_equal(3, ub.pos[1]);

        ub = ba.split_equal(8, false, 0);
        t.assert_equal(0u, ub.n_tokens);

        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("split_equal_coupled", [&](testing & t) {
        batch_builder bb;
        bb.add(0, {0, 1}, false);
        bb.add(1, {0, 1}, true);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, true, 0);
        t.assert_equal("sequential split rejects coupled seqs", 0u, ub.n_tokens);

        ub = ba.split_equal(4, false, 0);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal("one sequence set", 1u, ub.n_seqs);
        t.assert_equal("two unique seq ids", 2u, ub.n_seqs_unq);
        t.assert_equal(2, ub.n_seq_id[0]);
        t.assert_equal(0, ub.seq_idx[0]);
        t.assert_equal(1, ub.seq_idx[1]);
    });

    t.test("split_embd_rows_disjoint", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 4; ++i) {
            bb.add(i, {0}, i == 3);
        }
        for (int i = 0; i < 2; ++i) {
            bb.add(i, {1}, i == 1);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // the first ubatch interleaves both sequences, so its rows are gathered, not contiguous
        const llama_ubatch ub0 = ba.split_equal(8, false, 0);
        const llama_ubatch ub1 = ba.split_equal(8, false, 0);
        assert_embd_rows(t, ub0, bb.n_embd, {0, 1, 4, 5});
        assert_embd_rows(t, ub1, bb.n_embd, {2, 3});
    });

    t.test("fixed_embd_rows_begin_bounds_and_reset", [&](testing & t) {
        constexpr size_t encoder_width = 6;
        batch_builder bb(2, nullptr, 4, 1, 0, encoder_width);
        t.assert_true("ordinary batches cannot stage rows", llama_batch_ext_embd_rows_begin(&bb.b, 0, 1) == nullptr);
        GGML_ASSERT(bb.b.init_fixed_embd(2, encoder_width));
        float * first = llama_batch_ext_embd_rows_begin(&bb.b, 0, 1);
        GGML_ASSERT(first);
        const llama_pos initial_pos = 23;
        first[0] = -7.5f;
        GGML_ASSERT(bb.b.set_token_pos(0, &initial_pos));
        GGML_ASSERT(bb.b.set_output(0, true));
        t.assert_true("cannot append beyond staged rows", bb.b.add_token(0) < 0);
        t.assert_true("zero rows", llama_batch_ext_embd_rows_begin(&bb.b, 0, 0) == nullptr);
        t.assert_true("too many rows", llama_batch_ext_embd_rows_begin(&bb.b, 0, 3) == nullptr);
        t.assert_true("negative sequence", llama_batch_ext_embd_rows_begin(&bb.b, -1, 1) == nullptr);
        t.assert_true("sequence past limit", llama_batch_ext_embd_rows_begin(&bb.b, bb.b.n_seq_max, 1) == nullptr);

        llama_batch_allocr ba(1);
        if (!t.assert_equal(size_t(1), bb.b.tokens.size()) || !t.assert_true(ba.init(bb.b, vocab, false))) {
            return;
        }
        const auto old = ba.split_simple(1);
        t.assert_equal(initial_pos, old.pos[0]);
        t.assert_equal(1, (int) old.output[0]);
        t.assert_equal(-7.5f, old.embd[0]);

        float * next = llama_batch_ext_embd_rows_begin(&bb.b, 1, 2);
        if (!t.assert_true("growing to capacity preserves the address", next && next == first)) {
            return;
        }
        GGML_ASSERT(ba.init(bb.b, vocab, false));
        const auto fresh = ba.split_simple(2);
        if (t.assert_equal(2u, fresh.n_tokens)) {
            for (size_t i = 0; i < fresh.n_tokens; ++i) {
                t.assert_equal(0, fresh.pos[i]);
                t.assert_equal(0, (int) fresh.output[i]);
                t.assert_equal(1, fresh.n_seq_id[i]);
                t.assert_equal(1, fresh.seq_id[i][0]);
            }
        }
    });

    t.test("fixed_embd_rows_append_sequences", [&](testing & t) {
        constexpr size_t width = 2;
        batch_builder bb(width);
        t.assert_true("ordinary batches cannot append rows", llama_batch_ext_embd_rows_append(&bb.b, 0, 1) == nullptr);
        GGML_ASSERT(bb.b.init_fixed_embd(3, width));
        float * first = llama_batch_ext_embd_rows_append(&bb.b, 0, 2);
        t.assert_true("zero rows", llama_batch_ext_embd_rows_append(&bb.b, 1, 0) == nullptr);
        t.assert_true("past capacity", llama_batch_ext_embd_rows_append(&bb.b, 1, 2) == nullptr);
        t.assert_true("negative sequence", llama_batch_ext_embd_rows_append(&bb.b, -1, 1) == nullptr);
        t.assert_true("sequence past limit", llama_batch_ext_embd_rows_append(&bb.b, bb.b.n_seq_max, 1) == nullptr);
        t.assert_equal(size_t(2), bb.b.tokens.size());
        float * next = llama_batch_ext_embd_rows_append(&bb.b, 1, 1);
        if (!t.assert_true("appended rows follow the started ones", first && next == first + 2*width)) {
            return;
        }
        t.assert_true("full batch", llama_batch_ext_embd_rows_append(&bb.b, 1, 1) == nullptr);

        const llama_seq_id seqs[] = { 0, 0, 1 };
        const llama_pos    pos [] = { 5, 6, 0 };
        for (int32_t i = 0; i < 3; ++i) {
            const auto r = bb.row(i, width);
            std::copy(r.begin(), r.end(), first + i*width);
            GGML_ASSERT(bb.b.set_token_pos(i, &pos[i]));
        }
        llama_batch_allocr ba(1);
        GGML_ASSERT(ba.init(bb.b, vocab, false));
        const auto ub = ba.split_simple(3);
        if (t.assert_equal(3u, ub.n_tokens)) {
            t.assert_true("one view over both sequences", ub.embd == first);
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                t.assert_equal(seqs[i], ub.seq_id[i][0]);
                t.assert_equal(pos[i], ub.pos[i]);
            }
        }
        t.assert_true("begin restarts at the first row", llama_batch_ext_embd_rows_begin(&bb.b, 1, 1) == first);
        t.assert_equal(size_t(1), bb.b.tokens.size());
    });

    t.test("fixed_embd_rows_view_and_gather_bytes", [&](testing & t) {
        // Two contiguous sequence sets surround two interleaved ones. Every split stays alive for the comparisons.
        const llama_seq_id seqs[] = { 0, 0, 1, 2, 1, 2, 3, 3 };
        constexpr size_t n_rows = sizeof(seqs)/sizeof(seqs[0]);
        constexpr size_t width = 2;
        batch_builder staged(width, nullptr, 4, 1, 0, /*n_embd_inp_enc*/ 6), copied(width);
        GGML_ASSERT(staged.b.init_fixed_embd(n_rows, width));
        float * features = llama_batch_ext_embd_rows_begin(&staged.b, 0, n_rows);
        GGML_ASSERT(features);
        llama_pos next_pos[4] = {};
        for (uint32_t i = 0; i < n_rows; ++i) {
            const uint32_t bits[] = { 0x7fc00000u + i, 0x80000000u + i }; // NaN payload, signed zero/subnormal
            std::memcpy(features + i*width, bits, sizeof(bits));
            const llama_seq_id seq = seqs[i];
            const llama_pos pos = next_pos[seq]++;
            staged.b.tokens[i].seq_ids = { seq };
            GGML_ASSERT(staged.b.set_token_pos(i, &pos));
            const int32_t idx = copied.b.add_token(seq);
            GGML_ASSERT(copied.b.set_token_embd(idx, { features + i*width, 1, width }));
            GGML_ASSERT(copied.b.set_token_pos(idx, &pos));
        }

        llama_batch_allocr ba(1), ref(1);
        GGML_ASSERT(ba.init(staged.b, vocab, false) && ref.init(copied.b, vocab, false));
        t.assert_true("fixed batch borrows its flat rows", ba.get_batch().embd == features);
        t.assert_true("ordinary batch owns its flat rows", ref.get_batch().embd != copied.b.embd.data());
        llama_ubatch actual[4], expected[4];
        for (size_t s = 0; s < 4; ++s) {
            actual[s]   = ba.split_seq(n_rows);
            expected[s] = ref.split_seq(n_rows);
        }
        for (size_t s = 0; s < 4; ++s) {
            if (t.assert_equal(2u, actual[s].n_tokens) && t.assert_equal(2u, expected[s].n_tokens)) {
                t.assert_equal(0, std::memcmp(expected[s].embd, actual[s].embd, 2*width*sizeof(float)));
            }
        }
        t.assert_true("first contiguous view", actual[0].embd == features);
        t.assert_true("gather rows 2,4", actual[1].embd != features + 2*width);
        t.assert_true("gather rows 3,5", actual[2].embd != features + 3*width);
        t.assert_true("contiguous view at nonzero offset", actual[3].embd == features + 6*width);

        // First and last indices span exactly n_rows, but rows 3 and 4 exchange places.
        ba.split_reset();
        ref.split_reset();
        const auto perm = ba.split_equal(n_rows, false, 0);
        const auto gold = ref.split_equal(n_rows, false, 0);
        t.assert_true("permutation is not a view", perm.embd != features);
        if (t.assert_equal(n_rows, (size_t) perm.n_tokens) && t.assert_equal(n_rows, (size_t) gold.n_tokens)) {
            t.assert_equal(0, std::memcmp(gold.embd, perm.embd, n_rows*width*sizeof(float)));
        }
    });

    t.test("split_embd_storage_reused", [&](testing & t) {
        batch_builder bb;
        for (int i = 0; i < 3; ++i) {
            bb.add(i, {0}, i == 2);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_ubatch ub0 = ba.split_simple(3);
        assert_embd_rows(t, ub0, bb.n_embd, {0, 1, 2});

        bb.b.embd[bb.b.tokens[0].embd_off] = -1.0f;
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_ubatch ub1 = ba.split_simple(3);
        t.assert_true("the next batch reuses the embeddings storage", ub1.embd == ub0.embd);
        t.assert_equal("the next batch rows are copied", -1.0f, ub1.embd[0]);
        t.assert_equal(100.0f*2, ub1.embd[2*bb.n_embd]);
    });

    t.test("split_seq_per_sequence", [&](testing & t) {
        batch_builder bb;
        for (llama_seq_id s = 0; s < 3; ++s) {
            bb.add(0, {s}, false);
            bb.add(1, {s}, true);
        }

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        for (llama_seq_id s = 0; s < 3; ++s) {
            llama_ubatch ub = ba.split_seq(8);
            t.assert_equal(2u, ub.n_tokens);
            t.assert_equal(1u, ub.n_seqs);
            t.assert_equal(s, ub.seq_id[0][0]);
            t.assert_equal(s, ub.seq_id_unq[0]);
        }

        t.assert_equal(0u, ba.split_seq(8).n_tokens);
        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("ubatch_reserve", [&](testing & t) {
        llama_batch_allocr ba(1);

        llama_ubatch ub = ba.ubatch_reserve(3, 2);
        t.assert_equal(6u, ub.n_tokens);
        t.assert_equal(3u, ub.n_seq_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seqs_unq);
        t.assert_true(ub.equal_seqs());
        t.assert_equal(0, ub.seq_id_unq[0]);
        t.assert_equal(1, ub.seq_id_unq[1]);
        t.assert_true(ub.token != nullptr);
        t.assert_true(ub.embd == nullptr);
    });
}

static void test_keep_tail(testing & t) {
    llama_vocab vocab;

    // batch with n_tokens[s] tokens for each seq s, output on the last token of each seq
    auto make_batch = [](batch_builder & bb, std::initializer_list<int> n_tokens) {
        llama_seq_id s = 0;
        for (int n : n_tokens) {
            for (int i = 0; i < n; ++i) {
                bb.add(i, {s}, i == n - 1);
            }
            ++s;
        }
    };

    // n_tokens[i] tokens of seq seqs[i], in this batch order
    auto make_batch_ordered = [](batch_builder & bb, const std::vector<llama_seq_id> & seqs, const std::vector<int> & n_tokens) {
        for (size_t k = 0; k < seqs.size(); ++k) {
            for (int i = 0; i < n_tokens[k]; ++i) {
                bb.add(i, {seqs[k]}, i == n_tokens[k] - 1);
            }
        }
    };

    using shape = std::pair<uint32_t, uint32_t>; // n_seqs x n_seq_tokens

    // split the whole batch; every seq of a ubatch must finish there or keep >= n_keep_tail tokens for a later ubatch
    auto split_all = [](testing & t, llama_batch_allocr & ba, std::map<llama_seq_id, int> left, uint32_t n_ubatch,
            uint32_t n_keep_tail) {
        std::vector<shape> shapes;
        for (llama_ubatch ub = ba.split_equal(n_ubatch, true, n_keep_tail); ub.n_tokens > 0;
                ub = ba.split_equal(n_ubatch, true, n_keep_tail)) {
            for (uint32_t i = 0; i < ub.n_tokens; ++i) {
                left[ub.seq_id[i][0]]--;
            }
            for (uint32_t s = 0; s < ub.n_seqs_unq; ++s) {
                const int n = left[ub.seq_id_unq[s]];
                t.assert_true("seq finishes or keeps its tail", n == 0 || n >= (int) n_keep_tail);
            }
            shapes.emplace_back(ub.n_seqs, ub.n_seq_tokens);
        }
        return shapes;
    };

    // all-lane decode steps at the multi-user verify scale: n_ubatch 2048, n_keep_tail = n_rs_seq + 1 = 8, one stream
    // per seq (sequential ids)
    auto check_lanes = [&](testing & t, const std::vector<llama_seq_id> & seqs, const std::vector<int> & n_tokens,
            const std::vector<shape> & expected) {
        batch_builder bb(2, nullptr, 8);
        make_batch_ordered(bb, seqs, n_tokens);
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        std::map<llama_seq_id, int> left;
        for (size_t k = 0; k < seqs.size(); ++k) {
            left[seqs[k]] = n_tokens[k];
        }
        const auto shapes = split_all(t, ba, left, 2048, 8);
        t.assert_true("ubatch shapes", shapes == expected);
        t.assert_equal(ba.get_n_tokens(), ba.get_n_used());
    };

    // seven lanes verify 3 rows, the last drafted 1 token: the 3-row lanes finish together instead of one per ubatch
    t.test("groups_lanes_with_equal_rows", [&](testing & t) {
        check_lanes(t, {0, 1, 2, 3, 4, 5, 6, 7}, {3, 3, 3, 3, 3, 3, 3, 2}, {{7, 3}, {1, 2}});
    });

    // a shorter lane ends a group; the next equal run groups again
    t.test("groups_runs_between_shorter_lanes", [&](testing & t) {
        check_lanes(t, {0, 1, 2, 3, 4, 5, 6, 7}, {2, 2, 2, 2, 1, 2, 2, 1}, {{4, 2}, {1, 1}, {2, 2}, {1, 1}});
    });

    // admission: generating slots 1,2,3,6,7 verify 8 rows, prompt slots 0,4,5 add 4-token tails after them; the groups
    // follow the slot ids
    t.test("groups_verify_lanes_at_admission", [&](testing & t) {
        check_lanes(t, {1, 2, 3, 6, 7, 0, 4, 5}, {8, 8, 8, 8, 8, 4, 4, 4}, {{1, 4}, {3, 8}, {2, 4}, {2, 8}});
    });

    // a finishing lane mid-run verifies fewer rows and splits the step in three; at the shared draft length it joins
    t.test("finishing_lane_splits_unless_padded", [&](testing & t) {
        check_lanes(t, {0, 1, 2, 3, 4, 5, 6, 7}, {3, 3, 3, 3, 3, 3, 1, 3}, {{6, 3}, {1, 1}, {1, 3}});
        check_lanes(t, {0, 1, 2, 3, 4, 5, 6, 7}, {3, 3, 3, 3, 3, 3, 3, 3}, {{8, 3}});
    });

    t.test("noop_when_seqs_complete", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {2, 2});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal("both seqs fit whole", 4u, ub.n_tokens);
        t.assert_equal(2u, ub.n_seqs);
        t.assert_equal(2u, ub.n_seq_tokens);

        t.assert_equal(0u, ba.split_equal(4, false, 2).n_tokens);
    });

    t.test("defers_seq_with_short_remainder", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {2, 3});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 2 tokens per seq: seq 0 completes, seq 1 would be left
        // with 1 < n_keep_tail remaining, so it is deferred entirely
        llama_ubatch ub = ba.split_equal(4, true, 2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(2u, ba.get_n_used());

        ub = ba.split_equal(4, true, 2);
        t.assert_equal("deferred seq comes back whole", 3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(1, ub.seq_id[0][0]);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(i, ub.pos[i]);
        }

        t.assert_equal(5u, ba.get_n_used());
        t.assert_equal(0u, ba.split_equal(4, true, 2).n_tokens);
    });

    t.test("completes_first_seq_when_all_violate", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {3, 3});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 2 tokens per seq, leaving both with 1 < n_keep_tail remaining;
        // seq 0 still fits in n_ubatch, so it is extended to completion and emitted alone
        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(3u, ub.n_seq_tokens);
        t.assert_equal(0, ub.seq_id[0][0]);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(i, ub.pos[i]);
        }
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1, ub.seq_id[0][0]);
        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("truncates_to_preserve_tail", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {5});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // 4 tokens would leave a remainder of 1, and the seq does not fit in n_ubatch,
        // so the ubatch is truncated until n_keep_tail tokens remain
        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(2, ub.pos[2]);
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(4, false, 2);
        t.assert_equal("trailing tokens stay in one ubatch", 2u, ub.n_tokens);
        t.assert_equal(3, ub.pos[0]);
        t.assert_equal(4, ub.pos[1]);
        t.assert_equal(1, (int) ub.output[1]);

        t.assert_equal(5u, ba.get_n_used());
    });

    t.test("keeps_full_ubatch_with_sufficient_remainder", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {6});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_equal(4, false, 2);
        t.assert_equal("remainder >= n_keep_tail, no truncation", 4u, ub.n_tokens);

        ub = ba.split_equal(4, false, 2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(4, ub.pos[0]);
        t.assert_equal(5, ub.pos[1]);

        t.assert_equal(6u, ba.get_n_used());
    });

    t.test("multi_seq_prefix_kept", [&](testing & t) {
        batch_builder bb(2, nullptr, 6);
        make_batch(bb, {3, 4});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        // expansion stops at 3 tokens per seq: seq 0 completes, seq 1 has 1 < n_keep_tail
        // remaining and is deferred even though its tokens were already gathered
        llama_ubatch ub = ba.split_equal(6, true, 2);
        t.assert_equal(3u, ub.n_tokens);
        t.assert_equal(1u, ub.n_seqs);
        t.assert_equal(0, ub.seq_id[0][0]);
        t.assert_equal(3u, ba.get_n_used());

        ub = ba.split_equal(6, true, 2);
        t.assert_equal(4u, ub.n_tokens);
        t.assert_equal(1, ub.seq_id[0][0]);
        t.assert_equal(7u, ba.get_n_used());
    });

    // a long prompt next to short seqs: the kept prefix is split again without the deferred seqs, so the long seq is
    // not capped at the short seqs' token count
    t.test("kept_prefix_not_capped_by_deferred_seqs", [&](testing & t) {
        batch_builder bb;
        make_batch(bb, {20, 23, 4, 1});

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));

        const uint32_t n_expected[] = {20, 23, 4, 1};
        for (llama_seq_id s = 0; s < 4; ++s) {
            const llama_ubatch ub = ba.split_equal(32, true, 8);
            t.assert_equal("one whole seq per ubatch", n_expected[s], ub.n_tokens);
            t.assert_equal(1u, ub.n_seqs);
            t.assert_equal(s, ub.seq_id[0][0]);
        }

        t.assert_equal(48u, ba.get_n_used());
        t.assert_equal(0u, ba.split_equal(32, true, 8).n_tokens);
    });
}

static constexpr llama_seq_id SPLIT_ORDER_N_SEQ_MAX = 8;
static constexpr uint32_t     SPLIT_ORDER_N_UBATCH  = 2048;

// the seq id and position of each token of a ubatch, in ubatch order
using ubatch_trace = std::vector<std::pair<llama_seq_id, llama_pos>>;

struct split_trace {
    std::vector<ubatch_trace> ubatches;
    int  n_short_tails = 0; // seqs left with 0 < remaining < n_keep_tail tokens after a ubatch
    bool used_all      = false;
};

static void add_seq_rows(batch_builder & bb, llama_seq_id s, int n_rows) {
    for (int i = 0; i < n_rows; ++i) {
        bb.add(i, {s}, i == n_rows - 1);
    }
}

static void add_seqs_in_order(batch_builder & bb, const std::vector<llama_seq_id> & order, const std::vector<int> & rows) {
    for (const llama_seq_id s : order) {
        add_seq_rows(bb, s, rows[s]);
    }
}

static ubatch_trace trace_ubatch(const llama_ubatch & ub) {
    ubatch_trace trace;
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        trace.emplace_back(ub.seq_id[i][0], ub.pos[i]);
    }
    return trace;
}

static void take_rows(const llama_ubatch & ub, std::vector<int> & left) {
    for (uint32_t i = 0; i < ub.n_tokens; ++i) {
        left[ub.seq_id[i][0]]--;
    }
}

static int count_short_tails(const llama_ubatch & ub, const std::vector<int> & left, uint32_t n_keep_tail) {
    int n = 0;
    for (uint32_t s = 0; s < ub.n_seqs_unq; ++s) {
        const int remaining = left[ub.seq_id_unq[s]];
        n += remaining > 0 && remaining < (int) n_keep_tail;
    }
    return n;
}

// the sequential equal split of a batch that holds rows[s] tokens of each seq s, the seqs added in this order
static split_trace split_in_order(const std::vector<llama_seq_id> & order, const std::vector<int> & rows, uint32_t n_ubatch,
        uint32_t n_keep_tail) {
    llama_vocab vocab;
    batch_builder bb(2, nullptr, SPLIT_ORDER_N_SEQ_MAX);
    add_seqs_in_order(bb, order, rows);

    split_trace res;
    llama_batch_allocr ba(1);
    if (!ba.init(bb.b, vocab, false)) {
        return res;
    }

    std::vector<int> left = rows;
    for (llama_ubatch ub = ba.split_equal(n_ubatch, true, n_keep_tail); ub.n_tokens > 0;
            ub = ba.split_equal(n_ubatch, true, n_keep_tail)) {
        take_rows(ub, left);
        res.n_short_tails += count_short_tails(ub, left, n_keep_tail);
        res.ubatches.push_back(trace_ubatch(ub));
    }
    res.used_all = ba.get_n_used() == ba.get_n_tokens();
    return res;
}

// the distinct seqs of a ubatch, in ubatch order
static std::vector<llama_seq_id> trace_seqs(const ubatch_trace & trace) {
    std::vector<llama_seq_id> seqs;
    for (const auto & tok : trace) {
        if (seqs.empty() || seqs.back() != tok.first) {
            seqs.push_back(tok.first);
        }
    }
    return seqs;
}

static std::vector<std::vector<llama_seq_id>> split_seqs(const split_trace & split) {
    std::vector<std::vector<llama_seq_id>> seqs;
    for (const auto & ub : split.ubatches) {
        seqs.push_back(trace_seqs(ub));
    }
    return seqs;
}

// the seqs of the order, n_rows tokens each, other seqs absent
static std::vector<int> equal_rows(const std::vector<llama_seq_id> & order, int n_rows) {
    std::vector<int> rows(SPLIT_ORDER_N_SEQ_MAX, 0);
    for (const llama_seq_id s : order) {
        rows[s] = n_rows;
    }
    return rows;
}

static constexpr int SPLIT_SWEEP_ROWS[]    = { 1, 3, 8, 9 };
static constexpr int SPLIT_SWEEP_N_CHOICES = (int) (sizeof(SPLIT_SWEEP_ROWS) / sizeof(SPLIT_SWEEP_ROWS[0]));
static constexpr int SPLIT_SWEEP_N_SEQ     = 4;
// a choice of rows for each of the SPLIT_SWEEP_N_SEQ seqs
static constexpr int SPLIT_SWEEP_N_CONFIGS =
    SPLIT_SWEEP_N_CHOICES * SPLIT_SWEEP_N_CHOICES * SPLIT_SWEEP_N_CHOICES * SPLIT_SWEEP_N_CHOICES;

// the rows of the sweep's seqs in one configuration, one digit of config per seq
static std::vector<int> sweep_rows(int config) {
    std::vector<int> rows(SPLIT_ORDER_N_SEQ_MAX, 0);
    for (int s = 0; s < SPLIT_SWEEP_N_SEQ; ++s) {
        rows[s] = SPLIT_SWEEP_ROWS[config % SPLIT_SWEEP_N_CHOICES];
        config /= SPLIT_SWEEP_N_CHOICES;
    }
    return rows;
}

// the batch orders of the seqs that split differently from the ascending order, leave a short tail or a token unused
static int count_order_dependent_splits(const std::vector<int> & rows, uint32_t n_ubatch, uint32_t n_keep_tail) {
    std::vector<llama_seq_id> order = { 0, 1, 2, 3 };
    const split_trace asc = split_in_order(order, rows, n_ubatch, n_keep_tail);
    int n = asc.n_short_tails > 0 || !asc.used_all;
    while (std::next_permutation(order.begin(), order.end())) {
        const split_trace cur = split_in_order(order, rows, n_ubatch, n_keep_tail);
        n += cur.ubatches != asc.ubatches || cur.n_short_tails > 0 || !cur.used_all;
    }
    return n;
}

static int count_sweep_order_splits(uint32_t n_ubatch, uint32_t n_keep_tail) {
    int n = 0;
    for (int config = 0; config < SPLIT_SWEEP_N_CONFIGS; ++config) {
        n += count_order_dependent_splits(sweep_rows(config), n_ubatch, n_keep_tail);
    }
    return n;
}

// lanes in one ubatch whatever their batch order, as when slot 0's step lands after the steps of the higher slots
static void check_joined(testing & t, const std::vector<llama_seq_id> & order, uint32_t n_keep_tail) {
    std::vector<llama_seq_id> asc = order;
    std::sort(asc.begin(), asc.end());
    const std::vector<int> rows = equal_rows(order, 3);

    const split_trace split = split_in_order(order, rows, SPLIT_ORDER_N_UBATCH, n_keep_tail);
    t.assert_true("every token used", split.used_all);
    t.assert_equal("one ubatch", (size_t) 1, split.ubatches.size());
    t.assert_true("the lanes in id order", split_seqs(split) == std::vector<std::vector<llama_seq_id>>{ asc });
    t.assert_true("the ubatch of the ascending batch",
            split.ubatches == split_in_order(asc, rows, SPLIT_ORDER_N_UBATCH, n_keep_tail).ubatches);
}

static void test_split_order(testing & t) {
    using seq_lists = std::vector<std::vector<llama_seq_id>>;

    t.test("joins_out_of_order_lanes", [&](testing & t) {
        check_joined(t, { 2, 3, 0, 1 }, 0);
        check_joined(t, { 2, 3, 0, 1 }, 8);
        check_joined(t, { 1, 2, 3, 0 }, 8);
        check_joined(t, { 2, 3, 4, 5, 6, 7, 0, 1 }, 0);
        check_joined(t, { 2, 3, 4, 5, 6, 7, 0, 1 }, 8);
    });

    t.test("gap_still_splits", [&](testing & t) {
        const std::vector<llama_seq_id> order = { 3, 4, 0, 1 };
        const split_trace split = split_in_order(order, equal_rows(order, 3), SPLIT_ORDER_N_UBATCH, 8);
        t.assert_true(split.used_all);
        t.assert_true("ids 0,1 then 3,4", split_seqs(split) == seq_lists{ { 0, 1 }, { 3, 4 } });
    });

    // generating slots 1,2,3,6,7 verify 8 rows, prompt slots 0,4,5 add 4-token tails after them: whole lanes by id
    t.test("keeps_tail_on_out_of_order_lanes", [&](testing & t) {
        const split_trace split = split_in_order({ 1, 2, 3, 6, 7, 0, 4, 5 }, { 4, 8, 8, 8, 4, 4, 8, 8 }, SPLIT_ORDER_N_UBATCH, 8);
        t.assert_true(split.used_all);
        t.assert_equal("no short tail", 0, split.n_short_tails);
        t.assert_true("whole lanes by id", split_seqs(split) == seq_lists{ { 0 }, { 1, 2, 3 }, { 4, 5 }, { 6, 7 } });

        // long lanes split across ubatches keep their tails
        const split_trace longs = split_in_order({ 1, 0 }, { 26, 26 }, 16, 4);
        t.assert_true(longs.used_all);
        t.assert_equal("no short tail across ubatches", 0, longs.n_short_tails);
        t.assert_true("ids 0,1 until the tails", split_seqs(longs) == seq_lists{ { 0, 1 }, { 0, 1 }, { 0 }, { 1 } });
    });

    // seq 2 would keep a short tail: the re-split takes the lowest ids, not the first lanes of the batch
    t.test("re_split_keeps_lowest_ids", [&](testing & t) {
        const split_trace split = split_in_order({ 1, 0, 2 }, { 4, 4, 8 }, SPLIT_ORDER_N_UBATCH, 8);
        t.assert_true(split.used_all);
        t.assert_true("ids 0,1 then 2", split_seqs(split) == seq_lists{ { 0, 1 }, { 2 } });
    });

    t.test("order_invariant", [&](testing & t) {
        t.assert_equal("orders that split differently, n_ubatch 4", 0, count_sweep_order_splits(4, 0));
        t.assert_equal("orders that split differently, n_ubatch 16, keep 8", 0, count_sweep_order_splits(16, 8));
        t.assert_equal("orders that split differently, n_ubatch 2048, keep 8", 0, count_sweep_order_splits(2048, 8));
    });
}

static void test_mrope(testing & t) {
    llama_vocab vocab;

    t.test("pos_layout_and_split", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        batch_builder bb(n_embd, nullptr, 4, n_pos);

        // M-RoPE positions per embedding: [temporal, y, x, other]
        const llama_pos pos0[n_pos] = { 10, 5, 7, 0 };
        const llama_pos pos1[n_pos] = { 11, 6, 8, 0 };
        bb.add_embd(pos0, {0}, false);
        bb.add_embd(pos1, {0}, true);

        llama_batch_allocr ba(n_pos);
        t.assert_true(ba.init(bb.b, vocab, false));

        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal(2u, ub.n_tokens);
        t.assert_equal(n_pos, ub.n_pos);
        t.assert_true(ub.is_pos_2d());

        // the ubatch stores positions section-major: [n_pos][n_tokens]
        const llama_pos expected[8] = {10, 11, 5, 6, 7, 8, 0, 0};
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("pos_jump_allowed", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_batch_allocr ba(n_pos);

        auto try_pos = [&](llama_pos p0) {
            batch_builder bb(n_embd, &mem, 4, n_pos);

            const llama_pos pos[n_pos] = { p0, 1, 1, 0 };
            bb.add_embd(pos, {0}, true);

            return ba.init(bb.b, vocab, false);
        };

        t.assert_true("gap after memory is allowed",     try_pos(15));
        t.assert_true("overlap is allowed for embd",     try_pos(9));
        t.assert_true("pos behind memory is rejected",  !try_pos(8));
    });
}

// conversion from the old llama_batch API (llama_batch_compat::init)
static void test_compat(testing & t) {
    llama_vocab vocab;

    t.test("token_batch_explicit_fields", [&](testing & t) {
        llama_token  token[3]    = { 5, 6, 7 };
        llama_pos    pos[3]      = { 3, 4, 5 };
        int32_t      n_seq_id[3] = { 1, 1, 2 };
        llama_seq_id s0[1]       = { 1 };
        llama_seq_id s1[1]       = { 1 };
        llama_seq_id s2[2]       = { 1, 2 };
        llama_seq_id * seq_id[4] = { s0, s1, s2, nullptr };
        int8_t       logits[3]   = { 0, 1, 0 };

        llama_batch lb = {};
        lb.n_tokens = 3;
        lb.token    = token;
        lb.pos      = pos;
        lb.n_seq_id = n_seq_id;
        lb.seq_id   = seq_id;
        lb.logits   = logits;

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 3, bb.b.tokens.size());
        t.assert_true("no embeddings", bb.b.embd.empty() && bb.b.n_embd == 0);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(token[i], bb.b.tokens[i].id);
            t.assert_equal(pos[i],   bb.b.tokens[i].pos[0]);
            t.assert_true(!bb.b.tokens[i].has_embd);
            t.assert_equal(logits[i] != 0, bb.b.tokens[i].output);
        }
        t.assert_equal((size_t) 1, bb.b.tokens[0].seq_ids.size());
        t.assert_true(bb.b.tokens[0].seq_ids.count(1) == 1);
        t.assert_equal((size_t) 2, bb.b.tokens[2].seq_ids.size());
        t.assert_true(bb.b.tokens[2].seq_ids.count(1) == 1 && bb.b.tokens[2].seq_ids.count(2) == 1);

        // round trip through the allocator
        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_batch & batch = ba.get_batch();
        t.assert_true(batch.token != nullptr && batch.embd == nullptr);
        for (int i = 0; i < 3; ++i) {
            t.assert_equal(token[i], batch.token[i]);
            t.assert_equal(pos[i],   batch.pos[i]);
        }
        t.assert_equal(1u, ba.get_n_outputs());
    });

    t.test("defaults_for_null_fields", [&](testing & t) {
        // llama_batch_get_one: only token and n_tokens are set
        mock_memory mem;
        mem.ranges[0] = {0, 9};

        llama_token token[3] = { 5, 6, 7 };
        llama_batch lb = llama_batch_get_one(token, 3);

        batch_builder bb(2, &mem, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 3, bb.b.tokens.size());
        for (int i = 0; i < 3; ++i) {
            t.assert_equal("pos continues after memory",  10 + i, bb.b.tokens[i].pos[0]);
            t.assert_equal("seq_id defaults to 0",        (size_t) 1, bb.b.tokens[i].seq_ids.size());
            t.assert_true(bb.b.tokens[i].seq_ids.count(0) == 1);
        }
        t.assert_true("only the last token is an output", !bb.b.tokens[0].output && !bb.b.tokens[1].output && bb.b.tokens[2].output);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        t.assert_equal(10, ba.seq_pos_min(0));
        t.assert_equal(12, ba.seq_pos_max(0));
    });

    t.test("auto_pos_starts_at_zero_without_memory", [&](testing & t) {
        llama_token token[2] = { 5, 6 };
        llama_batch lb = llama_batch_get_one(token, 2);

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal(0, bb.b.tokens[0].pos[0]);
        t.assert_equal(1, bb.b.tokens[1].pos[0]);
    });

    t.test("auto_pos_is_tracked_per_seq", [&](testing & t) {
        mock_memory mem;
        mem.ranges[0] = {0, 9}; // seq 1 is empty

        llama_token  token[4]    = { 5, 6, 7, 8 };
        int32_t      n_seq_id[4] = { 1, 1, 1, 1 };
        llama_seq_id s0[1] = { 0 };
        llama_seq_id s1[1] = { 1 };
        llama_seq_id * seq_id[5] = { s0, s1, s0, s1, nullptr };

        llama_batch lb = {};
        lb.n_tokens = 4;
        lb.token    = token;
        lb.n_seq_id = n_seq_id;
        lb.seq_id   = seq_id;

        batch_builder bb(2, &mem, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal("seq 0 continues after memory", 10, bb.b.tokens[0].pos[0]);
        t.assert_equal("seq 1 starts from 0",           0, bb.b.tokens[1].pos[0]);
        t.assert_equal(11, bb.b.tokens[2].pos[0]);
        t.assert_equal( 1, bb.b.tokens[3].pos[0]);
    });

    t.test("embd_batch_with_mrope_positions", [&](testing & t) {
        const uint32_t n_pos  = 4;
        const uint32_t n_embd = 2;

        float embd[2*n_embd] = { 0, 1, 100, 101 };
        // section-major layout: pos[j*n_tokens + i]
        llama_pos pos[n_pos*2] = {
            10, 11, // temporal
             5,  6, // y
             7,  8, // x
             0,  0,
        };

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.embd     = embd;
        lb.pos      = pos;

        batch_builder bb(n_embd, nullptr, 4, n_pos);
        llama_batch_compat::init(bb.b, lb);

        t.assert_equal((size_t) 2, bb.b.tokens.size());
        t.assert_equal("batch width", (size_t) n_embd, bb.b.n_embd);
        for (int i = 0; i < 2; ++i) {
            t.assert_true(bb.b.tokens[i].has_embd);
            t.assert_equal(LLAMA_TOKEN_NULL, bb.b.tokens[i].id);
            t.assert_equal((size_t) i*n_embd, bb.b.tokens[i].embd_off);
            for (uint32_t j = 0; j < n_pos; ++j) {
                t.assert_equal(pos[j*2 + i], bb.b.tokens[i].pos[j]);
            }
        }
        t.assert_equal(100.0f, bb.b.embd[2]);
        t.assert_equal(101.0f, bb.b.embd[3]);

        llama_batch_allocr ba(n_pos);
        t.assert_true(ba.init(bb.b, vocab, false));
        llama_ubatch ub = ba.split_simple(2);
        const llama_pos expected[8] = {10, 11, 5, 6, 7, 8, 0, 0};
        for (int i = 0; i < 8; ++i) {
            t.assert_equal(expected[i], ub.pos[i]);
        }
    });

    t.test("token_and_embd_both_set", [&](testing & t) {
        // e.g. MTP hook batches
        llama_token token[2] = { 5, 6 };
        float       embd[4]  = { 0, 1, 100, 101 };
        llama_pos   pos[2]   = { 3, 4 };

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.token    = token;
        lb.embd     = embd;
        lb.pos      = pos;

        batch_builder bb(2, nullptr, 4, 1, /*n_vocab*/ 100);
        llama_batch_compat::init(bb.b, lb);

        for (int i = 0; i < 2; ++i) {
            t.assert_equal(token[i], bb.b.tokens[i].id);
            t.assert_true(bb.b.tokens[i].has_embd);
            t.assert_equal("one position per token", pos[i], bb.b.tokens[i].pos[0]);
        }
        t.assert_equal(100.0f, bb.b.embd[2]);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        const llama_batch & batch = ba.get_batch();
        t.assert_true("both kept", batch.token != nullptr && batch.embd != nullptr);
    });

    t.test("embd_row_width_override", [&](testing & t) {
        // encoder input (e.g. eagle3/dflash) is wider than the decoder input
        const uint32_t n_embd_enc = 6;
        float embd[2*n_embd_enc];
        for (int i = 0; i < 2*6; ++i) {
            embd[i] = (float) i;
        }

        llama_batch lb = {};
        lb.n_tokens = 2;
        lb.embd     = embd;

        batch_builder bb(2, nullptr, 4, 1, 0, n_embd_enc);
        llama_batch_compat::init(bb.b, lb, n_embd_enc);

        t.assert_equal((size_t) n_embd_enc, bb.b.n_embd);
        t.assert_equal((size_t) 2*n_embd_enc, bb.b.embd.size());
        t.assert_equal((size_t) n_embd_enc, bb.b.tokens[1].embd_off);
        t.assert_equal(6.0f, bb.b.embd[n_embd_enc]);

        llama_batch_allocr ba(1);
        t.assert_true(ba.init(bb.b, vocab, false));
        llama_ubatch ub = ba.split_simple(2);
        t.assert_equal("ubatch uses the encoder stride", 6.0f, ub.embd[n_embd_enc]);
    });
}

static void test_mtp_embd_width(testing & t) {
    t.test("mtp_keeps_n_embd_inp_and_takes_state_at_n_embd_out", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd             = 64;
        hparams.n_deepstack_layers = 2;   // makes n_embd_inp() = 64 + 64*2 = 192
        hparams.n_embd_out_impl    = 96;  // makes n_embd_out() = 96

        t.assert_equal("default context uses n_embd_inp (deepstack-aware)",
                (size_t) 192, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context keeps n_embd_inp for the token embeddings",
                (size_t) 192, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context takes the target hidden state at n_embd_out",
                (size_t) 96, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_MTP, hparams));

        t.assert_equal("default context takes no state",
                (size_t) 0, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_DEFAULT, hparams));
    });

    t.test("mtp_state_falls_back_to_n_embd_when_no_override", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd = 64; // no deepstack, no n_embd_out_impl override

        t.assert_equal((size_t) 64, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_LLAMA, hparams));
        t.assert_equal((size_t) 64, llama_batch_ext_select_n_embd_state(LLAMA_CONTEXT_TYPE_MTP, hparams));
    });

    t.test("dflash_uses_n_embd_inp_enc", [&](testing & t) {
        llama_hparams hparams = {};
        hparams.n_embd              = 64;
        hparams.n_embd_inp_enc_impl = 128; // makes n_embd_inp_enc() = 128
        hparams.n_embd_out_impl     = 96;  // makes n_embd_out() = 96

        t.assert_equal("DFlash uses the encoder input width",
                (size_t) 128, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_DFLASH, hparams));

        t.assert_equal("other archs ignore n_embd_inp_enc",
                (size_t) 64, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_DEFAULT, LLM_ARCH_LLAMA, hparams));

        t.assert_equal("MTP context does not change the DFlash input width",
                (size_t) 128, llama_batch_ext_select_n_embd_inp(LLAMA_CONTEXT_TYPE_MTP, LLM_ARCH_DFLASH, hparams));
    });
}

int main(int argc, char ** argv) {
    testing t;

    const char * verbose = getenv("LLAMA_TEST_VERBOSE");
    if (verbose) {
        t.verbose = std::string(verbose) == "1";
    }
    if (!t.verbose) {
        llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    }

    if (argc > 1) {
        t.set_filter(argv[1]);
    }

    t.test("init",           test_init);
    t.test("content_types",  test_content_types);
    t.test("mixed",          test_mixed);
    t.test("compat",         test_compat);
    t.test("split",          test_split);
    t.test("keep_tail",      test_keep_tail);
    t.test("split_order",    test_split_order);
    t.test("mrope",          test_mrope);
    t.test("mtp_embd_width", test_mtp_embd_width);

    return t.summary();
}
