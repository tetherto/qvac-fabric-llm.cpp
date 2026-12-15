#include "speculative-inject.h"

#include <cstdio>
#include <vector>

static int n_failed = 0;

static const int32_t n_ubatch = 8;

static void expect(const char * name, const std::vector<size_t> & got, const std::vector<size_t> & want) {
    if (got == want) {
        return;
    }
    printf("FAIL %s: got", name);
    for (const size_t n : got) {
        printf(" %zu", n);
    }
    printf("\n");
    n_failed++;
}

// the chunks of sequences with these numbers of rows, one sequence after another in the batch
static std::vector<common_speculative_inject_chunk> chunks_of(const std::vector<int32_t> & n_rows) {
    std::vector<common_speculative_inject_chunk> chunks;
    int32_t beg = 0;
    for (size_t s = 0; s < n_rows.size(); ++s) {
        common_speculative_inject_add_chunks(chunks, (llama_seq_id) s, beg, n_rows[s], n_ubatch);
        beg += n_rows[s];
    }
    return chunks;
}

static std::vector<size_t> rows_of(const std::vector<common_speculative_inject_chunk> & chunks) {
    std::vector<size_t> n_rows;
    for (const auto & chunk : chunks) {
        n_rows.push_back((size_t) chunk.n_rows);
    }
    return n_rows;
}

// a step of drafted decoding: the rows of every sequence go into one decode
static void test_sequences_share_a_decode() {
    const auto chunks = chunks_of({ 2, 2, 2, 2 });
    expect("chunks", rows_of(chunks), { 2, 2, 2, 2 });
    expect("plan", common_speculative_inject_plan(chunks, n_ubatch), { 4 });
}

static void test_unequal_sequences_share_a_decode() {
    const auto chunks = chunks_of({ 3, 1, 2 });
    expect("plan", common_speculative_inject_plan(chunks, n_ubatch), { 3 });
}

// the next sequence waits for the following decode when its rows do not fit
static void test_decode_takes_what_fits() {
    const auto chunks = chunks_of({ 3, 3, 3, 3 });
    expect("plan", common_speculative_inject_plan(chunks, n_ubatch), { 2, 2 });
}

// a prompt longer than a ubatch: its pieces stay in decodes of their own, the last one takes the next sequence along
static void test_long_sequence_is_cut_at_the_ubatch() {
    const auto chunks = chunks_of({ 19, 2 });
    expect("chunks", rows_of(chunks), { 8, 8, 3, 2 });
    expect("plan", common_speculative_inject_plan(chunks, n_ubatch), { 1, 1, 2 });
}

static void test_chunk_rows_follow_the_batch() {
    const auto chunks = chunks_of({ 10, 4 });
    const bool in_order = chunks[0].beg == 0 && chunks[1].beg == 8 && chunks[2].beg == 10 && chunks[2].seq_id == 1;
    if (!in_order || common_speculative_inject_count_rows(chunks, 1, 2) != 6) {
        printf("FAIL chunk rows: first rows %d %d %d\n", chunks[0].beg, chunks[1].beg, chunks[2].beg);
        n_failed++;
    }
}

static void test_nothing_to_inject() {
    expect("plan", common_speculative_inject_plan({}, n_ubatch), {});
}

int main() {
    test_sequences_share_a_decode();
    test_unequal_sequences_share_a_decode();
    test_decode_takes_what_fits();
    test_long_sequence_is_cut_at_the_ubatch();
    test_chunk_rows_follow_the_batch();
    test_nothing_to_inject();

    printf("%s\n", n_failed == 0 ? "all checks passed" : "some checks failed");
    return n_failed == 0 ? 0 : 1;
}
