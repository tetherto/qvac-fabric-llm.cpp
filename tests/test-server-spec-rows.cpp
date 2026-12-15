#include "server-spec-rows.h"

#include <cstdio>
#include <vector>

static int n_failed = 0;

static void expect(const char * name, const std::vector<int32_t> & got, const std::vector<int32_t> & want) {
    if (got == want) {
        return;
    }
    printf("FAIL %s: got", name);
    for (const int32_t n : got) {
        printf(" %d", n);
    }
    printf("\n");
    n_failed++;
}

// slots with neighboring ids from first_id on, each with room for depth rows
static std::vector<server_spec_rows> slots_of(int32_t first_id, const std::vector<int32_t> & n_rows, int32_t depth) {
    std::vector<server_spec_rows> slots;
    for (size_t i = 0; i < n_rows.size(); ++i) {
        slots.push_back({ first_id + (int32_t) i, n_rows[i], depth });
    }
    return slots;
}

static const int32_t n_rows_batch = 2048;
static const int32_t depth        = 8;
static const double  top_8_of_128 = 8.0 / 128.0; // a row reads the weights of 8 of 128 experts
static const double  no_experts   = 1.0;

static std::vector<int32_t> pad_rows(const std::vector<server_spec_rows> & slots, bool sequential) {
    return server_spec_pad_rows(slots, sequential, n_rows_batch, top_8_of_128);
}

// one shorter draft among eight slots: two rows bring the step from three ubatches to one
static void test_short_draft_is_padded() {
    const auto slots = slots_of(0, { 8, 8, 8, 6, 8, 8, 8, 8 }, depth);
    expect("sequential", pad_rows(slots, true),  { 0, 0, 0, 2, 0, 0, 0, 0 });
    expect("any order",  pad_rows(slots, false), { 0, 0, 0, 2, 0, 0, 0, 0 });
}

// drafts of every length, as a drafter that stops at low confidence returns them
static void test_mixed_drafts_are_padded() {
    const auto slots = slots_of(0, { 1, 5, 8, 3, 2, 8, 4, 6 }, depth);
    expect("sequential", pad_rows(slots, true),  { 7, 3, 0, 5, 6, 0, 4, 2 });
    expect("any order",  pad_rows(slots, false), { 7, 3, 0, 5, 6, 0, 4, 2 });
}

// One slot drafts and thirty-one do not. With sequential ids its draft cuts the others into two more ubatches, which
// read most of the weights again each, so 217 rows are cheaper.
static void test_single_draft_among_many() {
    std::vector<int32_t> n_rows(32, 1);
    n_rows[5] = 8;
    std::vector<int32_t> all_at_eight(32, 7);
    all_at_eight[5] = 0;
    expect("sequential", pad_rows(slots_of(0, n_rows, depth), true), all_at_eight);
}

static void test_equal_rows_need_nothing() {
    const auto slots = slots_of(3, { 4, 4, 4, 4 }, depth);
    expect("sequential", pad_rows(slots, true), { 0, 0, 0, 0 });
}

// a slot without room for more rows keeps its own, the others still meet at the longest
static void test_slot_without_room_keeps_its_rows() {
    std::vector<server_spec_rows> slots = slots_of(0, { 8, 3, 8, 2, 8, 5, 8, 8 }, depth);
    slots[1].n_rows_max = 3;
    expect("sequential", pad_rows(slots, true), { 0, 0, 0, 6, 0, 3, 0, 0 });
}

// two generating slots whose ids are not neighbors, with nothing between them that could take rows: the gap ends the
// run of a sequential memory whatever the rows are, while a memory that takes any sequences gains one ubatch
static void test_gap_in_ids() {
    const std::vector<server_spec_rows> slots = { { 0, 8, depth }, { 2, 7, depth } };
    expect("sequential", pad_rows(slots, true),  { 0, 0 });
    expect("any order",  pad_rows(slots, false), { 0, 1 });
}

// n_first generating slots, n_idle idle ones that cost n_restore rows each to bring back, n_last generating slots
static std::vector<server_spec_rows> with_idle_gap(int32_t n_first, int32_t n_idle, int32_t n_last, int32_t n_rows, int32_t n_restore) {
    std::vector<server_spec_rows> slots;
    for (int32_t i = 0; i < n_first + n_idle + n_last; ++i) {
        const bool idle = i >= n_first && i < n_first + n_idle;
        slots.push_back({ i, idle ? 0 : n_rows, depth, idle ? n_restore : 0 });
    }
    return slots;
}

static std::vector<int32_t> gap_rows(int32_t n_first, int32_t n_idle, int32_t n_last, int32_t n_rows) {
    std::vector<int32_t> rows(n_first + n_idle + n_last, 0);
    std::fill(rows.begin() + n_first, rows.begin() + n_first + n_idle, n_rows);
    return rows;
}

// Two runs of four slots with eight rows each read most of the weights each. With the two idle slots between them
// they are one ubatch, which reads them once.
static void test_gap_between_large_runs_is_bridged() {
    expect("sequential", pad_rows(with_idle_gap(4, 2, 4, 8, 0), true),  gap_rows(4, 2, 4, 8));
    expect("any order",  pad_rows(with_idle_gap(4, 2, 4, 8, 0), false), gap_rows(4, 2, 4, 0));
}

// Two slots with two rows each read an eighth of the weights each. One ubatch with the twelve rows of the six idle
// slots between them would read more than both, so they stay apart. Without experts every ubatch reads all weights,
// and the same gap is bridged.
static void test_gap_between_small_runs_stays_open() {
    const auto slots = with_idle_gap(1, 6, 1, 2, 0);
    expect("top 8 of 128", pad_rows(slots, true), gap_rows(1, 6, 1, 0));
    expect("no experts",   server_spec_pad_rows(slots, true, n_rows_batch, no_experts), gap_rows(1, 6, 1, 2));
}

// An idle slot with a long context is brought back from a large state. Two of them between the large runs still
// pay at 60 rows each, at 250 rows each they do not.
static void test_restore_counts_against_bridging() {
    expect("60 rows to bring back",  pad_rows(with_idle_gap(4, 2, 4, 8, 60),  true), gap_rows(4, 2, 4, 8));
    expect("250 rows to bring back", pad_rows(with_idle_gap(4, 2, 4, 8, 250), true), gap_rows(4, 2, 4, 0));
}

// the shorter neighbor is padded and the gap bridged in one decision
static void test_gap_between_unequal_neighbors() {
    std::vector<server_spec_rows> slots = with_idle_gap(1, 1, 1, 8, 0);
    slots[2].n_rows = 5;
    expect("sequential", pad_rows(slots, true), { 0, 8, 3 });
}

// nine idle slots would take 72 rows, more than the two ubatches of eight rows read together
static void test_large_gap_is_left_open() {
    expect("sequential", pad_rows(with_idle_gap(1, 9, 1, 8, 0), true), gap_rows(1, 9, 1, 0));
}

static void test_idle_slot_without_room() {
    std::vector<server_spec_rows> slots = with_idle_gap(4, 1, 4, 8, 0);
    slots[4].n_rows_max = 7;
    expect("sequential", pad_rows(slots, true), gap_rows(4, 1, 4, 0));
}

static void test_batch_without_room() {
    const auto slots = slots_of(0, { 8, 8, 8, 6, 8, 8, 8, 8 }, depth);
    expect("no room", server_spec_pad_rows(slots, true, 63, top_8_of_128), std::vector<int32_t>(8, 0));
    expect("room",    server_spec_pad_rows(slots, true, 64, top_8_of_128), { 0, 0, 0, 2, 0, 0, 0, 0 });
}

static const server_spec_rows_memory ragged_memory      = { true,  true  };
static const server_spec_rows_memory any_order_memory   = { true,  false };
static const server_spec_rows_memory equal_only_memory  = { false, false };

// drafts of every length on a target whose ubatches take sequences of any length: no row saves a ubatch
static void test_ragged_target_adds_no_rows() {
    const auto slots = slots_of(0, { 1, 5, 8, 3, 2, 8, 4, 6 }, depth);
    expect("ragged", server_spec_pad_rows(slots, ragged_memory, n_rows_batch, top_8_of_128), std::vector<int32_t>(8, 0));
    if (server_spec_rows_pay(ragged_memory) || !server_spec_rows_pay(equal_only_memory)) {
        printf("FAIL rows pay for the wrong memory\n");
        n_failed++;
    }
}

// drafts of two lengths in slots 0 and 2: a target that keeps sequential ids in a ubatch has two ubatches either way,
// one that takes any sequences of one length saves a ubatch with one row
static void test_equal_only_target_keeps_the_sequence_order() {
    const std::vector<server_spec_rows> slots = { { 0, 8, depth }, { 2, 7, depth } };
    expect("sequential ids", server_spec_pad_rows(slots, equal_only_memory, n_rows_batch, top_8_of_128), { 0, 0 });
    expect("any order",      server_spec_pad_rows(slots, any_order_memory,  n_rows_batch, top_8_of_128), { 0, 1 });

    const auto mixed = slots_of(0, { 1, 5, 8, 3, 2, 8, 4, 6 }, depth);
    expect("mixed drafts", server_spec_pad_rows(mixed, equal_only_memory, n_rows_batch, top_8_of_128), { 7, 3, 0, 5, 6, 0, 4, 2 });
}

int main() {
    test_short_draft_is_padded();
    test_ragged_target_adds_no_rows();
    test_equal_only_target_keeps_the_sequence_order();
    test_mixed_drafts_are_padded();
    test_single_draft_among_many();
    test_equal_rows_need_nothing();
    test_slot_without_room_keeps_its_rows();
    test_gap_in_ids();
    test_gap_between_large_runs_is_bridged();
    test_gap_between_small_runs_stays_open();
    test_restore_counts_against_bridging();
    test_gap_between_unequal_neighbors();
    test_large_gap_is_left_open();
    test_idle_slot_without_room();
    test_batch_without_room();

    if (n_failed > 0) {
        printf("%d checks failed\n", n_failed);
        return 1;
    }
    printf("all checks passed\n");
    return 0;
}
