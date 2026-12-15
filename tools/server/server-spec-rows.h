#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

// --spec-draft-pad-rows
//
// A step verifies the drafts of all generating slots in one batch. The memory of a model with recurrent state splits
// that batch into ubatches of sequences with the same number of rows, and with one KV stream per slot also of
// neighboring sequence ids. Every ubatch is a pass over the weights that its rows read, so one slot with a shorter
// draft than its neighbors, or an idle slot between two generating ones, costs passes of its own.
//
// server_spec_pad_rows brings the generating slots to the rows of the longest one, and gives the idle slots between
// two generating slots the rows of those, wherever the step gets cheaper by it. The added rows are computed and then
// removed from the slot again, so a slot takes no more of them than its rollback depth and its context allow, and an
// idle slot is brought back to the state it had, which costs by the size of that state.

// rows of one slot in a step
struct server_spec_rows {
    int32_t id;                 // sequence id of the slot, the slots are given in ascending order
    int32_t n_rows;             // the sampled token and its draft, 0 for an idle slot
    int32_t n_rows_max;         // most rows the slot can hold in this step, n_rows when it cannot take more
    int32_t n_rows_restore = 0; // an idle slot: rows that cost as much as bringing it back after it took rows
};

// The cost of a ubatch in rows of a large batch, of which one takes about 0.3 ms on DGX Spark with Inkling 2 Mini:
// its graph and the draft that goes with it (about 35 ms), reading the weights of the experts that its rows pick
// (about 130 ms for all of them) and the rows themselves. Measured on steps of 13 to 240 rows in one to six ubatches.
static constexpr double SERVER_SPEC_ROWS_GRAPH   = 112.0;
static constexpr double SERVER_SPEC_ROWS_WEIGHTS = 424.0;

// Bytes of the state of an idle slot that take as long to bring back as one row. The state travels from host memory,
// 27 to 30 MB per ms on DGX Spark (about 80 MB for a slot with 500 tokens).
static constexpr size_t SERVER_SPEC_ROWS_STATE_BYTES = 8u * 1024u * 1024u;

static inline int32_t server_spec_rows_restore(size_t n_state_bytes) {
    return (int32_t) std::min<size_t>(n_state_bytes / SERVER_SPEC_ROWS_STATE_BYTES, INT32_MAX);
}

// expert_share: the share of the expert weights that one row reads, n_expert_used / n_expert, 1 without experts
static inline double server_spec_rows_ubatch_cost(int32_t n_rows, double expert_share) {
    const double share_read = 1.0 - std::pow(1.0 - expert_share, n_rows);
    return SERVER_SPEC_ROWS_GRAPH + SERVER_SPEC_ROWS_WEIGHTS * share_read + n_rows;
}

static inline int32_t server_spec_rows_longest(const std::vector<server_spec_rows> & slots) {
    int32_t n_rows = 0;
    for (const server_spec_rows & slot : slots) {
        n_rows = std::max(n_rows, slot.n_rows);
    }
    return n_rows;
}

static inline std::vector<int32_t> server_spec_rows_given(const std::vector<server_spec_rows> & slots) {
    std::vector<int32_t> n_rows;
    for (const server_spec_rows & slot : slots) {
        n_rows.push_back(slot.n_rows);
    }
    return n_rows;
}

// every generating slot at the rows of the longest one, as far as it can hold them
static inline std::vector<int32_t> server_spec_rows_padded(const std::vector<server_spec_rows> & slots) {
    const int32_t n_longest = server_spec_rows_longest(slots);

    std::vector<int32_t> n_rows;
    for (const server_spec_rows & slot : slots) {
        const bool generating = slot.n_rows > 0;
        n_rows.push_back(generating ? std::max(slot.n_rows, std::min(n_longest, slot.n_rows_max)) : 0);
    }
    return n_rows;
}

// index of the slot with rows before i, -1 if there is none
static inline int32_t server_spec_rows_prev(const std::vector<int32_t> & n_rows, int32_t i) {
    int32_t prev = i - 1;
    while (prev >= 0 && n_rows[prev] == 0) {
        --prev;
    }
    return prev;
}

// whether slot i goes on in the ubatch of the slot with rows before it: its neighbor, with the same rows
static inline bool server_spec_rows_continues(const std::vector<server_spec_rows> & slots, const std::vector<int32_t> & n_rows, int32_t i) {
    const int32_t prev = server_spec_rows_prev(n_rows, i);
    return prev >= 0 && slots[i].id == slots[prev].id + 1 && n_rows[i] == n_rows[prev];
}

// ubatches of a memory that keeps sequential sequence ids in a ubatch: runs of neighbors with the same rows
static inline double server_spec_rows_cost_runs(
        const std::vector<server_spec_rows> & slots, const std::vector<int32_t> & n_rows, double expert_share) {
    double  cost       = 0.0;
    int32_t n_rows_run = 0;
    for (int32_t i = 0; i < (int32_t) slots.size(); ++i) {
        if (n_rows[i] == 0) {
            continue;
        }
        if (n_rows_run > 0 && !server_spec_rows_continues(slots, n_rows, i)) {
            cost += server_spec_rows_ubatch_cost(n_rows_run, expert_share);
            n_rows_run = 0;
        }
        n_rows_run += n_rows[i];
    }
    return n_rows_run > 0 ? cost + server_spec_rows_ubatch_cost(n_rows_run, expert_share) : cost;
}

// ubatches of a memory that takes any sequences in a ubatch: one per number of rows
static inline double server_spec_rows_cost_lengths(std::vector<int32_t> n_rows, double expert_share) {
    n_rows.erase(std::remove(n_rows.begin(), n_rows.end(), 0), n_rows.end());
    std::sort(n_rows.begin(), n_rows.end());

    double cost  = 0.0;
    size_t first = 0;
    for (size_t i = 1; i <= n_rows.size(); ++i) {
        if (i == n_rows.size() || n_rows[i] != n_rows[first]) {
            cost += server_spec_rows_ubatch_cost((int32_t) (i - first) * n_rows[first], expert_share);
            first = i;
        }
    }
    return cost;
}

// bringing back the idle slots that took rows
static inline double server_spec_rows_cost_restore(const std::vector<server_spec_rows> & slots, const std::vector<int32_t> & n_rows) {
    double cost = 0.0;
    for (size_t i = 0; i < slots.size(); ++i) {
        const bool bridges = slots[i].n_rows == 0 && n_rows[i] > 0;
        cost += bridges ? slots[i].n_rows_restore : 0;
    }
    return cost;
}

// cost of a step with these rows, in rows of a large batch
static inline double server_spec_rows_cost(
        const std::vector<server_spec_rows> & slots, const std::vector<int32_t> & n_rows, bool sequential, double expert_share) {
    const double ubatches = sequential ? server_spec_rows_cost_runs(slots, n_rows, expert_share)
                                       : server_spec_rows_cost_lengths(n_rows, expert_share);
    return ubatches + server_spec_rows_cost_restore(slots, n_rows);
}

static inline int32_t server_spec_rows_sum(const std::vector<int32_t> & n_rows) {
    int32_t sum = 0;
    for (const int32_t n : n_rows) {
        sum += n;
    }
    return sum;
}

// whether the slots first + 1 .. last - 1 are idle slots with neighboring ids that can hold n_rows rows each
static inline bool server_spec_rows_gap_can_hold(const std::vector<server_spec_rows> & slots, int32_t first, int32_t last, int32_t n_rows) {
    for (int32_t i = first + 1; i <= last; ++i) {
        if (slots[i].id != slots[i - 1].id + 1) {
            return false;
        }
        if (i < last && slots[i].n_rows_max < n_rows) {
            return false;
        }
    }
    return true;
}

static inline std::vector<int32_t> server_spec_rows_with_gap_filled(std::vector<int32_t> n_rows, int32_t first, int32_t last) {
    for (int32_t i = first + 1; i < last; ++i) {
        n_rows[i] = n_rows[first];
    }
    return n_rows;
}

// The idle slots between two slots with the same rows take those rows too when the step gets cheaper by it: the two
// ubatches become one, against the rows of the idle slots and bringing those slots back. Two small ubatches read
// fewer weights apart than one ubatch with the rows of both and of the gap, so they stay apart. Only a memory that
// keeps sequential sequence ids in a ubatch has such gaps.
static inline void server_spec_rows_bridge_gaps(const std::vector<server_spec_rows> & slots, std::vector<int32_t> & n_rows, double expert_share) {
    for (int32_t last = 0; last < (int32_t) slots.size(); ++last) {
        const int32_t first = n_rows[last] > 0 ? server_spec_rows_prev(n_rows, last) : -1;
        if (first < 0 || first == last - 1 || n_rows[first] != n_rows[last] || !server_spec_rows_gap_can_hold(slots, first, last, n_rows[last])) {
            continue;
        }
        const std::vector<int32_t> n_filled = server_spec_rows_with_gap_filled(n_rows, first, last);
        if (server_spec_rows_cost(slots, n_filled, true, expert_share) < server_spec_rows_cost(slots, n_rows, true, expert_share)) {
            n_rows = n_filled;
        }
    }
}

static inline std::vector<int32_t> server_spec_rows_added(const std::vector<int32_t> & n_rows, const std::vector<int32_t> & n_given) {
    std::vector<int32_t> n_pad(n_rows.size());
    for (size_t i = 0; i < n_rows.size(); ++i) {
        n_pad[i] = n_rows[i] - n_given[i];
    }
    return n_pad;
}

// Rows to add to each slot.
// slots: the generating slots and the idle slots between them that could take rows, in ascending order of their ids
// sequential: the memory keeps sequential sequence ids in a ubatch (one KV stream per slot)
// n_rows_batch: rows the batch may hold
// expert_share: the share of the expert weights that one row reads, 1 without experts
static inline std::vector<int32_t> server_spec_pad_rows(
        const std::vector<server_spec_rows> & slots, bool sequential, int32_t n_rows_batch, double expert_share) {
    const std::vector<int32_t> n_given = server_spec_rows_given(slots);

    // with the rows as they are and with the generating slots at one length, each with the gaps bridged that pay
    std::vector<int32_t> n_plain = n_given;
    std::vector<int32_t> n_equal = server_spec_rows_padded(slots);
    if (sequential) {
        server_spec_rows_bridge_gaps(slots, n_plain, expert_share);
        server_spec_rows_bridge_gaps(slots, n_equal, expert_share);
    }

    const bool pays = server_spec_rows_cost(slots, n_equal, sequential, expert_share) < server_spec_rows_cost(slots, n_plain, sequential, expert_share);
    const std::vector<int32_t> & n_rows = pays ? n_equal : n_plain;

    if (server_spec_rows_sum(n_rows) > n_rows_batch) {
        return std::vector<int32_t>(slots.size(), 0);
    }
    return server_spec_rows_added(n_rows, n_given);
}

// what a ubatch of the target's memory holds, see llama_memory_takes_any_seqs and llama_memory_takes_any_lengths
struct server_spec_rows_memory {
    bool any_seqs;    // sequences whatever their ids are
    bool any_lengths; // sequences with different numbers of rows
};

// rows save a ubatch only where a ubatch needs its sequences at one number of rows
static inline bool server_spec_rows_pay(const server_spec_rows_memory & memory) {
    return !memory.any_lengths;
}

// Rows to add to each slot for the memory of the target: none where they save no ubatch, else those of
// server_spec_pad_rows with the order of sequence ids that the memory keeps in a ubatch.
static inline std::vector<int32_t> server_spec_pad_rows(
        const std::vector<server_spec_rows> & slots, const server_spec_rows_memory & memory, int32_t n_rows_batch, double expert_share) {
    if (!server_spec_rows_pay(memory)) {
        return std::vector<int32_t>(slots.size(), 0);
    }
    return server_spec_pad_rows(slots, !memory.any_seqs, n_rows_batch, expert_share);
}
