#pragma once

#include "llama.h"
#include "llama-cparams.h"

#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <set>
#include <type_traits>
#include <vector>

#if defined(__GNUC__)
#    define LLAMA_ATTRIBUTE_NOINLINE __attribute__((noinline))
#else
#    define LLAMA_ATTRIBUTE_NOINLINE
#endif

#if defined(_MSC_VER)
#    include <intrin.h>
#endif

// index of the lowest set bit, x != 0
static inline int ctz64(uint64_t x) {
#if defined(_MSC_VER)
    unsigned long i;
#if defined(_WIN64)
    _BitScanForward64(&i, x);
    return (int) i;
#else
    if (_BitScanForward(&i, (unsigned long) x)) {
        return (int) i;
    }
    _BitScanForward(&i, (unsigned long) (x >> 32));
    return (int) i + 32;
#endif
#else
    return __builtin_ctzll(x);
#endif
}

struct llama_kv_cell_ext {
    // 2D spatial positions, typically used for M-RoPE
    llama_pos x = 0;
    llama_pos y = 0;

    // when tok = LLAMA_TOKEN_NULL when the cell is produced by embedding input (i.e. multimodal)
    // use case: n-gram embeddings hash
    llama_token tok = LLAMA_TOKEN_NULL;

    // Distance to the last position this row could attend to in a bidirectional forward.
    llama_pos lookahead = 0;

    // return true if the current 2D spatial position is greater than other
    bool is_2d_gt(llama_pos ox, llama_pos oy) const {
        return (y > oy) || (y == oy && x > ox);
    }

    void reset() {
        static_assert(std::is_trivially_copyable_v<llama_kv_cell_ext>);

        *this = llama_kv_cell_ext{};
    }
};

// the data of one slice of a ubatch, used to build the cell rows of the kv_rows attention (see ggml_flash_attn_ext_rows)
struct llama_kv_rows_slice {
    std::vector<llama_seq_id> seq_ids; // the sequences whose cells form the list of the slice

    // min position of the cells that are not masked by the SWA (-1 if all cells are kept)
    llama_pos p_min = -1;
};

struct llama_kv_cell_shift {
    std::array<llama_pos, 4> v = {}; // [t, y, x, other]

    llama_pos & t()     { return v[0]; }
    llama_pos & y()     { return v[1]; }
    llama_pos & x()     { return v[2]; }
    llama_pos & other() { return v[3]; }

    llama_pos t()     const { return v[0]; }
    llama_pos y()     const { return v[1]; }
    llama_pos x()     const { return v[2]; }
    llama_pos other() const { return v[3]; }

    llama_pos axis(uint32_t dim) const {
        assert(dim < v.size());
        return v[dim];
    }

    bool is_zero() const {
        return v == std::array<llama_pos, 4>{};
    }

    void reset() {
        v = {};
    }
};

// meta information about KV cells that can be part of multiple sequences at the same time
// TODO: add unit tests
class llama_kv_cells {
public:
    using seq_set_t = std::bitset<LLAMA_MAX_SEQ>;

    // the key get_seq_keys writes for a column whose cell does not carry the sequence
    static constexpr llama_pos MASK_INVALID_KEY = -1;

    void reset() {
        for (uint32_t i = 0; i < pos.size(); ++i) {
            pos[i]   = -1;
            ext[i].reset();
            shift[i].reset();
            seq[i].reset();
        }

        has_shift = false;

        used.clear();

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_pos[s].clear();
            std::fill(seq_bits[s].begin(), seq_bits[s].end(), 0);
        }
    }

    void reset_shift() {
        has_shift = false;

        for (uint32_t i = 0; i < shift.size(); ++i) {
            shift[i].reset();
        }
    }

    uint32_t size() const {
        return pos.size();
    }

    void resize(uint32_t n) {
        pos.resize(n);
        ext.resize(n);
        shift.resize(n);
        seq.resize(n);

        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            seq_bits[s].clear();
        }

        reset();
    }

    bool is_empty(uint32_t i) const {
        assert(i < pos.size());
        assert((pos[i] < 0 && pos[i] == -1) || pos[i] >= 0);

        return pos[i] == -1;
    }

    uint32_t get_used() const {
        return used.size();
    }

    // the index of the first cell that is used
    // return 0 if no cells are used
    uint32_t used_min() const {
        return used.empty() ? 0 : *used.begin();
    }

    // the index of the last cell that is used + 1
    // return 0 if no cells are used
    uint32_t used_max_p1() const {
        return used.empty() ? 0 : *used.rbegin() + 1;
    }

    bool get_has_shift() const {
        return has_shift;
    }

    // move cell isrc to idst (used during defrag)
    //void mv(uint32_t isrc, uint32_t idst) {
    //    assert(isrc < pos.size());
    //    assert(idst < pos.size());

    //    assert(pos[idst] == -1);
    //    assert(pos[isrc] != -1);

    //    pos  [idst] = pos  [isrc];
    //    shift[idst] = shift[isrc];
    //    seq  [idst] = seq  [isrc];

    //    pos  [isrc] = -1;
    //    shift[isrc] =  0;
    //    seq  [isrc].reset();

    //    used.erase (isrc);
    //    used.insert(idst);
    //}

    // copy the state of cells [i, i + n) (used for save/restore the state of the cells)
    llama_kv_cells cp(uint32_t i, uint32_t n) const {
        assert(i + n <= pos.size());

        llama_kv_cells res;

        res.resize(n);

        for (uint32_t j = 0; j < n; ++j) {
            const auto idx = i + j;

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx].is_zero());
        }

        return res;
    }

    // copy the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    llama_kv_cells cp(const std::vector<uint32_t> & idxs) const {
        llama_kv_cells res;

        res.resize(idxs.size());

        for (uint32_t j = 0; j < idxs.size(); ++j) {
            const auto idx = idxs[j];

            res.pos[j] = pos[idx];
            res.ext[j] = ext[idx];
            res.seq[j] = seq[idx];

            assert(shift[idx].is_zero());
        }

        return res;
    }

    // set the state of cells [i, i + other.pos.size()) (used for save/restore the state of the cells)
    void set(uint32_t i, const llama_kv_cells & other) {
        assert(i + other.pos.size() <= pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = i + j;

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(i + j);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(i + j);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(i + j);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(i + j);
            }

            assert(shift[idx].is_zero());
        }
    }

    // set the state of cells [idxs[0], idxs[1], ..., idxs[idxs.size() - 1])
    void set(const std::vector<uint32_t> & idxs, const llama_kv_cells & other) {
        assert(idxs.size() == other.pos.size());

        for (uint32_t j = 0; j < other.pos.size(); ++j) {
            const auto idx = idxs[j];

            if (pos[idx] == -1 && other.pos[j] != -1) {
                used.insert(idx);
            }

            if (pos[idx] != -1 && other.pos[j] == -1) {
                used.erase(idx);
            }

            if (pos[idx] != -1) {
                seq_pos_rm(idx);
            }

            pos[idx] = other.pos[j];
            ext[idx] = other.ext[j];
            seq[idx] = other.seq[j];

            if (pos[idx] != -1) {
                seq_pos_add(idx);
            }

            assert(shift[idx].is_zero());
        }
    }

    // clear a non-empty cell
    void rm(uint32_t i) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);
        seq[i].reset();

        pos[i] = -1;
        ext[i].reset();
        shift[i].reset();

        used.erase(i);
    }

    // note: call only if the cell has seq_id
    // return true if the cell becomes empty
    bool seq_rm(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(seq[i].test(seq_id));
        assert(pos[i] != -1);
        assert(seq_id >= 0);

        seq[i].reset(seq_id);
        seq_pos_dec(seq_id, i);

        if (seq[i].none()) {
            pos[i] = -1;
            ext[i].reset();
            shift[i].reset();

            used.erase(i);

            return true;
        }

        return false;
    }

    // remove seq_id from its cells at a position in [p0, p1), visiting only the cells of seq_id, in cell order
    // returns the first cell that became empty, or size() if none did
    uint32_t seq_rm_range(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
        assert(seq_id >= 0);

        const auto &   bits    = seq_bits[seq_id];
        const uint32_t n_words = std::min<uint32_t>((used_max_p1() + 63)/64, bits.size());

        uint32_t first_empty = size();
        for (uint32_t w = 0; w < n_words; ++w) {
            for (uint64_t b = bits[w]; b != 0; b &= b - 1) {
                const uint32_t i = 64*w + ctz64(b);
                if (pos_in(i, p0, p1) && seq_rm(i, seq_id) && first_empty == size()) {
                    first_empty = i;
                }
            }
        }

        return first_empty;
    }

    // return true if the cell becomes empty (i.e. it did not contain seq_id before the call)
    bool seq_keep(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());

        if (seq[i].test(seq_id)) {
            seq_pos_rm(i);
            seq[i].reset();

            seq[i].set(seq_id);
            seq_pos_inc(seq_id, i);

            return false;
        }

        if (seq[i].any()) {
            seq_pos_rm(i);
            seq[i].reset();

            pos[i] = -1;
            ext[i].reset();
            shift[i].reset();

            used.erase(i);

            return true;
        }

        assert(pos[i] == -1);

        return false;
    }

    // number of different sequences in the cell
    int seq_count(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return seq[i].count();
    }

    // the full set of sequences this cell is visible to
    const seq_set_t & seq_get_all(uint32_t i) const {
        assert(i < pos.size());

        return seq[i];
    }

    // check if the cell contains seq_id
    bool seq_has(uint32_t i, llama_seq_id seq_id) const {
        assert(i < pos.size());
        assert(seq_id >= 0);

        return seq[i].test(seq_id);
    }

    // the (pos, cell) pairs of sequence seq_id, ordered by position
    const std::set<std::pair<llama_pos, uint32_t>> & seq_pos_get(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id];
    }

    // the token of the cell of sequence seq_id at the largest position <= p
    // when several cells share that position, the one with the highest index wins
    // return LLAMA_TOKEN_NULL if the sequence has no cell at or before p
    // note: used by n-gram input embeddings to recover the tokens preceding a ubatch
    llama_token seq_pos_tok_le(llama_seq_id seq_id, llama_pos p) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];

        auto it = sp.upper_bound({ p, std::numeric_limits<uint32_t>::max() });
        if (it == sp.begin()) {
            return LLAMA_TOKEN_NULL;
        }

        return ext[(--it)->second].tok;
    }

    // number of cache cells that contain seq_id.
    // seq_id < 0 counts all non-empty cells.
    uint32_t seq_token_count(llama_seq_id seq_id) const {
        if (seq_id < 0) {
            return get_used();
        }

        uint32_t result = 0;
        for (const uint32_t i : used) {
            if (seq[i].test(seq_id)) {
                ++result;
            }
        }
        return result;
    }

    // note: call only if the cell is not empty and the seq_id is not in the cell
    void seq_add(uint32_t i, llama_seq_id seq_id) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        assert(!seq[i].test(seq_id));

        seq[i].set(seq_id);
        seq_pos_inc(seq_id, i);
    }

    // return the sequence id of this cell
    // note: call only for cells with exactly one sequence
    llama_seq_id seq_get(uint32_t i) const {
        assert(seq[i].count() == 1);

        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                return s;
            }
        }

        return -1;
    }

    // number of cells that contain seq_id
    uint32_t seq_n_cells(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        return seq_pos[seq_id].size();
    }

    // number of cells that contain seq_id at a position >= p_min
    // walks the side of the set nearer to p_min, as if each position held one cell (an SWA ring keeps few cells below it)
    uint32_t seq_n_cells(llama_seq_id seq_id, llama_pos p_min) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        const auto & sp = seq_pos[seq_id];
        if (sp.empty()) {
            return 0;
        }

        const auto lb = sp.lower_bound({ p_min, 0 });

        const int64_t n_below_est = (int64_t) p_min - sp.begin()->first;
        const int64_t n_above_est = (int64_t) sp.rbegin()->first - p_min;

        return n_below_est < n_above_est ? sp.size() - std::distance(sp.begin(), lb) : std::distance(lb, sp.end());
    }

    // get the lists of the cells that contain any of the sequences of each slice, in cell order
    // one list of max `n_per_seq` for each slice, padded with the cells that follow its last cell, below `n_kv`, then with -1
    // `n_kv` is the number of rows of the K/V views the lists index
    // the cells of slice s at a position below slices[s].p_min are skipped
    LLAMA_ATTRIBUTE_NOINLINE
    void get_seq_cells(const std::vector<llama_kv_rows_slice> & slices, int32_t * data, int64_t n_per_seq, uint32_t n_kv) const {
        assert(slices.size() >= 1);

        // the listed cells are below used_max_p1()
        GGML_ASSERT(used_max_p1() <= n_kv && n_kv <= size());

        const int64_t n_slices = (int64_t) slices.size();

        const uint32_t n_words = (used_max_p1() + 63)/64;

        for (int64_t s = 0; s < n_slices; ++s) {
            const llama_pos pm = slices[s].p_min;

            int32_t * dst = data + s*n_per_seq;
            int32_t * end = dst + n_per_seq;

            for (uint32_t w = 0; w < n_words; ++w) {
                uint64_t word = 0;
                for (const llama_seq_id seq_id : slices[s].seq_ids) {
                    const auto & bits = seq_bits[seq_id];
                    if (w < bits.size()) {
                        word |= bits[w];
                    }
                }

                for (uint64_t b = word; b != 0; b &= b - 1) {
                    const int32_t i = 64*w + ctz64(b);
                    if (pos[i] >= pm) {
                        GGML_ASSERT(dst < end);
                        *dst++ = i;
                    }
                }
            }

            // pad with the cells after the last one: the mask hides them (the list holds every cell the slice attends to, in
            // cell order), and the end of the list stays consecutive, which backends read like the dense cache; -1 from
            // n_kv on, as some backends copy only the n_kv rows of the K/V views
            int32_t next = dst > data + s*n_per_seq ? dst[-1] + 1 : 0;
            for (; dst < end && next < (int32_t) n_kv; ++dst, ++next) {
                *dst = next;
            }

            std::fill(dst, end, -1);
        }
    }

    // the position of each listed cell that carries seq_id, MASK_INVALID_KEY for others: rows[j] is the cell of
    // column j (negative for padding), or column j itself when rows is null; false if a cell carries several sequences
    bool get_seq_keys(llama_seq_id seq_id, const int32_t * rows, int64_t n, llama_pos * keys) const {
        assert(seq_id >= 0 && seq_id < LLAMA_MAX_SEQ);

        const std::vector<uint64_t> shared = shared_words();

        return rows ? get_seq_keys_rows(seq_id, rows, n, shared, keys) : get_seq_keys_dense(seq_id, n, shared, keys);
    }

    // the minimum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_min(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].begin()->first;
    }

    // the maximum position of sequence seq_id currently present in any of the cells
    // return -1 if the sequence is not present
    llama_pos seq_pos_max(llama_seq_id seq_id) const {
        assert(seq_id >= 0);
        assert(seq_id < LLAMA_MAX_SEQ);

        if (seq_pos[seq_id].empty()) {
            return -1;
        }

        return seq_pos[seq_id].rbegin()->first;
    }

    // note: call only if the cell is not empty
    llama_pos pos_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return pos[i];
    }

    const llama_kv_cell_ext & ext_get(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return ext[i];
    }

    // note: call only if the cell is not empty
    llama_pos get_shift(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i].t();
    }

    llama_pos get_shift(uint32_t i, uint32_t dim) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i].axis(dim);
    }

    const llama_kv_cell_shift & get_shift_ext(uint32_t i) const {
        assert(i < pos.size());
        assert(pos[i] != -1);

        return shift[i];
    }

    // check if a cell is not empty and its position is within [p0, p1)
    bool pos_in(uint32_t i, llama_pos p0, llama_pos p1) const {
        assert(i < pos.size());

        return pos[i] >= p0 && pos[i] < p1;
    }

    // set the position of an empty cell
    // does not modify "has_shift"
    // note: call only if the cell is empty
    void pos_set(uint32_t i, llama_pos p) {
        assert(i < pos.size());
        assert(pos[i] == -1);
        assert(seq[i].none());

        pos[i] = p;

        used.insert(i);
    }

    void ext_set(uint32_t i, llama_kv_cell_ext p) {
        assert(i < ext.size());
        ext[i] = p;
    }

    void set_lookahead(uint32_t i, llama_pos last) {
        assert(pos[i] >= 0 && last >= pos[i]);
        ext[i].lookahead = last - pos[i];
    }

    // pos[i] = pos[i] + d
    // for decoder M-RoPE/iM-RoPE, ext holds the active spatial axes and the 4th axis is unused
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    bool pos_add(uint32_t i, llama_pos d, bool shift_ext = false) {
        llama_kv_cell_shift delta;
        delta.t() = d;

        if (shift_ext) {
            // Move the shared M-RoPE origin while preserving relative image-grid offsets.
            delta.y() = d;
            delta.x() = d;
        }

        return pos_shift(i, delta);
    }

    bool pos_shift(uint32_t i, const llama_kv_cell_shift & d) {
        assert(i < pos.size());
        assert(pos[i] != -1);

        seq_pos_rm(i);

        pos[i]     += d.t();
        ext[i].y   += d.y();
        ext[i].x   += d.x();

        shift[i].t()     += d.t();
        shift[i].y()     += d.y();
        shift[i].x()     += d.x();
        shift[i].other() += d.other();

        has_shift = true;

        if (pos[i] < 0) {
            seq[i].reset();
            pos[i] = -1;
            ext[i].reset();
            shift[i].reset();

            used.erase(i);

            return true;
        }

        seq_pos_add(i);

        return false;
    }

    // pos[i] = pos[i] / d
    // sets "has_shift" to true
    // note: call only if the cell is not empty
    void pos_div(uint32_t i, int d, bool shift_ext = false) {
        assert(i < pos.size());
        assert(pos[i] != -1);
        GGML_ASSERT(!shift_ext && "pos_div() is not supported for multi-axis M-RoPE shifts");

        const llama_pos p_old = pos[i];

        seq_pos_rm(i);

        pos[i]   /= d;
        shift[i].t() += p_old - pos[i];

        seq_pos_add(i);

        has_shift = true;
    }

private:
    bool has_shift = false;

    // set of indices of used cells (i.e. pos[i] != -1, allowed to not have any seq_id)
    std::set<uint32_t> used;

    std::vector<llama_pos> pos;

    // stores extra info per cell
    std::vector<llama_kv_cell_ext> ext;

    // this array accumulates any applied shifts to the pos array since the last reset_shift() call
    // this is used to queue multiple updates to the pos array, which in the end can be applied in one go:
    //
    //   cells.pos_add(x, shift_x);
    //   cells.pos_div(y, shift_y);
    //   ...
    //
    //   if (cells.has_shift()) {
    //      for (int i = 0; i < n; ++i) {
    //          auto shift_i = cells.get_shift(i);
    //          ...
    //      }
    //      cells.reset_shift();
    //   }
    //
    std::vector<llama_kv_cell_shift> shift;

    // the bitset seq[i] tells us which sequences are currently occupying the i-th cell
    std::vector<seq_set_t> seq;

    // the set seq_pos[s] holds one (pos, cell) pair per cell that carries sequence s, ordered by position
    // this way seq_pos[s].begin() and seq_pos[s].rbegin() give us the min/max positions currently in the cache
    // and upper_bound() on a position finds the nearest cell of the sequence in logarithmic time
    //
    // the cell index is part of the key because a position can occur more than once for the same seq:
    //  - during performing a cache reuse via (rm + add)
    //  - some vision models have input embeddings with repeating positions
    //
    std::set<std::pair<llama_pos, uint32_t>> seq_pos[LLAMA_MAX_SEQ];

    // bit i of seq_bits[s] is set if cell i carries sequence s (the transpose of `seq`), used to build the cell lists
    // allocated on the first cell of the sequence, so the copies made by cp() never allocate it
    std::vector<uint64_t> seq_bits[LLAMA_MAX_SEQ];

    // bit i of word i/64 is set if cell i carries more than one sequence, over the used cells
    std::vector<uint64_t> shared_words() const {
        const size_t n_words = (used_max_p1() + 63)/64;

        std::vector<uint64_t> once(n_words, 0);
        std::vector<uint64_t> twice(n_words, 0);
        for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
            add_shared_bits(seq_bits[s], once, twice);
        }

        return twice;
    }

    static void add_shared_bits(const std::vector<uint64_t> & bits, std::vector<uint64_t> & once, std::vector<uint64_t> & twice) {
        const size_t n_words = std::min(bits.size(), once.size());
        for (size_t w = 0; w < n_words; ++w) {
            twice[w] |= once[w] & bits[w];
            once[w]  |= bits[w];
        }
    }

    // the positions of the cells set in `word`, the cells 64*w onwards
    void put_word_positions(uint64_t word, uint32_t w, llama_pos * keys) const {
        for (uint64_t b = word; b != 0; b &= b - 1) {
            const uint32_t i = 64*w + ctz64(b);
            keys[i] = pos[i];
        }
    }

    bool get_seq_keys_dense(llama_seq_id seq_id, int64_t n, const std::vector<uint64_t> & shared, llama_pos * keys) const {
        std::fill(keys, keys + n, MASK_INVALID_KEY);

        const auto & bits = seq_bits[seq_id];
        // the cells from used_max_p1() on are empty and carry no sequence
        const int64_t n_words = std::min<int64_t>((n + 63)/64, (int64_t) shared.size());
        for (int64_t w = 0; w < n_words; ++w) {
            const int64_t  n_left = n - 64*w;
            const uint64_t valid  = n_left >= 64 ? ~0ull : (1ull << n_left) - 1;
            if (shared[w] & valid) {
                return false;
            }
            put_word_positions(w < (int64_t) bits.size() ? bits[w] & valid : 0, (uint32_t) w, keys);
        }

        return true;
    }

    bool get_seq_keys_rows(llama_seq_id seq_id, const int32_t * rows, int64_t n, const std::vector<uint64_t> & shared,
                           llama_pos * keys) const {
        const auto & bits = seq_bits[seq_id];
        for (int64_t j = 0; j < n; ++j) {
            keys[j] = MASK_INVALID_KEY;
            const int32_t c = rows[j];
            if (c < 0) {
                continue;
            }
            const size_t   w    = c/64;
            const uint64_t mask = 1ull << (c%64);
            if (w < shared.size() && (shared[w] & mask)) {
                return false;
            }
            if (w < bits.size() && (bits[w] & mask)) {
                keys[j] = pos[c];
            }
        }

        return true;
    }

    // helper functions for updating `seq_pos` and `seq_bits`, once cell at a time:

    void seq_pos_dec(llama_seq_id s, uint32_t i) {
        const auto n = seq_pos[s].erase({ pos[i], i });
        assert(n == 1);
        GGML_UNUSED(n);

        seq_bits[s][i/64] &= ~(1ull << (i%64));
    }

    void seq_pos_inc(llama_seq_id s, uint32_t i) {
        seq_pos[s].insert({ pos[i], i });

        if (seq_bits[s].empty()) {
            seq_bits[s].assign((pos.size() + 63)/64, 0);
        }

        seq_bits[s][i/64] |= 1ull << (i%64);
    }

    // remove cell i
    void seq_pos_rm(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_dec(s, i);
            }
        }
    }

    // add cell i
    void seq_pos_add(uint32_t i) {
        for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
            if (seq[i].test(s)) {
                seq_pos_inc(s, i);
            }
        }
    }
};

using llama_kv_cells_vec = std::vector<llama_kv_cells>;
