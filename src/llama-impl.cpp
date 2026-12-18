#include "llama-impl.h"
#include "llama-mmap.h"

#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <bitset>
#include <cinttypes>
#include <climits>
#include <cstdarg>
#include <cstring>
#include <memory>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <vector>

// the page tracker below needs mincore() to tell resident pages; elsewhere every gather hints all its rows, as before it
#if defined(__linux__) || defined(__APPLE__)
#include <sys/mman.h>
#include <unistd.h>
#define LLAMA_PREFETCH_TRACK 1
#else
#define LLAMA_PREFETCH_TRACK 0
#endif

struct llama_logger_state {
    ggml_log_callback log_callback = llama_log_callback_default;
    void * log_callback_user_data = nullptr;
};

static llama_logger_state g_logger_state;

static size_t llama_page_size() {
#if defined(__linux__) || defined(__APPLE__)
    static const size_t page = (size_t) std::max<long>(1, sysconf(_SC_PAGESIZE));
#else
    static const size_t page = 4096;
#endif
    return page;
}

#if LLAMA_PREFETCH_TRACK
// the pages of a lazy tensor that need no prefetch hint: one bit a page, set once mincore found the page resident or once
// llama_prefetch_rows hinted it
// a gather of a few rows of a large mmap'd table costs one madvise per row, ~0.9 us each on an M5 Ultra. qwen4exp's 11.5 GB
// PLE n-gram table: 0.45 ms a step at 8 requests, nearly all of it on pages that are resident.
// llama_prefetch_rows_init checks the whole tensor once (~0.2 us a page on macOS, 0.15 s for that table) and maps the
// resident pages into the process, then a cursor checks a few words again on each call, the whole tensor every
// LLAMA_PREFETCH_RECHECK_US, so an evicted page is hinted again. The hint never changes what is read
static constexpr int64_t LLAMA_PREFETCH_RECHECK_US = 600ll*1000*1000;

// the rows of a gather up to which the cache lines of resident rows are prefetched too: their random misses then overlap
// instead of coming one after another in the gather. qwen4exp's PLE gather at 8 requests (~540 rows): 0.18 -> 0.06 ms
static constexpr size_t LLAMA_PREFETCH_CACHE_ROWS = 8192;

struct llama_prefetch_pages {
    std::mutex            mtx;  // the gathers of one tensor take turns, those of other tensors do not wait
    std::vector<uint64_t> bits;
    uintptr_t first  = 0; // the first page of the tensor
    size_t    npage  = 0;
    size_t    cursor = 0; // the next word to check
    int64_t   t_last = 0; // the time the cursor has caught up to
};

// the state of each tensor that llama_prefetch_rows_init or a gather saw, until llama_prefetch_rows_release (the model's
// destructor) drops it. g_prefetch_mtx guards the map only
static std::mutex g_prefetch_mtx;
static std::unordered_map<const ggml_tensor *, std::shared_ptr<llama_prefetch_pages>> g_prefetch_pages;

// set the bits of words [w0, w1) from the residency of their pages
static void llama_prefetch_check(llama_prefetch_pages & st, size_t w0, size_t w1) {
    std::fill(st.bits.begin() + w0, st.bits.begin() + w1, 0);
#if defined(__APPLE__)
    using mincore_vec_t = char;
#else
    using mincore_vec_t = unsigned char;
#endif
    const size_t page = llama_page_size();
    const size_t p0   = w0*64;
    const size_t p1   = std::min(w1*64, st.npage);
    if (p0 >= p1) {
        return;
    }
    std::vector<mincore_vec_t> vec(p1 - p0);
    if (mincore((void *) ((st.first + p0)*page), (p1 - p0)*page, vec.data()) != 0) {
        return; // unknown: the pages are hinted on their next use
    }
    for (size_t p = p0; p < p1; ++p) {
        st.bits[p/64] |= (uint64_t) (vec[p - p0] & 1) << (p%64);
    }
}

// the state of the tensor, locked: made or re-made (reset, or the tensor's data moved) from the residency of its pages
static std::unique_lock<std::mutex> llama_prefetch_pages_of(const ggml_tensor * tensor, bool reset, std::shared_ptr<llama_prefetch_pages> & out) {
    {
        std::lock_guard<std::mutex> lock(g_prefetch_mtx);
        auto & sp = g_prefetch_pages[tensor];
        if (!sp) {
            sp = std::make_shared<llama_prefetch_pages>();
        }
        out = sp;
    }
    std::unique_lock<std::mutex> lock(out->mtx);

    const size_t page  = llama_page_size();
    const auto   first = (uintptr_t) tensor->data / page;
    const size_t npage = ((uintptr_t) tensor->data + ggml_nbytes(tensor) + page - 1)/page - first;

    auto & st = *out;
    if (reset || st.first != first || st.npage != npage) {
        st.bits.assign((npage + 63)/64, 0);
        st.first  = first;
        st.npage  = npage;
        st.cursor = 0;
        st.t_last = ggml_time_us();
        llama_prefetch_check(st, 0, st.bits.size());
    }
    return lock;
}
#endif // LLAMA_PREFETCH_TRACK

// map the resident pages of the tensor into this process
// the first touch of a resident page in a fresh mapping is a soft fault, ~2.6 us on an M5 Ultra: the gathers of the first
// minutes would take one for nearly every row instead of the hint, which maps the page too. madvise over a range maps its
// resident pages at ~0.45 us a page (0.23 us on 4 threads) and reads the others ahead, so it covers runs of resident pages
// only. Linux maps with MADV_POPULATE_READ, where it exists
#if LLAMA_PREFETCH_TRACK
static void llama_prefetch_map_resident(const llama_prefetch_pages & st) {
#if defined(__APPLE__) || (defined(__linux__) && defined(MADV_POPULATE_READ))
#if defined(__APPLE__)
    const int advice = MADV_WILLNEED;
#else
    const int advice = MADV_POPULATE_READ;
#endif
    const size_t page = llama_page_size();

    // runs of resident pages, up to 1024 pages (16 MiB with 16 KiB pages) each
    std::vector<std::pair<size_t, size_t>> runs;
    for (size_t p = 0; p < st.npage;) {
        if (st.bits[p/64] == 0 && p%64 == 0) {
            p += 64;
            continue;
        }
        if (!(st.bits[p/64] >> (p%64) & 1)) {
            ++p;
            continue;
        }
        size_t q = p;
        while (q < st.npage && q - p < 1024 && (st.bits[q/64] >> (q%64) & 1)) {
            ++q;
        }
        runs.emplace_back(p, q - p);
        p = q;
    }

    const size_t n_threads = std::min<size_t>(4, (runs.size() + 15)/16);
    auto work = [&](size_t t) {
        for (size_t i = t; i < runs.size(); i += n_threads) {
            madvise((void *) ((st.first + runs[i].first)*page), runs[i].second*page, advice);
        }
    };
    std::vector<std::thread> threads;
    for (size_t t = 1; t < n_threads; ++t) {
        threads.emplace_back(work, t);
    }
    if (n_threads > 0) {
        work(0);
    }
    for (auto & th : threads) {
        th.join();
    }
#else
    GGML_UNUSED(st);
#endif
}
#endif // LLAMA_PREFETCH_TRACK

static bool llama_prefetch_usable(const ggml_tensor * tensor) {
    return tensor && tensor->data && tensor->buffer && ggml_backend_buffer_is_host(tensor->buffer) && ggml_is_matrix(tensor);
}

void llama_prefetch_rows_init(const ggml_tensor * tensor) {
#if LLAMA_PREFETCH_TRACK
    if (!llama_prefetch_usable(tensor)) {
        return;
    }

    std::shared_ptr<llama_prefetch_pages> sp;

    const int64_t t0   = ggml_time_us();
    const auto    lock = llama_prefetch_pages_of(tensor, true, sp);
    const int64_t t1   = ggml_time_us();
    const auto  & st   = *sp;

    llama_prefetch_map_resident(st);

    size_t n_resident = 0;
    for (const uint64_t w : st.bits) {
        n_resident += std::bitset<64>(w).count();
    }
    LLAMA_LOG_INFO("%s: %zu of %zu pages of '%s' resident (checked in %.1f ms, mapped in %.1f ms)\n", __func__, n_resident, st.npage,
            tensor->name, (t1 - t0)/1000.0, (ggml_time_us() - t1)/1000.0);
#else
    GGML_UNUSED(tensor);
#endif
}

void llama_prefetch_rows_release(const ggml_tensor * tensor) {
#if LLAMA_PREFETCH_TRACK
    std::lock_guard<std::mutex> lock(g_prefetch_mtx);
    g_prefetch_pages.erase(tensor);
#else
    GGML_UNUSED(tensor);
#endif
}

void llama_prefetch_rows(const ggml_tensor * tensor, const int32_t * rows, size_t n_rows) {
    if (n_rows == 0 || !llama_prefetch_usable(tensor)) {
        return;
    }

    const size_t row_bytes = ggml_row_size(tensor->type, tensor->ne[0]);
    const auto * base = (const char *) tensor->data;
    const size_t page = llama_page_size();

    std::vector<llama_memory_range> mr;
    mr.reserve(n_rows);
#if LLAMA_PREFETCH_TRACK
    {
        std::shared_ptr<llama_prefetch_pages> sp;
        const auto lock = llama_prefetch_pages_of(tensor, false, sp);
        auto     & st   = *sp;

        // check again the words due since t_last
        const int64_t n_words = (int64_t) st.bits.size();
        const int64_t t_now   = ggml_time_us();
        const int64_t n_due   = std::min(t_now - st.t_last, LLAMA_PREFETCH_RECHECK_US) * n_words / LLAMA_PREFETCH_RECHECK_US;
        if (n_due > 0) {
            const size_t w0 = st.cursor;
            const size_t w1 = std::min<size_t>(w0 + n_due, n_words);
            llama_prefetch_check(st, w0, w1);
            if ((int64_t) (w1 - w0) < n_due) {
                llama_prefetch_check(st, 0, n_due - (w1 - w0));
            }
            st.cursor = (w0 + n_due) % n_words;
            st.t_last = n_due == n_words ? t_now : st.t_last + n_due * LLAMA_PREFETCH_RECHECK_US / n_words;
        }

        for (size_t i = 0; i < n_rows; ++i) {
            GGML_ASSERT(rows[i] >= 0 && rows[i] < tensor->ne[1]);
            const char * addr = base + (size_t) rows[i] * tensor->nb[1];
            const size_t p0 = (uintptr_t) addr/page - st.first;
            const size_t p1 = ((uintptr_t) addr + row_bytes - 1)/page - st.first;
            bool known = true;
            for (size_t p = p0; p <= p1; ++p) {
                known = known && (st.bits[p/64] >> (p%64) & 1);
                st.bits[p/64] |= (uint64_t) 1 << (p%64);
            }
            if (!known) {
                mr.push_back({ addr, row_bytes });
            }
#if defined(__GNUC__) || defined(__clang__)
            else if (n_rows <= LLAMA_PREFETCH_CACHE_ROWS) {
                // bring the lines of a resident row into the cache now: the gather then finds them there instead of
                // taking one miss after another (~0.3 us a row of a table this size)
                const uintptr_t l0 = (uintptr_t) addr & ~(uintptr_t) 63;
                const uintptr_t l1 = ((uintptr_t) addr + row_bytes - 1) & ~(uintptr_t) 63;
                for (uintptr_t l = l0; l <= l1; l += 64) {
                    __builtin_prefetch((const void *) l, 0, 3);
                }
            }
#endif
        }
    }
#else
    // no residency to check: every row is hinted
    GGML_UNUSED(page);
    for (size_t i = 0; i < n_rows; ++i) {
        GGML_ASSERT(rows[i] >= 0 && rows[i] < tensor->ne[1]);
        mr.push_back({ base + (size_t) rows[i] * tensor->nb[1], row_bytes });
    }
#endif

    llama_prefetch(std::move(mr));
}

time_meas::time_meas(int64_t & t_acc, bool disable) : t_start_us(disable ? -1 : ggml_time_us()), t_acc(t_acc) {}

time_meas::~time_meas() {
    if (t_start_us >= 0) {
        t_acc += ggml_time_us() - t_start_us;
    }
}

void llama_log_get(ggml_log_callback * log_callback, void ** user_data) {
    ggml_log_get(log_callback, user_data);
}

void llama_log_set(ggml_log_callback log_callback, void * user_data) {
    ggml_log_set(log_callback, user_data);
    g_logger_state.log_callback = log_callback ? log_callback : llama_log_callback_default;
    g_logger_state.log_callback_user_data = user_data;
}

static void llama_log_internal_v(ggml_log_level level, const char * format, va_list args) {
    level = level >= ggml_log_get_thread_min_level() ? level : GGML_LOG_LEVEL_DEBUG;
    va_list args_copy;
    va_copy(args_copy, args);
    char buffer[128];
    int len = vsnprintf(buffer, 128, format, args);
    if (len < 128) {
        g_logger_state.log_callback(level, buffer, g_logger_state.log_callback_user_data);
    } else {
        char * buffer2 = new char[len + 1];
        vsnprintf(buffer2, len + 1, format, args_copy);
        buffer2[len] = 0;
        g_logger_state.log_callback(level, buffer2, g_logger_state.log_callback_user_data);
        delete[] buffer2;
    }
    va_end(args_copy);
}

void llama_log_internal(ggml_log_level level, const char * format, ...) {
    va_list args;
    va_start(args, format);
    llama_log_internal_v(level, format, args);
    va_end(args);
}

void llama_log_callback_default(ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    fputs(text, stderr);
    fflush(stderr);
}

void llama_clear_tensor_data(ggml_tensor * t, size_t offset, size_t size) {
    static const std::vector<uint8_t> zeros(1024*1024, 0);

    // not all backend buffers implement ggml_backend_tensor_memset(), so write zeros instead
    // TODO: make this a generic fallback in `ggml_backend_tensor_memset` when `set_tensor` is available
    for (size_t ofs = 0; ofs < size; ofs += zeros.size()) {
        ggml_backend_tensor_set(t, zeros.data(), offset + ofs, std::min(size - ofs, zeros.size()));
    }
}

void replace_all(std::string & s, const std::string & search, const std::string & replace) {
    if (search.empty()) {
        return;
    }
    std::string builder;
    builder.reserve(s.length());
    size_t pos = 0;
    size_t last_pos = 0;
    while ((pos = s.find(search, last_pos)) != std::string::npos) {
        builder.append(s, last_pos, pos - last_pos);
        builder.append(replace);
        last_pos = pos + search.length();
    }
    builder.append(s, last_pos, std::string::npos);
    s = std::move(builder);
}

std::string format(const char * fmt, ...) {
    va_list ap;
    va_list ap2;
    va_start(ap, fmt);
    va_copy(ap2, ap);
    int size = vsnprintf(NULL, 0, fmt, ap);
    GGML_ASSERT(size >= 0 && size < INT_MAX); // NOLINT
    std::vector<char> buf(size + 1);
    int size2 = vsnprintf(buf.data(), size + 1, fmt, ap2);
    GGML_ASSERT(size2 == size);
    va_end(ap2);
    va_end(ap);
    return std::string(buf.data(), size);
}

std::string llama_format_tensor_shape(const std::vector<int64_t> & ne) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%6" PRId64, ne.at(0));
    for (size_t i = 1; i < ne.size(); i++) {
        snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), ", %6" PRId64, ne.at(i));
    }
    return buf;
}

std::string llama_format_tensor_shape(const struct ggml_tensor * t) {
    char buf[256];
    snprintf(buf, sizeof(buf), "%6" PRId64, t->ne[0]);
    for (int i = 1; i < GGML_MAX_DIMS; i++) {
        snprintf(buf + strlen(buf), sizeof(buf) - strlen(buf), ", %6" PRId64, t->ne[i]);
    }
    return buf;
}

static std::string gguf_data_to_str(enum gguf_type type, const void * data, size_t i) {
    switch (type) {
        case GGUF_TYPE_UINT8:   return std::to_string(((const uint8_t  *)data)[i]);
        case GGUF_TYPE_INT8:    return std::to_string(((const int8_t   *)data)[i]);
        case GGUF_TYPE_UINT16:  return std::to_string(((const uint16_t *)data)[i]);
        case GGUF_TYPE_INT16:   return std::to_string(((const int16_t  *)data)[i]);
        case GGUF_TYPE_UINT32:  return std::to_string(((const uint32_t *)data)[i]);
        case GGUF_TYPE_INT32:   return std::to_string(((const int32_t  *)data)[i]);
        case GGUF_TYPE_UINT64:  return std::to_string(((const uint64_t *)data)[i]);
        case GGUF_TYPE_INT64:   return std::to_string(((const int64_t  *)data)[i]);
        case GGUF_TYPE_FLOAT32: return std::to_string(((const float    *)data)[i]);
        case GGUF_TYPE_FLOAT64: return std::to_string(((const double   *)data)[i]);
        case GGUF_TYPE_BOOL:    return ((const int8_t *)data)[i] != 0 ? "true" : "false";
        default:                return format("unknown type %d", type);
    }
}

std::string gguf_kv_to_str(const struct gguf_context * ctx_gguf, int i, size_t max_len) {
    const enum gguf_type type = gguf_get_kv_type(ctx_gguf, i);

    switch (type) {
        case GGUF_TYPE_STRING:
            return gguf_get_val_str(ctx_gguf, i);
        case GGUF_TYPE_ARRAY:
            {
                const enum gguf_type arr_type = gguf_get_arr_type(ctx_gguf, i);
                const size_t arr_n = gguf_get_arr_n(ctx_gguf, i);
                const void * data = arr_type == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx_gguf, i);
                std::string res = "[";
                size_t j = 0;
                for (; j < arr_n && res.size() <= max_len; j++) {
                    if (j > 0) {
                        res += ", ";
                    }
                    if (arr_type == GGUF_TYPE_STRING) {
                        const char * s = gguf_get_arr_str(ctx_gguf, i, j);
                        const size_t need = res.size() + 2 * strlen(s) + 2;
                        if (res.capacity() < need) {
                            res.reserve(std::max(need, 2 * res.capacity()));
                        }
                        res += '"';
                        for (; *s; s++) {
                            if (*s == '\\' || *s == '"') {
                                res += '\\';
                            }
                            res += *s;
                        }
                        res += '"';
                    } else if (arr_type == GGUF_TYPE_ARRAY) {
                        res += "???";
                    } else {
                        res += gguf_data_to_str(arr_type, data, j);
                    }
                }
                if (j == arr_n) {
                    res += "]";
                }
                return res;
            }
        default:
            return gguf_data_to_str(type, gguf_get_val_data(ctx_gguf, i), 0);
    }
}
