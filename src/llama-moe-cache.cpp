#include "llama-moe-cache.h"

#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-model.h"

#include "ggml-cpp.h"
#ifdef LLAMA_QWEN_APPLE_STREAMING
#include <cerrno>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/uio.h>
#include "../ggml/src/ggml-quants.h"
#include "ggml-metal.h"
#include "llama-coreml-lin.h"
#include <TargetConditionals.h>
#endif
#include "ggml-hexagon.h"
#include "../ggml/src/ggml-impl.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace {

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

#ifdef LLAMA_QWEN_APPLE_STREAMING
    bool count_batch = false;
#endif
    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
#ifdef LLAMA_QWEN_APPLE_STREAMING
        count_batch = getenv("QWEN_BATCH_COUNT") != nullptr;
#endif
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        const int from = list_of[s];
        if (from == c && s == tail[from]) {
            return;
        }
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() does not select, -1 if none
    int32_t candidate(int c, int32_t il) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (!is_selected(il, key_of[s])) {
                return s;
            }
        }
        return -1;
    }

    int32_t victim(int32_t il) const {
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            const double  score = std::ldexp((double) age, -c); // age/2^class
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

#ifdef LLAMA_QWEN_APPLE_STREAMING
    // A full layer occupies consecutive slots. Repair both maps before decode resumes.
    bool place_layer(int32_t il, int32_t base, bool * needed = nullptr) {
        int32_t * slots = slot_map[il];
        int32_t e = 0;
        while (e < n_expert && slots[e] == base + e) {
            ++e;
        }
        if (e == n_expert) {
            return false;
        }
        for (e = 0; e < n_expert; ++e) {
            if (needed) {
                if (slots[e] == base + e) {
                    needed[e] = false;
                }
                if (!needed[e]) {
                    continue;
                }
            }
            if (slots[e] < n_slots) {
                const int32_t old = slots[e];
                key_of[old] = -1;
                --n_filled;
                move(old, 0);
                slots[e] = empty;
            }
        }
        for (e = 0; e < n_expert; ++e) {
            if (needed && !needed[e]) {
                continue;
            }
            const int32_t s = base + e;
            const int32_t key = key_of[s];
            if (key >= 0) {
                slot_map[key_layer(key)][key_expert(key)] = empty;
            } else {
                ++n_filled;
            }
            key_of[s] = make_key(il, e);
            slots[e] = s;
            move(s, 0);
        }
        return true;
    }
#endif

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
#ifdef LLAMA_QWEN_APPLE_STREAMING
            // A batch installs each expert once, but several tokens may have selected it.
            if (n_tokens > 1 && count_batch) {
                crf[key] += std::count(ids, ids + n_ids, e) - 1;
            }
#endif
            if (slots[e] < n_slots) {
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        return true;
    }
};

// gate, up, down or gate_up, down
static std::vector<ggml_tensor *> llama_moe_cache_layer_experts(const llama_layer & layer) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { layer.ffn_gate_up_exps, layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps }) {
        if (t != nullptr) {
            res.push_back(t);
        }
    }
    return res;
}

static bool llama_moe_cache_same_layout(const std::vector<ggml_tensor *> & a, const std::vector<ggml_tensor *> & b) {
    if (a.size() != b.size()) {
        return false;
    }
    for (size_t i = 0; i < a.size(); ++i) {
        if (a[i]->type != b[i]->type || !ggml_are_same_shape(a[i], b[i]) || a[i]->nb[2] != b[i]->nb[2]) {
            return false;
        }
    }
    return true;
}

static bool llama_moe_cache_is_host_weight(const ggml_tensor * t) {
    return t->buffer != nullptr &&
        ggml_backend_buffer_get_usage(t->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS &&
        ggml_backend_buffer_is_host(t->buffer);
}

}

struct llama_moe_cache::impl {
    // a GPU with its own budget and banks, it caches the layers assigned to it
    struct device {
        ggml_backend_t backend;
        ggml_backend_buffer_type_t buft;
        bool is_hexagon = false;
        ggml_backend_hexagon_upload_experts_v1_t upload_experts = nullptr;
        ggml_backend_hexagon_upload_experts_v1_t pack_experts = nullptr;
        void (*submit)(ggml_backend_t) = nullptr;
        size_t host_bytes = 0; // host experts of the layers it caches
        double split = 0.0;    // share of the budget

        // banks and their views
        ggml_context_ptr ctx;
        ggml_backend_buffer_ptr buf;
        size_t buf_size = 0;
    };

    // layers of the same device with the same expert tensor layout share the banks and the LRU of a group
    struct group {
        int32_t id;                       // device
        std::vector<ggml_tensor *> ref;   // expert tensors of the first layer
        std::vector<int32_t> layers;
        std::vector<ggml_tensor *> banks; // device storage of all slots, one per expert tensor
        size_t host_bytes = 0;
        int32_t n_slots = 0;
        bool tiled_experts = false;
        moe_cache_lru lru;
    };

    struct layer {
#ifdef LLAMA_QWEN_APPLE_STREAMING
        struct source {
            int fd;
            size_t offset;
        };
        std::vector<source> sources;
        int32_t base = -1;
#endif
        int32_t ig = -1;                    // -1 if the layer is not cached
        ggml_tensor * slot_map = nullptr;   // I32 [1, n_expert] in host memory
        ggml_tensor * slot_map_cpu = nullptr; // looked up in place of slot_map by the graphs with a CPU part, if cpu_share > 0, its data is not used
        ggml_tensor * cpu_map  = nullptr;   // I32 [1, n_expert] in host memory, if cpu_share > 0
        std::vector<int32_t> cpu_experts;   // experts set in cpu_map
        uint32_t cpu_acc = 0;               // fraction of a miss carried over to the next plan, in 1/65536
        std::vector<ggml_tensor *> experts; // host expert tensors, in the order of the banks
    };

    struct binding {
        int32_t il;
        int32_t ip;           // index of the bank
        ggml_tensor * cached; // view of the bank used in place of the host experts
#ifdef LLAMA_QWEN_APPLE_STREAMING
        ggml_tensor * full = nullptr;
#endif
    };

    struct stats {
        size_t hits   = 0;
        size_t misses = 0;
        size_t cpu    = 0; // misses computed on the CPU
        size_t bytes  = 0;
        size_t parallel_uploads = 0;
        size_t overlapped_uploads = 0;
        int64_t route_us = 0;
        int64_t upload_us = 0;
    };

    static constexpr int64_t max_batch = 32;

    int32_t n_expert_used;

    stats stats_small; // up to 8 tokens per ubatch
    stats stats_large;
    stats stats_copy;  // experts copied from the cache for large batches

    std::vector<device> devices;
    std::vector<group> groups;
    std::vector<layer> layers;
    std::unordered_map<const ggml_tensor *, binding> bindings; // host experts -> cached experts
    std::unordered_map<const ggml_tensor *, std::pair<int32_t, bool>> layer_of; // slot map -> layer, and if the graph that looks it up has a CPU part

    std::vector<int32_t> ids;
    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    std::vector<ggml_backend_hexagon_expert_upload_v1> pending_uploads;

    float    cpu_share = 0.0f;
#ifdef LLAMA_QWEN_APPLE_STREAMING
    struct file_handle {
        int fd = -1;
        ~file_handle() {
            if (fd >= 0) {
                close(fd);
            }
        }
    } pack_file;
    std::shared_ptr<llama_coreml_lin> shared_expert;
    bool bank_io = false;
    static constexpr size_t max_queued_reads = TARGET_OS_OSX ? 12 : 8;
    struct queued_read {
        int fd;
        uint8_t * dst;
        size_t size;
        off_t offset;
    } queued_reads[max_queued_reads];
    dispatch_group_t prefetch_group = nullptr;
    bool prefetch_active = false;
    void finish_prefetch() {
        if (prefetch_active) {
            dispatch_group_wait(prefetch_group, DISPATCH_TIME_FOREVER);
            prefetch_active = false;
        }
    }

    // For long prompts, keep whole layers in the existing banks and alternate the last two
    // regions for the remaining layers. Each Metal matmul then sees only one layer of experts.
    static constexpr int64_t stream_min_tokens = 128;
    static constexpr int64_t whole_layer_min_tokens = 576;
    static constexpr size_t read_chunk = 2u << 20;
    bool stream_layers = false;
    std::vector<int32_t> identity;
    int32_t reading_layer = -1;

    bool can_stream(int32_t il) const {
        return stream_layers && size_t(il) < layers.size() && layers[il].base >= 0;
    }

    void read_layer(int32_t il, const bool * needed = nullptr) {
        const auto & l = layers[il];
        const auto & g = groups[l.ig];
        struct piece {
            int fd;
            size_t offset;
            size_t size;
            uint8_t * dst;
        };
        std::vector<piece> pieces;
        for (size_t p = 0; p < g.banks.size(); ++p) {
            const auto * bank = g.banks[p];
            auto * dst = (uint8_t *) bank->data + l.base*bank->nb[2];
            const auto & src = l.sources[p];
            const size_t stride = bank->nb[2];
            const int count = l.experts[p]->ne[2];
            int end = 0;
            while (end < count) {
                const int start = end++;
                if (needed && !needed[start]) {
                    continue;
                }
                while (end < count && (!needed || needed[end])) {
                    ++end;
                }
                for (size_t i = start*stride; i < end*stride; i += read_chunk) {
                    pieces.push_back({ src.fd, src.offset + i, std::min(read_chunk, end*stride - i), dst + i });
                }
            }
        }
        std::sort(pieces.begin(), pieces.end(), [](const piece & a, const piece & b) {
            return a.fd != b.fd ? a.fd < b.fd : a.offset < b.offset;
        });
        dispatch_apply_f(pieces.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), pieces.data(),
                [](void * data, size_t i) {
                    const auto & p = static_cast<piece *>(data)[i];
                    read_all(p.fd, p.dst, p.size, p.offset);
                });
    }

    void stream_layer(ggml_backend_t backend, ggml_tensor * dst, int32_t il) {
        const auto & l = layers[il];
        // Earlier graphs can still read the slots that we are about to reuse.
        ggml_backend_synchronize(backend);
        if (groups[l.ig].lru.place_layer(il, l.base)) {
            read_layer(il);
        }
        ggml_backend_tensor_set(dst, identity.data(), 0, ggml_nbytes(dst));

        if (!can_stream(il + 1)) {
            return;
        }
        const auto & next = layers[il + 1];
        if ((l.ig != next.ig || l.base != next.base) && groups[next.ig].lru.place_layer(il + 1, next.base)) {
            reading_layer = il + 1;
            prefetch_active = true;
            dispatch_group_async_f(prefetch_group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), this,
                    [](void * data) {
                        auto * self = static_cast<impl *>(data);
                        self->read_layer(self->reading_layer);
                    });
        }
    }

    void read_misses(const layer & l, const group & g) {
        auto read = [&](size_t i) {
            const size_t p = i % g.banks.size();
            const auto & f = fills[i / g.banks.size()];
            auto * b = g.banks[p];
            const auto & src = l.sources[p];
            read_all(src.fd, (uint8_t *) b->data + f.slot*b->nb[2], b->nb[2], src.offset + f.expert*b->nb[2]);
        };
        dispatch_apply_f(fills.size()*g.banks.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &read,
                         [](void * p, size_t i) { (*static_cast<decltype(read) *>(p))(i); });
    }

    struct accuracy_bin {
        int attempts = 0, hits = 0;
    };
    std::vector<accuracy_bin> confidence;
    const bool overlap_reads = getenv("QWEN_IO_JOIN") != nullptr;
    int calibration_layer = -1, calibration_bin = -1, calibration_id = -1;
    int prepared_layer = -1;
    std::vector<int32_t> prepared_ids;
    std::vector<uint8_t> prepared_bytes;
    std::vector<size_t> pack_base;
    static void read_all(int fd, uint8_t * dst, size_t count, off_t offset) {
        while (count) {
            ssize_t n = pread(fd, dst, count, offset);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n <= 0) {
                GGML_ABORT("short expert read at %lld", (long long)offset);
            }
            dst += n;
            offset += n;
            count -= n;
        }
    }
    bool mixed_pack = false;
    ggml_type gate_up_type = GGML_TYPE_Q3_K;
    ggml_type storage_type(const ggml_tensor * w) const {
        if (mixed_pack && (strstr(w->name, ".ffn_gate_exps.weight") || strstr(w->name, ".ffn_up_exps.weight"))) {
            if (w->type != GGML_TYPE_Q4_K) {
                throw std::runtime_error("mixed expert packing requires Q4_K gate and up tensors");
            }
            return gate_up_type;
        }
        return w->type;
    }
    size_t expert_size_of(const ggml_tensor * w) const {
        return mixed_pack ? ggml_row_size(storage_type(w), w->ne[0]) * w->ne[1] : w->nb[2];
    }
    void prepare_pack(const llama_model & model, const char * path, size_t total) {
        struct stat st;
        if (stat(path, &st) == 0) {
            if (size_t(st.st_size) != total) {
                throw std::runtime_error("unexpected expert pack size");
            }
            return;
        }
        for (const auto & layer : model.layers) {
            for (const auto * w : llama_moe_cache_layer_experts(layer)) {
                if (!w->data || !w->buffer || w->ne[2] % 8 || !ggml_is_contiguous(w) || !ggml_backend_buffer_is_host(w->buffer)) {
                    throw std::runtime_error("expert packing requires contiguous host weights in groups of eight");
                }
            }
        }
        std::string tmp = std::string(path) + ".partial";
        std::unique_ptr<FILE, decltype(&fclose)> file(fopen(tmp.c_str(), "ab+"), fclose);
        FILE * out = file.get();
        if (!out) {
            throw std::runtime_error("cannot create mixed expert pack");
        }
        if (fseeko(out, 0, SEEK_END) != 0) {
            throw std::runtime_error("cannot seek in expert pack");
        }
        size_t done = ftello(out);
        struct statvfs fs;
        if (done > total || fstatvfs(fileno(out), &fs) || uint64_t(fs.f_bavail) * fs.f_frsize < total - done + (1ull << 30)) {
            throw std::runtime_error("insufficient space for mixed expert pack");
        }
        for (size_t il = 0; il < model.layers.size(); il++) {
            auto ws = llama_moe_cache_layer_experts(model.layers[il]);
            if (ws.empty()) {
                continue;
            }
            size_t stride = 0;
            for (auto w : ws) {
                stride += expert_size_of(w);
            }
            constexpr int batch = 8;
            std::vector<uint8_t> block(batch * stride);
            for (int first = 0; first < ws[0]->ne[2]; first += batch) {
                size_t start = pack_base[il] + first * stride;
                if (start + block.size() <= done) {
                    continue;
                }
                if (done != start) {
                    if (ftruncate(fileno(out), start) != 0 || fseeko(out, start, SEEK_SET) != 0) {
                        throw std::runtime_error("cannot resume mixed pack");
                    }
                    done = start;
                }
                auto convert = [&](size_t j) {
                    auto dst = block.data() + j * stride;
                    std::vector<float> floats;
                    for (auto w : ws) {
                        const size_t sz = expert_size_of(w);
                        const auto * src = static_cast<const uint8_t *>(w->data) + (first + j) * w->nb[2];
                        if (storage_type(w) == w->type) {
                            memcpy(dst, src, sz);
                        } else {
                            floats.resize(w->ne[0] * w->ne[1]);
                            dequantize_row_q4_K((const block_q4_K *)src, floats.data(), floats.size());
                            if (gate_up_type == GGML_TYPE_Q2_K) {
                                quantize_row_q2_K_ref(floats.data(), (block_q2_K *)dst, floats.size());
                            } else {
                                quantize_row_q3_K_ref(floats.data(), (block_q3_K *)dst, floats.size());
                            }
                        }
                        dst += sz;
                    }
                };
                dispatch_apply_f(batch, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &convert,
                                 [](void * p, size_t j) { (*static_cast<decltype(convert) *>(p))(j); });
                if (fwrite(block.data(), 1, block.size(), out) != block.size() || fflush(out)) {
                    throw std::runtime_error("mixed pack write failed");
                }
                done += block.size();
            }
        }
        if (fclose(file.release()) || done != total || rename(tmp.c_str(), path)) {
            throw std::runtime_error("incomplete mixed expert pack");
        }
    }
    void open_pack(const llama_model & model, const char * path) {
        size_t total = 0;
        for (const auto & layer : model.layers) {
            pack_base.push_back(total);
            for (auto w : llama_moe_cache_layer_experts(layer)) {
                total += expert_size_of(w) * w->ne[2];
            }
        }
        prepare_pack(model, path, total);
        pack_file.fd = open(path, O_RDONLY);
        if (pack_file.fd < 0 || fcntl(pack_file.fd, F_NOCACHE, 1) < 0) {
            throw std::runtime_error("cannot open packed experts");
        }
        bank_io = true;
    }
#else
    static ggml_type storage_type(const ggml_tensor * w) { return w->type; }
    static size_t expert_size_of(const ggml_tensor * w) { return w->nb[2]; }
#endif
    uint32_t cpu_share_q = 0; // cpu_share in 1/65536, integer so that a simulator can reproduce the rounding
    int32_t  n_zero    = 0; // zero slots per group

    // LLAMA_MOE_CACHE_TRACE: the selected experts of each slot lookup, for a simulator of the cache
    FILE * trace = nullptr;
    bool timing = std::getenv("LLAMA_MOE_CACHE_TIMING") != nullptr;

    // slot maps in host memory
    ggml_context_ptr ctx_host;
    ggml_backend_buffer_ptr buf_host;
    size_t buf_host_size = 0;

    // views used by copy_experts
    ggml_context_ptr ctx_views;

    impl(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, bool automatic) :
            n_expert_used(model.hparams.n_expert_used_max()), layers(model.layers.size()), cpu_share(std::clamp(cpu_share, 0.0f, 1.0f)) {
#ifdef LLAMA_QWEN_APPLE_STREAMING
        const char * pack = getenv("QWEN_PACK_PATH");
        if (pack && *pack && !no_alloc && model.arch == LLM_ARCH_QWEN4EXP) {
            const char * mixed = getenv("QWEN_MIXED_PACK");
            if (mixed && strcmp(mixed, "q2") && strcmp(mixed, "q3")) {
                throw std::runtime_error("QWEN_MIXED_PACK must be q2 or q3");
            }
            mixed_pack = mixed != nullptr;
            if (mixed && !strcmp(mixed, "q2")) {
                gate_up_type = GGML_TYPE_Q2_K;
            }
            open_pack(model, pack);
            if (const char * dir = getenv("LLAMA_COREML_LIN_DIR")) {
                shared_expert = llama_coreml_lin_load(dir);
            }
        }
#endif
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backends[i]);
            const auto dev_type = ggml_backend_dev_type(dev);
            if (dev_type != GGML_BACKEND_DEVICE_TYPE_GPU && dev_type != GGML_BACKEND_DEVICE_TYPE_IGPU) {
                continue;
            }
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
            auto & d = devices.emplace_back();
            d.backend = backends[i];
            d.buft    = bufts[i];
            d.is_hexagon = reg != nullptr && std::strcmp(ggml_backend_reg_name(reg), "HTP") == 0;
            if (d.is_hexagon) {
                d.upload_experts = reinterpret_cast<ggml_backend_hexagon_upload_experts_v1_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_upload_experts_v1"));
                d.pack_experts = reinterpret_cast<ggml_backend_hexagon_upload_experts_v1_t>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_pack_experts_v1"));
                d.submit = reinterpret_cast<decltype(d.submit)>(
                    ggml_backend_reg_get_proc_address(reg, "ggml_backend_hexagon_stream_submit_v1"));
            }
        }
        if (devices.empty()) {
            throw std::runtime_error("MoE cache requires a GPU backend");
        }
        if (model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
            throw std::runtime_error("MoE cache does not support tensor parallelism");
        }
        if (model.hparams.n_expert == 0 || n_expert_used == 0) {
            throw std::runtime_error("MoE cache requires a MoE model");
        }

        // only cache layers that keep all of their experts in host memory, on the device the layer is assigned to
        for (size_t il = 0; il < model.layers.size(); ++il) {
            auto experts = llama_moe_cache_layer_experts(model.layers[il]);
            if (experts.empty() || !std::all_of(experts.begin(), experts.end(), llama_moe_cache_is_host_weight)) {
                continue;
            }
            const auto it_dev = std::find_if(devices.begin(), devices.end(), [&](const device & d) { return ggml_backend_get_device(d.backend) == model.dev_layer(il); });
            if (it_dev == devices.end()) {
                continue;
            }
            const int32_t id = (int32_t) (it_dev - devices.begin());
            auto it = std::find_if(groups.begin(), groups.end(), [&](const group & g) { return g.id == id && llama_moe_cache_same_layout(g.ref, experts); });
            if (it == groups.end()) {
                groups.emplace_back();
                it = groups.end() - 1;
                it->id  = id;
                it->ref = experts;
                it->tiled_experts = it_dev->is_hexagon && std::all_of(experts.begin(), experts.end(), [](const ggml_tensor * w) {
                    return (w->type == GGML_TYPE_Q2_K || w->type == GGML_TYPE_IQ2_XXS) &&
                           ggml_is_contiguous(w) && w->ne[1] % 32 == 0 && w->ne[3] == 1;
                });
            }
            it->layers.push_back(il);
            for (const ggml_tensor * t : experts) {
                it->host_bytes         += expert_size_of(t)*t->ne[2];
                devices[id].host_bytes += expert_size_of(t)*t->ne[2];
            }
        }
        if (groups.empty()) {
            LLAMA_LOG_WARN("%s: no layer has all of its experts in host memory, MoE cache is disabled\n", __func__);
            return;
        }
#if defined(LLAMA_QWEN_APPLE_STREAMING) && TARGET_OS_OSX
        const char * stream = getenv("QWEN_LAYER_STREAM");
        stream_layers = !no_alloc && !bank_io && cpu_share == 0.0f && devices.size() == 1 &&
                        model.arch == LLM_ARCH_QWEN4EXP && model.hparams.n_expert == 256 &&
                        stream && strcmp(stream, "1") == 0 && ggml_backend_metal_buft_is_shared(devices[0].buft);
#endif

        // with misses on the CPU, the n_zero slots after the cached ones stay zero: the device computes these misses as zero
        // one extra slot at the end, CUDA MMQ can read past the last expert
        n_zero = cpu_share > 0.0f ? std::min<int32_t>(n_expert_used, 64) : 0;
        auto alloc_size = [&](const group & g, int32_t n_slots) {
            const size_t alignment = ggml_backend_buft_get_alignment(devices[g.id].buft);
            size_t res = 0;
            for (const ggml_tensor * t : g.ref) {
                res += GGML_PAD(expert_size_of(t)*(n_slots + n_zero + 1), alignment);
            }
            return res;
        };

        // the budget is split among the devices with host experts like the layers, by the tensor split or by default by free memory
        const float * tensor_split = model.tensor_split();
        const bool split_by_free = tensor_split == nullptr ||
            std::all_of(tensor_split, tensor_split + model.n_devices(), [](float x) { return x == 0.0f; });
        double split_sum = 0.0;
        for (device & d : devices) {
            if (d.host_bytes == 0) {
                continue;
            }
            ggml_backend_dev_t dev = ggml_backend_get_device(d.backend);
            if (split_by_free) {
                size_t free;
                size_t total;
                ggml_backend_dev_memory(dev, &free, &total);
                d.split = (double) free;
            } else {
                const auto it = std::find_if(model.devices.begin(), model.devices.end(), [&](const llama_device & ld) { return ld.dev == dev; });
                GGML_ASSERT(it != model.devices.end());
                d.split = (double) tensor_split[it - model.devices.begin()];
            }
            split_sum += d.split;
        }
        if (split_sum == 0.0) {
            // the devices do not report their free memory
            for (device & d : devices) {
                d.split    = d.host_bytes > 0 ? 1.0 : 0.0;
                split_sum += d.split;
            }
        }

        // within a device the budget is split by the size of the experts, so each group caches the same fraction of its experts
        cpu_share_q = (uint32_t) std::lround(cpu_share*65536.0f);
        if (const char * path = getenv("LLAMA_MOE_CACHE_TRACE"); path != nullptr && *path != '\0') {
            trace = fopen(path, "wb");
            if (trace == nullptr) {
                throw std::runtime_error(std::string("failed to open the MoE cache trace ") + path);
            }
            write_trace_header(split_sum);
        }
        std::vector<size_t> n_tensors(devices.size(), 0);
        size_t n_tensors_host = 0;
        for (group & g : groups) {
            const device & d = devices[g.id];
            const int32_t n_expert  = g.ref[0]->ne[2];
            const size_t  budget    = (size_t) ((double) size*d.split/split_sum*g.host_bytes/d.host_bytes);
            const int32_t max_slots = g.layers.size()*n_expert;
            while (g.n_slots < max_slots && alloc_size(g, g.n_slots + 1) <= budget) {
                g.n_slots++;
            }
            if (g.n_slots < n_expert_used) {
                LLAMA_LOG_WARN("%s: MoE cache budget is too small for %zu layers, they are not cached\n", __func__, g.layers.size());
                g.n_slots = 0;
                continue;
            }
            g.lru.init(model.layers.size(), n_expert, g.n_slots);
#ifdef LLAMA_QWEN_APPLE_STREAMING
            if (stream_layers && g.n_slots >= n_expert) {
                n_tensors[g.id] += g.ref.size()*g.layers.size();
            }
#endif
            n_tensors[g.id] += g.ref.size() * (g.tiled_experts ? 1 : 1 + g.layers.size());
            n_tensors_host  += g.layers.size()*(n_zero > 0 ? 3 : 1); // slot maps and CPU map
        }
        if (n_tensors_host == 0) {
            if (automatic) {
                // an inactive cache: no layer is bound, so get_slot_map() and copy() find nothing
                LLAMA_LOG_INFO("%s: fitted budget is too small to hold the experts of one token, MoE cache is inactive\n", __func__);
                groups.clear();
                return;
            }
            throw std::runtime_error("MoE cache is too small to hold the experts of one token");
        }

        auto init_ctx = [](size_t n_tensors) {
            ggml_init_params params = {
                /*.mem_size   =*/ n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ nullptr,
                /*.no_alloc   =*/ true,
            };
            ggml_context_ptr res(ggml_init(params));
            if (!res) {
                throw std::runtime_error("failed to create the MoE cache context");
            }
            return res;
        };
        for (size_t id = 0; id < devices.size(); ++id) {
            if (n_tensors[id] > 0) {
                devices[id].ctx = init_ctx(n_tensors[id]);
            }
        }
        ctx_host  = init_ctx(n_tensors_host);
        ctx_views = init_ctx(2);

        ggml_backend_buffer_type_t buft_host = ggml_backend_cpu_buffer_type();
        const size_t alignment_host = ggml_backend_buft_get_alignment(buft_host);

        for (size_t ig = 0; ig < groups.size(); ++ig) {
            group & g = groups[ig];
            if (g.n_slots == 0) {
                continue;
            }
            ggml_context * ctx = devices[g.id].ctx.get();
            for (const ggml_tensor * t : g.ref) {
                ggml_tensor * bank = ggml_new_tensor_3d(ctx, storage_type(t), t->ne[0], t->ne[1], g.n_slots + n_zero + 1);
                GGML_ASSERT(bank->nb[2] == expert_size_of(t));
                ggml_format_name(bank, "moe_cache.%zu.%s", ig, t->name);
                g.banks.push_back(bank);
            }
            for (size_t i = 0; i < g.layers.size(); ++i) {
                const int32_t il = g.layers[i];
                layer & l = layers[il];
                l.ig      = (int32_t) ig;
                l.experts = llama_moe_cache_layer_experts(model.layers[il]);
#ifdef LLAMA_QWEN_APPLE_STREAMING
                const int32_t n = g.lru.n_expert;
                if (stream_layers && g.n_slots >= n && n == 256) {
                    for (const auto * w : l.experts) {
                        size_t offset = 0;
                        const int fd = model.mapped_expert_file(w, offset);
                        if (fd < 0 || !ggml_is_contiguous(w) || w->ne[2] != n || w->ne[3] != 1) {
                            break;
                        }
                        l.sources.push_back({ fd, offset });
                    }
                    if (l.sources.size() == l.experts.size()) {
                        const int32_t capacity = g.n_slots/n;
                        const int32_t keep = std::max(0, capacity - 2);
                        const int32_t idx = int32_t(i);
                        l.base = n*(idx < keep ? idx : keep + (idx - keep) % (capacity - keep));
                    }
                }
#endif
                for (size_t ip = 0; ip < l.experts.size(); ++ip) {
                    ggml_tensor * bank   = g.banks[ip];
                    ggml_tensor * cached = bank;
                    if (!g.tiled_experts) {
                        cached = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], g.n_slots + n_zero, bank->nb[1], bank->nb[2], 0);
                        ggml_format_name(cached, "moe_cache.%s", l.experts[ip]->name);
                    }
                    bindings[l.experts[ip]] = { il, (int32_t) ip, cached };
#ifdef LLAMA_QWEN_APPLE_STREAMING
                    if (can_stream(il)) {
                        auto * full = ggml_view_3d(ctx, bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], l.base*bank->nb[2]);
                        ggml_format_name(full, "moe_layer.%s", l.experts[ip]->name);
                        bindings[l.experts[ip]].full = full;
                    }
#endif
                }
                l.slot_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                ggml_format_name(l.slot_map, "moe_cache.slot_map-%d", il);
                layer_of[l.slot_map] = { il, false };
                buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map), alignment_host);
                if (n_zero > 0) {
                    l.slot_map_cpu = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.slot_map_cpu, "moe_cache.slot_map_cpu-%d", il);
                    layer_of[l.slot_map_cpu] = { il, true };
                    buf_host_size += GGML_PAD(ggml_nbytes(l.slot_map_cpu), alignment_host);
                    l.cpu_map = ggml_new_tensor_2d(ctx_host.get(), GGML_TYPE_I32, 1, g.ref[0]->ne[2]);
                    ggml_format_name(l.cpu_map, "moe_cache.cpu_map-%d", il);
                    buf_host_size += GGML_PAD(ggml_nbytes(l.cpu_map), alignment_host);
                }
            }
            devices[g.id].buf_size += alloc_size(g, g.n_slots);
        }

        // with no_alloc, dummy buffers are attached so the memory use can still be measured, see llama_context::memory_breakdown
        for (device & d : devices) {
            if (!d.ctx) {
                continue;
            }
            d.buf = llama_memory_bufs::alloc_buf(d.ctx.get(), d.buft, no_alloc, "MoE cache");
            if (!no_alloc) {
                ggml_backend_buffer_clear(d.buf.get(), 0);
                d.buf_size = ggml_backend_buffer_get_size(d.buf.get());
            }
        }
        buf_host = llama_memory_bufs::alloc_buf(ctx_host.get(), buft_host, no_alloc, "MoE cache slot maps");
        if (!no_alloc) {
            ggml_backend_buffer_clear(buf_host.get(), 0xff); // the CPU maps are -1
            buf_host_size = ggml_backend_buffer_get_size(buf_host.get());

            for (group & g : groups) {
                for (int32_t il : g.layers) {
                    if (layers[il].slot_map != nullptr) {
                        int32_t * slots = (int32_t *) layers[il].slot_map->data;
                        std::fill(slots, slots + layers[il].slot_map->ne[1], g.lru.empty);
                        g.lru.slot_map[il] = slots;
                    }
                }
            }
        }

#ifdef LLAMA_QWEN_APPLE_STREAMING
        if (stream_layers) {
            for (const auto & g : groups) {
                for (const auto * bank : g.banks) {
                    stream_layers &= ggml_backend_metal_tensor_is_shared(bank);
                }
            }
            const auto count = std::count_if(layers.begin(), layers.end(), [](const layer & l) { return l.base >= 0; });
            stream_layers = stream_layers && count > 0;
            if (stream_layers) {
                for (int32_t e = 0; e < 256; ++e) {
                    identity.push_back(e);
                }
                const char * dir = getenv("LLAMA_COREML_LIN_DIR");
                if (dir && *dir) {
                    shared_expert = llama_coreml_lin_load(dir);
                }
                prefetch_group = dispatch_group_create();
                LLAMA_LOG_INFO("%s: streaming %zu MoE layers directly from GGUF into shared Metal buffers\n", __func__, size_t(count));
            }
        }
#endif
        // as weights, the ops that read the banks run on the device and the slot maps are copied with the copy callback
        for (device & d : devices) {
            if (d.buf) {
                ggml_backend_buffer_set_usage(d.buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            }
        }
        ggml_backend_buffer_set_usage(buf_host.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

        for (size_t id = 0; id < devices.size(); ++id) {
            const device & d = devices[id];
            if (d.host_bytes == 0) {
                continue;
            }
            LLAMA_LOG_INFO("%s: %10s MoE cache size = %8.2f MiB for %.2f MiB of host experts, %.0f%% of the misses on the CPU\n", __func__,
                ggml_backend_buft_name(d.buft), d.buf_size/1024.0/1024.0, d.host_bytes/1024.0/1024.0, 100.0*cpu_share);
            for (const group & g : groups) {
                if (g.id == (int32_t) id) {
                    LLAMA_LOG_INFO("%s: %2zu layers, %s: %5d slots (%.1f%%, %.1f tokens worth)\n", __func__,
                        g.layers.size(), ggml_type_name(g.ref.back()->type), g.n_slots, 100.0*g.n_slots/(g.layers.size()*g.ref[0]->ne[2]),
                        (double) g.n_slots/(g.layers.size()*n_expert_used));
                }
            }
        }
    }

    // the device that caches layer il
    ggml_backend_t backend(int32_t il) const {
        return devices[groups[layers[il].ig].id].backend;
    }

    // trace format, little endian: "MCT1", then u32 n_layer, n_expert_used, n_group
    // per group: u32 device, n_expert, n_layers, the layers (u32), f64 split, split_sum, u64 group host bytes, device host bytes, alignment,
    //            u32 n_tensors, the bytes of one expert of each tensor (u64)
    // then one record per slot lookup: i32 layer, experts per token, n_ids, the ids (i32)
    void write_trace_header(double split_sum) {
        auto u32 = [&](uint32_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto u64 = [&](uint64_t v) { fwrite(&v, sizeof(v), 1, trace); };
        auto f64 = [&](double   v) { fwrite(&v, sizeof(v), 1, trace); };
        fwrite("MCT1", 1, 4, trace);
        u32(layers.size());
        u32(n_expert_used);
        u32(groups.size());
        for (const group & g : groups) {
            const device & d = devices[g.id];
            u32(g.id);
            u32(g.ref[0]->ne[2]);
            u32(g.layers.size());
            for (int32_t il : g.layers) {
                u32(il);
            }
            f64(d.split);
            f64(split_sum);
            u64(g.host_bytes);
            u64(d.host_bytes);
            u64(ggml_backend_buft_get_alignment(d.buft));
            u32(g.ref.size());
            for (const ggml_tensor * t : g.ref) {
                u64(expert_size_of(t));
            }
        }
    }

    void write_trace(int32_t il, int32_t n_used) {
        const int32_t rec[3] = { il, n_used, (int32_t) ids.size() };
        fwrite(rec, sizeof(int32_t), 3, trace);
        fwrite(ids.data(), sizeof(int32_t), ids.size(), trace);
    }

    ~impl() {
#ifdef LLAMA_QWEN_APPLE_STREAMING
        finish_prefetch();
        if (prefetch_group) {
            dispatch_release(prefetch_group);
        }
#endif
        log_stats();
        if (trace != nullptr) {
            fclose(trace);
        }
    }

    // the slot map of layer il, if its experts can be read from the cache for n_tokens tokens, nullptr otherwise
    // cpu_part: the graph computes the misses in the CPU map of the layer (see get_cpu_map)
    ggml_tensor * get_slot_map(int32_t il, int64_t n_tokens, int64_t n_expert_used, bool cpu_part) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].ig < 0) {
            return nullptr;
        }
        const layer & l = layers[il];

        // large batches use most experts of a layer, so they gain little from the cache and would evict the experts used in generation
#ifdef LLAMA_QWEN_APPLE_STREAMING
        if (n_tokens >= stream_min_tokens && can_stream(il)) {
            return l.slot_map;
        }
#endif
        if (n_tokens == 0 || n_tokens > max_batch || std::min(n_tokens*n_expert_used, l.slot_map->ne[1]) > groups[l.ig].n_slots) {
            return nullptr;
        }
        GGML_ASSERT(!cpu_part || l.slot_map_cpu != nullptr);
        return cpu_part ? l.slot_map_cpu : l.slot_map;
    }

    // the experts of layer il computed on the CPU: I32 [1, n_expert] in host memory, e for these experts, -1 for the others
    // nullptr if no misses of layer il are computed on the CPU for ubatches of n_tokens tokens
    ggml_tensor * get_cpu_map(int32_t il, int64_t n_tokens) const {
        if (il < 0 || il >= (int32_t) layers.size() || layers[il].cpu_map == nullptr) {
            return nullptr;
        }
        // the scheduler would run the CPU part on a device that offloads such batches from host weights
        ggml_tensor probe = {};
        probe.op    = GGML_OP_MUL_MAT_ID;
        probe.type  = GGML_TYPE_F32;
        probe.ne[0] = 1;
        probe.ne[1] = n_expert_used;
        probe.ne[2] = n_tokens;
        probe.ne[3] = 1;
        for (const device & d : devices) {
            if (ggml_backend_offload_op(d.backend, &probe)) {
                return nullptr;
            }
        }
        return layers[il].cpu_map;
    }

    ggml_tensor * get_experts(const ggml_tensor * w, int64_t n_tokens) const {
        const auto it = bindings.find(w);
#ifdef LLAMA_QWEN_APPLE_STREAMING
        if (n_tokens >= stream_min_tokens && it != bindings.end() && can_stream(it->second.il)) {
            return it->second.full;
        }
#else
        GGML_UNUSED(n_tokens);
#endif
        return it != bindings.end() ? it->second.cached : nullptr;
    }

    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
        const auto it = bindings.find(w);
        if (it == bindings.end()) {
            return 0;
        }
        const binding & b = it->second;
        const group & g = groups[layers[b.il].ig];
        if (backend != devices[g.id].backend) {
            return 0;
        }
        // Canonical slice offsets do not address the tiles in a Hexagon bank.
        if (g.tiled_experts) {
            return 0;
        }

#ifdef LLAMA_QWEN_APPLE_STREAMING
        if (stream_layers && reading_layer == b.il) {
            finish_prefetch();
        }
#endif
        // The fallback path only reads the cache.
        const int32_t * slots = g.lru.slot_map[b.il];
        if (slots == nullptr || slots[e] >= g.n_slots) {
            return 0;
        }
        int64_t n = 1;
        while (e + n <= last && slots[e + n] < g.n_slots && slots[e + n] == slots[e] + n) {
            n++;
        }

        ggml_tensor * bank = g.banks[b.ip];
        if (bank->type != dst->type) {
            return 0;
        }
        ggml_reset(ctx_views.get());
        ggml_tensor * src_view = ggml_view_3d(ctx_views.get(), bank, bank->ne[0], bank->ne[1], n, bank->nb[1], bank->nb[2], slots[e]*bank->nb[2]);
        ggml_tensor * dst_view = ggml_view_3d(ctx_views.get(), dst,  dst->ne[0],  dst->ne[1],  n, dst->nb[1],  dst->nb[2],  e*dst->nb[2]);
        ggml_backend_view_init(src_view);
        ggml_backend_view_init(dst_view);
        ggml_backend_tensor_copy_async(backend, backend, src_view, dst_view);

        stats_copy.hits  += n;
        stats_copy.bytes += ggml_nbytes(src_view);

        return n;
    }

    bool copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
        const auto it = layer_of.find(src);
        if (it == layer_of.end()) {
            return false;
        }
        const int32_t il      = it->second.first;
        const bool    has_cpu = it->second.second;
        layer & l = layers[il];
        group & g = groups[l.ig];
        const device & d = devices[g.id];

        GGML_ASSERT(backend == d.backend);

        // the get_rows that looks up the slots of the selected experts
        const int n_nodes = ggml_graph_n_nodes(graph);
        const ggml_tensor * lookup = nullptr;
        int lookup_index = -1;
        for (int i = 0; i < n_nodes && lookup == nullptr; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_GET_ROWS && node->src[0] == dst) {
                lookup = node;
                lookup_index = i;
            }
        }
        GGML_ASSERT(lookup != nullptr);

        // the selected experts must be computed in an earlier split
        // the scheduler starts a new split at the lookup because it reads a host weight, unless the lookup is the first node of its split
        const ggml_tensor * sel = lookup->src[1];
        for (int i = 0; i < n_nodes; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            if (node == sel || node == sel->view_src) {
                GGML_ABORT("the experts of layer %d are selected in the same split as their MoE cache lookup", il);
            }
        }
        GGML_ASSERT(ggml_is_contiguous(sel));
        GGML_ASSERT(sel->op == GGML_OP_RESHAPE); // of the [n_expert_used, n_tokens] ids, see build_lookup

        const int32_t n_used = (int32_t) sel->src[0]->ne[0];

#ifdef LLAMA_QWEN_APPLE_STREAMING
        if (stream_layers) {
            finish_prefetch();
            if (sel->src[0]->ne[1] >= stream_min_tokens && can_stream(il)) {
                if (sel->src[0]->ne[1] < whole_layer_min_tokens) {
                    ggml_backend_synchronize(backend);
                    ids.resize(ggml_nelements(sel));
                    ggml_backend_tensor_get(sel, ids.data(), 0, ggml_nbytes(sel));
                    bool needed[256] = {};
                    for (int e : ids) {
                        GGML_ASSERT(e >= 0 && e < 256);
                        needed[e] = true;
                    }
                    if (g.lru.place_layer(il, l.base, needed)) {
                        read_layer(il, needed);
                    }
                    ggml_backend_tensor_set(dst, identity.data(), 0, ggml_nbytes(dst));
                } else {
                    stream_layer(backend, dst, il);
                }
                return true;
            }
        }
#endif
        ids.resize(ggml_nelements(sel));
        const int64_t route_start = timing ? ggml_time_us() : 0;
#ifdef LLAMA_QWEN_APPLE_STREAMING
        const bool shared_maps = (can_stream(il) || (bank_io && getenv("QWEN_SHARED_MAPS"))) && ggml_backend_metal_tensor_is_shared(sel) &&
                                 ggml_backend_metal_tensor_is_shared(dst);
        std::vector<int> early_hints;
        const int * shared_hints = nullptr;
        const bool pp_hints = sel->view_src && !strcmp(sel->view_src->name, "prefill_ids_and_hints");
        if (bank_io && getenv("QWEN_EARLY_GATE") && sel->view_src &&
            (pp_hints || !strcmp(sel->view_src->name, "predict_ids_and_hints"))) {
            // The prediction follows all selected IDs. Only decode appends calibration scores.
            early_hints.resize(ids.size() + (!pp_hints && getenv("QWEN_ADAPT") ? g.lru.n_expert : 0));
            GGML_ASSERT(sel->type == GGML_TYPE_I32 && sel->view_src->type == GGML_TYPE_I32);
            GGML_ASSERT(ggml_nbytes(sel->view_src) >= (ids.size() + early_hints.size()) * sizeof(int));
            if (shared_maps && getenv("QWEN_SHARED_HINTS") && ggml_backend_metal_tensor_is_shared(sel->view_src) &&
                ggml_is_contiguous(sel->view_src)) {
                shared_hints = static_cast<const int *>(sel->view_src->data) + ids.size();
            } else {
                ggml_backend_tensor_get_async(backend, sel->view_src, early_hints.data(), ggml_nbytes(sel),
                                              early_hints.size() * sizeof(int));
            }
        }
        if (!shared_maps) {
            ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        }
        ggml_backend_synchronize(backend);
#if TARGET_OS_OSX
        llama_coreml_after_router(backend, il);
#endif
        if (shared_maps) {
            memcpy(ids.data(), sel->data, ggml_nbytes(sel));
        }
        if (shared_hints) {
            memcpy(early_hints.data(), shared_hints, early_hints.size() * sizeof(int));
        }
#else
        ggml_backend_tensor_get_async(backend, sel, ids.data(), 0, ggml_nbytes(sel));
        ggml_backend_synchronize(backend);
#endif
        const int64_t route_us = timing ? ggml_time_us() - route_start : 0;
        if (trace != nullptr) {
            write_trace(il, n_used);
        }

        // part of the misses is computed on the CPU once the cache is full, the carry keeps the share right on average
        const uint32_t share_q = has_cpu && g.lru.n_filled == g.lru.n_slots ? cpu_share_q : 0;
        auto n_cpu = [&](size_t n_miss) {
            const uint64_t acc = (uint64_t) n_miss*share_q + l.cpu_acc;
            l.cpu_acc = acc & 0xffff;
            return (size_t) (acc >> 16);
        };
        size_t n_hit = 0;
        if (!g.lru.plan(il, ids.data(), ids.size(), sel->src[0]->ne[1], n_used, n_zero, n_cpu, fills, cpu, n_hit)) {
            GGML_ABORT("the MoE cache is too small for the experts selected in layer %d", il);
        }
        if (has_cpu) {
            int32_t * cpu_map = (int32_t *) l.cpu_map->data;
            for (int32_t e : l.cpu_experts) {
                cpu_map[e] = -1;
            }
            l.cpu_experts.clear();
            for (const auto & f : cpu) {
                cpu_map[f.expert] = f.expert;
                l.cpu_experts.push_back(f.expert);
            }
        }

        // upload the missing experts, consecutive experts going to consecutive slots are uploaded together
        const int64_t upload_start = timing ? ggml_time_us() : 0;
#ifdef LLAMA_QWEN_APPLE_STREAMING
        const bool defer = overlap_reads && prefetch_active && !fills.empty();
        if (!defer) {
            finish_prefetch();
        }
        if (can_stream(il) && !fills.empty()) {
            read_misses(l, g);
        }
        if (bank_io && !fills.empty()) {
            size_t record = 0;
            for (auto bank : g.banks) {
                GGML_ASSERT(ggml_backend_metal_tensor_is_shared(bank));
                record += bank->nb[2];
            }
            auto read_one = [&](size_t j) {
                off_t offset = pack_base[il] + fills[j].expert * record;
                if (il == prepared_layer) {
                    auto it = std::find(prepared_ids.begin(), prepared_ids.end(), fills[j].expert);
                    if (it != prepared_ids.end()) {
                        // Other workers can fetch missing weights while this one waits for its input.
                        if (defer) {
                            dispatch_group_wait(prefetch_group, DISPATCH_TIME_FOREVER);
                        }
                        auto * src = prepared_bytes.data() + (it - prepared_ids.begin()) * record;
                        for (auto bank : g.banks) {
                            memcpy((uint8_t *)bank->data + fills[j].slot * bank->nb[2], src, bank->nb[2]);
                            src += bank->nb[2];
                        }
                        return;
                    }
                }
                struct iovec spans[4];
                GGML_ASSERT(g.banks.size() <= 4);
                for (size_t k = 0; k < g.banks.size(); ++k) {
                    auto bank = g.banks[k];
                    spans[k] = {(uint8_t *)bank->data + fills[j].slot * bank->nb[2], bank->nb[2]};
                }
                size_t k = 0;
                while (k < g.banks.size()) {
                    ssize_t n = preadv(pack_file.fd, spans + k, int(g.banks.size() - k), offset);
                    if (n < 0 && errno == EINTR) {
                        continue;
                    }
                    if (n <= 0) {
                        GGML_ABORT("direct bank preadv failed");
                    }
                    offset += n;
                    while (k < g.banks.size() && size_t(n) >= spans[k].iov_len) {
                        n -= spans[k].iov_len;
                        ++k;
                    }
                    if (n) {
                        spans[k].iov_base = (uint8_t *)spans[k].iov_base + n;
                        spans[k].iov_len -= n;
                    }
                }
            };
            dispatch_apply_f(fills.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), &read_one,
                             [](void * p, size_t j) { (*static_cast<decltype(read_one) *>(p))(j); });
            // Unused predictions must finish before the next layer reuses the staging buffer.
            if (defer) {
                finish_prefetch();
            }
        }
#endif
        const auto upload_experts = g.tiled_experts ? d.upload_experts : nullptr;
        pending_uploads.clear();
        size_t bytes = 0;
        for (size_t ip = 0; ip < l.experts.size(); ++ip) {
            const ggml_tensor * w    = l.experts[ip];
            ggml_tensor       * bank = g.banks[ip];
#ifdef LLAMA_QWEN_APPLE_STREAMING
            if (bank_io || can_stream(il)) {
                bytes += bank->nb[2] * fills.size();
                continue;
            }
#endif
            const size_t expert_size = w->nb[2];
            for (size_t i = 0; i < fills.size();) {
                size_t n = 1;
                while (i + n < fills.size() && fills[i + n].expert == fills[i].expert + (int32_t) n && fills[i + n].slot == fills[i].slot + (int32_t) n) {
                    n++;
                }
                const ggml_backend_hexagon_expert_upload_v1 upload = {
                    bank, (const uint8_t *) w->data + fills[i].expert * expert_size, fills[i].slot * expert_size, n * expert_size,
                };
                if (upload_experts) {
                    pending_uploads.push_back(upload);
                } else {
                    ggml_backend_tensor_set_async(backend, upload.tensor, upload.data, upload.offset, upload.size);
                }
                bytes += upload.size;
                i += n;
            }
        }
        bool overlap = lookup_index > 0 && pending_uploads.size() > 1 && d.pack_experts && d.submit &&
            (lookup->flags & GGML_TENSOR_FLAG_DEFER_WEIGHT_COPY) &&
            (ggml_graph_node(graph, 0)->flags & GGML_TENSOR_FLAG_SPLIT_COPY_PREFIX);
        for (int i = 0; overlap && i < lookup_index; ++i) {
            const ggml_tensor * node = ggml_graph_node(graph, i);
            overlap = node->buffer != d.buf.get() && std::none_of(node->src, node->src + GGML_MAX_SRC, [&](const ggml_tensor * input) {
                return input && input->buffer == d.buf.get();
            });
        }
        if (overlap) {
            ggml_cgraph prefix = ggml_graph_view(graph, 0, lookup_index);
            overlap = ggml_backend_graph_compute_async(backend, &prefix) == GGML_STATUS_SUCCESS;
            if (overlap) {
                d.submit(backend);
                *graph = ggml_graph_view(graph, lookup_index, n_nodes);
            }
        }
        const auto upload = overlap ? d.pack_experts : upload_experts;
        const bool uploaded_in_parallel = !pending_uploads.empty() &&
            upload(backend, pending_uploads.data(), pending_uploads.size());
        if (!pending_uploads.empty() && !uploaded_in_parallel) {
            for (const auto & upload : pending_uploads) {
                ggml_backend_tensor_set_async(backend, upload.tensor, upload.data, upload.offset, upload.size);
            }
        }

        stats & st = ids.size() <= (size_t) 8*n_expert_used ? stats_small : stats_large;
        st.hits   += n_hit;
        st.misses += fills.size() + cpu.size();
        st.cpu    += cpu.size();
        st.bytes  += bytes;
#ifdef LLAMA_QWEN_APPLE_STREAMING
        if (bank_io && getenv("QWEN_EARLY_GATE")) {
            if (getenv("QWEN_ADAPT") && confidence.empty()) {
                confidence.resize(layers.size() * 3);
            }
            if (calibration_layer == il) {
                auto & bin = confidence[il * 3 + calibration_bin];
                ++bin.attempts;
                bin.hits += std::find(ids.begin(), ids.end(), calibration_id) != ids.end();
                calibration_layer = -1;
            }
            prepared_layer = -1;
            prepared_ids.clear();
            if (!early_hints.empty() && il + 1 < int(layers.size()) && layers[il + 1].ig >= 0) {
                const int next_layer = il + 1;
                const auto & nl = layers[next_layer];
                const auto & ng = groups[nl.ig];
                if (pp_hints) {
                    // Rank missing experts across the microbatch. Only the real router can install them.
                    const char * ahead = getenv("QWEN_PP_AHEAD");
                    const long limit = ahead ? std::min<long>(std::strtol(ahead, nullptr, 10), max_queued_reads) : 0;
                    std::vector<int> scores(ng.lru.n_expert);
                    for (size_t j = 0; j < early_hints.size(); ++j) {
                        const int e = early_hints[j];
                        if (e >= 0 && e < ng.lru.n_expert && ng.lru.slot_map[next_layer][e] >= ng.n_slots) {
                            scores[e] += n_used - int(j % n_used);
                        }
                    }
                    for (long i = 0; i < limit; ++i) {
                        auto best = std::max_element(scores.begin(), scores.end());
                        if (best == scores.end() || *best == 0) {
                            break;
                        }
                        prepared_ids.push_back(int(best - scores.begin()));
                        *best = 0;
                    }
                } else {
                    const size_t ranks = std::min<size_t>(early_hints.size(), n_used);
                    for (size_t rank = 0; rank < ranks; ++rank) {
                        int e = early_hints[rank];
                        if (e < 0 || e >= ng.lru.n_expert || ng.lru.slot_map[next_layer][e] < ng.n_slots) {
                            continue;
                        }
                        if (getenv("QWEN_ADAPT") && !prepared_ids.empty()) {
                            const int * logits = early_hints.data() + n_used;
                            int spread = std::max(1, logits[early_hints[0]] - logits[early_hints[n_used - 1]]);
                            double margin = double(logits[e] - logits[early_hints[n_used - 1]]) / spread;
                            calibration_layer = next_layer;
                            calibration_bin = margin < 0.12 ? 0 : margin < 0.40 ? 1 : 2;
                            calibration_id = e;
                            const auto & bin = confidence[next_layer * 3 + calibration_bin];
                            if ((bin.hits + 1.0 + calibration_bin) / (bin.attempts + 5.0) < 0.35) {
                                break;
                            }
                        }
                        prepared_ids.push_back(e);
                        if (prepared_ids.size() == 2) {
                            break;
                        }
                    }
                }
                if (!prepared_ids.empty()) {
                    size_t stride = 0;
                    for (auto w : nl.experts) {
                        stride += expert_size_of(w);
                    }
                    prepared_layer = next_layer;
                    size_t base = pack_base[next_layer];
                    GGML_ASSERT(prepared_ids.size() <= max_queued_reads);
                    if (!prefetch_group) {
                        prefetch_group = dispatch_group_create();
                    }
                    // Keep the byte buffer stable until the next layer joins these reads.
                    if (prepared_bytes.size() < prepared_ids.size() * stride) {
                        prepared_bytes.resize(prepared_ids.size() * stride);
                    }
                    prefetch_active = true;
                    for (size_t j = 0; j < prepared_ids.size(); ++j) {
                        queued_reads[j] = {pack_file.fd, prepared_bytes.data() + j * stride, stride,
                                           off_t(base + prepared_ids[j] * stride)};
                        dispatch_group_async_f(prefetch_group, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0),
                                               &queued_reads[j], [](void * ptr) {
                                                   auto & read = *static_cast<queued_read *>(ptr);
                                                   read_all(read.fd, read.dst, read.size, read.offset);
                                               });
                    }
                }
            }
        }
#endif
        st.parallel_uploads += uploaded_in_parallel;
        st.overlapped_uploads += overlap && uploaded_in_parallel;
        if (timing) {
            st.route_us  += route_us;
            st.upload_us += ggml_time_us() - upload_start;
        }

#ifdef LLAMA_QWEN_APPLE_STREAMING
        if (shared_maps) {
            memcpy(dst->data, l.slot_map->data, ggml_nbytes(l.slot_map));
            return true;
        }
#endif
        ggml_backend_tensor_set_async(backend, dst, l.slot_map->data, 0, ggml_nbytes(l.slot_map));
        return true;
    }

    void log_stats() const {
        auto log = [](const char * name, const stats & st) {
            const size_t n = st.hits + st.misses;
            if (n == 0) {
                return;
            }
            LLAMA_LOG_INFO("llama_moe_cache: %s: hits = %zu, misses = %zu (%zu on the CPU), hit rate = %.2f%%, uploaded = %.2f MiB\n",
                name, st.hits, st.misses, st.cpu, 100.0*st.hits/n, st.bytes/1024.0/1024.0);
            if (st.route_us > 0 || st.upload_us > 0) {
                LLAMA_LOG_INFO("llama_moe_cache: %s: route wait and read %.3f ms, expert upload %.3f ms, %zu parallel uploads, %zu overlapped\n",
                    name, st.route_us/1000.0, st.upload_us/1000.0, st.parallel_uploads, st.overlapped_uploads);
            }
        };
        log("ubatch <= 8", stats_small);
        log("ubatch  > 8", stats_large);
        if (stats_copy.hits > 0) {
            LLAMA_LOG_INFO("llama_moe_cache: large batches: %zu experts copied from the cache, %.2f MiB\n", stats_copy.hits, stats_copy.bytes/1024.0/1024.0);
        }
    }
};

llama_moe_cache::llama_moe_cache(const llama_model & model, bool no_alloc, const std::vector<ggml_backend_t> & backends, const std::vector<ggml_backend_buffer_type_t> & bufts, size_t size, float cpu_share, bool automatic) :
    pimpl(new impl(model, no_alloc, backends, bufts, size, cpu_share, automatic)) {
}

llama_moe_cache::~llama_moe_cache() = default;

ggml_tensor * llama_moe_cache::get_experts(const ggml_tensor * w, int64_t n_tokens) const {
    return pimpl->get_experts(w, n_tokens);
}

#ifdef LLAMA_QWEN_APPLE_STREAMING
llama_coreml_lin * llama_moe_cache::shared_expert() const {
    return pimpl->shared_expert.get();
}
#endif

bool llama_moe_cache::can_overlap(int32_t il) const {
    const int32_t ig = pimpl->layers[il].ig;
    if (ig < 0 || pimpl->cpu_share > 0.0f) {
        return false;
    }
    const auto & g = pimpl->groups[ig];
    const auto & d = pimpl->devices[g.id];
    return g.tiled_experts && d.upload_experts && d.pack_experts && d.submit;
}

llama_moe_cache_lookup llama_moe_cache::build_lookup(const llm_graph_context & g, const llama_moe_cache_layer & layer,
        ggml_tensor * selected_experts, ggml_tensor * independent) const {
    const int32_t il = layer.il;
    ggml_context * ctx0 = g.ctx0;

    // part of the misses may be computed from the host experts, but not with weights before the FFN, LoRAs or rotated experts
    bool cpu_part = !layer.weight_before_ffn && g.loras->empty();
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        cpu_part = cpu_part && !(w != nullptr && g.hdmd != nullptr && g.hdmd->rot.count(w) > 0);
    }

    ggml_tensor * cpu_map  = cpu_part ? pimpl->get_cpu_map(il, selected_experts->ne[1]) : nullptr;
    ggml_tensor * slot_map = pimpl->get_slot_map(il, selected_experts->ne[1], selected_experts->ne[0], cpu_map != nullptr);
    if (slot_map == nullptr) {
        return {};
    }
    for (ggml_tensor * w : { layer.up_exps, layer.gate_exps, layer.down_exps, layer.gate_up_exps }) {
        if (w == nullptr) {
            continue;
        }
        ggml_tensor * experts = pimpl->get_experts(w, selected_experts->ne[1]);
        if (experts == nullptr) {
            return {};
        }
        // the device of the cache must compute the matmul, else the scheduler copies the cache to another backend
        ggml_tensor * b = ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, experts->ne[0], w == layer.down_exps ? selected_experts->ne[0] : 1, selected_experts->ne[1]);
        if (!ggml_backend_supports_op(pimpl->backend(il), ggml_mul_mat_id(ctx0, experts, b, selected_experts))) {
            return {};
        }
    }

    ggml_tensor * ids = selected_experts;
    if (!ggml_is_contiguous(ids)) {
        ids = ggml_cont(ctx0, ids);
    }
#ifdef LLAMA_QWEN_APPLE_STREAMING
    if (pimpl->bank_io && getenv("QWEN_PP_AHEAD") && getenv("QWEN_EARLY_GATE") && ids->ne[1] > 1) {
        auto hint = ggml_get_tensor(ctx0, ("predict_early_" + std::to_string(il)).c_str());
        if (hint && hint->type == GGML_TYPE_I32 && ggml_are_same_shape(ids, hint)) {
            auto both = ggml_concat(ctx0, ids, ggml_cont(ctx0, hint), 1);
            ggml_set_name(both, "prefill_ids_and_hints");
            ids = ggml_view_2d(ctx0, both, ids->ne[0], ids->ne[1], both->nb[1], 0);
        }
    }
    if (pimpl->bank_io && getenv("QWEN_EARLY_GATE") && ids->ne[1] == 1) {
        auto hint = ggml_get_tensor(ctx0, ("predict_early_" + std::to_string(il)).c_str());
        if (hint) {
            auto both = ggml_concat(ctx0, ids, ggml_cont(ctx0, hint), 0);
            if (getenv("QWEN_ADAPT")) {
                auto scores = ggml_get_tensor(ctx0, ("adaptive_scores_" + std::to_string(il)).c_str());
                GGML_ASSERT(scores);
                both = ggml_concat(ctx0, both, ggml_cast(ctx0, ggml_scale(ctx0, scores, 256.0f), GGML_TYPE_I32), 0);
            }
            ggml_set_name(both, "predict_ids_and_hints");
            ids = ggml_view_2d(ctx0, both, ids->ne[0], 1, both->nb[1], 0);
        }
    }
#endif
    ids = ggml_reshape_1d(ctx0, ids, ggml_nelements(ids));

    // the slot map is a host weight, so the scheduler starts a new split here and copies it with the copy callback
    // the callback reads the selected experts, uploads the missing ones and updates the slot map
    ggml_tensor * slots = ggml_get_rows(ctx0, slot_map, ids); // [1, n_expert_used*n_tokens]
    if (!ggml_backend_supports_op(pimpl->backend(il), slots)) {
        return {};
    }
    ggml_backend_sched_set_tensor_backend(g.sched, slots, pimpl->backend(il));
    g.cb(slots, "ffn_moe_slots", il);

    if (independent && selected_experts->ne[1] == 1 && cpu_map == nullptr && can_overlap(il)) {
        ggml_build_forward_expand(g.gf, ids);
        const int start = ggml_graph_n_nodes(g.gf);
        ggml_build_forward_expand(g.gf, independent);
        for (int i = start; i < ggml_graph_n_nodes(g.gf); ++i) {
            ggml_tensor * node = ggml_graph_node(g.gf, i);
            if (node->op != GGML_OP_VIEW && node->op != GGML_OP_RESHAPE && node->op != GGML_OP_PERMUTE && node->op != GGML_OP_TRANSPOSE) {
                node->flags |= GGML_TENSOR_FLAG_SPLIT_COPY_PREFIX;
                slots->flags |= GGML_TENSOR_FLAG_DEFER_WEIGHT_COPY;
                break;
            }
        }
    }

    // add the lookup now: the transform of a Hadamard-folded expert reads host weights and would start its split first
    ggml_build_forward_expand(g.gf, slots);

    // the misses computed from the host experts, read after the lookup has picked them
    ggml_tensor * cpu_ids = nullptr;
    if (cpu_map != nullptr) {
        cpu_ids = ggml_get_rows(ctx0, cpu_map, ids); // [1, n_expert_used*n_tokens]
        cpu_ids = ggml_reshape_2d(ctx0, cpu_ids, selected_experts->ne[0], selected_experts->ne[1]);
    }

    return { il, ggml_reshape_2d(ctx0, slots, selected_experts->ne[0], selected_experts->ne[1]), cpu_ids };
}

ggml_tensor * llama_moe_cache::build_experts(const llm_graph_context & g, const llama_moe_cache_lookup & lookup,
        ggml_tensor * cur, ggml_tensor * selected_experts, llama_moe_cache_build_experts_t build, void * user_data) const {
    GGML_ASSERT(lookup.slots != nullptr);

    ggml_tensor * experts = build(cur, selected_experts, lookup.slots, true, user_data);
    if (lookup.cpu_ids != nullptr) {
        // the cached experts and the misses computed from the host experts, each reads the others as zero
        // the cached experts come first in the graph, so that they are computed while the misses are
        ggml_build_forward_expand(g.gf, experts);
        experts = ggml_add(g.ctx0, experts, build(cur, selected_experts, lookup.cpu_ids, false, user_data));
        g.cb(experts, "ffn_moe_down_merged", lookup.il);
    }

    return experts;
}

bool llama_moe_cache::copy(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph) {
    return pimpl->copy(backend, src, dst, graph);
}

int64_t llama_moe_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    return pimpl->copy_experts(backend, w, dst, e, last);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_moe_cache::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> res;
    for (const auto & d : pimpl->devices) {
        if (d.buf) {
            res[ggml_backend_buffer_get_type(d.buf.get())] += d.buf_size;
        }
    }
    if (pimpl->buf_host) {
        res[ggml_backend_buffer_get_type(pimpl->buf_host.get())] += pimpl->buf_host_size;
    }
    return res;
}
