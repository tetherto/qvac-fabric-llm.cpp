#pragma once

#include "native_reads.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>
#include <tuple>
#include <unordered_map>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>

struct ExpertTensorSpec {
    const char *name;
    uint64_t offset;
    size_t stride;
    size_t layer;
    size_t experts;
    size_t packed_offset;
};

struct ExpertPackSpec {
    uint64_t base;
    size_t stride;
    size_t length;
};

struct ExpertStreamConfig {
    const char *weights_path;
    const ExpertTensorSpec *tensors;
    size_t tensor_count;
    const ExpertPackSpec *pack;
    size_t layers;
    size_t cache_bytes;
    size_t workers;
    double half_life;
    double protection;
    int resident;
};

struct ExpertStreamStats {
    uint64_t hits = 0;
    uint64_t misses = 0;
    uint64_t payload_bytes = 0;
    uint64_t aligned_bytes = 0;
    uint64_t read_requests = 0;
    uint64_t early_requests = 0;
    uint64_t early_ready = 0;
    uint64_t peak_cache_bytes = 0;
    uint64_t peak_group_bytes = 0;
    double provider_seconds = 0;
};

class ExpertSourceFile {
public:
    explicit ExpertSourceFile(const char *path) : descriptor(open(path, O_RDONLY | O_CLOEXEC)) {
        if (descriptor < 0) throw std::system_error(errno, std::generic_category(), "Open expert source file");
        struct stat info {};
        if (fstat(descriptor, &info) != 0
#if defined(__APPLE__)
            || fcntl(descriptor, F_NOCACHE, 1) != 0 || fcntl(descriptor, F_RDAHEAD, 0) != 0
#endif
        ) {
            const int error = errno;
            close(descriptor);
            throw std::system_error(error, std::generic_category(), "Configure expert source file");
        }
        length = static_cast<uint64_t>(info.st_size);
    }

    ~ExpertSourceFile() { close(descriptor); }
    ExpertSourceFile(const ExpertSourceFile &) = delete;
    ExpertSourceFile &operator=(const ExpertSourceFile &) = delete;

    int fd() const { return descriptor; }
    uint64_t size() const { return length; }

private:
    const int descriptor;
    uint64_t length = 0;
};

class ResidentExpertTensor {
public:
    ResidentExpertTensor(size_t stride, size_t experts)
        : stride(stride), bytes(stride * experts), page(static_cast<size_t>(getpagesize())), reusable(experts) {
        auto *mapping = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping == MAP_FAILED) throw std::system_error(errno, std::generic_category(), "Reserve expert tensor");
        base = static_cast<unsigned char *>(mapping);
    }

    ~ResidentExpertTensor() { munmap(base, bytes); }
    ResidentExpertTensor(const ResidentExpertTensor &) = delete;
    ResidentExpertTensor &operator=(const ResidentExpertTensor &) = delete;

    unsigned char *data() const { return base; }

    unsigned char *claim(size_t expert) {
#if defined(MADV_FREE_REUSABLE) && defined(MADV_FREE_REUSE)
        if (reusable[expert]) {
            advise(expert, MADV_FREE_REUSE);
            reusable[expert] = false;
        }
#endif
        return base + expert * stride;
    }

    void discard(size_t expert) {
#if defined(MADV_FREE_REUSABLE) && defined(MADV_FREE_REUSE)
        advise(expert, MADV_FREE_REUSABLE);
        reusable[expert] = true;
#else
        advise(expert, MADV_DONTNEED);
#endif
    }

private:
    void advise(size_t expert, int advice) {
        // A boundary page can hold weights for a neighbouring expert that is still cached.
        const size_t start = (expert * stride + page - 1) / page * page;
        const size_t end = (expert + 1) * stride / page * page;
        if (end > start && madvise(base + start, end - start, advice) != 0) {
            throw std::system_error(errno, std::generic_category(), "Release or reuse expert pages");
        }
    }

    const size_t stride, bytes, page;
    std::vector<bool> reusable;
    unsigned char *base = nullptr;
};

class NativeExpertStream {
public:
    explicit NativeExpertStream(const ExpertStreamConfig &config)
        : source(config.weights_path), resident(config.resident != 0), packed(config.pack != nullptr), budget(config.cache_bytes),
          half_life(config.half_life), protection(config.protection), layers(config.layers) {
        if (!config.layers || !config.tensors || config.layers > SIZE_MAX / projection_count ||
            config.tensor_count != config.layers * projection_count || !config.workers) {
            throw std::invalid_argument("Invalid expert stream configuration");
        }
        size_t max_read = 0;
        for (size_t i = 0; i < config.tensor_count; ++i) {
            const auto &spec = config.tensors[i];
            if (spec.layer >= layers.size() || !spec.experts || !spec.stride || !spec.name ||
                spec.stride > SIZE_MAX / spec.experts || spec.stride > SIZE_MAX - layers[spec.layer].size) {
                throw std::invalid_argument("Invalid expert tensor inventory");
            }
            if (!packed && (spec.offset > source.size() || spec.stride * spec.experts > source.size() - spec.offset)) {
                throw std::invalid_argument("Expert tensor is outside the source file");
            }
            auto &layer = layers[spec.layer];
            if (layer.tensor_count >= projection_count || (layer.experts && layer.experts != spec.experts)) {
                throw std::invalid_argument("Inconsistent expert tensor inventory");
            }
            layer.experts = spec.experts;
            const auto plane = layer.tensor_count++;
            auto &tensor = layer.tensors[plane];
            tensor.name = spec.name;
            tensor.offset = spec.offset;
            tensor.stride = spec.stride;
            tensor.cache_offset = packed ? spec.packed_offset : layer.size;
            layer.size += spec.stride;
            max_read = std::max(max_read, spec.stride);
            if (resident) tensor.memory = std::make_unique<ResidentExpertTensor>(spec.stride, spec.experts);
            if (!locations.emplace(tensor.name, std::pair{spec.layer, plane}).second) {
                throw std::invalid_argument("Duplicate expert tensor name");
            }
        }
        for (size_t i = 0; i < layers.size(); ++i) {
            auto &layer = layers[i];
            if (layer.tensor_count != projection_count) throw std::invalid_argument("Missing expert projection");
            layer.cache.resize(layer.experts);
            layer.size_bonus = protection * std::log2(1.0 + 256 * 1024.0 / layer.size);
            if (packed) {
                layer.pack = config.pack[i];
                if (layer.pack.length != layer.size || layer.pack.stride < layer.size) {
                    throw std::invalid_argument("Inconsistent expert pack dimensions");
                }
                if (layer.pack.base > source.size() || layer.experts > (source.size() - layer.pack.base) / layer.pack.stride) {
                    throw std::invalid_argument("Expert layer is outside the packed file");
                }
                for (const auto &tensor : layer.tensors) {
                    if (tensor.cache_offset > layer.size - tensor.stride) {
                        throw std::invalid_argument("Expert projection is outside its packed record");
                    }
                }
                max_read = std::max(max_read, layer.pack.stride);
            }
        }
        const auto page = static_cast<size_t>(getpagesize());
        if (max_read > SIZE_MAX - 2 * page) throw std::invalid_argument("Expert read size overflow");
        pool = std::make_unique<ExpertReadPool>(source.fd(), config.workers, source.size(), max_read + 2 * page);
    }

    bool uses_resident_weights() const { return resident; }
    const ExpertStreamStats &stats() const { return counters; }
    size_t cached_bytes() const { return cache_bytes; }

    void begin_step(bool decode_step) { decode = decode_step; }
    void finish_step() { finish_group(); }

    void *supply(std::string_view name, const int32_t *ids, size_t count, size_t stride,
                 unsigned char *stage, unsigned char *alternate) {
        const auto start = Clock::now();
        const auto [layer_id, plane] = locations.at(name);
        auto &layer = layers[layer_id];
        auto &tensor = layer.tensors[plane];
        if (count != route_count || stride != tensor.stride) throw std::runtime_error("Invalid expert projection");
        if (layer_id != active_layer) {
            finish_group();
            start_group(layer_id, ids);
        } else if (!std::equal(routes.begin(), routes.end(), ids)) {
            throw std::runtime_error("Expert routes changed between projections");
        }
        if (projection >= projection_count) throw std::runtime_error("A projection was requested twice");
        if (projection == layer.order_count) {
            const auto end = layer.order.begin() + layer.order_count;
            if (std::find(layer.order.begin(), end, plane) != end) {
                throw std::runtime_error("A projection was requested twice");
            }
            layer.order[layer.order_count++] = plane;
        } else if (layer.order[projection] != plane) {
            throw std::runtime_error("Expert projection order changed");
        }

        if (packed) {
            if (projection == 0) {
                auto reads = submit_packed(layer, plane, stage);
                copy_cached(layer, plane, stage, true);
                collect(reads, false);
            } else {
                copy_cached(layer, plane, stage, false);
            }
        } else if (decode) {
            if (layer.order_count != projection_count) throw std::runtime_error("Projection order was not recorded");
            if (projection == 0) launch(layer, 0, stage);
            if (projection + 1 < projection_count) launch(layer, projection + 1, alternate);
            collect(pending[projection], projection != 0);
        } else {
            if (projection == 0) {
                std::vector<ExpertReadRequest> requests;
                requests.reserve(cold.size() * projection_count);
                for (size_t slot : cold) {
                    for (auto &plane_tensor : layer.tensors) {
                        requests.push_back(projection_read(plane_tensor, slot, nullptr));
                    }
                }
                auto reads = submit(requests);
                collect(reads, false);
            }
            copy_cached(layer, plane, stage, false);
        }
        ++projection;
        counters.provider_seconds += std::chrono::duration<double>(Clock::now() - start).count();
        return resident ? tensor.memory->data() : nullptr;
    }

private:
    using Clock = std::chrono::steady_clock;
    static constexpr size_t route_count = 8;
    static constexpr size_t projection_count = 3;
    static constexpr size_t no_layer = std::numeric_limits<size_t>::max();
    using Rank = std::tuple<double, uint64_t, size_t, size_t>;

    struct Tensor {
        std::string name;
        uint64_t offset = 0;
        size_t stride = 0;
        size_t cache_offset = 0;
        std::unique_ptr<ResidentExpertTensor> memory;
    };

    struct Entry {
        bool present = false;
        double tick = 0;
        double heat = 0;
        Rank rank;
        std::unique_ptr<unsigned char[]> weights;
    };

    struct Layer {
        std::array<Tensor, projection_count> tensors;
        std::array<size_t, projection_count> order{};
        size_t order_count = 0;
        size_t tensor_count = 0;
        size_t experts = 0;
        size_t size = 0;
        double size_bonus = 0;
        ExpertPackSpec pack{};
        std::vector<Entry> cache;
    };

    struct ReleaseBatch {
        void operator()(ExpertReadBatch *batch) const {
            {
                std::unique_lock lock(batch->mutex);
                batch->completed.wait(lock, [batch] { return batch->remaining == 0; });
            }
            delete batch;
        }
    };
    struct Pending {
        std::unique_ptr<ExpertReadBatch, ReleaseBatch> batch;
        size_t count = 0;
    };

    Pending submit(const std::vector<ExpertReadRequest> &requests) {
        Pending result;
        if (!requests.empty()) {
            result.batch.reset(pool->submit(requests.data(), requests.size()));
            result.count = requests.size();
            counters.read_requests += requests.size();
        }
        return result;
    }

    void collect(Pending &reads, bool ahead) {
        if (!reads.batch) return;
        auto &batch = *reads.batch;
        {
            std::unique_lock lock(batch.mutex);
            if (ahead) {
                counters.early_requests += reads.count;
                counters.early_ready += reads.count - batch.remaining;
            }
            batch.completed.wait(lock, [&batch] { return batch.remaining == 0; });
            if (batch.status) throw std::system_error(batch.status, std::generic_category(), "Read expert weights");
            counters.aligned_bytes += batch.bytes;
        }
        reads.batch.reset();
    }

    void start_group(size_t layer_id, const int32_t *ids) {
        active_layer = layer_id;
        auto &layer = layers[layer_id];
        ++clock;
        const double tick = static_cast<double>(clock) / layers.size();
        for (size_t slot = 0; slot < route_count; ++slot) {
            const auto id = ids[slot];
            if (id < 0 || static_cast<size_t>(id) >= layer.experts || std::find(ids, ids + slot, id) != ids + slot) {
                throw std::runtime_error("Invalid or repeated routed expert ID");
            }
            routes[slot] = id;
            auto &entry = layer.cache[id];
            if (entry.present) order.erase(entry.rank);
            if (half_life > 0) {
                entry.heat = 1.0 + entry.heat * std::exp2((entry.tick - tick) / half_life);
                entry.tick = tick;
                entry.rank = {tick + protection * std::log2(entry.heat) + layer.size_bonus, clock, layer_id, id};
            } else {
                entry.rank = {0.0, ++lru_clock, layer_id, id};
            }
            if (entry.present) {
                order.insert(entry.rank);
                ++counters.hits;
            } else {
                cold.push_back(slot);
                ++counters.misses;
                counters.payload_bytes += layer.size;
                if (!resident) working[slot] = std::make_unique_for_overwrite<unsigned char[]>(layer.size);
            }
        }
        counters.peak_group_bytes = std::max<uint64_t>(counters.peak_group_bytes, route_count * layer.size);
    }

    unsigned char *destination(Tensor &tensor, size_t slot) {
        return resident ? tensor.memory->claim(routes[slot]) : working[slot].get() + tensor.cache_offset;
    }

    ExpertReadRequest projection_read(Tensor &tensor, size_t slot, unsigned char *stage) {
        ExpertReadRequest request{tensor.offset + routes[slot] * tensor.stride, tensor.stride};
        request.copies[request.copy_count++] = {destination(tensor, slot), 0, tensor.stride};
        if (stage) request.copies[request.copy_count++] = {stage + slot * tensor.stride, 0, tensor.stride};
        return request;
    }

    Pending submit_packed(Layer &layer, size_t plane, unsigned char *stage) {
        auto &tensor = layer.tensors[plane];
        std::vector<ExpertReadRequest> requests;
        requests.reserve(cold.size());
        for (size_t slot : cold) {
            ExpertReadRequest request{layer.pack.base + routes[slot] * layer.pack.stride, layer.pack.length};
            if (resident) {
                for (auto &part : layer.tensors) {
                    request.copies[request.copy_count++] = {destination(part, slot), part.cache_offset, part.stride};
                }
            } else {
                request.copies[request.copy_count++] = {working[slot].get(), 0, layer.pack.length};
                request.copies[request.copy_count++] = {stage + slot * tensor.stride, tensor.cache_offset, tensor.stride};
            }
            requests.push_back(request);
        }
        return submit(requests);
    }

    void launch(Layer &layer, size_t position, unsigned char *stage) {
        const size_t plane = layer.order[position];
        auto &tensor = layer.tensors[plane];
        std::vector<ExpertReadRequest> requests;
        requests.reserve(cold.size());
        for (size_t slot : cold) requests.push_back(projection_read(tensor, slot, stage));
        pending[position] = submit(requests);
        copy_cached(layer, plane, stage, true);
    }

    void copy_cached(Layer &layer, size_t plane, unsigned char *stage, bool warm_only) const {
        if (resident) return;
        const auto &tensor = layer.tensors[plane];
        for (size_t slot = 0; slot < route_count; ++slot) {
            const auto &entry = layer.cache[routes[slot]];
            if (!entry.present && warm_only) continue;
            const auto *data = entry.present ? entry.weights.get() : working[slot].get();
            std::memcpy(stage + slot * tensor.stride, data + tensor.cache_offset, tensor.stride);
        }
    }

    void discard(const Layer &layer, size_t expert) {
        if (resident) {
            for (const auto &tensor : layer.tensors) tensor.memory->discard(expert);
        }
    }

    void admit(size_t slot) {
        auto &layer = layers[active_layer];
        const size_t id = routes[slot];
        auto &entry = layer.cache[id];
        if (layer.size > budget) {
            discard(layer, id);
            return;
        }

        // Find every victim before evicting any of them. A hot entry can veto admission.
        auto end = order.cbegin();
        size_t reclaimed = 0;
        while (cache_bytes - reclaimed > budget - layer.size) {
            if (end == order.cend()) throw std::runtime_error("Expert cache accounting mismatch");
            if (half_life > 0 && std::tuple{std::get<0>(*end), std::get<1>(*end)} >
                                 std::tuple{std::get<0>(entry.rank), std::get<1>(entry.rank)}) {
                discard(layer, id);
                return;
            }
            reclaimed += layers[std::get<2>(*end)].size;
            ++end;
        }
        for (auto iter = order.cbegin(); iter != end; ++iter) {
            const auto [score, time, layer_id, expert] = *iter;
            auto &victim_layer = layers[layer_id];
            auto &victim = victim_layer.cache[expert];
            victim.present = false;
            victim.weights.reset();
            discard(victim_layer, expert);
        }
        order.erase(order.cbegin(), end);
        cache_bytes = cache_bytes - reclaimed + layer.size;
        if (half_life <= 0) entry.rank = {0.0, ++lru_clock, active_layer, id};
        order.insert(entry.rank);
        entry.weights = std::move(working[slot]);
        entry.present = true;
        counters.peak_cache_bytes = std::max<uint64_t>(counters.peak_cache_bytes, cache_bytes);
    }

    void finish_group() {
        if (active_layer == no_layer) return;
        if (projection != projection_count) throw std::runtime_error("Incomplete routed expert group");
        const auto start = Clock::now();
        for (size_t slot : cold) admit(slot);
        for (size_t slot : cold) working[slot].reset();
        active_layer = no_layer;
        projection = 0;
        cold.clear();
        counters.provider_seconds += std::chrono::duration<double>(Clock::now() - start).count();
    }

    ExpertSourceFile source;
    const bool resident, packed;
    const size_t budget;
    const double half_life, protection;
    std::vector<Layer> layers;
    std::unordered_map<std::string_view, std::pair<size_t, size_t>> locations;
    std::set<Rank> order;
    std::array<int32_t, route_count> routes{};
    std::vector<size_t> cold;
    std::array<std::unique_ptr<unsigned char[]>, route_count> working;
    std::unique_ptr<ExpertReadPool> pool;
    std::array<Pending, projection_count> pending;
    size_t active_layer = no_layer, projection = 0, cache_bytes = 0;
    uint64_t clock = 0, lru_clock = 0;
    bool decode = false;
    ExpertStreamStats counters;
};
