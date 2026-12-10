#undef NDEBUG
#include "expert_stream.h"

#include <cassert>
#include <fstream>
#include <iostream>

int main(int argc, char **argv) {
    assert(argc == 3);
    const size_t page = static_cast<size_t>(getpagesize());
    const size_t stride = page + page / 2;
    const size_t experts = 16;
    const size_t record = stride * 3;
    const size_t padded = (record + page - 1) / page * page;
    const std::array<const char *, 3> names{"gate", "up", "down"};
    std::array<ExpertTensorSpec, 3> specs{};
    auto write = [stride](std::ofstream &output, size_t expert, size_t plane) {
        const std::string weights(stride, static_cast<char>(expert + 32 * plane + 1));
        output.write(weights.data(), weights.size());
    };
    {
        std::ofstream unpacked(argv[1], std::ios::binary);
        std::ofstream packed(argv[2], std::ios::binary);
        for (size_t plane = 0; plane < 3; ++plane) {
            specs[plane] = {names[plane], plane * experts * stride, stride, 0, experts, plane * stride};
            for (size_t expert = 0; expert < experts; ++expert) write(unpacked, expert, plane);
        }
        const std::string padding(padded - record, 0);
        for (size_t expert = 0; expert < experts; ++expert) {
            for (size_t plane = 0; plane < 3; ++plane) write(packed, expert, plane);
            packed.write(padding.data(), padding.size());
        }
        assert(unpacked && packed);
    }
    const ExpertPackSpec pack_spec{0, padded, record};
    std::vector<unsigned char> stage[2] = {
        std::vector<unsigned char>(stride * 8), std::vector<unsigned char>(stride * 8)};
    const std::array<int32_t, 8> base{0, 1, 2, 3, 4, 5, 6, 7};
    {
        NativeExpertStream engine({argv[1], specs.data(), specs.size(), nullptr, 1, record, 2, 0.0, 0.0, true});
        engine.begin_step(false);
        engine.supply(names[0], base.data(), base.size(), stride, nullptr, nullptr);
        bool rejected = false;
        try {
            engine.supply(names[0], base.data(), base.size(), stride, nullptr, nullptr);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        assert(rejected);
    }
    {
        auto invalid = specs;
        invalid.back().offset += stride;
        bool rejected = false;
        try {
            NativeExpertStream engine({argv[1], invalid.data(), invalid.size(), nullptr, 1, record, 2, 0.0, 0.0, true});
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        assert(rejected);
    }
    const std::array<int, 7> starts{0, 6, 0, 8, 0, 2, 0};
    for (const double half_life : {0.0, 64.0}) {
        for (const size_t budget : {size_t{0}, record * 2}) {
            ExpertStreamStats reference{};
            for (const bool packed : {false, true}) {
                for (const bool resident : {false, true}) {
                    NativeExpertStream engine({
                        packed ? argv[2] : argv[1], specs.data(), specs.size(), packed ? &pack_spec : nullptr,
                        1, budget, 2, half_life, 8.0, resident,
                    });
                    for (size_t step = 0; step < starts.size(); ++step) {
                        engine.begin_step(step != 0);
                        auto ids = base;
                        for (auto &id : ids) id += starts[step];
                        for (size_t plane = 0; plane < 3; ++plane) {
                            auto *slot = resident ? nullptr : stage[plane % 2].data();
                            auto *alternate = resident ? nullptr : stage[(plane + 1) % 2].data();
                            auto *result = static_cast<unsigned char *>(
                                engine.supply(names[plane], ids.data(), ids.size(), stride, slot, alternate)
                            );
                            const auto *output = resident ? result : slot;
                            for (size_t rank = 0; rank < ids.size(); ++rank) {
                                const auto index = resident ? static_cast<size_t>(ids[rank]) : rank;
                                const auto value = static_cast<unsigned char>(ids[rank] + 32 * plane + 1);
                                const auto *first = output + index * stride;
                                assert(std::all_of(first, first + stride, [value](auto byte) { return byte == value; }));
                            }
                        }
                        engine.finish_step();
                    }
                    const auto &stats = engine.stats();
                    assert(stats.peak_cache_bytes == budget);
                    assert(stats.read_requests == stats.misses * (packed ? 1 : 3));
                    assert(stats.payload_bytes == stats.misses * record);
                    assert(stats.hits + stats.misses == starts.size() * base.size());
                    if (!packed && !resident) reference = stats;
                    assert(stats.hits == reference.hits && stats.misses == reference.misses);
                    if (budget) assert(stats.hits && stats.misses);
                    else assert(!stats.hits);
                }
            }
        }
    }
    std::cout << "Passed all four native modes with zero cache and with forced eviction, for LRU and reuse-aware policy.\n";
}
