#include "ggml-vulkan/ggml-vulkan-fa-gqa.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace {

void expect(const char * field, uint32_t actual, uint32_t expected) {
    if (actual != expected) {
        std::fprintf(stderr, "%s: got %u, expected %u\n", field, actual, expected);
        std::exit(EXIT_FAILURE);
    }
}

void check_mapping(bool merge, uint32_t block_rows, uint32_t ratio, uint32_t tokens,
                   uint32_t expected_t, uint32_t expected_x, uint32_t expected_tail) {
    const auto grid = ggml_vk_fa::make_gqa_grid(merge, true, GGML_TYPE_F16, false, false, false, block_rows, ratio, tokens);
    expect("tokens per workgroup", grid.tokens_per_wg, expected_t);
    expect("workgroups", grid.groups_x, expected_x);

    uint32_t written = 0;
    for (uint32_t group = 0; group < grid.groups_x; ++group) {
        const uint32_t live = ggml_vk_fa::gqa_live_rows(tokens, ratio, grid.tokens_per_wg, group);
        expect("live rows", live, group + 1 == expected_x ? expected_tail : expected_t * ratio);
        // Walk physical tile rows as the shader does. The emitted (token, head) pairs must cover the output once.
        for (uint32_t row = 0; row < block_rows && row < live; ++row) {
            const uint32_t token = group * grid.tokens_per_wg + row / ratio;
            const uint32_t head = row % ratio;
            expect("output token", token, written / ratio);
            expect("output head", head, written % ratio);
            ++written;
        }
    }
    expect("rows written", written, tokens * ratio);
}

void check_decisions() {
    constexpr uint32_t br = 16;
    const struct {
        bool enabled, cm1, mr, sparse, xe;
        uint32_t ratio, tokens, n, expected_slot, expected_x;
        bool merged;
        ggml_type k_type = GGML_TYPE_F16;
    } cases[] = {
        {false, true,  false, false, false, 3,  8,   3,   3,   8, false}, // mode 0
        {true,  false, false, false, false, 3,  8,   3,   3,   8, false}, // scalar / cm2
        {true,  true,  true,  false, false, 1, 64,  64,  64,  64, false}, // MR prefill
        {true,  true,  true,  false, false, 3,  8,   3,   3,   8, false}, // MR exclusion alone
        {true,  true,  false, true,  false, 3,  8,   3,   3,   8, false},
        {true,  true,  false, false, true,  3,  8,   3,   3,   8, false},
        {true,  true,  false, false, false, 1, 512, 512, 512, 512, false},
        {true,  true,  false, false, false, 3,  1,   3,   3,   1, false},
        {true,  true,  false, false, false, 16, 8,  16,  16,   8, false},
        {true,  true,  false, false, false, 17, 8,  17,  17,   8, false},
        {true,  true,  false, false, false, 3,  2,   3,   5,   1, true},
        {true,  true,  false, false, false, 4,  8,   4,   4,   2, true},
        {true,  true,  false, false, false, 3,  8,   3,   5,   2, true, GGML_TYPE_Q8_0},
        {true,  true,  false, false, false, 3,  8,   3,   5,   2, true, GGML_TYPE_BF16},
    };
    for (const auto & c : cases) {
        const auto grid = ggml_vk_fa::make_gqa_grid(c.enabled, c.cm1, c.k_type, c.mr, c.sparse, c.xe, br, c.ratio, c.tokens);
        expect("merged pipeline", grid.merged(), c.merged);
        expect("push slot 0", grid.push_rows(c.n), c.expected_slot);
        expect("dispatch x", grid.groups_x, c.expected_x);
    }
}

void check_per_type_keys() {
    constexpr uint32_t br = 16, ratio = 3, tokens = 8;
    for (const auto k : {GGML_TYPE_TBQ3_0, GGML_TYPE_TBQ4_0, GGML_TYPE_PQ3_0, GGML_TYPE_PQ4_0,
                         GGML_TYPE_TBQ3_0_64, GGML_TYPE_TBQ4_0_64, GGML_TYPE_PQ3_0_64, GGML_TYPE_PQ4_0_64}) {
        const auto grid = ggml_vk_fa::make_gqa_grid(true, true, k, false, false, false, br, ratio, tokens);
        expect("per-type merged pipeline", grid.merged(), false);
        expect("per-type tokens per workgroup", grid.tokens_per_wg, 1);
        expect("per-type push slot 0", grid.push_rows(ratio), ratio);
        expect("per-type dispatch x", grid.groups_x, tokens);
        expect("per-type exclusion", uint32_t(grid.reason), uint32_t(ggml_vk_fa::split_reason::per_type_k));
    }
}

using namespace ggml_vk_fa;

constexpr decode_device rdna = {40, 32, 256, 64};
constexpr uint32_t kv_heads = 8;
constexpr uint32_t block_cols = 64;
constexpr split_limits roomy = {65535, 1u << 27, 1u << 17};

void expect_layout(const char * policy, split_layout actual, split_layout expected,
                   uint32_t kv, uint32_t rows, uint32_t streams) {
    if (actual.count != expected.count || actual.keys != expected.keys) {
        std::fprintf(stderr, "%s KV=%u rows=%u streams=%u: got %u/%u, expected %u/%u\n", policy, kv, rows,
                     streams, actual.count, actual.keys, expected.count, expected.keys);
        std::exit(EXIT_FAILURE);
    }
}

void check_split(uint32_t kv, uint32_t rows, uint32_t streams, split_layout expected,
                 split_limits limits = roomy, uint32_t cores = rdna.cores, uint32_t alignment = block_cols) {
    expect_layout("decode", decode_split(cores, kv, alignment, rows, kv_heads, streams, limits), expected, kv, rows, streams);
}

void check_decode_shapes() {
    check_split(3072, 1, 1, {10, 320});
    check_split(3072, 3, 1, {3, 1024});
    check_split(3072, 4, 1, {2, 1536});
    check_split(3072, 8, 1, {1, 3072});
    check_split(3072, 1, 8, {1, 3072});
    check_split(19456, 1, 1, {10, 1984});
    check_split(19456, 3, 1, {3, 6528});
    check_split(19456, 4, 1, {2, 9728});
    check_split(19456, 8, 1, {1, 19456});
    check_split(19456, 1, 8, {1, 19456});
}

void check_legacy_boundaries() {
    check_split(1, 1, 1, {1, 64});
    check_split(1024, 1, 1, {8, 128});
    check_split(3072, 3, 8, {0, 3072});
    check_split(2304, 1, 1, {5, 480}, roomy, 20, 32);
}

void check_capacity_limits() {
    check_split(3072, 2, 1, {4, 768}, {roomy.groups_x, 4 * roomy.bytes_per_split, roomy.bytes_per_split});
    check_split(3072, 2, 1, {3, 1024}, {7, roomy.storage_range, roomy.bytes_per_split});
    check_split(3073, 2, 1, {3, 1088}, {6, roomy.storage_range, roomy.bytes_per_split});
    check_split(2561, 1, 1, {11, 256});
    check_split(2561, 1, 1, {9, 320}, {10, roomy.storage_range, roomy.bytes_per_split});
    check_split(3072, 2, 1, {1, 3072}, {roomy.groups_x, 0, roomy.bytes_per_split});
}

void check_merge_mode() {
    expect("explicit mode off", uint32_t(parse_gqa_merge_mode("0")), 0);
    expect("default mode", uint32_t(parse_gqa_merge_mode(nullptr)), 2);
    for (const char * value : {"1", "2", "", "00", "other"}) {
        expect("rule A mode", uint32_t(parse_gqa_merge_mode(value)), 2);
    }
}

void check_merge_conditions() {
    using mode = gqa_merge_mode;
    using reason = split_reason;
    const auto check = [](const char * name, mode m, bool cm1, bool mr, bool sparse, bool xe_active,
                          reason expected_merge, reason expected_resplit) {
        const auto plan = make_gqa_plan(m, cm1, GGML_TYPE_F16, mr, sparse, xe_active, 16, 3, 8, false, true, 1, rdna);
        expect(name, uint32_t(plan.grid.reason), uint32_t(expected_merge));
        expect(name, uint32_t(plan.resplit), uint32_t(expected_resplit));
    };
    //                        mode          cm1    MR     sparse Xe     merge reason       final reason
    check("off",             mode::off,     true,  false, false, false, reason::mode,      reason::mode);
    check("resplit",         mode::resplit, true,  false, false, false, reason::eligible,  reason::eligible);
    check("not cm1",         mode::resplit, false, false, false, false, reason::not_cm1,   reason::not_cm1);
    check("MR",              mode::resplit, true,  true,  false, false, reason::multi_row, reason::multi_row);
    check("sparse",          mode::resplit, true,  false, true,  false, reason::sparse,    reason::sparse);
    check("active Xe",       mode::resplit, true,  false, false, true,  reason::xe_active, reason::xe_active);
}

void check_resplit_reasons() {
    using mode = gqa_merge_mode;
    using reason = split_reason;
    constexpr uint32_t br = 16;
    const struct {
        const char * name;
        uint32_t ratio, tokens;
        bool xe_eligible, safe_partials;
        uint32_t streams;
        decode_device device;
        reason expected;
    } cases[] = {
        // Independent changes to an eligible dispatch; tokens == Br is still decode.
        // name               gqa  tokens    Xe     safe   streams  device             reason
        {"eligible at Br",     3,  br,       false, true,  1,       rdna,              reason::eligible},
        {"not grouped",        1,  br,       false, true,  1,       rdna,              reason::not_gqa},
        {"one token",          3,  1,        false, true,  1,       rdna,              reason::no_packing},
        {"one token per tile", br, 8,        false, true,  1,       rdna,              reason::no_packing},
        {"too many tokens",    3,  br + 1,   false, true,  1,       rdna,              reason::too_many_rows},
        {"Xe eligible",        3,  br,       true,  true,  1,       rdna,              reason::xe_eligible},
        {"unsafe partials",    3,  br,       false, false, 1,       rdna,              reason::unsafe_partials},
        {"multiple streams",   3,  br,       false, true,  2,       rdna,              reason::multi_stream},
        {"unknown cores",      3,  br,       false, true,  1,       {0, 32, 256, 64},  reason::unknown_cores},
        {"unknown waves",      3,  br,       false, true,  1,       {40, 0, 256, 64},  reason::unknown_waves},
        {"unknown subgroup",   3,  br,       false, true,  1,       {40, 32, 256, 0},  reason::unknown_subgroup},
    };
    for (const auto & c : cases) {
        const auto plan = make_gqa_plan(mode::resplit, true, GGML_TYPE_F16, false, false, false, br, c.ratio,
                                        c.tokens, c.xe_eligible, c.safe_partials, c.streams, c.device);
        expect(c.name, uint32_t(plan.resplit), uint32_t(c.expected));
    }
}

void check_rule_a() {
    using reason = split_reason;
    constexpr uint32_t br = 16, kv = 3072;
    const struct {
        uint32_t ratio, tokens, streams;
        bool safe;
        reason resplit, pack;
        uint32_t t, x;
    } cases[] = {
        {3,  2, 8, true,  reason::multi_stream,     reason::short_tile, 1, 2},
        {3,  3, 8, true,  reason::multi_stream,     reason::eligible,   5, 1},
        {3,  2, 1, true,  reason::eligible,         reason::eligible,   5, 1},
        {4,  8, 8, true,  reason::multi_stream,     reason::eligible,   4, 2},
        {8,  8, 8, true,  reason::multi_stream,     reason::short_tile, 1, 8},
        {5,  8, 8, true,  reason::multi_stream,     reason::eligible,   3, 3},
        {3, br + 1, 1, true, reason::too_many_rows, reason::eligible,   5, 4},
        {3,  2, 1, false, reason::unsafe_partials,  reason::short_tile, 1, 2},
    };
    for (const auto & c : cases) {
        const auto plan_for = [&](gqa_merge_mode mode) {
            return make_gqa_plan(mode, true, GGML_TYPE_F16, false, false, false, br, c.ratio, c.tokens,
                                 false, c.safe, c.streams, rdna);
        };
        const auto plan = plan_for(gqa_merge_mode::resplit);
        expect("resplit reason", uint32_t(plan.resplit), uint32_t(c.resplit));
        expect("pack reason", uint32_t(plan.grid.reason), uint32_t(c.pack));
        expect("tile capacity", plan.grid.tokens_per_wg, c.t);
        expect("dispatch x", plan.grid.groups_x, c.x);
        expect("push slot 0", plan.grid.push_rows(c.ratio), c.t == 1 ? c.ratio : c.t);

        const auto per_token = c.tokens > br ? split_layout{1, kv} :
            legacy_split(kv, block_cols, legacy_groups_per_core * rdna.cores / (c.tokens * kv_heads * c.streams));
        const auto split_for = [&](const gqa_plan & p) {
            return p.select_split(per_token, rdna, kv, block_cols, kv_heads, c.streams, roomy);
        };
        const auto split = split_for(plan);
        expect_layout("rule A", split, c.resplit == reason::eligible ? split_layout{10, 320} : per_token,
                      kv, c.tokens, c.streams);
        if (c.pack == reason::short_tile) {
            const auto off = plan_for(gqa_merge_mode::off);
            expect("fallback pipeline", plan.grid.merged(), off.grid.merged());
            expect("fallback x", plan.grid.groups_x, off.grid.groups_x);
            expect("fallback slot 0", plan.grid.push_rows(c.ratio), off.grid.push_rows(c.ratio));
            expect_layout("fallback split", split, split_for(off), kv, c.tokens, c.streams);
        }
    }
}

void check_partial_safety() {
    expect("masked half",     safe_gqa_partials(true,  false, false), false);
    expect("unmasked half",   safe_gqa_partials(false, false, false), true);
    expect("masked F32",      safe_gqa_partials(true,  true,  false), true);
    expect("masked coopmat2", safe_gqa_partials(true,  false, true),  true);
}

void check_merged_shapes() {
    constexpr uint32_t br = 16, hsv = 128, streams = 1;
    const struct {
        uint32_t ratio, tokens, kv;
        split_layout per_token, packed;
        ggml_type k_type = GGML_TYPE_F16;
    } shapes[] = {
        // Packing changes the row count for the legacy split, not the workgroups requested per core.
        {3, 1, 1536, {8,  192}, { 8, 192}},
        {3, 1, 2048, {8,  256}, { 8, 256}},
        {3, 1, 2304, {9,  256}, { 9, 256}},
        {3, 1, 4096, {10, 448}, {10, 448}},
        {3, 2, 1536, {5,  320}, { 8, 192}},
        {3, 2, 2304, {5,  512}, { 9, 256}},
        {3, 2, 4096, {5,  832}, {10, 448}},
        {3, 3, 1536, {3,  512}, { 8, 192}},
        {3, 3, 2304, {3,  768}, { 9, 256}},
        {3, 3, 4096, {3, 1408}, {10, 448}},
        {3, 3, 8192, {3, 2752}, {10, 832}},
        {3, 3, 17408, {3, 5824}, {10, 1792}},
        {3, 3, 18432, {3, 6144}, {10, 1856}},
        {3, 4, 1536, {2,  768}, { 8, 192}},
        {3, 4, 2304, {2, 1152}, { 9, 256}},
        {3, 4, 4096, {2, 2048}, {10, 448}},
        {3, 4, 8192, {2, 4096}, {10, 832}},
        {3, 4, 17408, {2, 8704}, {10, 1792}},
        {3, 4, 18432, {2, 9216}, {10, 1856}},
        {3, 8, 1536, {1, 1536}, { 5, 320}},
        {3, 8, 2304, {1, 2304}, { 5, 512}},
        {3, 8, 4096, {1, 4096}, { 5, 832}},
        {4, 8, 2048, {1, 2048}, { 5, 448}},
        {4, 8, 3072, {1, 3072}, { 5, 640}},
        {4, 8, 3072, {1, 3072}, { 1, 3072}, GGML_TYPE_TBQ3_0},
        {4, 8, 3072, {1, 3072}, { 1, 3072}, GGML_TYPE_PQ4_0_64},
        {4, 8, 4096, {1, 4096}, { 5, 832}},
    };
    for (const auto & s : shapes) {
        const auto plan = make_gqa_plan(gqa_merge_mode::resplit, true, s.k_type, false, false, false, br,
                                        s.ratio, s.tokens, false, true, streams, rdna);
        const uint64_t bytes = (uint64_t(hsv) + 2) * sizeof(float) * (kv_heads * s.ratio) * s.tokens * streams;
        const split_limits limits = {roomy.groups_x, roomy.storage_range, bytes};
        const auto per_token = legacy_split(s.kv, block_cols, legacy_groups_per_core * rdna.cores / (s.tokens * kv_heads * streams));
        const auto packed = plan.select_split(per_token, rdna, s.kv, block_cols, kv_heads, streams, limits);
        std::printf("k=%s gqa=%u tokens=%u kv=%u merged_x=%u per_token=%u/%u packed=%u/%u\n",
                    ggml_type_name(s.k_type), s.ratio, s.tokens, s.kv, plan.grid.groups_x, per_token.count, per_token.keys,
                    packed.count, packed.keys);
        expect_layout("per-token", per_token, s.per_token, s.kv, s.tokens, streams);
        expect_layout("packed", packed, s.packed, s.kv, s.tokens, streams);
    }
}

} // namespace

int main() {
    check_decisions();
    check_per_type_keys();
    constexpr uint32_t br = 16;
    //                           ratio, tokens, T, X, live rows in the last group
    check_mapping(false, br,         3,      8, 1, 8,  3);
    check_mapping(true,  br,         1,      8, 1, 8,  1);
    check_mapping(true,  br,         2,      1, 1, 1,  2);
    check_mapping(true,  br,         3,      8, 5, 2,  9);
    check_mapping(true,  br,         4,      5, 4, 2,  4);
    check_mapping(true,  br,         8,      7, 2, 4,  8);
    check_mapping(true,  br,        16,      8, 1, 8, 16);
    check_mapping(true,  2 * br,     4,      8, 8, 1, 32);
    check_decode_shapes();
    check_legacy_boundaries();
    check_capacity_limits();
    check_merge_mode();
    check_merge_conditions();
    check_resplit_reasons();
    check_rule_a();
    check_partial_safety();
    check_merged_shapes();
}
