// Hardware-independent tests for fitting policy and memory arithmetic.
// Covers automatic acceleration, placement overrides, shared-memory budgets,
// and context interpolation without loading model weights or a GPU backend.

#include "../common/fit.h"

#include <cstdio>
#include <cstdint>
#include <vector>
#include <stdexcept>

constexpr int64_t GiB = 1024LL * 1024 * 1024;

static int failures = 0;

static void expect_i64(const char * label, int64_t got, int64_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %lld, want %lld\n", label, (long long) got, (long long) want);
        failures++;
    }
}

static void expect_u32(const char * label, uint32_t got, uint32_t want) {
    if (got != want) {
        fprintf(stderr, "FAIL %s: got %u, want %u\n", label, got, want);
        failures++;
    }
}

static void test_auto_cache_backends() {
    struct backend_case {
        const char * name;
        bool default_auto;
        bool explicit_auto;
    };
    const backend_case cases[] = {
        {"CUDA",   true,  true},
        {"Vulkan", false, true},
        {"ROCm",   false, true},
        {"MUSA",   false, true},
        {"SYCL",   false, true},
        {"MTL",    false, true},
        {"OpenCL", false, false},
        {"CPU",    false, true},
        {"RPC",    false, true},
        {"",       false, true},
        {nullptr,  false, true},
    };
    for (const auto & tc : cases) {
        const char * label = tc.name ? tc.name : "unknown backend";
        expect_i64(label, common_fit_auto_moe_cache_backend(tc.name, false), tc.default_auto);
        expect_i64(label, common_fit_auto_moe_cache_backend(tc.name, true), tc.explicit_auto);
    }
}

static void test_automatic_acceleration() {
    // Each row starts from the CLI's automatic defaults. Exercise both model
    // types: MoE should select caching, dense should select prefetch.
    enum scenario {
        DEFAULTS, DISABLED, RESOLVED, CPU_ONLY, MULTI_GPU, UNIFIED,
        UNSUPPORTED_CACHE, NO_COPY_STREAM, NO_OFFLOAD, TRAINING,
    };
    struct test_case {
        const char * label;
        scenario config;
        bool want_cache;
        bool want_prefetch;
    };
    const test_case cases[] = {
        { "automatic defaults", DEFAULTS, true, true },
        { "explicit disable", DISABLED, false, false },
        { "already selected or explicit value", RESOLVED, false, false },
        { "CPU only", CPU_ONLY, false, false },
        { "multiple GPUs", MULTI_GPU, false, false },
        { "unified memory", UNIFIED, false, false },
        { "unsupported cache backend", UNSUPPORTED_CACHE, false, true },
        { "no copy stream", NO_COPY_STREAM, true, false },
        { "operation offload disabled", NO_OFFLOAD, false, false },
        { "training", TRAINING, false, false },
    };
    const auto mparams = llama_model_default_params();
    for (const auto & tc : cases) {
        auto cparams = llama_context_default_params();
        cparams.moe_cache_auto = tc.config != DISABLED;
        cparams.moe_cache_size = tc.config == RESOLVED ? GiB : 0;
        cparams.prefetch_weights = tc.config == RESOLVED;
        cparams.op_offload = tc.config != NO_OFFLOAD;
        cparams.training = tc.config == TRAINING;
        const size_t nd = tc.config == CPU_ONLY ? 0 : tc.config == MULTI_GPU ? 2 : 1;
        for (uint32_t n_expert : { 0U, 8U }) {
            expect_i64(tc.label, common_fit_auto_moe_cache(
                mparams, cparams, n_expert, nd, tc.config == UNIFIED, tc.config != UNSUPPORTED_CACHE),
                n_expert > 0 && tc.want_cache);
            expect_i64(tc.label, common_fit_auto_prefetch_weights(
                cparams, tc.config != DISABLED, n_expert, nd, tc.config == UNIFIED, tc.config != NO_COPY_STREAM),
                n_expert == 0 && tc.want_prefetch);
        }
    }
}

static void test_auto_cache_preserves_context_fitting() {
    auto mparams = llama_model_default_params();
    auto cparams = llama_context_default_params();
    cparams.moe_cache_auto = true;

    // Cache selection defers context reduction until a recursive fit. Explicit
    // placement cannot reach that recursion: step 3 rejects it. Those callers
    // must retain the ordinary context-reduction path instead.
    for (int n_gpu_layers : { 0, 12, 999 }) {
        mparams.n_gpu_layers = n_gpu_layers;
        expect_i64("explicit -ngl must not defer context fitting",
            common_fit_auto_moe_cache(mparams, cparams, 8, 1, false, true), false);
    }
    mparams = llama_model_default_params();
    llama_model_tensor_buft_override overrides[] = {
        { "blk\\.\\d+\\.ffn_.*_exps", nullptr },
        { nullptr, nullptr },
    };
    mparams.tensor_buft_overrides = overrides;
    expect_i64("--cpu-moe / -ot must not defer context fitting",
        common_fit_auto_moe_cache(mparams, cparams, 8, 1, false, true), false);

    // An allocated but empty overrides array is the normal CLI default.
    mparams.tensor_buft_overrides = &overrides[1];
    expect_i64("empty overrides still allow automatic cache",
        common_fit_auto_moe_cache(mparams, cparams, 8, 1, false, true), true);
}

#ifndef _WIN32
// Inject an exception from the probe's logger to exercise unwinding before
// any of the explicit model/context failure checks can restore the callback.
static void test_probe_logger_restoration() {
    ggml_log_callback original_callback;
    void * original_data;
    llama_log_get(&original_callback, &original_data);
    struct injected_exception {};
    bool inject = true;
    const auto callback = +[](ggml_log_level, const char *, void * data) {
        if (*static_cast<bool *>(data)) {
            throw injected_exception{};
        }
    };
    llama_log_set(callback, &inject);
    auto mparams = llama_model_default_params();
    auto cparams = llama_context_default_params();
    std::vector<ggml_backend_dev_t> devices;
    uint32_t layers = 0, layers_skip = 0, context = 0, experts = 0;
    bool caught = false;
    try {
        common_get_device_memory_data({ "/nonexistent-fit-test/model.gguf" }, &mparams, &cparams, devices,
                                      layers, layers_skip, context, experts, GGML_LOG_LEVEL_ERROR);
    } catch (const injected_exception &) {
        caught = true;
    }
    inject = false;
    ggml_log_callback restored_callback;
    void * restored_data;
    llama_log_get(&restored_callback, &restored_data);
    expect_i64("probe exception injected", caught, true);
    expect_i64("probe restores callback", restored_callback == callback, true);
    expect_i64("probe restores callback data", restored_data == &inject, true);
    // A second probe verifies that unwinding released the serialization mutex.
    try {
        common_get_device_memory_data({ "/nonexistent-fit-test/model.gguf" }, &mparams, &cparams, devices,
                                      layers, layers_skip, context, experts, GGML_LOG_LEVEL_ERROR);
    } catch (const std::runtime_error &) {
    }
    llama_log_get(&restored_callback, &restored_data);
    expect_i64("failed load restores callback", restored_callback == callback, true);
    expect_i64("failed load restores callback data", restored_data == &inject, true);
    llama_log_set(original_callback, original_data);
}
#endif

// Programmatic callers need not pad explicit overrides to the fitter's
// maximum output size. ASan checks both the snapshot and error rollback.
static void test_compact_override_rollback() {
    for (bool fail : { false, true }) {
        for (size_t count : { size_t(0), size_t(1), size_t(3) }) {
            std::vector<llama_model_tensor_buft_override> overrides(count + 1);
            for (size_t i = 0; i < count; ++i) {
                overrides[i] = { "blk.*", nullptr };
            }
            overrides[count] = { nullptr, nullptr };
            overrides.shrink_to_fit();
            const auto original = overrides;
            auto mparams = llama_model_default_params();
            auto cparams = llama_context_default_params();
            mparams.tensor_buft_overrides = overrides.data();
            if (fail) {
                mparams.split_mode = LLAMA_SPLIT_MODE_TENSOR;
            }
            const auto original_ngl = mparams.n_gpu_layers;
            const auto original_ctx = cparams.n_ctx;
            std::vector<float> split(llama_max_devices(), 0.0f);
            std::vector<size_t> margins(llama_max_devices(), 0);
            const auto status = common_fit_params(
                { "/nonexistent-fit-test/model.gguf" }, &mparams, &cparams,
                split.data(), overrides.data(), margins.data(), 0, nullptr, false, GGML_LOG_LEVEL_ERROR);
            expect_i64("fit returns expected failure status", status,
                fail ? COMMON_PARAMS_FIT_STATUS_FAILURE : COMMON_PARAMS_FIT_STATUS_ERROR);
            expect_i64("rollback preserves override pointer", mparams.tensor_buft_overrides == overrides.data(), true);
            expect_i64("rollback preserves GPU layers", mparams.n_gpu_layers, original_ngl);
            expect_u32("rollback preserves context", cparams.n_ctx, original_ctx);
            for (size_t i = 0; i <= count; ++i) {
                expect_i64("rollback preserves pattern", overrides[i].pattern == original[i].pattern, true);
                expect_i64("rollback preserves buffer type", overrides[i].buft == original[i].buft, true);
            }
        }
    }
}

static void test_host_weights_evictable() {
    struct evictable_case {
        const char *   label;
        llama_load_mode load_mode;
        bool           mmap_supported;
        bool           shares_host;
        bool           evictable;
    };
    const evictable_case cases[] = {
        {"mmap",                              LLAMA_LOAD_MODE_MMAP,       true,  false, true },
        {"auto maps the file",                LLAMA_LOAD_MODE_AUTO,       true,  false, true },
        {"auto without mmap support",         LLAMA_LOAD_MODE_AUTO,       false, false, false},
        {"none",                              LLAMA_LOAD_MODE_NONE,       true,  false, false},
        {"mlock",                             LLAMA_LOAD_MODE_MLOCK,      true,  false, false},
        {"mmap with mlock",                   LLAMA_LOAD_MODE_MMAP_MLOCK, true,  false, false},
        {"direct io",                         LLAMA_LOAD_MODE_DIRECT_IO,  true,  false, false},
        {"mmap next to a shared device",      LLAMA_LOAD_MODE_MMAP,       true,  true,  false},
        {"auto next to a shared device",      LLAMA_LOAD_MODE_AUTO,       true,  true,  false},
    };
    for (const auto & tc : cases) {
        expect_i64(tc.label, common_fit_host_weights_evictable(tc.load_mode, tc.mmap_supported, tc.shares_host), tc.evictable);
    }
}

static void test_host_model_resident() {
    common_device_memory_data host_row = {};
    host_row.model         = 1000;
    host_row.model_copied  = 300;
    host_row.model_wrapped = 200;

    // no device: nothing shares host memory, so mapped weights stay evictable where the system can map the file
    const std::vector<ggml_backend_dev_t> no_devices;
    llama_model_params mparams = llama_model_default_params();

    mparams.load_mode = LLAMA_LOAD_MODE_MMAP;
    expect_i64("mapped weights are evictable, the copied ones resident",
        common_fit_host_model_resident(mparams, no_devices, host_row), llama_supports_mmap() ? 300 : 800);

    mparams.load_mode = LLAMA_LOAD_MODE_NONE;
    expect_i64("a load that reads the file keeps every weight but the ones a device wraps",
        common_fit_host_model_resident(mparams, no_devices, host_row), 800);
}

static void test_mapped_views_overlap() {
    constexpr size_t page       = 16384;
    constexpr size_t max_buffer = 100 * page;
    constexpr size_t max_tensor = 9 * page + 1; // padded to 10 pages, plus one page of slack: views overlap by 11 pages

    expect_i64("weights within one view",
        common_fit_mapped_views_overlap(100 * page, max_buffer, max_tensor, page), 0);
    // views at 0 and 89 pages, the second ends at 150: 161 pages wrapped
    expect_i64("two views overlap once",
        common_fit_mapped_views_overlap(150 * page, max_buffer, max_tensor, page), 11 * page);
    // views at 0, 89 and 178 pages, the third ends at 250: 272 pages wrapped
    expect_i64("three views overlap twice",
        common_fit_mapped_views_overlap(250 * page, max_buffer, max_tensor, page), 22 * page);
}

int main() {
    ggml_time_init();
    test_compact_override_rollback();
#ifndef _WIN32
    // The probe's logger guard is not restored when the injected exception
    // unwinds back across the llama DLL boundary on Windows; skip until the
    // unwinding path is fixed.
    test_probe_logger_restoration();
#endif
    test_auto_cache_backends();
    test_automatic_acceleration();
    test_auto_cache_preserves_context_fitting();
    test_host_weights_evictable();
    test_host_model_resident();
    test_mapped_views_overlap();
    // --- common_fit_shared_pool_deficit ---

    // nd == 1, discrete GPU: device demand never counts against the host pool.
    expect_i64("discrete GPU never folds",
        common_fit_shared_pool_deficit({14 * GiB}, {false}, 8 * GiB, 11 * GiB, 1 * GiB),
        4 * GiB); // host row alone: 8 - 11 = -3 free, short of the 1 GiB margin by 4

    // nd == 1, shared device, device surplus but combined deficit — the
    // measured Gemma ngl=48 shape: device row passes on its own, the pool sum
    // does not.
    expect_i64("shared device folds into the pool",
        common_fit_shared_pool_deficit({14 * GiB}, {true}, 18 * GiB, 5 * GiB, 1 * GiB),
        2 * GiB); // 18 - 5 - 14 = -1 free, short of the 1 GiB margin by 2

    // Same shape with room to spare: no deficit.
    expect_i64("combined budget met",
        common_fit_shared_pool_deficit({10 * GiB}, {true}, 18 * GiB, 5 * GiB, 1 * GiB),
        0);

    // nd == 2, mixed shared/discrete: only the shared device is folded.
    expect_i64("mixed devices fold only the shared one",
        common_fit_shared_pool_deficit({10 * GiB, 30 * GiB}, {true, false}, 18 * GiB, 5 * GiB, 1 * GiB),
        0);

    // --- common_fit_shared_pool_target ---

    // One shared device takes the whole pool budget: 18 - 5 - 1 = 12.
    expect_i64("single shared device takes the whole budget",
        common_fit_shared_pool_target(18 * GiB, 5 * GiB, 1 * GiB, 1),
        12 * GiB);

    // Two shared devices split it, so they cannot each claim all of it.
    // Without the split both would cap at 12 GiB and together overrun the pool.
    expect_i64("two shared devices split the budget",
        common_fit_shared_pool_target(18 * GiB, 5 * GiB, 1 * GiB, 2),
        6 * GiB);

    // A negative budget stays whole: splitting would understate the shortfall.
    expect_i64("negative budget is not split",
        common_fit_shared_pool_target(6 * GiB, 8 * GiB, 1 * GiB, 2),
        -3 * GiB);

    // --- common_fit_reduced_n_ctx ---

    // Reviewer-traced inflation shape: deficit-forced entry where the target
    // still exceeds the max-context sample. Pre-fix this interpolated
    // 32768 -> 47104; the result must never exceed the training context.
    {
        const uint32_t n_ctx = common_fit_reduced_n_ctx(
            /*sum_used_target        =*/ 17 * GiB,
            /*sum_projected_used     =*/ 14 * GiB,
            /*sum_projected_used_min =*/ 13 * GiB,
            /*hp_nct                 =*/ 131072,
            /*n_ctx_min              =*/ 4096,
            /*n_streams              =*/ 1);
        if (n_ctx > 131072) {
            fprintf(stderr, "FAIL inflation clamp: n_ctx %u exceeds training context\n", n_ctx);
            failures++;
        }
        expect_u32("target beyond max sample clamps to hp_nct", n_ctx, 131072);
    }

    // Context-independent rows (n_gpu_layers == 0 keeps KV host-side):
    // used_delta == 0 exactly. Pre-fix this divided by zero — SIGFPE on
    // x86-64, silent 0 on AArch64. Must report "no reduction possible".
    expect_u32("zero delta reports no reduction, not a fault",
        common_fit_reduced_n_ctx(12 * GiB, 14 * GiB, 14 * GiB, 131072, 4096, 1),
        0);

    // Ordinary interior reduction: target halfway between the samples lands
    // halfway between the context bounds (rounded down to a 256 multiple).
    expect_u32("interior interpolation",
        common_fit_reduced_n_ctx(13 * GiB, 14 * GiB, 12 * GiB, 65536, 4096, 1),
        // 4096 + (65536-4096) * 1/2 = 34816, already a 256 multiple
        34816);

    // Target below the min-context sample: no context can meet it.
    expect_u32("target below min sample",
        common_fit_reduced_n_ctx(11 * GiB, 14 * GiB, 12 * GiB, 65536, 4096, 1),
        0);

    // Result never drops below n_ctx_min.
    {
        const uint32_t n_ctx = common_fit_reduced_n_ctx(
            12 * GiB + 1, 14 * GiB, 12 * GiB, 65536, 4096, 1);
        if (n_ctx != 0 && n_ctx < 4096) {
            fprintf(stderr, "FAIL floor: n_ctx %u below n_ctx_min\n", n_ctx);
            failures++;
        }
    }

    if (failures > 0) {
        fprintf(stderr, "%d failure(s)\n", failures);
        return 1;
    }
    printf("OK\n");
    return 0;
}
