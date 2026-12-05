#include "ggml-cpp.h"
#include "ggml-vulkan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>

using binding_count_rule = uint32_t (*)(bool, bool, uint32_t, uint32_t, uint32_t);
using layout_inputs = void (*)(ggml_backend_t, bool *, bool *, uint32_t *, uint32_t *, uint32_t *);
using binding_count = uint32_t (*)(ggml_backend_t);

static bool check_rule_cases(binding_count_rule rule) {
    static constexpr struct {
        const char * name;
        bool fold_switch;
        bool layout_matched;
        uint32_t per_stage_storage;
        uint32_t set_storage;
        uint32_t per_stage_resources;
        uint32_t expected;
    } cases[] = {
        { "all limits at 13",              true,  true,  13, 13, 13, 13 },
        { "per-stage storage at 12",       true,  true,  12, 13, 13, 12 },
        { "set storage at 12",             true,  true,  13, 12, 13, 12 },
        { "per-stage resources at 12",     true,  true,  13, 13, 12, 12 },
        { "switch off",                    false, true,  13, 13, 13, 12 },
        { "probe unmatched gives 12",      true,  false, 13, 13, 13, 12 },
        { "large limits, probe unmatched", true,  false, 1048576, 1048576, 1048576, 12 },
        { "large limits, probe matched",   true,  true,  1048576, 1048576, 1048576, 13 },
    };
    bool ok = true;
    for (const auto & c : cases) {
        const uint32_t actual = rule(c.fold_switch, c.layout_matched, c.per_stage_storage, c.set_storage, c.per_stage_resources);
        if (actual != c.expected) {
            std::fprintf(stderr, "%s: expected %u bindings, got %u\n", c.name, c.expected, actual);
            ok = false;
        }
    }
    return ok;
}

struct layout_procs {
    binding_count_rule rule;
    layout_inputs inputs;
    binding_count count;
};

using build_op = ggml_tensor * (*)(ggml_context *);

static ggml_tensor * make_mul_mat(ggml_context * ctx) {
    constexpr int k = 256, m = 64, n = 8;
    auto * weight = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, k, m);
    auto * input  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, k, n);
    return ggml_mul_mat(ctx, weight, input);
}

static ggml_tensor * make_flash_attn(ggml_context * ctx) {
    constexpr int head_size = 128, kv = 256, queries = 4;
    auto * q    = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, head_size, queries);
    auto * k    = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, head_size, kv);
    auto * v    = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, head_size, kv);
    auto * mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, kv, queries);
    auto * out  = ggml_flash_attn_ext(ctx, q, k, v, mask, 1.0f / std::sqrt(float(head_size)), 0.0f, 0.0f);
    ggml_prec_set_acc(out, GGML_PREC_F32);
    return out;
}

template <typename Sample>
static void upload_samples(ggml_tensor * tensor, Sample sample) {
    std::vector<decltype(sample())> values(ggml_nelements(tensor));
    std::generate(values.begin(), values.end(), sample);
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

static void fill_inputs(const ggml_tensor * out) {
    constexpr uint32_t input_seed = 0x51ab;
    std::mt19937 rng(input_seed);
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    auto sample = [&] { return uniform(rng); };
    for (auto * input : out->src) {
        if (input == nullptr) {
            continue;
        }
        if (input->type == GGML_TYPE_F32) {
            upload_samples(input, sample);
        } else {
            upload_samples(input, [&] { return ggml_fp32_to_fp16(sample()); });
        }
    }
}

static bool run_op(ggml_backend_t backend, build_op build, std::vector<float> & result) {
    constexpr size_t capacity = 5; // Four attention inputs and one output.
    const size_t mem_size = capacity * ggml_tensor_overhead() + ggml_graph_overhead_custom(capacity, false);
    ggml_context_ptr ctx(ggml_init({mem_size, nullptr, true}));
    if (!ctx) {
        std::fprintf(stderr, "%s: context allocation failed\n", ggml_backend_name(backend));
        return false;
    }
    auto * graph = ggml_new_graph_custom(ctx.get(), capacity, false);
    auto * out = build(ctx.get());
    if (!ggml_backend_dev_supports_op(ggml_backend_get_device(backend), out)) {
        std::fprintf(stderr, "%s: unsupported %s\n", ggml_backend_name(backend), ggml_op_desc(out));
        return false;
    }
    ggml_set_output(out);
    ggml_build_forward_expand(graph, out);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        std::fprintf(stderr, "%s: %s tensor allocation failed\n", ggml_backend_name(backend), ggml_op_desc(out));
        return false;
    }
    fill_inputs(out);
    // Any unwritten F32 element remains NaN.
    constexpr uint8_t nan_byte = 0xff;
    ggml_backend_tensor_memset(out, nan_byte, 0, ggml_nbytes(out));
    const ggml_status status = ggml_backend_graph_compute(backend, graph);
    if (status != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "%s: %s compute failed: %s\n",
                     ggml_backend_name(backend), ggml_op_desc(out), ggml_status_to_string(status));
        return false;
    }
    result.resize(ggml_nelements(out));
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    return true;
}

static double nmse(const std::vector<float> & device, const std::vector<float> & cpu) {
    double squared_error = 0.0, device_energy = 0.0;
    for (size_t i = 0; i < device.size(); ++i) {
        if (!std::isfinite(device[i]) || !std::isfinite(cpu[i])) {
            return std::numeric_limits<double>::infinity();
        }
        const double value = device[i];
        const double diff = value - cpu[i];
        squared_error += diff * diff;
        device_energy += value * value;
    }
    // test-backend-ops normalizes by the first backend (Vulkan), not the CPU.
    return device_energy > 0.0 ? squared_error / device_energy : std::numeric_limits<double>::infinity();
}

static double dispatch_nmse(ggml_backend_t vk, ggml_backend_t cpu, build_op build) {
    std::vector<float> actual, reference;
    if (!run_op(vk, build, actual) || !run_op(cpu, build, reference)) {
        return std::numeric_limits<double>::infinity();
    }
    return nmse(actual, reference);
}

static bool check_device(ggml_backend_dev_t device, const layout_procs & procs, ggml_backend_t cpu) {
    const char * description = ggml_backend_dev_description(device);
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    if (!backend) {
        std::fprintf(stderr, "failed to initialize Vulkan device: %s\n", description);
        return false;
    }
    bool fold_switch, layout_matched;
    uint32_t per_stage_storage, set_storage, per_stage_resources;
    procs.inputs(backend.get(), &fold_switch, &layout_matched, &per_stage_storage, &set_storage, &per_stage_resources);
    const uint32_t actual = procs.count(backend.get());
    std::printf("VK_DESCRIPTOR_LAYOUT device=%s fold_switch=%d layout_matched=%d per_stage_storage=%u "
                "set_storage=%u per_stage_resources=%u binding_count=%u\n",
                description, fold_switch, layout_matched, per_stage_storage, set_storage, per_stage_resources, actual);
    const uint32_t expected = procs.rule(fold_switch, layout_matched, per_stage_storage, set_storage, per_stage_resources);
    if (actual != expected) {
        std::fprintf(stderr, "%s: expected %u bindings, got %u\n", description, expected, actual);
        return false;
    }
    constexpr double max_nmse = 5e-4; // test_mul_mat and test_flash_attn_ext in test-backend-ops.
    const double mul_mat = dispatch_nmse(backend.get(), cpu, make_mul_mat);
    const double fa      = dispatch_nmse(backend.get(), cpu, make_flash_attn);
    std::printf("VK_DESCRIPTOR_LAYOUT_DISPATCH device=%s binding_count=%u mul_mat_nmse=%.9g fa_nmse=%.9g\n",
                description, actual, mul_mat, fa);
    return mul_mat <= max_nmse && fa <= max_nmse;
}

static bool check_devices(ggml_backend_reg_t reg, size_t device_count, const layout_procs & procs, ggml_backend_t cpu) {
    bool ok = true;
    for (size_t i = 0; i < device_count; ++i) {
        if (!check_device(ggml_backend_reg_dev_get(reg, i), procs, cpu)) {
            ok = false;
        }
    }
    return ok;
}

int main() {
    constexpr int skip_code = 77;
    ggml_backend_load_all();
    const auto reg = ggml_backend_reg_by_name(GGML_VK_NAME);
    if (!reg) {
        std::fprintf(stderr, "VK_CASES_SKIPPED: no Vulkan backend\n");
        return skip_code;
    }
    const layout_procs procs = {
        reinterpret_cast<binding_count_rule>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_fa_gate_binding_count_rule")),
        reinterpret_cast<layout_inputs>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_fa_gate_layout_inputs")),
        reinterpret_cast<binding_count>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_descriptor_binding_count")),
    };
    if (!procs.rule || !procs.inputs || !procs.count) {
        std::fprintf(stderr, "Vulkan descriptor layout proc missing\n");
        return 1;
    }
    const bool rule_ok = check_rule_cases(procs.rule);
    const size_t device_count = ggml_backend_reg_dev_count(reg);
    if (!rule_ok) {
        return 1;
    }
    if (device_count == 0) {
        std::fprintf(stderr, "VK_CASES_SKIPPED: no Vulkan device (rule cases passed)\n");
        return skip_code;
    }
    ggml_backend_ptr cpu(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    if (!cpu) {
        std::fprintf(stderr, "failed to initialize CPU backend\n");
        return 1;
    }
    return check_devices(reg, device_count, procs, cpu.get()) ? 0 : 1;
}
