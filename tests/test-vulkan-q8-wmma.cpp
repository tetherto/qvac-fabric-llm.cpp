#include "ggml-cpp.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <vector>

// Two independent products force two dispatches of the same shape in a fresh process.
static constexpr size_t product_count = 2;
static constexpr size_t tensor_count = 1 + 2 * product_count;
static constexpr uint32_t input_seed = 0x51ab;
// --device exits with this status when there is no Vulkan0, so the CTest driver can skip.
static constexpr int no_device_status = 2;
// Mirrors of the dense Q8_0 WMMA tile bounds in ggml-vulkan.cpp.
static constexpr int dense_min_m = 128;
static constexpr int dense_max_m = 16384;
static constexpr int dense_min_k = 256;
static constexpr int dense_k_step = 64;
static constexpr int dense_min_n = 17;
static constexpr int dense_wide_n = 32;
static constexpr int dense_narrow_min_m = 2048;

static void fill_values(std::vector<float> & data, std::mt19937 & rng) {
    std::uniform_real_distribution<float> uniform(-1.0f, 1.0f);
    for (float & x : data) {
        x = uniform(rng);
    }
}

static void upload_weights(ggml_tensor * weights, std::mt19937 & rng) {
    const auto quantize = ggml_get_type_traits(weights->type)->from_float_ref;
    std::vector<float> row(weights->ne[0]);
    std::vector<uint8_t> packed(ggml_nbytes(weights));
    for (int64_t i = 0; i < weights->ne[1]; ++i) {
        fill_values(row, rng);
        quantize(row.data(), packed.data() + i * weights->nb[1], weights->ne[0]);
    }
    ggml_backend_tensor_set(weights, packed.data(), 0, packed.size());
}

static bool expects_dense_tile(int m, int k, int n) {
    return m >= dense_min_m && m <= dense_max_m && k >= dense_min_k && k % dense_k_step == 0 &&
           (n >= dense_wide_n || (n >= dense_min_n && m >= dense_narrow_min_m));
}

static bool save_outputs(const std::array<ggml_tensor *, product_count> & outputs, const char * path) {
    std::ofstream file(path, std::ios::binary);
    std::vector<uint32_t> bits(ggml_nelements(outputs.front()));
    constexpr uint32_t f32_exponent = 0x7f800000u;
    for (const auto * out : outputs) {
        const size_t bytes = ggml_nbytes(out);
        ggml_backend_tensor_get(out, bits.data(), 0, bytes);
        for (size_t i = 0; i < bits.size(); ++i) {
            if ((bits[i] & f32_exponent) == f32_exponent) {
                std::fprintf(stderr, "non-finite or unwritten F32 output at index %zu\n", i);
                return false;
            }
        }
        file.write(reinterpret_cast<const char *>(bits.data()), bytes);
    }
    file.close();
    if (!file) {
        std::fprintf(stderr, "could not write raw F32 outputs to %s\n", path);
    }
    return file.good();
}

static bool run_case(ggml_backend_t vk, int m, int k, int n, const char * path) {
    const auto reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(vk));
    const auto dense_count = reinterpret_cast<uint64_t (*)(ggml_backend_t)>(
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_vk_dense_q8_0_wmma_count"));
    if (!dense_count) {
        std::fprintf(stderr, "missing Vulkan dense Q8_0 WMMA counter\n");
        return false;
    }

    const size_t mem_size = tensor_count * ggml_tensor_overhead() + ggml_graph_overhead_custom(tensor_count, false);
    ggml_context_ptr ctx(ggml_init({mem_size, nullptr, true}));
    auto * graph = ggml_new_graph_custom(ctx.get(), tensor_count, false);
    auto * weights = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_Q8_0, k, m);
    std::array<ggml_tensor *, product_count> inputs, outputs;
    for (size_t i = 0; i < product_count; ++i) {
        inputs[i] = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, k, n);
        outputs[i] = ggml_mul_mat(ctx.get(), weights, inputs[i]);
        ggml_build_forward_expand(graph, outputs[i]);
    }
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), vk));
    if (!buffer) {
        std::fprintf(stderr, "could not allocate Vulkan tensors\n");
        return false;
    }

    std::mt19937 rng(input_seed);
    upload_weights(weights, rng);
    std::vector<float> values(ggml_nelements(inputs.front()));
    for (size_t i = 0; i < product_count; ++i) {
        fill_values(values, rng);
        ggml_backend_tensor_set(inputs[i], values.data(), 0, ggml_nbytes(inputs[i]));
        ggml_backend_tensor_memset(outputs[i], 0xff, 0, ggml_nbytes(outputs[i]));
    }
    const uint64_t before = dense_count(vk);
    if (ggml_backend_graph_compute(vk, graph) != GGML_STATUS_SUCCESS) {
        std::fprintf(stderr, "Vulkan graph compute failed\n");
        return false;
    }
    const bool expect_dense = expects_dense_tile(m, k, n);
    const uint64_t dense = dense_count(vk) - before;
    if (expect_dense ? dense < product_count : dense != 0) {
        std::fprintf(stderr, "unexpected base route: dense Q8_0 WMMA expected=%d count=%llu\n",
                     expect_dense, static_cast<unsigned long long>(dense));
        return false;
    }
    return save_outputs(outputs, path);
}

static int print_device() {
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("Vulkan0");
    if (!dev) {
        std::printf("no Vulkan0\n");
        return no_device_status;
    }
    std::printf("device: %s\n", ggml_backend_dev_description(dev));
    return 0;
}

int main(int argc, char ** argv) {
    if (argc == 2 && std::strcmp(argv[1], "--device") == 0) {
        return print_device();
    }
    if (argc != 5) {
        std::fprintf(stderr, "Usage: %s --device | M K N OUTPUT.f32\n", argv[0]);
        return 1;
    }
    const int m = std::atoi(argv[1]), k = std::atoi(argv[2]), n = std::atoi(argv[3]);
    if (m <= 0 || k <= 0 || k % ggml_blck_size(GGML_TYPE_Q8_0) != 0 || n <= 0) {
        std::fprintf(stderr, "invalid Q8_0 matmul dimensions: M=%d K=%d N=%d\n", m, k, n);
        return 1;
    }
    ggml_backend_load_all();
    ggml_backend_ptr vk(ggml_backend_init_by_name("Vulkan0", nullptr));
    if (!vk) {
        std::fprintf(stderr, "Vulkan0 required for Q8_0 WMMA parity; no CPU fallback\n");
        return 1;
    }
    return run_case(vk.get(), m, k, n, argv[4]) ? 0 : 1;
}
