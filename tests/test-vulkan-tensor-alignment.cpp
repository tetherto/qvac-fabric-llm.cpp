#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

namespace {

constexpr size_t TENSOR_ALIGNMENT = 256;
constexpr int    SKIP_RETURN_CODE = 77;
constexpr int    CHAIN_LENGTH     = 6;

void check(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

size_t offset_in_buffer(const ggml_tensor * t) {
    const auto base = (uintptr_t) ggml_backend_buffer_get_base(t->buffer);
    return (size_t) ((uintptr_t) t->data - base);
}

void check_tensor_aligned(const ggml_tensor * t) {
    if (t->view_src != nullptr || t->data == nullptr) {
        return;
    }
    if (offset_in_buffer(t) % TENSOR_ALIGNMENT != 0) {
        std::fprintf(stderr, "tensor %s at offset %zu\n", t->name, offset_in_buffer(t));
        throw std::runtime_error("Vulkan tensor not aligned");
    }
}

// Odd-sized F32 tensors would pack at the device's minimum offset alignment without the Vulkan minimum.
ggml_tensor * odd_chain(ggml_context * ctx, ggml_tensor * x) {
    for (int i = 0; i < CHAIN_LENGTH; ++i) {
        x = ggml_scale(ctx, ggml_add(ctx, x, x), 0.5f);
        x = ggml_pad(ctx, x, 1, 0, 0, 0);
    }
    return x;
}

void check_compute_plan(ggml_backend_buffer_type_t buft) {
    ggml_init_params params = { ggml_tensor_overhead() * 256 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(params);
    check(ctx != nullptr, "context allocation failed");
    ggml_tensor * x = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 3);
    ggml_set_input(x);
    ggml_tensor * out = odd_chain(ctx, x);
    ggml_set_output(out);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);

    ggml_gallocr_t galloc = ggml_gallocr_new(buft);
    check(ggml_gallocr_alloc_graph(galloc, gf), "graph allocation failed");
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        check_tensor_aligned(ggml_graph_node(gf, i));
    }
    check_tensor_aligned(x);
    ggml_gallocr_free(galloc);
    ggml_free(ctx);
}

void check_static_tensors(ggml_backend_buffer_type_t buft) {
    ggml_init_params params = { ggml_tensor_overhead() * 8, nullptr, true };
    ggml_context * ctx = ggml_init(params);
    check(ctx != nullptr, "context allocation failed");
    std::vector<ggml_tensor *> tensors;
    for (int64_t n : { 1, 3, 5, 7 }) {
        tensors.push_back(ggml_new_tensor_1d(ctx, GGML_TYPE_F32, n));
    }
    ggml_backend_buffer_t buffer = ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft);
    check(buffer != nullptr, "static allocation failed");
    for (const ggml_tensor * t : tensors) {
        check_tensor_aligned(t);
    }
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
}

// Tests ask for the descriptor binding alignment to tell which offset views a kernel can bind directly.
void check_binding_alignment(ggml_backend_dev_t dev, size_t tensor_alignment) {
    using binding_fn = size_t (*)(ggml_backend_t);
    auto binding = (binding_fn) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(dev),
                                                                   "ggml_backend_vk_binding_alignment");
    check(binding != nullptr, "missing ggml_backend_vk_binding_alignment");
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    check(backend != nullptr, "backend init failed");
    const size_t alignment = binding(backend);
    ggml_backend_free(backend);
    check(alignment > 0 && tensor_alignment % alignment == 0, "binding alignment does not divide the tensor alignment");
}

void check_device(ggml_backend_dev_t dev) {
    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    check(ggml_backend_buft_get_alignment(buft) % TENSOR_ALIGNMENT == 0, "Vulkan buffer alignment below the tensor minimum");
    check_binding_alignment(dev, ggml_backend_buft_get_alignment(buft));
    check_compute_plan(buft);
    check_static_tensors(buft);
}

size_t check_devices(ggml_backend_reg_t reg) {
    const size_t n = ggml_backend_reg_dev_count(reg);
    for (size_t i = 0; i < n; ++i) {
        check_device(ggml_backend_reg_dev_get(reg, i));
    }
    return n;
}

}

int main() try {
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        std::puts("Vulkan runtime unavailable");
        return SKIP_RETURN_CODE;
    }
    const size_t n = check_devices(reg);
    std::printf("test-vulkan-tensor-alignment: %zu device(s) passed\n", n);
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
