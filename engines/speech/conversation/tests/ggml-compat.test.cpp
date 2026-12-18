#include "../compat/ggml-buffer-size.h"

#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>

// Stand-ins for opaque public handles let this test exercise registry dispatch
// without loading a backend or allocating any model/device memory.
struct ggml_backend_reg { bool has_query = true; };
struct ggml_backend_device { ggml_backend_reg_t registry = nullptr; };
struct ggml_backend_buffer_type { ggml_backend_dev_t device = nullptr; };

namespace {
constexpr size_t guard_bytes = 37;
constexpr size_t payload_bytes = 160;
int query_calls = 0;

size_t query(ggml_backend_buffer_type_t, size_t size) {
    ++query_calls;
    const auto maximum = std::numeric_limits<size_t>::max();
    return size > maximum - guard_bytes ? maximum : size + guard_bytes;
}

void require(bool condition, const char * message) {
    if (!condition) throw std::runtime_error(message);
}
} // namespace

ggml_backend_dev_t ggml_backend_buft_get_device(ggml_backend_buffer_type_t type) {
    return type->device;
}

ggml_backend_reg_t ggml_backend_dev_backend_reg(ggml_backend_dev_t device) {
    return device->registry;
}

void * ggml_backend_reg_get_proc_address(ggml_backend_reg_t registry, const char * name) {
    require(std::strcmp(name, "ggml_backend_buft_get_buffer_alloc_size") == 0, "Wrong optional procedure");
    return registry->has_query ? reinterpret_cast<void *>(query) : nullptr;
}

int main() {
    try {
        ggml_backend_reg registry;
        ggml_backend_device device{&registry};
        ggml_backend_buffer_type type{&device};
        require(ggml_backend_buft_get_buffer_alloc_size(&type, payload_bytes) == payload_bytes + guard_bytes,
                "Registry guard bytes were lost");
        const auto calls = query_calls;
        require(ggml_backend_buft_get_buffer_alloc_size(&type, 0) == 0 && query_calls == calls,
                "Zero-size query must bypass backend");
        const auto maximum = std::numeric_limits<size_t>::max();
        require(ggml_backend_buft_get_buffer_alloc_size(&type, maximum - 1) == maximum,
                "Overflow saturation was lost");
        registry.has_query = false;
        require(ggml_backend_buft_get_buffer_alloc_size(&type, payload_bytes) == payload_bytes,
                "Missing procedure must use payload size");
        device.registry = nullptr;
        require(ggml_backend_buft_get_buffer_alloc_size(&type, payload_bytes) == payload_bytes,
                "Missing registry must use payload size");
        type.device = nullptr;
        require(ggml_backend_buft_get_buffer_alloc_size(&type, payload_bytes) == payload_bytes,
                "Device-less buffers must use payload size");
        std::cout << "Conversation ggml compatibility tests passed\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
