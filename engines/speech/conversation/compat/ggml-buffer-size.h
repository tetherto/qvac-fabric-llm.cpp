#pragma once

#include "ggml-backend.h"

#include <cstdlib>

// Selected fabric revisions expose this query only as an optional registry
// procedure. Match the native wrapper without depending on private ggml structs.
inline size_t qvac_conversation_buffer_alloc_size(ggml_backend_buffer_type_t type, size_t size) {
    if (!type) std::abort();
    if (size == 0) return 0;
    const auto device = ggml_backend_buft_get_device(type);
    if (!device) return size;
    const auto registry = ggml_backend_dev_backend_reg(device);
    if (!registry) return size;
    using SizeQuery = size_t (*)(ggml_backend_buffer_type_t, size_t);
    const auto query = reinterpret_cast<SizeQuery>(
        ggml_backend_reg_get_proc_address(registry, "ggml_backend_buft_get_buffer_alloc_size"));
    if (!query) return size;
    const auto result = query(type, size);
    if (result < size) std::abort();
    return result;
}

// Only targets selected by ggml-compat.cmake receive this forced include.
#define ggml_backend_buft_get_buffer_alloc_size qvac_conversation_buffer_alloc_size
