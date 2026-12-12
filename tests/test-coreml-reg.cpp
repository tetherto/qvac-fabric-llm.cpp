// M0 unit test: registration, buffer round-trip, the split-policy knob.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-coreml.h"

#include <cstring>
#include <cstdio>

int main() {
    ggml_backend_reg_t reg = ggml_backend_coreml_reg();
    if (reg == nullptr) { std::printf("FAIL reg null\n"); return 1; }
    if (std::strcmp(ggml_backend_reg_name(reg), "CoreML") != 0) {
        std::printf("FAIL reg name\n"); return 1;
    }
    if (ggml_backend_reg_dev_count(reg) != 1) { std::printf("FAIL dev count\n"); return 1; }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    if (dev == nullptr) { std::printf("FAIL dev null\n"); return 1; }

    ggml_backend_buffer_type_t buft = ggml_backend_dev_buffer_type(dev);
    const size_t size = 1024 * 1024;
    ggml_backend_buffer_t buf = ggml_backend_buft_alloc_buffer(buft, size);
    if (buf == nullptr) { std::printf("FAIL alloc\n"); return 1; }
    uint8_t * base = (uint8_t *)ggml_backend_buffer_get_base(buf);
    memset(base, 0, size);
    for (size_t i = 0; i < size; i += 4096) {
        if (base[i] != 0) { std::printf("FAIL clear at %zu\n", i); return 1; }
    }
    base[0] = 0xAB; base[size - 1] = 0xCD;
    if (base[0] != 0xAB || base[size - 1] != 0xCD) { std::printf("FAIL rw\n"); return 1; }

    if (ggml_backend_coreml_get_min_m() != 256) { // the M0 default
        std::printf("FAIL default min_m\n"); return 1;
    }
    ggml_backend_coreml_set_min_m(512);
    if (ggml_backend_coreml_get_min_m() != 512) { std::printf("FAIL set min_m\n"); return 1; }

    ggml_backend_buffer_free(buf);
    std::printf("test-coreml-reg: OK\n");
    return 0;
}
