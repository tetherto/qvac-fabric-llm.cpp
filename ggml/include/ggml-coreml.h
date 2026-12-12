#pragma once

// ggml-coreml: a general ggml CoreML backend. CoreML is strictly the ANE
// front door for GGML_OP_MUL_MAT (int8 weight-only / Q8_0 / Q4-dequantized
// weights with fp16 or fp32 activations); the host runtimes own everything
// else — KV cache, attention, norms, sampling, scheduling and fallback.

#include "ggml.h"
#include "ggml-backend.h"

#ifdef __cplusplus
extern "C" {
#endif

// The proc-address names the backend publishes for runtime knobs.
#define GGML_COREML_PROC_MIN_M "ggml_backend_coreml_min_m"
#define GGML_COREML_PROC_SET_MIN_M "ggml_backend_coreml_set_min_m"

// A string suffix describing the MIL cache generation (set at build time).
#ifndef GGML_COREML_MIL_CACHE_VERSION
#define GGML_COREML_MIL_CACHE_VERSION "0"
#endif

// Registry entry — name "CoreML", one device.
GGML_API ggml_backend_reg_t ggml_backend_coreml_reg(void);

// Per-device buffer type (the IOSurface-backed type lands with M1; M0
// mirrors host memory behind the same interface).
GGML_API ggml_backend_buffer_type_t ggml_backend_coreml_buffer_type(void);

// Backend instance.
GGML_API ggml_backend_t ggml_backend_coreml_init(const char * params);

// The smallest row count the ANE matmul path accepts (M1's crossover seam).
GGML_API int64_t ggml_backend_coreml_get_min_m(void);
GGML_API void ggml_backend_coreml_set_min_m(int64_t min_m);

#ifdef __cplusplus
}
#endif
