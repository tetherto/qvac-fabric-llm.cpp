#pragma once

// Internal seam between the backend (ggml-coreml.cpp) and the CoreML runtime
// (ggml-coreml-runtime.mm). Not a public API.

#include <cstdint>

namespace ggml_coreml_rt {

// Rows handled per CoreML call. Larger M is processed in chunks of this size.
long long max_m_per_call(void);

// True when a compiled program, or the template needed to compile one, exists
// for this (K, N) at a template size that covers min(m, max_m_per_call()).
// supports_op uses it so the backend never claims a shape it cannot run.
bool have_program(long long K, long long N, long long m);

// y[m * N + n] = sum_k x[m * K + k] * w[k * N + n]
//   x: M x K row-major fp16, w: K x N row-major fp16, y: M x N row-major fp32.
// Runs on CoreML with the compute units unrestricted (the ANE is preferred
// by CoreML, not forced). Returns false on any load, feed or predict failure;
// y is unspecified then.
bool matmul_f16(const uint16_t * x, const uint16_t * w, float * y,
                long long M, long long K, long long N);


} // namespace ggml_coreml_rt
