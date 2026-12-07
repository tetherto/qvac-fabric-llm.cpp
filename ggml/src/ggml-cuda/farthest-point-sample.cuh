#pragma once

#include "common-context.cuh"

void ggml_cuda_farthest_point_sample(ggml_backend_cuda_context & ctx, ggml_tensor * dst);
