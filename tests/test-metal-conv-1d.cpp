#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml.h"

#include <cmath>
#include <cstdio>
#include <vector>

using enable_conv_1d_mm_fn = bool (*)(ggml_backend_t, ggml_tensor *);

static bool check_output(const ggml_tensor * tensor, const std::vector<float> & input,
                         const std::vector<ggml_fp16_t> & weights, int dilation, bool tiled) {
    constexpr float tolerance = 5e-5f;
    const int width = tensor->ne[0];
    const int input_width = tensor->src[1]->ne[0];
    const int channels_in = tensor->src[1]->ne[2];
    const int channels_out = tensor->ne[2];
    const int kernel = tensor->src[0]->ne[0];
    std::vector<float> values(width*channels_out);
    ggml_backend_tensor_get(tensor, values.data(), 0, values.size()*sizeof(float));
    for (int oc = 0; oc < channels_out; ++oc) {
        for (int x = 0; x < width; ++x) {
            float expected = 0.0f;
            for (int ic = 0; ic < channels_in; ++ic) {
                for (int k = 0; k < kernel; ++k) {
                    float sample = input[ic*input_width + x + k*dilation];
                    if (tiled) {
                        sample = ggml_fp16_to_fp32(ggml_fp32_to_fp16(sample));
                    }
                    expected += sample*ggml_fp16_to_fp32(weights[(oc*channels_in + ic)*kernel + k]);
                }
            }
            if (!(std::abs(values[oc*width + x] - expected) < tolerance)) {
                std::fprintf(stderr, "Metal Conv1D mismatch (tiled=%d, channel=%d, x=%d)\n", tiled, oc, x);
                return false;
            }
        }
    }
    return true;
}

static int test_convolution(ggml_backend_t backend, enable_conv_1d_mm_fn enable, int width, int channels_out) {
    constexpr int channels_in = 31;
    constexpr int kernel = 7;
    constexpr int dilation = 3;
    constexpr size_t tensor_budget = 5;
    ggml_context_ptr ctx(ggml_init({tensor_budget*ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true}));
    auto * input = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F32, width, 1, channels_in, 1);
    auto * filter = ggml_new_tensor_4d(ctx.get(), GGML_TYPE_F16, kernel, 1, channels_in, channels_out);
    auto * scalar = ggml_conv_2d_direct(ctx.get(), filter, input, 1, 1, 0, 0, dilation, 1);
    auto * tiled = ggml_conv_2d_direct(ctx.get(), filter, input, 1, 1, 0, 0, dilation, 1);
    auto * padded_height = ggml_conv_2d_direct(ctx.get(), filter, input, 1, 3, 0, 1, dilation, 1);
    if (!enable(backend, tiled)) {
        return 77;
    }
    if (enable(backend, padded_height)) {
        std::fprintf(stderr, "Tiled Metal Conv1D accepted nontrivial height parameters\n");
        return 1;
    }

    auto * graph = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(graph, scalar);
    ggml_build_forward_expand(graph, tiled);
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    if (!buffer) {
        return 1;
    }

    std::vector<float> samples(ggml_nelements(input));
    std::vector<ggml_fp16_t> weights(ggml_nelements(filter));
    for (size_t i = 0; i < samples.size(); ++i) {
        samples[i] = std::sin(0.1f*i);
    }
    for (size_t i = 0; i < weights.size(); ++i) {
        weights[i] = ggml_fp32_to_fp16(0.1f*std::cos(0.3f*i));
    }
    ggml_backend_tensor_set(input, samples.data(), 0, ggml_nbytes(input));
    ggml_backend_tensor_set(filter, weights.data(), 0, ggml_nbytes(filter));
    return ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS &&
        check_output(tiled, samples, weights, dilation, true) &&
        check_output(scalar, samples, weights, dilation, false) ? 0 : 1;
}

int main() {
    ggml_backend_load_all();
    auto * device = ggml_backend_dev_by_name("MTL0");
    if (!device) {
        return 77;
    }
    ggml_backend_ptr backend(ggml_backend_dev_init(device, nullptr));
    auto * reg = ggml_backend_dev_backend_reg(device);
    auto enable = reinterpret_cast<enable_conv_1d_mm_fn>(ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_enable_conv_1d_mm"));
    if (!backend || !enable) {
        return 1;
    }
    const int result = test_convolution(backend.get(), enable, 83, 32);
    return result == 0 ? test_convolution(backend.get(), enable, 73, 65) : result;
}
