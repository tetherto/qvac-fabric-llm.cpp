// Unit test: registration, buffer round trip, the min_m knob, claim refusals.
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

    if (ggml_backend_coreml_get_min_m() != 256) { // the default
        std::printf("FAIL default min_m\n"); return 1;
    }
    ggml_backend_coreml_set_min_m(512);
    if (ggml_backend_coreml_get_min_m() != 512) { std::printf("FAIL set min_m\n"); return 1; }

    ggml_backend_buffer_free(buf);

    // Two tensors in one buffer must not alias: set_tensor and get_tensor
    // address each tensor, not the start of the buffer.
    {
        struct ggml_init_params tp = { /*mem_size*/ 1 << 16, /*buffer*/ nullptr, /*no_alloc*/ true };
        struct ggml_context * tctx = ggml_init(tp);
        struct ggml_tensor * ta = ggml_new_tensor_1d(tctx, GGML_TYPE_F32, 64);
        struct ggml_tensor * tb = ggml_new_tensor_1d(tctx, GGML_TYPE_F32, 64);
        ggml_backend_buffer_t tbuf = ggml_backend_alloc_ctx_tensors_from_buft(tctx, buft);
        if (tbuf == nullptr) { std::printf("FAIL tensor alloc\n"); return 1; }
        float va[64], vb[64], ra[64], rb[64];
        for (int i = 0; i < 64; i++) { va[i] = (float) i; vb[i] = -1.0f - (float) i; }
        ggml_backend_tensor_set(ta, va, 0, sizeof(va));
        ggml_backend_tensor_set(tb, vb, 0, sizeof(vb));
        ggml_backend_tensor_get(ta, ra, 0, sizeof(ra));
        ggml_backend_tensor_get(tb, rb, 0, sizeof(rb));
        if (memcmp(va, ra, sizeof(va)) != 0 || memcmp(vb, rb, sizeof(vb)) != 0) {
            std::printf("FAIL tensors alias inside one buffer\n"); return 1;
        }
        ggml_backend_buffer_free(tbuf);
        ggml_free(tctx);
    }

    // Claim refusals. ggml_mul_mat(ctx, w, x): w is src[0] (the weights),
    // x is src[1] (the activations). Positive claims need a CoreML program
    // for the shape and are covered by test-coreml-matmul.
    {
        struct ggml_init_params ip = { /*mem_size*/ 1 << 20, /*buffer*/ nullptr, /*no_alloc*/ true };
        struct ggml_context * gctx = ggml_init(ip);
        if (gctx == nullptr) { std::printf("FAIL ggml ctx\n"); return 1; }
        ggml_backend_coreml_set_min_m(8);
        const int64_t K = 64, N = 128;
        struct ggml_tensor * w_q8 = ggml_new_tensor_2d(gctx, GGML_TYPE_Q8_0, K, N);
        struct ggml_tensor * w_f32 = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, N);
        struct ggml_tensor * x_small = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 4);   // M = 4 < min_m
        struct ggml_tensor * x_ok = ggml_new_tensor_2d(gctx, GGML_TYPE_F32, K, 32);
        struct ggml_tensor * x_q8 = ggml_new_tensor_2d(gctx, GGML_TYPE_Q8_0, K, 32);

        if (ggml_backend_dev_supports_op(dev, ggml_mul_mat(gctx, w_q8, x_small))) {
            std::printf("FAIL claimed M below min_m\n"); return 1;
        }
        if (ggml_backend_dev_supports_op(dev, ggml_mul_mat(gctx, w_f32, x_ok))) {
            std::printf("FAIL claimed non-Q8_0 weights\n"); return 1;
        }
        if (ggml_backend_dev_supports_op(dev, ggml_mul_mat(gctx, w_q8, x_q8))) {
            std::printf("FAIL claimed quantized activations\n"); return 1;
        }
        // Operands swapped: Q8_0 in src[1] is not a weight matrix.
        struct ggml_tensor * swapped = ggml_mul_mat(gctx, x_q8, w_q8);
        if (ggml_backend_dev_supports_op(dev, swapped)) {
            std::printf("FAIL claimed swapped operands\n"); return 1;
        }
        // Batched (3-D) weights are not claimed.
        struct ggml_tensor * w_3d = ggml_new_tensor_3d(gctx, GGML_TYPE_Q8_0, K, N, 2);
        struct ggml_tensor * x_3d = ggml_new_tensor_3d(gctx, GGML_TYPE_F32, K, 32, 2);
        if (ggml_backend_dev_supports_op(dev, ggml_mul_mat(gctx, w_3d, x_3d))) {
            std::printf("FAIL claimed batched matmul\n"); return 1;
        }
        ggml_free(gctx);
        ggml_backend_coreml_set_min_m(512);
    }

    std::printf("test-coreml-reg: OK\n");
    return 0;
}
