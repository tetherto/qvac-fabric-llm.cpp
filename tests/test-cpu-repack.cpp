// Compares mul_mat with the weights in the CPU repack buffer against the reference path on plain weights.
// test-backend-ops allocates CPU weights in the default buffer, so it never runs the repacked kernels.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

typedef void (*set_use_ref_t)(ggml_backend_t backend, bool use_ref);

struct test_params {
    ggml_type type;
    int64_t   k; // values per row
    int64_t   n; // weight rows
    int64_t   m; // activation rows
    int64_t   b; // batches
};

static std::vector<float> mul_mat(ggml_backend_t backend, ggml_backend_buffer_type_t buft, const test_params & p,
                                  const std::vector<uint8_t> & weights, const std::vector<float> & input) {
    ggml_init_params params = { ggml_tensor_overhead() * 8 + ggml_graph_overhead(), nullptr, true };
    ggml_context_ptr ctx_w(ggml_init(params));
    ggml_context_ptr ctx(ggml_init(params));

    ggml_tensor *           w     = ggml_new_tensor_2d(ctx_w.get(), p.type, p.k, p.n);
    ggml_backend_buffer_ptr buf_w(ggml_backend_alloc_ctx_tensors_from_buft(ctx_w.get(), buft));
    GGML_ASSERT(buf_w);
    ggml_backend_buffer_set_usage(buf_w.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);

    ggml_tensor * x   = ggml_new_tensor_3d(ctx.get(), GGML_TYPE_F32, p.k, p.m, p.b);
    ggml_tensor * out = ggml_mul_mat(ctx.get(), w, x);
    ggml_cgraph * gf  = ggml_new_graph(ctx.get());
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors(ctx.get(), backend));
    GGML_ASSERT(buf);

    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
    ggml_backend_tensor_set(x, input.data(), 0, ggml_nbytes(x));

    std::vector<float> result(ggml_nelements(out), NAN);
    ggml_backend_tensor_set(out, result.data(), 0, ggml_nbytes(out));
    GGML_ASSERT(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    ggml_backend_tensor_get(out, result.data(), 0, ggml_nbytes(out));
    return result;
}

int main() {
    ggml_backend_load_all();

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    GGML_ASSERT(backend);
    ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);

    auto set_n_threads = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
    auto set_use_ref   = (set_use_ref_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_use_ref");
    auto get_bufts     = (ggml_backend_dev_get_extra_bufts_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_get_extra_bufts");
    GGML_ASSERT(set_n_threads && set_use_ref && get_bufts);

    ggml_backend_buffer_type_t buft_default = ggml_backend_get_default_buffer_type(backend.get());
    ggml_backend_buffer_type_t buft_repack  = nullptr;
    for (ggml_backend_buffer_type_t * buft = get_bufts(dev); buft && *buft; ++buft) {
        if (strcmp(ggml_backend_buft_name(*buft), "CPU_REPACK") == 0) {
            buft_repack = *buft;
        }
    }
    if (!buft_repack) {
        printf("no CPU_REPACK buffer type, skipping\n");
        return 0;
    }

    std::mt19937                    rng(42);
    std::normal_distribution<float> dist(0.0f, 1.0f);

    int n_cases = 0;
    int n_fail  = 0;

    for (ggml_type type : { GGML_TYPE_Q4_0, GGML_TYPE_Q8_0, GGML_TYPE_Q2_K, GGML_TYPE_Q4_K }) {
        const int64_t blck = ggml_blck_size(type);
        for (int64_t k : { blck, 3 * blck, 8 * blck }) {
            for (int64_t n : { 7, 8, 16, 24, 40, 136 }) {     // multiples of 8 are repacked
                for (int64_t m : { 1, 2, 3, 4, 5, 8, 31 }) {  // 4 rows at a time, then single rows
                    for (int64_t b : { 1, 3 }) {
                        const test_params p = { type, k, n, m, b };

                        std::vector<float> wf(k * n);
                        std::vector<float> xf(k * m * b);
                        for (float & v : wf) { v = dist(rng); }
                        for (float & v : xf) { v = dist(rng); }
                        std::vector<uint8_t> wq(ggml_row_size(type, k) * n);
                        ggml_quantize_chunk(type, wf.data(), wq.data(), 0, n, k, nullptr);

                        set_n_threads(backend.get(), 1 + n_cases % 4);
                        set_use_ref(backend.get(), true);
                        const std::vector<float> expected = mul_mat(backend.get(), buft_default, p, wq, xf);
                        set_use_ref(backend.get(), false);
                        const std::vector<float> actual = mul_mat(backend.get(), buft_repack, p, wq, xf);

                        double err = 0.0;
                        double ref = 0.0;
                        for (size_t i = 0; i < expected.size(); ++i) {
                            err += std::pow((double) actual[i] - expected[i], 2);
                            ref += std::pow((double) expected[i], 2);
                        }
                        n_cases++;
                        if (!(err <= 1e-9 * ref)) { // also catches NaN
                            n_fail++;
                            printf("FAIL %s k=%d n=%d m=%d b=%d: nmse %g\n", ggml_type_name(type), (int) k, (int) n, (int) m, (int) b, err / ref);
                        }
                    }
                }
            }
        }
    }

    printf("%d of %d cases passed\n", n_cases - n_fail, n_cases);
    return n_fail == 0 ? 0 : 1;
}
