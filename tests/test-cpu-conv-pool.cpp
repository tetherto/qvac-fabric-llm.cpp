// test-backend-ops compares backends with the CPU, so it cannot see an error in the CPU kernels themselves

#include "ggml.h"
#include "ggml-cpp.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <functional>
#include <random>
#include <string>
#include <vector>

static std::mt19937 rng(42);

static int64_t pick(int64_t lo, int64_t hi) {
    return std::uniform_int_distribution<int64_t>(lo, hi)(rng);
}

static ggml_context_ptr new_context() {
    return ggml_context_ptr(ggml_init({ 64 * 1024 * 1024, nullptr, false }));
}

static float get(const ggml_tensor * t, int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
    const char * p = (const char *) t->data + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3];
    return t->type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(*(const ggml_fp16_t *) p) : *(const float *) p;
}

static ggml_tensor * new_random(ggml_context * ctx, ggml_type type, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3, bool padded = false) {
    const int64_t pad = padded ? 2 : 0;
    ggml_tensor * t   = ggml_new_tensor_4d(ctx, type, ne0 + pad, ne1 + pad, ne2, ne3);

    std::normal_distribution<float> dist(0.0f, 1.0f);
    for (int64_t i = 0; i < ggml_nelements(t); ++i) {
        const float v = dist(rng);
        if (type == GGML_TYPE_F16) {
            ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(v);
        } else {
            ((float *) t->data)[i] = v;
        }
    }
    return padded ? ggml_view_4d(ctx, t, ne0, ne1, ne2, ne3, t->nb[1], t->nb[2], t->nb[3], 0) : t;
}

static double max_error(ggml_context * ctx, ggml_tensor * out, int n_threads,
                        const std::function<double(int64_t, int64_t, int64_t, int64_t)> & expected) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    std::fill_n((float *) out->data, ggml_nelements(out), NAN);
    GGML_ASSERT(ggml_graph_compute_with_ctx(ctx, gf, n_threads) == GGML_STATUS_SUCCESS);

    double err = 0.0;
    double sum = 0.0;
    for (int64_t i3 = 0; i3 < out->ne[3]; ++i3) {
        for (int64_t i2 = 0; i2 < out->ne[2]; ++i2) {
            for (int64_t i1 = 0; i1 < out->ne[1]; ++i1) {
                for (int64_t i0 = 0; i0 < out->ne[0]; ++i0) {
                    const double want = expected(i0, i1, i2, i3);
                    const double diff = std::fabs(get(out, i0, i1, i2, i3) - want);
                    err = std::isnan(diff) ? INFINITY : std::max(err, diff);
                    sum += want * want;
                }
            }
        }
    }
    return err / std::sqrt(sum / ggml_nelements(out) + 1e-12);
}

static double test_conv_2d(std::string & desc) {
    const int       s0 = pick(1, 3), s1 = pick(1, 3), p0 = pick(0, 4), p1 = pick(0, 4), d0 = pick(1, 3), d1 = pick(1, 3);
    const int       n_threads = pick(1, 8);
    const int64_t   kw = pick(1, 5), kh = pick(1, 5), ic = pick(1, 40), oc = pick(1, 40), n = pick(1, 5);
    const int64_t   w = d0 * (kw - 1) + 1 + pick(0, pick(0, 9) == 0 ? 1200 : 40), h = d1 * (kh - 1) + 1 + pick(0, 12);
    const ggml_type type   = pick(0, 1) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const bool      padded = pick(0, 3) == 0;

    auto          ctx = new_context();
    ggml_tensor * knl = new_random(ctx.get(), type, kw, kh, ic, oc);
    ggml_tensor * src = new_random(ctx.get(), GGML_TYPE_F32, w, h, ic, n, padded);
    ggml_tensor * out = ggml_conv_2d_direct(ctx.get(), knl, src, s0, s1, p0, p1, d0, d1);

    desc = "conv_2d " + std::string(ggml_type_name(type)) + " src " + std::to_string(w) + "x" + std::to_string(h) + "x" + std::to_string(ic) + "x" + std::to_string(n) +
           " kernel " + std::to_string(kw) + "x" + std::to_string(kh) + "x" + std::to_string(oc) + " s " + std::to_string(s0) + "," + std::to_string(s1) +
           " p " + std::to_string(p0) + "," + std::to_string(p1) + " d " + std::to_string(d0) + "," + std::to_string(d1) +
           " padded " + std::to_string(padded) + " threads " + std::to_string(n_threads);

    return max_error(ctx.get(), out, n_threads, [&](int64_t x, int64_t y, int64_t c, int64_t b) {
        double sum = 0.0;
        for (int64_t i = 0; i < ic; ++i) {
            for (int64_t ky = 0; ky < kh; ++ky) {
                for (int64_t kx = 0; kx < kw; ++kx) {
                    const int64_t sx = x * s0 - p0 + kx * d0;
                    const int64_t sy = y * s1 - p1 + ky * d1;
                    if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
                        sum += (double) get(knl, kx, ky, i, c) * get(src, sx, sy, i, b);
                    }
                }
            }
        }
        return sum;
    });
}

static double test_pool_2d(std::string & desc) {
    const int          k0 = pick(1, 5), k1 = pick(1, 5), s0 = pick(1, 3), s1 = pick(1, 3), p0 = pick(0, k0 / 2), p1 = pick(0, k1 / 2);
    const int          n_threads = pick(1, 8);
    const int64_t      w = k0 + pick(0, 40), h = k1 + pick(0, 20), c = pick(1, 9), n = pick(1, 3);
    const ggml_type    type   = pick(0, 1) ? GGML_TYPE_F16 : GGML_TYPE_F32;
    const ggml_op_pool op     = pick(0, 1) ? GGML_OP_POOL_MAX : GGML_OP_POOL_AVG;
    const bool         padded = pick(0, 2) == 0;

    auto          ctx = new_context();
    ggml_tensor * src = new_random(ctx.get(), type, w, h, c, n, padded);
    ggml_tensor * out = ggml_pool_2d(ctx.get(), src, op, k0, k1, s0, s1, p0, p1);

    desc = "pool_2d " + std::string(op == GGML_OP_POOL_MAX ? "max " : "avg ") + ggml_type_name(type) + " src " + std::to_string(w) + "x" + std::to_string(h) + "x" +
           std::to_string(c) + "x" + std::to_string(n) + " k " + std::to_string(k0) + "," + std::to_string(k1) + " s " + std::to_string(s0) + "," + std::to_string(s1) +
           " p " + std::to_string(p0) + "," + std::to_string(p1) + " padded " + std::to_string(padded) + " threads " + std::to_string(n_threads);

    return max_error(ctx.get(), out, n_threads, [&](int64_t x, int64_t y, int64_t i2, int64_t i3) {
        double res = op == GGML_OP_POOL_MAX ? -FLT_MAX : 0.0;
        for (int64_t sy = y * s1 - p1; sy < y * s1 - p1 + k1; ++sy) {
            for (int64_t sx = x * s0 - p0; sx < x * s0 - p0 + k0; ++sx) {
                if (sx >= 0 && sx < w && sy >= 0 && sy < h) {
                    const double v = get(src, sx, sy, i2, i3);
                    res = op == GGML_OP_POOL_MAX ? std::max(res, v) : res + v;
                }
            }
        }
        return op == GGML_OP_POOL_MAX ? res : res / (k0 * k1);
    });
}

static double test_broadcast(std::string & desc) {
    const int       n_threads = pick(1, 8);
    const int       op        = pick(0, 3);
    const int64_t   w = pick(1, 70), h = pick(1, 9), c = pick(1, 9), n = pick(1, 3);

    auto          ctx = new_context();
    ggml_tensor * a   = new_random(ctx.get(), GGML_TYPE_F32, w, h, c, n);
    ggml_tensor * b   = new_random(ctx.get(), GGML_TYPE_F32, 1, 1, c, 1);
    ggml_tensor * out = op == 0 ? ggml_add(ctx.get(), a, b) : op == 1 ? ggml_sub(ctx.get(), a, b) : op == 2 ? ggml_mul(ctx.get(), a, b) : ggml_div(ctx.get(), a, b);

    desc = std::string(ggml_op_name(out->op)) + " " + std::to_string(w) + "x" + std::to_string(h) + "x" + std::to_string(c) + "x" + std::to_string(n) +
           " threads " + std::to_string(n_threads);

    return max_error(ctx.get(), out, n_threads, [&](int64_t i0, int64_t i1, int64_t i2, int64_t i3) {
        const double x = get(a, i0, i1, i2, i3);
        const double y = get(b, 0, 0, i2, 0);
        return op == 0 ? x + y : op == 1 ? x - y : op == 2 ? x * y : x / y;
    });
}

int main() {
    ggml_cpu_init();

    const struct {
        double (*run)(std::string & desc);
        int    n_cases;
    } tests[] = {
        { test_conv_2d,   400 },
        { test_pool_2d,   400 },
        { test_broadcast, 200 },
    };

    int n_fail = 0;
    for (const auto & test : tests) {
        double worst = 0.0;
        std::string desc;
        for (int i = 0; i < test.n_cases; ++i) {
            const double err = test.run(desc);
            worst = std::max(worst, err);
            if (err > 1e-4) {
                n_fail++;
                printf("FAIL %s: error %g\n", desc.c_str(), err);
            }
        }
        printf("%s: %d cases, worst error %g\n", desc.substr(0, desc.find(' ')).c_str(), test.n_cases, worst);
    }
    return n_fail == 0 ? 0 : 1;
}
