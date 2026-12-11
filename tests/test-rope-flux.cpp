#include "ggml.h"
#include "ggml-cpu.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>

namespace {

constexpr int64_t kDHead       = 8;
constexpr int64_t kNHead       = 3;
constexpr int64_t kLength      = 5;
constexpr int64_t kBatch       = 2;
constexpr int64_t kEmptyBatch  = 0;
constexpr int     kThreads     = 2;
constexpr float   kAngleStep   = 0.1f;
constexpr double  kTolerance   = 1e-4;
constexpr size_t  kContextSize = 4 * 1024 * 1024;

float input_value(int64_t d, int64_t h, int64_t l, int64_t n) {
    return (float) (((n*kLength + l)*kNHead + h)*kDHead + d);
}

float angle(int64_t l, int64_t pair) {
    return kAngleStep * (float) ((l + 1)*(pair + 1));
}

float rotation_entry(int64_t in, int64_t out, float theta) {
    if (in == out) {
        return cosf(theta);
    }
    return in == 0 ? sinf(theta) : -sinf(theta);
}

void fill_input(ggml_tensor * x) {
    int64_t d, h, l, n;
    for (int64_t i = 0; i < ggml_nelements(x); ++i) {
        ggml_unravel_index(x, i, &d, &h, &l, &n);
        ggml_set_f32_nd(x, d, h, l, n, input_value(d, h, l, n));
    }
}

void fill_pe(ggml_tensor * pe) {
    int64_t in, out, pair, l;
    for (int64_t i = 0; i < ggml_nelements(pe); ++i) {
        ggml_unravel_index(pe, i, &in, &out, &pair, &l);
        ggml_set_f32_nd(pe, in, out, pair, l, rotation_entry(in, out, angle(l, pair)));
    }
}

float expected_value(int64_t d, int64_t l, int64_t bh, bool with_pe, bool split_half = false) {
    const int64_t h = bh % kNHead;
    const int64_t n = bh / kNHead;
    if (!with_pe) {
        return input_value(d, h, l, n);
    }
    const int64_t half  = kDHead / 2;
    const int64_t pair  = split_half ? d % half : d / 2;
    const float   theta = angle(l, pair);
    const float   x0    = input_value(split_half ? pair : 2*pair, h, l, n);
    const float   x1    = input_value(split_half ? pair + half : 2*pair + 1, h, l, n);
    return (split_half ? d < half : d % 2 == 0) ? cosf(theta)*x0 - sinf(theta)*x1 : sinf(theta)*x0 + cosf(theta)*x1;
}

double max_error(const ggml_tensor * out, bool with_pe, bool split_half = false) {
    double err = 0.0;
    int64_t d, l, bh, unused;
    for (int64_t i = 0; i < ggml_nelements(out); ++i) {
        ggml_unravel_index(out, i, &d, &l, &bh, &unused);
        const double element_error = fabs(ggml_get_f32_nd(out, d, l, bh, 0) - expected_value(d, l, bh, with_pe, split_half));
        if (!std::isfinite(element_error)) {
            return std::numeric_limits<double>::infinity();
        }
        err = fmax(err, element_error);
    }
    return err;
}

bool rejects_nonfinite(ggml_tensor * out, bool with_pe, bool split_half) {
    for (int64_t i = 0; i < ggml_nelements(out); ++i) {
        const float saved = ggml_get_f32_1d(out, i);
        ggml_set_f32_1d(out, i, std::numeric_limits<float>::quiet_NaN());
        const bool rejected = !std::isfinite(max_error(out, with_pe, split_half));
        ggml_set_f32_1d(out, i, saved);
        if (!rejected) {
            return false;
        }
    }
    return true;
}

ggml_tensor * new_input(ggml_context * ctx, int64_t batch, bool permuted) {
    if (!permuted) {
        return ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDHead, kNHead, kLength, batch);
    }
    ggml_tensor * storage = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDHead, kLength, kNHead, batch);
    return ggml_permute(ctx, storage, 0, 2, 1, 3);
}

ggml_tensor * new_pe(ggml_context * ctx, bool with_pe, bool permuted = false) {
    if (!with_pe) {
        return nullptr;
    }
    ggml_tensor * pe = permuted ?
        ggml_permute(ctx, ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kDHead/2, kLength, 2, 2), 2, 3, 0, 1) :
        ggml_new_tensor_4d(ctx, GGML_TYPE_F32, 2, 2, kDHead/2, kLength);
    fill_pe(pe);
    return pe;
}

void compute(ggml_context * ctx, ggml_tensor * out) {
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_graph_compute_with_ctx(ctx, gf, kThreads);
}

bool shape_matches(const ggml_tensor * out, int64_t batch) {
    return out->ne[0] == kDHead && out->ne[1] == kLength && out->ne[2] == batch*kNHead && out->ne[3] == 1 &&
           ggml_is_contiguous(out);
}

bool run_case(const char * name, bool with_pe, bool permuted, bool split_half = false) {
    ggml_init_params params = { kContextSize, nullptr, false };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * x = new_input(ctx, kBatch, permuted);
    fill_input(x);

    ggml_tensor * out = split_half ? ggml_rope_flux_ext(ctx, x, new_pe(ctx, with_pe, permuted), true) :
                                     ggml_rope_flux(ctx, x, new_pe(ctx, with_pe, permuted));
    compute(ctx, out);

    const bool   shape_ok    = shape_matches(out, kBatch);
    const double err         = max_error(out, with_pe, split_half);
    const bool   rejects_nan = rejects_nonfinite(out, with_pe, split_half);
    ggml_free(ctx);

    const bool ok = shape_ok && rejects_nan && err <= kTolerance;
    printf("%s: %s (max error %g)\n", name, ok ? "ok" : "FAILED", err);
    return ok;
}

bool run_empty_batch_case(const char * name, bool with_pe, bool split_half = false) {
    ggml_init_params params = { kContextSize, nullptr, false };
    ggml_context * ctx = ggml_init(params);

    ggml_tensor * out = ggml_rope_flux_ext(ctx, new_input(ctx, kEmptyBatch, false), new_pe(ctx, with_pe), split_half);
    compute(ctx, out);

    const bool ok = shape_matches(out, kEmptyBatch) && ggml_is_empty(out);
    ggml_free(ctx);

    printf("%s: %s\n", name, ok ? "ok" : "FAILED");
    return ok;
}

bool check_device_support(ggml_backend_dev_t device, ggml_tensor * legacy, ggml_tensor * split) {
    const char * name = ggml_backend_reg_name(ggml_backend_dev_backend_reg(device));
    const bool rejects_split = std::strcmp(name, "MTL") == 0 || std::strcmp(name, "Vulkan") == 0;
    const bool supports_split = std::strcmp(name, "CPU") == 0 || std::strcmp(name, "CUDA") == 0 ||
                                std::strcmp(name, "ROCm") == 0 || std::strcmp(name, "MUSA") == 0;
    if (!rejects_split && !supports_split) {
        return true;
    }
    const bool ok = ggml_backend_dev_supports_op(device, legacy) &&
                    ggml_backend_dev_supports_op(device, split) == supports_split;
    printf("%s support contract: %s\n", ggml_backend_dev_name(device), ok ? "ok" : "FAILED");
    return ok;
}

bool check_available_devices(ggml_tensor * legacy, ggml_tensor * split) {
    bool ok = true;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        ok &= check_device_support(ggml_backend_dev_get(i), legacy, split);
    }
    return ok;
}

bool run_support_case(bool with_pe) {
    ggml_init_params params = { kContextSize, nullptr, false };
    ggml_context * ctx = ggml_init(params);
    ggml_tensor * x = new_input(ctx, kBatch, false);
    ggml_tensor * pe = new_pe(ctx, with_pe);
    ggml_tensor * legacy = ggml_rope_flux(ctx, x, pe);
    ggml_tensor * split = ggml_rope_flux_ext(ctx, x, pe, true);
    const bool ok = check_available_devices(legacy, split);
    ggml_free(ctx);
    return ok;
}

} // namespace

int main() {
    ggml_backend_load_all();
    bool ok = run_support_case(true);
    ok &= run_support_case(false);
    ok &= run_case("rotate", true, false);
    ok &= run_case("permute only", false, false);
    ok &= run_case("rotate strided input", true, true);
    ok &= run_case("permute only strided input", false, true);
    ok &= run_empty_batch_case("rotate empty batch", true);
    ok &= run_empty_batch_case("permute only empty batch", false);
    ok &= run_case("split rotate", true, false, true);
    ok &= run_case("split permute only", false, false, true);
    ok &= run_case("split rotate strided input", true, true, true);
    ok &= run_case("split permute only strided input", false, true, true);
    ok &= run_empty_batch_case("split rotate empty batch", true, true);
    ok &= run_empty_batch_case("split permute only empty batch", false, true);
    return ok ? 0 : 1;
}
