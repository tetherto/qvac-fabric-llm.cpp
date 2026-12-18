// Tests for the CoreML sidecars (SD_COREML builds).
//
// Unit tests run the tiny models from tests/coreml/make_fixtures.py through CoreMLUNet, CoreMLUNetModel,
// CoreMLTAEDecoder, the FLUX.2 sidecar (flux_coreml_*) and the Qwen-Image-2.1 denoiser (qwen_image_coreml_*).
// SD_TEST_FLUX2_DIR enables FLUX.2 fit tests with the artifacts listed in docs/coreml.md.
// SD_TEST_SDXS_DIR enables the pipeline tests with the SDXS artifacts from
// script/coreml/export_artifacts.py (sdxs-f16.gguf, sdxs_unet_fp16.mlmodelc, sdxs_tae_decoder.mlmodelc).
//
//   python tests/coreml/make_fixtures.py build/coreml-fixtures
//   build/bin/test-coreml build/coreml-fixtures

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <string>
#include <vector>

#include "ggml_tensor_utils.h"
#include "src/core/util.h"
#include "src/coreml_tae.h"
#include "src/coreml_unet.h"
#include "src/flux_coreml.h"
#include "src/qwen_image_coreml.h"
#include "stable-diffusion.h"

namespace {

int g_failures = 0;
std::string g_log;

#define CHECK(cond)                                                                \
    do {                                                                           \
        if (!(cond)) {                                                             \
            fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__, #cond); \
            g_failures++;                                                          \
        }                                                                          \
    } while (0)

void log_cb(sd_log_level_t level, const char* text, void*) {
    g_log += text;
    if (level >= SD_LOG_WARN) {
        fputs(text, stderr);
    }
}

bool log_has(const char* text) {
    return g_log.find(text) != std::string::npos;
}

constexpr int64_t C = 4, H = 8, W = 8, T = 5, D = 6;
constexpr int64_t A = 7, P = 3, K = 2;  // y values; text_embeds and time_ids values (see make_fixtures.py)

std::vector<float> ramp(size_t n, float scale, float offset) {
    std::vector<float> v(n);
    for (size_t i = 0; i < n; i++) {
        v[i] = offset + scale * (float)((i * 37) % 101) / 101.0f;
    }
    return v;
}

// What the fixture UNet computes (see make_fixtures.py), for row-major [N, C, H, W] and [N, T, D] inputs.
std::vector<float> reference_unet(const std::vector<float>& x, const std::vector<float>& t, const std::vector<float>& ctx, int64_t n) {
    std::vector<float> out(x.size());
    for (int64_t b = 0; b < n; b++) {
        double c = 0;
        for (int64_t i = 0; i < T; i++) {
            for (int64_t j = 0; j < D; j++) {
                c += ctx[(b * T + i) * D + j] * (0.1 * (i + 1) + 0.01 * (j + 1));
            }
        }
        for (int64_t k = 0; k < C * H * W; k++) {
            out[b * C * H * W + k] = 0.5f * x[b * C * H * W + k] + (float)(c + 0.001 * t[b]);
        }
    }
    return out;
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = a.size() == b.size() ? 0.0f : INFINITY;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        m = std::fmax(m, std::fabs(a[i] - b[i]));
    }
    return m;
}

void test_unet_variants(const std::string& dir) {
    const int64_t x_shape[4]   = {1, C, H, W};
    const int64_t ctx_shape[3] = {1, T, D};
    auto x                     = ramp(C * H * W, 2.0f, -1.0f);
    auto ctx                   = ramp(T * D, 1.0f, -0.5f);
    std::vector<float> t       = {999.0f};
    auto expected              = reference_unet(x, t, ctx, 1);

    // fp32 inputs, fp16 inputs (converted by the runtime), and a [N, D, 1, T] context (transposed by the runtime).
    for (auto [name, tol] : {std::pair<const char*, float>{"unet_b1", 1e-4f},
                             {"unet_b1_fp16", 2e-2f},
                             {"unet_b1_channels_first", 1e-4f}}) {
        auto unet = CoreMLUNet::load(dir + "/" + name + ".mlpackage");
        CHECK(unet != nullptr);
        if (!unet) {
            continue;
        }
        std::vector<float> out(x.size(), NAN);
        CHECK(unet->predict(x.data(), x_shape, t.data(), ctx.data(), ctx_shape, nullptr, 0, out.data()));
        float err = max_abs_diff(out, expected);
        printf("  %s: max abs error %.2e\n", name, err);
        CHECK(err < tol);
        CHECK(unet->batch_size() == 1);
        CHECK(unet->prediction_type().empty());
    }
}

void test_unet_shape_rejection(const std::string& dir) {
    auto unet = CoreMLUNet::load(dir + "/unet_b1.mlpackage");
    CHECK(unet != nullptr);
    if (!unet) {
        return;
    }
    std::vector<float> x(C * 16 * 16), ctx(T * D), out(C * 16 * 16), t = {1.0f};
    const int64_t big_x[4]     = {1, C, 16, 16};
    const int64_t ctx_shape[3] = {1, T, D};
    CHECK(!unet->predict(x.data(), big_x, t.data(), ctx.data(), ctx_shape, nullptr, 0, out.data()));
    const int64_t x_shape[4]  = {1, C, H, W};
    const int64_t long_ctx[3] = {1, T + 1, D};
    std::vector<float> long_data((T + 1) * D);
    CHECK(!unet->predict(x.data(), x_shape, t.data(), long_data.data(), long_ctx, nullptr, 0, out.data()));
}

void test_prediction_metadata(const std::string& dir) {
    auto unet = CoreMLUNet::load(dir + "/unet_b2_vpred.mlpackage");
    CHECK(unet != nullptr);
    if (unet) {
        CHECK(unet->prediction_type() == "v_prediction");
        CHECK(unet->batch_size() == 2);
    }
}

// The batch-2 CFG call (cond and uncond stacked) must give the same outputs as separate calls, whether the
// model was exported for batch 2 or batch 1; a batch-2 model also takes a single image.
void test_cfg_batch(const std::string& dir) {
    auto batched = CoreMLUNet::load(dir + "/unet_b2_vpred.mlpackage");
    auto single  = CoreMLUNet::load(dir + "/unet_b1.mlpackage");
    CHECK(batched && single);
    if (!batched || !single) {
        return;
    }
    const int64_t x1_shape[4]   = {1, C, H, W};
    const int64_t x2_shape[4]   = {2, C, H, W};
    const int64_t ctx1_shape[3] = {1, T, D};
    const int64_t ctx2_shape[3] = {2, T, D};
    auto x                      = ramp(C * H * W, 2.0f, -1.0f);
    auto cond                   = ramp(T * D, 1.0f, -0.5f);
    auto uncond                 = ramp(T * D, -0.3f, 0.2f);
    float t                     = 500.0f;
    std::vector<float> xs(x), ctx(cond);
    xs.insert(xs.end(), x.begin(), x.end());
    ctx.insert(ctx.end(), uncond.begin(), uncond.end());
    auto expected = reference_unet(xs, {t, t}, ctx, 2);

    for (auto* unet : {batched.get(), single.get()}) {
        std::vector<float> out(xs.size(), NAN);
        CHECK(unet->run(xs.data(), x2_shape, &t, 1, ctx.data(), ctx2_shape, nullptr, 0, 0, out.data()));
        float err = max_abs_diff(out, expected);
        printf("  batch-%lld model, cond + uncond in one call: max abs error %.2e\n", (long long)unet->batch_size(), err);
        CHECK(err < 1e-4f);
    }

    std::vector<float> out(x.size(), NAN);
    CHECK(batched->run(x.data(), x1_shape, &t, 1, cond.data(), ctx1_shape, nullptr, 0, 0, out.data()));
    CHECK(max_abs_diff(out, reference_unet(x, {t}, cond, 1)) < 1e-4f);

    // Mismatched batches are rejected.
    CHECK(!batched->run(xs.data(), x2_shape, &t, 1, cond.data(), ctx1_shape, nullptr, 0, 0, out.data()));
    const float ts3[3] = {t, t, t};
    CHECK(!batched->run(xs.data(), x2_shape, ts3, 3, ctx.data(), ctx2_shape, nullptr, 0, 0, out.data()));
}

// What the SDXL-style fixtures add to reference_unet for one item: sum_a v[a] * 0.02 * (a + 1) over y or
// text_embeds, plus sum_k ids[k] * 0.001 * (k + 1) over time_ids.
float vector_term(const float* v, int64_t n, const std::vector<float>& ids = {}) {
    double s = 0;
    for (int64_t a = 0; a < n; a++) {
        s += v[a] * 0.02 * (a + 1);
    }
    for (size_t k = 0; k < ids.size(); k++) {
        s += ids[k] * 0.001 * (k + 1);
    }
    return (float)s;
}

void test_unet_vector_conditioning(const std::string& dir) {
    const int64_t x_shape[4]   = {1, C, H, W};
    const int64_t ctx_shape[3] = {1, T, D};
    auto x                     = ramp(C * H * W, 2.0f, -1.0f);
    auto ctx                   = ramp(T * D, 1.0f, -0.5f);
    std::vector<float> t       = {999.0f};

    // A model with a y input takes y as is.
    auto unet = CoreMLUNet::load(dir + "/unet_y_b1.mlpackage");
    CHECK(unet != nullptr);
    if (unet) {
        CHECK(unet->y_dim() == A);
        auto y        = ramp(A, 1.0f, -0.4f);
        auto expected = reference_unet(x, t, ctx, 1);
        for (float& v : expected) {
            v += vector_term(y.data(), A);
        }
        std::vector<float> out(x.size(), NAN);
        CHECK(unet->predict(x.data(), x_shape, t.data(), ctx.data(), ctx_shape, y.data(), A, out.data()));
        float err = max_abs_diff(out, expected);
        printf("  y input: max abs error %.2e\n", err);
        CHECK(err < 1e-4f);
        CHECK(!unet->predict(x.data(), x_shape, t.data(), ctx.data(), ctx_shape, nullptr, 0, out.data()));
        CHECK(!unet->predict(x.data(), x_shape, t.data(), ctx.data(), ctx_shape, y.data(), A - 1, out.data()));
    }

    // Apple's SDXL layout: y is split into text_embeds and the raw time_ids, which the runtime recovers from the
    // embeddings sd.cpp's SDXL conditioner writes (sizes 768x1024 and crop 0, 0 here).
    auto apple = CoreMLUNet::load(dir + "/unet_text_time_b2.mlpackage");
    CHECK(apple != nullptr);
    if (apple) {
        const int64_t y_dim = P + 256 * K;
        CHECK(apple->y_dim() == y_dim);
        CHECK(apple->batch_size() == 2);
        const std::vector<float> ids = {768.0f, 1024.0f};
        auto y                       = ramp(P, 1.0f, -0.2f);
        auto embedded                = timestep_embedding(ids, 256);
        y.insert(y.end(), embedded.begin(), embedded.end());

        // A single item with one y row: the runtime duplicates both for the batch-2 model.
        auto expected = reference_unet(x, t, ctx, 1);
        for (float& v : expected) {
            v += vector_term(y.data(), P, ids);
        }
        std::vector<float> out(x.size(), NAN);
        CHECK(apple->run(x.data(), x_shape, t.data(), 1, ctx.data(), ctx_shape, y.data(), 1, y_dim, out.data()));
        float err = max_abs_diff(out, expected);
        printf("  text_embeds + time_ids (fp16, channels-first context): max abs error %.2e\n", err);
        CHECK(err < 2e-2f);

        // cond + uncond with different y rows.
        const int64_t x2_shape[4]   = {2, C, H, W};
        const int64_t ctx2_shape[3] = {2, T, D};
        std::vector<float> xs(x), ctxs(ctx), ys(y);
        xs.insert(xs.end(), x.begin(), x.end());
        ctxs.insert(ctxs.end(), ctx.begin(), ctx.end());
        ys.insert(ys.end(), y.begin(), y.end());
        std::fill(ys.begin() + y_dim, ys.begin() + y_dim + P, 0.0f);
        auto expected2 = reference_unet(xs, {t[0], t[0]}, ctxs, 2);
        for (int64_t b = 0; b < 2; b++) {
            for (int64_t i = 0; i < C * H * W; i++) {
                expected2[b * C * H * W + i] += vector_term(ys.data() + b * y_dim, P, ids);
            }
        }
        std::vector<float> out2(xs.size(), NAN);
        CHECK(apple->run(xs.data(), x2_shape, t.data(), 1, ctxs.data(), ctx2_shape, ys.data(), 2, y_dim, out2.data()));
        CHECK(max_abs_diff(out2, expected2) < 2e-2f);
    }

    // A model without vector conditioning rejects y.
    auto plain = CoreMLUNet::load(dir + "/unet_b1.mlpackage");
    if (plain) {
        CHECK(plain->y_dim() == 0);
        auto y = ramp(A, 1.0f, 0.0f);
        std::vector<float> out(x.size());
        CHECK(!plain->predict(x.data(), x_shape, t.data(), ctx.data(), ctx_shape, y.data(), A, out.data()));
    }
}

// A folder of chunks runs them in order; the second chunk takes the first's output and encoder_hidden_states.
void test_unet_chunks(const std::string& dir) {
    auto unet = CoreMLUNet::load(dir + "/unet_chunks");
    CHECK(unet != nullptr);
    if (unet) {
        const int64_t x_shape[4]   = {1, C, H, W};
        const int64_t ctx_shape[3] = {1, T, D};
        auto x                     = ramp(C * H * W, 2.0f, -1.0f);
        auto ctx                   = ramp(T * D, 1.0f, -0.5f);
        std::vector<float> t       = {250.0f};
        std::vector<float> out(x.size(), NAN);
        CHECK(unet->predict(x.data(), x_shape, t.data(), ctx.data(), ctx_shape, nullptr, 0, out.data()));
        float err = max_abs_diff(out, reference_unet(x, t, ctx, 1));
        printf("  2 chunks: max abs error %.2e\n", err);
        CHECK(err < 1e-4f);
    }
    // A folder that is neither a model nor holds chunks.
    CHECK(CoreMLUNet::load(dir) == nullptr);
}

void test_tae(const std::string& dir) {
    auto tae = CoreMLTAEDecoder::load(dir + "/tae.mlpackage");
    CHECK(tae != nullptr);
    if (tae) {
        const int64_t latent_shape[4] = {1, C, H, W};
        const int64_t image_shape[4]  = {1, 3, 8 * H, 8 * W};
        auto latent                   = ramp(C * H * W, 1.0f, 0.0f);
        std::vector<float> image(3 * 64 * H * W, NAN);
        CHECK(tae->scale() == 8);
        CHECK(tae->decode(latent.data(), latent_shape, image.data(), image_shape));
        bool exact = true;
        for (int64_t c = 0; c < 3; c++) {
            for (int64_t y = 0; y < 8 * H; y++) {
                for (int64_t x = 0; x < 8 * W; x++) {
                    exact &= image[(c * 8 * H + y) * 8 * W + x] == latent[(c * H + y / 8) * W + x / 8];
                }
            }
        }
        CHECK(exact);

        // A destination of a different size is rejected before anything is written.
        const int64_t small_image[4] = {1, 3, 4 * H, 4 * W};
        std::vector<float> small(3 * 16 * H * W, -7.0f);
        CHECK(!tae->decode(latent.data(), latent_shape, small.data(), small_image));
        CHECK(small[0] == -7.0f);
        const int64_t other_latent[4] = {1, C, 2 * H, 2 * W};
        std::vector<float> big_latent(C * 4 * H * W);
        CHECK(!tae->decode(big_latent.data(), other_latent, image.data(), image_shape));
    }

    // TAEF2 decoders produce 16 image pixels per latent pixel.
    auto tae16 = CoreMLTAEDecoder::load(dir + "/tae_x16.mlpackage");
    CHECK(tae16 != nullptr);
    if (tae16) {
        CHECK(tae16->scale() == 16);
        const int64_t latent_shape[4] = {1, C, H, W};
        const int64_t image_shape[4]  = {1, 3, 16 * H, 16 * W};
        auto latent                   = ramp(C * H * W, 1.0f, 0.0f);
        std::vector<float> image(3 * 256 * H * W, NAN);
        CHECK(tae16->decode(latent.data(), latent_shape, image.data(), image_shape));
        bool exact = true;
        for (int64_t c = 0; c < 3; c++) {
            for (int64_t y = 0; y < 16 * H; y++) {
                for (int64_t x = 0; x < 16 * W; x++) {
                    exact &= image[(c * 16 * H + y) * 16 * W + x] == latent[(c * H + y / 16) * W + x / 16];
                }
            }
        }
        CHECK(exact);
        const int64_t x8_image[4] = {1, 3, 8 * H, 8 * W};
        CHECK(!tae16->decode(latent.data(), latent_shape, image.data(), x8_image));
    }

    // A model whose output is not [N, 3, 8h, 8w] or [N, 3, 16h, 16w] is rejected at load.
    CHECK(CoreMLTAEDecoder::load(dir + "/tae_wrong_scale.mlpackage") == nullptr);

    // A multifunction model decodes each latent size with its own function.
    auto multi = CoreMLTAEDecoder::load(dir + "/tae_multi.mlpackage");
    CHECK(multi != nullptr);
    if (multi) {
        for (int64_t w : {W, 2 * W}) {
            const int64_t latent_shape[4] = {1, C, H, w};
            const int64_t image_shape[4]  = {1, 3, 8 * H, 8 * w};
            auto latent                   = ramp(C * H * w, 1.0f, 0.0f);
            std::vector<float> image(3 * 64 * H * w, NAN);
            CHECK(multi->decode(latent.data(), latent_shape, image.data(), image_shape));
            bool exact = true;
            for (int64_t c = 0; c < 3; c++) {
                for (int64_t y = 0; y < 8 * H; y++) {
                    for (int64_t x = 0; x < 8 * w; x++) {
                        exact &= image[(c * 8 * H + y) * 8 * w + x] == latent[(c * H + y / 8) * w + x / 8];
                    }
                }
            }
            printf("  multifunction %lldx%lld: %s\n", (long long)(8 * w), (long long)(8 * H), exact ? "exact" : "wrong");
            CHECK(exact);
        }
        const int64_t other_latent[4] = {1, C, 2 * H, W};
        const int64_t other_image[4]  = {1, 3, 16 * H, 8 * W};
        std::vector<float> latent(C * 2 * H * W, 0.0f), image(3 * 128 * H * W);
        CHECK(!multi->decode(latent.data(), other_latent, image.data(), other_image));
    }
}

// The FLUX.2 sidecar as one model and as two chunks passing an fp16 tensor: both compute
// 0.5 * latent + sum(context * W) + 0.001 * timesteps (see make_fixtures.py).
void test_flux(const std::string& dir) {
    {
        SDMetadataOnlyReadScope metadata_only;
        g_log.clear();
        CHECK(!flux_coreml_inspect_inputs((dir + "/flux.mlpackage").c_str()));
        CHECK(log_has("requires a compiled Core ML bundle"));
    }
    const std::vector<float> timestep = {0.75f};
    const FluxCoreMLTensor ts{timestep.data(), {1, 1, 1, 1}};
    auto context = ramp(T * D, 0.5f, 0.0f);
    const FluxCoreMLTensor ctx{context.data(), {D, T, 1, 1}};
    float bias = 0.001f * timestep[0];
    for (int64_t t = 0; t < T; t++) {
        for (int64_t d = 0; d < D; d++) {
            bias += context[t * D + d] * (0.1f * (t + 1) + 0.01f * (d + 1));
        }
    }
    // Runs one latent of width w through the model and returns the max abs error, or INFINITY if it fails.
    auto run = [&](FluxCoreMLModel* model, const char* name, int64_t w, bool use_reference = false) {
        auto latent = ramp(C * H * w, 1.0f, -0.5f);
        // ggml order (ne): latent [W, H, C, 1], timesteps [1, 1, 1, 1], context [D, T, 1, 1].
        const FluxCoreMLTensor x{latent.data(), {w, H, C, 1}};
        std::vector<float> out(latent.size(), NAN);
        std::string error;
        if (!flux_coreml_predict(model, x, ts, ctx, nullptr, nullptr, out.data(), &error, use_reference ? &x : nullptr)) {
            fprintf(stderr, "  %s: %s\n", name, error.c_str());
            return INFINITY;
        }
        const float scale = use_reference ? 1.5f : 0.5f;
        float err         = 0.0f;
        for (size_t i = 0; i < out.size(); i++) {
            const float e = std::fabs(out[i] - (scale * latent[i] + bias));
            err           = std::isnan(e) ? INFINITY : std::max(err, e);
        }
        printf("  %s, latent %lldx%lld: max abs error %.2e\n", name, (long long)w, (long long)H, err);
        return err;
    };
    for (const char* name : {"flux.mlpackage", "flux_chunks", "flux_multi"}) {
        std::string error;
        FluxCoreMLModel* model = flux_coreml_open((dir + "/" + name).c_str(), &error);
        CHECK(model != nullptr);
        if (!model) {
            fprintf(stderr, "  %s: %s\n", name, error.c_str());
            continue;
        }
        const bool multi = std::strcmp(name, "flux_multi") == 0;
        const auto inputs = flux_coreml_inspect_inputs((dir + "/" + name).c_str());
        CHECK(inputs && *inputs == flux_coreml_input_shapes(model));
        CHECK(run(model, name, W) < 2e-3f);  // the chunks pass the hidden state in fp16
        if (multi) {
            // The second size, then the first again: each switch reloads that size's function.
            CHECK(run(model, name, 2 * W) < 2e-3f);
            CHECK(run(model, name, W) < 2e-3f);
        }
        // A size the model was not exported for fails with an error instead of running.
        CHECK(std::isinf(run(model, name, 3 * W)));
        flux_coreml_close(model);
    }
    std::string error;
    FluxCoreMLModel* reference_model = flux_coreml_open((dir + "/flux_reference.mlpackage").c_str(), &error);
    CHECK(reference_model != nullptr);
    if (reference_model) {
        const auto inputs = flux_coreml_inspect_inputs((dir + "/flux_reference.mlpackage").c_str());
        CHECK(inputs && inputs->size() == 1 && inputs->front().reference.has_value());
        CHECK(run(reference_model, "flux_reference", W, true) < 2e-3f);
        CHECK(std::isinf(run(reference_model, "flux_reference without reference", W)));
        flux_coreml_close(reference_model);
    }
    CHECK(flux_coreml_open((dir + "/flux_mismatched_chunks").c_str(), &error) == nullptr);
    CHECK(error.find("with a different shape than the earlier chunk's output") != std::string::npos);
    // A folder that holds no chunks.
    CHECK(flux_coreml_open((dir + "/unet_chunks").c_str(), &error) == nullptr);
}

// The Qwen-Image-2.1 cached-prefix step: output = 0.5 * latent + c (see make_fixtures.py), checks of the model's
// dimensions and prefix bounds, prefix copies and their release, and the output shape.
void test_qwen(const std::string& dir) {
    constexpr int64_t kChannels = 64, kHeads = 32, kHeadDim = 128, h = 2, w = 3, tokens = h * w, prefix = 4;
    constexpr uint16_t kQuarter = 0x3400, kHalf = 0x3800;  // 0.25 and 0.5 as IEEE half floats
    const size_t per_tensor     = kHeads * prefix * kHeadDim;
    auto latent                 = ramp(kChannels * tokens, 1.0f, -0.5f);
    auto cos                    = ramp(tokens * kHeadDim / 2, 0.5f, 0.0f);
    auto sin                    = ramp(tokens * kHeadDim / 2, 0.25f, 0.1f);
    const float timestep        = 750.0f;
    std::vector<size_t> counts;
    auto fill = [&](int, bool is_v, uint16_t* dst, size_t count) {
        counts.push_back(count);
        std::fill(dst, dst + count, is_v ? kHalf : kQuarter);
        return true;
    };
    auto predict = [&](QwenImageCoreMLModel* model, std::vector<float>& out, std::string* error) {
        out.assign(latent.size(), NAN);
        return qwen_image_coreml_predict(model, "p", latent.data(), h, w, timestep, cos.data(), sin.data(), out.data(), error);
    };

    std::string error;
    QwenImageCoreMLModel* model = qwen_image_coreml_open((dir + "/qwen").c_str(), &error);
    CHECK(model != nullptr);
    if (model == nullptr) {
        fprintf(stderr, "  qwen: %s\n", error.c_str());
        return;
    }
    CHECK(qwen_image_coreml_layers(model) == 1);
    CHECK(qwen_image_coreml_check_dims(model, 1, kHeads * kHeadDim, kHeadDim, kChannels, &error));
    // A wider checkpoint, another layer count, head size or channel count is rejected before any copy.
    CHECK(!qwen_image_coreml_check_dims(model, 1, 5120, kHeadDim, kChannels, &error));
    CHECK(error.find("hidden size 5120") != std::string::npos);
    CHECK(!qwen_image_coreml_check_dims(model, 2, kHeads * kHeadDim, kHeadDim, kChannels, &error));
    CHECK(!qwen_image_coreml_check_dims(model, 1, kHeads * kHeadDim, 64, kChannels, &error));
    CHECK(!qwen_image_coreml_check_dims(model, 1, kHeads * kHeadDim, kHeadDim, 16, &error));
    CHECK(!qwen_image_coreml_check_dims(nullptr, 1, kHeads * kHeadDim, kHeadDim, kChannels, &error));

    // The export accepts latents up to 4x4 and prefixes of 1 to 8 tokens.
    CHECK(qwen_image_coreml_supports(model, h, w, prefix));
    CHECK(qwen_image_coreml_supports(model, 4, 4, 8));
    CHECK(qwen_image_coreml_supports(model, 1, 1, 1));
    CHECK(!qwen_image_coreml_supports(model, h, w, 9));
    CHECK(!qwen_image_coreml_supports(model, 5, w, prefix));

    CHECK(qwen_image_coreml_store_prefix(model, "p", prefix, fill, &error));
    CHECK((counts == std::vector<size_t>{per_tensor, per_tensor}));
    CHECK(qwen_image_coreml_has_prefix(model, "p", prefix));
    CHECK(!qwen_image_coreml_has_prefix(model, "p", prefix + 1));
    std::vector<float> out;
    CHECK(predict(model, out, &error));
    double c = 0.001 * timestep + 0.001 * 0.25 * per_tensor + 0.002 * 0.5 * per_tensor;
    for (size_t i = 0; i < cos.size(); i++)
        c += 0.01 * cos[i] - 0.01 * sin[i];
    float err = 0.0f;
    for (size_t i = 0; i < out.size(); i++) {
        const float e = std::fabs(out[i] - (0.5f * latent[i] + (float)c));
        err           = std::isnan(e) ? INFINITY : std::max(err, e);
    }
    printf("  qwen, latent %lldx%lld, %lld-token prefix: max abs error %.2e\n", (long long)w, (long long)h,
           (long long)prefix, err);
    CHECK(err < 2e-3f);

    // A prefix whose copy fails is not stored.
    auto fail = [](int, bool, uint16_t*, size_t) { return false; };
    CHECK(!qwen_image_coreml_store_prefix(model, "q", prefix, fail, &error));
    CHECK(!qwen_image_coreml_has_prefix(model, "q", prefix));
    // Releasing the prefixes (the runner does this when sampling ends) frees them, and later steps need a new copy.
    CHECK(qwen_image_coreml_drop_prefixes(model) == 1);
    CHECK(!qwen_image_coreml_has_prefix(model, "p", prefix));
    CHECK(!predict(model, out, &error));
    CHECK(qwen_image_coreml_drop_prefixes(model) == 0);
    qwen_image_coreml_close(model);

    // Prefix inputs with another head count and width than the engine copies.
    CHECK(qwen_image_coreml_open((dir + "/qwen_wide_prefix").c_str(), &error) == nullptr);
    CHECK(error.find("prefix_k_0 must be [1, 32, P, 128]") != std::string::npos);

    // An output with the same number of values in another axis order is rejected instead of scrambling the latent.
    model = qwen_image_coreml_open((dir + "/qwen_transposed").c_str(), &error);
    CHECK(model != nullptr);
    if (model != nullptr) {
        CHECK(qwen_image_coreml_supports(model, h, w, prefix));
        CHECK(!qwen_image_coreml_supports(model, h, w, prefix + 1));
        CHECK(qwen_image_coreml_store_prefix(model, "p", prefix, fill, &error));
        CHECK(!predict(model, out, &error));
        CHECK(error.find("Core ML output must be [1, 64, 2, 3]") != std::string::npos);
        qwen_image_coreml_close(model);
    }
}

// A model that also takes a new prefix: the first step computes it (the cached prefix is a hidden placeholder) and
// stores the returned K/V under the key; later steps attend to them (the new prefix is a hidden placeholder).
void test_qwen_joint(const std::string& dir) {
    constexpr int64_t kChannels = 64, kHeads = 32, kHeadDim = 128, kPairs = 64, kContext = kHeads * kHeadDim;
    constexpr int64_t h = 2, w = 2, tokens = h * w, text = 2, p = 3;
    std::string error;
    QwenImageCoreMLModel* legacy = qwen_image_coreml_open((dir + "/qwen").c_str(), &error);
    QwenImageCoreMLModel* model  = qwen_image_coreml_open((dir + "/qwen_joint").c_str(), &error);
    CHECK(model != nullptr && legacy != nullptr);
    if (model == nullptr || legacy == nullptr) {
        fprintf(stderr, "  qwen_joint: %s\n", error.c_str());
        qwen_image_coreml_close(model);
        qwen_image_coreml_close(legacy);
        return;
    }
    CHECK(qwen_image_coreml_computes_prefix(model) && !qwen_image_coreml_computes_prefix(legacy));
    CHECK(log_has("exported from Diffusers checkpoint with config and index SHA-256 fixture-checkpoint"));
    CHECK(log_has("exported from an unrecorded checkpoint"));
    auto latent = ramp(kChannels * tokens, 1.0f, -0.5f);
    auto cos    = ramp(tokens * kPairs, 0.5f, 0.0f);
    auto sin    = ramp(tokens * kPairs, 0.25f, 0.1f);
    auto context = ramp(text * kContext, 0.01f, 0.0f);
    std::vector<float> ref(kChannels, 0.25f), prefix_cos(p * kPairs), prefix_sin(p * kPairs, 0.5f);
    for (size_t i = 0; i < prefix_cos.size(); i++)
        prefix_cos[i] = static_cast<float>(i % 8) / 64.0f;  // exact in half precision
    const std::vector<int32_t> index = {0, 1, 2};
    const std::vector<uint16_t> mask(p * p, 0);
    QwenImageCoreMLPrefixInputs in;
    in.context       = context.data();
    in.text_tokens   = text;
    in.context_dim   = kContext;
    in.ref_tokens    = ref.data();
    in.ref_count     = 1;
    in.index         = index.data();
    in.mask          = mask.data();
    in.rope_cos      = prefix_cos.data();
    in.rope_sin      = prefix_sin.data();
    in.prefix_length = p;
    const float timestep = 500.0f;
    auto sum = [](const std::vector<float>& v) {
        double s = 0;
        for (float x : v)
            s += x;
        return s;
    };
    const double target = 0.001 * timestep + 0.01 * sum(cos) - 0.01 * sum(sin) + 1e-7 * -60000.0;
    auto check_output = [&](const std::vector<float>& out, double c, const char* what) {
        float err = 0.0f;
        for (size_t i = 0; i < out.size(); i++) {
            const float e = std::fabs(out[i] - (0.5f * latent[i] + (float)c));
            err           = std::isnan(e) ? INFINITY : std::max(err, e);
        }
        printf("  qwen_joint, %s: max abs error %.2e\n", what, err);
        return err < 5e-3f;
    };
    std::vector<float> out(latent.size(), NAN);
    CHECK(qwen_image_coreml_predict(model, "p", latent.data(), h, w, timestep, cos.data(), sin.data(), out.data(), &error, &in));
    const double first = target + 0.001 * sum(context) + 0.002 * sum(ref) + 0.0001 * 3 + 0.01 * sum(prefix_cos) - 0.01 * sum(prefix_sin);
    CHECK(check_output(out, first, "computing the prefix"));
    CHECK(qwen_image_coreml_has_prefix(model, "p", p));

    // The stored prefix is the returned K/V: prefix_cos repeated, summed once per head and twice per row.
    out.assign(latent.size(), NAN);
    CHECK(qwen_image_coreml_predict(model, "p", latent.data(), h, w, timestep, cos.data(), sin.data(), out.data(), &error));
    const double kv = 2.0 * kHeads * sum(prefix_cos);
    CHECK(check_output(out, target + 0.001 * kv + 0.002 * kv + 0.01 * kPairs, "on the stored prefix"));

    CHECK(!qwen_image_coreml_predict(model, "q", latent.data(), h, w, timestep, cos.data(), sin.data(), out.data(), &error));
    CHECK(!qwen_image_coreml_predict(legacy, "p", latent.data(), h, w, timestep, cos.data(), sin.data(), out.data(), &error, &in));
    CHECK(error.find("takes the prefix K/V from GGML") != std::string::npos);
    qwen_image_coreml_close(model);
    qwen_image_coreml_close(legacy);

    // K/V of the wrong type are refused instead of being cached for later steps.
    QwenImageCoreMLModel* fp32_kv = qwen_image_coreml_open((dir + "/qwen_joint_fp32_kv").c_str(), &error);
    CHECK(fp32_kv != nullptr);
    if (fp32_kv != nullptr) {
        CHECK(!qwen_image_coreml_predict(fp32_kv, "p", latent.data(), h, w, timestep, cos.data(), sin.data(), out.data(), &error, &in));
        CHECK(error.find("must be FP16 [1, 32, 3, 128]") != std::string::npos);
        CHECK(!qwen_image_coreml_has_prefix(fp32_kv, "p", p));
        qwen_image_coreml_close(fp32_kv);
    }
}

// ---- pipeline tests with the real SDXS artifacts ----

// A one-tensor LoRA for an SD 1.x UNet layer (SDXS keeps the SD 1.x names), in safetensors format.
std::string write_unet_lora(const std::string& path) {
    const std::string name = "lora_unet_down_blocks_0_attentions_0_proj_in.lora_up.weight";
    const size_t n         = 320 * 4;
    std::string header = "{\"" + name + "\":{\"dtype\":\"F32\",\"shape\":[320,4,1,1],\"data_offsets\":[0," +
                         std::to_string(n * 4) + "]}}";
    header.append((8 - header.size() % 8) % 8, ' ');
    std::ofstream f(path, std::ios::binary);
    uint64_t len = header.size();
    f.write((const char*)&len, 8);
    f.write(header.data(), header.size());
    std::vector<float> data(n, 0.01f);
    f.write((const char*)data.data(), n * 4);
    return path;
}

sd_ctx_params_t sdxs_params(const std::string& dir) {
    static std::string model, unet, tae;
    model = dir + "/sdxs-f16.gguf";
    unet  = dir + "/sdxs_unet_fp16.mlmodelc";
    tae   = dir + "/sdxs_tae_decoder.mlmodelc";
    sd_ctx_params_t p;
    sd_ctx_params_init(&p);
    p.model_path              = model.c_str();
    p.coreml_unet_path        = unet.c_str();
    p.coreml_tae_decoder_path = tae.c_str();
    p.n_threads               = 4;
    return p;
}

sd_image_t* generate(sd_ctx_t* sd, const sd_lora_t* loras, uint32_t n_loras, bool tiled, bool circular = false) {
    sd_img_gen_params_t g;
    sd_img_gen_params_init(&g);
    g.prompt                         = "a red apple on a table";
    g.width                          = 512;
    g.height                         = 512;
    g.seed                           = 42;
    g.sample_params.sample_steps     = 1;
    g.sample_params.guidance.txt_cfg = 1.0f;
    g.loras                          = loras;
    g.lora_count                     = n_loras;
    g.vae_tiling_params.enabled      = tiled;
    g.circular_x                     = circular;
    sd_image_t* images = nullptr;
    int n_images       = 0;
    if (!generate_image(sd, &g, &images, &n_images) || n_images < 1) {
        free_sd_images(images, n_images);
        return nullptr;
    }
    return images;
}

void free_image(sd_image_t* img) {
    free_sd_images(img, img ? 1 : 0);
}

void test_pipeline(const std::string& dir) {
    sd_ctx_params_t p = sdxs_params(dir);
    sd_ctx_t* sd      = new_sd_ctx(&p);
    CHECK(sd != nullptr);
    if (sd) {
        sd_image_t* coreml = generate(sd, nullptr, 0, false);
        sd_image_t* tiled  = generate(sd, nullptr, 0, true);
        CHECK(coreml && tiled);
        if (coreml && tiled) {
            size_t n   = (size_t)coreml->width * coreml->height * coreml->channel;
            double mse = 0;
            for (size_t i = 0; i < n; i++) {
                double d = (double)coreml->data[i] - tiled->data[i];
                mse += d * d;
            }
            double psnr = 10 * std::log10(255.0 * 255.0 / std::fmax(mse / n, 1e-12));
            printf("  CoreML vs tiled ggml tiny decoder: PSNR %.1f dB\n", psnr);
            CHECK(psnr > 25.0);
        }
        free_image(coreml);
        free_image(tiled);

        // Circular padding cannot be applied to the fixed CoreML UNet graph.
        g_log.clear();
        sd_image_t* circular = generate(sd, nullptr, 0, false, true);
        CHECK(circular == nullptr);
        CHECK(log_has("circular padding"));
        free_image(circular);
        free_sd_ctx(sd);
    }

    // A LoRA that changes the UNet is rejected in both apply modes.
    std::string lora_path = write_unet_lora(std::string(getenv("TMPDIR") ? getenv("TMPDIR") : "/tmp") + "/sd_coreml_test_lora.safetensors");
    for (lora_apply_mode_t mode : {LORA_APPLY_IMMEDIATELY, LORA_APPLY_AT_RUNTIME}) {
        sd_ctx_params_t p = sdxs_params(dir);
        p.lora_apply_mode = mode;
        sd_ctx_t* sd      = new_sd_ctx(&p);
        CHECK(sd != nullptr);
        if (!sd) {
            continue;
        }
        sd_lora_t lora = {false, 1.0f, lora_path.c_str()};
        g_log.clear();
        sd_image_t* img = generate(sd, &lora, 1, false);
        CHECK(img == nullptr);
        CHECK(log_has("not supported with the CoreML UNet"));
        free_image(img);
        free_sd_ctx(sd);
    }
    remove(lora_path.c_str());
}

uint64_t fit_bytes(const sd_ctx_params_t& params, const sd_img_gen_params_t& request) {
    sd_fit_workload_t workload;
    sd_fit_workload_init(&workload);
    workload.image_gen_params = &request;
    sd_fit_result_t result{};
    g_log.clear();
    const auto status = sd_fit_params(&params, &workload, &result);
    CHECK(status != SD_FIT_ERROR);
    uint64_t total = 0;
    for (int i = 0; i < result.device_count; ++i)
        total += result.devices[i].used_bytes;
    sd_fit_result_free(&result);
    CHECK(total > 0);
    return total;
}

void test_flux_fit(const std::string& dir) {
    const auto dit     = dir + "/flux-2-klein-4b.safetensors";
    const auto encoder = dir + "/qwen_3_4b.safetensors";
    const auto vae     = dir + "/flux2-vae.safetensors";
    const auto tae     = dir + "/taef2.safetensors";
    const auto ml_dit  = dir + "/flux2-denoiser-512.mlmodelc-set";
    const auto ml_te   = dir + "/flux2-text-encoder.mlmodelc-set";
    const auto ml_tae  = dir + "/taef2_decoder_512.mlmodelc";
    sd_ctx_params_t ggml;
    sd_ctx_params_init(&ggml);
    ggml.diffusion_model_path = dit.c_str();
    ggml.llm_path             = encoder.c_str();
    ggml.vae_path             = vae.c_str();
    ggml.taesd_path           = tae.c_str();
    ggml.diffusion_flash_attn = true;
    ggml.enable_mmap          = true;
    auto coreml = ggml;
    coreml.coreml_diffusion_path   = ml_dit.c_str();
    coreml.coreml_te_path          = ml_te.c_str();
    coreml.coreml_tae_decoder_path = ml_tae.c_str();

    sd_img_gen_params_t request;
    sd_img_gen_params_init(&request);
    request.prompt = "a ginger cat on a bench";
    request.width  = 512;
    request.height = 512;
    request.sample_params.guidance.txt_cfg = 1;
    request.sample_params.guidance.img_cfg = 1;
    request.sample_params.sample_method    = EULER_SAMPLE_METHOD;
    fit_bytes(coreml, request);
    CHECK(log_has("FLUX.2 fit selected Core ML"));

    auto denoiser_only = ggml;
    denoiser_only.coreml_diffusion_path = ml_dit.c_str();
    const auto check_fallback = [&] {
        const auto expected = fit_bytes(ggml, request);
        CHECK(fit_bytes(denoiser_only, request) == expected);
        CHECK(fit_bytes(coreml, request) == expected);
        CHECK(log_has("FLUX.2 fit selected the GGML fallback"));
    };
    request.width = 640;
    check_fallback();

    std::vector<uint8_t> pixels(512 * 512 * 3, 127);
    sd_image_t refs[] = {{512, 512, 3, pixels.data()}, {512, 512, 3, pixels.data()}};
    request.width            = 512;
    request.ref_images       = refs;
    request.ref_images_count = 2;
    check_fallback();
}

}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        fprintf(stderr, "usage: %s FIXTURE_DIR (from tests/coreml/make_fixtures.py)\n", argv[0]);
        return 2;
    }
    sd_set_log_callback(log_cb, nullptr);
    const std::string dir = argv[1];
    const std::vector<std::pair<const char*, std::function<void()>>> tests = {
        {"unet variants", [&] { test_unet_variants(dir); }},
        {"unet shape rejection", [&] { test_unet_shape_rejection(dir); }},
        {"prediction metadata", [&] { test_prediction_metadata(dir); }},
        {"batched cfg", [&] { test_cfg_batch(dir); }},
        {"vector conditioning (SDXL)", [&] { test_unet_vector_conditioning(dir); }},
        {"chunks", [&] { test_unet_chunks(dir); }},
        {"tae", [&] { test_tae(dir); }},
        {"flux", [&] { test_flux(dir); }},
        {"qwen image 2.1", [&] { test_qwen(dir); }},
        {"qwen image 2.1 prefix", [&] { test_qwen_joint(dir); }},
    };
    for (auto& [name, fn] : tests) {
        printf("%s\n", name);
        fn();
    }
    if (const char* flux = getenv("SD_TEST_FLUX2_DIR")) {
        printf("FLUX.2 memory fit (SD_TEST_FLUX2_DIR=%s)\n", flux);
        test_flux_fit(flux);
    }
    if (const char* sdxs = getenv("SD_TEST_SDXS_DIR")) {
        printf("pipeline (SD_TEST_SDXS_DIR=%s)\n", sdxs);
        test_pipeline(sdxs);
    } else {
        printf("pipeline: skipped (set SD_TEST_SDXS_DIR to the SDXS artifacts to run it)\n");
    }
    printf(g_failures ? "FAILED: %d checks\n" : "all tests passed\n", g_failures);
    return g_failures ? 1 : 0;
}
