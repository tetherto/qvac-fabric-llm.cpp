// QVAC-23075: loader validation for the idefics3-family preprocessing metadata. The sizing rule
// divides by clip.vision.image_size and caps with clip.vision.preproc_image_size, and neither
// degrades gracefully: a zero image_size reaches a GGML_ASSERT at the first image, which aborts
// the process instead of failing the request, and a zero cap makes the refined size {0,0}, so
// the grid is empty and the model silently receives the overview alone. mtmd_model_load has to reject
// both while the file is still loading, where it is reportable.
//
// The fixtures are written here rather than committed: each is a metadata-only mmproj, which is
// enough because the check runs after load_hparams and before load_tensors. A file that passes
// validation therefore still fails, on a missing tensor, and that difference in the message is
// what tells the two apart.

#include "mtmd-model.h"
#include "mtmd-impl.h"
#include "mtmd.h"
#include "ggml-alloc.h"
#include "gguf.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <string>

static int g_failures = 0;
static std::string g_log;

static void capture_log(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_log += text;
}

struct fixture_params {
    int image_size;
    int preproc_image_size;
    bool no_upscale;
    // Defaults describe the shipped VisionPsy shape; the cases below vary one thing at a time.
    const char * proj_type = "visionpsy";
    bool write_preproc_image_size = true;
    int override_no_upscale = -1; // what the caller passes in mtmd_model_params
    int spatial_merge_size = 2;
    int image_min_pixels = 4096;
    int image_max_pixels = 262144;
    int memory_norm_elements = 0;
};

// Memory fixtures include a tiny encoder; preprocessing fixtures need only metadata.
static std::string write_fixture(const char * name, const fixture_params & p, size_t * weight_bytes = nullptr) {
    std::string path = std::string("test-clip-preproc-") + name + ".gguf";

    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "clip");
    gguf_set_val_str(ctx, KEY_NAME, "VisionPsyNano");
    gguf_set_val_bool(ctx, KEY_HAS_VISION_ENC, true);
    gguf_set_val_str(ctx, KEY_PROJ_TYPE, p.proj_type);

    const bool memory_fixture = p.memory_norm_elements > 0;
    gguf_set_val_u32(ctx, "clip.vision.embedding_length", memory_fixture ? 32 : 960);
    gguf_set_val_u32(ctx, "clip.vision.projection_dim", memory_fixture ? 32 : 960);
    gguf_set_val_u32(ctx, "clip.vision.feed_forward_length", memory_fixture ? 64 : 2560);
    gguf_set_val_u32(ctx, "clip.vision.block_count", memory_fixture ? 1 : 12);
    gguf_set_val_u32(ctx, "clip.vision.attention.head_count", memory_fixture ? 1 : 12);
    gguf_set_val_f32(ctx, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32(ctx, KEY_PATCH_SIZE, 16);
    gguf_set_val_u32(ctx, KEY_PROJ_SCALE_FACTOR, memory_fixture ? 1 : 4);

    gguf_set_val_u32(ctx, KEY_IMAGE_SIZE, (uint32_t) p.image_size);
    if (p.write_preproc_image_size) {
        gguf_set_val_u32(ctx, KEY_PREPROC_IMAGE_SIZE, (uint32_t) p.preproc_image_size);
    }
    gguf_set_val_bool(ctx, KEY_PREPROC_NO_UPSCALE, p.no_upscale);
    if (std::string(p.proj_type) == "glm5v") {
        gguf_set_val_u32(ctx, KEY_SPATIAL_MERGE_SIZE, (uint32_t) p.spatial_merge_size);
        gguf_set_val_f32(ctx, KEY_SWIGLU_CLAMP, 8.0f);
        gguf_set_val_u32(ctx, KEY_IMAGE_MIN_PIXELS, (uint32_t) p.image_min_pixels);
        gguf_set_val_u32(ctx, KEY_IMAGE_MAX_PIXELS, (uint32_t) p.image_max_pixels);
    }

    const float mean_std[3] = { 0.0f, 0.0f, 0.0f };
    gguf_set_arr_data(ctx, KEY_IMAGE_MEAN, GGUF_TYPE_FLOAT32, mean_std, 3);
    const float std_one[3] = { 1.0f, 1.0f, 1.0f };
    gguf_set_arr_data(ctx, KEY_IMAGE_STD, GGUF_TYPE_FLOAT32, std_one, 3);

    ggml_context * tensors = nullptr;
    if (memory_fixture) {
        ggml_init_params tp = {2 * 1024 * 1024, nullptr, false};
        tensors = ggml_init(tp);
        auto tensor = [&](const char * tn, std::initializer_list<int64_t> dims) {
            ggml_tensor * t = ggml_new_tensor(tensors, GGML_TYPE_F32, (int) dims.size(), dims.begin());
            ggml_set_name(t, tn);
            std::memset(t->data, 0, ggml_nbytes(t));
            gguf_add_tensor(ctx, t);
        };
        tensor("v.patch_embd.weight", {16, 16, 3, 32});
        tensor("v.position_embd.weight", {32, 1});
        tensor("v.blk.0.attn_q.weight", {32, 32});
        tensor("v.blk.0.attn_k.weight", {32, 32});
        tensor("v.blk.0.attn_v.weight", {32, 32});
        tensor("v.blk.0.attn_out.weight", {32, 32});
        tensor("v.blk.0.ln1.weight", {32});
        tensor("v.blk.0.ln2.weight", {32});
        tensor("v.blk.0.ffn_up.weight", {32, 64});
        tensor("v.blk.0.ffn_down.weight", {64, 32});
        tensor("mm.model.fc.weight", {32, 32});
        tensor("v.norm_embd.weight", {p.memory_norm_elements});

        ggml_init_params ap = {32 * ggml_tensor_overhead(), nullptr, true};
        ggml_context * allocated = ggml_init(ap);
        for (ggml_tensor * t = ggml_get_first_tensor(tensors); t; t = ggml_get_next_tensor(tensors, t)) {
            ggml_dup_tensor(allocated, t);
        }
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        ggml_backend_buffer_t control = ggml_backend_alloc_ctx_tensors_from_buft(allocated, ggml_backend_dev_buffer_type(cpu));
        *weight_bytes = ggml_backend_buffer_get_size(control);
        ggml_backend_buffer_free(control);
        ggml_free(allocated);
    }
    gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
    ggml_free(tensors);
    return path;
}

static void expect_weight_buffers(int norm_elements, bool no_alloc) {
    fixture_params p = {16, 16, false};
    p.proj_type = "idefics3";
    p.memory_norm_elements = norm_elements;
    size_t expected = 0;
    const std::string path = write_fixture("memory", p, &expected);
    mtmd_model_params mp;
    mp.no_alloc = no_alloc;
    mp.image_no_upscale = -1;
    mp.image_tile_mode = MTMD_IMAGE_TILE_MODE_SEQUENTIAL;
    size_t actual = 0;
    bool cpu_owner = false;
    bool null_owner = false;
    try {
        ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        mtmd_models res = mtmd_model_load(path.c_str(), mp, ggml_backend_dev_buffer_type(cpu));
        if (res.v) {
            for (const auto & entry : res.v->mem_weights) {
                actual += entry.second;
                cpu_owner |= entry.first == cpu;
                null_owner |= entry.first == nullptr;
            }
        }
    } catch (const std::exception & e) {
        std::printf("memory norm=%d no_alloc=%d: load failed: %s\n", norm_elements, no_alloc, e.what());
    }
    std::remove(path.c_str());
    if (actual != expected || actual == 0 || !cpu_owner || null_owner) {
        std::printf("FAIL memory norm=%d no_alloc=%d: expected CPU allocated buffers %zu, reported %zu, cpu_owner=%d, null_owner=%d\n", norm_elements, no_alloc, expected, actual, cpu_owner, null_owner);
        g_failures++;
    } else {
        std::printf("ok   memory norm=%d no_alloc=%d: allocated buffers %zu\n", norm_elements, no_alloc, actual);
    }
}

// Loads the fixture and returns everything the loader logged.
static std::string try_load(const char * name, const fixture_params & p) {
    const std::string path = write_fixture(name, p);

    mtmd_model_params mp;
    mp.no_alloc = true;
    mp.image_no_upscale = p.override_no_upscale;
    mp.image_tile_mode = MTMD_IMAGE_TILE_MODE_SEQUENTIAL;

    g_log.clear();
    mtmd_log_set(capture_log, nullptr);
    // mtmd_model_load throws where clip_init logged the error and returned a null context
    try {
        mtmd_models res = mtmd_model_load(path.c_str(), mp,
            ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)));
        if (res.v) {
            std::printf("FAIL %s: a metadata-only mmproj must not load\n", name);
            g_failures++;
        }
    } catch (const std::exception & e) {
        g_log += e.what();
    }
    mtmd_log_set(nullptr, nullptr);
    std::remove(path.c_str());
    return g_log;
}

static void expect_rejected(const char * name, const fixture_params & p, const char * needle) {
    const std::string log = try_load(name, p);
    if (log.find(needle) == std::string::npos) {
        std::printf("FAIL %s: expected the load to complain about '%s'\nlog was:\n%s\n",
                    name, needle, log.c_str());
        g_failures++;
        return;
    }
    std::printf("ok   %s: rejected at load with '%s'\n", name, needle);
}

static void expect_passes_validation(const char * name, const fixture_params & p) {
    const std::string log = try_load(name, p);
    // It still fails, on the tensors this fixture does not carry. What must not appear is our
    // own complaint about the sizing metadata.
    if (log.find("slices by image_size") != std::string::npos ||
        log.find("preproc_no_upscale needs") != std::string::npos ||
        log.find("must be a multiple of image_size") != std::string::npos ||
        log.find("over the limit of") != std::string::npos) {
        std::printf("FAIL %s: valid metadata was rejected by the sizing check\nlog was:\n%s\n",
                    name, log.c_str());
        g_failures++;
        return;
    }
    // And it has to fail for the right reason: reaching load_tensors is what proves the check
    // ran and let it through, rather than something earlier stopping the load first.
    if (log.find("unable to find tensor") == std::string::npos) {
        std::printf("FAIL %s: the load stopped before load_tensors, so the check was never reached\nlog was:\n%s\n",
                    name, log.c_str());
        g_failures++;
        return;
    }
    std::printf("ok   %s: passed the sizing check and failed later, on tensors\n", name);
}

static void expect_invalid_cohere_heads(uint32_t width, uint32_t heads, const char * expected) {
    const char * path = "test-cohere-invalid-heads.gguf";
    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "clip");
    gguf_set_val_bool(ctx, KEY_HAS_AUDIO_ENC, true);
    gguf_set_val_str(ctx, KEY_PROJ_TYPE, "cohere_asr_v2");
    gguf_set_val_u32(ctx, "clip.audio.embedding_length", width);
    gguf_set_val_u32(ctx, "clip.audio.attention.head_count", heads);
    gguf_set_val_u32(ctx, "clip.audio.feed_forward_length", 4096);
    gguf_set_val_u32(ctx, "clip.audio.block_count", 1);
    gguf_set_val_u32(ctx, "clip.audio.projection_dim", 1024);
    gguf_set_val_f32(ctx, "clip.audio.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32(ctx, KEY_A_NUM_MEL_BINS, 128);
    gguf_set_val_u32(ctx, KEY_AUDIO_SUBSMPL_FACTOR, 8);
    gguf_set_val_u32(ctx, KEY_A_CONV_KERNEL_SIZE, 9);
    ggml_context * tensors = ggml_init({64 * 1024, nullptr, false});
    for (const char * name : {"a.blk.0.attn_q.weight", "a.blk.0.attn_k.weight",
                              "a.blk.0.attn_v.weight", "a.blk.0.attn_out.weight"}) {
        auto * projection = ggml_new_tensor_2d(tensors, GGML_TYPE_F32, 32, 32);
        ggml_set_name(projection, name);
        ggml_set_zero(projection);
        gguf_add_tensor(ctx, projection);
    }
    auto * norm = ggml_new_tensor_1d(tensors, GGML_TYPE_F32, 8);
    ggml_set_name(norm, "a.blk.0.attn_q_norm.weight");
    ggml_set_zero(norm);
    gguf_add_tensor(ctx, norm);
    const bool written = gguf_write_to_file(ctx, path, false);
    ggml_free(tensors);
    gguf_free(ctx);
    if (!written) {
        ++g_failures;
        return;
    }

    std::string error;
    try {
        mtmd_model_params params{};
        params.no_alloc = true;
        auto cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
        mtmd_model_load(path, params, ggml_backend_dev_buffer_type(cpu));
    } catch (const std::exception & e) {
        error = e.what();
    }
    std::remove(path);
    if (error.find(expected) == std::string::npos) {
        std::printf("FAIL Cohere width=%u heads=%u: expected %s, got %s\n", width, heads, expected, error.c_str());
        ++g_failures;
    }
}

int main() {
    expect_invalid_cohere_heads(32, 8, "invalid Cohere attention norm width");
    expect_invalid_cohere_heads(64, 8, "invalid Cohere attention projection");
    expect_invalid_cohere_heads(1024, 0, "invalid Cohere attention geometry");
    expect_invalid_cohere_heads(0, 16, "invalid Cohere attention geometry");
    expect_invalid_cohere_heads(1024, 3, "invalid Cohere attention geometry");
    expect_invalid_cohere_heads(1008, 16, "Cohere RoPE requires even head width");
    for (bool no_alloc : {true, false}) {
        expect_weight_buffers(1, no_alloc);
        expect_weight_buffers(2, no_alloc);
    }
    // GLM5V uses the common n_merge validation before its image preprocessor can divide by it.
    {
        fixture_params p = { 512, 2048, false };
        p.proj_type = "glm5v";
        expect_passes_validation("glm5v-valid", p);
        p.spatial_merge_size = 0;
        expect_rejected("glm5v-zero-merge", p, "n_merge (0)");
        p.spatial_merge_size = 2;
        p.image_min_pixels = 0;
        expect_rejected("glm5v-zero-min-pixels", p, "GLM5V image_min_pixels");
        p.image_min_pixels = 4096;
        p.image_max_pixels = 0;
        expect_rejected("glm5v-zero-max-pixels", p, "GLM5V image_min_pixels");
    }

    // The shipped shape: 512 slices, 2048 cap. Both variants must get past validation.
    expect_passes_validation("valid-base",  { 512, 2048, false });
    expect_passes_validation("valid-flash", { 512, 2048, true });

    // A cap of exactly one slice is legal, every image becomes a single slice.
    expect_passes_validation("cap-equals-slice", { 512, 512, true });

    // Exactly at the slice limit, 16x16. The bound is on the implied grid, not on pixels, so this
    // is the largest cap the rule accepts at a 512 slice size.
    expect_passes_validation("cap-at-tile-limit", { 512, 512 * 16, false });

    // idefics3 with both keys present is the same shape and must stay loadable.
    {
        fixture_params p = { 512, 2048, false };
        p.proj_type = "idefics3";
        expect_passes_validation("valid-idefics3", p);
    }

    // Zero image_size: the divide and the GGML_ASSERT case. Rejected with the flag off too,
    // which is the half that only applied under no-upscale before.
    expect_rejected("zero-image-size-base",  { 0, 2048, false }, "slices by image_size");
    expect_rejected("zero-image-size-flash", { 0, 2048, true },  "slices by image_size");

    // Zero cap: the silent one. Refined size {0,0}, empty grid, overview only.
    expect_rejected("zero-cap-base",  { 512, 0, false }, "slices by image_size");
    expect_rejected("zero-cap-flash", { 512, 0, true },  "slices by image_size");

    // Cap below one slice: std::clamp(val, lo, hi) with lo > hi, undefined behaviour rather
    // than a bad size. Only reachable on the no-upscale path, which is the only one that clamps.
    expect_rejected("cap-below-slice", { 512, 256, true }, "preproc_no_upscale needs");

    // A cap that is not a whole number of slices lands the refined long side off-grid, so the
    // slicing loop emits a ragged trailing slice the reference splitter never produces.
    expect_rejected("cap-not-multiple-base",  { 512, 2100, false }, "must be a multiple of image_size");
    expect_rejected("cap-not-multiple-flash", { 512, 2100, true },  "must be a multiple of image_size");

    // The upper bound. Both sizing rules upscale to the cap, so the cap alone decides how many
    // slices an image becomes, and a GGUF u32 can ask for far more than the encoder can hold.
    // 512*195 is a 195x195 grid, 38025 slices, tens of GB of tiles.
    expect_rejected("cap-implies-too-many-slices", { 512, 512 * 195, false }, "over the limit of");
    // One slice row past the limit, 17x17 against a 256 ceiling.
    expect_rejected("cap-just-over-tile-limit", { 512, 512 * 17, true }, "over the limit of");

    // idefics3 runs the same rule, so zero image_size aborts there too and has to be rejected as
    // well. The cap is the only half that differs, below.
    {
        fixture_params p = { 0, 2048, false };
        p.proj_type = "idefics3";
        expect_rejected("zero-image-size-idefics3", p, "slices by image_size");
    }
    {
        fixture_params p = { 0, 2048, true };
        p.proj_type = "idefics3";
        expect_rejected("zero-image-size-idefics3-flash", p, "slices by image_size");
    }

    // idefics3 keeps loading without the cap key, because the shipped
    // ggml-org/SmolVLM-500M-Instruct-GGUF mmproj has none. It is overview-only in that state, so
    // the loader has to say so instead of either throwing or staying quiet.
    {
        fixture_params p = { 512, 0, false };
        p.proj_type = "idefics3";
        p.write_preproc_image_size = false;
        const std::string log = try_load("idefics3-no-cap", p);
        const bool warned = log.find("encoded as the overview alone") != std::string::npos;
        const bool reached_tensors = log.find("unable to find tensor") != std::string::npos;
        if (!warned || !reached_tensors) {
            std::printf("FAIL idefics3-no-cap: warned=%d reached_tensors=%d\nlog was:\n%s\n",
                        (int) warned, (int) reached_tensors, log.c_str());
            g_failures++;
        } else {
            std::printf("ok   idefics3-no-cap: warns that slicing is off and still loads\n");
        }
    }

    // The warning above is the whole story for that fixture: nothing may throw after it. The cap
    // is 0, so every later invariant would fail if it were still checked, and the flag makes the
    // one that used to be checked unconditionally apply. Overview-only has to stay loadable.
    {
        fixture_params p = { 512, 0, false };
        p.proj_type = "idefics3";
        p.write_preproc_image_size = false;
        p.override_no_upscale = 1;
        const std::string log = try_load("idefics3-no-cap-flag-on", p);
        const bool warned = log.find("encoded as the overview alone") != std::string::npos;
        const bool threw = log.find("preproc_no_upscale needs") != std::string::npos ||
                           log.find("must be a multiple of image_size") != std::string::npos;
        const bool reached_tensors = log.find("unable to find tensor") != std::string::npos;
        if (!warned || threw || !reached_tensors) {
            std::printf("FAIL idefics3-no-cap-flag-on: warned=%d threw=%d reached_tensors=%d\nlog was:\n%s\n",
                        (int) warned, (int) threw, (int) reached_tensors, log.c_str());
            g_failures++;
        } else {
            std::printf("ok   idefics3-no-cap-flag-on: warns once and does not then throw\n");
        }
    }

    // idefics3 reads the GGUF key, not just the flag. Observable only through a rule that the flag
    // gates: a cap below one slice is rejected iff no-upscale actually took effect, so this fixture
    // loading fine would mean the key was ignored.
    {
        fixture_params p = { 512, 256, true };
        p.proj_type = "idefics3";
        expect_rejected("idefics3-gguf-no-upscale-honoured", p, "preproc_no_upscale needs");
    }

    // The caller override. -1 keeps the GGUF value, 0 and 1 are both explicit, and turning it
    // off against a GGUF that turned it on is called out, since that is what a zero-initialized
    // params struct passes.
    {
        fixture_params p = { 512, 2048, true };
        p.override_no_upscale = 0;
        const std::string log = try_load("override-off-against-gguf-on", p);
        if (log.find("overrides clip.vision.preproc_no_upscale=true") == std::string::npos ||
            log.find("preproc_no_upscale: 0 (custom value)") == std::string::npos) {
            std::printf("FAIL override-off-against-gguf-on: expected the override to be announced\nlog was:\n%s\n",
                        log.c_str());
            g_failures++;
        } else {
            std::printf("ok   override-off-against-gguf-on: announced and applied\n");
        }
    }

    {
        fixture_params p = { 512, 2048, false };
        p.override_no_upscale = 1;
        const std::string log = try_load("override-on-against-gguf-off", p);
        if (log.find("preproc_no_upscale: 1 (custom value)") == std::string::npos) {
            std::printf("FAIL override-on-against-gguf-off: expected the override to apply\nlog was:\n%s\n",
                        log.c_str());
            g_failures++;
        } else {
            std::printf("ok   override-on-against-gguf-off: applied\n");
        }
    }

    {
        fixture_params p = { 512, 2048, true };
        p.override_no_upscale = -1;
        const std::string log = try_load("override-unset-keeps-gguf", p);
        if (log.find("(custom value)") != std::string::npos) {
            std::printf("FAIL override-unset-keeps-gguf: -1 must not count as an override\nlog was:\n%s\n",
                        log.c_str());
            g_failures++;
        } else {
            std::printf("ok   override-unset-keeps-gguf: the GGUF value stands\n");
        }
    }

    // A projector that does not use the flag says so rather than silently accepting it.
    {
        fixture_params p = { 512, 2048, false };
        p.proj_type = "gemma3";
        p.write_preproc_image_size = false;
        p.override_no_upscale = 1;
        const std::string log = try_load("override-on-non-idefics3", p);
        if (log.find("only affects idefics3-style preprocessing") == std::string::npos) {
            std::printf("FAIL override-on-non-idefics3: expected the ignore warning\nlog was:\n%s\n",
                        log.c_str());
            g_failures++;
        } else {
            std::printf("ok   override-on-non-idefics3: ignored with a warning\n");
        }
    }

    if (g_failures) {
        std::printf("\n%d FAILURE(S)\n", g_failures);
        return 1;
    }
    std::printf("\npreprocessing metadata is validated at load\n");
    return 0;
}
