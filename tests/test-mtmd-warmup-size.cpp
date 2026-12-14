// The warmup image size of a Qwen3VL projector. The warmup reserves the compute buffers, and
// mtmd_get_memory_usage reports the memory from it, so it has to be the largest image the
// encoder will run. Tiled modes encode image_size tiles. With tiling disabled the whole image
// is encoded at up to image_max_pixels, so a caller's image_max_tokens bound is the size to
// warm up at; without one the warmup stays at the tile size.
//
// The size checks use a metadata-only mmproj written here: the loader logs the vision hparams,
// warmup_image_size among them, before it fails on the first missing tensor. The capacity
// checks use a tiny Qwen3VL mmproj with weights: after the warmup, reserving the graph of an
// image that fills the bound in another shape must not grow the compute buffers.

#include "mtmd-model.h"
#include "mtmd-impl.h"
#include "mtmd-image.h"
#include "mtmd-subcontext.h"
#include "mtmd.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"

#include <cstdio>
#include <map>
#include <string>
#include <vector>

static int g_failures = 0;
static std::string g_log;

static void capture_log(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_log += text;
}

static const int N_EMBD = 32;
static const int N_FF   = 64;
static const int PATCH  = 16;
static const int TILE   = 768;
static const int MERGE  = 2;

static void set_hparams(gguf_context * ctx) {
    gguf_set_val_str(ctx, "general.architecture", "clip");
    gguf_set_val_str(ctx, KEY_NAME, "Qwen3VLNano");
    gguf_set_val_bool(ctx, KEY_HAS_VISION_ENC, true);
    gguf_set_val_str(ctx, KEY_PROJ_TYPE, "qwen3vl_merger");
    gguf_set_val_u32(ctx, "clip.vision.embedding_length", N_EMBD);
    gguf_set_val_u32(ctx, "clip.vision.projection_dim", N_EMBD);
    gguf_set_val_u32(ctx, "clip.vision.feed_forward_length", N_FF);
    gguf_set_val_u32(ctx, "clip.vision.block_count", 1);
    gguf_set_val_u32(ctx, "clip.vision.attention.head_count", 1);
    gguf_set_val_f32(ctx, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32(ctx, KEY_PATCH_SIZE, PATCH);
    gguf_set_val_u32(ctx, KEY_IMAGE_SIZE, TILE);
    gguf_set_val_u32(ctx, KEY_SPATIAL_MERGE_SIZE, MERGE);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(ctx, KEY_IMAGE_MEAN, GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(ctx, KEY_IMAGE_STD, GGUF_TYPE_FLOAT32, mean, 3);
}

static std::string write_fixture() {
    const std::string path = "test-mtmd-warmup-size.gguf";
    gguf_context * ctx = gguf_init_empty();
    set_hparams(ctx);
    gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
    return path;
}

// The tensors the Qwen3VL graph reads, at the fixture's sizes, filled with small values.
static std::string write_weighted_fixture() {
    const std::string path = "test-mtmd-warmup-size-weighted.gguf";
    const int n_pos = (TILE / PATCH) * (TILE / PATCH);
    const int n_merged = N_EMBD * MERGE * MERGE;
    struct shape { std::string name; std::vector<int64_t> ne; };
    const std::vector<shape> shapes = {
        { TN_PATCH_EMBD,                 { PATCH, PATCH, 3, N_EMBD } },
        { TN_PATCH_EMBD_1,               { PATCH, PATCH, 3, N_EMBD } },
        { TN_PATCH_BIAS,                 { N_EMBD } },
        { "v.position_embd.weight",      { N_EMBD, n_pos } },
        { "v.blk.0.ln1.weight",          { N_EMBD } },
        { "v.blk.0.ln1.bias",            { N_EMBD } },
        { "v.blk.0.attn_qkv.weight",     { N_EMBD, 3 * N_EMBD } },
        { "v.blk.0.attn_qkv.bias",       { 3 * N_EMBD } },
        { "v.blk.0.attn_out.weight",     { N_EMBD, N_EMBD } },
        { "v.blk.0.attn_out.bias",       { N_EMBD } },
        { "v.blk.0.ln2.weight",          { N_EMBD } },
        { "v.blk.0.ln2.bias",            { N_EMBD } },
        { "v.blk.0.ffn_up.weight",       { N_EMBD, N_FF } },
        { "v.blk.0.ffn_up.bias",         { N_FF } },
        { "v.blk.0.ffn_down.weight",     { N_FF, N_EMBD } },
        { "v.blk.0.ffn_down.bias",       { N_EMBD } },
        { "v.post_ln.weight",            { N_EMBD } },
        { "v.post_ln.bias",              { N_EMBD } },
        { "mm.0.weight",                 { n_merged, n_merged } },
        { "mm.0.bias",                   { n_merged } },
        { "mm.2.weight",                 { n_merged, N_EMBD } },
        { "mm.2.bias",                   { N_EMBD } },
    };

    size_t bytes = 0;
    for (const auto & t : shapes) {
        size_t n = 1;
        for (int64_t d : t.ne) {
            n *= (size_t) d;
        }
        bytes += n * sizeof(float) + ggml_tensor_overhead();
    }
    ggml_init_params params = { bytes, nullptr, false };
    ggml_context * data = ggml_init(params);
    gguf_context * ctx = gguf_init_empty();
    set_hparams(ctx);
    for (const auto & t : shapes) {
        ggml_tensor * tensor = ggml_new_tensor(data, GGML_TYPE_F32, (int) t.ne.size(), t.ne.data());
        ggml_set_name(tensor, t.name.c_str());
        float * values = (float *) tensor->data;
        for (int64_t i = 0; i < ggml_nelements(tensor); i++) {
            values[i] = 0.01f * (float) ((i % 7) - 3);
        }
        gguf_add_tensor(ctx, tensor);
    }
    gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
    ggml_free(data);
    return path;
}

// Loads the fixture with the given parameters and returns everything the loader logged.
static std::string load(const std::string & path, int tile_mode, int image_max_tokens) {
    mtmd_model_params mp;
    mp.no_alloc = true;
    mp.image_tile_mode = tile_mode;
    mp.image_min_tokens = -1;
    mp.image_max_tokens = image_max_tokens;
    g_log.clear();
    mtmd_log_set(capture_log, nullptr);
    try {
        mtmd_models res = mtmd_model_load(path.c_str(), mp,
            ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)));
        if (res.v) {
            std::printf("FAIL: a metadata-only mmproj must not load\n");
            g_failures++;
        }
    } catch (const std::exception & e) {
        g_log += e.what();
    }
    mtmd_log_set(nullptr, nullptr);
    return g_log;
}

static void expect_warmup(const std::string & path, const char * name, int tile_mode, int image_max_tokens, int size) {
    const std::string log = load(path, tile_mode, image_max_tokens);
    char needle[64];
    std::snprintf(needle, sizeof(needle), "warmup_image_size:  %d\n", size);
    if (log.find(needle) == std::string::npos) {
        std::printf("FAIL %s: expected '%s' in the log\nlog was:\n%s\n", name, needle, log.c_str());
        g_failures++;
        return;
    }
    std::printf("ok   %s: warmup at %d\n", name, size);
}

// Loads the weighted fixture untiled at the given bound, warms it up, then reserves the graph of a
// width x height image, which must be what the preprocessor makes of it and fill the bound: the
// compute buffers the warmup reserved must already hold it.
static void expect_capacity(const std::string & path, mtmd_flash_attn_type flash_attn, int image_max_tokens,
        int width, int height) {
    char name[96];
    std::snprintf(name, sizeof(name), "%d tokens as %dx%d, flash attention %s", image_max_tokens, width, height,
        flash_attn == MTMD_FLASH_ATTN_TYPE_ENABLED ? "on" : "off");

    mtmd_model_params mp;
    mp.image_tile_mode = MTMD_IMAGE_TILE_MODE_DISABLED;
    mp.image_min_tokens = 8;
    mp.image_max_tokens = image_max_tokens;
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    mtmd_models models = mtmd_model_load(path.c_str(), mp, ggml_backend_dev_buffer_type(cpu));
    if (!models.v) {
        std::printf("FAIL %s: the weighted fixture did not load\n", name);
        g_failures++;
        return;
    }

    const int align = models.v->hparams.patch_size * models.v->hparams.n_merge;
    const mtmd_image_size size =
        mtmd_image_preprocessor_dyn_size::get_target_size(models.v->hparams, { width, height });
    const int tokens = (size.width / align) * (size.height / align);
    if (size.width != width || size.height != height || tokens != image_max_tokens) {
        std::printf("FAIL %s: the preprocessor makes it %dx%d, %d tokens\n", name, size.width, size.height, tokens);
        g_failures++;
        return;
    }

    mtmd_backends backends(nullptr, 1, models.v->max_nodes, nullptr, nullptr);
    mtmd_subctx_params sp;
    sp.flash_attn_type = flash_attn;
    sp.warmup = true;
    mtmd_subcontext sctx(*models.v, backends, sp);
    const std::map<ggml_backend_dev_t, size_t> reserved = backends.get_mem_compute();

    mtmd_image_f32_batch batch;
    mtmd_image_f32 img;
    img.set_size(size, false, false);
    batch.entries.push_back(img);
    sctx.warmup(batch);
    const std::map<ggml_backend_dev_t, size_t> needed = backends.get_mem_compute();

    if (needed != reserved) {
        size_t r = 0;
        size_t n = 0;
        for (const auto & [dev, bytes] : reserved) {
            r += bytes;
        }
        for (const auto & [dev, bytes] : needed) {
            n += bytes;
        }
        std::printf("FAIL %s: warmup reserved %zu bytes, the image needs %zu\n", name, r, n);
        g_failures++;
        return;
    }
    std::printf("ok   %s: fits the warmup reserve\n", name);
}

int main() {
    ggml_backend_load_all();

    const std::string path = write_fixture();
    // Tiles: always the tile size, whatever the bound.
    expect_warmup(path, "sequential", MTMD_IMAGE_TILE_MODE_SEQUENTIAL, -1, 768);
    expect_warmup(path, "sequential-bounded", MTMD_IMAGE_TILE_MODE_SEQUENTIAL, 1024, 768);
    expect_warmup(path, "batched-bounded", MTMD_IMAGE_TILE_MODE_BATCHED, 1024, 768);
    // No tiles: the caller's bound, 1024 tokens of 32x32 pixels.
    expect_warmup(path, "disabled-bounded", MTMD_IMAGE_TILE_MODE_DISABLED, 1024, 1024);
    // A bound that is not a square: the smallest square of whole merged patches that holds it.
    expect_warmup(path, "disabled-oblong", MTMD_IMAGE_TILE_MODE_DISABLED, 1000, 1024);
    expect_warmup(path, "disabled-512", MTMD_IMAGE_TILE_MODE_DISABLED, 512, 736);
    // The smallest bound the model takes, 8 tokens: a 96x96 square of 9.
    expect_warmup(path, "disabled-smallest", MTMD_IMAGE_TILE_MODE_DISABLED, 8, 96);
    // No bound: the tile size, not the model's 4096-token limit.
    expect_warmup(path, "disabled-unbounded", MTMD_IMAGE_TILE_MODE_DISABLED, -1, 768);
    std::remove(path.c_str());

    // Images that fill the bound in a shape other than the warmup square.
    const std::string weighted = write_weighted_fixture();
    for (mtmd_flash_attn_type flash_attn : { MTMD_FLASH_ATTN_TYPE_DISABLED, MTMD_FLASH_ATTN_TYPE_ENABLED }) {
        expect_capacity(weighted, flash_attn, 8, 128, 64);
        expect_capacity(weighted, flash_attn, 512, 1024, 512);
        expect_capacity(weighted, flash_attn, 576, 1024, 576);
        expect_capacity(weighted, flash_attn, 1000, 1280, 800);
        expect_capacity(weighted, flash_attn, 1024, 2048, 512);
    }
    std::remove(weighted.c_str());
    return g_failures == 0 ? 0 : 1;
}
