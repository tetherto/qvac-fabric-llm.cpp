// The warmup image size of a Qwen3VL projector. The warmup reserves the compute buffers, and
// mtmd_get_memory_usage reports the memory from it, so it has to be the largest image the
// encoder will run. Tiled modes encode image_size tiles. With tiling disabled the whole image
// is encoded at up to image_max_pixels, so a caller's image_max_tokens bound is the size to
// warm up at; without one the warmup stays at the tile size.
//
// The fixtures are metadata-only mmprojs written here: the loader logs the vision hparams,
// warmup_image_size among them, before it fails on the first missing tensor.

#include "mtmd-model.h"
#include "mtmd-impl.h"
#include "mtmd.h"
#include "gguf.h"

#include <cstdio>
#include <string>

static int g_failures = 0;
static std::string g_log;

static void capture_log(enum ggml_log_level level, const char * text, void * user_data) {
    (void) level;
    (void) user_data;
    g_log += text;
}

static std::string write_fixture() {
    const std::string path = "test-mtmd-warmup-size.gguf";
    gguf_context * ctx = gguf_init_empty();
    gguf_set_val_str(ctx, "general.architecture", "clip");
    gguf_set_val_str(ctx, KEY_NAME, "Qwen3VLNano");
    gguf_set_val_bool(ctx, KEY_HAS_VISION_ENC, true);
    gguf_set_val_str(ctx, KEY_PROJ_TYPE, "qwen3vl_merger");
    gguf_set_val_u32(ctx, "clip.vision.embedding_length", 32);
    gguf_set_val_u32(ctx, "clip.vision.projection_dim", 32);
    gguf_set_val_u32(ctx, "clip.vision.feed_forward_length", 64);
    gguf_set_val_u32(ctx, "clip.vision.block_count", 1);
    gguf_set_val_u32(ctx, "clip.vision.attention.head_count", 1);
    gguf_set_val_f32(ctx, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32(ctx, KEY_PATCH_SIZE, 16);
    gguf_set_val_u32(ctx, KEY_IMAGE_SIZE, 768);
    gguf_set_val_u32(ctx, KEY_SPATIAL_MERGE_SIZE, 2);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(ctx, KEY_IMAGE_MEAN, GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(ctx, KEY_IMAGE_STD, GGUF_TYPE_FLOAT32, mean, 3);
    gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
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

int main() {
    const std::string path = write_fixture();
    // Tiles: always the tile size, whatever the bound.
    expect_warmup(path, "sequential", MTMD_IMAGE_TILE_MODE_SEQUENTIAL, -1, 768);
    expect_warmup(path, "sequential-bounded", MTMD_IMAGE_TILE_MODE_SEQUENTIAL, 1024, 768);
    expect_warmup(path, "batched-bounded", MTMD_IMAGE_TILE_MODE_BATCHED, 1024, 768);
    // No tiles: the caller's bound, 1024 tokens of 32x32 pixels.
    expect_warmup(path, "disabled-bounded", MTMD_IMAGE_TILE_MODE_DISABLED, 1024, 1024);
    // A bound that is not a square: the largest square of whole merged patches inside it.
    expect_warmup(path, "disabled-oblong", MTMD_IMAGE_TILE_MODE_DISABLED, 1000, 992);
    // The smallest bound the model takes, 8 tokens: a 64x64 square of 4.
    expect_warmup(path, "disabled-smallest", MTMD_IMAGE_TILE_MODE_DISABLED, 8, 64);
    // No bound: the tile size, not the model's 4096-token limit.
    expect_warmup(path, "disabled-unbounded", MTMD_IMAGE_TILE_MODE_DISABLED, -1, 768);
    std::remove(path.c_str());
    return g_failures == 0 ? 0 : 1;
}
