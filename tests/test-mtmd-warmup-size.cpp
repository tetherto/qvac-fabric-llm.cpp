// The warmup image size of the Qwen-VL projectors. The warmup reserves the compute buffers, and
// mtmd_get_memory_usage reports the memory from it, so with flash attention set to on or off it
// has to hold the largest image the encoder will run. (Under AUTO the warmup reserves with flash
// attention on, while a small image on some GPUs may then run without it; that is out of scope.)
// Qwen2VL, Qwen2.5VL and Ling3VL encode the whole image at up to image_max_pixels, and so does
// Qwen3VL with tiling disabled. Tiled Qwen3VL encodes image_size tiles, and the whole image when
// it fits no grid of tiles. The caller's image_max_tokens bound, or the default one, is therefore
// the size to warm up at, and at least the tile size when tiled.
//
// The size checks use a metadata-only mmproj written here: the loader logs the vision hparams,
// warmup_image_size among them, before it fails on the first missing tensor. The capacity
// checks use a tiny Qwen3VL mmproj with weights: after the warmup, reserving the graph of an
// image the encoder runs within the bound, in another shape, must not grow the compute buffers.

#include "llama-cpp.h"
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
static const int ALIGN  = PATCH * MERGE; // pixels per merged token side
static const int DEFAULT_SIDE = 46;       // the default bound is 46x46 tokens

static void set_hparams(gguf_context * ctx, const char * proj_type = "qwen3vl_merger", int patch = PATCH) {
    gguf_set_val_str(ctx, "general.architecture", "clip");
    gguf_set_val_str(ctx, KEY_NAME, "Qwen3VLNano");
    gguf_set_val_bool(ctx, KEY_HAS_VISION_ENC, true);
    gguf_set_val_str(ctx, KEY_PROJ_TYPE, proj_type);
    gguf_set_val_u32(ctx, "clip.vision.embedding_length", N_EMBD);
    gguf_set_val_u32(ctx, "clip.vision.projection_dim", N_EMBD);
    gguf_set_val_u32(ctx, "clip.vision.feed_forward_length", N_FF);
    gguf_set_val_u32(ctx, "clip.vision.block_count", 1);
    gguf_set_val_u32(ctx, "clip.vision.attention.head_count", 1);
    gguf_set_val_f32(ctx, "clip.vision.attention.layer_norm_epsilon", 1e-6f);
    gguf_set_val_u32(ctx, KEY_PATCH_SIZE, patch);
    gguf_set_val_u32(ctx, KEY_IMAGE_SIZE, TILE);
    gguf_set_val_u32(ctx, KEY_SPATIAL_MERGE_SIZE, MERGE);
    const float mean[3] = { 0.5f, 0.5f, 0.5f };
    gguf_set_arr_data(ctx, KEY_IMAGE_MEAN, GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_arr_data(ctx, KEY_IMAGE_STD, GGUF_TYPE_FLOAT32, mean, 3);
    gguf_set_val_u32(ctx, KEY_WIN_ATTN_PATTERN, 8); // read by Qwen2.5VL only
}

static std::string write_fixture(const char * proj_type = "qwen3vl_merger", int patch = PATCH) {
    const std::string path = "test-mtmd-warmup-size.gguf";
    gguf_context * ctx = gguf_init_empty();
    set_hparams(ctx, proj_type, patch);
    gguf_write_to_file(ctx, path.c_str(), false);
    gguf_free(ctx);
    return path;
}

// The tensors the Qwen3VL graph reads, at the fixture's sizes, filled with small values.
static std::string write_weighted_fixture(const std::string & path = "test-mtmd-warmup-size-weighted.gguf") {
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

static void expect_rejected(const std::string & path, const char * name, int image_max_tokens, const char * error) {
    const std::string log = load(path, MTMD_IMAGE_TILE_MODE_DISABLED, image_max_tokens);
    if (log.find(error) == std::string::npos) {
        std::printf("FAIL %s: expected '%s' in the log\nlog was:\n%s\n", name, error, log.c_str());
        g_failures++;
        return;
    }
    std::printf("ok   %s: rejected\n", name);
}

// Warms the weighted fixture up, then reserves the graph of a width x height image: the compute
// buffers the warmup reserved must already hold it.
static void expect_fits(mtmd_models & models, mtmd_flash_attn_type flash_attn, const char * name, mtmd_image_size size) {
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

static mtmd_models load_weighted(const std::string & path, int tile_mode, int image_min_tokens, int image_max_tokens) {
    mtmd_model_params mp;
    mp.image_tile_mode = tile_mode;
    mp.image_min_tokens = image_min_tokens;
    mp.image_max_tokens = image_max_tokens;
    ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    return mtmd_model_load(path.c_str(), mp, ggml_backend_dev_buffer_type(cpu));
}

// A width x height source image that the whole-image preprocessor makes `tokens` tokens of, within
// the bound, must fit the warmup.
static void expect_capacity(const std::string & path, mtmd_flash_attn_type flash_attn, int tile_mode,
        int image_min_tokens, int image_max_tokens, int width, int height, int tokens) {
    char name[160];
    std::snprintf(name, sizeof(name), "%s, %d-%d tokens, %dx%d image, flash attention %s",
        tile_mode == MTMD_IMAGE_TILE_MODE_DISABLED ? "untiled" : "sequential", image_min_tokens, image_max_tokens,
        width, height, flash_attn == MTMD_FLASH_ATTN_TYPE_ENABLED ? "on" : "off");

    mtmd_models models = load_weighted(path, tile_mode, image_min_tokens, image_max_tokens);
    if (!models.v) {
        std::printf("FAIL %s: the weighted fixture did not load\n", name);
        g_failures++;
        return;
    }

    const mtmd_image_size size =
        mtmd_image_preprocessor_dyn_size::get_target_size(models.v->hparams, { width, height });
    const int got = (size.width / ALIGN) * (size.height / ALIGN);
    if (got != tokens || got > image_max_tokens) {
        std::printf("FAIL %s: the preprocessor makes it %dx%d, %d tokens, expected %d\n", name, size.width, size.height,
            got, tokens);
        g_failures++;
        return;
    }
    expect_fits(models, flash_attn, name, size);
}

// Tiled Qwen3VL encodes TILE x TILE tiles, whatever the bound.
static void expect_tile_capacity(const std::string & path, mtmd_flash_attn_type flash_attn, int image_max_tokens) {
    char name[96];
    std::snprintf(name, sizeof(name), "sequential, %d tokens, a tile, flash attention %s", image_max_tokens,
        flash_attn == MTMD_FLASH_ATTN_TYPE_ENABLED ? "on" : "off");
    mtmd_models models = load_weighted(path, MTMD_IMAGE_TILE_MODE_SEQUENTIAL, 8, image_max_tokens);
    if (!models.v) {
        std::printf("FAIL %s: the weighted fixture did not load\n", name);
        g_failures++;
        return;
    }
    expect_fits(models, flash_attn, name, { TILE, TILE });
}

static bool check_mergeable_pair(const std::string & projector_path, const char * vocab_path, bool tiled) {
    llama_model_params model_params = llama_model_default_params();
    model_params.vocab_only = true;
    llama_model_ptr model(llama_model_load_from_file(vocab_path, model_params));
    if (!model) {
        std::fprintf(stderr, "FAIL: could not load the test vocabulary\n");
        return false;
    }

    mtmd_context_params params = mtmd_context_params_default();
    params.use_gpu = false;
    params.warmup = false;
    params.n_threads = 1;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    params.image_tile_mode = tiled ? MTMD_IMAGE_TILE_MODE_BATCHED : MTMD_IMAGE_TILE_MODE_DISABLED;
    mtmd::context_ptr ctx(mtmd_init_from_file(projector_path.c_str(), model.get(), params));
    if (!ctx) {
        std::fprintf(stderr, "FAIL: could not load the test projector\n");
        return false;
    }

    // With tiling enabled, these dimensions would give a still image two tiles.
    const int width = tiled ? 2 * TILE : 4 * ALIGN;
    const int height = tiled ? TILE : 2 * ALIGN;
    const std::vector<unsigned char> pixels((size_t) width * height * 3);
    mtmd::bitmap_ptr first(mtmd_bitmap_init(width, height, pixels.data()));
    mtmd::bitmap_ptr second(mtmd_bitmap_init(width, height, pixels.data()));
    mtmd_bitmap_set_mergeable(first.get(), true);
    mtmd_bitmap_set_mergeable(second.get(), true);

    const mtmd_input_part first_part{ nullptr, first.get() };
    const mtmd_input_part second_part{ nullptr, second.get() };
    const mtmd_input_part * parts[] = { &first_part, &second_part };
    mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    const int result = mtmd_tokenize_from_parts(ctx.get(), chunks.get(), parts, 2, false);
    if (result != 0 || mtmd_input_chunks_size(chunks.get()) != 3) {
        std::fprintf(stderr, "FAIL: expected the frame pair to tokenize as one image between two text chunks\n");
        return false;
    }

    const mtmd_input_chunk * image = mtmd_input_chunks_get(chunks.get(), 1);
    const size_t expected = (width / ALIGN) * (height / ALIGN);
    const size_t actual = mtmd_input_chunk_get_n_tokens(image);
    if (mtmd_input_chunk_get_type(image) != MTMD_INPUT_CHUNK_TYPE_IMAGE || actual != expected) {
        std::fprintf(stderr, "FAIL: expected one image grid with %zu tokens, got %zu tokens\n", expected, actual);
        return false;
    }

    if (!tiled && mtmd_encode_chunk(ctx.get(), image) != 0) {
        std::fprintf(stderr, "FAIL: could not encode the frame pair\n");
        return false;
    }
    return true;
}

int main(int argc, char ** argv) {
    ggml_backend_load_all();

    if (argc == 3) {
        const std::string mode = argv[1];
        if (mode != "untiled" && mode != "tiled") {
            std::fprintf(stderr, "FAIL: unknown test mode %s\n", argv[1]);
            return 1;
        }
        const std::string projector = write_weighted_fixture("test-mtmd-mergeable-pair-" + mode + ".gguf");
        const bool passed = check_mergeable_pair(projector, argv[2], mode == "tiled");
        std::remove(projector.c_str());
        return passed ? 0 : 1;
    }

    const int DISABLED   = MTMD_IMAGE_TILE_MODE_DISABLED;
    const int SEQUENTIAL = MTMD_IMAGE_TILE_MODE_SEQUENTIAL;
    const int BATCHED    = MTMD_IMAGE_TILE_MODE_BATCHED;

    std::string path = write_fixture();
    // Tiled: the tile size, or a larger bound, which an image that fits no grid of tiles is encoded at.
    expect_warmup(path, "sequential", SEQUENTIAL, -1, DEFAULT_SIDE * ALIGN);
    expect_warmup(path, "sequential-bounded", SEQUENTIAL, 1024, 32 * ALIGN);
    expect_warmup(path, "batched-bounded", BATCHED, 1024, 32 * ALIGN);
    expect_warmup(path, "sequential-512", SEQUENTIAL, 512, TILE);
    // No tiles: the caller's bound, 1024 tokens.
    expect_warmup(path, "disabled-bounded", DISABLED, 1024, 32 * ALIGN);
    // A bound that is not a square: the smallest square of whole merged patches that holds it.
    expect_warmup(path, "disabled-oblong", DISABLED, 1000, 32 * ALIGN);
    expect_warmup(path, "disabled-512", DISABLED, 512, 23 * ALIGN);
    // The smallest bound the model takes, 8 tokens: a square of 9.
    expect_warmup(path, "disabled-smallest", DISABLED, 8, 3 * ALIGN);
    // No bound: the default one, not the model's 4096-token limit.
    expect_warmup(path, "disabled-unbounded", DISABLED, -1, DEFAULT_SIDE * ALIGN);
    std::remove(path.c_str());

    // The other Qwen-VL projectors never tile: the bound in every mode.
    for (const char * proj_type : { "qwen2vl_merger", "qwen2.5vl_merger", "ling3vl" }) {
        path = write_fixture(proj_type);
        const std::string name = proj_type;
        expect_warmup(path, (name + " bounded").c_str(), SEQUENTIAL, 1024, 32 * ALIGN);
        expect_warmup(path, (name + " 512").c_str(), SEQUENTIAL, 512, 23 * ALIGN);
        expect_warmup(path, (name + " unbounded").c_str(), SEQUENTIAL, -1, DEFAULT_SIDE * ALIGN);
        std::remove(path.c_str());
    }

    // A zero patch size is rejected, not divided by.
    path = write_fixture("qwen3vl_merger", 0);
    expect_rejected(path, "zero patch size", 1024, "patch_size (0) must be positive");
    std::remove(path.c_str());

    // Images the encoder runs within the bound, in shapes other than the warmup square.
    const std::string weighted = write_weighted_fixture();
    for (mtmd_flash_attn_type flash_attn : { MTMD_FLASH_ATTN_TYPE_DISABLED, MTMD_FLASH_ATTN_TYPE_ENABLED }) {
        expect_capacity(weighted, flash_attn, DISABLED, 8, 8, 128, 64, 8);
        expect_capacity(weighted, flash_attn, DISABLED, 8, 512, 1024, 512, 512);
        expect_capacity(weighted, flash_attn, DISABLED, 8, 576, 1024, 576, 576);
        expect_capacity(weighted, flash_attn, DISABLED, 8, 1000, 1280, 800, 1000);
        expect_capacity(weighted, flash_attn, DISABLED, 8, 1024, 2048, 512, 1024);
        // min = max: a small oblong image is scaled up to the bound, not past it (53x20 = 1060 tokens
        // before rounding up was capped).
        expect_capacity(weighted, flash_attn, DISABLED, 1024, 1024, 100, 37, 52 * 19);
        // Sequential: an image that fits no grid of tiles is encoded whole, at up to the bound.
        expect_capacity(weighted, flash_attn, SEQUENTIAL, 8, 1024, 1024, 1024, 1024);
        expect_tile_capacity(weighted, flash_attn, 512);
    }
    std::remove(weighted.c_str());
    return g_failures == 0 ? 0 : 1;
}
