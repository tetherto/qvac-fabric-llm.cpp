#include "testing.h"

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "mtmd-audio.h"
#include "mtmd-subcontext.h"
#include "mtmd-helper.h"
#include "mtmd-helper-impl.h"
#include "mtmd-image.h"
#include "mtmd-internal.h"
#include "mtmd-cohere.h"
#include "models/models.h"
#include "ggml-cpp.h"
#include "gguf.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

// this test file contains:
// 1. test cases for mtmd helpers
// 2. test cases for internal mtmd components
// internal headers can be included here

struct test_registry {
    using fn_t = void (*)(testing &);

    struct entry {
        std::string name;
        fn_t fn;
    };

    static std::vector<entry> & all() {
        static std::vector<entry> entries;
        return entries;
    }

    test_registry(const char * name, fn_t fn) {
        all().push_back({ name, fn });
    }
};

#define MAKE_TEST(name)                                               \
    static void name(testing & t);                                    \
    static const test_registry test_registry_ ## name(#name, &name);  \
    static void name(testing & t)

MAKE_TEST(test_audio_alignment_across_chunks) {
    const float first_ctc[] = { 10, 0, 0, 0, 0, 10 };
    const float second_ctc[] = { 0, 10, 0 };
    float first_boundaries[9 * 2] = {};
    float second_boundaries[8 * 2] = {};
    const mtmd_audio_alignment_view chunks[] = {
        { first_ctc, first_boundaries, 2, 3, 9 },
        { second_ctc, second_boundaries, 1, 3, 8 },
    };
    const int32_t labels[] = { 0, 1 };
    const size_t word_sizes[] = { 1, 1 };
    mtmd_audio_word_span ctc[2] = {}, refined[2] = {};
    t.assert_equal("refined path", 1, mtmd_audio_alignment_decode_chunks(chunks, 2, labels, 2, word_sizes, 2, ctc, refined));
    t.assert_equal("first word start", int64_t(0), ctc[0].start_frame);
    t.assert_equal("first word end", int64_t(8), ctc[0].end_frame);
    t.assert_equal("second word uses the true chunk offset", int64_t(9), ctc[1].start_frame);
    t.assert_equal("second word end", int64_t(17), ctc[1].end_frame);
    t.assert_equal("second refined start", ctc[1].start_frame, refined[1].start_frame);
    t.assert_equal("second refined end", ctc[1].end_frame, refined[1].end_frame);

    const int32_t blank_as_label[] = { 0, 2 };
    t.assert_equal("reject explicit blank", -1,
                   mtmd_audio_alignment_decode_chunks(chunks, 2, blank_as_label, 2, word_sizes, 2, ctc, refined));
}

MAKE_TEST(test_audio_alignment_trace_budget) {
    constexpr size_t frames = 4096;
    const std::vector<float> logits(frames * 3, 0.0f);
    const std::vector<float> boundaries(frames * 8 * 2, 0.0f);
    const mtmd_audio_alignment_view chunk = { logits.data(), boundaries.data(), frames, 3, frames * 8 };
    const mtmd_audio_alignment_view chunks[] = { chunk, chunk };
    std::vector<int32_t> labels(frames);
    for (size_t i = 0; i < labels.size(); ++i) {
        labels[i] = i % 2;
    }
    const size_t count = labels.size();
    mtmd_audio_word_span ctc{}, refined{};
    t.assert_equal("combined traceback exceeds 64 MiB", -1,
                   mtmd_audio_alignment_decode_chunks(chunks, 2, labels.data(), count, &count, 1, &ctc, &refined));
    std::fill(labels.begin(), labels.end(), 0);
    t.assert_equal("repeated labels require double steps", -1,
                   mtmd_audio_alignment_decode(chunk, labels.data(), count, &count, 1, &ctc, &refined));
}

MAKE_TEST(test_audio_alignment_refinement_fallback) {
    const float logits[] = { 10, 0, 0, 0, 10, 0 };
    const float boundaries[8 * 2] = {};
    const mtmd_audio_alignment_view chunk = { logits, boundaries, 1, 3, 8 };
    const int32_t labels[] = { 0, 1 };
    const size_t word_sizes[] = { 1, 1 };
    mtmd_audio_word_span ctc[2] = {}, refined[2] = {};
    t.assert_equal("two 40 ms spans fit but two 60 ms spans do not", 0,
                   mtmd_audio_alignment_decode(chunk, labels, 2, word_sizes, 2, ctc, refined));
    t.assert_equal("second label starts at the half frame", int64_t(4), ctc[1].start_frame);
    t.assert_equal("fallback keeps the CTC start", ctc[1].start_frame, refined[1].start_frame);
    t.assert_equal("fallback keeps the CTC end", ctc[1].end_frame, refined[1].end_frame);
}

MAKE_TEST(test_cohere_file_api_errors) {
    char * output = nullptr;
    t.assert_equal("null output rejected", 1, mtmd_cohere_run_file(nullptr, nullptr));
    t.assert_equal("null options rejected", 1, mtmd_cohere_run_file(nullptr, &output));
    t.assert_equal("error returned to caller", std::string("Cohere options are required"),
                   std::string(output ? output : ""));
    mtmd_cohere_free_string(output);

    const mtmd_cohere_file_params missing_paths{};
    t.assert_equal("missing file paths rejected", 1, mtmd_cohere_run_file(&missing_paths, &output));
    t.assert_equal("path validation message", std::string("decoder, encoder, tokenizer and audio paths are required"),
                   std::string(output ? output : ""));
    mtmd_cohere_free_string(output);

    const mtmd_cohere_file_params malformed_language{"d", "e", "t", "a", "<|en|>", nullptr, false, false, nullptr};
    t.assert_equal("invalid language rejected", 1, mtmd_cohere_run_file(&malformed_language, &output));
    t.assert_equal("language validation message", std::string("expected a two-letter language code or auto"),
                   std::string(output ? output : ""));
    mtmd_cohere_free_string(output);

    const mtmd_cohere_file_params unknown_device{"d", "e", "t", "a", "en", nullptr, false, true, "NoSuchDevice"};
    t.assert_equal("unknown device rejected", 1, mtmd_cohere_run_file(&unknown_device, &output));
    t.assert_equal("device validation message", size_t(0),
                   std::string(output ? output : "").find("unknown device NoSuchDevice, available: "));
    mtmd_cohere_free_string(output);

    const mtmd_cohere_file_params cpu_ignores_device{"d", "e", "t", "a", "en", nullptr, false, false, "NoSuchDevice"};
    t.assert_equal("missing tokenizer rejected on CPU", 1, mtmd_cohere_run_file(&cpu_ignores_device, &output));
    t.assert_equal("a CPU run does not resolve the device", std::string::npos,
                   std::string(output ? output : "").find("unknown device"));
    mtmd_cohere_free_string(output);
}

MAKE_TEST(test_cohere_named_device_is_kept) {
    const auto loaded = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    const ggml_backend_dev_t elsewhere = nullptr;
    const mtmd_cohere_file_params named{"d", "e", "t", "a", "en", nullptr, false, true, "GPUOpenCL"};
    const mtmd_cohere_file_params unnamed{"d", "e", "t", "a", "en", nullptr, false, true, nullptr};
    const mtmd_cohere_file_params cpu{"d", "e", "t", "a", "en", nullptr, false, false, "GPUOpenCL"};
    t.assert_equal("an encoder moved off the named device is reported", true,
                   mtmd_cohere_left_named_device(named, elsewhere, loaded));
    t.assert_equal("an encoder on the named device is accepted", false,
                   mtmd_cohere_left_named_device(named, loaded, loaded));
    t.assert_equal("the default device keeps the CPU retry", false,
                   mtmd_cohere_left_named_device(unnamed, elsewhere, loaded));
    t.assert_equal("a CPU run ignores the device name", false,
                   mtmd_cohere_left_named_device(cpu, elsewhere, loaded));
}

MAKE_TEST(test_cohere_direct_subsampling_backends) {
    t.assert_equal("OpenCL uses the direct convolution", true,
                   mtmd_graph_cohere_asr_v2::uses_direct_subsampling("OpenCL"));
    t.assert_equal("the Hexagon NPU keeps im2col", false, mtmd_graph_cohere_asr_v2::uses_direct_subsampling("HTP"));
    t.assert_equal("the CPU keeps im2col", false, mtmd_graph_cohere_asr_v2::uses_direct_subsampling("CPU"));
    t.assert_equal("a missing registry keeps im2col", false, mtmd_graph_cohere_asr_v2::uses_direct_subsampling(""));
}


//
// mtmd_image
//

MAKE_TEST(test_image_preprocessor_longest_edge) {
    mtmd_hparams hparams;
    hparams.image_longest_edge = 1540;
    hparams.patch_size = 14;
    hparams.n_merge = 2;

    const std::vector<std::pair<mtmd_image_size, mtmd_image_size>> cases = {
        { {  463,  463 }, {  476,  476 } },
        { {  463,  300 }, {  476,  308 } },
        { {  448,  280 }, {  448,  280 } },
        { { 2000, 1000 }, { 1540,  784 } },
    };

    for (const auto & [input, expected] : cases) {
        const mtmd_image_size actual = mtmd_image_preprocessor_longest_edge::get_target_size(hparams, input);
        const std::string name = std::to_string(input.width) + "x" + std::to_string(input.height);
        t.assert_equal(name + " width", expected.width, actual.width);
        t.assert_equal(name + " height", expected.height, actual.height);
    }
}

MAKE_TEST(test_image_preprocessor_dyn_size) {
    // { patch_size, image size, expected size }
    // a side that is an even number plus .5 merged patches rounds down, like Python round() in smart_resize
    const std::vector<std::tuple<int, mtmd_image_size, mtmd_image_size>> cases = {
        { 16, {  768, 400 }, {  768, 384 } },
        { 16, {  800, 336 }, {  800, 320 } },
        { 16, {  400, 400 }, {  384, 384 } },
        { 16, {  640, 240 }, {  640, 256 } },
        { 14, {  966, 560 }, {  952, 560 } },
    };

    for (const auto & [patch_size, input, expected] : cases) {
        mtmd_hparams hparams;
        hparams.patch_size = patch_size;
        hparams.n_merge = 2;
        hparams.image_round_half_even = true;
        hparams.set_limit_image_tokens(8, 4096);

        const mtmd_image_size actual = mtmd_image_preprocessor_dyn_size::get_target_size(hparams, input);
        const std::string name = std::to_string(input.width) + "x" + std::to_string(input.height);
        t.assert_equal(name + " width", expected.width, actual.width);
        t.assert_equal(name + " height", expected.height, actual.height);
    }
}

MAKE_TEST(test_image_preprocessor_qwen3vl_video) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_qwen3vl preproc(hparams);

    // { n_frames, frame size, expected size from Qwen3VLVideoProcessor smart_resize }
    const std::vector<std::tuple<int, mtmd_image_size, mtmd_image_size>> cases = {
        {  20, {  720,  358 }, {  704,  352 } }, // 720 / 32 = 22.5 rounds half to even
        { 768, { 1920, 1080 }, {  224,  128 } }, // over the longest_edge budget
        {   4, {   16,   40 }, {   32,   64 } }, // edge below the factor is upscaled first
        {   2, {   32,   32 }, {   64,   64 } }, // under the shortest_edge budget
        {   5, { 2760, 1552 }, { 2752, 1536 } }, // 5 / 2 = 2.5 rounds half to even
        {   4, {  250, 6000 }, {  256, 6016 } },
    };

    for (const auto & [n_frames, input, expected] : cases) {
        mtmd_image_size actual;
        const std::string name = std::to_string(n_frames) + " frames of " + std::to_string(input.width) + "x" + std::to_string(input.height);
        if (!t.assert_true(name + " has a frame size", preproc.get_video_frame_size(n_frames, input.width, input.height, actual))) {
            continue;
        }
        t.assert_equal(name + " width", expected.width, actual.width);
        t.assert_equal(name + " height", expected.height, actual.height);
    }
}

static std::string image_size_to_str(const mtmd_image_size & size) {
    return std::to_string(size.width) + "x" + std::to_string(size.height);
}

static std::string resize_algo_to_str(resize_algo algo) {
    std::string str;
    switch (algo & ~RESIZE_ALGO_FLAG_TORCH) {
        case RESIZE_ALGO_BILINEAR: str = "bilinear"; break;
        case RESIZE_ALGO_BICUBIC:  str = "bicubic";  break;
        case RESIZE_ALGO_LANCZOS:  str = "lanczos";  break;
        default:                   str = "unknown";  break;
    }
    if (algo & RESIZE_ALGO_FLAG_TORCH) {
        str += "_torch";
    }
    return str;
}

// pseudo-random pixels: s = s * 1103515245 + 12345 from s = 1, one byte (s >> 16) & 255 per channel
static mtmd_image_u8 make_test_image(const mtmd_image_size & size) {
    mtmd_image_u8 img;
    img.set_size(size, false);
    uint32_t s = 1;
    auto next = [&s]() {
        s = s * 1103515245u + 12345u;
        return static_cast<uint8_t>(s >> 16);
    };
    for (int y = 0; y < size.height; y++) {
        for (int x = 0; x < size.width; x++) {
            img.set_pixel(x, y, { next(), next(), next() });
        }
    }
    return img;
}

// FNV-1a of the pixels
static uint32_t hash_pixels(const mtmd_image_u8 & img, uint32_t hash = 2166136261u) {
    for (uint8_t v : img.get_ro_buf()) {
        hash = (hash ^ v) * 16777619u;
    }
    return hash;
}

MAKE_TEST(test_image_preprocessor_lfm2) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    hparams.set_limit_image_tokens(64, 256);
    hparams.preproc_min_tiles            = 2;
    hparams.preproc_max_tiles            = 10;
    hparams.preproc_tile_size            = 512;
    hparams.preproc_max_pixels_tolerance = 2.0f;

    // { image size, expected tiling }
    const std::vector<std::pair<mtmd_image_size, bool>> cases = {
        { {  704, 704 }, false },
        // 720 / (patch_size * n_merge) is exactly 22.5, so this only matches HF
        // if round_by_factor rounds half to even (22) instead of away from zero (23)
        { {  720, 720 }, false },
        { {  736, 736 }, true  },
        { { 1024, 977 }, true  },
        { { 1056, 384 }, false },
    };

    for (const auto & [size, expected] : cases) {
        const bool actual = mtmd_image_preprocessor_lfm2::should_tile(hparams, size);

        t.assert_equal(
            "tiling for " + std::to_string(size.width) + "x" + std::to_string(size.height),
            std::string(expected ? "tiled" : "single"),
            std::string(actual   ? "tiled" : "single"));
    }

    // { image size, expected size from HF smart_resize }
    const std::vector<std::pair<mtmd_image_size, mtmd_image_size>> resize_cases = {
        { {  400, 600 }, { 384, 608 } }, // 400 / 32 = 12.5 rounds half to even
        { {  480, 336 }, { 480, 320 } },
        { {   64, 169 }, { 160, 416 } }, // 169 * beta / 32 is exactly 13 in double
        { { 1024, 768 }, { 576, 416 } },
    };

    for (const auto & [size, expected] : resize_cases) {
        t.assert_equal("smart_resize for " + image_size_to_str(size), image_size_to_str(expected),
            image_size_to_str(mtmd_image_preprocessor_lfm2::smart_resize(hparams, size)));
    }

    // { image size, expected grid from HF }
    const std::vector<std::pair<mtmd_image_size, mtmd_image_size>> grid_cases = {
        { {  720, 1600 }, { 2, 4 } }, // 0.45 is an exact tie between 2/4 and 2/5 in double, not in float
        { {  420, 1440 }, { 1, 3 } },
        { {  255, 2160 }, { 1, 8 } },
        { { 1024,  768 }, { 3, 2 } },
    };

    for (const auto & [size, expected] : grid_cases) {
        t.assert_equal("grid for " + image_size_to_str(size), image_size_to_str(expected),
            image_size_to_str(mtmd_image_preprocessor_lfm2::get_grid_layout(hparams, size.height, size.width)));
    }

    // do_image_splitting=false
    hparams.preproc_min_tiles = 1;
    hparams.preproc_max_tiles = 1;
    t.assert_equal("tiling for 1024x977 with max_tiles=1", std::string("single"),
            std::string(mtmd_image_preprocessor_lfm2::should_tile(hparams, { 1024, 977 }) ? "tiled" : "single"));
}

MAKE_TEST(test_image_preprocessor_lfm2_torch_resize) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    hparams.set_limit_image_tokens(64, 256);
    hparams.preproc_min_tiles            = 2;
    hparams.preproc_max_tiles            = 10;
    hparams.preproc_tile_size            = 512;
    hparams.preproc_max_pixels_tolerance = 2.0f;
    // Lfm2VlImageProcessor stretches the image to the tile grid
    hparams.image_pad_rf = PAD_NONE;

    // { resize algo, image size, expected hash of the tiles and the thumbnail from Lfm2VlImageProcessor (torchvision 0.29, native uint8 resize: arm64, or x86 with AVX2/AVX512) }
    const std::vector<std::tuple<resize_algo, mtmd_image_size, uint32_t>> cases = {
        { RESIZE_ALGO_BILINEAR, {  620,  410 }, 0xf5e9c941 }, // 608x416
        { RESIZE_ALGO_BILINEAR, { 2000, 1500 }, 0x3331f56c }, // 3x2 tiles, 576x416 thumbnail
        { RESIZE_ALGO_BICUBIC,  {  620,  410 }, 0x2b34eac9 },
        { RESIZE_ALGO_BICUBIC,  { 2000, 1500 }, 0xb035d942 },
    };

    for (const auto & [base_algo, size, expected] : cases) {
        const resize_algo algo = static_cast<resize_algo>(base_algo | RESIZE_ALGO_FLAG_TORCH);
        hparams.image_resize_algo_rf = algo;
        hparams.image_resize_algo_ov = algo;
        const mtmd_image_preprocessor_lfm2 preproc(hparams);
        const auto sliced = preproc.slice_image(make_test_image(size), preproc.get_slice_instructions(size));

        uint32_t hash = 2166136261u;
        for (const auto & slice : sliced.slices) {
            hash = hash_pixels(slice, hash);
        }
        hash = hash_pixels(sliced.overview, hash);
        t.assert_equal("pixels of " + std::to_string(size.width) + "x" + std::to_string(size.height) + " with resize algo " + resize_algo_to_str(algo), expected, hash);
    }
}

MAKE_TEST(test_image_preprocessor_inkling2v) {
    mtmd_hparams hparams;
    hparams.patch_size = 20;
    hparams.n_merge = 2;
    for (int c = 0; c < 3; ++c) {
        hparams.image_mean[c] = hparams.image_std[c] = 0.5f;
    }
    mtmd_image_preprocessor_inkling2v preproc(hparams);
    for (const auto & size : std::vector<mtmd_image_size>{{1, 1}, {40, 40}, {61, 43}, {83, 45}, {161, 21}}) {
        mtmd_image_u8 image;
        image.set_size(size, false);
        for (int y = 0; y < size.height; ++y) {
            for (int x = 0; x < size.width; ++x) {
                image.set_pixel(x, y, {uint8_t(x % 256), uint8_t(y % 256), 255});
            }
        }
        const auto result = preproc.preprocess(image);
        t.assert_equal("one image", size_t(1), result.entries.size());
        const auto & output = result.entries[0];
        t.assert_equal("width ceil", ((size.width + 39) / 40) * 40, output.nx());
        t.assert_equal("height ceil", ((size.height + 39) / 40) * 40, output.ny());
        const auto & pixels = output.get_ro_buf();
        bool exact = true;
        for (int y = 0; y < output.ny(); ++y) {
            for (int x = 0; x < output.nx(); ++x) {
                const bool pad = x >= size.width || y >= size.height;
                const float rgb[3] = {float(x % 256), float(y % 256), 255.0f};
                for (int c = 0; c < 3; ++c) {
                    const float expected = ((pad ? -1.0f : rgb[c]) - 127.5f) / 127.5f;
                    exact = exact && pixels[3 * (size_t(y) * output.nx() + x) + c] == expected;
                }
            }
        }
        t.assert_true("pixels and negative padding", exact);
        image.set_size(size, true);
        const auto placeholder = preproc.preprocess(image);
        t.assert_true("placeholder", placeholder.entries[0].is_placeholder());
        t.assert_equal("placeholder width", output.nx(), placeholder.entries[0].nx());
        t.assert_equal("placeholder height", output.ny(), placeholder.entries[0].ny());
    }
    // an image above image_max_pixels is resized down, the output stays aligned
    hparams.image_max_pixels = 16 * 40 * 40;
    mtmd_image_u8 large;
    large.set_size({1000, 300}, false);
    large.cpy_buf(std::vector<uint8_t>(1000 * 300 * 3, 17));
    const auto capped = preproc.preprocess(large);
    t.assert_true("capped area", capped.entries[0].nx() * capped.entries[0].ny() <= hparams.image_max_pixels);
    t.assert_equal("capped width aligned", 0, capped.entries[0].nx() % 40);
    t.assert_equal("capped height aligned", 0, capped.entries[0].ny() % 40);
}

//
// mtmd temporal merge
//

MAKE_TEST(test_temporal_merge_grouping) {
    std::vector<mtmd::bitmap_ptr> pool; // keeps the bitmaps alive until the end of the test

    // spec chars:
    //   v = video frame, w = video frame of another size, a = audio, i = plain image, t = text
    auto make_parts = [&pool](const std::string & spec) {
        std::vector<mtmd_internal_part> parts;
        for (char c : spec) {
            if (c == 't') {
                parts.push_back({ "hello", nullptr });
                continue;
            }
            mtmd_bitmap * bm = nullptr;
            switch (c) {
                case 'v': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                case 'w': bm = mtmd_bitmap_init(200, 200, nullptr);   break;
                case 'a': bm = mtmd_bitmap_init_from_audio(100, nullptr); break;
                case 'i': bm = mtmd_bitmap_init(100, 100, nullptr);   break;
                default: throw std::runtime_error(std::string("unknown spec char: ") + c);
            }
            mtmd_bitmap_set_mergeable(bm, c != 'i');
            pool.emplace_back(bm);
            parts.push_back({ "", bm });
        }
        return parts;
    };

    // { parts, n_merge, expected size of each group }
    const std::vector<std::tuple<std::string, int, std::string>> cases = {
        { "vv",   2, "2"    },
        { "vvv",  2, "21"   },
        { "vvvv", 2, "22"   },
        { "vvi",  2, "21"   },
        { "tvvt", 2, "2"    },
        { "vtv",  2, "11"   }, // text in between breaks the merge
        { "vw",   2, "11"   }, // different sizes cannot be merged
        { "aa",   2, "11"   }, // audio is never merged
        { "ii",   2, "11"   }, // two unrelated images must stay separated
        { "iv",   2, "11"   },
        { "vi",   2, "11"   },
        { "vv",   1, "11"   }, // model without temporal merge
    };

    for (const auto & [spec, n_merge, expected] : cases) {
        auto parts  = make_parts(spec);
        auto groups = mtmd_group_mergeable_bitmaps(parts, n_merge);

        std::string actual;
        for (const auto & group : groups) {
            actual += std::to_string(group.size());
        }

        const std::string name = "\"" + spec + "\" with n_merge=" + std::to_string(n_merge);
        t.assert_equal("groups for " + name, expected, actual);

        size_t n_bitmap_parts = 0;
        for (const auto & p : parts) {
            n_bitmap_parts += p.bitmap != nullptr ? 1 : 0;
        }
        t.assert_equal("remaining bitmap parts for " + name, groups.size(), n_bitmap_parts);
    }
}

//
// mtmd_helper video
//

MAKE_TEST(test_video_config) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_qwen3vl preproc(hparams);

    // { template, n_frames and fps of the source, expected fps, n_frames and frame size }
    // the 1920x1080 sizes are from Qwen3VLVideoProcessor smart_resize
    const std::vector<std::tuple<mtmd_video_template, int32_t, float, float, int32_t, mtmd_image_size>> cases = {
        { MTMD_VIDEO_TEMPLATE_QWEN3VL,   36000, 30.0f, 2.0f, 768, { 224, 128 } },
        { MTMD_VIDEO_TEMPLATE_LFM3,      36000, 30.0f, 2.0f, 768, { 224, 128 } },
        { MTMD_VIDEO_TEMPLATE_LFM3_OMNI, 36000, 30.0f, 2.0f, 384, { 320, 192 } },
        { MTMD_VIDEO_TEMPLATE_QWEN3VL,      -1, 30.0f, 2.0f,   0, {   0,   0 } }, // frame count unknown
        { MTMD_VIDEO_TEMPLATE_DEFAULT,   36000, 30.0f, 0.0f,   0, {   0,   0 } },
    };

    for (const auto & [tmpl, n_frames, fps, expected_fps, expected_n_frames, expected_size] : cases) {
        const mtmd_video_config cfg = mtmd_video_config_init(tmpl, &preproc, 1920, 1080, n_frames, fps);
        const std::string name = "template " + std::to_string(tmpl) + " with " + std::to_string(n_frames) + " frames";
        t.assert_equal(name + " template", (int) tmpl, (int) cfg.tmpl);
        t.assert_equal(name + " fps", expected_fps, cfg.fps);
        t.assert_equal(name + " n_frames", expected_n_frames, cfg.n_frames);
        t.assert_equal(name + " frame size", image_size_to_str(expected_size), image_size_to_str({ cfg.frame_width, cfg.frame_height }));
    }
}

// n_frames source frames, each one starts with its index
struct test_video_source : mtmd_helper_video_seq {
    int32_t n_frames;
    int32_t n_read    = 0;
    int32_t n_skipped = 0;

    test_video_source(int32_t n_frames) : n_frames(n_frames) {}

    bool skip_raw_frame() override {
        if (n_read >= n_frames) {
            return false;
        }
        n_read++;
        n_skipped++;
        return true;
    }

    bool read_raw_frame() override {
        if (n_read >= n_frames) {
            return false;
        }
        frame_buf[0] = static_cast<uint8_t>(n_read & 255);
        frame_buf[1] = static_cast<uint8_t>(n_read >> 8);
        n_read++;
        return true;
    }
};

// text as is, a frame as [source index], an audio bitmap as {n_samples}
static std::string video_sequence_to_str(testing & t, mtmd_helper_video_seq & video) {
    std::string out;
    mtmd_bitmap * bitmap;
    char * text;
    int32_t ret;
    while ((ret = video.read_next(&bitmap, &text)) == 0) {
        if (text) {
            out += text;
            free(text);
        } else if (mtmd_bitmap_is_audio(bitmap)) {
            out += "{" + std::to_string(mtmd_bitmap_get_n_bytes(bitmap) / sizeof(float)) + "}";
            mtmd_bitmap_free(bitmap);
        } else {
            const unsigned char * data = mtmd_bitmap_get_data(bitmap);
            out += "[" + std::to_string(data[0] | data[1] << 8) + "]";
            mtmd_bitmap_free(bitmap);
        }
    }
    t.assert_equal("end of stream", -1, ret);
    return out;
}

MAKE_TEST(test_video_sequence_qwen3vl) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_qwen3vl preproc(hparams);

    // { source video, expected frame size and sequence from Qwen3VLProcessor (transformers 4.57.1) }
    const std::vector<std::tuple<mtmd_helper_video_stream_info, mtmd_image_size, std::string>> cases = {
        { {  720, 358, 24.0f, 240, -1.0f }, { 704, 352 },
            "<0.3 seconds>[0][13]<1.3 seconds>[25][38]<2.4 seconds>[50][63]<3.4 seconds>[75][88]<4.5 seconds>[101][113]"
            "<5.5 seconds>[126][138]<6.6 seconds>[151][164]<7.6 seconds>[176][189]<8.6 seconds>[201][214]<9.7 seconds>[226][239]" },
        // odd frame count: the last group repeats its last frame
        { {  640, 480, 10.0f,  35, -1.0f }, { 640, 480 },
            "<0.3 seconds>[0][6]<1.4 seconds>[11][17]<2.5 seconds>[23][28]<3.4 seconds>[34]" },
        // fewer frames than the minimum of 4
        { {  320, 240, 30.0f,   3, -1.0f }, { 320, 256 },
            "<0.0 seconds>[0][1]<0.1 seconds>[2]" },
        { { 1280, 720, 30000.0f / 1001.0f, 300, -1.0f }, { 1280, 704 },
            "<0.3 seconds>[0][16]<1.3 seconds>[31][47]<2.4 seconds>[63][79]<3.4 seconds>[94][110]<4.5 seconds>[126][142]"
            "<5.5 seconds>[157][173]<6.6 seconds>[189][205]<7.6 seconds>[220][236]<8.7 seconds>[252][268]<9.7 seconds>[283][299]" },
    };

    for (const auto & [src, expected_size, expected] : cases) {
        const std::string name = std::to_string(src.n_frames) + " frames of " + std::to_string(src.width) + "x" + std::to_string(src.height);
        const mtmd_video_config cfg = mtmd_video_config_init(MTMD_VIDEO_TEMPLATE_QWEN3VL, &preproc, src.width, src.height, src.n_frames, src.fps);
        test_video_source video(src.n_frames);
        video.configure(cfg, src, 0.0f);
        video.src_alive = true;
        t.assert_equal(name + " frame size", image_size_to_str(expected_size), image_size_to_str({ (int) video.info.width, (int) video.info.height }));
        t.assert_equal(name + " sequence", expected, video_sequence_to_str(t, video));
    }
}

// the soundtrack of each group comes after its frames
MAKE_TEST(test_video_sequence_lfm3_omni) {
    mtmd_hparams hparams;
    hparams.patch_size = 16;
    hparams.n_merge = 2;
    const mtmd_image_preprocessor_lfm3vl preproc(hparams);

    const mtmd_helper_video_stream_info src = { 64, 64, 2.0f, 9, -1.0f };
    const mtmd_video_config cfg = mtmd_video_config_init(MTMD_VIDEO_TEMPLATE_LFM3_OMNI, &preproc, src.width, src.height, src.n_frames, src.fps);
    test_video_source video(src.n_frames);
    video.configure(cfg, src, 0.0f);
    video.src_alive = true;
    // the video is 4.5 seconds long, the rest of the soundtrack is dropped
    const std::vector<float> pcm(500, 0.0f);
    video.set_soundtrack(pcm.data(), pcm.size(), 100);

    t.assert_equal("sequence",
        std::string("<0.2 seconds>[0][1]{100}<1.2 seconds>[2][3]{100}<2.2 seconds>[4][5]{100}<3.2 seconds>[6][7]{100}<4.0 seconds>[8]{50}"),
        video_sequence_to_str(t, video));
}

// a source that gives every frame: the frames of fps_target are picked by index
MAKE_TEST(test_video_sequence_sample_by_index) {
    const mtmd_video_config cfg = { MTMD_VIDEO_TEMPLATE_DEFAULT, 0.0f, 0, 0, 0 };

    // { source video, frames in the source, expected sequence, expected number of skipped frames }
    const std::vector<std::tuple<mtmd_helper_video_stream_info, int32_t, std::string, int32_t>> cases = {
        { { 64, 64, 8.0f, 16, -1.0f }, 16, "Video:[0][0m0.00s][4][8][0m1.00s][12]", 9 },
        // unknown length: every frame is kept
        { { 64, 64, 8.0f, -1, -1.0f },  3, "Video:[0][0m0.00s][1][2]", 0 },
    };

    for (const auto & [src, n_frames, expected, expected_skipped] : cases) {
        const std::string name = std::to_string(src.n_frames) + " frames";
        test_video_source video(n_frames);
        video.timestamp_interval_ms = 1000;
        video.configure(cfg, src, 2.0f);
        video.sample_by_index(src);
        video.src_alive = true;
        t.assert_equal(name + " sequence", expected, video_sequence_to_str(t, video));
        t.assert_equal(name + " skipped", expected_skipped, video.n_skipped);
    }
}

//
// mtmd_audio
//

MAKE_TEST(test_audio_preprocessor_whisper_chunks) {
    mtmd_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 400;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_preprocessor_whisper preproc(hparams, sched.get());
    preproc.initialize();

    // { sample count, expected chunks }, one chunk of 3000 frames covers 480000 samples
    const std::vector<std::pair<size_t, size_t>> cases = {
        {       0, 0 },
        {       1, 1 },
        {     200, 1 },
        {     201, 1 },
        {   32000, 1 },
        {  479834, 1 },
        {  479839, 1 },
        {  479840, 1 },
        {  479999, 1 },
        {  480000, 1 },
        {  480001, 2 },
        {  480159, 2 },
        {  480160, 2 },
        {  959840, 2 },
        {  959999, 2 },
        {  960000, 2 },
        {  960001, 3 },
        { 1440000, 3 },
    };

    for (const auto & [n_samples, expected] : cases) {
        const std::string name = std::to_string(n_samples) + " samples";
        std::vector<float> samples(n_samples, 0.0f);
        if (n_samples > 0) {
            samples.back() = 0.5f;
        }
        mtmd_audio_preproc_out out = preproc.preprocess(samples.data(), samples.size());
        t.assert_equal("chunks for " + name, expected, out.entries.size());
        for (const auto & mel : out.entries) {
            t.assert_equal("frames for " + name, 3000, mel.nx());
            t.assert_equal("mel bins for " + name, 128, mel.ny());
        }
    }
}

MAKE_TEST(test_audio_preprocessor_conformer) {
    mtmd_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 512;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    // 0.4 s of tones, 0.2 s of silence, 0.4 s of a quiet tone
    const double pi = 3.14159265358979323846;
    const int sr = hparams.audio_sample_rate;
    std::vector<float> samples(sr, 0.0f);
    for (int i = 0; i < sr; i++) {
        const double ts = (double) i / sr;
        if (i < 0.4 * sr) {
            samples[i] = (float) (0.3 * std::sin(2 * pi * 300 * ts) + 0.2 * std::sin(2 * pi * 1200 * ts) + 0.1 * std::sin(2 * pi * 3500 * ts));
        } else if (i >= 0.6 * sr) {
            samples[i] = (float) (1e-3 * std::sin(2 * pi * 800 * ts));
        }
    }

    // reference values from NeMo AudioToMelSpectrogramPreprocessor (liquid-audio 1.3.0)
    // { mel bin, frame, value }
    const std::vector<std::tuple<int, int, float>> cases = {
        {   8,  0,  3.6104f }, // tones
        {  24, 50, -0.6371f }, // silence
        {  24, 60, -0.0476f }, // silence -> quiet tone
        { 100, 20, -0.0913f }, // tones, high bin
    };

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    // the result must not depend on the number of threads
    for (int n_threads : { 1, 4, 7 }) {
        mtmd_audio_preprocessor_conformer preproc(hparams, sched.get());
        preproc.mel_config.n_threads = n_threads;
        preproc.initialize();
        mtmd_audio_preproc_out out = preproc.preprocess(samples.data(), samples.size());
        if (!t.assert_true("preprocess", !out.entries.empty() && preproc.compute(out))) {
            return;
        }
        const mtmd_image_f32 & mel = out.entries[0];
        t.assert_equal("n_len", 101, mel.nx());

        for (const auto & [bin, frame, expected] : cases) {
            const float actual = mel.get_ro_buf()[bin * mel.nx() + frame];
            t.assert_true("mel[" + std::to_string(bin) + "][" + std::to_string(frame) + "] = " + std::to_string(actual) + ", expected " + std::to_string(expected), std::fabs(actual - expected) < 1e-3f);
        }
    }
}

MAKE_TEST(test_audio_preprocessor_threads) {
    mtmd_hparams hparams;
    hparams.n_mel_bins        = 128;
    hparams.audio_sample_rate = 16000;
    hparams.audio_n_fft       = 512;
    hparams.audio_window_len  = 400;
    hparams.audio_hop_len     = 160;

    // chirp: every frame has a different content
    std::vector<float> samples(hparams.audio_sample_rate * 5);
    for (size_t i = 0; i < samples.size(); i++) {
        samples[i] = (float) (0.3 * std::sin(0.05 * i + 2e-6 * i * i));
    }

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_preprocessor_conformer preproc(hparams, sched.get());
    preproc.initialize();
    // tokenize only gets the shapes, encode must get the same ones
    mtmd_audio_preproc_out ref = preproc.preprocess(samples.data(), samples.size());
    if (!t.assert_true("preprocess", ref.entries.size() == 1 && ref.needs_compute())) {
        return;
    }
    const mtmd_image_size shape = ref.entries[0].get_size();
    if (!t.assert_true("compute", preproc.compute(ref))) {
        return;
    }
    t.assert_true("shape", ref.entries.size() == 1 && ref.entries[0].get_size() == shape);
    t.assert_true("computed", !ref.needs_compute());

    // frames are independent, so the whole output must be bit-exact with the single-threaded one
    for (int n_threads : { 4, 12 }) {
        preproc.mel_config.n_threads = n_threads;
        mtmd_audio_preproc_out out = preproc.preprocess(samples.data(), samples.size());
        const bool ok = preproc.compute(out);
        t.assert_true("n_threads = " + std::to_string(n_threads), ok && out.entries[0].get_ro_buf() == ref.entries[0].get_ro_buf());
    }
}

MAKE_TEST(test_audio_log_mel_precision) {
    const int n_mel    = 80;
    const int n_fft    = 400;
    const int hop      = 160;
    const int n_frames = 200;

    mtmd_audio_cache cache;
    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(n_fft, true);
    cache.fill_mel_filterbank_matrix(n_mel, n_fft, 16000);

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_mel_config config;
    config.sched      = sched.get();
    config.n_threads  = 2;
    config.n_mel      = n_mel;
    config.n_fft_bins = 1 + n_fft / 2;
    config.hop_length = hop;
    config.cache      = &cache;

    // a loud tone next to a 74 dB weaker one: rounding the DFT inputs to F16 or TF32 loses the weak one
    const double pi = 3.14159265358979323846;
    std::vector<float> samples((size_t) (n_frames - 1) * hop + n_fft);
    for (size_t i = 0; i < samples.size(); i++) {
        samples[i] = (float) (0.5 * std::sin(2 * pi * 200 * i / 16000) + 1e-4 * std::sin(2 * pi * 6000 * i / 16000));
    }

    std::vector<float> out((size_t) n_frames * n_mel);
    if (!t.assert_true("log mel", mtmd_audio_log_mel(config, samples.data(), cache.hann_window.data(), n_frames, out.data()))) {
        return;
    }

    const int n_bins = n_fft / 2 + 1;
    double max_diff = 0.0;
    std::vector<double> power(n_bins);
    for (int i = 0; i < n_frames; i++) {
        for (int k = 0; k < n_bins; k++) {
            double re = 0.0, im = 0.0;
            for (int j = 0; j < n_fft; j++) {
                const double x = (double) cache.hann_window[j] * samples[(size_t) i * hop + j];
                re += x * std::cos(2 * pi * j * k / n_fft);
                im -= x * std::sin(2 * pi * j * k / n_fft);
            }
            power[k] = re * re + im * im;
        }
        for (int m = 0; m < n_mel; m++) {
            double sum = 0.0;
            for (int k = 0; k < n_bins; k++) {
                sum += power[k] * cache.filters.data[(size_t) m * n_bins + k];
            }
            const double expected = std::log10(std::max(sum, (double) config.mel_floor));
            max_diff = std::max(max_diff, std::fabs(expected - out[(size_t) m * n_frames + i]));
        }
    }
    t.assert_true("max_diff = " + std::to_string(max_diff), max_diff < 0.05);
}

MAKE_TEST(test_audio_log_mel_blocks) {
    const int n_mel    = 80;
    const int n_fft    = 400;
    const int hop      = 160;
    const int n_frames = 8192 + 100; // long audio is split into blocks of 8192 frames

    mtmd_audio_cache cache;
    cache.fill_sin_cos_table(n_fft);
    cache.fill_hann_window(n_fft, true);
    cache.fill_mel_filterbank_matrix(n_mel, n_fft, 16000);

    ggml_backend_ptr backend(ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr));
    ggml_backend_t backends[] = { backend.get() };
    ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 1, 256, false, true));

    mtmd_audio_mel_config config;
    config.sched       = sched.get();
    config.n_threads   = 2;
    config.n_mel       = n_mel;
    config.n_fft_bins  = 1 + n_fft / 2;
    config.hop_length  = hop;
    config.cache       = &cache;

    std::vector<float> samples((size_t) (n_frames - 1) * hop + n_fft);
    for (size_t i = 0; i < samples.size(); i++) {
        samples[i] = (float) (0.3 * std::sin(0.05 * i + 1e-6 * i * i));
    }

    // frames are independent: the frames around the seam must not change when computed on their own
    // not bit-exact, matmul kernels may round differently depending on the shape
    const int off   = 8192 - 50;
    const int n_sub = n_frames - off;
    std::vector<float> all((size_t) n_frames * n_mel);
    std::vector<float> sub((size_t) n_sub * n_mel);
    const float * window = cache.hann_window.data();
    if (!t.assert_true("all", mtmd_audio_log_mel(config, samples.data(), window, n_frames, all.data())) ||
        !t.assert_true("sub", mtmd_audio_log_mel(config, samples.data() + (size_t) off * hop, window, n_sub, sub.data()))) {
        return;
    }

    float max_diff = 0.0f;
    for (int j = 0; j < n_mel; j++) {
        for (int i = 0; i < n_sub; i++) {
            max_diff = std::max(max_diff, std::fabs(all[(size_t) j * n_frames + off + i] - sub[(size_t) j * n_sub + i]));
        }
    }
    t.assert_true("max_diff = " + std::to_string(max_diff), max_diff < 1e-5f);
}

//
// mtmd_helper_resampler
//

static std::vector<float> make_tone(double freq, int rate, size_t n) {
    const double pi = 3.14159265358979323846;
    std::vector<float> x(n);
    for (size_t i = 0; i < n; i++) {
        x[i] = (float) (0.5 * std::sin(2 * pi * freq * i / rate));
    }
    return x;
}

// amplitude of the freq component, skipping the edges
static double tone_amplitude(const std::vector<float> & x, double freq, int rate) {
    const double pi = 3.14159265358979323846;
    const size_t skip = rate / 10;
    double re = 0.0, im = 0.0;
    for (size_t i = skip; i < x.size() - skip; i++) {
        re += x[i] * std::cos(2 * pi * freq * i / rate);
        im += x[i] * std::sin(2 * pi * freq * i / rate);
    }
    return 2.0 * std::sqrt(re * re + im * im) / (x.size() - 2 * skip);
}

static std::vector<float> resample_chunked(mtmd_helper_resampler * rs, const std::vector<float> & in, size_t chunk) {
    std::vector<float> res;
    for (size_t off = 0; off < in.size(); off += chunk) {
        const float * out = nullptr;
        const int64_t n = mtmd_helper_resampler_process(rs, in.data() + off, std::min(chunk, in.size() - off), &out);
        if (n < 0) {
            return {};
        }
        res.insert(res.end(), out, out + n);
    }
    return res;
}

MAKE_TEST(test_helper_resampler) {
    const int rate_out = 16000;
    for (int rate_in : { 8000, 24000, 44100, 48000 }) {
        const std::string name = std::to_string(rate_in) + " -> " + std::to_string(rate_out);
        const std::vector<float> in = make_tone(440, rate_in, (size_t) rate_in * 2);

        mtmd_helper::resampler_ptr rs_all(mtmd_helper_resampler_init(rate_in, rate_out));
        mtmd_helper::resampler_ptr rs_chk(mtmd_helper_resampler_init(rate_in, rate_out));
        if (!t.assert_true(name + " init", rs_all && rs_chk)) {
            continue;
        }
        const std::vector<float> all = resample_chunked(rs_all.get(), in, in.size());
        const std::vector<float> chk = resample_chunked(rs_chk.get(), in, 1234); // odd size, not a multiple of the ratio

        t.assert_equal(name + " n_samples", (size_t) rate_out * 2, all.size());
        t.assert_true(name + " chunked == one-shot", all == chk);

        const double amp = tone_amplitude(all, 440, rate_out);
        t.assert_true(name + " amplitude = " + std::to_string(amp), std::fabs(amp - 0.5) < 0.02);
    }

    // above the output Nyquist: 10 kHz at 48 kHz aliases to 6 kHz at 16 kHz, the low-pass filter must cut it
    {
        mtmd_helper::resampler_ptr rs(mtmd_helper_resampler_init(48000, rate_out));
        const std::vector<float> out = resample_chunked(rs.get(), make_tone(10000, 48000, 48000 * 2), 4800);
        const double db = 20 * std::log10(tone_amplitude(out, 6000, rate_out) / 0.5);
        t.assert_true("aliasing = " + std::to_string(db) + " dB", db < -15); // about -20 dB with lpfOrder = 8, -10 dB with the default
    }

    // same rate: no copy
    {
        mtmd_helper::resampler_ptr rs(mtmd_helper_resampler_init(rate_out, rate_out));
        const std::vector<float> in = make_tone(440, rate_out, 1000);
        const float * out = nullptr;
        const int64_t n = rs ? mtmd_helper_resampler_process(rs.get(), in.data(), in.size(), &out) : -1;
        t.assert_true("passthrough", n == (int64_t) in.size() && out == in.data());
    }

    t.assert_true("invalid rate", mtmd_helper_resampler_init(0, rate_out) == nullptr);
}

MAKE_TEST(test_sam_relpos_quantization) {
    struct temp_files {
        std::string input;
        std::string output;
        ~temp_files() {
            std::remove(input.c_str());
            std::remove(output.c_str());
        }
    };
    const std::string prefix = "test-mtmd-sam-relpos-" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count());
    temp_files files{prefix + "-input.gguf", prefix + "-output.gguf"};
    ggml_context_ptr ctx(ggml_init({4*1024*1024, nullptr, false}));
    gguf_context_ptr source(gguf_init_empty());
    gguf_set_val_str(source.get(), "general.architecture", "clip");
    gguf_set_val_u32(source.get(), "general.file_type", LLAMA_FTYPE_ALL_F32);

    const char * names[] = {
        "v.sam.blk.0.attn.pos_h.weight", "v.sam.blk.0.attn.pos_w.weight",
        "v.sam.blk.2.attn.pos_h.weight", "v.sam.blk.2.attn.pos_w.weight",
        "v.blk.0.attn_q.weight",
    };
    std::vector<ggml_tensor *> tensors;
    for (int i = 0; i < 5; ++i) {
        ggml_tensor * tensor = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, i == 4 ? 256 : 64, i == 4 ? 256 : (i < 2 ? 27 : 127));
        ggml_set_name(tensor, names[i]);
        auto * data = static_cast<float *>(tensor->data);
        for (int64_t j = 0; j < ggml_nelements(tensor); ++j) {
            data[j] = std::sin(0.13f*j) + 0.1f*std::cos(0.07f*j);
        }
        gguf_add_tensor(source.get(), tensor);
        tensors.push_back(tensor);
    }
    if (!t.assert_true("write SAM fixture", gguf_write_to_file(source.get(), files.input.c_str(), false))) {
        return;
    }
    const llama_ftype types[] = {
        LLAMA_FTYPE_MOSTLY_F16, LLAMA_FTYPE_MOSTLY_BF16, LLAMA_FTYPE_MOSTLY_Q8_0,
        LLAMA_FTYPE_MOSTLY_Q3_K_S, LLAMA_FTYPE_MOSTLY_Q3_K_M,
        LLAMA_FTYPE_MOSTLY_Q4_0, LLAMA_FTYPE_MOSTLY_Q4_K_M,
    };
    for (llama_ftype type : types) {
        llama_model_quantize_params params = llama_model_quantize_default_params();
        params.ftype = type;
        params.nthread = 1;
        if (!t.assert_equal("quantize SAM fixture", 0u, llama_model_quantize(files.input.c_str(), files.output.c_str(), &params))) {
            continue;
        }
        ggml_context * output_ctx = nullptr;
        gguf_context_ptr output(gguf_init_from_file(files.output.c_str(), {false, &output_ctx}));
        ggml_context_ptr data_ctx(output_ctx);
        if (!t.assert_true("read quantized SAM fixture", output != nullptr && data_ctx != nullptr)) {
            continue;
        }
        ggml_tensor * matrix = ggml_get_tensor(data_ctx.get(), names[4]);
        if (t.assert_true("ordinary matrix exists", matrix != nullptr)) {
            t.assert_true("ordinary matrix changes type", matrix->type != GGML_TYPE_F32);
        }
        for (int i = 0; i < 4; ++i) {
            ggml_tensor * tensor = ggml_get_tensor(data_ctx.get(), names[i]);
            if (!t.assert_true("SAM relative position exists", tensor != nullptr) ||
                !t.assert_equal("SAM relative position remains F32", GGML_TYPE_F32, tensor->type)) {
                continue;
            }
            t.assert_true("SAM relative position values unchanged", ggml_nbytes(tensor) == ggml_nbytes(tensors[i]) &&
                std::memcmp(tensor->data, tensors[i]->data, ggml_nbytes(tensor)) == 0);
            // DeepSeek OCR resizes these tables before gathering attention positions.
            ggml_tensor * cur = ggml_cont(ctx.get(), ggml_permute(ctx.get(), tensor, 1, 0, 2, 3));
            cur = ggml_reshape_3d(ctx.get(), cur, tensor->ne[1], 1, tensor->ne[0]);
            cur = ggml_interpolate(ctx.get(), cur, tensor->ne[1] + 3, 1, tensor->ne[0], 1, GGML_SCALE_MODE_BILINEAR);
            t.assert_equal("SAM interpolation graph type", GGML_TYPE_F32, cur->type);
        }
    }
}

//
// mtmd_helper decode limits
//

static void put_le16(std::vector<unsigned char> & out, uint32_t v) {
    out.push_back(v & 0xff);
    out.push_back((v >> 8) & 0xff);
}

static void put_le32(std::vector<unsigned char> & out, uint32_t v) {
    put_le16(out, v & 0xffff);
    put_le16(out, v >> 16);
}

static void put_tag(std::vector<unsigned char> & out, const char * tag) {
    out.insert(out.end(), tag, tag + 4);
}

struct decoded_media {
    mtmd_helper_bitmap_status status;
    uint32_t nx = 0; // samples for audio
    uint32_t ny = 0;
};

static decoded_media decode_media(const std::vector<unsigned char> & buf, int audio_sample_rate,
                                  uint64_t max_audio_frames, uint64_t max_image_pixels) {
    mtmd_helper_init_opt opt = mtmd_helper_init_opt_default();
    opt.max_audio_frames = max_audio_frames;
    opt.max_image_pixels = max_image_pixels;
    // no model: the image and audio paths only need the sample rate from the context
    auto res = mtmd_helper_bitmap_init_from_buf_impl(nullptr, audio_sample_rate, buf.data(), buf.size(), false, opt);
    mtmd::bitmap_ptr bitmap(res.bitmap);
    decoded_media out = { res.status, 0, 0 };
    if (bitmap) {
        out.nx = mtmd_bitmap_get_nx(bitmap.get());
        out.ny = mtmd_bitmap_get_ny(bitmap.get());
    }
    return out;
}

static const char * status_name(mtmd_helper_bitmap_status status) {
    switch (status) {
        case MTMD_HELPER_BITMAP_OK:              return "ok";
        case MTMD_HELPER_BITMAP_FAILED:          return "failed";
        case MTMD_HELPER_BITMAP_AUDIO_TOO_LONG:  return "audio too long";
        case MTMD_HELPER_BITMAP_IMAGE_TOO_LARGE: return "image too large";
    }
    return "unknown";
}

// mono 16-bit PCM; claimed_data_bytes is what the data chunk header says it holds
static std::vector<unsigned char> make_wav(uint32_t sample_rate, uint32_t n_samples, uint32_t claimed_data_bytes) {
    std::vector<unsigned char> wav;
    put_tag(wav, "RIFF");
    put_le32(wav, 36 + claimed_data_bytes);
    put_tag(wav, "WAVE");
    put_tag(wav, "fmt ");
    put_le32(wav, 16);
    put_le16(wav, 1); // PCM
    put_le16(wav, 1); // mono
    put_le32(wav, sample_rate);
    put_le32(wav, sample_rate * 2);
    put_le16(wav, 2);  // block align
    put_le16(wav, 16); // bits per sample
    put_tag(wav, "data");
    put_le32(wav, claimed_data_bytes);
    for (uint32_t i = 0; i < n_samples; i++) {
        put_le16(wav, (i * 1000) & 0xffff);
    }
    return wav;
}

// MPEG-1 Layer III, 44.1 kHz mono, bitrate index 0 (free format): the frame size is not in the header
static std::vector<unsigned char> make_mp3_free_format(int n_frames) {
    const size_t frame_bytes = 418; // ~128 kbps: 144 * 128000 / 44100 = 417.96 bytes per frame
    std::vector<unsigned char> mp3;
    for (int i = 0; i < n_frames; i++) {
        const size_t start = mp3.size();
        mp3.push_back(0xff);
        mp3.push_back(0xfb); // MPEG-1, Layer III, no CRC
        mp3.push_back(0x00); // bitrate index 0, 44.1 kHz, no padding
        mp3.push_back(0xc0); // mono
        mp3.resize(start + frame_bytes, 0); // empty side info and main data: silence
    }
    return mp3;
}

// 24-bit BMP; only the header is written when with_pixels is false
static std::vector<unsigned char> make_bmp(int32_t width, int32_t height, bool with_pixels) {
    const uint32_t ppm_72_dpi  = 2835; // 72 DPI in pixels per metre
    const uint32_t row_bytes   = ((uint32_t) width * 3 + 3) & ~3u;
    const uint32_t pixel_bytes = row_bytes * (uint32_t) std::abs(height);
    std::vector<unsigned char> bmp;
    bmp.push_back('B');
    bmp.push_back('M');
    put_le32(bmp, 54 + pixel_bytes);
    put_le32(bmp, 0);
    put_le32(bmp, 54); // pixel data offset
    put_le32(bmp, 40); // BITMAPINFOHEADER
    put_le32(bmp, (uint32_t) width);
    put_le32(bmp, (uint32_t) height);
    put_le16(bmp, 1);  // planes
    put_le16(bmp, 24); // bits per pixel
    put_le32(bmp, 0);  // BI_RGB
    put_le32(bmp, pixel_bytes);
    put_le32(bmp, ppm_72_dpi); // horizontal resolution
    put_le32(bmp, ppm_72_dpi); // vertical resolution
    put_le32(bmp, 0);
    put_le32(bmp, 0);
    if (with_pixels) {
        bmp.resize(bmp.size() + pixel_bytes, 0x80);
    }
    return bmp;
}

MAKE_TEST(test_helper_audio_limit_wav_data_chunk) {
    // the header claims just under 2 GB (~1 billion 16-bit samples), the file holds 1600: the decoder measures what it holds
    const uint32_t sample_rate   = 16000;
    const uint32_t n_samples     = 1600;
    const uint32_t claimed_bytes = 0x7ffffff0;
    const auto wav = make_wav(sample_rate, n_samples, claimed_bytes);

    auto res = decode_media(wav, sample_rate, n_samples, 0);
    t.assert_equal("status at the limit", std::string("ok"), std::string(status_name(res.status)));
    t.assert_equal("samples", n_samples, res.nx);

    res = decode_media(wav, sample_rate, n_samples - 1, 0);
    t.assert_equal("status over the limit", std::string("audio too long"), std::string(status_name(res.status)));
}

MAKE_TEST(test_helper_audio_limit_wav_sample_rate) {
    const uint32_t model_rate   = 16000;
    const uint64_t ten_minutes  = 600 * model_rate;

    // 1000 samples declared at 1 Hz (a 2 KB file) resample to 1000 s at the model's rate (64 MB of floats); the same at 64 KB would be 4 GB
    auto res = decode_media(make_wav(1, 1000, 2000), model_rate, ten_minutes, 0);
    t.assert_equal("status", std::string("audio too long"), std::string(status_name(res.status)));

    // 10 samples at 1 Hz are 10 s, ~160000 samples at the model's rate
    const auto wav = make_wav(1, 10, 20);
    res = decode_media(wav, model_rate, 0, 0);
    if (!t.assert_equal("status without a limit", std::string("ok"), std::string(status_name(res.status)))) {
        return;
    }
    const uint32_t n_samples = res.nx;
    t.assert_true("resampled to ~160000 samples, got " + std::to_string(n_samples), n_samples > 150000);

    res = decode_media(wav, model_rate, n_samples, 0);
    t.assert_equal("status at the limit", std::string("ok"), std::string(status_name(res.status)));

    res = decode_media(wav, model_rate, n_samples - 1, 0);
    t.assert_equal("status over the limit", std::string("audio too long"), std::string(status_name(res.status)));
}

MAKE_TEST(test_helper_audio_limit_mp3_free_format) {
    const auto mp3 = make_mp3_free_format(200);

    // no limit: the decoder counts the frames by decoding them
    auto res = decode_media(mp3, 16000, 0, 0);
    if (!t.assert_equal("status without a limit", std::string("ok"), std::string(status_name(res.status)))) {
        return;
    }
    const uint32_t n_samples = res.nx;
    t.assert_true("decodes several seconds, got " + std::to_string(n_samples), n_samples > 5 * 16000);

    res = decode_media(mp3, 16000, n_samples, 0);
    t.assert_equal("status at the limit", std::string("ok"), std::string(status_name(res.status)));
    t.assert_equal("samples at the limit", n_samples, res.nx);

    res = decode_media(mp3, 16000, n_samples - 1, 0);
    t.assert_equal("status over the limit", std::string("audio too long"), std::string(status_name(res.status)));
}

MAKE_TEST(test_helper_audio_limit_counts_at_model_rate) {
    // the limit is in the model's samples: 1600 samples at 16 kHz are 2400 at 24 kHz
    const uint32_t file_rate     = 16000;
    const uint32_t model_rate    = 24000;
    const uint32_t file_samples  = 1600;
    const uint32_t model_samples = file_samples * model_rate / file_rate;
    const auto wav = make_wav(file_rate, file_samples, file_samples * 2);

    auto res = decode_media(wav, model_rate, model_samples, 0);
    t.assert_equal("status at the limit", std::string("ok"), std::string(status_name(res.status)));
    t.assert_equal("samples", model_samples, res.nx);

    res = decode_media(wav, model_rate, model_samples - 1, 0);
    t.assert_equal("status over the limit", std::string("audio too long"), std::string(status_name(res.status)));
}

MAKE_TEST(test_helper_image_limit) {
    const int32_t  width    = 4;
    const int32_t  height   = 2;
    const uint64_t n_pixels = width * height;
    const auto small_bmp = make_bmp(width, height, true);

    auto res = decode_media(small_bmp, -1, 0, 0);
    t.assert_equal("status without a limit", std::string("ok"), std::string(status_name(res.status)));

    res = decode_media(small_bmp, -1, 0, n_pixels);
    t.assert_equal("status at the limit", std::string("ok"), std::string(status_name(res.status)));
    t.assert_equal("width", (uint32_t) width, res.nx);
    t.assert_equal("height", (uint32_t) height, res.ny);

    res = decode_media(small_bmp, -1, 0, n_pixels - 1);
    t.assert_equal("status over the limit", std::string("image too large"), std::string(status_name(res.status)));

    // a top-down BMP stores a negative height, which must not turn the size negative and let it through
    const auto top_down_bmp = make_bmp(width, -height, true);
    res = decode_media(top_down_bmp, -1, 0, n_pixels);
    t.assert_equal("top-down status at the limit", std::string("ok"), std::string(status_name(res.status)));

    res = decode_media(top_down_bmp, -1, 0, n_pixels - 1);
    t.assert_equal("top-down status over the limit", std::string("image too large"), std::string(status_name(res.status)));

    // only a header, which claims 20000x20000 (1.2 GB of RGB): rejected from the header, so nothing is allocated
    const int32_t claimed_side = 20000;
    res = decode_media(make_bmp(claimed_side, claimed_side, false), -1, 0, (uint64_t) claimed_side * claimed_side - 1);
    t.assert_equal("oversized header", std::string("image too large"), std::string(status_name(res.status)));
}

MAKE_TEST(qwen3tts_packed_qkv_storage) {
    constexpr int64_t width = 32;
    constexpr int64_t q_rows = 3;
    constexpr int64_t kv_rows = 2;
    ggml_context_ptr meta(ggml_init({3 * ggml_tensor_overhead(), nullptr, true}));
    ggml_context_ptr weights(ggml_init({4 * ggml_tensor_overhead(), nullptr, true}));
    std::array<ggml_tensor *, 3> projections{
        ggml_new_tensor_2d(meta.get(), GGML_TYPE_Q8_0, width, q_rows),
        ggml_new_tensor_2d(meta.get(), GGML_TYPE_Q8_0, width, kv_rows),
        ggml_new_tensor_2d(meta.get(), GGML_TYPE_Q8_0, width, kv_rows),
    };
    auto * packed = mtmd_qwen3tts_pack_qkv(weights.get(), projections, false);
    if (!t.assert_true("packed weight exists", packed != nullptr)) {
        return;
    }
    auto * buft = ggml_backend_cpu_buffer_type();
    ggml_backend_buffer_ptr buffer(ggml_backend_alloc_ctx_tensors_from_buft(weights.get(), buft));
    if (!t.assert_true("packed weight buffer allocated", buffer != nullptr)) {
        return;
    }
    const size_t packed_bytes = GGML_PAD(ggml_backend_buft_get_alloc_size(buft, packed), ggml_backend_buft_get_alignment(buft));
    t.assert_equal("buffer holds only the packed weight", packed_bytes, ggml_backend_buffer_get_size(buffer.get()));

    std::vector<uint8_t> expected;
    for (auto * projection : projections) {
        t.assert_true("projection aliases packed weight", projection->view_src == packed && projection->buffer == packed->buffer);
        t.assert_equal("projection byte offset", expected.size(), projection->view_offs);
        std::vector<uint8_t> data(ggml_nbytes(projection), static_cast<uint8_t>(expected.size() + 1));
        ggml_backend_tensor_set(projection, data.data(), 0, data.size());
        expected.insert(expected.end(), data.begin(), data.end());
    }
    std::vector<uint8_t> actual(ggml_nbytes(packed));
    ggml_backend_tensor_get(packed, actual.data(), 0, actual.size());
    t.assert_true("projection writes fill packed rows in order", actual == expected);
}

//
// main
//

int main(int argc, char ** argv) {
    testing t(std::cout);
    t.verbose = true;

    // the audio preprocessors run on the CPU backend
    ggml_backend_load_all();

    // the video helper logs every frame at debug level
    mtmd_helper_log_set([](ggml_log_level level, const char * text, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) {
            fputs(text, stderr);
        }
    }, nullptr);

    // usage: test-mtmd-impl [filter_regex]
    for (int i = 1; i < argc; i++) {
        t.set_filter(argv[i]);
    }

    for (const auto & e : test_registry::all()) {
        t.test(e.name, e.fn);
    }

    return t.summary();
}
