#include "common.h"
#include "ggml-cpp.h"
#include "llama-ext.h"
#include "llama-kv-cache.h"
#include "llama-io.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iterator>
#include <memory>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static constexpr uint32_t TEST_LAYER     = 0;
static constexpr uint32_t TEST_KV_SIZE   = 4;
static constexpr uint32_t TEST_N_SEQ_MAX = 1;
static constexpr uint32_t TEST_N_HEAD    = 2;
static constexpr uint32_t TEST_N_HEAD_KV = 2;
static constexpr uint32_t TEST_HEAD_DIM  = 128;
static constexpr uint32_t TEST_N_ROT     = 64;
static constexpr uint32_t TEST_N_TOKENS  = 3;
static constexpr uint32_t TEST_N_POS     = 4;

static constexpr llama_seq_id TEST_SEQ_ID = 0;
static constexpr llama_pos IMAGE_T_ORIGIN = 100;
static constexpr llama_pos IMAGE_Y_ORIGIN = 30;
static constexpr llama_pos IMAGE_X_ORIGIN = 10;
static constexpr llama_pos IMAGE_SHIFT    = -17;

static constexpr uint32_t T_AXIS     = 0;
static constexpr uint32_t Y_AXIS     = 1;
static constexpr uint32_t X_AXIS     = 2;
static constexpr uint32_t OTHER_AXIS = 3;

class vector_writer : public llama_io_write_i {
public:
    void write(const void * src, size_t size) override {
        const auto * bytes = static_cast<const uint8_t *>(src);
        data.insert(data.end(), bytes, bytes + size);
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        const size_t start = data.size();
        data.resize(start + size);
        ggml_backend_tensor_get(tensor, data.data() + start, offset, size);
    }

    size_t n_bytes() override {
        return data.size();
    }

    std::vector<uint8_t> data;
};

class vector_reader : public llama_io_read_i {
public:
    explicit vector_reader(const std::vector<uint8_t> & bytes) : data(bytes) {}

    const uint8_t * read(size_t size) override {
        if (offset + size > data.size()) {
            throw std::runtime_error("vector_reader: read past end");
        }
        const uint8_t * result = data.data() + offset;
        offset += size;
        return result;
    }

    void read_to(void * dst, size_t size) override {
        memcpy(dst, read(size), size);
    }

    size_t n_bytes() override {
        return offset;
    }

private:
    const std::vector<uint8_t> & data;
    size_t offset = 0;
};

static std::unique_ptr<llama_model> make_test_model(enum llama_rope_type rope_type = LLAMA_ROPE_TYPE_IMROPE, bool no_alloc = true) {
    llama_model_params params = llama_model_default_params();
    params.no_alloc = no_alloc;
    auto model = std::make_unique<llama_model>(params);

    llama_hparams & hparams = model->hparams;
    hparams.n_ctx_train          = 512;
    hparams.n_embd               = TEST_N_HEAD * TEST_HEAD_DIM;
    hparams.n_layer_all          = 1;
    hparams.n_head_arr[0]        = TEST_N_HEAD;
    hparams.n_head_kv_arr[0]     = TEST_N_HEAD_KV;
    hparams.n_embd_head_k_full   = TEST_HEAD_DIM;
    hparams.n_embd_head_v_full   = TEST_HEAD_DIM;
    hparams.n_rot_full           = TEST_N_ROT;
    hparams.rope_type            = rope_type;
    hparams.rope_freq_base_train = 1000000.0f;
    hparams.rope_freq_scale_train = 1.0f;
    hparams.rope_sections        = { 16, 24, 24, 0 };

    // the cache reads the per-layer FP8 cache scales
    model->layers.resize(hparams.n_layer_all);

    return model;
}

static llama_kv_cache make_test_cache(const llama_model & model, ggml_type type_k, uint32_t kv_size = TEST_KV_SIZE,
                                      uint32_t n_seq_max = TEST_N_SEQ_MAX, bool unified = true,
                                      uint32_t n_swa = 0, llama_swa_type swa_type = LLAMA_SWA_TYPE_NONE) {
    return llama_kv_cache(
            model,
            model.no_alloc(),
            model.hparams,
            type_k,
            GGML_TYPE_F16,
            /* v_trans = */ false,
            /* offload = */ false,
            unified,
            kv_size,
            n_seq_max,
            n_swa,
            swa_type,
            /* mem_other = */ nullptr,
            /* filter    = */ {},
            /* reuse     = */ {},
            /* share     = */ {});
}

static llama_ubatch make_image_grid_ubatch() {
    llama_ubatch ubatch = {};
    ubatch.data = std::make_shared<llama_ubatch::data_t>();

    auto & data = *ubatch.data;
    data.token.resize(TEST_N_TOKENS);
    data.pos.resize(TEST_N_TOKENS * TEST_N_POS);
    data.n_seq_id.resize(TEST_N_TOKENS, 1);
    data.seq_id.resize(TEST_N_TOKENS);
    data.seq_id_data.resize(TEST_N_TOKENS, TEST_SEQ_ID);
    data.seq_id_unq.push_back(TEST_SEQ_ID);
    // assign() fill-constructs the buffer; resize(n, 0) on this int8_t vector trips a
    // -Wstringop-overflow false positive on GCC 16 (-O3) via _M_fill_append's move path.
    data.output.assign(TEST_N_TOKENS, 0);

    for (uint32_t i = 0; i < TEST_N_TOKENS; ++i) {
        data.seq_id[i] = &data.seq_id_data[i];
        data.pos[i + TEST_N_TOKENS * T_AXIS]     = IMAGE_T_ORIGIN;
        data.pos[i + TEST_N_TOKENS * Y_AXIS]     = IMAGE_Y_ORIGIN + i / 2;
        data.pos[i + TEST_N_TOKENS * X_AXIS]     = IMAGE_X_ORIGIN + i % 2;
        data.pos[i + TEST_N_TOKENS * OTHER_AXIS] = 0;
    }

    ubatch.b_equal_seqs = false;
    ubatch.n_tokens     = TEST_N_TOKENS;
    ubatch.n_seq_tokens = TEST_N_TOKENS;
    ubatch.n_seqs       = 1;
    ubatch.n_seqs_unq   = 1;
    ubatch.n_pos        = TEST_N_POS;
    ubatch.token        = data.token.data();
    ubatch.pos          = data.pos.data();
    ubatch.n_seq_id     = data.n_seq_id.data();
    ubatch.seq_id       = data.seq_id.data();
    ubatch.seq_id_unq   = data.seq_id_unq.data();
    ubatch.output       = data.output.data();

    return ubatch;
}

static llama_kv_cache::slot_info make_slot_info() {
    llama_kv_cache::slot_info sinfo;
    sinfo.s0 = 0;
    sinfo.s1 = 0;
    sinfo.strm = { 0 };
    sinfo.idxs = { { 0, 1, 2 } };
    return sinfo;
}

static std::vector<uint8_t> write_sequence_state(const llama_kv_cache & kv) {
    vector_writer writer;
    kv.state_write(writer, TEST_SEQ_ID);
    return std::move(writer.data);
}

static void read_sequence_state(llama_kv_cache & kv, const std::vector<uint8_t> & bytes) {
    vector_reader reader(bytes);
    kv.state_read(reader, TEST_SEQ_ID);
    GGML_ASSERT(reader.n_bytes() == bytes.size());
}

static void test_mrope_k_shift_input_layout() {
    auto model = make_test_model();
    llama_kv_cache kv = make_test_cache(*model, GGML_TYPE_F16);

    const llama_ubatch ubatch = make_image_grid_ubatch();
    kv.apply_ubatch(make_slot_info(), ubatch);
    kv.seq_add(TEST_SEQ_ID, 0, 200, IMAGE_SHIFT);

    std::vector<int32_t> data(TEST_KV_SIZE * TEST_N_POS);

    kv.set_input_k_shift_data(data.data());

    for (uint32_t i = 0; i < TEST_N_TOKENS; ++i) {
        GGML_ASSERT(data[i + TEST_KV_SIZE * T_AXIS]     == IMAGE_SHIFT);
        GGML_ASSERT(data[i + TEST_KV_SIZE * Y_AXIS]     == IMAGE_SHIFT);
        GGML_ASSERT(data[i + TEST_KV_SIZE * X_AXIS]     == IMAGE_SHIFT);
        GGML_ASSERT(data[i + TEST_KV_SIZE * OTHER_AXIS] == 0);
    }
    for (uint32_t dim = 0; dim < TEST_N_POS; ++dim) {
        GGML_ASSERT(data[TEST_N_TOKENS + TEST_KV_SIZE * dim] == 0);
    }
}

static void test_quantized_k_shift_width_pads_to_block() {
    auto model = make_test_model();

    llama_kv_cache f16_cache = make_test_cache(*model, GGML_TYPE_F16);
    GGML_ASSERT(f16_cache.get_k_shift_width(TEST_LAYER) == TEST_N_ROT);

    llama_kv_cache q8_cache = make_test_cache(*model, GGML_TYPE_Q8_0);
    GGML_ASSERT(q8_cache.get_k_shift_width(TEST_LAYER) == TEST_N_ROT);

    llama_kv_cache tbq_cache = make_test_cache(*model, GGML_TYPE_TBQ4_0);
    GGML_ASSERT(tbq_cache.get_k_shift_width(TEST_LAYER) == TEST_HEAD_DIM);

    llama_kv_cache pq_cache = make_test_cache(*model, GGML_TYPE_PQ4_0);
    GGML_ASSERT(pq_cache.get_k_shift_width(TEST_LAYER) == TEST_HEAD_DIM);
}

static void test_sequence_state_roundtrip_preserves_mrope_ext() {
    auto model = make_test_model(LLAMA_ROPE_TYPE_IMROPE, false);

    llama_kv_cache source = make_test_cache(*model, GGML_TYPE_F16);
    source.apply_ubatch(make_slot_info(), make_image_grid_ubatch());

    const std::vector<uint8_t> saved = write_sequence_state(source);

    llama_kv_cache restored = make_test_cache(*model, GGML_TYPE_F16);
    read_sequence_state(restored, saved);

    const std::vector<uint8_t> resaved = write_sequence_state(restored);
    GGML_ASSERT(resaved == saved);
}

// upstream (ggml-org/llama.cpp#28392): FP8 KV cache support checks and shared K/V cache scales
static void init_model(llama_model & model, uint32_t n_layer) {
    model.hparams = {};
    model.hparams.n_layer_all = n_layer;
    model.hparams.n_embd_head_k_full = 4;
    model.hparams.n_embd_head_v_full = 4;
    model.hparams.n_head_arr.fill(1);
    model.hparams.n_head_kv_arr.fill(1);
    std::iota(model.hparams.kv_source_impl.begin(), model.hparams.kv_source_impl.end(), 0);
    model.layers.resize(n_layer);
}

static void test_fp8_cache_support() {
    for (int bit = 0; bit < 64; ++bit) {
        GGML_ASSERT(ctz64(uint64_t{1} << bit) == bit);
        GGML_ASSERT(ctz64(UINT64_MAX << bit) == bit);
    }


    {
        std::string errors;
        llama_log_set([](ggml_log_level level, const char * text, void * user_data) {
            if (level == GGML_LOG_LEVEL_ERROR) {
                *static_cast<std::string *>(user_data) += text;
            }
        }, &errors);

        for (llm_arch arch : { LLM_ARCH_DEEPSEEK2, LLM_ARCH_DEEPSEEK32, LLM_ARCH_DEEPSEEK4,
                LLM_ARCH_DEEPSEEK41, LLM_ARCH_GLM_DSA, LLM_ARCH_GLM5_NEXT, LLM_ARCH_DOTS3NOTE,
                LLM_ARCH_MISTRAL_LARGE4, LLM_ARCH_HY_V4, LLM_ARCH_MINIMAX_M3, LLM_ARCH_QWEN4EXP,
                LLM_ARCH_DFLASH }) {
            std::unique_ptr<llama_model> model(llama_model_create(arch, llama_model_default_params()));
            init_model(*model, 1);
            if (arch == LLM_ARCH_DEEPSEEK2) {
                model->hparams.n_embd_head_k_mla_impl = 4;
                model->hparams.n_embd_head_v_mla_impl = 4;
            }

            for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                    if (type_k == GGML_TYPE_F16 && type_v == GGML_TYPE_F16) {
                        continue;
                    }
                    auto params = llama_context_default_params();
                    params.type_k = type_k;
                    params.type_v = type_v;
                    errors.clear();
                    llama_context * ctx = llama_init_from_model(model.get(), params);
                    GGML_ASSERT(ctx == nullptr);
                    if (type_k == type_v || (!model->hparams.is_mla() && arch != LLM_ARCH_DEEPSEEK4 && arch != LLM_ARCH_DEEPSEEK41)) {
                        GGML_ASSERT(errors.find("FP8 cache is not supported for architecture") != std::string::npos);
                    } else {
                        GGML_ASSERT(errors.find("model does not support different K") != std::string::npos);
                    }
                }
            }
        }

        llama_log_set(nullptr, nullptr);
    }

    {
        std::unique_ptr<llama_model> target(llama_model_create(LLM_ARCH_GEMMA4, llama_model_default_params()));
        std::unique_ptr<llama_model> assistant(llama_model_create(LLM_ARCH_GEMMA4_ASSISTANT, llama_model_default_params()));
        init_model(*target, 3);
        init_model(*assistant, 2);

        ggml_context_ptr ctx(ggml_init({ 4096, nullptr, false }));
        target->layers[2].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        target->layers[2].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].k_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[0].v_cache_s = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 1);
        assistant->layers[1].k_cache_s = assistant->layers[0].k_cache_s;
        assistant->layers[1].v_cache_s = assistant->layers[0].v_cache_s;
        *static_cast<float *>(target->layers[2].k_cache_s->data) = 0.5f;
        *static_cast<float *>(target->layers[2].v_cache_s->data) = 0.25f;
        *static_cast<float *>(assistant->layers[0].k_cache_s->data) = 2.0f;
        *static_cast<float *>(assistant->layers[0].v_cache_s->data) = 4.0f;

        for (ggml_type type_k : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
            for (ggml_type type_v : { GGML_TYPE_F16, GGML_TYPE_F8_E4M3 }) {
                llama_kv_cache source(*target, false, target->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, nullptr, nullptr,
                        [](uint32_t il) { return il == 0 ? 2 : -1; }, nullptr);
                llama_kv_cache shared(*assistant, false, assistant->hparams, type_k, type_v,
                        false, false, true, 32, 1, 0, LLAMA_SWA_TYPE_NONE, &source, nullptr, nullptr,
                        [](int32_t il) { return il == 0 ? 2 : 1; });

                GGML_ASSERT(source.get_k_scale(2) == (type_k == GGML_TYPE_F8_E4M3 ? target->layers[2].k_cache_s : nullptr));
                GGML_ASSERT(source.get_v_scale(2) == (type_v == GGML_TYPE_F8_E4M3 ? target->layers[2].v_cache_s : nullptr));
                GGML_ASSERT(source.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(source.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_storage(0) == source.get_k_storage(2));
                GGML_ASSERT(shared.get_k_scale(0) == source.get_k_scale(2));
                GGML_ASSERT(shared.get_v_scale(0) == source.get_v_scale(2));
                GGML_ASSERT(shared.get_k_scale(1) == nullptr);
                GGML_ASSERT(shared.get_v_scale(1) == nullptr);
            }
        }
    }

}

static void check_kv_padding(llama_kv_cache & kv, uint32_t width, uint32_t expected) {
    kv.clear(false);
    llama_batch_allocr balloc(1);
    auto ubatch = balloc.ubatch_reserve(width, TEST_N_SEQ_MAX);
    std::iota(ubatch.pos, ubatch.pos + width, 0);
    std::fill_n(ubatch.n_seq_id, width, 1);
    std::fill_n(ubatch.seq_id, width, ubatch.seq_id_unq);
    const auto slot = kv.find_slot(ubatch, false);
    GGML_ASSERT(!slot.empty());
    kv.apply_ubatch(slot, ubatch);

    const auto dense = kv.get_n_kv(slot);
    const auto rows  = kv.get_n_kv_rows(ubatch);
    if (dense != expected || rows != expected) {
        GGML_ABORT("width %u: dense KV %u, gathered KV %u, expected %u", width, dense, rows, expected);
    }
}

static void test_graph_slot_kv_padding() {
    constexpr uint32_t base_pad = 256;
    constexpr uint32_t slot_pad = 1024;
    constexpr uint32_t small_width_max = 16;
    auto model = make_test_model();

    const auto saved = common_get_env("LLAMA_GRAPH_SLOTS");
    common_set_env("LLAMA_GRAPH_SLOTS", "");
    auto default_kv = make_test_cache(*model, GGML_TYPE_F16, 2 * slot_pad);
    common_set_env("LLAMA_GRAPH_SLOTS", "0");
    auto no_slots_kv = make_test_cache(*model, GGML_TYPE_F16, 2 * slot_pad);
    common_set_env("LLAMA_GRAPH_SLOTS", saved);

    check_kv_padding(default_kv,  small_width_max,     slot_pad);
    check_kv_padding(default_kv,  small_width_max + 1, base_pad);
    check_kv_padding(no_slots_kv, 1,                   base_pad);
    check_kv_padding(no_slots_kv, small_width_max + 1, base_pad);
}

static constexpr uint32_t REL_POS_N_SEQS = 3;
static constexpr llama_pos REL_POS_WINDOW = 7;

static void fill_relative_pos_stream(llama_kv_cache & kv, llama_seq_id seq, std::mt19937 & rng) {
    const uint32_t stream = kv.get_stream(seq);
    llama_kv_cache::slot_info slot{stream, stream, {seq}, {{0, 2}}};
    // Keep cell 1 empty even in a dense draw, and place one live cell beyond the tested prefix.
    for (uint32_t j = 3; j + 1 < kv.get_size(); ++j) {
        if (rng() % 2) {
            slot.idxs[0].push_back(j);
        }
    }
    slot.idxs[0].push_back(kv.get_size() - 1);

    llama_batch_allocr balloc(1);
    auto batch = balloc.ubatch_reserve(slot.size(), 1);
    batch.seq_idx[0] = -1;
    batch.seq_idx[seq] = 0;
    batch.seq_id_unq[0] = seq;
    std::fill_n(batch.n_seq_id, batch.n_tokens, 1);
    std::fill_n(batch.seq_id, batch.n_tokens, batch.seq_id_unq);
    batch.pos[0] = seq; // distinguishes streams even if the random draws coincide
    batch.pos[1] = INT32_MAX;
    for (uint32_t i = 2; i < batch.n_tokens; ++i) {
        const llama_pos offset = rng() % kv.get_size();
        batch.pos[i] = rng() % 2 ? offset : INT32_MAX - offset;
    }
    kv.apply_ubatch(slot, batch);
}

static llama_ubatch make_relative_pos_queries(llama_pos lo, llama_pos hi) {
    constexpr llama_pos positions[] = {
        INT32_MIN, -1, 0, 1, REL_POS_WINDOW - 1, REL_POS_WINDOW, REL_POS_WINDOW + 1, INT32_MAX - 1, INT32_MAX,
    };
    llama_batch_allocr balloc(1);
    auto batch = balloc.ubatch_reserve(sizeof(positions)/sizeof(positions[0]), REL_POS_N_SEQS);
    batch.b_equal_seqs = false;
    batch.n_seq_tokens = 1;
    batch.n_seqs = batch.n_tokens;
    auto & ids = batch.data->seq_id_data;
    ids.resize(2 * batch.n_tokens);
    for (uint32_t i = 0; i < batch.n_tokens; ++i) {
        const llama_pos pos = positions[i / REL_POS_N_SEQS];
        batch.pos[i] = std::clamp(pos, lo, hi);
        batch.seq_id[i] = &ids[2*i];
        batch.n_seq_id[i] = i % 2 ? 1 : 2;
        batch.seq_id[i][0] = i % REL_POS_N_SEQS;
        batch.seq_id[i][1] = (i + 1) % REL_POS_N_SEQS;
    }
    return batch;
}

static std::vector<int32_t> reference_relative_pos(const llama_kv_cache & kv, const llama_ubatch & batch,
                                                   int64_t n_kv, uint32_t extent) {
    std::vector<int32_t> data(n_kv * batch.n_tokens);
    for (uint32_t i = 0; i < batch.n_tokens; ++i) {
        const auto & cells = kv.get_cells(batch.seq_id[i][0]);
        for (int64_t j = 0; j < n_kv; ++j) {
            const int64_t distance = cells.is_empty(j) ? -1 : int64_t(batch.pos[i]) - cells.pos_get(j);
            data[i*n_kv + j] = distance >= 0 && distance < extent ? distance : extent;
        }
    }
    return data;
}

static void check_relative_pos(const llama_kv_cache & kv, const llama_ubatch & batch, ggml_tensor * dst) {
    constexpr uint32_t extents[] = {0, 1, REL_POS_WINDOW, INT32_MAX, uint32_t(INT32_MAX) + 1, UINT32_MAX};
    for (uint32_t extent : extents) {
        const auto expected = reference_relative_pos(kv, batch, dst->ne[0], extent);
        ggml_backend_buffer_clear(dst->buffer, 0xa5);
        kv.set_input_relative_pos(dst, &batch, extent);
        const auto * actual = static_cast<const int32_t *>(dst->data);
        if (std::memcmp(actual, expected.data(), ggml_nbytes(dst)) != 0) {
            const auto k = std::mismatch(expected.begin(), expected.end(), actual).first - expected.begin();
            GGML_ABORT("relative position: extent %u, row %zu, cell %zu: expected %d, got %d",
                       extent, size_t(k / dst->ne[0]), size_t(k % dst->ne[0]), expected[k], actual[k]);
        }
    }
}

static void test_relative_pos() {
    constexpr uint32_t kv_size = 64;
    constexpr uint32_t n_kv = 37; // a truncated row with a tail
    const auto wide = make_relative_pos_queries(INT32_MIN, INT32_MAX);
    const auto narrow = make_relative_pos_queries(-1, INT32_MAX - 1);
    const auto empty_safe = make_relative_pos_queries(INT32_MIN, INT32_MAX - 1);
    ggml_context_ptr ctx(ggml_init({ggml_tensor_overhead(), nullptr, true}));
    auto * dst = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, n_kv, wide.n_tokens);
    ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
    GGML_ASSERT(buf && ggml_backend_buffer_is_host(buf.get()));

    auto model = make_test_model();
    std::mt19937 rng(12345);
    for (bool unified : {true, false}) {
        auto kv = make_test_cache(*model, GGML_TYPE_F16, kv_size, REL_POS_N_SEQS, unified);
        check_relative_pos(kv, narrow, dst);
        check_relative_pos(kv, empty_safe, dst);
        check_relative_pos(kv, wide, dst);
        for (uint32_t s = 0; s < kv.get_n_stream(); ++s) {
            fill_relative_pos_stream(kv, s, rng);
            check_relative_pos(kv, narrow, dst);
            check_relative_pos(kv, wide, dst);
        }
    }
}

enum class mask_layout {
    unified, split, mixed, shared, rows, alibi, mrope, empty,
    one_token, coupled,
    rows_split, // two slices with their own kv_rows lists on one unified cache
};

static constexpr uint32_t MASK_CACHE_SIZE = 64;
static constexpr uint32_t MASK_PREFIX     = 37; // includes a vector tail, excludes the last live cell
static constexpr llama_seq_id MASK_SEQ    = 1;  // split batches start on a nonzero physical stream

struct mask_case {
    llama_swa_type swa;
    uint32_t window;
    mask_layout layout;

    llama_pos width() const { return std::max(1u, window); }
    llama_pos center() const { return (MASK_CACHE_SIZE/width() + 2)*width(); } // a chunk boundary
};

static void fill_mask_stream(llama_kv_cache & kv, const mask_case & c, llama_seq_id seq, std::mt19937 & rng) {
    const auto p = c.center(), w = c.width();
    const llama_pos keys[] = {
        p-w, p-w+1, p-1, p, p+1, p-w/2-1, p-w/2, p+w/2, p+w/2+1, p+w, 0,
    };
    const uint32_t s = kv.get_stream(seq);
    llama_kv_cache::slot_info slot{s, s, {llama_seq_id(s)}, {{}}};
    for (uint32_t j = 0; j < kv.get_size(); ++j) {
        // Leave a hole after the boundary witnesses and randomize the remaining occupancy.
        if (j < std::size(keys) || j + 1 == kv.get_size() || (j > std::size(keys) && rng() % 2)) {
            slot.idxs[0].push_back(j);
        }
    }

    llama_batch_allocr balloc(TEST_N_POS);
    auto b = balloc.ubatch_reserve(slot.size(), 1);
    llama_seq_id owners[] = {seq, MASK_SEQ + 1};
    llama_seq_id shared[] = {MASK_SEQ - 1, seq};
    std::uniform_int_distribution<llama_pos> pos(0, 2*p);
    for (uint32_t i = 0; i < b.n_tokens; ++i) {
        const bool tail = slot.idxs[0][i] + 1 == kv.get_size();
        const bool foreign = c.layout != mask_layout::split && !tail && i >= std::size(keys) && (i == std::size(keys) || rng() % 2);
        b.n_seq_id[i] = c.layout == mask_layout::shared && i == 0 ? 2 : 1;
        b.seq_id[i] = b.n_seq_id[i] == 2 ? shared : owners + foreign;
        b.pos[i] = tail ? p : i < std::size(keys) ? keys[i] : pos(rng);
        b.pos[i + b.n_tokens*Y_AXIS] = 1;
        b.pos[i + b.n_tokens*X_AXIS] = 1 + i%2;
    }
    kv.apply_ubatch(slot, b);
}

static llama_ubatch make_mask_queries(const mask_case & c) {
    const auto p = c.center(), w = c.width();
    const llama_pos queries[] = {p, p-1, p+1, p+w+1, p-w/2, p, INT32_MAX, p};
    const bool mixed = c.layout == mask_layout::mixed;
    const bool split = c.layout == mask_layout::split || c.layout == mask_layout::rows_split;
    const bool coupled = c.layout == mask_layout::coupled;
    llama_batch_allocr balloc(TEST_N_POS);
    const uint32_t n = c.layout == mask_layout::one_token ? 1 : std::size(queries);
    auto b = balloc.ubatch_reserve(n, mixed || split ? 2 : 1);
    if (coupled) {
        b.data->seq_id_unq.resize(++b.n_seqs_unq);
        b.seq_id_unq = b.data->seq_id_unq.data();
    }
    std::fill_n(b.seq_idx, LLAMA_MAX_SEQ, -1);
    for (uint32_t s = 0; s < b.n_seqs_unq; ++s) {
        b.seq_id_unq[s] = MASK_SEQ + s;
        b.seq_idx[MASK_SEQ + s] = s;
    }
    if (mixed) {
        b.b_equal_seqs = false;
        b.n_seq_tokens = 1;
        b.n_seqs = b.n_tokens;
    }
    for (uint32_t i = 0; i < b.n_tokens; ++i) {
        const uint32_t s = mixed ? i%2 : i/std::size(queries);
        const uint32_t t = mixed ? i/2 : i%std::size(queries);
        b.n_seq_id[i] = coupled ? 2 : 1;
        b.seq_id[i]   = b.seq_id_unq + s;
        b.pos[i] = s && t == 0 ? 0 : queries[t]; // different sequence minima for SWA_FULL
        b.pos[i + b.n_tokens*Y_AXIS] = c.layout == mask_layout::mrope ? llama_pos(t%2) : INT32_MAX;
        b.pos[i + b.n_tokens*X_AXIS] = c.layout == mask_layout::mrope ? llama_pos(t + 1 == std::size(queries) ? 1 : 2) : INT32_MAX;
    }
    b.n_pos = c.layout == mask_layout::mrope ? TEST_N_POS : 1;
    return b;
}

static void apply_reference_2d_ties(const llama_kv_cache & kv, const llama_ubatch & b, ggml_tensor * reference) {
    for (uint32_t i = 0; i < b.n_tokens; ++i) {
        const auto & cells = kv.get_cells(b.seq_id[i][0]);
        const llama_pos x = b.pos[i + b.n_tokens*X_AXIS], y = b.pos[i + b.n_tokens*Y_AXIS];
        for (int32_t j = 0; j < reference->ne[0]; ++j) {
            if (!cells.is_empty(j) && cells.pos_get(j) == b.pos[i] && cells.ext_get(j).is_2d_gt(x, y)) {
                ggml_set_f32_1d(reference, i*reference->ne[0] + j, -INFINITY);
            }
        }
    }
}

static void check_mask_bytes(const llama_kv_cache & kv, const mask_case & c, const llama_hparams & hp,
                             const llama_ubatch & b, const llama_ubatch & generic, const llm_attn_mask & mask,
                             ggml_tensor * reference, bool causal) {
    const size_t bytes = ggml_nbytes(mask.raw);
    std::memset(mask.raw->data, 0xa5, bytes);
    int32_t * rows = mask.rows ? static_cast<int32_t *>(mask.rows->data) : nullptr;
    if (rows) {
        std::iota(rows, rows + mask.rows->ne[0], 0);
    }
    kv.set_input_attn_mask(mask, &b, causal);
    if (rows) {
        auto * last = rows + mask.rows->ne[0] - 1;
        GGML_ASSERT(*last == -1 && std::find(rows, last, int32_t(MASK_CACHE_SIZE - 1)) != last);
    }
    auto oracle = mask;
    oracle.raw = reference;
    std::memset(reference->data, 0x5a, bytes);
    kv.set_input_attn_mask(oracle, &generic, causal);
    if (b.is_pos_2d() && (causal || hp.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY)) {
        apply_reference_2d_ties(kv, b, reference);
    }
    const auto * expected = static_cast<const uint8_t *>(reference->data);
    const auto * actual = static_cast<const uint8_t *>(mask.raw->data);
    if (std::memcmp(expected, actual, bytes) != 0) {
        const size_t idx = (std::mismatch(expected, expected + bytes, actual).first - expected)/ggml_element_size(reference);
        const size_t row = idx/reference->ne[0], col = idx%reference->ne[0];
        GGML_ABORT("mask %s layout=%d swa=%d window=%u noncausal=%d causal=%d row=%zu col=%zu q=%d: expected %g, got %g",
                   ggml_type_name(reference->type), int(c.layout), int(c.swa), c.window, int(hp.non_causal_type), causal,
                   row, col, b.pos[row], ggml_get_f32_1d(reference, idx), ggml_get_f32_1d(mask.raw, idx));
    }
}

static void check_mask_case(llama_model & model, const mask_case & c, std::mt19937 & rng) {
    const bool split = c.layout == mask_layout::split;
    const bool rows = c.layout == mask_layout::rows || c.layout == mask_layout::rows_split;
    model.hparams.use_alibi = c.layout == mask_layout::alibi;
    auto kv = make_test_cache(model, GGML_TYPE_F16, MASK_CACHE_SIZE, MASK_SEQ + 2, !split, c.window, c.swa);
    const auto b = make_mask_queries(c);
    // 2D dispatch runs the original implementation. No cell follows (INT32_MAX, INT32_MAX),
    // so its spatial tie-break is inert; for spatial queries apply actual ties independently.
    auto generic = b.is_pos_2d() ? make_mask_queries({c.swa, c.window, mask_layout::unified}) : b;
    generic.n_pos = TEST_N_POS;
    if (c.layout != mask_layout::empty) {
        fill_mask_stream(kv, c, MASK_SEQ, rng);
        if (split) {
            fill_mask_stream(kv, c, MASK_SEQ + 1, rng);
        }
    }
    const int64_t n_stream = split || c.layout == mask_layout::rows_split ? 2 : 1;
    for (ggml_type type : {GGML_TYPE_F16, GGML_TYPE_F32}) {
        ggml_context_ptr ctx(ggml_init({3*ggml_tensor_overhead(), nullptr, true}));
        llm_attn_mask mask;
        mask.n_kv = MASK_CACHE_SIZE;
        mask.raw = ggml_new_tensor_4d(ctx.get(), type, rows ? MASK_CACHE_SIZE : MASK_PREFIX, b.n_tokens/n_stream, 1, n_stream);
        auto * reference = ggml_dup_tensor(ctx.get(), mask.raw);
        if (rows) {
            mask.rows = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_I32, mask.raw->ne[0], n_stream);
        }
        ggml_backend_buffer_ptr buf(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), ggml_backend_cpu_buffer_type()));
        GGML_ASSERT(buf && ggml_backend_buffer_is_host(buf.get()));
        for (auto mode : {LLAMA_NON_CAUSAL_TYPE_ALL, LLAMA_NON_CAUSAL_TYPE_SWA_FULL,
                          LLAMA_NON_CAUSAL_TYPE_SWA_ONLY, LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY}) {
            model.hparams.non_causal_type = mode;
            check_mask_bytes(kv, c, model.hparams, b, generic, mask, reference, false);
            check_mask_bytes(kv, c, model.hparams, b, generic, mask, reference, true);
        }
    }
}

static void test_attn_mask() {
    auto model = make_test_model();
    std::mt19937 rng(87451);
    for (auto layout : {mask_layout::unified, mask_layout::split, mask_layout::rows, mask_layout::rows_split}) {
        check_mask_case(*model, {LLAMA_SWA_TYPE_NONE, 0, layout}, rng);
        for (auto swa : {LLAMA_SWA_TYPE_NONE, LLAMA_SWA_TYPE_STANDARD, LLAMA_SWA_TYPE_CHUNKED, LLAMA_SWA_TYPE_SYMMETRIC}) {
            for (uint32_t w : {1u, 6u, 7u, MASK_CACHE_SIZE + 1}) {
                check_mask_case(*model, {swa, w, layout}, rng);
            }
        }
    }
    for (auto layout : {mask_layout::mixed, mask_layout::shared,
                        mask_layout::mrope, mask_layout::alibi, mask_layout::empty, mask_layout::one_token,
                        mask_layout::coupled}) {
        check_mask_case(*model, {LLAMA_SWA_TYPE_STANDARD, 7, layout}, rng);
    }
}

static constexpr llama_pos middle_pos = 2;
static constexpr llama_pos prefix_end = middle_pos + 1;
static constexpr uint32_t  window_size = 2;
static constexpr llama_seq_id other_seq = 1;

static void place_sparse_sequence(llama_kv_cache & kv) {
    auto ubatch = make_image_grid_ubatch();
    ubatch.n_pos = 1;
    ubatch.pos[0] = 0;
    ubatch.pos[1] = middle_pos;
    ubatch.pos[2] = 2 * middle_pos;
    kv.apply_ubatch(make_slot_info(), ubatch);
}

static bool read_checkpoint(const llama_kv_cache & kv, llama_seq_id seq, llama_pos end, vector_writer & out) {
    return kv.state_write_at(out, seq, LLAMA_STATE_SEQ_FLAGS_NONE, end);
}

static bool full_checkpoint_respects_hole(const llama_model & model, llama_seq_id remove_from) {
    auto kv = make_test_cache(model, GGML_TYPE_F16);
    place_sparse_sequence(kv);
    vector_writer before, after, incomplete;
    GGML_ASSERT(read_checkpoint(kv, TEST_SEQ_ID, middle_pos, before));
    kv.seq_rm(remove_from, middle_pos, prefix_end);
    return read_checkpoint(kv, TEST_SEQ_ID, middle_pos, after) && before.data == after.data &&
        !read_checkpoint(kv, TEST_SEQ_ID, prefix_end, incomplete);
}

static bool window_survives_empty_removal(const llama_model & model, llama_pos start) {
    auto kv = make_test_cache(model, GGML_TYPE_F16, TEST_KV_SIZE, TEST_N_SEQ_MAX, true, window_size, LLAMA_SWA_TYPE_STANDARD);
    place_sparse_sequence(kv);
    vector_writer before, after;
    GGML_ASSERT(read_checkpoint(kv, TEST_SEQ_ID, prefix_end, before));
    kv.seq_rm(TEST_SEQ_ID, start, middle_pos);
    return read_checkpoint(kv, TEST_SEQ_ID, prefix_end, after) && before.data == after.data;
}

static bool shared_shift_invalidates_window(const llama_model & model, bool divide) {
    auto kv = make_test_cache(model, GGML_TYPE_F16, TEST_KV_SIZE, other_seq + 1, true, window_size, LLAMA_SWA_TYPE_STANDARD);
    place_sparse_sequence(kv);
    kv.seq_cp(TEST_SEQ_ID, other_seq, -1, -1);
    vector_writer before, after;
    GGML_ASSERT(read_checkpoint(kv, other_seq, prefix_end, before));
    if (divide) {
        kv.seq_div(TEST_SEQ_ID, middle_pos, prefix_end, 2);
    } else {
        kv.seq_add(TEST_SEQ_ID, middle_pos, prefix_end, 1);
    }
    return !read_checkpoint(kv, other_seq, prefix_end, after);
}

static void test_checkpoint_removals() {
    const auto model = make_test_model(LLAMA_ROPE_TYPE_NORM, false);
    const bool hole = full_checkpoint_respects_hole(*model, TEST_SEQ_ID);
    const bool all = full_checkpoint_respects_hole(*model, -1);
    const bool empty = window_survives_empty_removal(*model, middle_pos);
    const bool gap = window_survives_empty_removal(*model, middle_pos - 1);
    const bool add = shared_shift_invalidates_window(*model, false);
    const bool div = shared_shift_invalidates_window(*model, true);
    if (!(hole && all && empty && gap && add && div)) {
        GGML_ABORT("checkpoint checks: middle hole %d, wildcard %d, empty interval %d, gap %d, shared add %d, shared div %d",
                hole, all, empty, gap, add, div);
    }
}

static constexpr llama_pos swa_window      = 8;
static constexpr llama_pos prompt_end      = 2*swa_window;
static constexpr llama_pos first_attended  = prompt_end - swa_window + 1;
static constexpr llama_pos checkpoint_tail = 4;
static constexpr auto      partial_only    = LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY;
static constexpr auto      checkpoint_flags = partial_only | LLAMA_STATE_SEQ_FLAGS_CHECKPOINT;

static llama_kv_cache make_swa_cache(const llama_model & model, uint32_t n_seq_max = 1, bool unified = true) {
    return make_test_cache(model, GGML_TYPE_F16, prompt_end, n_seq_max, unified, swa_window, LLAMA_SWA_TYPE_STANDARD);
}

static void place_sequence_range(llama_kv_cache & kv, llama_pos begin, llama_pos end) {
    llama_batch_allocr balloc(1);
    auto batch = balloc.ubatch_reserve(end - begin, 1);
    std::iota(batch.pos, batch.pos + batch.n_tokens, begin);
    std::fill_n(batch.n_seq_id, batch.n_tokens, 1);
    std::fill_n(batch.seq_id, batch.n_tokens, batch.seq_id_unq);
    const auto slot = kv.find_slot(batch, false);
    GGML_ASSERT(!slot.empty());
    kv.apply_ubatch(slot, batch);
}

static void restore_checkpoint(llama_kv_cache & kv, const vector_writer & saved,
        llama_seq_id dest, llama_state_seq_flags flags) {
    vector_reader in(saved.data);
    kv.state_read(in, dest, flags);
    GGML_ASSERT(in.n_bytes() == saved.data.size());
}

static bool drafter_checkpoint_roundtrip(const llama_model & model, llama_pos end,
        llama_state_seq_flags write_flags, llama_state_seq_flags read_flags) {
    auto src = make_swa_cache(model);
    place_sequence_range(src, first_attended, prompt_end);
    vector_writer saved;
    GGML_ASSERT(src.state_write_at(saved, TEST_SEQ_ID, write_flags, end));

    auto dst = make_swa_cache(model);
    restore_checkpoint(dst, saved, TEST_SEQ_ID, read_flags);
    GGML_ASSERT(dst.seq_pos_min(TEST_SEQ_ID) == first_attended);
    const llama_pos restored_end = dst.seq_pos_max(TEST_SEQ_ID) + 1;
    GGML_ASSERT(restored_end == end);
    vector_writer reread;
    return dst.state_write_at(reread, TEST_SEQ_ID, partial_only, restored_end) && !reread.data.empty();
}

static bool leading_removal_roundtrip(const llama_model & model, bool whole, llama_state_seq_flags flags) {
    auto src = make_swa_cache(model, other_seq + 1);
    place_sequence_range(src, 0, prompt_end);
    const llama_seq_id removed_seq = whole ? other_seq : TEST_SEQ_ID;
    if (whole) {
        src.seq_cp(TEST_SEQ_ID, other_seq, -1, -1);
    }
    GGML_ASSERT(src.seq_rm(removed_seq, 0, first_attended));
    vector_writer incomplete;
    GGML_ASSERT(!src.state_write_at(incomplete, removed_seq, partial_only, prompt_end));

    vector_writer saved;
    src.state_write(saved, whole ? -1 : TEST_SEQ_ID, flags);

    // Restore the single sequence under a different ID in a different stream layout.
    auto dst = make_swa_cache(model, other_seq + 1, whole);
    const llama_seq_id dest = other_seq;
    restore_checkpoint(dst, saved, whole ? -1 : dest, flags);
    GGML_ASSERT(dst.seq_pos_min(dest) == first_attended && dst.seq_pos_max(dest) == prompt_end - 1);
    if (whole) {
        vector_writer untouched;
        GGML_ASSERT(dst.seq_pos_min(TEST_SEQ_ID) == 0);
        const bool tagged = flags & LLAMA_STATE_SEQ_FLAGS_CHECKPOINT;
        GGML_ASSERT(dst.state_write_at(untouched, TEST_SEQ_ID, partial_only, prompt_end) == tagged);
        if (tagged) {
            const uint32_t history[] = { other_seq + 1, 0, first_attended };
            GGML_ASSERT(saved.data.size() >= sizeof(history));
            GGML_ASSERT(std::memcmp(saved.data.data() + saved.data.size() - sizeof(history), history, sizeof(history)) == 0);
        }
    }
    vector_writer reread;
    return !dst.state_write_at(reread, dest, partial_only, prompt_end) &&
            dst.state_write_at(reread, dest, partial_only, prompt_end + 1) == bool(flags & LLAMA_STATE_SEQ_FLAGS_CHECKPOINT);
}

static void test_empty_swa_checkpoint(const llama_model & model) {
    // Every source row is masked at prompt_end; the last one is still needed one position earlier.
    auto src = make_swa_cache(model);
    place_sequence_range(src, 0, prompt_end - swa_window);
    vector_writer saved;
    GGML_ASSERT(src.state_write_at(saved, TEST_SEQ_ID, checkpoint_flags, prompt_end));

    auto dst = make_swa_cache(model, other_seq + 1);
    place_sequence_range(dst, first_attended, prompt_end);
    dst.seq_cp(TEST_SEQ_ID, other_seq, -1, -1);
    restore_checkpoint(dst, saved, TEST_SEQ_ID, checkpoint_flags);
    GGML_ASSERT(dst.seq_pos_max(TEST_SEQ_ID) == -1);
    GGML_ASSERT(dst.seq_pos_max(other_seq) == prompt_end - 1);
    vector_writer reread;
    GGML_ASSERT(!dst.state_write_at(reread, TEST_SEQ_ID, partial_only, prompt_end - 1));
    GGML_ASSERT( dst.state_write_at(reread, TEST_SEQ_ID, partial_only, prompt_end));
}

static vector_writer legacy_swa_checkpoint() {
    constexpr uint32_t cells = 2;
    const uint32_t header[] = {
        1, cells,                                  // stream and cell counts
        middle_pos,     1, TEST_SEQ_ID,            // position, owner count, owner
        middle_pos + 1, 1, TEST_SEQ_ID,
        0, 1, 0, 0,                                // non-transposed V, one layer, no K/V rotation
    };
    vector_writer saved;
    saved.write(header, sizeof(header));
    const int32_t type = GGML_TYPE_F16;
    const uint64_t row_size = TEST_N_HEAD_KV * TEST_HEAD_DIM * sizeof(ggml_fp16_t);
    // Each tensor has a type, row size, and two zero rows. There is no removal record.
    for (int tensor = 0; tensor < 2; ++tensor) {
        saved.write(&type, sizeof(type));
        saved.write(&row_size, sizeof(row_size));
        saved.data.resize(saved.data.size() + cells*row_size);
    }
    return saved;
}

static void test_plain_slot_restore_needs_replay(const llama_model & model) {
    auto dst = make_test_cache(model, GGML_TYPE_F16, TEST_KV_SIZE, TEST_N_SEQ_MAX, true, window_size, LLAMA_SWA_TYPE_STANDARD);
    restore_checkpoint(dst, legacy_swa_checkpoint(), TEST_SEQ_ID, partial_only);
    GGML_ASSERT(dst.seq_pos_min(TEST_SEQ_ID) == middle_pos && dst.seq_pos_max(TEST_SEQ_ID) == middle_pos + 1);
    vector_writer reread;
    GGML_ASSERT(!dst.state_write_at(reread, TEST_SEQ_ID, partial_only, middle_pos + 1));
    GGML_ASSERT(!dst.state_write_at(reread, TEST_SEQ_ID, partial_only, middle_pos + 2));
    vector_writer promoted;
    dst.state_write(promoted, TEST_SEQ_ID, checkpoint_flags);
    restore_checkpoint(dst, promoted, TEST_SEQ_ID, checkpoint_flags);
    GGML_ASSERT(!dst.state_write_at(reread, TEST_SEQ_ID, partial_only, middle_pos + 2));
    // Once all imported rows are masked, this read needs no unknown dependency.
    GGML_ASSERT(dst.state_write_at(reread, TEST_SEQ_ID, partial_only, middle_pos + 2 + window_size));
}

static void test_swa_checkpoint_roundtrip() {
    const auto model = make_test_model(LLAMA_ROPE_TYPE_NORM, false);
    constexpr llama_pos tail_end = prompt_end - checkpoint_tail;
    const bool tail = drafter_checkpoint_roundtrip(*model, tail_end, checkpoint_flags, checkpoint_flags);
    const bool last = drafter_checkpoint_roundtrip(*model, prompt_end, checkpoint_flags, checkpoint_flags);
    const bool plain = drafter_checkpoint_roundtrip(*model, tail_end, partial_only, partial_only);
    const bool legacy = drafter_checkpoint_roundtrip(*model, tail_end, partial_only, checkpoint_flags);
    const bool seq_rm = leading_removal_roundtrip(*model, false, checkpoint_flags);
    const bool ctx_rm = leading_removal_roundtrip(*model, true, checkpoint_flags);
    const bool plain_seq_rm = leading_removal_roundtrip(*model, false, LLAMA_STATE_SEQ_FLAGS_NONE);
    const bool plain_ctx_rm = leading_removal_roundtrip(*model, true, LLAMA_STATE_SEQ_FLAGS_NONE);
    if (!(tail && last && !plain && !legacy && seq_rm && ctx_rm && plain_seq_rm && plain_ctx_rm)) {
        GGML_ABORT("SWA reread: tagged tail/end %d/%d, untagged plain/opt-in %d/%d, "
                "refused removal tagged seq/ctx %d/%d, plain seq/ctx %d/%d",
                tail, last, plain, legacy, seq_rm, ctx_rm, plain_seq_rm, plain_ctx_rm);
    }
    test_empty_swa_checkpoint(*model);
    test_plain_slot_restore_needs_replay(*model);
}

int main() {
    llama_backend_init();

    test_mrope_k_shift_input_layout();
    test_quantized_k_shift_width_pads_to_block();
    test_sequence_state_roundtrip_preserves_mrope_ext();
    test_fp8_cache_support();
    test_graph_slot_kv_padding();
    test_relative_pos();
    test_attn_mask();
    test_checkpoint_removals();
    test_swa_checkpoint_roundtrip();

    llama_backend_free();
    return 0;
}
