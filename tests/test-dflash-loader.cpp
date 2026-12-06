#include "arg.h"
#include "common.h"
#include "fit.h"
#include "ggml-backend.h"
#include "ggml-cpp.h"
#include "../ggml/src/ggml-backend-impl.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "llama-batch.h"
#include "llama-context.h"
#include "llama-head-shortlist.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "sampling.h"
#include "speculative.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <memory>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

static constexpr const char * PATH = "test-dflash-loader.gguf";
static constexpr const char * SHORTLIST_TARGET_PATH = "test-dflash-loader-target.gguf";
static constexpr int64_t SHORTLIST_N_EMBD = 256;
// a whole Q4_0 block per head row, so the CPU backend can repack a quantized head
static constexpr int64_t N_EMBD = 32;
static constexpr int32_t N_BLOCK = 4;
static constexpr int32_t N_WIDE_BLOCK = 8;
static constexpr int32_t N_LIMITED_UBATCH = 6;
// room for one-token draft vocabulary ranges whose graph nodes outgrow the DFlash2 base budget of 1024
static constexpr int64_t N_VOCAB = 512;
static constexpr int64_t N_FF = 32;
static constexpr size_t TENSOR_DATA_BYTES = 1024 * 1024;
static constexpr size_t SHORTLIST_DATA_BYTES = 4 * 1024 * 1024;
// a backend may pad a buffer past its planned size: Vulkan_Host adds 32 bytes
static constexpr size_t SHORTLIST_BUFFER_PADDING_MAX = 32;
static constexpr int32_t SELECTOR_TOP_K = 2;
static constexpr int32_t N_PLANTED_ROWS = 16;
static constexpr llama_token SHORTLIST_TOKENS[N_BLOCK] = { 0, 1, 2, 3 };
// two [begin, end) ranges, so the head views are concatenated
static constexpr int32_t DRAFT_VOCAB_RANGES[] = { 2, 4, 10, 14 };
static constexpr int32_t N_DRAFT_VOCAB_RANGES = 2;
// one range with fewer ids than the selector top-k
static constexpr int32_t UNDERSIZED_DRAFT_VOCAB_RANGE[] = { 2, 2 + SELECTOR_TOP_K - 1 };
static constexpr float REL_TOLERANCE = 1e-3f;
static constexpr float RMS_NORM_EPS = 1e-5f;
// the fused-encoder check extracts two target layers, so its features are wider than the decoder input
static constexpr int32_t N_FUSED_TARGET_LAYERS = 2;
static constexpr int32_t INJECTION_PREFIX = 1;
static constexpr int32_t INJECTION_TAIL = N_BLOCK / 2;
static constexpr int32_t INJECTION_ROWS = INJECTION_PREFIX + N_BLOCK + INJECTION_TAIL;
// rows of a reduced (d2t) draft head
static constexpr int64_t N_REDUCED_HEAD = 8;
static constexpr uint32_t N_SWA = 8;
// a two-layer llama target of the drafter's width: the drafter reads the input of target layer 1
static constexpr uint32_t N_TARGET_LAYERS = 2;
static constexpr uint32_t N_TARGET_HEADS = 2;
static constexpr float TARGET_WEIGHT = 0.01f;
static constexpr uint32_t N_WINDOW_CTX = 64;
static constexpr int32_t N_CACHED_PREFIX = 4;
// a suffix longer than the window, so the rows right after the cached prefix are never injected
static constexpr int32_t N_LONG_SUFFIX = 3 * (int32_t) N_SWA;
static constexpr llama_token PROMPT_TOKEN = 1;

struct tensor_info {
    const char * name;
    int64_t ne[3];
};

static std::vector<tensor_info> base_tensors(int64_t n_embd) {
    return {
        { "fc.weight",                   { n_embd, n_embd, 0 } },
        { "enc.output_norm.weight",      { n_embd, 0,      0 } },
        { "output_norm.weight",          { n_embd, 0,      0 } },
        { "blk.0.attn_norm.weight",      { n_embd, 0,      0 } },
        { "blk.0.attn_q.weight",         { n_embd, n_embd, 0 } },
        { "blk.0.attn_k.weight",         { n_embd, n_embd, 0 } },
        { "blk.0.attn_v.weight",         { n_embd, n_embd, 0 } },
        { "blk.0.attn_output.weight",    { n_embd, n_embd, 0 } },
        { "blk.0.attn_q_norm.weight",    { n_embd / 2, 0,  0 } },
        { "blk.0.attn_k_norm.weight",    { n_embd / 2, 0,  0 } },
        { "blk.0.ffn_norm.weight",       { n_embd, 0,      0 } },
        { "blk.0.ffn_gate.weight",       { n_embd, N_FF,   0 } },
        { "blk.0.ffn_down.weight",       { N_FF,   n_embd, 0 } },
        { "blk.0.ffn_up.weight",         { n_embd, N_FF,   0 } },
    };
}

static const tensor_info DSPARK_TENSORS[] = {
    { "markov_w1.weight",           { 2, N_VOCAB, 0 } },
    { "markov_w2.weight",           { 2, N_VOCAB, 0 } },
    { "conf_proj.weight",           { N_EMBD + 2, 1, 0 } },
};

enum class case_type {
    legacy,
    dspark,
    valid_selector,
    causal_selector,
    causal_conv,
    wide_selector,
    injection_parity,
    oversized_top_k,
    missing_rank,
    missing_predecessor,
    missing_conv_projection,
    reduced_head,
    quantized_head,
    shortlist_target,
    shortlist_draft,
    shortlist_draft_negative_scale,
    shortlist_draft_small_vocab,
    dspine_head,
    sliding_window,
    full_attention_window,
    softcap_mode_after,
    softcap_mode_invalid,
    softcap_mode_conflict,
    padded_codebooks,
    split_codebooks,
    short_codebooks,
};

// selector codebook rows past the vocabulary, as in a draft converted without slicing its padded codebooks
static constexpr int64_t PREDECESSOR_PAD = 16;
static constexpr int64_t SUCCESSOR_PAD = 32;
// codebook values: distinct per token row, and a value no token row holds in the padding
static constexpr int64_t CODEBOOK_VALUE_PERIOD = 11;
static constexpr float CODEBOOK_VALUE_STEP = 0.125f;
static constexpr float CODEBOOK_PAD_VALUE = 100.0f;
// a nonzero selector gate, so the transition scores read the codebooks
static constexpr float SELECTOR_GATE_WEIGHT = 0.01f;
// drafters the shortlist must leave on the full head: fewer tokens than its rows, or a ranking-inverting logit scale
static constexpr int64_t N_SMALL_VOCAB = 32;
static constexpr float NEGATIVE_LOGIT_SCALE = -1.0f;

static bool is_shortlist_draft(case_type kind) {
    return kind == case_type::shortlist_draft || kind == case_type::shortlist_draft_negative_scale ||
           kind == case_type::shortlist_draft_small_vocab;
}

static bool in_draft_vocab(int64_t id) {
    for (int32_t r = 0; r < N_DRAFT_VOCAB_RANGES; ++r) {
        if (id >= DRAFT_VOCAB_RANGES[2*r] && id < DRAFT_VOCAB_RANGES[2*r + 1]) {
            return true;
        }
    }
    return false;
}

// head rows with distinct logits that favor the ids outside the draft vocabulary; Q4_0 stores the constant rows exactly
static void fill_output_head(ggml_tensor * head) {
    std::vector<float> rows(N_VOCAB * N_EMBD);
    for (int64_t r = 0; r < N_VOCAB; ++r) {
        std::fill_n(rows.data() + r*N_EMBD, N_EMBD, (in_draft_vocab(r) ? -1.0f : 1.0f) * float(r + 1));
    }
    ggml_quantize_chunk(head->type, rows.data(), head->data, 0, N_VOCAB, N_EMBD, nullptr);
}

enum codebook_split_idx : uint16_t { SPLIT_BASE, SPLIT_PREDECESSOR, SPLIT_SUCCESSOR };

static codebook_split_idx codebook_split(const char * name) {
    if (std::strcmp(name, "selector_predecessor.weight") == 0) { return SPLIT_PREDECESSOR; }
    if (std::strcmp(name, "selector_successor.weight") == 0)   { return SPLIT_SUCCESSOR; }
    return SPLIT_BASE;
}

static float codebook_value(int64_t row, int64_t col) {
    return CODEBOOK_VALUE_STEP * float((row * 7 + col * 3) % CODEBOOK_VALUE_PERIOD - CODEBOOK_VALUE_PERIOD / 2);
}

// token rows a lattice can tell apart, so reading a padding row or a shifted row changes the transition scores
static void fill_codebook(ggml_tensor * codebook) {
    auto * data = static_cast<float *>(codebook->data);
    for (int64_t r = 0; r < codebook->ne[1]; ++r) {
        for (int64_t c = 0; c < codebook->ne[0]; ++c) {
            data[r*codebook->ne[0] + c] = r < N_VOCAB ? codebook_value(r, c) : CODEBOOK_PAD_VALUE;
        }
    }
}

static llama_token planted_id(int32_t pos, int32_t rank) {
    return N_VOCAB - 1 - rank*N_PLANTED_ROWS - pos;
}

// Embedding pos selects column pos. Only the two planted head rows score above zero there.
static void fill_shortlist_head(ggml_tensor * head) {
    std::vector<float> rows(N_VOCAB * SHORTLIST_N_EMBD, 0.0f);
    for (int32_t pos = 0; pos < N_PLANTED_ROWS; ++pos) {
        for (int32_t k = 0; k < SELECTOR_TOP_K; ++k) {
            rows[planted_id(pos, k)*SHORTLIST_N_EMBD + pos] = float(SELECTOR_TOP_K - k);
        }
    }
    ggml_quantize_chunk(head->type, rows.data(), head->data, 0, N_VOCAB, SHORTLIST_N_EMBD, nullptr);
}

static ggml_type tensor_type(case_type kind, const char * name, ggml_type shortlist_type) {
    if (std::strcmp(name, "output.weight") == 0) {
        if (kind == case_type::shortlist_target) { return shortlist_type; }
        if (kind == case_type::quantized_head)   { return GGML_TYPE_Q4_0; }
    }
    if (is_shortlist_draft(kind) && std::strcmp(name, "selector_hidden.weight") == 0) {
        return GGML_TYPE_Q5_1;
    }
    return GGML_TYPE_F32;
}

// A different gate per input token makes shifted gate rows visible even when the head still picks the right ID.
static void fill_selector_gate(ggml_tensor * t) {
    if (t->type == GGML_TYPE_F32) {
        std::fill_n(static_cast<float *>(t->data), ggml_nelements(t), SELECTOR_GATE_WEIGHT);
        return;
    }
    std::vector<float> rows(ggml_nelements(t));
    for (int64_t r = 0; r < t->ne[1]; ++r) {
        for (int64_t e = 0; e < t->ne[0]; ++e) {
            rows[r*t->ne[0] + e] = SELECTOR_GATE_WEIGHT * (1 + (e + r) % N_PLANTED_ROWS);
        }
    }
    ggml_quantize_chunk(t->type, rows.data(), t->data, 0, t->ne[1], t->ne[0], nullptr);
}

// the encoder fc takes n_target_layers concatenated features and the head has n_head rows
static void set_io_widths(std::vector<tensor_info> & tensors, int32_t n_target_layers, int64_t n_head) {
    for (auto & ti : tensors) {
        if (std::strcmp(ti.name, "fc.weight") == 0) {
            ti.ne[0] = ti.ne[1] * n_target_layers;
        } else if (std::strcmp(ti.name, "output.weight") == 0) {
            ti.ne[1] = n_head;
        }
    }
}

static void fill_identity_rows(float * data, int64_t n_in, int64_t n_rows) {
    for (int64_t o = 0; o < n_rows; ++o) {
        data[o*n_in + o] = 1.0f;
    }
}

// The speculative decoder supplies a real mask token. The other fixtures decode explicit token IDs.
static void set_block_vocab(gguf_context * gguf) {
    std::vector<std::string> names(N_VOCAB);
    std::vector<const char *> tokens(N_VOCAB);
    for (size_t i = 0; i < tokens.size(); ++i) {
        names[i] = std::to_string(i);
        tokens[i] = names[i].c_str();
    }
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "bert");
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_val_u32(gguf, "tokenizer.ggml.mask_token_id", N_VOCAB - 1);
}

// One-hot token rows, identity projections and a nonzero Markov head make the logits depend on the injected prompt.
static void fill_block_tensor(ggml_tensor * t) {
    auto * data = static_cast<float *>(t->data);
    if (std::strncmp(t->name, "markov_", sizeof("markov_") - 1) == 0) {
        fill_codebook(t);
    } else if (ggml_n_dims(t) == 1) {
        std::fill_n(data, t->ne[0], 1.0f);
    } else {
        fill_identity_rows(data, t->ne[0], std::min(t->ne[0], t->ne[1]));
    }
}

// Even and odd output channels read different target layers; swapping the layers changes the injected K/V.
static void fill_injection_fc(ggml_tensor * t) {
    auto * data = static_cast<float *>(t->data);
    for (int64_t i = 0; i < N_EMBD; ++i) {
        data[i*t->ne[0] + (i % N_FUSED_TARGET_LAYERS)*N_EMBD + i] = 1.0f;
    }
}

static int64_t codebook_rows(case_type kind, int64_t padding) {
    switch (kind) {
        case case_type::padded_codebooks:
        case case_type::split_codebooks:  return N_VOCAB + padding;
        case case_type::short_codebooks:  return N_VOCAB - 1;
        default:                          return N_VOCAB;
    }
}

// the softcap placement as a mode string, alone or beside a flag that contradicts it
static void set_softcap_mode(gguf_context * gguf, case_type kind) {
    switch (kind) {
        case case_type::softcap_mode_after:
            gguf_set_val_str(gguf, "dflash.selector_softcap_mode", "after_correction");
            break;
        case case_type::softcap_mode_invalid:
            gguf_set_val_str(gguf, "dflash.selector_softcap_mode", "between_corrections");
            break;
        case case_type::softcap_mode_conflict:
            gguf_set_val_bool(gguf, "dflash.selector_softcap_after_correction", false);
            gguf_set_val_str(gguf, "dflash.selector_softcap_mode", "after_correction");
            break;
        default:
            break;
    }
}

static void add_d2t(ggml_context * ctx, gguf_context * gguf, bool tensor_backed) {
    ggml_tensor * d2t = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, N_REDUCED_HEAD);
    ggml_set_name(d2t, "d2t");
    if (tensor_backed) {
        auto * ids = static_cast<int64_t *>(d2t->data);
        std::iota(ids, ids + N_REDUCED_HEAD, 0);
    }
    gguf_add_tensor(gguf, d2t);
}

static void add_selector_tensors(std::vector<tensor_info> & tensors, case_type kind, int64_t n_embd) {
    const tensor_info selector[] = {
        { "selector_predecessor.weight", { 4, codebook_rows(kind, PREDECESSOR_PAD), 0 } },
        { "selector_successor.weight",   { 4, codebook_rows(kind, SUCCESSOR_PAD),   0 } },
        { "selector_hidden.weight",      { n_embd, 4, 0 } },
        { "blk.0.attn_conv_base",        { n_embd, 2, 2 } },
        { "blk.0.attn_conv_proj.weight", { n_embd, n_embd, 0 } },
        { "blk.0.ffn_conv_base",         { n_embd, 2, 2 } },
        { "blk.0.ffn_conv_proj.weight",  { n_embd, n_embd, 0 } },
    };
    for (size_t i = 0; i < std::size(selector); ++i) {
        if ((kind == case_type::causal_conv && std::strncmp(selector[i].name, "selector_", sizeof("selector_") - 1) == 0) ||
            (kind == case_type::missing_predecessor && i == 0) ||
            (kind == case_type::missing_conv_projection && i == 4)) {
            continue;
        }
        tensors.push_back(selector[i]);
    }
}

// The selector gate is in the base split. Neither codebook's metadata is available until its split is requested.
static const char * CODEBOOK_SPLITS[] = {
    "test-dflash-loader-base.gguf", "test-dflash-loader-predecessor.gguf", "test-dflash-loader-successor.gguf",
};
static constexpr const char * CODEBOOK_LIST = "dflash-codebooks.tensors";
static constexpr const char * CODEBOOK_CONTEXT = "dflash-codebooks";

static void add_split_tensors(gguf_context * part, ggml_context * tensors, uint16_t split, std::string & names) {
    for (auto * t = ggml_get_first_tensor(tensors); t; t = ggml_get_next_tensor(tensors, t)) {
        if (codebook_split(t->name) == split) {
            gguf_add_tensor(part, t);
            names += t->name;
            names += '\n';
        }
    }
}

static bool write_codebook_splits(gguf_context * source, ggml_context * tensors) {
    std::string names;
    for (uint16_t i = 0; i < std::size(CODEBOOK_SPLITS); ++i) {
        gguf_context_ptr part(gguf_init_empty());
        if (i == SPLIT_BASE) {
            gguf_set_kv(part.get(), source);
            gguf_set_val_u16(part.get(), "split.count", std::size(CODEBOOK_SPLITS));
            gguf_set_val_i32(part.get(), "split.tensors.count", (int32_t) gguf_get_n_tensors(source));
        }
        gguf_set_val_u16(part.get(), "split.no", i);
        add_split_tensors(part.get(), tensors, i, names);
        if (!gguf_write_to_file(part.get(), CODEBOOK_SPLITS[i], false)) {
            return false;
        }
        auto file = std::make_unique<std::filebuf>();
        if (!file->open(CODEBOOK_SPLITS[i], std::ios::binary | std::ios::in) ||
                !llama_model_load_fulfill_split_future(CODEBOOK_SPLITS[i], CODEBOOK_CONTEXT, std::move(file))) {
            return false;
        }
    }
    return llama_model_load_fulfill_split_future(CODEBOOK_LIST, CODEBOOK_CONTEXT, std::make_unique<std::stringbuf>(names));
}

static bool write_model(case_type kind, bool tensor_backed = false, int32_t n_target_layers = 1,
        int32_t block_size = N_BLOCK, ggml_type shortlist_type = GGML_TYPE_Q5_1) {
    const bool wide = kind == case_type::shortlist_target || is_shortlist_draft(kind);
    const bool has_conv = kind != case_type::legacy && kind != case_type::dspark && kind != case_type::shortlist_target;
    const bool causal = kind == case_type::causal_selector || kind == case_type::causal_conv;
    const bool block_decode = tensor_backed &&
            (kind == case_type::legacy || kind == case_type::dspark || causal || kind == case_type::wide_selector);
    const int64_t n_embd = wide ? SHORTLIST_N_EMBD : N_EMBD;
    auto tensors = base_tensors(n_embd);
    if (kind == case_type::dspark) {
        tensors.insert(tensors.end(), std::begin(DSPARK_TENSORS), std::end(DSPARK_TENSORS));
    }
    if (tensor_backed && !is_shortlist_draft(kind)) {
        tensors.push_back({ "token_embd.weight", { n_embd, N_VOCAB, 0 } });
        tensors.push_back({ "output.weight", { n_embd, N_VOCAB, 0 } });
    }
    set_io_widths(tensors, n_target_layers, kind == case_type::reduced_head ? N_REDUCED_HEAD : N_VOCAB);
    if (has_conv) {
        add_selector_tensors(tensors, kind, n_embd);
    }

    // one more tensor for d2t
    const size_t data_bytes = wide ? SHORTLIST_DATA_BYTES : TENSOR_DATA_BYTES;
    const size_t mem_size = ggml_tensor_overhead() * (tensors.size() + 1) + (tensor_backed ? data_bytes : 0);
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params ip = { mem_size, mem.data(), !tensor_backed };
    ggml_context * ctx = ggml_init(ip);
    gguf_context * gguf = gguf_init_empty();

    gguf_set_val_str(gguf, "general.architecture", "dflash");
    gguf_set_val_u32(gguf, "dflash.block_count", 1);
    gguf_set_val_u32(gguf, "dflash.context_length", 16);
    gguf_set_val_u32(gguf, "dflash.embedding_length", n_embd);
    gguf_set_val_u32(gguf, "dflash.feed_forward_length", N_FF);
    gguf_set_val_u32(gguf, "dflash.attention.head_count", 2);
    gguf_set_val_f32(gguf, "dflash.attention.layer_norm_rms_epsilon", RMS_NORM_EPS);
    gguf_set_val_u32(gguf, "dflash.vocab_size", kind == case_type::shortlist_draft_small_vocab ? N_SMALL_VOCAB : N_VOCAB);
    if (kind == case_type::shortlist_draft_negative_scale) {
        gguf_set_val_f32(gguf, "dflash.logit_scale", NEGATIVE_LOGIT_SCALE);
    }
    if (kind == case_type::dspine_head) {
        gguf_set_val_u32(gguf, "dflash.dspine.head_topk", SELECTOR_TOP_K);
    }
    if (block_decode) {
        set_block_vocab(gguf);
    } else {
        gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");
    }
    std::vector<int32_t> target_layers(n_target_layers);
    std::iota(target_layers.begin(), target_layers.end(), kind == case_type::injection_parity ? 0 : 1);
    gguf_set_arr_data(gguf, "dflash.target_layers", GGUF_TYPE_INT32, target_layers.data(), n_target_layers);

    gguf_set_val_u32(gguf, "dflash.block_size", kind == case_type::wide_selector ? N_WIDE_BLOCK : block_size);
    if (causal) {
        gguf_set_val_bool(gguf, "dflash.attention.causal", true);
    }
    if (kind == case_type::sliding_window || kind == case_type::full_attention_window) {
        const bool is_swa = kind == case_type::sliding_window;
        gguf_set_val_u32(gguf, "dflash.attention.sliding_window", N_SWA);
        gguf_set_arr_data(gguf, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, &is_swa, 1);
    }
    if (has_conv) {
        gguf_set_val_u32(gguf, "dflash.conv_kernel_size", 2);
        gguf_set_val_u32(gguf, "dflash.conv_group_size", 4);
    }
    if (has_conv && kind != case_type::causal_conv) {
        if (kind != case_type::missing_rank) {
            gguf_set_val_u32(gguf, "dflash.selector_rank", 4);
        }
        gguf_set_val_u32(gguf, "dflash.selector_top_k", kind == case_type::oversized_top_k ? UINT32_MAX : SELECTOR_TOP_K);
        set_softcap_mode(gguf, kind);
    }

    for (const auto & ti : tensors) {
        const ggml_type type = tensor_type(kind, ti.name, shortlist_type);
        ggml_tensor * t = ti.ne[2] > 0 ? ggml_new_tensor_3d(ctx, type, ti.ne[0], ti.ne[1], ti.ne[2]) :
                ti.ne[1] > 0 ? ggml_new_tensor_2d(ctx, type, ti.ne[0], ti.ne[1]) :
                ggml_new_tensor_1d(ctx, type, ti.ne[0]);
        ggml_set_name(t, ti.name);
        if (tensor_backed) {
            auto * data = static_cast<float *>(t->data);
            std::memset(t->data, 0, ggml_nbytes(t));
            // nonzero token embeddings (one-hot per token for the shortlist target), so the outputs are not zero
            if (kind == case_type::injection_parity && std::strcmp(ti.name, "fc.weight") == 0) {
                fill_injection_fc(t);
            } else if (block_decode || kind == case_type::injection_parity) {
                fill_block_tensor(t);
            } else if (std::strcmp(ti.name, "token_embd.weight") == 0) {
                if (kind == case_type::shortlist_target) {
                    fill_identity_rows(data, n_embd, N_PLANTED_ROWS);
                } else {
                    std::iota(data, data + n_embd, 1.0f);
                }
            } else if (std::strcmp(ti.name, "output_norm.weight") == 0 || std::strcmp(ti.name, "enc.output_norm.weight") == 0) {
                std::fill_n(data, n_embd, 1.0f);
            } else if (std::strcmp(ti.name, "fc.weight") == 0) {
                fill_identity_rows(data, ti.ne[0], ti.ne[1]);
                if (kind == case_type::sliding_window && n_target_layers == N_FUSED_TARGET_LAYERS) {
                    fill_identity_rows(data + n_embd, ti.ne[0], ti.ne[1]);
                }
            } else if (std::strcmp(ti.name, "output.weight") == 0 && ti.ne[1] == N_VOCAB) {
                if (kind == case_type::shortlist_target) {
                    fill_shortlist_head(t);
                } else {
                    fill_output_head(t);
                }
            } else if (kind == case_type::sliding_window && (std::strcmp(ti.name, "blk.0.attn_k.weight") == 0 ||
                       std::strcmp(ti.name, "blk.0.attn_v.weight") == 0 || std::strcmp(ti.name, "blk.0.attn_k_norm.weight") == 0)) {
                fill_block_tensor(t);
            } else if (codebook_split(ti.name) != SPLIT_BASE) {
                fill_codebook(t);
            } else if (std::strcmp(ti.name, "selector_hidden.weight") == 0) {
                fill_selector_gate(t);
            }
        }
        gguf_add_tensor(gguf, t);
    }
    if (kind == case_type::reduced_head) {
        add_d2t(ctx, gguf, tensor_backed);
    }
    const char * path = kind == case_type::shortlist_target ? SHORTLIST_TARGET_PATH : PATH;
    const bool ok = kind == case_type::split_codebooks ? write_codebook_splits(gguf, ctx) :
            gguf_write_to_file(gguf, path, !tensor_backed);
    gguf_free(gguf);
    ggml_free(ctx);
    return ok;
}

// the values of the graph tensor whose name starts with name
struct observed_tensor {
    const char *       name;
    std::vector<float> values;
};

static bool observe_tensor(ggml_tensor * tensor, bool ask, void * user_data) {
    auto & observed = *static_cast<observed_tensor *>(user_data);
    if (std::strncmp(tensor->name, observed.name, std::strlen(observed.name)) != 0) {
        return false;
    }
    if (!ask) {
        observed.values.resize(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, observed.values.data(), 0, ggml_nbytes(tensor));
    }
    return true;
}

static bool decode_block(llama_context * ctx, const llama_token * tokens, int32_t n_logits) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch batch = llama_batch_init(N_BLOCK, 0, 1);
    batch.n_tokens = N_BLOCK;
    for (int32_t i = 0; i < N_BLOCK; ++i) {
        batch.token[i] = tokens ? tokens[i] : 0;
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = i < n_logits;
    }
    const bool decoded = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return decoded;
}

static bool decode_block(llama_context * ctx, bool logits) {
    return decode_block(ctx, nullptr, logits ? N_BLOCK : 0);
}

static bool read_last_logits(llama_context * ctx, std::vector<float> & logits) {
    const float * row = llama_get_logits_ith(ctx, N_BLOCK - 1);
    if (!row) {
        return false;
    }
    logits.assign(row, row + N_VOCAB);
    return true;
}

// every selector candidate after the anchor lies in the draft vocabulary
static bool candidates_in_draft_vocab(llama_context * ctx) {
    const float * lattice = llama_get_embeddings_nextn(ctx);
    if (!lattice) {
        return false;
    }
    for (int32_t i = 1; i < N_BLOCK; ++i) {
        for (int32_t k = 0; k < SELECTOR_TOP_K; ++k) {
            if (!in_draft_vocab((int64_t) lattice[i*N_EMBD + k])) {
                return false;
            }
        }
    }
    return true;
}

// the restricted row keeps the full width: -inf outside the draft vocabulary, the full-head logit inside
static bool logits_match_draft_vocab(const std::vector<float> & restricted, const std::vector<float> & full) {
    for (int64_t id = 0; id < N_VOCAB; ++id) {
        const bool ok = in_draft_vocab(id)
            ? std::fabs(restricted[id] - full[id]) <= REL_TOLERANCE * std::max(1.0f, std::fabs(full[id]))
            : restricted[id] == -INFINITY;
        if (!ok) {
            return false;
        }
    }
    return true;
}

static bool rejects_undersized_draft_vocab(llama_context * ctx) {
    return !llama_set_draft_vocab(ctx, UNDERSIZED_DRAFT_VOCAB_RANGE, 1) && ctx->get_cparams().draft_vocab.empty();
}

static bool run_draft_vocab_decodes(llama_context * ctx) {
    std::vector<float> full;
    std::vector<float> restricted;
    return decode_block(ctx, true) && read_last_logits(ctx, full) && rejects_undersized_draft_vocab(ctx) &&
        llama_set_draft_vocab(ctx, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) &&
        decode_block(ctx, false) && candidates_in_draft_vocab(ctx) &&
        decode_block(ctx, true) && read_last_logits(ctx, restricted) && logits_match_draft_vocab(restricted, full);
}

// one-token ranges over the whole vocabulary
static std::vector<int32_t> one_token_ranges() {
    std::vector<int32_t> ranges;
    for (int32_t id = 0; id < N_VOCAB; ++id) {
        ranges.push_back(id);
        ranges.push_back(id + 1);
    }
    return ranges;
}

static bool run_many_ranges_decode(llama_context * ctx) {
    const std::vector<int32_t> ranges = one_token_ranges();
    return llama_set_draft_vocab(ctx, ranges.data(), (int32_t) ranges.size()/2) && decode_block(ctx, false);
}

static bool rejects_draft_vocab(llama_context * ctx) {
    return !llama_set_draft_vocab(ctx, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES);
}

static llama_context_params block_context_params() {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = N_EMBD;
    cparams.n_batch = N_BLOCK;
    cparams.n_ubatch = N_BLOCK;
    return cparams;
}

// runs run on a draft context of the tensor-backed DFlash2 model of kind
static bool run_on_dflash2_context(case_type kind, bool (*run)(llama_context *)) {
    if (!write_model(kind, true)) {
        return false;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = kind == case_type::split_codebooks ?
            llama_model_load_from_split_futures(CODEBOOK_SPLITS, std::size(CODEBOOK_SPLITS), CODEBOOK_CONTEXT, CODEBOOK_LIST, mparams) :
            llama_model_load_from_file(PATH, mparams);
    if (!model) {
        return false;
    }
    llama_context * ctx = llama_init_from_model(model, block_context_params());

    bool ok = false;
    if (ctx) {
        llama_set_causal_attn(ctx, false);
        llama_set_embeddings_nextn(ctx, true, false);
        ok = run(ctx);
    }
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

// a DFlash2 drafter with a draft vocabulary proposes only ids in the ranges and still returns full-width logits
static bool check_draft_vocab_graph() {
    return run_on_dflash2_context(case_type::valid_selector, run_draft_vocab_decodes);
}

// every range adds graph nodes, so a vocabulary of one-token ranges needs a larger graph
static bool check_many_draft_vocab_ranges() {
    return run_on_dflash2_context(case_type::valid_selector, run_many_ranges_decode);
}

// the ranges are target token ids, which do not index the rows of a reduced (d2t) head
static bool check_reduced_head_draft_vocab() {
    return run_on_dflash2_context(case_type::reduced_head, rejects_draft_vocab);
}

static bool rejects_head_shortlist(llama_context * ctx) {
    return !llama_enable_head_shortlist(ctx) && ctx->get_cparams().head_shortlist == nullptr && decode_block(ctx, false);
}

// the shortlist copies the target head a drafter borrows; a drafter with its own head keeps it
static bool check_own_head_rejects_shortlist() {
    return run_on_dflash2_context(case_type::valid_selector, rejects_head_shortlist);
}

using shortlist_ids = std::array<std::array<float, SELECTOR_TOP_K>, N_BLOCK - 1>;

static bool observe_coarse_matmul(ggml_tensor * tensor, bool ask, void * user_data) {
    if (tensor->op != GGML_OP_MUL_MAT || tensor->src[0]->type != GGML_TYPE_Q2_K) {
        return false;
    }
    if (!ask) {
        *static_cast<bool *>(user_data) = true;
    }
    return true;
}

static bool read_shortlist_ids(llama_context * ctx, shortlist_ids & ids) {
    const float * lattice = llama_get_embeddings_nextn(ctx);
    if (!lattice) {
        return false;
    }
    for (int32_t pos = 1; pos < N_BLOCK; ++pos) {
        const float * row = lattice + pos*SHORTLIST_N_EMBD;
        std::copy_n(row, SELECTOR_TOP_K, ids[pos - 1].begin());
    }
    return true;
}

static bool matches_planted_ids(const shortlist_ids & ids) {
    for (int32_t pos = 1; pos < N_BLOCK; ++pos) {
        const auto & row = ids[pos - 1];
        for (int32_t k = 0; k < SELECTOR_TOP_K; ++k) {
            // ggml_top_k does not promise rank order.
            if (std::find(row.begin(), row.end(), planted_id(pos, k)) == row.end()) {
                fprintf(stderr, "draft row %d: missing planted id %d\n", pos, planted_id(pos, k));
                return false;
            }
        }
    }
    return true;
}

static bool shortlist_logits(llama_context * ctx, std::vector<float> & logits, bool & saw_coarse) {
    saw_coarse = false;
    if (!decode_block(ctx, SHORTLIST_TOKENS, 1)) {
        return false;
    }
    const float * row = llama_get_logits_ith(ctx, 0);
    if (!row || saw_coarse || !(row[planted_id(0, 0)] > row[planted_id(0, 1)] && row[planted_id(0, 1)] > 0)) {
        return false;
    }
    logits.assign(row, row + N_VOCAB);
    return true;
}

static bool check_shortlist_decodes(llama_context * ctx, bool & saw_coarse) {
    shortlist_ids full_ids, short_ids;
    std::vector<float> full_logits, after_logits;
    if (!shortlist_logits(ctx, full_logits, saw_coarse) ||
            !decode_block(ctx, SHORTLIST_TOKENS, 0) || !read_shortlist_ids(ctx, full_ids) ||
            saw_coarse || !matches_planted_ids(full_ids)) {
        return false;
    }
    if (!llama_enable_head_shortlist(ctx) || !decode_block(ctx, SHORTLIST_TOKENS, 0) || !read_shortlist_ids(ctx, short_ids)) {
        return false;
    }
    if (!saw_coarse) {
        fprintf(stderr, "no Q2_K head matmul in the enabled no-logits decode\n");
        return false;
    }
    return short_ids == full_ids && shortlist_logits(ctx, after_logits, saw_coarse) && after_logits == full_logits;
}

// runs run on a drafter of kind that borrows the shortlist target's head, observing the Q2_K head matmul
static bool run_on_shortlist_contexts(case_type draft_kind, bool (*run)(llama_context *, bool &),
        ggml_type head_type = GGML_TYPE_Q5_1) {
    if (!write_model(case_type::shortlist_target, true, 1, N_BLOCK, head_type) || !write_model(draft_kind, true)) {
        return false;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.use_extra_bufts = false; // the borrowed head must retain its row layout
    llama_model_ptr target(llama_model_load_from_file(SHORTLIST_TARGET_PATH, mparams));
    llama_model_ptr draft(llama_model_load_from_file(PATH, mparams));
    if (!target || !draft) {
        return false;
    }
    llama_context_params cparams = block_context_params();
    llama_context_ptr ctx_target(llama_init_from_model(target.get(), cparams));
    if (!ctx_target) {
        return false;
    }
    bool saw_coarse = false;
    cparams.ctx_other = ctx_target.get();
    cparams.cb_eval = observe_coarse_matmul;
    cparams.cb_eval_user_data = &saw_coarse;
    llama_context_ptr ctx(llama_init_from_model(draft.get(), cparams));
    if (!ctx) {
        return false;
    }
    llama_set_causal_attn(ctx.get(), false);
    llama_set_embeddings_nextn(ctx.get(), true, false);
    return run(ctx.get(), saw_coarse);
}

static bool check_shared_head_shortlist() {
    return run_on_shortlist_contexts(case_type::shortlist_draft, check_shortlist_decodes);
}

// Interpose only on the borrowed head, not on the registered CPU backend.
struct shortlist_buffer_probe {
    ggml_tensor * head;
    ggml_backend_buffer_t original;
    ggml_backend_buffer_type type;
    ggml_backend_buffer buffer;
    bool refuse;
    bool refused = false;
    size_t largest_read = 0;

    shortlist_buffer_probe(llama_context * ctx, bool refuse) :
        head(ctx->get_cparams().ctx_other->get_model().output), original(head->buffer),
        type(*original->buft), buffer(*original), refuse(refuse) {
        type.context = this;
        type.iface.is_host = [](ggml_backend_buffer_type_t) { return false; };
        type.iface.alloc_buffer_n = [](ggml_backend_buffer_type_t buft, ggml_tensor ** tensors, int n) -> ggml_backend_buffer_t {
            auto & probe = *static_cast<shortlist_buffer_probe *>(buft->context);
            if (probe.refuse) {
                probe.refused = true;
                return nullptr;
            }
            return ggml_backend_buft_alloc_buffer_n(probe.original->buft, tensors, n);
        };
        buffer.buft = &type;
        buffer.context = this;
        buffer.iface.get_tensor = [](ggml_backend_buffer_t buf, const ggml_tensor * t, void * dst, size_t offset, size_t size) {
            auto & probe = *static_cast<shortlist_buffer_probe *>(buf->context);
            probe.largest_read = std::max(probe.largest_read, size);
            probe.original->iface.get_tensor(probe.original, t, dst, offset, size);
        };
        head->buffer = &buffer;
    }
    ~shortlist_buffer_probe() { head->buffer = original; }
};

static bool check_shortlist_streamed(llama_context * ctx, bool & saw_coarse) {
    {
        constexpr size_t max_transfer_rows = 256;
        shortlist_buffer_probe probe(ctx, false);
        if (!llama_enable_head_shortlist(ctx) || !probe.largest_read || probe.largest_read > max_transfer_rows * probe.head->nb[1]) {
            fprintf(stderr, "shortlist: largest head transfer %zu bytes (limit %zu)\n",
                    probe.largest_read, max_transfer_rows * probe.head->nb[1]);
            return false;
        }
    }
    shortlist_ids ids;
    return decode_block(ctx, SHORTLIST_TOKENS, 0) && saw_coarse && read_shortlist_ids(ctx, ids) && matches_planted_ids(ids);
}

static bool check_shortlist_resident(llama_context * ctx, bool &) {
    auto before = llama_get_memory_breakdown(ctx);
    if (!llama_enable_head_shortlist(ctx) || !ctx->get_cparams().head_shortlist) {
        return false;
    }
    ggml_backend_buffer_t buf = ctx->get_cparams().head_shortlist->buffer;
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
    return llama_get_memory_breakdown(ctx)[buft].context == before[buft].context + ggml_backend_buffer_get_size(buf);
}

static bool check_shortlist_alloc_failure(llama_context * ctx, bool & saw_coarse) {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    params.draft.n_max = N_BLOCK - 1;
    params.draft.ctx_tgt = ctx->get_cparams().ctx_other;
    params.draft.ctx_dft = ctx;
    params.draft.head_shortlist = true;
    common_speculative_ptr spec;
    {
        shortlist_buffer_probe probe(ctx, true);
        try {
            spec.reset(common_speculative_init(params, 1));
        } catch (const std::runtime_error & e) {
            fprintf(stderr, "shortlist allocation failure stopped speculation: %s\n", e.what());
            return false;
        }
        if (!probe.refused || !spec || ctx->get_cparams().head_shortlist) {
            return false;
        }
    }
    shortlist_ids ids;
    return decode_block(ctx, SHORTLIST_TOKENS, 0) && !saw_coarse && read_shortlist_ids(ctx, ids) && matches_planted_ids(ids);
}

static size_t fit_draft_context_bytes(bool shortlist) {
    auto mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    mparams.use_extra_bufts = false;
    auto cparams = block_context_params();
    const common_fit_extra_model extra = { { PATH }, &mparams, &cparams, false, shortlist };
    std::vector<ggml_backend_dev_t> devices;
    uint32_t layers, layers_skip, context, experts;
    return common_get_extra_device_memory_data(&extra, { SHORTLIST_TARGET_PATH }, &mparams, &cparams,
            devices, layers, layers_skip, context, experts, GGML_LOG_LEVEL_ERROR).back().context;
}

// the allocation a no-allocation fit charges for t: its planned size on its buffer type
static size_t planned_alloc_bytes(const ggml_tensor * t) {
    const ggml_init_params params = { ggml_tensor_overhead(), nullptr, true };
    ggml_context_ptr meta(ggml_init(params));
    ggml_tensor * plan = ggml_dup_tensor(meta.get(), t);
    return ggml_backend_buft_get_alloc_size_n(ggml_backend_buffer_get_type(t->buffer), &plan, 1);
}

static bool check_shortlist_fit(llama_context * ctx, bool &) {
    if (!llama_enable_head_shortlist(ctx) || !ctx->get_cparams().head_shortlist) {
        return false;
    }
    const ggml_tensor * copy  = ctx->get_cparams().head_shortlist;
    const size_t        bytes = ggml_backend_buffer_get_size(copy->buffer);
    const size_t        delta = fit_draft_context_bytes(true) - fit_draft_context_bytes(false);
    return delta == planned_alloc_bytes(copy) && delta <= bytes && bytes - delta <= SHORTLIST_BUFFER_PADDING_MAX;
}

static bool skips_shortlist(llama_context * ctx, bool & saw_coarse) {
    return llama_enable_head_shortlist(ctx) && decode_block(ctx, SHORTLIST_TOKENS, 0) && !saw_coarse;
}

static bool rejects_shortlist(llama_context * ctx, bool & saw_coarse) {
    return !llama_enable_head_shortlist(ctx) && decode_block(ctx, SHORTLIST_TOKENS, 0) && !saw_coarse;
}

// the shortlist ranks before the logit scale, so a negative scale keeps the full head; a vocabulary smaller than the
// shortlist gets no copy
static bool check_shortlist_bypassed() {
    return run_on_shortlist_contexts(case_type::shortlist_draft_negative_scale, skips_shortlist) &&
           run_on_shortlist_contexts(case_type::shortlist_draft_small_vocab, rejects_shortlist);
}

static bool finite_head_input(const ggml_tensor * h) {
    std::array<float, SHORTLIST_N_EMBD> row;
    if (h->type != GGML_TYPE_F32 || h->ne[0] != SHORTLIST_N_EMBD || h->nb[0] != sizeof(float)) {
        return false;
    }
    for (int64_t i = 0; i < ggml_nrows(h); ++i) {
        int64_t y, z, w;
        ggml_unravel_index(h, i*h->ne[0], nullptr, &y, &z, &w);
        ggml_backend_tensor_get(h, row.data(), y*h->nb[1] + z*h->nb[2] + w*h->nb[3], sizeof(row));
        if (!std::all_of(row.begin(), row.end(), [](float x) { return std::isfinite(x); })) {
            return false;
        }
    }
    return true;
}

struct anchor_probe {
    int32_t block, seqs;
    const ggml_tensor * head;
    const ggml_tensor * gate;
    const ggml_tensor * coarse = nullptr;
    bool poison = false, valid = true;
    struct {
        int64_t norm, head, gate, coarse, rescore, coarse_top, top;
    } rows = {};

    int32_t total() const { return block*seqs; }
    llama_token token(int32_t i) const { return (i + 1) % N_PLANTED_ROWS; }

    void observe_norm(ggml_tensor * t) {
        valid &= t->type == GGML_TYPE_F32 && t->ne[0] == SHORTLIST_N_EMBD && t->ne[1] == total() &&
                 ggml_is_contiguous(t);
        rows.norm += ggml_nrows(t);
        if (poison && valid) {
            std::array<float, SHORTLIST_N_EMBD> nan;
            nan.fill(std::numeric_limits<float>::quiet_NaN());
            for (int32_t s = 0; s < seqs; ++s) {
                ggml_backend_tensor_set(t, nan.data(), s*block*t->nb[1], sizeof(nan));
            }
        }
    }

    int64_t * projection_rows(const ggml_tensor * a) {
        if (a == head)   { return &rows.head; }
        if (a == gate)   { return &rows.gate; }
        if (a == coarse) { return &rows.coarse; }
        if (a->op == GGML_OP_RESHAPE && a->src[0]->op == GGML_OP_GET_ROWS && a->src[0]->src[0] == head) {
            return &rows.rescore;
        }
        return nullptr;
    }

    bool observe(ggml_tensor * t, bool ask) {
        if (std::strcmp(t->name, "result_norm") == 0) {
            if (!ask) { observe_norm(t); }
            return true;
        }
        if (t->op == GGML_OP_MUL_MAT) {
            auto * count = projection_rows(t->src[0]);
            if (!count) { return false; }
            if (!ask) {
                valid &= *count == 0 && (!poison || finite_head_input(t->src[1]));
                if (count == &rows.rescore) {
                    valid &= t->ne[0] == LLAMA_HEAD_SHORTLIST_SIZE && t->ne[1] == 1;
                }
                *count = ggml_nrows(t);
            }
            return true;
        }
        if (t->op == GGML_OP_TOP_K) {
            if (!ask) {
                const bool coarse_top = t->ne[0] == LLAMA_HEAD_SHORTLIST_SIZE;
                auto & count = coarse_top ? rows.coarse_top : rows.top;
                valid &= count == 0 && (coarse_top || t->ne[0] == SELECTOR_TOP_K);
                count = ggml_nrows(t);
            }
            return true;
        }
        return false;
    }

    bool check_shape(bool reference) const {
        const int32_t n = reference ? total() : (block - 1)*seqs;
        const bool use_shortlist = coarse && total() <= LLAMA_HEAD_SHORTLIST_MAX_ROWS;
        const int32_t short_rows = use_shortlist ? n : 0;
        return valid && rows.norm == total() && rows.gate == n && rows.top == n &&
               rows.head == (use_shortlist ? 0 : n) && rows.coarse == short_rows &&
               rows.coarse_top == short_rows && rows.rescore == short_rows;
    }
};

static bool observe_anchor(ggml_tensor * t, bool ask, void * data) {
    return static_cast<anchor_probe *>(data)->observe(t, ask);
}

struct anchor_output {
    std::vector<float> lattice;
    std::vector<llama_tokens> drafts;

    bool capture(llama_context * ctx, const anchor_probe & p) {
        const float * out = llama_get_embeddings_nextn(ctx);
        if (!out) { return false; }
        lattice.assign(out, out + p.total()*SHORTLIST_N_EMBD);
        if (!std::all_of(lattice.begin(), lattice.end(), [](float x) { return std::isfinite(x); })) { return false; }
        common_params_speculative_draft params;
        params.p_min = params.p_cum_min = 0.0f;
        params.n_min = params.n_short = 0;
        drafts.resize(p.seqs);
        const std::array<float, SHORTLIST_N_EMBD> zero = {};
        for (int32_t s = 0; s < p.seqs; ++s) {
            const float * block = out + s*p.block*SHORTLIST_N_EMBD;
            if (std::memcmp(block, zero.data(), sizeof(zero)) != 0) { return false; }
            common_speculative_lattice_walk(block, SHORTLIST_N_EMBD, p.block, SELECTOR_TOP_K, params,
                    nullptr, 1.0f, drafts[s], nullptr);
            if ((int32_t) drafts[s].size() != p.block - 1) { return false; }
            for (int32_t pos = 1; pos < p.block; ++pos) {
                if (drafts[s][pos - 1] != planted_id(p.token(s*p.block + pos), 0)) { return false; }
            }
        }
        return true;
    }

    bool matches(const anchor_output & other) const {
        return drafts == other.drafts && lattice.size() == other.lattice.size() &&
               std::memcmp(lattice.data(), other.lattice.data(), lattice.size()*sizeof(float)) == 0;
    }
};

static bool anchor_decode(llama_context * ctx, anchor_probe & p, bool reference, bool poison, anchor_output & out) {
    p.poison = poison;
    p.valid = true;
    p.rows = {};
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch batch = llama_batch_init(p.total(), 0, 1);
    batch.n_tokens = p.total();
    for (int32_t i = 0; i < p.total(); ++i) {
        batch.token[i] = p.token(i);
        batch.pos[i] = i % p.block;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = i / p.block;
        batch.logits[i] = false;
    }
    const bool ok = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    if (ok && out.capture(ctx, p) && p.check_shape(reference)) { return true; }
    fprintf(stderr, "anchor decode: T=%d B=%d reference=%d poison=%d norm/head/gate/coarse/rescore/top64/top%d "
            "rows=%lld/%lld/%lld/%lld/%lld/%lld/%lld\n", p.block, p.seqs, reference, poison, SELECTOR_TOP_K,
            (long long) p.rows.norm, (long long) p.rows.head, (long long) p.rows.gate, (long long) p.rows.coarse,
            (long long) p.rows.rescore, (long long) p.rows.coarse_top, (long long) p.rows.top);
    return false;
}

static bool check_anchor_case(llama_context * target, llama_model * draft, int32_t block, int32_t seqs) {
    anchor_probe probe = { block, seqs, llama_get_model(target)->output, draft->dflash_selector_hidden };
    llama_sampler_ptr sampler(common_sampler_init_argmax_backend());
    llama_sampler_seq_config config = { 0, sampler.get() };
    auto cp = block_context_params();
    cp.ctx_other = target;
    cp.n_seq_max = seqs;
    cp.n_ctx *= seqs;
    cp.n_batch = cp.n_ubatch = probe.total();
    cp.n_threads = cp.n_threads_batch = 1;
    cp.kv_unified = true; // keep all sequences in a single non-causal ubatch
    cp.samplers = &config;
    cp.n_samplers = 1;
    cp.cb_eval = observe_anchor;
    cp.cb_eval_user_data = &probe;
    llama_context_ptr ctx(llama_init_from_model(draft, cp));
    if (!ctx) { return false; }
    llama_set_causal_attn(ctx.get(), false);
    llama_set_embeddings_nextn(ctx.get(), true, false);
    for (bool shortlist : { false, true }) {
        if (shortlist && !llama_enable_head_shortlist(ctx.get())) { return false; }
        probe.coarse = ctx->get_cparams().head_shortlist;
        // With no requested logits the attached sampler preserves all rows without disabling the shortlist.
        anchor_output ref, actual, poisoned;
        if (!llama_set_sampler(ctx.get(), 0, sampler.get()) || !anchor_decode(ctx.get(), probe, true, false, ref) ||
                !llama_set_sampler(ctx.get(), 0, nullptr) || !anchor_decode(ctx.get(), probe, false, false, actual) ||
                !ref.matches(actual) || !anchor_decode(ctx.get(), probe, false, true, poisoned) || !ref.matches(poisoned)) {
            fprintf(stderr, "anchor parity: T=%d B=%d shortlist=%d\n", block, seqs, shortlist);
            return false;
        }
    }
    return true;
}

static bool check_anchor_parity() {
    ggml_backend_dev_t devices[] = { nullptr };
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false; // plain Q5_1 head and gate; the coarse copy is Q2_K
    if (!write_model(case_type::shortlist_target, true)) { return false; }
    llama_model_ptr tgt(llama_model_load_from_file(SHORTLIST_TARGET_PATH, mp));
    llama_context_ptr target(tgt ? llama_init_from_model(tgt.get(), block_context_params()) : nullptr);
    if (!target) { return false; }
    // At the crossover, the compact width fits the shortlist but the original width does not (36 -> 32).
    constexpr int32_t cross_seqs = 4;
    constexpr int32_t cross_block = LLAMA_HEAD_SHORTLIST_MAX_ROWS / cross_seqs + 1;
    for (int32_t block : { 2, 3, 8, cross_block }) {
        if (!write_model(case_type::shortlist_draft, true, 1, block)) { return false; }
        llama_model_ptr draft(llama_model_load_from_file(PATH, mp));
        if (!draft) { return false; }
        if (block == cross_block) {
            if (!check_anchor_case(target.get(), draft.get(), block, cross_seqs)) { return false; }
        } else {
            for (int32_t seqs : { 1, 2 }) {
                if (!check_anchor_case(target.get(), draft.get(), block, seqs)) { return false; }
            }
        }
    }
    return true;
}

// Each row has a different direction so even after RMS normalization a stale row is detectable.
static std::vector<float> make_target_features(int64_t n_embd_enc) {
    std::vector<float> features(N_BLOCK * n_embd_enc);
    for (size_t i = 0; i < features.size(); ++i) {
        features[i] = float(1 + (i % n_embd_enc + i / n_embd_enc) % n_embd_enc);
    }
    return features;
}

static void append_rms_norm(const float * row, std::vector<float> & out) {
    const float scale = 1.0f / std::sqrt(std::inner_product(row, row + N_EMBD, row, 0.0f) / N_EMBD + RMS_NORM_EPS);
    for (int64_t i = 0; i < N_EMBD; ++i) {
        out.push_back(row[i] * scale);
    }
}

// the encoder output with the identity fc: the rms norm of each row's first target layer features
static std::vector<float> expected_encoder_output(const std::vector<float> & features, int64_t n_embd_enc) {
    std::vector<float> out;
    for (int64_t r = 0; r < N_BLOCK; ++r) {
        append_rms_norm(features.data() + r * n_embd_enc, out);
    }
    return out;
}

static bool values_match(const std::vector<float> & values, const std::vector<float> & expected) {
    if (values.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0; i < values.size(); ++i) {
        if (std::fabs(values[i] - expected[i]) > REL_TOLERANCE * std::max(1.0f, std::fabs(expected[i]))) {
            return false;
        }
    }
    return true;
}

// a head the loader stored repacked or split has no row views, so the drafter ignores the ranges and returns the full-head logits
static bool run_ignored_draft_vocab_decodes(llama_context * ctx) {
    std::vector<float> full;
    std::vector<float> ignored;
    return decode_block(ctx, true) && read_last_logits(ctx, full) &&
        llama_set_draft_vocab(ctx, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) &&
        decode_block(ctx, true) && read_last_logits(ctx, ignored) && values_match(ignored, full);
}

static bool run_quantized_head_decodes(llama_context * ctx) {
    const llama_model * model = llama_get_model(ctx);
    return model->has_backend_layout(model->output) ? run_ignored_draft_vocab_decodes(ctx) : run_draft_vocab_decodes(ctx);
}

// the CPU backend may repack a Q4_0 head, interleaving rows that a view at an arbitrary row does not address
static bool check_quantized_head_draft_vocab() {
    return run_on_dflash2_context(case_type::quantized_head, run_quantized_head_decodes);
}

static bool decode_target_features(llama_context * ctx, const std::vector<float> & features, int64_t n_embd_enc, int32_t n_rows) {
    llama_batch batch = llama_batch_init(n_rows, (int32_t) n_embd_enc, 1);
    batch.n_tokens = n_rows;
    std::copy_n(features.data(), n_rows * n_embd_enc, batch.embd);
    for (int32_t i = 0; i < n_rows; ++i) {
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = false;
    }
    const bool decoded = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return decoded;
}

static bool capture_fused_encoder(llama_model * model, const std::vector<float> & features, int64_t n_embd_enc,
                                  int32_t first_rows, observed_tensor & observed) {
    auto cp = block_context_params();
    cp.n_threads = cp.n_threads_batch = 1;
    cp.cb_eval = observe_tensor; // Observe the projection and keep both graphs on the main (non-slot) scheduler.
    cp.cb_eval_user_data = &observed;
    llama_context_ptr ctx(llama_init_from_model(model, cp));
    if (!ctx) {
        return false;
    }
    if (first_rows > 0) {
        if (!decode_target_features(ctx.get(), features, n_embd_enc, first_rows) ||
                observed.values.size() != size_t(first_rows * N_EMBD)) {
            return false;
        }
        // Clear KV, not the narrow graph plan, so the wider injection has the same positions as the cold reference.
        llama_memory_clear(llama_get_memory(ctx.get()), true);
    }
    return decode_target_features(ctx.get(), features, n_embd_enc, N_BLOCK);
}

// an injection batch carries the target features at the encoder input width, and the decode graph encodes them
static bool check_fused_encoder() {
    if (!write_model(case_type::valid_selector, true, N_FUSED_TARGET_LAYERS)) {
        return false;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_load_from_file(PATH, mparams));
    if (!model) {
        return false;
    }
    const int64_t n_embd_enc = N_EMBD * N_FUSED_TARGET_LAYERS;
    const auto features = make_target_features(n_embd_enc);
    constexpr int32_t narrow = N_BLOCK - 1;
    observed_tensor cold = { "inp_g_embeddings", {} }, widened = { cold.name, {} };
    if (!capture_fused_encoder(model.get(), features, n_embd_enc, 0, cold) ||
            !values_match(cold.values, expected_encoder_output(features, n_embd_enc)) ||
            !capture_fused_encoder(model.get(), features, n_embd_enc, narrow, widened) ||
            widened.values.size() != cold.values.size() ||
            std::memcmp(widened.values.data(), cold.values.data(), cold.values.size() * sizeof(float)) != 0) {
        return false;
    }
    printf("DFlash2 injection: %d -> %d rows, %zu projected feature bytes match the cold graph\n",
            narrow, N_BLOCK, cold.values.size() * sizeof(float));
    return true;
}

static bool extraction_enabled(const llama_context * ctx) {
    const auto & layers = ctx->get_cparams().embeddings_layer_inp;
    return std::any_of(layers.begin(), layers.end(), [](llama_layer_input l) { return l != LLAMA_LAYER_INPUT_NONE; });
}

static bool spec_init_rejects(common_params_speculative & params) {
    try {
        common_speculative_free(common_speculative_init(params, 1));
    } catch (const std::runtime_error &) {
        return true;
    }
    return false;
}

// a draft vocabulary for a drafter without a selector stops the speculative setup and leaves the target context unchanged
// the attention window bounds prompt rows a draft can attend: only a drafter whose every layer is SWA has one
static bool check_attn_window(case_type kind, int32_t expected) {
    if (!write_model(kind)) {
        return false;
    }
    llama_model_params params = llama_model_default_params();
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(PATH, params);
    const bool ok = model && llama_model_attn_window(model) == expected;
    llama_model_free(model);
    return ok;
}

// DSpine reuses the DFlash2 lattice width accessor, so a DFlash2 selector draft must not be reported as DSpine
static bool check_not_dspine(case_type kind) {
    if (!write_model(kind)) {
        return false;
    }
    llama_model_params params = llama_model_default_params();
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(PATH, params);
    const bool ok = model && !llama_model_is_dspine(model);
    llama_model_free(model);
    return ok;
}

// the speculative params of a draft-dflash run on the written drafter, as the argument parser resolves them
static common_params_speculative resolved_spec(case_type kind, bool width_explicit, bool probabilistic) {
    common_params_speculative spec;
    spec.types                = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    spec.draft.mparams.path   = PATH;
    spec.draft.width_explicit = width_explicit;
    spec.draft.probabilistic  = probabilistic;
    if (write_model(kind)) {
        common_speculative_set_default_n_max(spec);
    }
    return spec;
}

// a greedy DFlash2 drafter with no width option drafts its trained block (block_size 4 here) with auto_width; a width
// option, sampling, a drafter without a selector or a DSpine head keep the draft-dflash default
static bool check_auto_width() {
    const common_params_speculative dflash2   = resolved_spec(case_type::valid_selector, false, false);
    const common_params_speculative with_option = resolved_spec(case_type::valid_selector, true, false);
    const common_params_speculative sampled   = resolved_spec(case_type::valid_selector, false, true);
    const common_params_speculative legacy    = resolved_spec(case_type::legacy, false, false);
    const common_params_speculative dspine    = resolved_spec(case_type::dspine_head, false, false);
    const int32_t n_dflash = common_params_speculative_draft::n_max_dflash;
    return dflash2.draft.auto_width && dflash2.draft.n_max == 3 &&
           !with_option.draft.auto_width && with_option.draft.n_max == n_dflash &&
           !sampled.draft.auto_width && sampled.draft.n_max == n_dflash &&
           !legacy.draft.auto_width && legacy.draft.n_max == n_dflash &&
           !dspine.draft.auto_width && dspine.draft.n_max == n_dflash;
}

// the speculative params llama-server resolves from argv on the written greedy DFlash2 drafter (the server resolves
// the default n_max when it handles its models, after parsing)
static bool parsed_spec(const std::vector<std::string> & flags, common_params_speculative & spec) {
    std::vector<std::string> args = { "test-dflash-loader", "--spec-type", "draft-dflash", "-md", PATH };
    args.insert(args.end(), flags.begin(), flags.end());
    std::vector<char *> argv;
    for (auto & arg : args) {
        argv.push_back(arg.data());
    }
    common_params params;
    if (!write_model(case_type::valid_selector) ||
            !common_params_parse((int) argv.size(), argv.data(), params, LLAMA_EXAMPLE_SERVER)) {
        return false;
    }
    common_speculative_set_default_n_max(params.speculative);
    spec = params.speculative;
    return true;
}

static bool flag_keeps_auto_width(const std::vector<std::string> & flags) {
    common_params_speculative spec;
    return parsed_spec(flags, spec) && spec.draft.auto_width;
}

// with no width flag the drafter gets auto_width, and each width flag alone takes it away
static bool check_width_flags() {
    if (!flag_keeps_auto_width({})) {
        return false;
    }
    const std::vector<std::vector<std::string>> width_flags = {
        { "--spec-draft-n-max", "3" }, { "--spec-draft-p-min", "0.5" }, { "--spec-draft-p-cum-min", "0.5" },
        { "--spec-draft-n-short", "2" }, { "--spec-draft-n-auto" }, { "--no-spec-draft-n-auto" },
    };
    return std::none_of(width_flags.begin(), width_flags.end(), flag_keeps_auto_width);
}

// with auto_width, a caller that does not pick the width per step cuts the walk at p_cum_min_dflash2; a caller that
// picks it, or a run without auto_width, keeps its own cut
static bool check_auto_width_walk_params() {
    common_params_speculative_draft params;
    params.p_cum_min  = 0.25f;
    params.auto_width = true;
    const float cut_picked = common_speculative_walk_params(params, true).p_cum_min;
    const float cut_auto   = common_speculative_walk_params(params, false).p_cum_min;
    params.auto_width = false;
    const float cut_off    = common_speculative_walk_params(params, false).p_cum_min;
    return cut_picked == 0.25f && cut_auto == common_params_speculative_draft::p_cum_min_dflash2 && cut_off == 0.25f;
}

// the softcap placement a drafter of kind loads with
static bool check_softcap_after(case_type kind, bool expected) {
    if (!write_model(kind)) {
        return false;
    }
    llama_model_params params = llama_model_default_params();
    params.no_alloc = true;
    params.load_mode = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(PATH, params);
    const bool ok = model && model->hparams.dflash_selector_softcap_after == expected;
    llama_model_free(model);
    return ok;
}

static bool decode_lattice(llama_context * ctx) {
    return decode_block(ctx, false) && llama_get_embeddings_nextn(ctx) != nullptr;
}

static std::vector<float> decoded_lattice;

static bool capture_lattice(llama_context * ctx) {
    if (!decode_lattice(ctx)) {
        return false;
    }
    const float * rows = llama_get_embeddings_nextn(ctx);
    decoded_lattice.assign(rows, rows + N_BLOCK * N_EMBD);
    return true;
}

// a padded codebook gives the lattice of the unpadded one: candidates are token ids, so no padding row is read
static bool check_padded_codebook_parity(case_type kind) {
    if (!run_on_dflash2_context(case_type::valid_selector, capture_lattice)) {
        return false;
    }
    const std::vector<float> unpadded = std::move(decoded_lattice);
    return run_on_dflash2_context(kind, capture_lattice) && decoded_lattice == unpadded;
}

static void set_full_draft_vocab(common_params_speculative & params) {
    params.draft.vocab_ranges = { 0, (int32_t) N_VOCAB };
}

static void set_head_shortlist(common_params_speculative & params) {
    params.draft.head_shortlist = true;
}

// an option the legacy drafter cannot take stops the speculative setup and leaves target extraction off
static bool check_rejected_option(void (*set_option)(common_params_speculative &)) {
    if (!write_model(case_type::legacy, true)) {
        return false;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(PATH, mparams);
    if (!model) {
        return false;
    }
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = N_EMBD;
    cparams.n_batch = N_BLOCK;
    cparams.n_ubatch = N_BLOCK;
    llama_context * ctx_tgt = llama_init_from_model(model, cparams);
    llama_context * ctx_dft = llama_init_from_model(model, cparams);

    bool ok = false;
    if (ctx_tgt && ctx_dft) {
        common_params_speculative params;
        params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
        params.draft.ctx_tgt = ctx_tgt;
        params.draft.ctx_dft = ctx_dft;
        set_option(params);
        ok = spec_init_rejects(params) && !extraction_enabled(ctx_tgt);
    }
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model);
    return ok;
}

static void fill_target_tensor(ggml_tensor * tensor, void *) {
    const std::vector<float> values(ggml_nelements(tensor), TARGET_WEIGHT);
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

static gguf_context * target_metadata() {
    gguf_context * meta = gguf_init_empty();
    gguf_set_val_str(meta, "general.architecture", "llama");
    gguf_set_val_u32(meta, "llama.vocab_size", N_VOCAB);
    gguf_set_val_u32(meta, "llama.context_length", N_WINDOW_CTX);
    gguf_set_val_u32(meta, "llama.embedding_length", N_EMBD);
    gguf_set_val_u32(meta, "llama.feed_forward_length", N_FF);
    gguf_set_val_u32(meta, "llama.block_count", N_TARGET_LAYERS);
    gguf_set_val_u32(meta, "llama.attention.head_count", N_TARGET_HEADS);
    gguf_set_val_u32(meta, "llama.attention.head_count_kv", N_TARGET_HEADS);
    gguf_set_val_f32(meta, "llama.attention.layer_norm_rms_epsilon", RMS_NORM_EPS);
    gguf_set_val_str(meta, "tokenizer.ggml.model", "no_vocab");
    return meta;
}

static llama_context * window_context(llama_model * model, uint32_t n_batch) {
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = N_WINDOW_CTX;
    cparams.n_batch = n_batch;
    cparams.n_ubatch = n_batch;
    return llama_init_from_model(model, cparams);
}

static void add_prompt_rows(common_batch & batch, llama_pos pos_beg, int32_t n) {
    for (int32_t i = 0; i < n; ++i) {
        batch.add(PROMPT_TOKEN, pos_beg + i, 0, i == n - 1);
    }
}

// one prefill batch of the target, then the injection of its attended rows into the drafter; like the server, the
// prompt end is the position after the last prompt row
static bool prefill(llama_context * ctx_tgt, common_speculative * spec, llama_pos pos_beg, int32_t n) {
    common_speculative_set_prompt_end(spec, 0, pos_beg + n);
    common_batch batch(ctx_tgt);
    add_prompt_rows(batch, pos_beg, n);
    return llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 && common_speculative_process(spec, batch);
}

// a cached prefix followed by a suffix longer than the window: the drafter drops the prefix rows it holds below the
// window, or the first attended row of the suffix leaves a position gap that its context rejects
static bool run_window_gap(llama_context * ctx_tgt, llama_context * ctx_dft) {
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    params.draft.ctx_tgt = ctx_tgt;
    params.draft.ctx_dft = ctx_dft;
    common_speculative * spec = common_speculative_init(params, 1);
    const bool ok = spec && prefill(ctx_tgt, spec, 0, N_CACHED_PREFIX) &&
            prefill(ctx_tgt, spec, N_CACHED_PREFIX, N_LONG_SUFFIX);
    common_speculative_free(spec);

    const llama_pos pos_next = N_CACHED_PREFIX + N_LONG_SUFFIX;
    llama_memory_t mem = llama_get_memory(ctx_dft);
    return ok && llama_memory_seq_pos_min(mem, 0) == pos_next - (llama_pos) N_SWA + 1 &&
            llama_memory_seq_pos_max(mem, 0) == pos_next - 1;
}

static bool check_cached_prefix_below_window() {
    if (!write_model(case_type::sliding_window, true)) {
        return false;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    gguf_context * meta = target_metadata();
    llama_model * model_tgt = llama_model_init_from_user(meta, fill_target_tensor, nullptr, mparams);
    llama_model * model_dft = llama_model_load_from_file(PATH, mparams);
    llama_context * ctx_tgt = model_tgt ? window_context(model_tgt, N_WINDOW_CTX) : nullptr;
    llama_context * ctx_dft = model_dft ? window_context(model_dft, N_BLOCK) : nullptr;

    const bool ok = ctx_tgt && ctx_dft && run_window_gap(ctx_tgt, ctx_dft);
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model_dft);
    llama_model_free(model_tgt);
    gguf_free(meta);
    return ok;
}

struct block_output {
    llama_tokens tokens;
    std::vector<float> logits;

    bool read_logits(llama_context * ctx, int32_t first) {
        logits.reserve(N_BLOCK * N_VOCAB);
        for (int32_t i = 0; i < N_BLOCK; ++i) {
            const float * row = llama_get_logits_ith(ctx, first + i);
            if (!row || !std::all_of(row, row + N_VOCAB, [](float v) { return std::isfinite(v); })) {
                return false;
            }
            logits.insert(logits.end(), row, row + N_VOCAB);
        }
        return true;
    }
};

static void fill_block_target(ggml_tensor * tensor, void *) {
    if (std::strcmp(tensor->name, "token_embd.weight") != 0) {
        fill_target_tensor(tensor, nullptr);
        return;
    }
    std::vector<float> values(ggml_nelements(tensor), 0.0f);
    fill_identity_rows(values.data(), N_EMBD, N_EMBD);
    ggml_backend_tensor_set(tensor, values.data(), 0, ggml_nbytes(tensor));
}

using injection_row = std::array<float, N_FUSED_TARGET_LAYERS * N_EMBD>;
using injection_rows = std::array<injection_row, INJECTION_ROWS>;

static bool inject_and_capture(llama_context * target, common_speculative * spec, injection_rows & rows,
                               llama_pos first, int32_t count) {
    common_batch batch(target);
    for (int32_t i = 0; i < count; ++i) {
        const llama_pos pos = first + i;
        batch.add(pos, pos, 0, i + 1 == count); // distinct one-hot token embedding per position
    }
    if (llama_process(target, LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 || !common_speculative_process(spec, batch)) {
        return false;
    }
    for (int32_t layer = 0; layer < N_FUSED_TARGET_LAYERS; ++layer) {
        const float * src = llama_get_embeddings_layer_inp(target, layer);
        for (int32_t i = 0; i < count; ++i) {
            std::copy_n(src + i*N_EMBD, N_EMBD, rows[first + i].begin() + layer*N_EMBD);
        }
    }
    return true;
}

static std::vector<uint8_t> injected_kv(llama_context * ctx) {
    std::vector<uint8_t> bytes(llama_state_seq_get_size(ctx, 0));
    if (bytes.empty() || llama_state_seq_get_data(ctx, bytes.data(), bytes.size(), 0) != bytes.size()) {
        return {};
    }
    return bytes;
}

// Replay identical graph shapes, using either ordinary copied embedding rows or the fixed storage from init.
static bool replay_injection(llama_context * ctx, const injection_rows & rows, llama_batch_ext * staging = nullptr) {
    llama_memory_clear(llama_get_memory(ctx), true);
    common_batch copied(ctx);
    const float * base = staging ? staging->fixed_embd.get() : nullptr;
    const size_t capacity = llama_n_ubatch(ctx);
    if (staging && (!base || staging->fixed_embd_rows != capacity)) {
        return false;
    }
    llama_pos first = 0;
    for (int32_t count : { INJECTION_PREFIX, N_BLOCK, INJECTION_TAIL }) {
        float * dst = staging ? llama_batch_ext_embd_rows_begin(staging, 0, count) : nullptr;
        if (staging && (dst != base || staging->fixed_embd_rows != capacity)) {
            fprintf(stderr, "DFlash staging storage changed at chunk size %d\n", count);
            return false;
        }
        copied.clear();
        for (int32_t i = 0; i < count; ++i) {
            const llama_pos pos = first + i;
            const auto & row = rows[pos];
            if (staging) {
                std::copy(row.begin(), row.end(), dst + i*row.size());
                if (!llama_batch_ext_set_pos(staging, i, &pos)) {
                    return false;
                }
            } else {
                copied.add_embd({ row.data(), 1, row.size() }, &pos, 0, false);
            }
        }
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, staging ? staging : copied.get()) != 0) {
            return false;
        }
        first += count;
    }
    return true;
}

static bool check_llama_fixed_embd_rows() {
    gguf_context_ptr meta(target_metadata());
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), fill_block_target, nullptr, mp));
    auto cp = block_context_params();
    cp.n_batch = INJECTION_ROWS; // larger than one physical batch
    llama_context_ptr ctx(model ? llama_init_from_model(model.get(), cp) : nullptr);
    if (!ctx) {
        return false;
    }

    const size_t capacity = llama_n_batch(ctx.get());
    const size_t width = llama_model_n_embd_inp(model.get());
    llama_batch_ext_ptr batch(llama_batch_ext_init_embd_rows(ctx.get(), capacity, width));
    llama_batch_ext_ptr wrong_width(llama_batch_ext_init_embd_rows(ctx.get(), capacity, width + 1));
    llama_batch_ext_ptr too_many(llama_batch_ext_init_embd_rows(ctx.get(), capacity + 1, width));
    llama_batch_ext_ptr empty(llama_batch_ext_init_embd_rows(ctx.get(), 0, width));
    return batch && !wrong_width && !too_many && !empty && llama_batch_ext_embd_rows_begin(batch.get(), 0, capacity);
}

static bool check_injection_parity() {
    if (!write_model(case_type::injection_parity, true, N_FUSED_TARGET_LAYERS)) {
        return false;
    }
    ggml_backend_dev_t devices[] = { nullptr };
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    gguf_context_ptr meta(target_metadata());
    llama_model_ptr tgt(llama_model_init_from_user(meta.get(), fill_block_target, nullptr, mp));
    llama_model_ptr dft(llama_model_load_from_file(PATH, mp));
    if (!tgt || !dft) {
        return false;
    }
    auto cp = block_context_params();
    cp.n_threads = cp.n_threads_batch = 1;
    cp.type_k = cp.type_v = GGML_TYPE_F32;
    cp.n_batch = INJECTION_ROWS;
    llama_context_ptr draft(llama_init_from_model(dft.get(), cp));
    cp.n_ubatch = cp.n_batch;
    llama_context_ptr target(llama_init_from_model(tgt.get(), cp));
    if (!draft || !target) {
        return false;
    }
    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH };
    params.draft.ctx_dft = draft.get();
    params.draft.ctx_tgt = target.get();
    common_speculative_ptr spec(common_speculative_init(params, 1));
    injection_rows rows;
    if (!spec || !inject_and_capture(target.get(), spec.get(), rows, 0, INJECTION_PREFIX) ||
            !inject_and_capture(target.get(), spec.get(), rows, INJECTION_PREFIX, N_BLOCK + INJECTION_TAIL)) {
        return false;
    }
    const auto actual = injected_kv(draft.get());
    if (actual.empty() || !replay_injection(draft.get(), rows) || injected_kv(draft.get()) != actual) {
        return false;
    }
    const size_t capacity = llama_n_ubatch(draft.get());
    llama_batch_ext_ptr wrong_width(llama_batch_ext_init_embd_rows(draft.get(), capacity, rows.front().size() + 1));
    llama_batch_ext_ptr staging(llama_batch_ext_init_embd_rows(draft.get(), capacity, rows.front().size()));
    if (wrong_width || !staging || !replay_injection(draft.get(), rows, staging.get()) || injected_kv(draft.get()) != actual) {
        return false;
    }
    // Same tokens, positions and cache layout: only exchange the two layer slices in the final row.
    auto & last = rows.back();
    std::swap_ranges(last.begin(), last.begin() + N_EMBD, last.begin() + N_EMBD);
    if (!replay_injection(draft.get(), rows)) {
        return false;
    }
    const auto swapped = injected_kv(draft.get());
    return swapped.size() == actual.size() && swapped != actual;
}

static void add_block_prompt(common_batch & batch, const llama_tokens & prompt, llama_seq_id seq, llama_pos from) {
    for (llama_pos pos = from; pos < (llama_pos) prompt.size(); ++pos) {
        batch.add(prompt[pos], pos, seq, pos + 1 == (llama_pos) prompt.size());
    }
}

using block_prompts = std::vector<llama_tokens>;
using block_outputs = std::vector<block_output>;

struct injection_trace {
    uint32_t n_ubatch;
    std::vector<int32_t> rows;

    static bool observe(ggml_tensor * tensor, bool ask, void * data) {
        static constexpr char name[] = "inp_g_embeddings";
        if (std::strncmp(tensor->name, name, sizeof(name) - 1) != 0) {
            return false;
        }
        if (!ask) {
            static_cast<injection_trace *>(data)->rows.push_back((int32_t) tensor->ne[1]);
        }
        return true;
    }

    bool matches(const std::vector<int32_t> & expected) const {
        if (rows == expected) {
            return true;
        }
        fprintf(stderr, "DFlash2 injection graph rows (limit %u):", n_ubatch);
        for (const int32_t n : rows) {
            fprintf(stderr, " %d", n);
        }
        fprintf(stderr, "\n");
        return false;
    }
};

static common_params block_params(common_speculative_type type, int32_t n_seq) {
    common_params params;
    params.n_parallel = n_seq;
    params.kv_unified = false;
    params.n_ctx = n_seq * N_WINDOW_CTX;
    params.n_ubatch = params.n_batch = n_seq * N_BLOCK;
    params.cpuparams.n_threads = 1;
    params.speculative.types = { type };
    params.speculative.draft.n_max = type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ? N_BLOCK : N_BLOCK - 1;
    params.speculative.draft.p_min = 0.0f;
    params.speculative.draft.backend_sampling = false; // inspect every logit as well as the sampled IDs
    return params;
}

struct block_run {
    llama_context_ptr target;
    llama_context_ptr draft;
    common_speculative_ptr spec;
    const int32_t n_drafts;

    // device_rows: the draft reads the target's layer input buffer, as a server draft does
    block_run(common_params params, llama_model * tgt, llama_model * dft, injection_trace * trace = nullptr,
              bool device_rows = false) :
            n_drafts(params.speculative.draft.n_max) {
        target.reset(llama_init_from_model(tgt, common_context_params_to_llama(params)));
        auto draft_params = common_context_params_to_llama(common_base_params_to_speculative(params));
        if (trace) {
            draft_params.n_ubatch = trace->n_ubatch;
            draft_params.cb_eval = injection_trace::observe;
            draft_params.cb_eval_user_data = trace;
        }
        if (device_rows) {
            draft_params.ctx_other = target.get();
        }
        draft.reset(llama_init_from_model(dft, draft_params));
        if (target && draft) {
            params.speculative.draft.ctx_tgt = target.get();
            params.speculative.draft.ctx_dft = draft.get();
            spec.reset(common_speculative_init(params.speculative, params.n_parallel));
        }
    }

    bool inject(const block_prompts & prompts, llama_seq_id first = 0, llama_pos from = 0) {
        if (!spec) {
            return false;
        }
        common_batch batch(target.get());
        for (llama_seq_id seq = first; seq < (llama_seq_id) prompts.size(); ++seq) {
            add_block_prompt(batch, prompts[seq], seq, from);
        }
        return llama_process(target.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 &&
               common_speculative_process(spec.get(), batch);
    }

    void propose(const block_prompts & prompts, block_outputs & outputs, std::vector<float> * probabilities = nullptr) {
        outputs.resize(prompts.size());
        for (llama_seq_id seq = 0; seq < (llama_seq_id) prompts.size(); ++seq) {
            auto & dp = common_speculative_get_draft_params(spec.get(), seq);
            dp.drafting = true;
            dp.pos0 = (llama_pos) prompts[seq].size();
            dp.id_last = prompts[seq].front();
            dp.prompt = &prompts[seq];
            dp.result = &outputs[seq].tokens;
            dp.result_p = probabilities ? &probabilities[seq] : nullptr;
        }
        common_speculative_draft(spec.get());
    }

    bool decode(const block_prompts & prompts, block_outputs & outputs) {
        propose(prompts, outputs);
        return read_outputs(outputs);
    }

    bool read_outputs(block_outputs & outputs) {
        for (size_t seq = 0; seq < outputs.size(); ++seq) {
            if ((int32_t) outputs[seq].tokens.size() != n_drafts ||
                !outputs[seq].read_logits(draft.get(), (int32_t) seq * N_BLOCK)) {
                fprintf(stderr, "seq %zu: expected %d drafts and %d finite logit rows\n", seq, n_drafts, N_BLOCK);
                return false;
            }
        }
        return true;
    }
};

static bool same_block(const block_output & a, const block_output & b) {
    return a.tokens == b.tokens && values_match(a.logits, b.logits);
}

static bool check_alone(common_speculative_type type, llama_model * tgt, llama_model * dft,
                        const llama_tokens & prompt, const block_output & shared) {
    block_run single(block_params(type, 1), tgt, dft);
    const block_prompts prompts = { prompt };
    block_outputs alone;
    return single.inject(prompts) && single.decode(prompts, alone) && same_block(shared, alone.front());
}

struct block_models {
    llama_model_ptr target;
    llama_model_ptr draft;

    explicit block_models(case_type kind) {
        if (!write_model(kind, true)) {
            return;
        }
        ggml_backend_dev_t devices[] = { nullptr };
        auto mp = llama_model_default_params();
        mp.devices = devices;
        mp.n_gpu_layers = 0;
        gguf_context_ptr meta(target_metadata());
        target.reset(llama_model_init_from_user(meta.get(), fill_block_target, nullptr, mp));
        draft.reset(llama_model_load_from_file(PATH, mp));
    }
};

static bool check_shared_blocks(common_speculative_type type) {
    block_models models(type == COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK ? case_type::dspark : case_type::legacy);
    if (!models.target || !models.draft) {
        return false;
    }

    constexpr llama_token token_a = 4, token_b = 5, replacement = 6;
    block_prompts prompts = { llama_tokens(N_BLOCK - 1, token_a), llama_tokens(N_BLOCK, token_b) };
    block_run shared(block_params(type, (int32_t) prompts.size()), models.target.get(), models.draft.get());
    block_outputs before, after;
    if (!shared.inject(prompts) || !shared.decode(prompts, before) ||
        !check_alone(type, models.target.get(), models.draft.get(), prompts[0], before[0]) ||
        !check_alone(type, models.target.get(), models.draft.get(), prompts[1], before[1])) {
        return false;
    }

    // Discard both tentative blocks and replace only slot 1's committed suffix. Its anchor stays the same.
    constexpr llama_pos keep = 1;
    auto mem = llama_get_memory(shared.draft.get());
    if (!llama_memory_seq_rm(mem, 0, (llama_pos) prompts[0].size(), -1) || !llama_memory_seq_rm(mem, 1, keep, -1) ||
        !llama_memory_seq_rm(llama_get_memory(shared.target.get()), 1, keep, -1)) {
        return false;
    }
    std::fill(prompts[1].begin() + keep, prompts[1].end(), replacement);
    return shared.inject(prompts, 1, keep) && shared.decode(prompts, after) &&
           same_block(before[0], after[0]) && before[1].tokens != after[1].tokens &&
           !values_match(before[1].logits, after[1].logits) &&
           check_alone(type, models.target.get(), models.draft.get(), prompts[1], after[1]);
}

static constexpr int32_t INJECT_SEQS = 2;
using injection_states = std::array<std::vector<uint8_t>, INJECT_SEQS>;

static bool read_injected_state(llama_context * ctx, llama_seq_id seq, llama_pos first, llama_pos last,
                                std::vector<uint8_t> & bytes) {
    const auto mem = llama_get_memory(ctx);
    if (llama_memory_seq_pos_min(mem, seq) != first || llama_memory_seq_pos_max(mem, seq) != last) {
        return false;
    }
    bytes.resize(llama_state_seq_get_size(ctx, seq));
    return !bytes.empty() && llama_state_seq_get_data(ctx, bytes.data(), bytes.size(), seq) == bytes.size();
}

static bool injection_states_for(llama_model * tgt, llama_model * dft, const block_prompts & prompts,
                                 injection_trace & trace, injection_states & states, bool device_rows) {
    block_run run(block_params(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, INJECT_SEQS), tgt, dft, &trace, device_rows);
    if (!run.spec || !llama_get_kv_unified(run.draft.get()) || llama_supports_embd_row(run.draft.get()) != device_rows) {
        return false;
    }
    // Slot 1 has more prefill to come: its final prompt end makes position zero fall outside the draft window.
    common_speculative_set_prompt_end(run.spec.get(), 1, N_SWA);
    if (!run.inject(prompts)) {
        return false;
    }
    for (llama_seq_id seq = 0; seq < INJECT_SEQS; ++seq) {
        if (!prompts[seq].empty() && !read_injected_state(run.draft.get(), seq, seq == 1 ? 1 : 0,
                    (llama_pos) prompts[seq].size() - 1, states[seq])) {
            return false;
        }
    }
    return true;
}

static void copy_isolated_features(float * dst, llama_context * target, llama_model * dft, llama_pos pos) {
    const int32_t * ids = llama_model_target_layer_ids(dft);
    for (uint32_t k = 0; k < llama_model_target_layer_ids_n(dft); ++k) {
        const float * src = llama_get_embeddings_layer_inp(target, ids[k]) + pos*N_EMBD;
        std::copy_n(src, N_EMBD, dst + k*N_EMBD);
    }
}

// Independent reference: one target forward and one injection, with no calls to the production row packer.
static bool isolated_injection(llama_model * tgt, llama_model * dft, llama_seq_id seq, const llama_tokens & prompt,
                               std::vector<uint8_t> & state) {
    block_run run(block_params(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, INJECT_SEQS), tgt, dft);
    if (!run.spec) {
        return false;
    }
    common_batch source(run.target.get());
    add_block_prompt(source, prompt, seq, 0);
    if (llama_process(run.target.get(), LLAMA_PROCESS_TYPE_DECODE, source.get()) != 0) {
        return false;
    }
    const llama_pos first = seq == 1 ? 1 : 0;
    const size_t width = llama_model_target_layer_ids_n(dft) * N_EMBD;
    std::vector<float> features((prompt.size() - first) * width);
    common_batch batch(run.draft.get());
    for (llama_pos pos = first; pos < (llama_pos) prompt.size(); ++pos) {
        float * row = features.data() + (pos - first)*width;
        copy_isolated_features(row, run.target.get(), dft, pos);
        batch.add_embd({row, 1, width}, &pos, seq, false);
    }
    return llama_process(run.draft.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0 &&
        read_injected_state(run.draft.get(), seq, first, (llama_pos) prompt.size() - 1, state);
}

static bool match_isolated_injections(llama_model * tgt, llama_model * dft, const block_prompts & prompts,
                                      const injection_states & shared) {
    for (llama_seq_id seq = 0; seq < INJECT_SEQS; ++seq) {
        std::vector<uint8_t> state;
        if (!isolated_injection(tgt, dft, seq, prompts[seq], state) || state != shared[seq]) {
            fprintf(stderr, "seq %d: shared injection differs from isolated serialized KV\n", (int) seq);
            return false;
        }
    }
    return true;
}

static constexpr int32_t INJECT_EMBD_ROWS = 2;

// Sequence 0 is an image pinned to one position, sequence 1 a run of free positions.
static void add_pinned_and_free_embeddings(common_batch & batch, const std::array<float, N_EMBD> & embedding) {
    for (llama_seq_id seq = 0; seq < INJECT_SEQS; ++seq) {
        for (int32_t i = 0; i < INJECT_EMBD_ROWS; ++i) {
            const llama_pos pos = seq == 0 ? 0 : i;
            batch.add_embd({ embedding.data(), 1, embedding.size() }, &pos, seq, true);
        }
    }
}

static bool check_pinned_injection(llama_model * tgt, llama_model * dft, bool device_rows) {
    injection_trace trace = { INJECT_SEQS * N_BLOCK, {} };
    block_run run(block_params(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, INJECT_SEQS), tgt, dft, &trace, device_rows);
    if (!run.spec || llama_supports_embd_row(run.draft.get()) != device_rows) {
        return false;
    }
    const std::array<float, N_EMBD> embedding = { 1.0f };
    common_batch batch(run.target.get());
    add_pinned_and_free_embeddings(batch, embedding);
    if (llama_process(run.target.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0 ||
            !common_speculative_process(run.spec.get(), batch)) {
        return false;
    }
    llama_synchronize(run.draft.get());
    const auto mem = llama_get_memory(run.draft.get());
    return trace.matches({ INJECT_EMBD_ROWS }) && llama_memory_seq_pos_max(mem, 0) == -1 &&
            llama_memory_seq_pos_min(mem, 1) == 0 && llama_memory_seq_pos_max(mem, 1) == INJECT_EMBD_ROWS - 1;
}

static bool check_shared_injection(int32_t n_layers, bool device_rows) {
    if (!write_model(case_type::sliding_window, true, n_layers)) {
        return false;
    }
    ggml_backend_dev_t devices[] = { nullptr };
    auto mp = llama_model_default_params();
    mp.devices = devices;
    mp.n_gpu_layers = 0;
    gguf_context_ptr meta(target_metadata());
    // Fixture target_layers are 1..n_layers, so the last tapped layer needs an input of its own.
    gguf_set_val_u32(meta.get(), "llama.block_count", n_layers + 1);
    llama_model_ptr tgt(llama_model_init_from_user(meta.get(), fill_block_target, nullptr, mp));
    llama_model_ptr dft(llama_model_load_from_file(PATH, mp));
    if (!tgt || !dft) {
        return false;
    }

    block_prompts prompts = { { 1, 2, 3 }, { 4, 5, 6, 7, 8 } };
    const int32_t kept = (int32_t) (prompts[0].size() + prompts[1].size() - 1);
    injection_trace full = { INJECT_SEQS * N_BLOCK, {} }, limited = { N_BLOCK, {} };
    injection_states shared, split;
    if (!injection_states_for(tgt.get(), dft.get(), prompts, full, shared, device_rows) || !full.matches({ kept }) ||
            !match_isolated_injections(tgt.get(), dft.get(), prompts, shared) ||
            !injection_states_for(tgt.get(), dft.get(), prompts, limited, split, device_rows) ||
            !limited.matches({ N_BLOCK, kept - N_BLOCK }) || split != shared) {
        return false;
    }

    // Same lengths, positions and IDs: a changed token must alter KV payload, not just its serialization header.
    constexpr llama_token replacement = 9;
    prompts[1].back() = replacement;
    injection_states changed;
    full.rows.clear();
    if (!injection_states_for(tgt.get(), dft.get(), prompts, full, changed, device_rows) || changed[0] != shared[0] ||
            changed[1].size() != shared[1].size() || changed[1] == shared[1] || !check_pinned_injection(tgt.get(), dft.get(), device_rows)) {
        return false;
    }
    printf("DFlash2 injection (%s): %d target layers, %d rows in 1 graph (limit %d: %d+%d), seq KV bitwise equal (%zu/%zu bytes); "
           "changed token changes only seq 1 KV; pinned rows skipped\n", device_rows ? "device rows" : "host copies", n_layers, kept,
           N_BLOCK, N_BLOCK, kept - N_BLOCK, shared[0].size(), shared[1].size());
    return true;
}

static bool check_causal_block_boundary(case_type kind) {
    block_models models(kind);
    if (!models.target || !models.draft) {
        return false;
    }
    const block_prompts prompts = { { 1 }, { 2 } };
    auto params = block_params(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, (int32_t) prompts.size());
    block_run aligned(params, models.target.get(), models.draft.get());
    params.speculative.draft.n_ubatch = N_BLOCK + 1; // room for one block and the start of the next
    block_run uneven(params, models.target.get(), models.draft.get());
    if (!aligned.inject(prompts) || !uneven.inject(prompts)) {
        return false;
    }
    block_outputs reference, actual;
    std::array<std::vector<float>, 2> ref_p, actual_p;
    const bool selector = kind == case_type::causal_selector;
    aligned.propose(prompts, reference, selector ? ref_p.data() : nullptr);
    uneven.propose(prompts, actual, selector ? actual_p.data() : nullptr);
    for (size_t seq = 0; seq < prompts.size(); ++seq) {
        if (reference[seq].tokens.size() != N_BLOCK - 1 || reference[seq].tokens != actual[seq].tokens ||
                (selector && (ref_p[seq].size() != N_BLOCK - 1 || !values_match(ref_p[seq], actual_p[seq])))) {
            fprintf(stderr, "slot %zu: proposals at physical batch %d differ from the aligned batch\n", seq, N_BLOCK + 1);
            return false;
        }
    }
    return true;
}

static constexpr int32_t ABSORB_BLOCK_ROUNDS = 4;

// rounds of an N_BLOCK-row absorb of device rows and an N_BLOCK-token draft block, as in a server decode step;
// returns the draft context's graph reuses, -1 on failure
static int32_t absorb_block_reuses(llama_model * tgt, llama_model * dft) {
    block_run run(block_params(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, 1), tgt, dft, nullptr, true);
    if (!run.spec || !llama_supports_embd_row(run.draft.get())) {
        return -1;
    }
    block_prompts prompts = { {} };
    block_outputs outputs;
    for (int32_t round = 0; round < ABSORB_BLOCK_ROUNDS; ++round) {
        const llama_pos from = (llama_pos) prompts[0].size();
        prompts[0].insert(prompts[0].end(), N_BLOCK, PROMPT_TOKEN);
        // the previous round's block rows make way for the absorbed rows
        if (!llama_memory_seq_rm(llama_get_memory(run.draft.get()), 0, from, -1) || !run.inject(prompts, 0, from)) {
            return -1;
        }
        outputs.clear();
        run.propose(prompts, outputs);
        if ((int32_t) outputs[0].tokens.size() != run.n_drafts) {
            return -1;
        }
    }
    return llama_perf_context(run.draft.get()).n_reused;
}

// the absorb and the block share their token count and outputs, but not their graph inputs
static bool check_absorb_block_slots() {
    block_models models(case_type::wide_selector);
    if (!models.target || !models.draft) {
        return false;
    }
    const int32_t n_reused = absorb_block_reuses(models.target.get(), models.draft.get());
    const int32_t expected = 2 * (ABSORB_BLOCK_ROUNDS - 1);
    if (n_reused < expected) {
        fprintf(stderr, "draft graphs reused %d times in %d absorb and block rounds, expected at least %d\n", n_reused,
                ABSORB_BLOCK_ROUNDS, expected);
        return false;
    }
    return true;
}

static bool check_width_capacity(bool explicit_width) {
    block_models models(case_type::wide_selector);
    if (!models.target || !models.draft) {
        return false;
    }
    auto params = block_params(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH, 1);
    params.n_ubatch = params.n_batch = N_WIDE_BLOCK;
    params.speculative.draft.n_ubatch = N_LIMITED_UBATCH;
    params.speculative.draft.mparams.path = PATH;
    if (explicit_width) {
        params.speculative.draft.n_max_explicit = true;
        params.speculative.draft.width_explicit = true;
        params.speculative.draft.n_max = N_WIDE_BLOCK - 1;
    }
    common_speculative_set_default_n_max(params.speculative);
    try {
        block_run run(params, models.target.get(), models.draft.get());
        const block_prompts prompts = { { PROMPT_TOKEN } };
        if (explicit_width || common_speculative_n_max(run.spec.get()) != N_LIMITED_UBATCH - 1 || !run.inject(prompts)) {
            return false;
        }
        block_outputs output;
        // A caller choosing the width sees every proposal, without the standalone walk's cumulative cut.
        std::vector<float> probabilities;
        run.propose(prompts, output, &probabilities);
        return output.front().tokens.size() == N_LIMITED_UBATCH - 1;
    } catch (const std::runtime_error & e) {
        fprintf(stderr, "%s DFlash2 width: %s\n", explicit_width ? "explicit" : "inferred", e.what());
        return explicit_width && std::strstr(e.what(), "do not fit one physical batch") != nullptr;
    }
}

static int check_loader() {
    const struct {
        case_type kind;
        const char * name;
        bool expected;
    } cases[] = {
        { case_type::legacy,                  "legacy DFlash",                true  },
        { case_type::dspark,                  "legacy DSpark",                true  },
        { case_type::valid_selector,          "complete DFlash2",             true  },
        { case_type::oversized_top_k,         "UINT32_MAX top-k",             false },
        { case_type::missing_rank,            "incomplete selector metadata", false },
        { case_type::missing_predecessor,     "missing selector codebook",    false },
        { case_type::missing_conv_projection, "missing conv projection",      false },
        { case_type::softcap_mode_after,      "softcap mode string",          true  },
        { case_type::softcap_mode_invalid,    "unknown softcap mode",         false },
        { case_type::softcap_mode_conflict,   "softcap mode against flag",    false },
        { case_type::padded_codebooks,        "padded selector codebooks",    true  },
        { case_type::short_codebooks,         "short selector codebooks",     false },
    };

    int failures = 0;
    for (const auto & test : cases) {
        if (!write_model(test.kind)) {
            fprintf(stderr, "FAIL: could not write %s\n", test.name);
            ++failures;
            continue;
        }
        llama_model_params params = llama_model_default_params();
        params.no_alloc = true;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        llama_model * model = llama_model_load_from_file(PATH, params);
        const bool loaded = model != nullptr;
        if (loaded != test.expected) {
            fprintf(stderr, "FAIL: %s: expected %s, got %s\n", test.name,
                    test.expected ? "load" : "reject", loaded ? "load" : "reject");
            ++failures;
        }
        llama_model_free(model);
    }
    if (!check_draft_vocab_graph()) {
        fprintf(stderr, "FAIL: DFlash2 draft vocabulary: candidate outside the ranges or logits not restricted to them\n");
        ++failures;
    }
    if (!check_quantized_head_draft_vocab()) {
        fprintf(stderr, "FAIL: DFlash2 draft vocabulary with a Q4_0 head: the logits are wrong, or the ranges were kept for a repacked head\n");
        ++failures;
    }
    if (!check_rejected_option(set_full_draft_vocab)) {
        fprintf(stderr, "FAIL: a rejected draft vocabulary did not stop the setup or left target extraction on\n");
        ++failures;
    }
    if (!check_rejected_option(set_head_shortlist)) {
        fprintf(stderr, "FAIL: a rejected head shortlist did not stop the setup or left target extraction on\n");
        ++failures;
    }
    if (!check_many_draft_vocab_ranges()) {
        fprintf(stderr, "FAIL: a draft vocabulary of one-token ranges did not decode\n");
        ++failures;
    }
    if (!check_reduced_head_draft_vocab()) {
        fprintf(stderr, "FAIL: a DFlash2 drafter with a reduced (d2t) head accepted a draft vocabulary\n");
        ++failures;
    }
    if (!check_own_head_rejects_shortlist()) {
        fprintf(stderr, "FAIL: a DFlash2 drafter with its own head accepted the head shortlist\n");
        ++failures;
    }
    if (!check_shared_head_shortlist()) {
        fprintf(stderr, "FAIL: DFlash2 shared-head shortlist activation, candidates or requested logits\n");
        ++failures;
    }
    if (!check_shortlist_bypassed()) {
        fprintf(stderr, "FAIL: a negative logit scale or a vocabulary below the shortlist size must keep the full head\n");
        ++failures;
    }
    if (!check_anchor_parity()) {
        fprintf(stderr, "FAIL: DFlash2 compact projections changed the graph shape, lattice bytes or walked drafts\n");
        ++failures;
    }
    if (!check_attn_window(case_type::sliding_window, (int32_t) N_SWA) ||
        !check_attn_window(case_type::full_attention_window, 0) ||
        !check_attn_window(case_type::valid_selector, 0)) {
        fprintf(stderr, "FAIL: the attention window must equal the sliding window only when every layer uses it\n");
        ++failures;
    }
    if (!check_not_dspine(case_type::valid_selector)) {
        fprintf(stderr, "FAIL: a DFlash2 selector draft is reported as DSpine\n");
        ++failures;
    }
    if (!check_softcap_after(case_type::softcap_mode_after, true) || !check_softcap_after(case_type::valid_selector, false)) {
        fprintf(stderr, "FAIL: the selector_softcap_mode string must set the softcap placement, its absence must keep the default\n");
        ++failures;
    }
    if (!check_padded_codebook_parity(case_type::padded_codebooks)) {
        fprintf(stderr, "FAIL: a DFlash2 drafter with padded selector codebooks did not decode the lattice of the unpadded ones\n");
        ++failures;
    }
    if (!check_auto_width()) {
        fprintf(stderr, "FAIL: only a greedy DFlash2 drafter with no width option may get auto_width and its block as n_max\n");
        ++failures;
    }
    if (!check_width_flags()) {
        fprintf(stderr, "FAIL: llama-server must give auto_width with no width flag, and none with any one width flag\n");
        ++failures;
    }
    if (!check_auto_width_walk_params()) {
        fprintf(stderr, "FAIL: with auto_width, only a caller that does not pick the width may cut at p_cum_min_dflash2\n");
        ++failures;
    }
    if (!check_fused_encoder()) {
        fprintf(stderr, "FAIL: DFlash2 projected features differ from the encoder reference or after injection width growth\n");
        ++failures;
    }
    if (!check_llama_fixed_embd_rows()) {
        fprintf(stderr, "FAIL: llama fixed embedding rows must accept the input width and respect the logical batch limit\n");
        ++failures;
    }
    if (!check_injection_parity()) {
        fprintf(stderr, "FAIL: DFlash2 staging allocation, copied/injected KV parity or layer-swap control\n");
        ++failures;
    }
    if (!check_cached_prefix_below_window()) {
        fprintf(stderr, "FAIL: a cached draft prefix below the window left a position gap before the attended rows\n");
        ++failures;
    }
    if (!check_shared_injection(1, false) || !check_shared_injection(N_FUSED_TARGET_LAYERS, false) ||
            !check_shared_injection(1, true) || !check_shared_injection(N_FUSED_TARGET_LAYERS, true)) {
        fprintf(stderr, "FAIL: shared DFlash2 injection graph rows, per-sequence KV or pinned positions differ\n");
        ++failures;
    }
    if (!check_shared_blocks(COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH)) {
        fprintf(stderr, "FAIL: shared DFlash drafts or logits differ from independent sequences before/after rollback\n");
        ++failures;
    }
    if (!check_shared_blocks(COMMON_SPECULATIVE_TYPE_DRAFT_DSPARK)) {
        fprintf(stderr, "FAIL: shared DSpark drafts or logits differ from independent sequences before/after rollback\n");
        ++failures;
    }
    return failures;
}

// A bad ubatch can abort inside the graph. Run a named regression in its own process to isolate it.
static int check_regressions(const char * name) {
    static const struct {
        const char * name;
        bool (*run)();
        const char * expectation;
    } tests[] = {
        { "inferred-width", [] { return check_width_capacity(false); },
          "eight trained rows fit five inferred drafts plus the anchor into six physical rows" },
        { "explicit-width", [] { return check_width_capacity(true); },
          "explicit seven drafts plus the anchor are rejected at six physical rows" },
        { "split-codebooks", [] { return check_padded_codebook_parity(case_type::split_codebooks); },
          "independently padded predecessor and successor split futures match the unpadded lattice" },
        { "shortlist-f32", [] { return run_on_shortlist_contexts(case_type::shortlist_draft, check_shortlist_decodes, GGML_TYPE_F32); },
          "F32 shortlist keeps planted candidates and exact requested logits" },
        { "shortlist-streamed", [] { return run_on_shortlist_contexts(case_type::shortlist_draft, check_shortlist_streamed, GGML_TYPE_Q8_0); },
          "head transfers stay within 256 rows and preserve planted tail candidates" },
        { "shortlist-resident", [] { return run_on_shortlist_contexts(case_type::shortlist_draft, check_shortlist_resident, GGML_TYPE_Q8_0); },
          "context memory accounts for the resident copy on the head buffer type" },
        { "shortlist-fit", [] { return run_on_shortlist_contexts(case_type::shortlist_draft, check_shortlist_fit, GGML_TYPE_Q8_0); },
          "no-allocation fit budgets the resident shortlist on the head device" },
        { "shortlist-allocation", [] { return run_on_shortlist_contexts(case_type::shortlist_draft, check_shortlist_alloc_failure, GGML_TYPE_Q8_0); },
          "refused shortlist allocation preserves speculation and exact-head candidates" },
        { "causal-selector", [] { return check_causal_block_boundary(case_type::causal_selector); },
          "both causal selector blocks match aligned proposals at a five-row physical boundary" },
        { "causal-conv", [] { return check_causal_block_boundary(case_type::causal_conv); },
          "both causal conv-only blocks match aligned proposals at a five-row physical boundary" },
        { "absorb-block-slots", check_absorb_block_slots,
          "a device-row absorb and a draft block of the same width reuse a graph slot each after the first round" },
    };
    int failures = 0;
    for (const auto & test : tests) {
        if (name && std::strcmp(name, test.name) != 0) {
            continue;
        }
        fprintf(stderr, "RUN %s\n", test.name);
        const bool ok = test.run();
        fprintf(stderr, "%s %s: %s\n", ok ? "PASS" : "FAIL", test.name, test.expectation);
        failures += !ok;
        if (name) {
            return failures;
        }
    }
    if (name) {
        fprintf(stderr, "Unknown regression: %s\n", name);
        return 1;
    }
    return failures;
}

int main(int argc, char ** argv) {
    if (argc > 2) {
        fprintf(stderr, "Usage: %s [regression-name]\n", argv[0]);
        return 1;
    }
    llama_backend_init();
    int failures = argc == 1 ? check_loader() : 0;
    failures += check_regressions(argc == 2 ? argv[1] : nullptr);
    for (const char * path : CODEBOOK_SPLITS) {
        std::remove(path);
    }
    std::remove(SHORTLIST_TARGET_PATH);
    std::remove(PATH);
    llama_backend_free();
    return failures == 0 ? 0 : 1;
}
