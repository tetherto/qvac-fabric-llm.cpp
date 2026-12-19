#include "arg.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "llama-cpp.h"
#include "llama-context.h"
#include "llama-model.h"
#include "llama-ext.h"
#include "spec-draft-rate.h"
#include "speculative.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef LLAMA_TEST_VK_QWEN4_ORDER
int test_vk_order_identity(ggml_cgraph * graph, const char * fixture, int width, bool require_deps, const char * module);
#endif

static constexpr const char * PATH = "test-dflash-loader.gguf";
// a whole Q4_0 block per head row, so the CPU backend can repack a quantized head
static constexpr int64_t N_EMBD = 32;
static constexpr int32_t N_BLOCK = 4;
// room for one-token draft vocabulary ranges whose graph nodes outgrow the DFlash2 base budget of 1024
static constexpr int64_t N_VOCAB = 512;
static constexpr int64_t N_FF = 32;
static constexpr size_t TENSOR_DATA_BYTES = 1024 * 1024;
static constexpr int32_t SELECTOR_TOP_K = 2;
// two [begin, end) ranges, so the head views are concatenated
static constexpr int32_t DRAFT_VOCAB_RANGES[] = { 2, 4, 10, 14 };
static constexpr int32_t N_DRAFT_VOCAB_RANGES = 2;
// a narrower vocabulary of as many ranges, which switches without a reserve
static constexpr int32_t NARROW_DRAFT_VOCAB_RANGES[] = { 2, 4, 10, 12 };
// one range with fewer ids than the selector top-k
static constexpr int32_t UNDERSIZED_DRAFT_VOCAB_RANGE[] = { 2, 2 + SELECTOR_TOP_K - 1 };
static constexpr float REL_TOLERANCE = 1e-3f;
static constexpr float RMS_NORM_EPS = 1e-5f;
// the fused-encoder check extracts two target layers, so its features are wider than the decoder input
static constexpr int32_t N_FUSED_TARGET_LAYERS = 2;
// rows of a reduced (d2t) draft head
static constexpr int64_t N_REDUCED_HEAD = 8;
static constexpr uint32_t N_SWA = 8;

struct tensor_info {
    const char * name;
    int64_t ne[3];
};

static const tensor_info BASE_TENSORS[] = {
    { "fc.weight",                   { N_EMBD, N_EMBD, 0 } },
    { "enc.output_norm.weight",      { N_EMBD, 0,      0 } },
    { "output_norm.weight",          { N_EMBD, 0,      0 } },
    { "blk.0.attn_norm.weight",      { N_EMBD, 0,      0 } },
    { "blk.0.attn_q.weight",         { N_EMBD, N_EMBD, 0 } },
    { "blk.0.attn_k.weight",         { N_EMBD, N_EMBD, 0 } },
    { "blk.0.attn_v.weight",         { N_EMBD, N_EMBD, 0 } },
    { "blk.0.attn_output.weight",    { N_EMBD, N_EMBD, 0 } },
    { "blk.0.attn_q_norm.weight",    { N_EMBD / 2, 0,  0 } },
    { "blk.0.attn_k_norm.weight",    { N_EMBD / 2, 0,  0 } },
    { "blk.0.ffn_norm.weight",       { N_EMBD, 0,      0 } },
    { "blk.0.ffn_gate.weight",       { N_EMBD, N_FF,   0 } },
    { "blk.0.ffn_down.weight",       { N_FF,   N_EMBD, 0 } },
    { "blk.0.ffn_up.weight",         { N_EMBD, N_FF,   0 } },
};

static const tensor_info SELECTOR_TENSORS[] = {
    { "selector_predecessor.weight", { 4, N_VOCAB, 0 } },
    { "selector_successor.weight",   { 4, N_VOCAB, 0 } },
    { "selector_hidden.weight",      { N_EMBD, 4, 0 } },
    { "blk.0.attn_conv_base",        { N_EMBD, 2, 2 } },
    // 2 * kernel * (N_EMBD / group) projected values, N_EMBD for kernel 2 and group 4
    { "blk.0.attn_conv_proj.weight", { N_EMBD, N_EMBD, 0 } },
    { "blk.0.ffn_conv_base",         { N_EMBD, 2, 2 } },
    { "blk.0.ffn_conv_proj.weight",  { N_EMBD, N_EMBD, 0 } },
};

static const tensor_info DSPARK_TENSORS[] = {
    { "markov_w1.weight",           { 2, N_VOCAB, 0 } },
    { "markov_w2.weight",           { 2, N_VOCAB, 0 } },
    { "conf_proj.weight",           { N_EMBD + 2, 1, 0 } },
};

enum class case_type {
    legacy,
    dspark,
    valid_selector,
    batched_injection,
    causal_width,
    noncausal_width,
    oversized_top_k,
    missing_rank,
    missing_predecessor,
    missing_conv_projection,
    reduced_head,
    quantized_head,
    sliding_window,
    full_attention_window,
    full_attention_injection,
};

static bool is_injection_case(case_type kind) {
    return kind == case_type::batched_injection || kind == case_type::full_attention_injection;
}

static bool is_width_case(case_type kind) {
    return kind == case_type::causal_width || kind == case_type::noncausal_width;
}

// The mask embeds as ones. Only 20 and 21 have positive unary logits; their selector
// correction makes an even predecessor prefer 21 and an odd one prefer 20.
static void fill_width_selector(const char * name, float * data) {
    if (std::strcmp(name, "output.weight") == 0) {
        data[20 * N_EMBD] = data[21 * N_EMBD] = 1.0f;
    } else if (std::strcmp(name, "selector_hidden.weight") == 0) {
        data[0] = 1.0f;
    } else if (std::strcmp(name, "selector_predecessor.weight") == 0) {
        data[4 * 7] = -1.0f;
        data[4 * 10] = data[4 * 20] = 1.0f;
        data[4 * 21] = -0.5f; // a sampled path through 21 can stop early at p_min
    } else if (std::strcmp(name, "selector_successor.weight") == 0) {
        data[4 * 20] = -1.0f;
        data[4 * 21] = 1.0f;
    }
}

static bool in_ranges(int64_t id, const int32_t * ranges, int32_t n_ranges) {
    for (int32_t r = 0; r < n_ranges; ++r) {
        if (id >= ranges[2*r] && id < ranges[2*r + 1]) {
            return true;
        }
    }
    return false;
}

static bool in_draft_vocab(int64_t id) {
    return in_ranges(id, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES);
}

// head rows with distinct logits that favor the ids outside the draft vocabulary; Q4_0 stores the constant rows exactly
static void fill_output_head(ggml_tensor * head) {
    std::vector<float> rows(N_VOCAB * N_EMBD);
    for (int64_t r = 0; r < N_VOCAB; ++r) {
        std::fill_n(rows.data() + r*N_EMBD, N_EMBD, (in_draft_vocab(r) ? -1.0f : 1.0f) * float(r + 1));
    }
    ggml_quantize_chunk(head->type, rows.data(), head->data, 0, N_VOCAB, N_EMBD, nullptr);
}

static ggml_type tensor_type(case_type kind, const char * name) {
    return kind == case_type::quantized_head && std::strcmp(name, "output.weight") == 0 ? GGML_TYPE_Q4_0 : GGML_TYPE_F32;
}

// the encoder fc takes n_target_layers concatenated features and the head has n_head rows
static void set_io_widths(std::vector<tensor_info> & tensors, int32_t n_target_layers, int64_t n_head) {
    for (auto & ti : tensors) {
        if (std::strcmp(ti.name, "fc.weight") == 0) {
            ti.ne[0] = N_EMBD * n_target_layers;
        } else if (std::strcmp(ti.name, "output.weight") == 0) {
            ti.ne[1] = n_head;
        }
    }
}

// fc passes the first target layer's features through unchanged
static void fill_identity_fc(float * data, int64_t n_in) {
    for (int64_t o = 0; o < N_EMBD; ++o) {
        data[o*n_in + o] = 1.0f;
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

static void add_injection_test_vocab(gguf_context * gguf) {
    std::vector<std::string> names;
    names.reserve(N_VOCAB);
    for (int64_t i = 0; i < N_VOCAB; ++i) {
        names.push_back("token_" + std::to_string(i));
    }
    std::vector<const char *> tokens;
    tokens.reserve(N_VOCAB);
    for (const auto & name : names) {
        tokens.push_back(name.c_str());
    }
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(gguf, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_val_u32(gguf, "tokenizer.ggml.mask_token_id", 0);
}

static bool write_model(case_type kind, bool tensor_backed = false, int32_t n_target_layers = 1,
        const char * target_hidden_reduction = nullptr) {
    std::vector<tensor_info> tensors(std::begin(BASE_TENSORS), std::end(BASE_TENSORS));
    if (kind == case_type::dspark) {
        tensors.insert(tensors.end(), std::begin(DSPARK_TENSORS), std::end(DSPARK_TENSORS));
    }
    if (tensor_backed) {
        tensors.push_back({ "token_embd.weight", { N_EMBD, N_VOCAB, 0 } });
        tensors.push_back({ "output.weight", { N_EMBD, N_VOCAB, 0 } });
    }
    set_io_widths(tensors, n_target_layers, kind == case_type::reduced_head ? N_REDUCED_HEAD : N_VOCAB);
    if (kind != case_type::legacy && kind != case_type::dspark) {
        for (size_t i = 0; i < std::size(SELECTOR_TENSORS); ++i) {
            if ((kind == case_type::missing_predecessor && i == 0) ||
                (kind == case_type::missing_conv_projection && i == 4)) {
                continue;
            }
            tensors.push_back(SELECTOR_TENSORS[i]);
        }
    }

    // one more tensor for d2t
    const size_t mem_size = ggml_tensor_overhead() * (tensors.size() + 1) + (tensor_backed ? TENSOR_DATA_BYTES : 0);
    std::vector<uint8_t> mem(mem_size);
    ggml_init_params ip = { mem_size, mem.data(), !tensor_backed };
    ggml_context * ctx = ggml_init(ip);
    gguf_context * gguf = gguf_init_empty();

    gguf_set_val_str(gguf, "general.architecture", "dflash");
    gguf_set_val_u32(gguf, "dflash.block_count", 1);
    gguf_set_val_u32(gguf, "dflash.context_length", 16);
    gguf_set_val_u32(gguf, "dflash.embedding_length", N_EMBD);
    gguf_set_val_u32(gguf, "dflash.feed_forward_length", N_FF);
    gguf_set_val_u32(gguf, "dflash.attention.head_count", 2);
    gguf_set_val_f32(gguf, "dflash.attention.layer_norm_rms_epsilon", RMS_NORM_EPS);
    gguf_set_val_u32(gguf, "dflash.vocab_size", N_VOCAB);
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");
    const bool with_prompt = is_injection_case(kind) || is_width_case(kind);
    if (with_prompt) {
        add_injection_test_vocab(gguf);
    }
    std::vector<int32_t> target_layers(n_target_layers);
    std::iota(target_layers.begin(), target_layers.end(), with_prompt ? 0 : 1);
    gguf_set_arr_data(gguf, "dflash.target_layers", GGUF_TYPE_INT32, target_layers.data(), n_target_layers);
    gguf_set_val_u32(gguf, "dflash.block_size", N_BLOCK);
    if (target_hidden_reduction != nullptr) {
        gguf_set_val_str(gguf, "dflash.target_hidden_reduction", target_hidden_reduction);
    }
    if (kind == case_type::sliding_window || kind == case_type::full_attention_window || kind == case_type::batched_injection) {
        const bool is_swa = kind != case_type::full_attention_window;
        gguf_set_val_u32(gguf, "dflash.attention.sliding_window", N_SWA);
        gguf_set_arr_data(gguf, "dflash.attention.sliding_window_pattern", GGUF_TYPE_BOOL, &is_swa, 1);
    }
    if (is_width_case(kind)) {
        gguf_set_val_bool(gguf, "dflash.attention.causal", kind == case_type::causal_width);
    }
    if (kind != case_type::legacy && kind != case_type::dspark) {
        gguf_set_val_u32(gguf, "dflash.conv_kernel_size", 2);
        gguf_set_val_u32(gguf, "dflash.conv_group_size", 4);
        if (kind != case_type::missing_rank) {
            gguf_set_val_u32(gguf, "dflash.selector_rank", 4);
        }
        gguf_set_val_u32(gguf, "dflash.selector_top_k", kind == case_type::oversized_top_k ? UINT32_MAX : SELECTOR_TOP_K);
    }

    for (const auto & ti : tensors) {
        const ggml_type type = tensor_type(kind, ti.name);
        ggml_tensor * t = ti.ne[2] > 0 ? ggml_new_tensor_3d(ctx, type, ti.ne[0], ti.ne[1], ti.ne[2]) :
                ti.ne[1] > 0 ? ggml_new_tensor_2d(ctx, type, ti.ne[0], ti.ne[1]) :
                ggml_new_tensor_1d(ctx, type, ti.ne[0]);
        ggml_set_name(t, ti.name);
        if (tensor_backed) {
            auto * data = static_cast<float *>(t->data);
            std::memset(t->data, 0, ggml_nbytes(t));
            // A nonzero mask embedding drives the decoder output and head logits.
            if (std::strcmp(ti.name, "token_embd.weight") == 0) {
                for (int64_t i = 0; i < N_EMBD; ++i) {
                    data[i] = is_width_case(kind) ? 1.0f : float(i + 1);
                }
            } else if (std::strcmp(ti.name, "output_norm.weight") == 0 || std::strcmp(ti.name, "enc.output_norm.weight") == 0) {
                std::fill_n(data, N_EMBD, 1.0f);
            } else if (std::strcmp(ti.name, "fc.weight") == 0) {
                fill_identity_fc(data, ti.ne[0]);
            } else if (is_width_case(kind)) {
                fill_width_selector(ti.name, data);
            } else if (std::strcmp(ti.name, "output.weight") == 0 && ti.ne[1] == N_VOCAB) {
                fill_output_head(t);
            } else if (is_injection_case(kind)) {
                if (std::strcmp(ti.name, "blk.0.attn_k.weight") == 0 || std::strcmp(ti.name, "blk.0.attn_v.weight") == 0 ||
                        std::strcmp(ti.name, "blk.0.attn_output.weight") == 0) {
                    fill_identity_fc(data, N_EMBD);
                } else if (std::strcmp(ti.name, "blk.0.attn_k_norm.weight") == 0) {
                    std::fill_n(data, N_EMBD / 2, 1.0f);
                } else if (std::strcmp(ti.name, "blk.0.attn_conv_base") == 0) {
                    // Let the value-cache contribution reach the lattice through output tap 0.
                    std::fill_n(data + N_EMBD * ti.ne[1], N_EMBD, 1.0f);
                }
            }
        }
        gguf_add_tensor(gguf, t);
    }
    if (kind == case_type::reduced_head) {
        add_d2t(ctx, gguf, tensor_backed);
    }
    const bool ok = gguf_write_to_file(gguf, PATH, !tensor_backed);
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

// one block of token 0 at positions 0..N_BLOCK-1 on an empty cache, with logits for every token when asked
static bool decode_block(llama_context * ctx, bool logits) {
    llama_memory_clear(llama_get_memory(ctx), true);
    llama_batch batch = llama_batch_init(N_BLOCK, 0, 1);
    batch.n_tokens = N_BLOCK;
    for (int32_t i = 0; i < N_BLOCK; ++i) {
        batch.token[i] = 0;
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = logits;
    }
    const bool decoded = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return decoded;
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
static bool candidates_in_draft_vocab(llama_context * ctx, const int32_t * ranges = DRAFT_VOCAB_RANGES,
        int32_t n_ranges = N_DRAFT_VOCAB_RANGES) {
    const float * lattice = llama_get_embeddings_nextn(ctx);
    if (!lattice) {
        return false;
    }
    for (int32_t i = 1; i < N_BLOCK; ++i) {
        for (int32_t k = 0; k < SELECTOR_TOP_K; ++k) {
            if (!in_ranges((int64_t) lattice[i*N_EMBD + k], ranges, n_ranges)) {
                return false;
            }
        }
    }
    return true;
}

// the restricted row keeps the full width: -inf outside the draft vocabulary, the full-head logit inside
static bool logits_match_draft_vocab(const std::vector<float> & restricted, const std::vector<float> & full,
        const int32_t * ranges = DRAFT_VOCAB_RANGES, int32_t n_ranges = N_DRAFT_VOCAB_RANGES) {
    for (int64_t id = 0; id < N_VOCAB; ++id) {
        const bool ok = in_ranges(id, ranges, n_ranges)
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

// A contiguous prefix needs no mapping when only the selector lattice is requested.
// Compare it with the identical vocabulary supplied as two adjacent ranges.
static bool check_prefix_vocab(llama_context * ctx, const std::vector<float> & full) {
    constexpr int32_t prefix[] = { 0, 32 };
    constexpr int32_t split[]  = { 0, 16, 16, 32 };
    if (!llama_set_draft_vocab(ctx, prefix, 1) || !decode_block(ctx, false)) {
        return false;
    }
    const float * lattice = llama_get_embeddings_nextn(ctx);
    if (!lattice) {
        return false;
    }
    const std::vector<float> expected(lattice, lattice + N_BLOCK * N_EMBD);
    std::vector<float> logits;
    if (!decode_block(ctx, true) || !read_last_logits(ctx, logits)) {
        return false;
    }
    for (int32_t i = 0; i < N_VOCAB; ++i) {
        if (i < prefix[1] ? std::fabs(logits[i] - full[i]) > REL_TOLERANCE * std::max(1.0f, std::fabs(full[i]))
                          : logits[i] != -INFINITY) {
            return false;
        }
    }
    if (!llama_set_draft_vocab(ctx, split, 2) || !decode_block(ctx, false)) {
        return false;
    }
    lattice = llama_get_embeddings_nextn(ctx);
    return lattice && std::equal(expected.begin(), expected.end(), lattice);
}

static bool run_draft_vocab_decodes(llama_context * ctx) {
    std::vector<float> full;
    std::vector<float> restricted;
    return decode_block(ctx, true) && read_last_logits(ctx, full) && rejects_undersized_draft_vocab(ctx) &&
        check_prefix_vocab(ctx, full) &&
        llama_set_draft_vocab(ctx, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) &&
        decode_block(ctx, false) && candidates_in_draft_vocab(ctx) &&
        decode_block(ctx, true) && read_last_logits(ctx, restricted) && logits_match_draft_vocab(restricted, full);
}

// a decode of the shape and vocabulary of the last one reuses its graph (llm_graph_input_draft_vocab::can_reuse)
static bool reuses_graph(llama_context * ctx) {
    const int32_t n_reused = llama_perf_context(ctx).n_reused;
    return decode_block(ctx, true) && llama_perf_context(ctx).n_reused == n_reused + 1;
}

// the drafter's vocabulary tiers: a narrower vocabulary of as many ranges, then the wider one again, each switch
// without a reserve of the compute buffers, and each graph restricted to its own vocabulary
static bool run_draft_vocab_tiers(llama_context * ctx) {
    std::vector<float> full;
    std::vector<float> narrow;
    std::vector<float> wide;
    return decode_block(ctx, true) && read_last_logits(ctx, full) &&
        llama_set_draft_vocab(ctx, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) && decode_block(ctx, false) &&
        !ctx->sched_reserve_pending() &&
        llama_set_draft_vocab(ctx, NARROW_DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) && !ctx->sched_reserve_pending() &&
        decode_block(ctx, false) && candidates_in_draft_vocab(ctx, NARROW_DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) &&
        decode_block(ctx, true) && read_last_logits(ctx, narrow) &&
        logits_match_draft_vocab(narrow, full, NARROW_DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) &&
        llama_set_draft_vocab(ctx, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) && !ctx->sched_reserve_pending() &&
        decode_block(ctx, false) && candidates_in_draft_vocab(ctx) &&
        decode_block(ctx, true) && read_last_logits(ctx, wide) && logits_match_draft_vocab(wide, full) &&
        reuses_graph(ctx);
}

// the tiers on the graphs of the graph cache, whose entries plan their first graph: entries first built under the
// narrower vocabulary plan the reserved one, so the wider graphs of the same nodes that follow fit their plans
static bool run_draft_vocab_tiers_narrow_first(llama_context * ctx) {
    std::vector<float> full;
    std::vector<float> wide;
    const int32_t n_same = llama_perf_context(ctx).n_reallocs_same;
    const bool ok = decode_block(ctx, true) && read_last_logits(ctx, full) &&
        llama_set_draft_vocab(ctx, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) &&
        llama_set_draft_vocab(ctx, NARROW_DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) &&
        decode_block(ctx, false) && decode_block(ctx, true) &&
        candidates_in_draft_vocab(ctx, NARROW_DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) &&
        llama_set_draft_vocab(ctx, DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES) && !ctx->sched_reserve_pending() &&
        decode_block(ctx, false) && decode_block(ctx, true) && read_last_logits(ctx, wide) &&
        logits_match_draft_vocab(wide, full);
    const int32_t n_same_new = llama_perf_context(ctx).n_reallocs_same - n_same;
    if (n_same_new != 0) {
        fprintf(stderr, "%s: %d same-size graph reallocations\n", __func__, n_same_new);
    }
    return ok && n_same_new == 0;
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

// runs run on a draft context of the tensor-backed DFlash2 model of kind
template<class Run>
static bool run_on_dflash2_context(case_type kind, Run run) {
    if (!write_model(kind, true)) {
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
    llama_context * ctx = llama_init_from_model(model, cparams);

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

static bool graph_has_shortlist_hint(const ggml_cgraph * graph) {
    for (int i = 0; i < ggml_graph_n_nodes(const_cast<ggml_cgraph *>(graph)); ++i) {
        const ggml_tensor * node = ggml_graph_node(const_cast<ggml_cgraph *>(graph), i);
        if (node->op == GGML_OP_MUL_MAT && reinterpret_cast<const int32_t *>(node->op_params)[1] == GGML_HINT_DRAFT_SHORTLIST) {
            return true;
        }
    }
    return false;
}

static bool reserves_without_shortlist(llama_context * ctx) {
    const auto mctx = llama_get_memory(ctx)->init_full();
    auto * graph = ctx->graph_reserve(N_BLOCK, 1, N_BLOCK, mctx.get(), true);
    return graph && ggml_graph_get_tensor(graph, "dflash2_lattice") && !graph_has_shortlist_hint(graph);
}

static void set_env_var(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// a drafter that does not fit the shortlist kernel keeps the full head even when the switch is set
static bool check_shortlist_falls_back() {
    set_env_var("LLAMA_DFLASH2_SHORTLIST", "32");
    const bool ok = run_on_dflash2_context(case_type::valid_selector, reserves_without_shortlist);
    set_env_var("LLAMA_DFLASH2_SHORTLIST", nullptr);
    return ok;
}

// a DFlash2 drafter with a draft vocabulary proposes only ids in the ranges and still returns full-width logits
static bool check_draft_vocab_graph() {
    return run_on_dflash2_context(case_type::valid_selector, run_draft_vocab_decodes);
}

static bool check_draft_vocab_tiers() {
    return run_on_dflash2_context(case_type::valid_selector, run_draft_vocab_tiers);
}

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

// with the graph cache on (the Metal default), whose entries the contexts read at creation
static bool check_draft_vocab_tiers_graph_cache() {
    const char * prev = getenv("LLAMA_GRAPH_CACHE_TOKENS");
    const std::string prev_value = prev ? prev : "";
    set_env("LLAMA_GRAPH_CACHE_TOKENS", "64");
    const bool ok = run_on_dflash2_context(case_type::valid_selector, run_draft_vocab_tiers_narrow_first) &&
                    run_on_dflash2_context(case_type::valid_selector, run_draft_vocab_tiers);
    set_env("LLAMA_GRAPH_CACHE_TOKENS", prev ? prev_value.c_str() : nullptr);
    return ok;
}

// every range adds graph nodes, so a vocabulary of one-token ranges needs a larger graph
static bool check_many_draft_vocab_ranges() {
    return run_on_dflash2_context(case_type::valid_selector, run_many_ranges_decode);
}

// the ranges are target token ids, which do not index the rows of a reduced (d2t) head
static bool check_reduced_head_draft_vocab() {
    return run_on_dflash2_context(case_type::reduced_head, rejects_draft_vocab);
}

// target features whose rows differ in scale, so the rms norm changes every row
static std::vector<float> make_target_features(int64_t n_embd_enc) {
    std::vector<float> features(N_BLOCK * n_embd_enc);
    for (size_t i = 0; i < features.size(); ++i) {
        features[i] = float(i % n_embd_enc + 1) * float(i / n_embd_enc + 1);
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

static bool values_close(float value, float expected) {
    return std::isfinite(expected) && std::fabs(value - expected) <= REL_TOLERANCE * std::max(1.0f, std::fabs(expected));
}

static bool values_match(const std::vector<float> & values, const std::vector<float> & expected) {
    if (values.size() != expected.size()) {
        return false;
    }
    for (size_t i = 0; i < values.size(); ++i) {
        if (!values_close(values[i], expected[i])) {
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

static bool decode_target_features(llama_context * ctx, const std::vector<float> & features, int64_t n_embd_enc) {
    llama_batch batch = llama_batch_init(N_BLOCK, (int32_t) n_embd_enc, 1);
    batch.n_tokens = N_BLOCK;
    std::copy(features.begin(), features.end(), batch.embd);
    for (int32_t i = 0; i < N_BLOCK; ++i) {
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = false;
    }
    const bool decoded = llama_decode(ctx, batch) == 0;
    llama_batch_free(batch);
    return decoded;
}

// an injection batch carries the target features at the encoder input width, and the decode graph encodes them
static bool check_fused_encoder() {
    if (!write_model(case_type::valid_selector, true, N_FUSED_TARGET_LAYERS)) {
        return false;
    }
    llama_model_params mparams = llama_model_default_params();
    mparams.n_gpu_layers = 0;
    llama_model * model = llama_model_load_from_file(PATH, mparams);
    if (!model) {
        return false;
    }
    observed_tensor observed = { "inp_g_embeddings", {} };
    llama_context_params cparams = llama_context_default_params();
    cparams.n_ctx = N_EMBD;
    cparams.n_batch = N_BLOCK;
    cparams.n_ubatch = N_BLOCK;
    cparams.cb_eval = observe_tensor;
    cparams.cb_eval_user_data = &observed;
    llama_context * ctx = llama_init_from_model(model, cparams);

    const int64_t n_embd_enc = N_EMBD * N_FUSED_TARGET_LAYERS;
    const std::vector<float> features = make_target_features(n_embd_enc);
    const bool ok = ctx && decode_target_features(ctx, features, n_embd_enc) &&
        values_match(observed.values, expected_encoder_output(features, n_embd_enc));
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

// The first layer captures a different one-hot input vector for each test token.
static void fill_injection_target(ggml_tensor * t, void *) {
    std::vector<float> data(ggml_nelements(t), 0.0f);
    if (std::strcmp(t->name, "token_embd.weight") == 0) {
        for (int64_t id = 0; id < N_VOCAB; ++id) {
            data[id * N_EMBD + id % N_EMBD] = 1.0f;
        }
    }
    ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
}

static llama_model_ptr make_injection_target(llama_model_params mparams) {
    gguf_context * gguf = gguf_init_empty();
    gguf_set_val_str(gguf, "general.architecture", "llama");
    gguf_set_val_str(gguf, "tokenizer.ggml.model", "no_vocab");
    gguf_set_val_u32(gguf, "llama.vocab_size", N_VOCAB);
    gguf_set_val_u32(gguf, "llama.block_count", 1);
    gguf_set_val_u32(gguf, "llama.context_length", N_EMBD);
    gguf_set_val_u32(gguf, "llama.embedding_length", N_EMBD);
    gguf_set_val_u32(gguf, "llama.feed_forward_length", N_FF);
    gguf_set_val_u32(gguf, "llama.attention.head_count", 2);
    gguf_set_val_f32(gguf, "llama.attention.layer_norm_rms_epsilon", RMS_NORM_EPS);
    llama_model_ptr model(llama_model_init_from_user(gguf, fill_injection_target, nullptr, mparams));
    gguf_free(gguf);
    return model;
}

static bool count_injection_rows(ggml_tensor * tensor, bool ask, void * user_data) {
    if (std::strcmp(tensor->name, "inp_g_embeddings") != 0) {
        return false;
    }
    if (!ask) {
        static_cast<std::vector<int64_t> *>(user_data)->push_back(tensor->ne[1]);
        std::vector<float> data(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
        GGML_ASSERT(std::all_of(data.begin(), data.end(), [](float value) { return std::isfinite(value); }));
    }
    return true;
}

static constexpr size_t N_INJECT_SEQS = 2;

struct injection_case {
    bool unified;
    bool device_rows;
    std::array<llama_pos, N_INJECT_SEQS> lengths;
    llama_pos skip_first;
    std::vector<int64_t> graph_rows;
};

struct injection_result {
    std::vector<int64_t> graph_rows;
    std::array<std::vector<uint8_t>, N_INJECT_SEQS> kv;
    std::array<llama_tokens, N_INJECT_SEQS> proposals;
    std::vector<float> lattice;
};

static void inject_prompt(llama_context * target, common_speculative * spec, const injection_case & test, bool serial) {
    common_batch batch(target);
    auto process = [&] {
        GGML_ASSERT(llama_process(target, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
        GGML_ASSERT(common_speculative_process(spec, batch));
        batch.clear();
    };
    for (llama_seq_id seq = 0; seq < (llama_seq_id) N_INJECT_SEQS; ++seq) {
        for (llama_pos pos = 0; pos < test.lengths[seq]; ++pos) {
            batch.add(seq * N_BLOCK + seq + pos + 1, pos, seq, false);
        }
        if (serial) {
            process();
        }
    }
    if (!serial) {
        process();
    }

    // Repeated temporal positions represent pinned image rows; neither should enter the cache.
    const std::array<float, N_EMBD> image{};
    const llama_pos p = test.lengths.back();
    const llama_pos pos[4] = { p, p, p, 0 };
    batch.add_embd({ image.data(), 1, N_EMBD }, pos, N_INJECT_SEQS - 1, false);
    batch.add_embd({ image.data(), 1, N_EMBD }, pos, N_INJECT_SEQS - 1, false);
    GGML_ASSERT(common_speculative_process(spec, batch));
}

static injection_result run_injection(llama_model * target_model, llama_model * draft_model, const injection_case & test, bool serial) {
    injection_result result;
    auto cp = llama_context_default_params();
    cp.n_ctx = 2 * N_EMBD;
    cp.n_batch = cp.n_ubatch = 2 * N_BLOCK;
    cp.n_seq_max = N_INJECT_SEQS;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.kv_unified = test.unified;
    llama_context_ptr target(llama_init_from_model(target_model, cp));
    GGML_ASSERT(target);
    cp.n_ubatch = N_BLOCK;
    cp.ctx_other = test.device_rows ? target.get() : nullptr;
    cp.cb_eval = count_injection_rows;
    cp.cb_eval_user_data = &result.graph_rows;
    llama_context_ptr draft(llama_init_from_model(draft_model, cp));
    GGML_ASSERT(draft);

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    params.draft.ctx_tgt = target.get();
    params.draft.ctx_dft = draft.get();
    params.draft.n_max = params.draft.n_min = 1;
    params.draft.p_min = 0.0f;
    common_speculative_ptr spec(common_speculative_init(params, N_INJECT_SEQS));
    GGML_ASSERT(spec && llama_supports_embd_row(draft.get()) == test.device_rows);
    if (test.skip_first > 0) {
        common_speculative_set_prompt_end(spec.get(), 0, N_SWA + test.skip_first - 1);
    }
    inject_prompt(target.get(), spec.get(), test, serial);

    auto * mem = llama_get_memory(draft.get());
    for (llama_seq_id seq = 0; seq < (llama_seq_id) N_INJECT_SEQS; ++seq) {
        GGML_ASSERT(llama_memory_seq_pos_min(mem, seq) == (seq == 0 ? test.skip_first : 0));
        GGML_ASSERT(llama_memory_seq_pos_max(mem, seq) == test.lengths[seq] - 1);
        auto & kv = result.kv[seq];
        kv.resize(llama_state_seq_get_size(draft.get(), seq));
        GGML_ASSERT(!kv.empty() && llama_state_seq_get_data(draft.get(), kv.data(), kv.size(), seq) == kv.size());
        auto & dp = common_speculative_get_draft_params(spec.get(), seq);
        dp.drafting = true;
        dp.pos0 = test.lengths[seq];
        dp.id_last = seq + 1;
        dp.result = &result.proposals[seq];
    }
    common_speculative_draft(spec.get());
    const float * lattice = llama_get_embeddings_nextn(draft.get());
    GGML_ASSERT(lattice);
    const size_t block_rows = params.draft.n_max + 1;
    result.lattice.assign(lattice, lattice + N_INJECT_SEQS * block_rows * N_EMBD);
    return result;
}

static bool check_batched_injection() {
    if (!write_model(case_type::batched_injection, true)) {
        return false;
    }
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    auto target = make_injection_target(mp);
    llama_model_ptr draft(llama_model_load_from_file(PATH, mp));
    if (!target || !draft) {
        return false;
    }

    const injection_case cases[] = {
        { true,  false, { 2, 1 }, 0, { 3 } },
        { true,  true,  { 3, 5 }, 0, { 4, 4 } },
        { false, false, { 3, 2 }, 1, { 2, 2 } },
        { false, true,  { 2, 1 }, 0, { 2, 1 } },
    };
    bool ok = true;
    for (const auto & test : cases) {
        const auto serial = run_injection(target.get(), draft.get(), test, true);
        const auto batched = run_injection(target.get(), draft.get(), test, false);
        const bool graphs_match = batched.graph_rows == test.graph_rows;
        const bool kv_matches = batched.kv == serial.kv;
        const bool proposals_match = batched.proposals == serial.proposals &&
                std::all_of(batched.proposals.begin(), batched.proposals.end(), [](const llama_tokens & ids) { return ids.size() == 1; });
        const bool lattice_matches = values_match(batched.lattice, serial.lattice);
        printf("DFlash2 injection unified=%d device_rows=%d: graphs=%zu -> %zu (%s), KV %s, proposals %s, lattice %s\n",
                test.unified, test.device_rows, serial.graph_rows.size(), batched.graph_rows.size(),
                graphs_match ? "OK" : "FAIL", kv_matches ? "OK" : "FAIL", proposals_match ? "OK" : "FAIL",
                lattice_matches ? "OK" : "FAIL");
        if (!proposals_match) {
            fprintf(stderr, "proposal counts: serial %zu/%zu, batched %zu/%zu\n",
                    serial.proposals[0].size(), serial.proposals[1].size(), batched.proposals[0].size(), batched.proposals[1].size());
        }
        if (!lattice_matches) {
            for (size_t i = 0; i < batched.lattice.size(); ++i) {
                if (!values_close(batched.lattice[i], serial.lattice[i])) {
                    fprintf(stderr, "lattice row %zu, column %zu: serial %g, batched %g\n",
                            i / (size_t) N_EMBD, i % (size_t) N_EMBD, serial.lattice[i], batched.lattice[i]);
                    break;
                }
            }
        }
        ok = ok && graphs_match && kv_matches && proposals_match && lattice_matches;
    }
    return ok;
}

struct width_step {
    int32_t model_cap;
    int32_t slot_cap[2];
    int32_t model_length[2]; // expected after truncation if the walk reaches the cap
    int32_t copy_length;
};

// Includes a change of block boundaries at unchanged total rows, a model cap
// independent of the two slot caps, and a copy hit with the model skipped.
static constexpr width_step WIDTH_STEPS[] = {
    { -1, { -1, -1 }, { 3, 3 }, 4 },
    { -1, {  1,  2 }, { 1, 2 }, 1 },
    { -1, {  2,  1 }, { 2, 1 }, 2 },
    {  2, {  4, -1 }, { 2, 2 }, 4 },
    {  1, {  2,  4 }, { 1, 1 }, 2 },
    { -1, {  3,  3 }, { 3, 3 }, 3 },
    {  0, {  4,  2 }, { 0, 0 }, 4 },
};

struct width_proposal {
    llama_tokens ids;
    std::vector<std::vector<llama_token_data>> q;
};

// noise rows of the shared block: the longest slot cap, whatever the model cap
static int32_t block_noise_rows(const width_step & step) {
    int32_t rows = 0;
    for (const int32_t cap : step.slot_cap) {
        rows = std::max(rows, cap < 0 ? N_BLOCK - 1 : std::min(cap, N_BLOCK - 1));
    }
    return rows;
}

using width_trace = std::array<std::array<width_proposal, 2>, std::size(WIDTH_STEPS)>;

static width_trace run_width_steps(llama_model * target_model, llama_model * draft_model, common_params_speculative params,
        bool causal, bool unified) {
    const bool mixed = params.types.front() == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE;
    const llama_tokens prompt{ 6, 8, 7, 15, 16, 17, 18, 19, 22, 8 };
    const llama_pos anchor = (llama_pos) prompt.size();
    const llama_token anchors[] = { 7, 10 }; // [8,7] copies 15..18, [8,10] misses
    auto cp = llama_context_default_params();
    cp.n_ctx = 2 * N_EMBD;
    cp.n_seq_max = 2;
    cp.n_batch = cp.n_ubatch = 2 * anchor;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.kv_unified = unified;
    llama_context_ptr target(llama_init_from_model(target_model, cp));
    GGML_ASSERT(target);
    // The equal splitter can bisect full blocks, so keep every block intact in one ubatch.
    cp.n_ubatch = 2 * N_BLOCK;
    cp.ctx_other = target.get();
    llama_context_ptr draft(llama_init_from_model(draft_model, cp));
    GGML_ASSERT(draft);

    params.draft.ctx_tgt = target.get();
    params.draft.ctx_dft = draft.get();
    common_speculative_ptr spec(common_speculative_init(params, 2));
    GGML_ASSERT(spec && common_speculative_has_dflash2(spec.get()));
    common_batch batch(target.get());
    for (llama_seq_id seq = 0; seq < 2; ++seq) {
        for (llama_pos p = 0; p < anchor; ++p) {
            batch.add(prompt[p], p, seq, false);
        }
    }
    GGML_ASSERT(llama_process(target.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    GGML_ASSERT(common_speculative_process(spec.get(), batch));
    auto * mem = llama_get_memory(draft.get());
    for (llama_seq_id seq = 0; seq < 2; ++seq) {
        common_speculative_begin(spec.get(), seq, prompt);
    }

    width_trace trace;
    common_spec_draft_rate policies[] = { common_spec_draft_rate(false), common_spec_draft_rate(false) };
    for (size_t i = 0; i < trace.size(); ++i) {
        const auto & step = WIDTH_STEPS[i];
        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            // Same prefix in both arms; keep the per-request sampler alive across caps.
            GGML_ASSERT(llama_memory_seq_rm(mem, seq, anchor, -1));
            GGML_ASSERT(llama_memory_seq_pos_max(mem, seq) == anchor - 1);
            auto & dp = common_speculative_get_draft_params(spec.get(), seq);
            dp.n_max = step.slot_cap[seq];
            dp.drafting = true;
            dp.pos0 = anchor;
            dp.id_last = anchors[seq];
            dp.prompt = &prompt;
            dp.result = &trace[i][seq].ids;
            dp.result_q = params.draft.probabilistic ? &trace[i][seq].q : nullptr;
            dp.seed = 2026 + seq;
            dp.temp = 4.0f;
            if (params.draft.n_auto_confidence) {
                policies[seq].probs.clear();
                dp.rate_policy = &policies[seq];
            }
        }
        common_speculative_draft(spec.get(), step.model_cap);

        for (llama_seq_id seq = 0; seq < 2; ++seq) {
            auto & out = trace[i][seq];
            const bool copy = mixed && seq == 0;
            const int32_t k = step.model_length[seq];
            const llama_pos end = llama_memory_seq_pos_max(mem, seq);
            if (copy || params.draft.probabilistic) {
                GGML_ASSERT(policies[seq].probs.empty());
            }
            const bool no_width = params.draft.n_auto_confidence && !params.draft.probabilistic && k < 2;
            if (copy || k == 0 || no_width) {
                GGML_ASSERT(end == anchor - 1);
            } else {
                // a causal block shrinks to the longest slot cap; a non-causal one keeps its full width
                GGML_ASSERT(end == anchor + (causal ? block_noise_rows(step) : N_BLOCK - 1));
            }
            GGML_ASSERT(common_speculative_drafted_by_model(spec.get(), seq) == (!copy && !out.ids.empty()));
            if (copy) {
                GGML_ASSERT(out.ids == llama_tokens(prompt.begin() + 3, prompt.begin() + 3 + step.copy_length));
            } else if (!params.draft.probabilistic) {
                const llama_tokens expected = seq == 0 ? llama_tokens{ 20, 21, 20 } : llama_tokens{ 21, 20, 21 };
                // At p_min=0.80 the transition out of 21 stops. Slot 0 still meets n_min=2; slot 1 does not.
                int32_t kept = params.draft.p_min == 0.0f ? k : seq == 0 ? std::min(k, 2) : 0;
                if (params.draft.n_auto_confidence) {
                    kept = k >= 2 ? 2 : 0; // {2} abstains under a cap of one, never returns the prohibited width
                    const auto & probs = policies[seq].probs;
                    GGML_ASSERT(probs.size() == (size_t) kept);
                    for (int32_t j = 0; j < kept; ++j) {
                        // Equal unary logits; the selector gap is 2 except after token 21, where it is 1.
                        const float gap = j > 0 && expected[j - 1] == 21 ? 1.0f : 2.0f;
                        GGML_ASSERT(values_close(probs[j], 1.0f / (1.0f + std::exp(-gap))));
                    }
                }
                GGML_ASSERT(out.ids == llama_tokens(expected.begin(), expected.begin() + kept));
            } else {
                GGML_ASSERT(out.q.size() == out.ids.size());
                GGML_ASSERT(out.q.empty() == (k == 0)); // the anchor's transition clears either sampled cutoff
                GGML_ASSERT(params.draft.p_min == 0.0f ? (int32_t) out.q.size() == k : (int32_t) out.q.size() <= k);
                for (size_t j = 0; j < out.q.size(); ++j) {
                    auto & q = out.q[j];
                    std::sort(q.begin(), q.end(), [](const auto & a, const auto & b) { return a.id < b.id; });
                    GGML_ASSERT(q.size() == 2 && q[0].id == 20 && q[1].id == 21);
                    GGML_ASSERT((out.ids[j] == 20 || out.ids[j] == 21) && q[0].p > 0 && q[1].p > 0);
                    GGML_ASSERT(values_close(q[0].p + q[1].p, 1.0f));
                }
            }
        }
    }
    return trace;
}

// the rate policy sizes each greedy request from the step's block, which is as long as the longest request needs
static bool check_rate_widths(case_type kind) {
    if (!write_model(kind, true)) {
        return false;
    }
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    auto target = make_injection_target(mp);
    llama_model_ptr draft(llama_model_load_from_file(PATH, mp));
    if (!target || !draft) {
        return false;
    }
    const bool causal = kind == case_type::causal_width;
    common_params_speculative p;
    p.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    p.draft.n_max = N_BLOCK - 1;
    p.draft.n_min = 1;
    p.draft.p_min = 0.0f;
    run_width_steps(target.get(), draft.get(), p, causal, true);
    if (causal) {
        p.ngram_simple.size_n = 2;
        p.ngram_simple.size_m = 4;
        p.types.insert(p.types.begin(), COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE);
        p.draft.n_auto_confidence = true;
        p.draft.widths = { 2 };
        p.draft.p_min = 1.0f;
        p.draft.n_min = 3;
        p.draft.n_short = 1;
        run_width_steps(target.get(), draft.get(), p, causal, true);
    }
    return true;
}

static constexpr int N_REPLAN_STEPS = 6;
static constexpr int N_GROWTH_STEPS = 12;
static constexpr int N_GROWTH_ROWS = 32;
static constexpr uint32_t N_GROWTH_CTX = 1024;

struct dflash2_pair {
    llama_model_ptr        target_model;
    llama_model_ptr        draft_model;
    llama_context_ptr      target;
    llama_context_ptr      draft;
    common_speculative_ptr spec;
};

// a CPU-only DFlash2 pair that drafts one token per step; the target decodes up to n_rows rows per batch
static bool make_dflash2_pair(dflash2_pair & pair, case_type kind, uint32_t n_ctx, uint32_t n_rows, uint32_t n_ubatch_draft,
        bool vocab_auto = false) {
    if (!write_model(kind, true)) {
        return false;
    }
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    pair.target_model = make_injection_target(mp);
    pair.draft_model.reset(llama_model_load_from_file(PATH, mp));
    if (!pair.target_model || !pair.draft_model) {
        return false;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = n_ctx;
    cp.n_batch = cp.n_ubatch = n_rows;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = 1;
    pair.target.reset(llama_init_from_model(pair.target_model.get(), cp));
    GGML_ASSERT(pair.target);
    cp.n_ubatch = n_ubatch_draft;
    cp.ctx_other = pair.target.get();
    pair.draft.reset(llama_init_from_model(pair.draft_model.get(), cp));
    GGML_ASSERT(pair.draft);

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    params.draft.ctx_tgt = pair.target.get();
    params.draft.ctx_dft = pair.draft.get();
    params.draft.n_max = params.draft.n_min = 1;
    params.draft.p_min = 0.0f;
    if (vocab_auto) {
        params.draft.vocab_auto = true;
        params.draft.vocab_ranges = { 0, 16 };
    }
    pair.spec.reset(common_speculative_init(params, 1));
    GGML_ASSERT(pair.spec && llama_supports_embd_row(pair.draft.get()));
    return true;
}

// injects n_rows rows, as a verify step accepts them, then drafts and drops the drafted cells
static void inject_and_draft(llama_context * target, llama_context * draft, common_speculative * spec, llama_pos & pos, int n_rows,
        llama_token anchor = 1) {
    common_batch batch(target);
    for (int i = 0; i < n_rows; ++i, ++pos) {
        batch.add(1 + pos % (N_VOCAB - 1), pos, 0, false);
    }
    GGML_ASSERT(llama_process(target, LLAMA_PROCESS_TYPE_DECODE, batch.get()) == 0);
    GGML_ASSERT(common_speculative_process(spec, batch));

    llama_tokens proposal;
    auto & dp = common_speculative_get_draft_params(spec, 0);
    dp.drafting = true;
    dp.pos0 = pos;
    dp.id_last = anchor;
    dp.result = &proposal;
    common_speculative_draft(spec);
    llama_memory_seq_rm(llama_get_memory(draft), 0, pos, -1);
}

// Switch to the full head on low coverage, stay there, and restore
// the prefix for a new request on the same slot.
static bool check_auto_vocab() {
    dflash2_pair pair;
    if (!make_dflash2_pair(pair, case_type::batched_injection, 2 * N_EMBD, 2 * N_BLOCK, N_BLOCK, true)) {
        return false;
    }
    llama_pos pos = 0;
    llama_tokens history = { 17, 18 };
    auto step = [&](bool full, llama_token anchor = 1) {
        common_speculative_get_draft_params(pair.spec.get(), 0).prompt = &history;
        inject_and_draft(pair.target.get(), pair.draft.get(), pair.spec.get(), pos, 1, anchor);
        const auto & ranges = pair.draft->get_cparams().draft_vocab;
        return full ? ranges.empty() : ranges == std::vector<int32_t>{ 0, 16 };
    };
    if (!step(false)) {
        return false;
    }
    history.push_back(19);
    if (!step(true)) {
        return false;
    }
    history.clear();
    if (!step(true)) {
        return false;
    }
    common_speculative_begin(pair.spec.get(), 0, history);
    if (!step(false)) {
        return false;
    }
    // Exactly 63 prior tokens plus the sampled anchor are considered.
    history = { 17, 18, 19 };
    history.resize(64, 1);
    return step(false) && step(true, 16);
}

// a draft that alternates injections of different sizes with drafts never re-plans at the same graph size, also when
// it drafts over a draft vocabulary
static bool check_injection_replan(bool draft_vocab) {
    dflash2_pair pair;
    if (!make_dflash2_pair(pair, case_type::batched_injection, 2 * N_EMBD, 2 * N_BLOCK, N_BLOCK)) {
        return false;
    }
    if (draft_vocab && !llama_set_draft_vocab(pair.draft.get(), DRAFT_VOCAB_RANGES, N_DRAFT_VOCAB_RANGES)) {
        return false;
    }

    llama_pos pos = 0;
    for (int step = 0; step < N_REPLAN_STEPS; ++step) {
        inject_and_draft(pair.target.get(), pair.draft.get(), pair.spec.get(), pos, 1 + step % 2);
    }

    const auto perf = llama_perf_context(pair.draft.get());
    const bool ok = perf.n_reallocs_same == 0;
    printf("DFlash2 injection re-plan%s: %d steps, reallocs %d same / %d changed (%s)\n",
            draft_vocab ? " (draft vocabulary)" : "", N_REPLAN_STEPS, perf.n_reallocs_same,
            perf.n_reallocs_diff, ok ? "OK" : "FAIL");
    return ok;
}

// a draft whose context grows past the padded KV size of its first draft graph never re-plans at the same graph size
static bool check_draft_kv_growth() {
    dflash2_pair pair;
    if (!make_dflash2_pair(pair, case_type::full_attention_injection, N_GROWTH_CTX, N_GROWTH_ROWS, N_GROWTH_ROWS)) {
        return false;
    }

    llama_pos pos = 0;
    for (int step = 0; step < N_GROWTH_STEPS; ++step) {
        inject_and_draft(pair.target.get(), pair.draft.get(), pair.spec.get(), pos, N_GROWTH_ROWS);
    }

    const auto perf = llama_perf_context(pair.draft.get());
    const bool ok = perf.n_reallocs_same == 0;
    printf("DFlash2 draft KV growth: %d positions, reallocs %d same / %d changed (%s)\n",
            pos, perf.n_reallocs_same, perf.n_reallocs_diff, ok ? "OK" : "FAIL");
    return ok;
}

static constexpr uint32_t N_PROBE_SEQS = 8;

// the server probes partial removal with two tokens of one sequence on the draft context of all its slots
static bool check_seq_rm_probe(case_type kind, bool unified) {
    if (!write_model(kind, true)) {
        return false;
    }
    auto mp = llama_model_default_params();
    ggml_backend_dev_t cpu_only[] = { nullptr };
    mp.devices = cpu_only;
    mp.n_gpu_layers = 0;
    auto target_model = make_injection_target(mp);
    llama_model_ptr draft_model(llama_model_load_from_file(PATH, mp));
    if (!target_model || !draft_model) {
        return false;
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = N_PROBE_SEQS * N_EMBD;
    cp.n_batch = cp.n_ubatch = 2 * N_BLOCK;
    cp.n_seq_max = N_PROBE_SEQS;
    cp.n_threads = cp.n_threads_batch = 1;
    cp.kv_unified = unified;
    llama_context_ptr target(llama_init_from_model(target_model.get(), cp));
    GGML_ASSERT(target);
    cp.ctx_other = target.get();
    cp.n_outputs_max = 2 * N_PROBE_SEQS;
    cp.n_outputs_max_per_seq = 1;
    llama_context_ptr draft(llama_init_from_model(draft_model.get(), cp));
    GGML_ASSERT(draft);

    common_params_speculative params;
    params.types = { COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH2 };
    params.draft.ctx_tgt = target.get();
    params.draft.ctx_dft = draft.get();
    params.draft.n_max = params.draft.n_min = 1;
    params.draft.p_min = 0.0f;
    common_speculative_ptr spec(common_speculative_init(params, N_PROBE_SEQS));
    GGML_ASSERT(spec);

    const auto type = common_context_can_seq_rm(draft.get());
    const bool ok = type == COMMON_CONTEXT_SEQ_RM_TYPE_PART;
    printf("DFlash2 partial-removal probe, %d slots, %s attention, unified=%d: type %d (%s)\n", (int) N_PROBE_SEQS,
            kind == case_type::batched_injection ? "sliding" : "full", unified, (int) type, ok ? "OK" : "FAIL");
    return ok;
}

static constexpr uint32_t N_WIDE_UBATCH = 64;

static size_t draft_compute_bytes(uint32_t n_ubatch_draft) {
    dflash2_pair pair;
    if (!make_dflash2_pair(pair, case_type::batched_injection, 512, N_WIDE_UBATCH, n_ubatch_draft)) {
        return 0;
    }
    size_t total = 0;
    for (const auto & entry : pair.draft->memory_breakdown()) {
        total += entry.second.compute;
    }
    return total;
}

// a block drafter decodes whole noise blocks only, so its reserved graph does not grow with the draft ubatch
static bool check_draft_reserve_clamp() {
    const size_t narrow = draft_compute_bytes(N_BLOCK);
    const size_t wide   = draft_compute_bytes(N_WIDE_UBATCH);
    const bool ok = narrow > 0 && wide == narrow;
    printf("DFlash2 draft reserve: compute %zu bytes at ubatch %d, %zu at ubatch %u (%s)\n",
            narrow, N_BLOCK, wide, N_WIDE_UBATCH, ok ? "OK" : "FAIL");
    return ok;
}

static bool check_seq_rm_probes() {
    bool ok = true;
    for (const case_type kind : { case_type::batched_injection, case_type::full_attention_injection }) {
        for (const bool unified : { true, false }) {
            ok = check_seq_rm_probe(kind, unified) && ok;
        }
    }
    return ok;
}

static bool extraction_enabled(const llama_context * ctx) {
    const std::vector<bool> & layers = ctx->get_cparams().embeddings_layer_inp;
    return std::find(layers.begin(), layers.end(), true) != layers.end();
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

static bool check_rejected_draft_vocab() {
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
        params.draft.vocab_ranges = { 0, (int32_t) N_VOCAB };
        ok = spec_init_rejects(params) && !extraction_enabled(ctx_tgt);
    }
    llama_free(ctx_dft);
    llama_free(ctx_tgt);
    llama_model_free(model);
    return ok;
}

// dflash.target_hidden_reduction picks the rows of a hyper-connected target the draft reads: next_layer_mix the mix of
// the streams each tapped layer's mixer reads, stream_mean and a draft without the key their mean; other values reject
static bool check_target_hidden_reduction() {
    const struct {
        const char * value; // nullptr: no key
        bool         loads;
        bool         next_mix;
    } cases[] = {
        { "next_layer_mix", true,  true  },
        { "stream_mean",    true,  false },
        { nullptr,          true,  false },
        { "none",           false, false },
    };
    bool ok = true;
    for (const auto & test : cases) {
        if (!write_model(case_type::legacy, false, 1, test.value)) {
            return false;
        }
        llama_model_params params = llama_model_default_params();
        params.no_alloc = true;
        params.load_mode = LLAMA_LOAD_MODE_NONE;
        llama_model * model = llama_model_load_from_file(PATH, params);
        const bool next_mix = model && llama_model_target_hidden_next_mix(model);
        if ((model != nullptr) != test.loads || next_mix != test.next_mix) {
            fprintf(stderr, "  target_hidden_reduction %s: %s\n", test.value ? test.value : "(no key)",
                    !model ? "rejected" : next_mix ? "loaded, next layer mix" : "loaded, stream mean");
            ok = false;
        }
        llama_model_free(model);
    }
    return ok;
}

static bool check_block_reserve_tokens() {
    constexpr uint32_t n_tokens = 512, block = 8;
    return llama_block_reserve_tokens(n_tokens, 4, block) == 32 && llama_block_reserve_tokens(n_tokens, 128, block) == n_tokens &&
           llama_block_reserve_tokens(n_tokens, 2, 0x80000000u) == n_tokens;
}

int main(int argc, char ** argv) {
#ifdef LLAMA_TEST_VK_QWEN4_ORDER
    if (argc == 3 && std::strcmp(argv[1], "--vk-dflash2-order-identity") == 0) {
#ifdef LLAMA_TEST_CPU_MODULE
        GGML_ASSERT(ggml_backend_load(LLAMA_TEST_CPU_MODULE));
#endif
        llama_backend_init();
        const bool ok = run_on_dflash2_context(case_type::valid_selector, [&](llama_context * ctx) {
            const auto mctx = llama_get_memory(ctx)->init_full();
            auto * graph = ctx->graph_reserve(N_BLOCK, 1, N_BLOCK, mctx.get(), true);
            // Require a real selector draft, not the same architecture's shorter feature-injection graph.
            const auto * lattice = graph ? ggml_graph_get_tensor(graph, "dflash2_lattice") : nullptr;
            if (!lattice || lattice->ne[1] != N_BLOCK) {
                std::fprintf(stderr, "missing full DFlash2 selector lattice\n");
                return false;
            }
            return test_vk_order_identity(graph, "dflash2_block", N_BLOCK, false, argv[2]) == 0;
        });
        std::remove(PATH);
        llama_backend_free();
        return ok ? 0 : 1;
    }
#else
    GGML_UNUSED(argc);
    GGML_UNUSED(argv);
#endif
    if (!check_block_reserve_tokens()) {
        fprintf(stderr, "block drafter reserve size is wrong\n");
        return 1;
    }
    llama_backend_init();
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
        if (loaded) {
            common_params_speculative spec;
            spec.types = {COMMON_SPECULATIVE_TYPE_NGRAM_COPY, COMMON_SPECULATIVE_TYPE_DRAFT_DFLASH};
            if (common_speculative_supports_prompt_copy(spec, model) != (test.kind != case_type::dspark)) {
                fprintf(stderr, "FAIL: prompt-copy eligibility for draft-dflash with %s\n", test.name);
                ++failures;
            }
        }
        llama_model_free(model);
    }
    if (!check_draft_vocab_graph()) {
        fprintf(stderr, "FAIL: DFlash2 draft vocabulary: candidate outside the ranges or logits not restricted to them\n");
        ++failures;
    }
    if (!check_draft_vocab_tiers()) {
        fprintf(stderr, "FAIL: DFlash2 draft vocabulary tiers: a switch reserved the buffers again, a graph kept the other vocabulary, "
                "or an unchanged graph was built again\n");
        ++failures;
    }
    if (!check_draft_vocab_tiers_graph_cache()) {
        fprintf(stderr, "FAIL: DFlash2 draft vocabulary tiers with the graph cache: a wider graph planned its entry again, "
                "or a graph kept the other vocabulary\n");
        ++failures;
    }
    if (!check_shortlist_falls_back()) {
        fprintf(stderr, "FAIL: DFlash2 shortlist switch set for a drafter that does not fit the kernel: the graph used the shortlist\n");
        ++failures;
    }
    if (!check_quantized_head_draft_vocab()) {
        fprintf(stderr, "FAIL: DFlash2 draft vocabulary with a Q4_0 head: the logits are wrong, or the ranges were kept for a repacked head\n");
        ++failures;
    }
    if (!check_rejected_draft_vocab()) {
        fprintf(stderr, "FAIL: a rejected draft vocabulary did not stop the setup or left target extraction on\n");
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
    if (!check_fused_encoder()) {
        fprintf(stderr, "FAIL: an injection batch at the encoder input width was not encoded by fc and the encoder norm\n");
        ++failures;
    }
    if (!check_target_hidden_reduction()) {
        fprintf(stderr, "FAIL: dflash.target_hidden_reduction: next_layer_mix must read the next layer's stream mix, "
                "stream_mean and no key the stream mean, and any other value must reject the draft\n");
        ++failures;
    }
    if (!check_batched_injection()) {
        fprintf(stderr, "FAIL: DFlash2 multi-sequence injection\n");
        ++failures;
    }
    if (!check_rate_widths(case_type::causal_width) || !check_rate_widths(case_type::noncausal_width)) {
        fprintf(stderr, "FAIL: DFlash2 rate-policy widths\n");
        ++failures;
    }
    if (!check_auto_vocab()) {
        fprintf(stderr, "FAIL: DFlash2 automatic draft vocabulary did not switch and reset\n");
        ++failures;
    }
    if (!check_injection_replan(false)) {
        fprintf(stderr, "FAIL: a DFlash2 draft that alternates injections and drafts re-planned at an unchanged graph size\n");
        ++failures;
    }
    if (!check_injection_replan(true)) {
        fprintf(stderr, "FAIL: a DFlash2 draft over a draft vocabulary re-planned at an unchanged graph size\n");
        ++failures;
    }
    if (!check_draft_kv_growth()) {
        fprintf(stderr, "FAIL: a DFlash2 draft re-planned its draft graph at the same size as its KV cache grew\n");
        ++failures;
    }
    if (!check_draft_reserve_clamp()) {
        fprintf(stderr, "FAIL: the DFlash2 draft reserve grows with the draft ubatch\n");
        ++failures;
    }
    if (!check_seq_rm_probes()) {
        fprintf(stderr, "FAIL: the partial-removal probe did not decode on a DFlash2 draft context of several slots\n");
        ++failures;
    }
    std::remove(PATH);
    llama_backend_free();
    return failures == 0 ? 0 : 1;
}
