#include "models.h"
#include "llama-impl.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-cache.h"

#include <algorithm>
#include <cinttypes>
#include <cstdlib>

// bad metadata must be catchable: GGML_ASSERT aborts the whole process
// the shared expert as an extra routed expert slot (TENSOR_PAD_EXPERT at load, the extra ids in the graph);
// LLAMA_SHEXP_SLOT=0 turns off both
static bool qwen4exp_shexp_slot_enabled() {
    static const bool res = getenv("LLAMA_SHEXP_SLOT") == nullptr || atoi(getenv("LLAMA_SHEXP_SLOT")) != 0;
    return res;
}

static void qwen4exp_require_nonzero(const llama_model_loader & ml, llm_kv kid, uint32_t value) {
    if (value == 0) {
        throw std::runtime_error(format("%s must be greater than zero, got %u", ml.llm_kv(kid).c_str(), value));
    }
}

// get_arr() copies a short array as-is, leaving a zero tail the n-gram hash silently drops
static void qwen4exp_require_arr_len(llama_model_loader & ml, llm_kv kid, uint32_t n_min) {
    uint32_t n_arr = 0;
    ml.get_arr_n(kid, n_arr, true);
    if (n_arr < n_min) {
        throw std::runtime_error(format("%s has %u entries, but at least %u are required",
                                        ml.llm_kv(kid).c_str(), n_arr, n_min));
    }
}

void llama_model_qwen4exp::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key_or_arr(LLM_KV_EXPERT_FEED_FORWARD_LENGTH, hparams.n_ff_exp_arr, hparams.n_layer_all, false);
    ml.get_key(LLM_KV_EXPERT_SHARED_FEED_FORWARD_LENGTH, hparams.n_ff_shexp, false);
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS,       hparams.f_norm_rms_eps);

    ml.get_key_or_arr(LLM_KV_ROPE_DIMENSION_SECTIONS,    hparams.rope_sections, 4, true);

    ml.get_key(LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    ml.get_key(LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    ml.get_key(LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    ml.get_key(LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    ml.get_key(LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_CONV_KERNEL,    hparams.ssm_d_conv);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_INNER_SIZE,     hparams.ssm_d_inner);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_STATE_SIZE,     hparams.ssm_d_state);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_TIME_STEP_RANK, hparams.ssm_dt_rank);
    qwen4exp_require_nonzero(ml, LLM_KV_SSM_GROUP_COUNT,    hparams.ssm_n_group);

    // HC; low_rank is qwen4exp-specific, DeepSeek-V4 leaves it absent (full rank)
    ml.get_key(LLM_KV_HYPER_CONNECTION_COUNT,    hparams.dsv4_hc_mult);
    ml.get_key(LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    // a count of 1 has nothing to mix: transformers configuration_qwen4_exp.py:196, vLLM
    // config.py:49 and SGLang configs/qwen4_exp.py:38 all raise on hc_count <= 1
    if (hparams.dsv4_hc_mult <= 1) {
        throw std::runtime_error(format("%s must be greater than one, got %u",
                                        ml.llm_kv(LLM_KV_HYPER_CONNECTION_COUNT).c_str(), hparams.dsv4_hc_mult));
    }
    qwen4exp_require_nonzero(ml, LLM_KV_HYPER_CONNECTION_LOW_RANK, hparams.hc_low_rank);
    hparams.n_embd_out_impl = hparams.dsv4_hc_mult * hparams.n_embd;

    ml.get_key(LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    ml.get_key(LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_HEAD_COUNT, hparams.indexer_n_head);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_KEY_LENGTH, hparams.indexer_head_size);
    qwen4exp_require_nonzero(ml, LLM_KV_ATTENTION_INDEXER_TOP_K,      hparams.indexer_top_k);
    ml.get_key_or_arr(LLM_KV_ATTENTION_COMPRESS_RATIOS, hparams.dsv4_compress_ratios, hparams.n_layer_all, false);

    // QSA pools the indexer keys of blocks of compress_ratio cells, one block size for the whole model
    hparams.indexer_kpool = 0;
    for (uint32_t il = 0; il < hparams.n_layer_all; ++il) {
        const uint32_t r = hparams.dsv4_compress_ratios[il];
        if (r == 0) {
            continue;
        }
        if (hparams.indexer_kpool != 0 && r != hparams.indexer_kpool) {
            throw std::runtime_error(format("QSA layers must share one compress ratio, got %u and %u", hparams.indexer_kpool, r));
        }
        hparams.indexer_kpool = r;
    }
    if (hparams.indexer_kpool == 1 || (hparams.indexer_kpool > 0 && hparams.indexer_top_k % hparams.indexer_kpool != 0)) {
        throw std::runtime_error(format("QSA needs a compress ratio above 1 that divides the budget, got %u and %u",
                                        hparams.indexer_kpool, hparams.indexer_top_k));
    }
    // the reference groups the visible tokens in cache order and always keeps the tail
    hparams.indexer_kpool_row         = 2; // raw key | pooled key
    hparams.indexer_kpool_by_order    = true;
    hparams.indexer_kpool_select_tail = true;

    // PLE n-gram hash embeddings; if the key group is absent every field stays zero
    hparams.is_ple_impl.reset();
    hparams.ple_n_heads = 0;

    uint32_t n_ple = 0;
    ml.get_arr_n(LLM_KV_PLE_LAYERS, n_ple, false);
    if (n_ple > 0) {
        std::vector<uint32_t> ple_layers;
        ml.get_arr(LLM_KV_PLE_LAYERS, ple_layers);
        if (n_ple != 1) {
            // hparams holds one set of hash constants, so several PLE modules cannot be represented
            throw std::runtime_error(format("%s lists %u layers, but only one PLE layer is supported",
                                            ml.llm_kv(LLM_KV_PLE_LAYERS).c_str(), n_ple));
        }
        for (uint32_t il : ple_layers) {
            if (il >= hparams.n_layer_all) {
                throw std::runtime_error(format("PLE layer %u is out of range", il));
            }
            hparams.is_ple_impl.set(il);
        }

        ml.get_key(LLM_KV_PLE_NGRAM_SIZE,      hparams.ple_ngram_size);
        ml.get_key(LLM_KV_PLE_HEADS_PER_NGRAM, hparams.ple_heads_per_ngram);
        ml.get_key(LLM_KV_PLE_CONV_KERNEL,     hparams.ple_conv_kernel);
        ml.get_key(LLM_KV_PLE_EOS_TOKEN_ID,    hparams.ple_eos_token_id);
        // optional: files written before this key fall back to the EOS token
        ml.get_key(LLM_KV_PLE_IMAGE_TOKEN_ID,  hparams.ple_image_token_id, false);
        ml.get_key(LLM_KV_EMBEDDING_LENGTH_PER_LAYER, hparams.n_embd_per_layer);
        qwen4exp_require_nonzero(ml, LLM_KV_PLE_CONV_KERNEL,             hparams.ple_conv_kernel);
        qwen4exp_require_nonzero(ml, LLM_KV_EMBEDDING_LENGTH_PER_LAYER,  hparams.n_embd_per_layer);

        hparams.ple_n_heads  = (hparams.ple_ngram_size - 1) * hparams.ple_heads_per_ngram;
        hparams.ple_head_dim = hparams.n_embd_per_layer;
        hparams.ple_embd_token = hparams.ple_image_token_id != 0
            ? (llama_token) hparams.ple_image_token_id
            : (llama_token) hparams.ple_eos_token_id;
        if (hparams.ple_ngram_size < 2 || hparams.ple_ngram_size > LLAMA_MAX_PLE_NGRAM) {
            throw std::runtime_error(format("PLE n-gram size %u is out of range", hparams.ple_ngram_size));
        }
        if (hparams.ple_n_heads == 0 || hparams.ple_n_heads > LLAMA_MAX_PLE_HEADS) {
            throw std::runtime_error(format("PLE head count %u is out of range", hparams.ple_n_heads));
        }

        qwen4exp_require_arr_len(ml, LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_ngram_size);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_OFFSETS,      hparams.ple_n_heads);
        qwen4exp_require_arr_len(ml, LLM_KV_PLE_HEAD_VOCAB_SIZES,  hparams.ple_n_heads);

        ml.get_arr(LLM_KV_PLE_LAYER_MULTIPLIERS, hparams.ple_layer_multipliers);

        // the file stores the head ranges as uint64, so read at that width and narrow to the int32 the gather uses
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_offsets     = {};
        std::array<uint64_t, LLAMA_MAX_PLE_HEADS> head_vocab_sizes = {};
        ml.get_arr(LLM_KV_PLE_HEAD_OFFSETS,     head_offsets);
        ml.get_arr(LLM_KV_PLE_HEAD_VOCAB_SIZES, head_vocab_sizes);
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            if (head_vocab_sizes[h] == 0 ||
                head_offsets[h]     > INT32_MAX ||
                head_vocab_sizes[h] > INT32_MAX ||
                head_offsets[h] + head_vocab_sizes[h] > INT32_MAX) {
                throw std::runtime_error(format("PLE head %u range does not fit the int32 row index", h));
            }
            hparams.ple_head_offsets[h]     = (uint32_t) head_offsets[h];
            hparams.ple_head_vocab_sizes[h] = (uint32_t) head_vocab_sizes[h];
        }
    }

    // linear attention everywhere except every full_attention_interval-th layer
    if (!ml.get_key_or_arr(LLM_KV_ATTENTION_RECURRENT_LAYERS, hparams.is_recr_impl, hparams.n_layer_all, false)) {
        uint32_t full_attn_interval = 4;
        ml.get_key(LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval, false);
        qwen4exp_require_nonzero(ml, LLM_KV_FULL_ATTENTION_INTERVAL, full_attn_interval);
        for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
            hparams.is_recr_impl[i] = (i < hparams.n_layer()) && ((i + 1) % full_attn_interval != 0);
        }
    }

    // the PLE conv history is a row of the recurrent cache, which linear layers alone have
    for (uint32_t i = 0; i < hparams.n_layer_all; ++i) {
        if (hparams.is_ple(i) && !hparams.is_recr(i)) {
            throw std::runtime_error(format("PLE layer %u is not a linear attention layer", i));
        }
    }

    switch (hparams.n_layer()) {
        case 40: type = LLM_TYPE_35B_A3B; break;
        case 48: type = LLM_TYPE_A3B; break;
        default: type = LLM_TYPE_UNKNOWN;
    }
}

void llama_model_qwen4exp::load_arch_tensors(llama_model_loader & ml) {
    LLAMA_LOAD_LOCALS;

    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t hc_lr  = hparams.hc_low_rank;

    const auto nf = nextn_flags(ml, LLM_TENSOR_HC_ATTN_NORM);
    const int trunk_flags = nf.trunk;
    const int mtp_flags   = nf.mtp;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, 0);

    // there is no output_norm: the final hyper-connection mixer carries it
    // the gammas load as [n_embd, hc] so the grouped norm multiplies them without a graph reshape
    hc_head_norm = create_tensor(tn(LLM_TENSOR_HC_HEAD_NORM, "weight"), { n_embd, hc }, trunk_flags | TENSOR_ALLOW_RESHAPE);
    hc_head_down = create_tensor(tn(LLM_TENSOR_HC_HEAD_DOWN, "weight"), { hc_dim, hc_lr }, trunk_flags);
    hc_head_up   = create_tensor(tn(LLM_TENSOR_HC_HEAD_UP,   "weight"), { hc_lr, hc_dim }, trunk_flags);

    output = create_tensor(tn(LLM_TENSOR_OUTPUT, "weight"), { n_embd, n_vocab }, TENSOR_NOT_REQUIRED);
    if (output == NULL) {
        output = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), { n_embd, n_vocab }, TENSOR_DUPLICATED);
    }

    // flat [ple_head_dim, n_rows] gather target
    if (hparams.ple_n_heads > 0) {
        // the head ranges are what the gather indexes, so they set the minimum row count
        int64_t ple_rows = 0;
        for (uint32_t h = 0; h < hparams.ple_n_heads; ++h) {
            ple_rows = std::max(ple_rows, (int64_t) hparams.ple_head_offsets[h] + hparams.ple_head_vocab_sizes[h]);
        }

        // the converter pads the table; a model synthesised from metadata has no tensor to ask
        const std::string ple_name = tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight").str();
        if (const auto * ple_w = ml.get_weight(ple_name.c_str())) {
            if (ple_w->tensor->ne[1] < ple_rows) {
                throw std::runtime_error(format("%s has %" PRId64 " rows, too few for the PLE head ranges (%" PRId64 ")",
                                                ple_name.c_str(), ple_w->tensor->ne[1], ple_rows));
            }
            ple_rows = ple_w->tensor->ne[1];
        }

        per_layer_tok_embd = create_tensor(tn(LLM_TENSOR_PER_LAYER_TOKEN_EMBD, "weight"),
                                           { hparams.ple_head_dim, ple_rows }, TENSOR_READ_LAZY);
    }

    auto load_block = [&](int il, int flags) {
        auto & layer = layers[il];

        const int64_t n_ff_exp   = hparams.n_ff_exp() ? hparams.n_ff_exp() : n_ff / std::max<int64_t>(n_expert_used, 1);
        const int64_t n_ff_shexp = hparams.n_ff_shexp ? hparams.n_ff_shexp : n_ff;

        const int64_t head_k_dim = hparams.ssm_d_state;
        const int64_t head_v_dim = hparams.ssm_d_state;
        const int64_t n_k_heads  = hparams.ssm_n_group;
        const int64_t n_v_heads  = hparams.ssm_dt_rank;
        const int64_t key_dim    = head_k_dim * n_k_heads;
        const int64_t value_dim  = head_v_dim * n_v_heads;
        const int64_t conv_dim   = key_dim * 2 + value_dim;

        // matmuls that read the same input: try the merged [a | b] weight the converter writes, else the separate ones
        auto create_merged = [&](llm_tensor t_merged, llm_tensor t_a, llm_tensor t_b, int64_t n_in, int64_t n_a, int64_t n_b,
                ggml_tensor *& merged, ggml_tensor *& a, ggml_tensor *& b) {
            if (flags & TENSOR_SKIP) {
                const int skip = TENSOR_NOT_REQUIRED | TENSOR_SKIP;
                create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, skip | TENSOR_SKIP_IF_VIRTUAL);
                create_tensor(tn(t_a,      "weight", il), { n_in, n_a },       skip);
                create_tensor(tn(t_b,      "weight", il), { n_in, n_b },       skip);
                return;
            }
            merged = create_tensor(tn(t_merged, "weight", il), { n_in, n_a + n_b }, flags | TENSOR_NOT_REQUIRED | TENSOR_SKIP_IF_VIRTUAL);
            if (!merged) {
                a = create_tensor(tn(t_a, "weight", il), { n_in, n_a }, flags);
                b = create_tensor(tn(t_b, "weight", il), { n_in, n_b }, flags);
            }
        };

        // two HC modules per layer: before the token mixer, before the MoE
        layer.hc_attn_norm   = create_tensor(tn(LLM_TENSOR_HC_ATTN_NORM,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_attn_up     = create_tensor(tn(LLM_TENSOR_HC_ATTN_UP,     "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_ATTN_DOWN_INJECT, LLM_TENSOR_HC_ATTN_DOWN, LLM_TENSOR_HC_ATTN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_attn_down_inject, layer.hc_attn_down, layer.hc_attn_inject);
        layer.hc_ffn_norm    = create_tensor(tn(LLM_TENSOR_HC_FFN_NORM,    "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
        layer.hc_ffn_up      = create_tensor(tn(LLM_TENSOR_HC_FFN_UP,      "weight", il), { hc_lr, hc_dim }, flags);
        create_merged(LLM_TENSOR_HC_FFN_DOWN_INJECT, LLM_TENSOR_HC_FFN_DOWN, LLM_TENSOR_HC_FFN_INJECT, hc_dim, hc_lr, hc,
                layer.hc_ffn_down_inject, layer.hc_ffn_down, layer.hc_ffn_inject);

        if (!hparams.is_recr(il)) {
            // full attention: wq holds [q|gate] interleaved per head
            create_tensor_qkv(layer, il, n_embd, n_embd_head_k * n_head * 2, n_embd_k_gqa, n_embd_v_gqa, flags);
            layer.wo = create_tensor(tn(LLM_TENSOR_ATTN_OUT, "weight", il), { n_embd_head_k * n_head, n_embd }, flags);

            layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", il), { n_embd_head_k }, flags);
            layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", il), { n_embd_head_k }, flags);

            const int64_t idx_dim = hparams.indexer_head_size;
            layer.index_q_proj = create_tensor(tn(LLM_TENSOR_INDEXER_Q_PROJ, "weight", il), { n_embd, hparams.indexer_n_head * idx_dim }, flags);
            layer.index_k_proj = create_tensor(tn(LLM_TENSOR_INDEXER_K_PROJ, "weight", il), { n_embd, idx_dim }, flags);
            layer.index_q_norm = create_tensor(tn(LLM_TENSOR_INDEXER_Q_NORM, "weight", il), { idx_dim }, flags);
            layer.index_k_norm = create_tensor(tn(LLM_TENSOR_INDEXER_K_NORM, "weight", il), { idx_dim }, flags);
        } else {
            create_merged(LLM_TENSOR_ATTN_QKV_GATE, LLM_TENSOR_ATTN_QKV, LLM_TENSOR_ATTN_GATE, n_embd, key_dim * 2 + value_dim, value_dim,
                    layer.wqkv_z, layer.wqkv, layer.wqkv_gate);
            layer.ssm_conv1d = create_tensor(tn(LLM_TENSOR_SSM_CONV1D, "weight", il), { hparams.ssm_d_conv, conv_dim }, flags);
            layer.ssm_dt     = create_tensor(tn(LLM_TENSOR_SSM_DT,     "bias",   il), { hparams.ssm_dt_rank }, flags);
            layer.ssm_a      = create_tensor(tn(LLM_TENSOR_SSM_A_NOSCAN,         il), { hparams.ssm_dt_rank }, flags);
            create_merged(LLM_TENSOR_SSM_BETA_ALPHA_CAT, LLM_TENSOR_SSM_BETA, LLM_TENSOR_SSM_ALPHA, n_embd, n_v_heads, n_v_heads,
                    layer.ssm_beta_alpha_cat, layer.ssm_beta, layer.ssm_alpha);
            layer.ssm_norm   = create_tensor(tn(LLM_TENSOR_SSM_NORM,   "weight", il), { head_v_dim }, flags);
            layer.ssm_out    = create_tensor(tn(LLM_TENSOR_SSM_OUT,    "weight", il), { value_dim, n_embd }, flags);
        }

        if (hparams.is_ple(il)) {
            layer.ple_key        = create_tensor(tn(LLM_TENSOR_PLE_KEY,        "weight", il), { n_embd, hc_dim }, flags);
            layer.ple_value      = create_tensor(tn(LLM_TENSOR_PLE_VALUE,      "weight", il), { n_embd, n_embd }, flags);
            layer.ple_norm_key   = create_tensor(tn(LLM_TENSOR_PLE_NORM_KEY,   "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_query = create_tensor(tn(LLM_TENSOR_PLE_NORM_QUERY, "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_norm_conv  = create_tensor(tn(LLM_TENSOR_PLE_NORM_CONV,  "weight", il), { n_embd, hc }, flags | TENSOR_ALLOW_RESHAPE);
            layer.ple_conv1d     = create_tensor(tn(LLM_TENSOR_PLE_CONV1D,     "weight", il), { hparams.ple_conv_kernel, 1, hc_dim }, flags | TENSOR_ALLOW_RESHAPE);
        }

        if (n_expert == 0) {
            layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", il), { n_embd, hparams.n_ff(il) }, flags);
            layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", il), { hparams.n_ff(il), n_embd }, flags);
            return;
        }

        // an expert slot for the shared expert where the routed weights are copied in at load (see load_shexp_slots);
        // none with LLAMA_SHEXP_SLOT=0, so the weights keep their file shape and size
        const int pad = n_ff_shexp == n_ff_exp && qwen4exp_shexp_slot_enabled() ? TENSOR_PAD_EXPERT : 0;

        layer.ffn_gate_inp  = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP,  "weight", il), { n_embd, n_expert }, flags);
        layer.ffn_down_exps = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS, "weight", il), { n_ff_exp, n_embd, n_expert }, flags | pad);
        create_tensor_gate_up_exps(layer, il, n_embd, n_ff_exp, n_expert, flags | pad);

        layer.ffn_gate_inp_shexp = create_tensor(tn(LLM_TENSOR_FFN_GATE_INP_SHEXP, "weight", il), { n_embd }, flags);
        layer.ffn_gate_shexp     = create_tensor(tn(LLM_TENSOR_FFN_GATE_SHEXP,     "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_up_shexp       = create_tensor(tn(LLM_TENSOR_FFN_UP_SHEXP,       "weight", il), { n_embd, n_ff_shexp }, flags);
        layer.ffn_down_shexp     = create_tensor(tn(LLM_TENSOR_FFN_DOWN_SHEXP,     "weight", il), { n_ff_shexp, n_embd }, flags);
    };

    for (int il = 0; il < n_layer; ++il) {
        load_block(il, trunk_flags);
    }

    // the MTP block: one full-attention QSA layer fed by [enorm(e) ; hnorm(h)_s] -> eh_proj per hc stream
    for (int il = n_layer; il < n_layer_all; ++il) {
        load_block(il, mtp_flags);

        auto & nextn = layers[il].nextn;
        nextn.eh_proj      = create_tensor(tn(LLM_TENSOR_NEXTN_EH_PROJ,      "weight", il), { 2*n_embd, n_embd }, mtp_flags);
        nextn.enorm        = create_tensor(tn(LLM_TENSOR_NEXTN_ENORM,        "weight", il), { n_embd }, mtp_flags);
        // one RMS over the whole hc*n_embd trunk residual, not per hc stream (as in the reference MTP)
        nextn.hnorm        = create_tensor(tn(LLM_TENSOR_NEXTN_HNORM,        "weight", il), { hc_dim }, mtp_flags);
        nextn.hc_head_norm = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_NORM, "weight", il), { n_embd, hc }, mtp_flags | TENSOR_ALLOW_RESHAPE);
        nextn.hc_head_down = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_DOWN, "weight", il), { hc_dim, hc_lr }, mtp_flags);
        nextn.hc_head_up   = create_tensor(tn(LLM_TENSOR_NEXTN_HC_HEAD_UP,   "weight", il), { hc_lr, hc_dim }, mtp_flags);
    }
}

std::unique_ptr<llm_graph_context> llama_model_qwen4exp::build_arch_graph(const llm_graph_params & params) const {
    if (params.gtype == LLM_GRAPH_TYPE_DECODER_MTP) {
        return std::make_unique<graph_mtp>(params);
    }
    return std::make_unique<graph>(params);
}

// DFlash drafters read the layer inputs as [n_embd, T] rows, so collapse the streams
static ggml_tensor * hc_stream_mean(ggml_context * ctx, ggml_tensor * x) {
    const int64_t n_embd = x->ne[0];
    const int64_t hc     = x->ne[1];
    const int64_t nt     = x->ne[2];

    ggml_tensor * acc = ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], 0);
    for (int64_t s = 1; s < hc; ++s) {
        acc = ggml_add(ctx, acc, ggml_view_2d(ctx, x, n_embd, nt, x->nb[2], s*x->nb[1]));
    }

    return ggml_scale(ctx, acc, 1.0f / (float) hc);
}

// Hyper-connections keep hc parallel residual streams [n_embd, hc, T] in place of layer norms.
// build_hc_mix returns the mixed [n_embd, T] stream and the [hc, T] scatter weights.
llama_model_qwen4exp::graph::hc_mix
llama_model_qwen4exp::graph::build_hc_mix(
        ggml_tensor *  x,
        ggml_tensor *  w_norm,
        ggml_tensor *  w_down,
        ggml_tensor *  w_up,
        ggml_tensor *  w_inject,
        ggml_tensor *  w_down_inject,
        int            il) {
    const int64_t hc     = hparams.dsv4_hc_mult;
    const int64_t hc_dim = hc * n_embd;
    const int64_t nt     = x->ne[2];

    // grouped RMSNorm: reduce over one stream, then scale all streams with the [n_embd, hc] gamma
    // the converter folded each gamma to (1 + w)
    ggml_tensor * xn = ggml_mul(ctx0, ggml_rms_norm(ctx0, x, hparams.f_norm_rms_eps), w_norm);
    xn = ggml_reshape_2d(ctx0, xn, hc_dim, nt);
    cb(xn, "hc_norm", il);

    ggml_tensor * lo = nullptr;
    ggml_tensor * inject = nullptr;
    if (w_down_inject) {
        // one matmul for both: the hc_down rows, then the hc_inject rows
        const int64_t n_lo = w_down_inject->ne[1] - hc;
        ggml_tensor * lo_inject = build_lora_mm(w_down_inject, xn);
        // scale the combined rows before the split; both lo and inject use 1/hc
        lo_inject = ggml_scale(ctx0, lo_inject, 1.0f / (float) hc);
        lo     = ggml_view_2d(ctx0, lo_inject, n_lo, nt, lo_inject->nb[1], 0);
        inject = ggml_view_2d(ctx0, lo_inject, hc, nt, lo_inject->nb[1], ggml_row_size(lo_inject->type, n_lo));
        cb(inject, "hc_inject", il);
    } else {
        lo = ggml_scale(ctx0, build_lora_mm(w_down, xn), 1.0f / (float) hc);
    }
    lo = ggml_silu(ctx0, lo);
    ggml_tensor * gate = build_lora_mm(w_up, lo);
    cb(gate, "hc_gate", il);

    ggml_tensor * mixed = nullptr;
    if (cparams.fused_dsv4_hc_pre && il >= 0) {
        // sigmoid gate and mean over the streams in one op
        mixed = ggml_dsv4_hc_pre_gated(ctx0,
                ggml_reshape_3d(ctx0, xn,   n_embd, hc, nt),
                ggml_reshape_3d(ctx0, gate, n_embd, hc, nt), 1.0f / (float) hc);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_PRE, mixed, il});
    } else {
        ggml_tensor * gated = ggml_mul(ctx0, xn, ggml_sigmoid(ctx0, gate));
        gated = ggml_reshape_3d(ctx0, gated, n_embd, hc, nt);

        // collapse the streams by their mean
        mixed = ggml_view_2d(ctx0, gated, n_embd, nt,
                ggml_row_size(gated->type, n_embd) * hc, 0);
        mixed = ggml_cont(ctx0, mixed);
        for (int64_t c = 1; c < hc; ++c) {
            ggml_tensor * s = ggml_view_2d(ctx0, gated, n_embd, nt,
                    ggml_row_size(gated->type, n_embd) * hc,
                    ggml_row_size(gated->type, n_embd) * c);
            mixed = ggml_add(ctx0, mixed, s);
        }
        mixed = ggml_scale(ctx0, mixed, 1.0f / (float) hc);
    }
    cb(mixed, "hc_mixed", il);

    if (!w_down_inject && w_inject) {
        inject = ggml_scale(ctx0, build_lora_mm(w_inject, xn), 1.0f / (float) hc);
        cb(inject, "hc_inject", il);
    }

    return { mixed, inject };
}

ggml_tensor * llama_model_qwen4exp::graph::build_hc_combine(
        ggml_tensor * residual,
        ggml_tensor * block_out,
        ggml_tensor * inject,
        int           il) {
    const int64_t hc = hparams.dsv4_hc_mult;
    const int64_t nt = residual->ne[2];

    // 2*sigmoid centres the scatter weights on 1, so a zero injection is a plain residual add
    ggml_tensor * w = ggml_sigmoid(ctx0, inject);
    w = ggml_scale(ctx0, w, 2.0f);

    ggml_tensor * cur = nullptr;
    if (cparams.fused_dsv4_hc_post && il >= 0) {
        // identity comb: every stream adds the same block output, scaled by its own weight
        cur = ggml_dsv4_hc_post(ctx0, block_out, residual, w, nullptr);
        res->add_fused_node({LLM_FUSED_OP_DSV4_HC_POST, cur, il});
    } else {
        w = ggml_reshape_3d(ctx0, w, 1, hc, nt);

        ggml_tensor * b = ggml_reshape_3d(ctx0, block_out, n_embd, 1, nt);
        b = ggml_repeat_4d(ctx0, b, n_embd, hc, nt, 1);

        cur = ggml_add(ctx0, residual, ggml_mul(ctx0, b, w));
    }
    cb(cur, "hc_combine", il);

    return cur;
}

llama_model_qwen4exp::graph::graph(const llm_graph_params & params) :
    llm_build_delta_net_base(params) {
    const int64_t hc = hparams.dsv4_hc_mult;

    GGML_ASSERT(hparams.n_embd_head_v() == hparams.n_embd_head_k());

    auto * inp = build_inp_mem_hybrid();

    // qwen4exp always builds llama_memory_hybrid_idx, so this downcast is safe
    // the indexer cache inside it is absent when the GGUF has no indexer tensors
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp->mctx);

    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();
    if (mctx_idx) {
        GGML_ASSERT(mctx_idx->get_n_kv() == inp->mctx->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
    }

    ggml_tensor * ple_emb = nullptr;
    if (hparams.ple_n_heads > 0) {
        ple_emb = build_inp_ple(mctx_hyb);
        // make sure ple_emb and build_inp_embd are in the same graph split
        ggml_build_forward_expand(gf, ple_emb);
    }

    ggml_tensor * inpL = build_inp_embd(model.tok_embd);
    cb(inpL, "model.input_embed", -1);
    ggml_build_forward_expand(gf, inpL);

    // the QSA layers share one set of k-pool inputs
    // the CUDA lightning indexer takes 32 or 64 heads, QSA has a few, so it scores with plain ops
    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_idx && hparams.indexer_kpool > 0) {
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    // the wide residual starts as hc identical copies of the embedding
    ggml_tensor * res_hc = ggml_repeat_4d(ctx0,
            ggml_reshape_3d(ctx0, inpL, n_embd, 1, n_tokens),
            n_embd, hc, n_tokens, 1);
    cb(res_hc, "hc_init", -1);
    // make sure hc_init is in the same graph split as the first layer (-sm tensor)
    ggml_build_forward_expand(gf, res_hc);

    for (int il = 0; il < n_layer; ++il) {
        // a layer's input for DFlash drafts: the mean of the streams entering it, or with embeddings_layer_inp_mix the
        // mix of them its mixer reads (RadixArk's Qwen4 drafts, as SGLang captures them at the attention input)
        const bool tap = (size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il];
        if (tap && !cparams.embeddings_layer_inp_mix) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

        if (hparams.is_ple(il)) {
            res_hc = build_ple(inp->get_recr(), ple_emb, res_hc, il);
        }

        hc_mix attn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_attn_norm,
                model.layers[il].hc_attn_down,
                model.layers[il].hc_attn_up,
                model.layers[il].hc_attn_inject,
                model.layers[il].hc_attn_down_inject,
                il);
        ggml_tensor * cur = attn_mix.cur;

        ggml_build_forward_expand(gf, cur);

        if (tap && cparams.embeddings_layer_inp_mix) {
            res->t_layer_inp[il] = cur;
            cb(res->t_layer_inp[il], "layer_inp", il);
        }

        if (hparams.is_recr(il)) {
            cur = build_layer_attn_linear(inp->get_recr(), cur, il);
        } else {
            cur = build_layer_attn(inp->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
        }

        if (il == n_layer - 1 && crop_before_nextn(inp_out_ids)) {
            // everything below is per token, so drop the rows that produce no output
            cur = ggml_get_rows(ctx0, cur, inp_out_ids);
            attn_mix.inject = ggml_get_rows(ctx0, attn_mix.inject, inp_out_ids);

            res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
            res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
            res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
        }

        res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

        hc_mix ffn_mix = build_hc_mix(res_hc,
                model.layers[il].hc_ffn_norm,
                model.layers[il].hc_ffn_down,
                model.layers[il].hc_ffn_up,
                model.layers[il].hc_ffn_inject,
                model.layers[il].hc_ffn_down_inject,
                il);
        cur = ffn_mix.cur;

        cur = build_layer_ffn(cur, il);
        cb(cur, "ffn_out", il);

        res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

        // "l_last" is the layer output name that build_cvec and imatrix look for
        cb(res_hc, "l_last", il);
    }

    // the MTP head reads the hc-wide residual, before the final mixer
    res->t_h_nextn = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
    cb(res->t_h_nextn, "h_nextn", -1);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    if (crop_after_nextn(inp_out_ids)) {
        res_hc = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, res_hc->ne[2]);
        res_hc = ggml_get_rows(ctx0, res_hc, inp_out_ids);
        res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, res_hc->ne[1]);
    }

    // the final mixer is the output norm: there is no separate one
    hc_mix head_mix = build_hc_mix(res_hc,
            model.hc_head_norm, model.hc_head_down, model.hc_head_up,
            nullptr, nullptr, -1);
    ggml_tensor * cur = head_mix.cur;

    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

llama_model_qwen4exp::graph_mtp::graph_mtp(const llm_graph_params & params) :
    graph(params, no_build{}) {
    GGML_ASSERT(hparams.n_layer_nextn == 1 && "qwen4exp MTP has a single block");
    ASSERT_EMBD_OR_TOKEN(ubatch);

    const int64_t hc = hparams.dsv4_hc_mult;
    GGML_ASSERT(hparams.n_embd_out() == (uint32_t) (n_embd*hc) && "qwen4exp MTP hidden width mismatch");

    const int il = hparams.n_layer();
    const auto & layer = model.layers[il];

    GGML_ASSERT(layer.nextn.eh_proj && layer.nextn.enorm && layer.nextn.hnorm && layer.nextn.hc_head_norm &&
            "MTP block missing, load the model with MTP enabled");

    auto inp = std::make_unique<llm_graph_input_embd_h>(hparams.n_embd_inp(), hparams.n_embd_out());

    inp->tokens = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
    ggml_set_input(inp->tokens);

    inp->embd = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, hparams.n_embd_inp(), n_tokens);
    ggml_set_input(inp->embd);

    inp->h = build_inp_embd_state(inp.get(), hparams.n_embd_out());

    ggml_tensor * tok_embd;
    if (ubatch.token) {
        tok_embd = ggml_get_rows(ctx0, model.tok_embd, inp->tokens);
    } else {
        tok_embd = inp->embd;
    }
    cb(tok_embd, "mtp_tok_embd", il);

    ggml_tensor * h = inp->h;

    res->add_input(std::move(inp));

    auto * inp_hyb = build_inp_mem_hybrid();
    const auto * mctx_hyb = static_cast<const llama_memory_hybrid_idx_context *>(inp_hyb->mctx);

    // the draft memory has no recurrent layer, but its input still has to be allocated
    ggml_build_forward_expand(gf, inp_hyb->get_recr()->s_copy);

    llm_graph_input_kpool * inp_kpool = nullptr;
    if (mctx_hyb->get_idx() && hparams.indexer_kpool > 0) {
        GGML_ASSERT(mctx_hyb->get_idx()->get_n_kv() == mctx_hyb->get_attn()->get_n_kv() &&
                "the indexer cache must track the attention cache cell for cell");
        inp_kpool = build_inp_kpool(mctx_hyb);
    }

    ggml_tensor * inp_pos     = build_inp_pos();
    ggml_tensor * inp_out_ids = build_inp_out_ids();

    ggml_tensor * h_norm = build_norm(h, layer.nextn.hnorm, nullptr, LLM_NORM_RMS, il);
    h_norm = ggml_reshape_3d(ctx0, h_norm, n_embd, hc, n_tokens);
    cb(h_norm, "mtp_hnorm", il);

    ggml_tensor * e_norm = build_norm(tok_embd, layer.nextn.enorm, nullptr, LLM_NORM_RMS, il);
    e_norm = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, e_norm, n_embd, 1, n_tokens), n_embd, hc, n_tokens, 1);
    cb(e_norm, "mtp_enorm", il);

    // one matmul over all hc*n_tokens rows: a 3D input runs as n_tokens matmuls of hc columns each
    ggml_tensor * eh_in  = ggml_concat(ctx0, e_norm, h_norm, 0); // [2*n_embd, hc, n_tokens]
    ggml_tensor * res_hc = build_lora_mm(layer.nextn.eh_proj, ggml_reshape_2d(ctx0, eh_in, 2*n_embd, hc*n_tokens));
    res_hc = ggml_reshape_3d(ctx0, res_hc, n_embd, hc, n_tokens);
    cb(res_hc, "mtp_eh_proj", il);

    hc_mix attn_mix = build_hc_mix(res_hc, layer.hc_attn_norm, layer.hc_attn_down, layer.hc_attn_up, layer.hc_attn_inject, layer.hc_attn_down_inject, il);
    ggml_tensor * cur    = attn_mix.cur;
    cur    = build_layer_attn(inp_hyb->get_attn(), mctx_hyb, inp_kpool, cur, inp_pos, il);
    res_hc = build_hc_combine(res_hc, cur, attn_mix.inject, il);

    hc_mix ffn_mix = build_hc_mix(res_hc, layer.hc_ffn_norm, layer.hc_ffn_down, layer.hc_ffn_up, layer.hc_ffn_inject, layer.hc_ffn_down_inject, il);
    cur    = ffn_mix.cur;
    cur    = build_layer_ffn(cur, il);
    res_hc = build_hc_combine(res_hc, cur, ffn_mix.inject, il);

    // the next draft step reads this residual as its h
    ggml_tensor * flat     = ggml_reshape_2d(ctx0, res_hc, n_embd*hc, n_tokens);
    ggml_tensor * flat_out = inp_out_ids ? ggml_get_rows(ctx0, flat, inp_out_ids) : flat;
    res->t_h_nextn = cparams.embeddings_nextn_masked ? flat_out : flat;
    cb(res->t_h_nextn, "h_nextn", il);
    ggml_build_forward_expand(gf, res->t_h_nextn);

    hc_mix head_mix = build_hc_mix(ggml_reshape_3d(ctx0, flat_out, n_embd, hc, flat_out->ne[1]),
            layer.nextn.hc_head_norm, layer.nextn.hc_head_down, layer.nextn.hc_head_up,
            nullptr, nullptr, il);
    cur = head_mix.cur;
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur, model.output_s);
    cb(cur, "result_output", -1);
    res->t_logits = cur;
}

std::pair<ggml_tensor *, ggml_tensor *> llama_model_qwen4exp::graph::build_qkvz(
                ggml_tensor * input,
                        int   il) {
    // a ragged ubatch keeps all its tokens in one sequence axis
    const int64_t n_seqs       = ubatch.is_ragged() ? 1 : ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.is_ragged() ? ubatch.n_tokens : ubatch.n_seq_tokens;

    if (model.layers[il].wqkv_z) {
        // qkv and z read the same input: one matmul, then the qkv rows and the z rows
        ggml_tensor * qkvz = build_lora_mm(model.layers[il].wqkv_z, input);
        cb(qkvz, "linear_attn_qkvz", il);

        const int64_t n_z   = hparams.ssm_d_state * hparams.ssm_dt_rank;
        const int64_t n_qkv = qkvz->ne[0] - n_z;

        ggml_tensor * qkv_mixed = ggml_view_3d(ctx0, qkvz, n_qkv, n_seq_tokens, n_seqs, qkvz->nb[1], qkvz->nb[1] * n_seq_tokens, 0);
        cb(qkv_mixed, "linear_attn_qkv_mixed", il);

        ggml_tensor * z = ggml_view_2d(ctx0, qkvz, n_z, n_seq_tokens * n_seqs, qkvz->nb[1], ggml_row_size(qkvz->type, n_qkv));
        cb(z, "z", il);

        return { qkv_mixed, z };
    }

    ggml_tensor * qkv_mixed = build_lora_mm(model.layers[il].wqkv, input, model.layers[il].wqkv_s);
    qkv_mixed = ggml_reshape_3d(ctx0, qkv_mixed, qkv_mixed->ne[0], n_seq_tokens, n_seqs);
    cb(qkv_mixed, "linear_attn_qkv_mixed", il);

    ggml_tensor * z = build_lora_mm(model.layers[il].wqkv_gate, input, model.layers[il].wqkv_gate_s);
    cb(z, "z", il);

    return { qkv_mixed, z };
}

ggml_tensor * llama_model_qwen4exp::graph::build_norm_gated(
        ggml_tensor * input,
        ggml_tensor * weights,
        ggml_tensor * gate,
        int           layer) {
    // the one numerical difference from Qwen3.5's GDN: sigmoid output gate, not silu
    ggml_tensor * normalized = build_norm(input, weights, nullptr, LLM_NORM_RMS, layer);
    ggml_tensor * gated = ggml_sigmoid(ctx0, gate);

    return ggml_mul(ctx0, normalized, gated);
}

// QSA k-pool inputs, shared by the QSA layers: blocks of compress_ratio cells in sequence order, see llama_memory_hybrid_idx
class llama_model_qwen4exp::llm_graph_input_kpool : public llm_graph_input_i {
public:
    llm_graph_input_kpool(const llama_memory_hybrid_idx_context * mctx, uint32_t kpool) : mctx(mctx), kpool(kpool) {}
    virtual ~llm_graph_input_kpool() = default;

    void set_input(const llama_ubatch * ubatch) override {
        mctx->get_idx()->set_input_k_idxs(k_idxs, ubatch);
        // with the tree on the device the host fills the inputs the graph derives the used tables from
        mctx->set_input_kpool(pool_cells, h(pool_idxs_h, pool_idxs), h(pool_mask_h, pool_mask), h(tail_idxs_h, tail_idxs),
                              nullptr, h(new_pool_idxs_h, new_pool_idxs), new_pool_rep,
                              ubatch, h(new_pool_pos_h, new_pool_pos), n_kv, dense_top_k, tree_aux);
    }

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx);

        const auto * idx = mctx->get_idx();
        if (idx == nullptr) {
            return false;
        }

        const uint32_t n_group_cur = sel_group(params.cparams, params.ubatch);

        bool res = true;

        res &= k_idxs->ne[0]     == params.ubatch.n_tokens;
        res &= pool_cells->ne[0] == mctx->get_n_kpool();
        res &= pool_mask->ne[1]  == params.ubatch.n_tokens;
        res &= tail_idxs->ne[1]  == params.ubatch.n_tokens;
        // the scatter mask shape follows n_kv, the lists of a whole-cache view do not (graph_n_kv)
        res &= n_kv              == graph_n_kv(params.cparams, idx, n_group_cur);
        res &= n_new             == mctx->get_n_kpool_new();
        res &= n_group           == n_group_cur;
        res &= dense             == is_dense(params.cparams, params.sched_per_shape, mctx, n_group_cur, n_top_pool);

        return res;
    }

    // the n_kv of the selection: the cells of the dense mask, or with per-token lists over a view of the whole cache
    // (kv_view_all, the decode-size ubatches) the cache size, the sentinel of the padded and absent cells
    static uint32_t graph_n_kv(const llama_cparams & cparams, const llama_kv_cache_context * idx, uint32_t n_group) {
        return n_group == 1 && cparams.kv_view_all ? idx->get_size() : idx->get_n_kv();
    }

    // a dense step: per-token lists (decode-size ubatches) whose tokens each see at most the n_top_pool pools the indexer
    // picks, as below top_k + kpool - 1 cells of a sequence (2051 for Qwen4-35B-A3B). The indexer would pick every
    // visible pool whatever its score, so the step skips the indexer query, its scores and the top-k, and takes its lists
    // from the visible pools (dense_top_k), once for all QSA layers. Reserve graphs are never dense, see
    // get_n_kpool_seq_max, and only graphs with a scheduler of their own shape are (the graph cache): the main scheduler
    // plans the worst-case graph of each kind, and a dense graph it planned at its own size would be planned again for
    // the next larger one. A context with an eval callback (imatrix, llama-eval-callback) keeps the indexer, whose
    // query projection and scores it may collect. LLAMA_QSA_DENSE=0 never
    static bool is_dense(const llama_cparams & cparams, bool sched_per_shape, const llama_memory_hybrid_idx_context * mctx,
            uint32_t n_group, uint32_t n_top_pool) {
        static const bool enabled = !getenv("LLAMA_QSA_DENSE") || atoi(getenv("LLAMA_QSA_DENSE")) != 0;
        return enabled && cparams.cb_eval == nullptr && sched_per_shape && n_group == 1 && n_top_pool > 0 &&
               mctx->get_n_kpool_seq_max() <= n_top_pool;
    }

    // length of the cell lists in whole flash attention tiles: n_group times one token's selection, which bounds the
    // union of the group's picked blocks plus each token's own tail. a list then takes the same bytes at every group
    // size, so the prompt-size reserve graph covers them all
    static uint32_t n_sel_rows(uint32_t n_sel, uint32_t n_group) {
        return n_group*GGML_PAD(n_sel, 256);
    }

    // tokens per cell list, 0 for the n_kv-wide mask: flash attention reads only the listed rows, so the other
    // sequences of a unified cache cost nothing
    // with few tokens per sequence (decode, drafts) each token has its own list, a prompt shares one list per
    // kv_rows_grp_n tokens: 8, the query tile of the flash attention kernels, or on Metal 2 (matrix-unit kernel) or 4
    // (simdgroup-matrix kernel of M1-M4)
    // every graph takes the lists, at any cache size: a graph of another shape replaces the reserved allocation, and
    // the growing graphs of a prompt then re-plan it at every ubatch
    // without fused_kv_rows_grp (a Metal device whose backend runs the lists on neither row-list kernel) the
    // prompt-size ubatches take the dense mask
    // the shape rule is llama_qsa_lists_shape, which llama_context::ubatch_lists shares to plan each kind
    static uint32_t sel_group(const llama_cparams & cparams, const llama_ubatch & ubatch) {
        if (!cparams.flash_attn || !cparams.fused_kv_rows || !cparams.fused_top_k_mask) {
            return 0;
        }
        const bool lists = cparams.qsa_lists_reserve >= 0 ? cparams.qsa_lists_reserve != 0 :
                                                            llama_qsa_lists_shape(ubatch.n_tokens, ubatch.n_seqs_unq);
        if (lists) {
            return 1;
        }
        // LLAMA_QSA_SEL_GROUP=0/1/2/4/8: the prompt-size ubatches take the dense mask, or a list per that many tokens
        static const int forced = getenv("LLAMA_QSA_SEL_GROUP") ? atoi(getenv("LLAMA_QSA_SEL_GROUP")) : -1;
        if (forced == 0 || forced == 1 || forced == 2 || forced == 4 || forced == 8) {
            return forced > 1 && !cparams.fused_kv_rows_grp ? 0 : (uint32_t) forced;
        }
        return cparams.fused_kv_rows_grp ? cparams.kv_rows_grp_n : 0;
    }

    ggml_tensor * k_idxs        = nullptr; // I64 [n_tokens]
    ggml_tensor * pool_cells    = nullptr; // I32 [n_pool]         cell caching each block's pooled key
    ggml_tensor * pool_idxs     = nullptr; // I32 [kpool, n_pool]  member cells per block, n_kv sentinel for the padded blocks
    ggml_tensor * pool_mask     = nullptr; // F16 [n_pool, n_tokens]
    ggml_tensor * tail_idxs     = nullptr; // I32 [kpool - 1, n_tokens]
    ggml_tensor * new_pool_idxs = nullptr; // I32 [kpool, n_new]   members of the blocks to re-pool this ubatch
    ggml_tensor * new_pool_flat = nullptr; // I32 [kpool*n_new]    view of new_pool_idxs, shared by the QSA layers
    ggml_tensor * new_pool_rep  = nullptr; // I64 [n_new]          cell to write each new pooled key into
    ggml_tensor * new_pool_pos  = nullptr; // I32 [4*n_new]        M-RoPE position of each new block's first member
    ggml_tensor * dense_top_k   = nullptr; // I32 [n_top_pool, n_tokens] a dense step's picks: the visible blocks

    // the tree on the device (llama_ubatch::tree_dev): the host's inputs, of which the tables above are copies with the
    // tree's rows from the device, and the host-known values those take (llama_memory_hybrid_idx_context::set_input_kpool)
    ggml_tensor * pool_idxs_h     = nullptr;
    ggml_tensor * pool_mask_h     = nullptr;
    ggml_tensor * tail_idxs_h     = nullptr;
    ggml_tensor * new_pool_idxs_h = nullptr;
    ggml_tensor * new_pool_pos_h  = nullptr;
    ggml_tensor * tree_aux        = nullptr;

    static ggml_tensor * h(ggml_tensor * host, ggml_tensor * t) { return host ? host : t; }

    const llama_memory_hybrid_idx_context * mctx;
    const uint32_t kpool;
    uint32_t n_new = 0; // padded to a stable bound, never below 1
    uint32_t n_sel = 0;
    uint32_t n_kv  = 0;
    uint32_t n_group = 0; // see sel_group
    uint32_t n_top_pool = 0; // the blocks the indexer picks a token
    bool     dense = false;  // see is_dense
};

llama_model_qwen4exp::llm_graph_input_kpool * llama_model_qwen4exp::graph::build_inp_kpool(const llama_memory_hybrid_idx_context * mctx_hyb) {
    const auto * mctx_idx = mctx_hyb->get_idx();
    GGML_ASSERT(mctx_idx != nullptr);

    const uint32_t kpool  = hparams.indexer_kpool;
    const uint32_t n_pool = mctx_hyb->get_n_kpool();

    // the lists of the indexer cells address the attention cache cell for cell
    GGML_ASSERT(mctx_idx->get_size() == mctx_hyb->get_attn()->get_size());

    auto inp = std::make_unique<llm_graph_input_kpool>(mctx_hyb, kpool);

    inp->k_idxs     = mctx_idx->build_input_k_idxs(ctx0, ubatch);
    inp->pool_cells = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pool);
    inp->pool_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, n_pool);
    inp->pool_mask  = ggml_new_tensor_2d(ctx0, GGML_TYPE_F16, n_pool, n_tokens);
    inp->tail_idxs  = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool - 1, n_tokens);
    ggml_set_input(inp->pool_cells);
    ggml_set_input(inp->pool_idxs);
    ggml_set_input(inp->pool_mask);
    ggml_set_input(inp->tail_idxs);

    // set_input fills them all, so keep them allocated even when no op reads them
    ggml_build_forward_expand(gf, inp->pool_cells);
    ggml_build_forward_expand(gf, inp->pool_idxs);
    ggml_build_forward_expand(gf, inp->pool_mask);
    ggml_build_forward_expand(gf, inp->tail_idxs);

    inp->n_new = mctx_hyb->get_n_kpool_new();
    // the top blocks plus the tail
    inp->n_sel = kpool*std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool) + kpool - 1;
    inp->n_group = llm_graph_input_kpool::sel_group(cparams, ubatch);
    inp->n_kv  = llm_graph_input_kpool::graph_n_kv(cparams, mctx_idx, inp->n_group);
    inp->n_top_pool = std::min<uint32_t>(n_pool, hparams.indexer_top_k / kpool);
    inp->dense = llm_graph_input_kpool::is_dense(cparams, sched_per_shape, mctx_hyb, inp->n_group, inp->n_top_pool);
    if (inp->dense) {
        inp->dense_top_k = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, inp->n_top_pool, n_tokens);
        ggml_set_input(inp->dense_top_k);
        ggml_build_forward_expand(gf, inp->dense_top_k);
    }

    inp->new_pool_idxs = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kpool, inp->n_new);
    ggml_set_input(inp->new_pool_idxs);
    // one view for all layers: each view of a host input is a separate upload
    inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
    // one scatter row per new pool, each a distinct rep row (see kpool_build_state)
    inp->new_pool_rep = ggml_new_tensor_1d(ctx0, GGML_TYPE_I64, inp->n_new);
    ggml_set_input(inp->new_pool_rep);
    inp->new_pool_pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 4*inp->n_new);
    ggml_set_input(inp->new_pool_pos);

    if (ubatch.tree_dev && !(llama_tree_dev_off() & 64)) {
        // the tree on the device: its rows' pool members, visibility, tails and positions from the device's parents
        GGML_ASSERT(!inp->dense && ubatch.n_seqs == 1 && kpool >= 2);
        const int64_t n  = n_tokens;
        const int64_t k1 = kpool - 1;
        auto * a = inp->tree_aux = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, llama_memory_hybrid_idx_context::kpool_tree_aux_size(n, kpool));
        ggml_set_input(a);
        ggml_set_name(a, "kpool_tree_aux");
        auto av = [&](int64_t off, int64_t len) { return ggml_view_1d(ctx0, a, len, off*ggml_element_size(a)); };
        ggml_tensor * cells   = av(0*n, n);
        ggml_tensor * gcells  = av(1*n, n);
        ggml_tensor * posb    = av(2*n, n);
        ggml_tensor * slots   = av(3*n, n);
        ggml_tensor * hcells  = av(4*n, k1);
        ggml_tensor * hgcells = av(4*n + k1, k1);
        ggml_tensor * ph_pool = av(4*n + 2*k1 + 0, 2);
        ggml_tensor * ph_new  = av(4*n + 2*k1 + 2, 2);
        ggml_tensor * ph_pos  = av(4*n + 2*k1 + 4, 2);
        ggml_tensor * ph_rank = av(4*n + 2*k1 + 0, 1); // the rank phase alone: a second entry would move the output
        ggml_tensor * par     = build_tree_plane(1);
        const int32_t sentinel = (int32_t) inp->n_kv;

        inp->pool_idxs_h     = inp->pool_idxs;
        inp->pool_mask_h     = inp->pool_mask;
        inp->tail_idxs_h     = inp->tail_idxs;
        inp->new_pool_idxs_h = inp->new_pool_idxs;
        inp->new_pool_pos_h  = inp->new_pool_pos;

        // members: member j of a row's pool is kpool - 1 - j steps back along its path, then the cells before the root
        inp->pool_idxs = ggml_tree_walk(ctx0, par, cells, hcells, inp->pool_idxs_h, ph_pool,
                (int32_t) k1, -1, (int32_t) kpool, 0, 0, sentinel, 0, 0, 0, 0, 0, kpool, 1);
        inp->new_pool_idxs = ggml_tree_walk(ctx0, par, gcells, hgcells, inp->new_pool_idxs_h, ph_new,
                (int32_t) k1, -1, (int32_t) kpool, 0, 0, sentinel, 0, 0, 0, 0, 0, kpool, 1);
        inp->new_pool_flat = ggml_reshape_1d(ctx0, inp->new_pool_idxs, kpool*inp->n_new);
        // the first member's position in all four sections (text: [p, p, p] and the pool's own)
        inp->new_pool_pos = ggml_tree_walk(ctx0, par, posb, nullptr, inp->new_pool_pos_h, ph_pos,
                0, 0, 4, 0, 0, sentinel, 1, 0, 0, 0, 0, 1, inp->n_new);
        // a row's pool is visible to its descendants when the row ends a pool: (rank + 1) % kpool == 0
        inp->pool_mask = ggml_tree_mask(ctx0, inp->pool_mask_h, par, slots, ph_rank, 0, (int32_t) kpool);
        // the tail: the (rank + 1) % kpool cells down the path, then before the root
        inp->tail_idxs = ggml_tree_walk(ctx0, par, cells, hcells, nullptr, ph_rank,
                0, 1, (int32_t) k1, 0, (int32_t) kpool, sentinel, 0, 0, 0, 0, 0, 0, 0);
        if (getenv("LLAMA_TREE_PROBE")) {
            cb(inp->pool_idxs_h, "kpool_idxs_h", -1);
            cb(inp->new_pool_idxs_h, "kpool_new_idxs_h", -1);
            cb(inp->new_pool_pos_h, "kpool_new_pos_h", -1);
            cb(inp->pool_mask_h, "kpool_mask_h", -1);
            cb(inp->tail_idxs_h, "kpool_tail_h", -1);
        }
        cb(inp->pool_idxs, "kpool_idxs_tree", -1);
        cb(inp->new_pool_idxs, "kpool_new_idxs_tree", -1);
        cb(inp->new_pool_pos, "kpool_new_pos_tree", -1);
        cb(inp->pool_mask, "kpool_mask_tree", -1);
        cb(inp->tail_idxs, "kpool_tail_tree", -1);
    }

    return (llm_graph_input_kpool *) res->add_input(std::move(inp));
}

// QSA attends to the top blocks of compress_ratio cells plus the incomplete tail, like the glm5-next k-pool indexer
// a block is scored by one pooled key: the mean of its raw indexer keys, normed and rotated to its first member
ggml_tensor * llama_model_qwen4exp::graph::build_qsa_sel(
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *                 inp_kpool,
        ggml_tensor *                           cur,
        ggml_tensor *                           inp_pos,
        ggml_tensor **                          sel_rows,
        int                                     il) {
    const llama_kv_cache_context * mctx_idx = mctx_hyb->get_idx();

    const int64_t idx_dim = hparams.indexer_head_size;
    const int64_t n_idx_h = hparams.indexer_n_head;
    const int64_t kpool   = inp_kpool->kpool;
    const int64_t n_pool  = inp_kpool->pool_cells->ne[0];
    const int64_t n_new   = inp_kpool->n_new;

    GGML_ASSERT(hparams.dsv4_compress_ratios[il] == kpool);

    // cache rows store raw key | pooled key: pooling precedes norm and rotation, so the raw key gets neither
    ggml_tensor * k_raw = build_lora_mm(model.layers[il].index_k_proj, cur);
    cb(k_raw, "indexer_k_raw", il);

    // the raw keys and the persistent pooled slots, see llama_memory_hybrid_idx::mem_idx_stale
    auto kpool_cache = mctx_hyb->get_kpool_access(ctx0, il, idx_dim);

    // the raw key goes to the key part of its row only: a pooled slot is read only through pool_cells, after the ubatch
    // that pools its block wrote it, so the slot of a new row needs no zeros (a FILL and a CONCAT a layer).
    // LLAMA_QSA_ZERO_POOLED=1 keeps the zeroed packed row
    static const bool zero_pooled = getenv("LLAMA_QSA_ZERO_POOLED") != nullptr && atoi(getenv("LLAMA_QSA_ZERO_POOLED")) != 0;
    if (zero_pooled) {
        ggml_tensor * pzero  = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, idx_dim, n_tokens), 0.0f);
        ggml_tensor * packed = ggml_reshape_3d(ctx0, ggml_concat(ctx0, k_raw, pzero, 0), 2*idx_dim, 1, n_tokens);
        ggml_build_forward_expand(gf, mctx_idx->cpy_k(ctx0, packed, inp_kpool->k_idxs, il));
    } else {
        ggml_build_forward_expand(gf, kpool_cache.scatter_key(k_raw, inp_kpool->k_idxs));
    }

    // pool only the blocks this ubatch completes or regroups
    ggml_tensor * rows = kpool_cache.gather_key_gate(inp_kpool->new_pool_flat);
    rows = ggml_reshape_3d(ctx0, rows, idx_dim, kpool, n_new);

    // mean over the members, then the norm; kpool is small, so summing slices beats a transpose plus sum_rows.
    // the norm takes the sum: rms_norm(x/k, eps) = rms_norm(x, k^2*eps), so the mean needs no scale of its own
    ggml_tensor * pooled_new = nullptr;
    for (int64_t i = 0; i < kpool; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx0, rows, idx_dim, n_new, rows->nb[2], i*rows->nb[1]);
        pooled_new = pooled_new ? ggml_add(ctx0, pooled_new, slice) : slice;
    }
    if (kpool == 1) {
        pooled_new = ggml_cont(ctx0, pooled_new);
    }
    // the rows as [idx_dim, 1, n_new] before the norm: RMS_NORM, MUL and ROPE then run as one Metal kernel
    pooled_new = ggml_reshape_3d(ctx0, pooled_new, idx_dim, 1, n_new);
    pooled_new = ggml_rms_norm(ctx0, pooled_new, hparams.f_norm_rms_eps*(float) (kpool*kpool));
    pooled_new = ggml_mul(ctx0, pooled_new, model.layers[il].index_k_norm);
    cb(pooled_new, "norm", il);

    pooled_new = build_rope(pooled_new, inp_kpool->new_pool_pos, il);
    pooled_new = ggml_reshape_2d(ctx0, pooled_new, idx_dim, n_new);
    cb(pooled_new, "indexer_pool_k_new", il);

    // scatter the fresh pooled keys into their rep rows, the older pools are in the rows earlier ubatches wrote
    ggml_tensor * pooled_all = kpool_cache.scatter_pooled(pooled_new, inp_kpool->new_pool_rep); // [idx_dim, n_rows]
    ggml_build_forward_expand(gf, pooled_all);

    // a dense step (llm_graph_input_kpool::is_dense): the lists of the visible blocks, the same for every QSA layer.
    // Splash skips its indexer query below 2052 visible tokens too (incoai/splash#1044,
    // https://github.com/incoai/splash/pull/1044, Apache 2.0)
    if (inp_kpool->dense) {
        GGML_ASSERT(inp_kpool->n_group == 1);
        GGML_ASSERT(kpool*inp_kpool->n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);
        if (!qsa_dense_rows) {
            const int64_t   n_res     = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, 1);
            const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

            qsa_dense_rows = ggml_top_k_rows(ctx0, inp_kpool->dense_top_k, nullptr, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                    inp_kpool->n_kv, n_res, 1, GGML_TYPE_I32); // [n_res, n_tokens]
            cb(qsa_dense_rows, "indexer_sel_rows", il);
            qsa_dense_sel = ggml_top_k_rows(ctx0, inp_kpool->dense_top_k, nullptr, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                    inp_kpool->n_kv, n_res, 1, type_mask);
            cb(qsa_dense_sel, "indexer_sel", il);

            res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, qsa_dense_rows, il});
            res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, qsa_dense_sel,  il});
        }
        *sel_rows = qsa_dense_rows;
        return qsa_dense_sel;
    }

    ggml_tensor * q = build_lora_mm(model.layers[il].index_q_proj, cur);
    q = ggml_reshape_3d(ctx0, q, idx_dim, n_idx_h, n_tokens);
    q = build_norm(q, model.layers[il].index_q_norm, nullptr, LLM_NORM_RMS, il);
    q = build_rope(q, inp_pos, il);
    cb(q, "indexer_q", il);

    // the reference sums the rectified head scores unweighted, scaled by 1/sqrt(head_dim),
    // which is the lightning indexer with every head weight set to that scale
    if (!qsa_idx_weights) {
        qsa_idx_weights = ggml_fill(ctx0, ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, n_idx_h, n_tokens), 1.0f/sqrtf((float) idx_dim));
    }
    ggml_tensor * weights = qsa_idx_weights;
    GGML_ASSERT(weights->ne[0] == n_idx_h && weights->ne[1] == n_tokens);

    ggml_tensor * score = nullptr;
    if (inp_kpool->n_group > 0) {
        // score the pooled keys in place through their rows: a gathered F32 copy of them costs a write and a read
        // of n_pool rows per layer, which grows with the context. the view of the scatter orders the read after it
        ggml_tensor * pooled = ggml_view_4d(ctx0, pooled_all, idx_dim, 1, pooled_all->ne[1], 1,
                pooled_all->nb[1], pooled_all->nb[1], pooled_all->nb[1]*pooled_all->ne[1], 0);
        score = ggml_lightning_indexer_rows(ctx0, q, pooled, weights, inp_kpool->pool_mask, inp_kpool->pool_cells); // [n_pool, n_tokens]

        // probed with the row-list attention, like the row lists below
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, score, il});
    } else {
        // gather all n_pool pooled keys by cell
        ggml_tensor * pooled = kpool_cache.gather_pooled(inp_kpool->pool_cells);
        pooled = ggml_reshape_3d(ctx0, pooled, idx_dim, 1, n_pool);
        cb(pooled, "indexer_k", il);

        score = ggml_lightning_indexer(ctx0, q, pooled, weights, inp_kpool->pool_mask); // [n_pool, n_tokens]
    }
    res->add_fused_node({LLM_FUSED_OP_LIGHTNING_INDEXER, score, il});
    cb(score, "indexer_score", il);

    const int64_t n_top_pool = std::min<int64_t>(n_pool, hparams.indexer_top_k / kpool);

    // flash attention requires an f16 mask
    const ggml_type type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // per-token lists (decode-size ubatches) whose op selects the n_top_pool largest scores itself: no top_k pass and
    // no sort of its picks (cparams.fused_top_k_sel). ties go to the lower pool, where top_k's order is arbitrary.
    // Only for one sequence of at most LLAMA_TOP_K_SEL_MAXT tokens (64): the op runs a threadgroup a row over all the
    // ubatch's pools, so prompt ubatches and steps of several sequences (whose pools add up in a unified cache) lose to
    // top_k (M5 Ultra, Qwen4-35B-A3B DFlash2, 8 slots of 67584: 16k prompt 2.95 -> 2.17 s, 64k at 8 users 174 -> 120
    // ms/step with the select off)
    // and at most LLAMA_TOP_K_SEL_MAXP pools (65536, Metal's kernel_top_k_rows_sel): past that the scheduler would run
    // the select on the CPU. Only in graphs with a scheduler of their own shape (the graph cache), as the dense lists:
    // the main scheduler plans one worst-case graph of each kind, and a select it planned for one sequence would be
    // planned again for the top_k of several
    static const int64_t sel_maxt = getenv("LLAMA_TOP_K_SEL_MAXT") ? atoll(getenv("LLAMA_TOP_K_SEL_MAXT")) : 64;
    static const int64_t sel_maxp = getenv("LLAMA_TOP_K_SEL_MAXP") ? atoll(getenv("LLAMA_TOP_K_SEL_MAXP")) : 65536;
    if (inp_kpool->n_group == 1 && cparams.fused_top_k_sel && sched_per_shape && ubatch.n_seqs_unq == 1 &&
            n_tokens <= sel_maxt && n_pool <= sel_maxp) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_res = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, 1);

        *sel_rows = ggml_top_k_rows_sel(ctx0, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs, n_top_pool,
                inp_kpool->n_kv, n_res, GGML_TYPE_I32); // [n_res, n_tokens]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = ggml_top_k_rows_sel(ctx0, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs, n_top_pool,
                inp_kpool->n_kv, n_res, type_mask); // [n_res, n_tokens]
        cb(sel, "indexer_sel", il);

        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});
        res->add_fused_node({LLM_FUSED_OP_TOP_K_SEL,          *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_TOP_K_SEL,          sel,       il});

        return sel;
    }

    ggml_tensor * top_k = ggml_top_k(ctx0, score, n_top_pool); // [n_top_pool, n_tokens], unordered
    cb(top_k, "indexer_top_k", il);

    // keep the cells of the live picked pools and the tail, -inf elsewhere
    // all retained cells are in the token's sequence, so the kq_mask is not needed
    if (inp_kpool->n_group > 0) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        const int64_t n_group = inp_kpool->n_group;
        const int64_t n_res   = llm_graph_input_kpool::n_sel_rows(inp_kpool->n_sel, n_group);

        *sel_rows = ggml_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, GGML_TYPE_I32); // [n_res, n_groups]
        cb(*sel_rows, "indexer_sel_rows", il);

        ggml_tensor * sel = ggml_top_k_rows(ctx0, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs,
                inp_kpool->n_kv, n_res, n_group, type_mask); // [n_res, n_groups*n_group]
        cb(sel, "indexer_sel", il);

        // probed with the row-list attention: a backend without the op keeps the mask path
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, *sel_rows, il});
        res->add_fused_node({LLM_FUSED_OP_FLASH_ATTN_KV_ROWS, sel,       il});

        return sel;
    }

    if (cparams.fused_top_k_mask) {
        GGML_ASSERT(kpool*n_top_pool + inp_kpool->tail_idxs->ne[0] == inp_kpool->n_sel);

        if (!qsa_keep) {
            qsa_keep = ggml_fill(ctx0, ggml_new_tensor_1d(ctx0, type_mask, inp_kpool->n_kv), 0.0f);
        }
        ggml_tensor * keep = qsa_keep;
        GGML_ASSERT(keep->ne[0] == inp_kpool->n_kv && keep->type == type_mask);
        ggml_tensor * sel  = ggml_top_k_mask(ctx0, keep, top_k, score, inp_kpool->pool_idxs, inp_kpool->tail_idxs); // [n_kv, n_tokens]
        res->add_fused_node({LLM_FUSED_OP_TOP_K_MASK, sel, il});
        cb(sel, "indexer_sel", il);

        return sel;
    }

    // the top blocks, then the incomplete tail with n_kv for missing cells
    ggml_tensor * sel_idx = ggml_get_rows(ctx0, inp_kpool->pool_idxs,
            ggml_reshape_1d(ctx0, top_k, n_top_pool*n_tokens)); // [kpool, n_top_pool*n_tokens]
    sel_idx = ggml_reshape_2d(ctx0, sel_idx, kpool*n_top_pool, n_tokens);
    sel_idx = ggml_concat(ctx0, sel_idx, inp_kpool->tail_idxs, 0);
    const int64_t n_sel = sel_idx->ne[0];
    GGML_ASSERT(n_sel == inp_kpool->n_sel);

    ggml_build_forward_expand(gf, sel_idx);

    // TODO: figure out to reduce the large copmute buffer that this creates

    // scatter zeros for the selected cells into an all -inf row, each dead slot into its own dump row n_kv + slot
    // seeding from sel_idx ties the scatter storage lifetime to this layer
    const int64_t n_kv = inp_kpool->n_kv;

    ggml_tensor * mask_all = ggml_new_tensor_4d(ctx0, type_mask, n_kv + n_sel, 1, 1, 1);
    mask_all = ggml_fill(ctx0, mask_all, -INFINITY);
    mask_all = ggml_repeat_4d(ctx0, mask_all, n_kv + n_sel, n_tokens, 1, 1);
    mask_all = ggml_reshape_3d(ctx0, mask_all, 1, n_kv + n_sel, n_tokens);

    ggml_tensor * zeros = ggml_new_tensor_4d(ctx0, type_mask, n_sel, 1, 1, 1);
    zeros = ggml_fill(ctx0, zeros, 0.0f);
    zeros = ggml_repeat_4d(ctx0, zeros, n_sel, n_tokens, 1, 1);
    zeros = ggml_reshape_3d(ctx0, zeros, 1, n_sel, n_tokens);

    // live slots address disjoint cells, but padded pools and missing tail cells share the n_kv sentinel, and
    // top_k fills a short selection with invisible pools that can overlap the tail, so the scatter would write
    // some cells from several threads: map every dead slot to its own dump row, idx = dump + live*(idx - dump)
    // a picked pool is live when visible: a visible score is a rectified sum >= 0, an invisible one is -inf
    ggml_tensor * top_score = ggml_get_rows(ctx0, ggml_reshape_3d(ctx0, score, 1, n_pool, n_tokens), top_k); // [1, n_top_pool, n_tokens]
    ggml_tensor * live_pool = ggml_clamp(ctx0, ggml_scale_bias(ctx0, top_score, 1.0f, 1.0f), 0.0f, 1.0f);
    live_pool = ggml_reshape_2d(ctx0, ggml_repeat_4d(ctx0, live_pool, kpool, n_top_pool, n_tokens, 1), kpool*n_top_pool, n_tokens);
    // a tail cell is live unless it is the n_kv sentinel
    ggml_tensor * live_tail = ggml_cast(ctx0, inp_kpool->tail_idxs, GGML_TYPE_F32);
    live_tail = ggml_clamp(ctx0, ggml_scale_bias(ctx0, live_tail, -1.0f, (float) n_kv), 0.0f, 1.0f);
    ggml_tensor * live = ggml_concat(ctx0, live_pool, live_tail, 0); // [n_sel, n_tokens]

    // dump rows n_kv + slot as a cumulative sum: the meta backend cannot split an arange, which has no source
    ggml_tensor * dump  = ggml_scale_bias(ctx0, ggml_cumsum(ctx0, ggml_fill(ctx0, live, 1.0f)), 1.0f, (float) (n_kv - 1));
    ggml_tensor * idx_f = ggml_cast(ctx0, sel_idx, GGML_TYPE_F32);
    idx_f   = ggml_add(ctx0, ggml_mul(ctx0, ggml_sub(ctx0, idx_f, dump), live), dump);
    sel_idx = ggml_cast(ctx0, idx_f, GGML_TYPE_I32);

    ggml_tensor * sel = ggml_set_rows(ctx0, mask_all, zeros, ggml_reshape_3d(ctx0, sel_idx, n_sel, n_tokens, 1));

    sel = ggml_view_2d(ctx0, sel, n_kv, n_tokens, sel->nb[2], 0);
    sel = ggml_cont(ctx0, sel);
    cb(sel, "indexer_sel", il);

    return sel;
}

// Dense GQA self-attention over the cells that the QSA mask keeps.
ggml_tensor * llama_model_qwen4exp::graph::build_attn_qsa(
        llm_graph_input_attn_kv * inp,
        ggml_tensor *             q_cur,
        ggml_tensor *             k_cur,
        ggml_tensor *             v_cur,
        ggml_tensor *             sel,
        ggml_tensor *             sel_rows,
        int64_t                   n_sel,
        float                     kq_scale,
        int                       il) {
    // rotate q/k/v before they reach a quantized cache, as the dense path does. the indexer
    // has already scored with its own query in build_qsa_sel, so the selection is unaffected.
    if (inp->self_k_rot[il]) {
        q_cur = llama_mul_mat_hadamard(ctx0, q_cur, inp->self_k_rot[il]);
        k_cur = llama_mul_mat_hadamard(ctx0, k_cur, inp->self_k_rot[il]);
    }

    if (inp->self_v_rot[il]) {
        v_cur = llama_mul_mat_hadamard(ctx0, v_cur, inp->self_v_rot[il]);
    }

    // these nodes are added to the graph together so that they are not reordered
    // by doing so, the number of splits in the graph is reduced
    // expand k later to enable rope fusion which directly writes into k-v cache
    ggml_build_forward_expand(gf, q_cur);
    ggml_build_forward_expand(gf, v_cur);
    ggml_build_forward_expand(gf, k_cur);

    const auto * mctx_cur = inp->mctx;

    // store to KV cache
    {
        const auto & k_idxs = inp->get_k_idxs();
        const auto & v_idxs = inp->get_v_idxs();

        ggml_build_forward_expand(gf, mctx_cur->cpy_k(ctx0, k_cur, k_idxs, il));
        ggml_build_forward_expand(gf, mctx_cur->cpy_v(ctx0, v_cur, v_idxs, il));
    }

    // per-token lists name cells of the whole cache with kv_view_all (llm_graph_input_kpool::graph_n_kv)
    const bool view_all = sel_rows != nullptr && cparams.kv_view_all && sel->ne[1] == sel_rows->ne[1];

    ggml_tensor * q = q_cur;
    ggml_tensor * k = view_all ? mctx_cur->get_k_all(ctx0, il) : mctx_cur->get_k(ctx0, il);
    ggml_tensor * v = view_all ? mctx_cur->get_v_all(ctx0, il) : mctx_cur->get_v(ctx0, il);

    ggml_tensor * cur = nullptr;
    if (sel_rows) {
        // one slice per group of tokens over the group's list of cells, K/V are shared by the slices
        const int64_t n_group  = sel->ne[1]/sel_rows->ne[1];
        const int64_t n_tokens = q->ne[2];
        GGML_ASSERT(k->ne[3] == 1 && sel->ne[1] == n_group*sel_rows->ne[1]);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], n_group, 1, sel_rows->ne[1]);
        cb(sel, "kq_mask_qsa", il);

        // pad the queries to whole groups, the padding rows see no cells and are dropped
        // decode pads by 0 rows: every graph then has the nodes of the reserved prompt graph and reuses its allocation,
        // where a view of q in place of the pad would let q's memory be reused before the attention reads it
        q = ggml_pad(ctx0, q, 0, 0, n_group*sel_rows->ne[1] - n_tokens, 0);
        cb(q, "q_qsa", il);

        cur = build_attn_mha(q, k, v, nullptr, sel, sel_rows, nullptr, nullptr, 0, kq_scale, il);
        cur = ggml_view_2d(ctx0, cur, cur->ne[0], n_tokens, cur->nb[1], 0);
    } else {
        // the selection replaces the kq_mask: split it into the streams of the K view
        const int64_t n_stream = k->ne[3];
        GGML_ASSERT(sel->ne[0] == k->ne[2] && sel->ne[1] % n_stream == 0);
        sel = ggml_reshape_4d(ctx0, sel, sel->ne[0], sel->ne[1]/n_stream, 1, n_stream);
        cb(sel, "kq_mask_qsa", il);

        cur = build_attn_mha(q, k, v, nullptr, sel, nullptr, nullptr, nullptr, n_sel, kq_scale, il);
    }
    cb(cur, "kqv_out", il);

    // the rotation is its own inverse, so undo it on the value side of the output
    if (inp->self_v_rot[il]) {
        cur = llama_mul_mat_hadamard(ctx0, cur, inp->self_v_rot[il]);
    }

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn(
        llm_graph_input_attn_kv * inp,
        const llama_memory_hybrid_idx_context * mctx_hyb,
        llm_graph_input_kpool *   inp_kpool,
        ggml_tensor *             cur,
        ggml_tensor *             inp_pos,
        int                       il) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    // indexer reads the same block input as q/k/v; no cache or no ratio means dense
    const bool qsa = inp_kpool != nullptr && hparams.dsv4_compress_ratios[il] > 0;

    ggml_tensor * sel_rows = nullptr;
    ggml_tensor * sel = qsa ? build_qsa_sel(mctx_hyb, inp_kpool, cur, inp_pos, &sel_rows, il) : nullptr;

    // Qwen3Next uses a single Q projection that outputs query + gate
    ggml_tensor * Qcur_full = build_lora_mm(model.layers[il].wq, cur, model.layers[il].wq_s); // [ (n_embd_head * 2) * n_head, n_tokens ]
    cb(Qcur_full, "Qcur_full", il);

    ggml_tensor * Qcur = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head, 0);
    cb(Qcur, "Qcur_reshaped", il);

    Qcur = build_norm(Qcur, model.layers[il].attn_q_norm, nullptr, LLM_NORM_RMS, il);
    cb(Qcur, "Qcur_normed", il);

    ggml_tensor * Kcur = build_lora_mm(model.layers[il].wk, cur, model.layers[il].wk_s);
    cb(Kcur, "Kcur", il);

    ggml_tensor * Vcur = build_lora_mm(model.layers[il].wv, cur, model.layers[il].wv_s);
    cb(Vcur, "Vcur", il);

    Kcur = ggml_reshape_3d(ctx0, Kcur, n_embd_head, n_head_kv, n_tokens);
    Kcur = build_norm(Kcur, model.layers[il].attn_k_norm, nullptr, LLM_NORM_RMS, il);
    cb(Kcur, "Kcur_normed", il);

    // the gate rows stay in [q|gate]: the sigmoid reads them in place, and the gated product runs per head
    ggml_tensor * gate = ggml_view_3d(ctx0, Qcur_full, n_embd_head, n_head, n_tokens,
        ggml_element_size(Qcur_full) * n_embd_head * 2,
        ggml_element_size(Qcur_full) * n_embd_head * 2 * n_head,
        ggml_element_size(Qcur_full) * n_embd_head);
    cb(gate, "gate_reshaped", il);

    Vcur = ggml_reshape_3d(ctx0, Vcur, n_embd_head, n_head_kv, n_tokens);

    // Apply IMRoPE
    Qcur = build_rope(Qcur, inp_pos, il);
    Kcur = build_rope(Kcur, inp_pos, il);

    cb(Qcur, "Qcur", il);
    cb(Kcur, "Kcur", il);
    cb(Vcur, "Vcur", il);

    const float kq_scale = hparams.f_attention_scale == 0.0f ? 1.0f / sqrtf(float(n_embd_head)) : hparams.f_attention_scale;

    if (sel) {
        cur = build_attn_qsa(inp, Qcur, Kcur, Vcur, sel, sel_rows, inp_kpool->n_sel, kq_scale, il);
    } else {
        cur = build_attn(inp,
                    nullptr, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
    }
    cb(cur, "attn_pregate", il);

    ggml_tensor * gate_sigmoid = ggml_sigmoid(ctx0, gate);
    cb(gate_sigmoid, "gate_sigmoid", il);

    cur = ggml_mul(ctx0, ggml_reshape_3d(ctx0, cur, n_embd_head, n_head, n_tokens), gate_sigmoid);
    cur = ggml_reshape_2d(ctx0, cur, n_embd_head * n_head, n_tokens);
    cb(cur, "attn_gated", il);

    cur = build_lora_mm(model.layers[il].wo, cur, model.layers[il].wo_s);
    cb(cur, "attn_output", il);

    return cur;
}

ggml_tensor * llama_model_qwen4exp::graph::build_layer_attn_linear(
        llm_graph_input_rs * inp,
        ggml_tensor *        cur,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    // the seqs of a ragged ubatch have different lengths: the inputs keep all the tokens in one sequence axis (n_seqs_x)
    // and the deferred ops read the tokens of each seq from rec_idx (see ggml_gated_delta_net_deferred_ragged), while the
    // states stay one per seq (n_seqs)
    const bool    ragged       = ubatch.is_ragged();
    const int64_t d_inner      = hparams.ssm_d_inner;
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seqs_x     = ragged ? 1 : n_seqs;
    const int64_t head_k_dim   = hparams.ssm_d_state;
    const int64_t num_k_heads  = hparams.ssm_n_group;
    const int64_t num_v_heads  = hparams.ssm_dt_rank;
    const int64_t head_v_dim   = hparams.ssm_d_state;
    const int64_t n_seq_tokens = ragged ? ubatch.n_tokens : ubatch.n_seq_tokens;

    GGML_ASSERT(n_seqs != 0);
    GGML_ASSERT(ubatch.equal_seqs() || ragged);
    GGML_ASSERT(ubatch.n_tokens == n_seq_tokens * n_seqs_x);
    GGML_ASSERT(head_v_dim * num_v_heads == d_inner);
    GGML_ASSERT((!ragged || inp->rec_idx != nullptr) && "ragged ubatches need the deferred commit");

    auto qkvz = build_qkvz(cur, il);
    ggml_tensor * qkv_mixed = qkvz.first;
    ggml_tensor * z         = qkvz.second;

    ggml_tensor * beta  = nullptr;
    ggml_tensor * alpha = nullptr;
    if (model.layers[il].ssm_beta_alpha_cat) {
        // beta and alpha read the same input: one matmul, then the beta rows and the alpha rows
        ggml_tensor * ba = build_lora_mm(model.layers[il].ssm_beta_alpha_cat, cur);
        cb(ba, "beta_alpha", il);

        beta  = ggml_view_4d(ctx0, ba, 1, num_v_heads, n_seq_tokens, n_seqs_x,
                ggml_element_size(ba), ba->nb[1], ba->nb[1] * n_seq_tokens, 0);
        alpha = ggml_view_3d(ctx0, ba, num_v_heads, n_seq_tokens, n_seqs_x,
                ba->nb[1], ba->nb[1] * n_seq_tokens, ggml_row_size(ba->type, num_v_heads));
    } else {
        beta = build_lora_mm(model.layers[il].ssm_beta, cur, model.layers[il].ssm_beta_s);
        beta = ggml_reshape_4d(ctx0, beta, 1, num_v_heads, n_seq_tokens, n_seqs_x);

        alpha = build_lora_mm(model.layers[il].ssm_alpha, cur, model.layers[il].ssm_alpha_s);
        alpha = ggml_reshape_3d(ctx0, alpha, num_v_heads, n_seq_tokens, n_seqs_x);
    }
    cb(beta, "beta", il);
    cb(alpha, "alpha", il);

    // the deferred commit (on by default where every layer runs on Metal, LLAMA_GDN_DEFERRED=0/1 overrides it, see
    // llama_memory_recurrent) replays the accepted rows of a speculative verify instead of keeping a state snapshot per
    // row: the gdn op then activates the gates itself, and the conv op reads its window from the cell's input history and
    // applies the q/k l2 norms (see build_conv_deferred and build_recurrent_attn)
    const bool deferred = inp->rec_idx != nullptr;

    ggml_tensor * gate = alpha;
    if (!deferred) {
        beta = ggml_sigmoid(ctx0, beta);
        cb(beta, "beta_sigmoid", il);

        ggml_tensor * alpha_biased   = ggml_add(ctx0, alpha, model.layers[il].ssm_dt);
        ggml_tensor * alpha_softplus = ggml_softplus(ctx0, alpha_biased);
        cb(alpha_softplus, "a_softplus", il);

        gate = ggml_mul(ctx0, alpha_softplus, model.layers[il].ssm_a);  // -A_log.exp() * softplus
        cb(gate, "gate", il);
    }

    // a raw alpha from ssm_beta_alpha_cat is a strided view, which the deferred op reads as is
    gate = ggml_is_contiguous(gate)
        ? ggml_reshape_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs_x)
        : ggml_view_4d(ctx0, gate, 1, num_v_heads, n_seq_tokens, n_seqs_x,
                ggml_element_size(gate), gate->nb[1], gate->nb[2], 0);

    ggml_tensor * conv_states_all = mctx_cur->get_r_l(il);
    ggml_tensor * ssm_states_all  = mctx_cur->get_s_l(il);

    ggml_tensor * conv_kernel      = model.layers[il].ssm_conv1d;
    const int64_t conv_kernel_size = conv_kernel->ne[0];

    // the channels must match how load_arch_tensors sizes wqkv, not ssm_d_inner
    const int64_t conv_channels    = head_k_dim * num_k_heads * 2 + head_v_dim * num_v_heads;

    ggml_tensor * conv_qkv_mix = nullptr;
    ggml_tensor * state        = nullptr;

    if (deferred) {
        // a tree takes the tree layout of rec_idx: the conv op reads each token's window along its path
        GGML_ASSERT((!ubatch.is_tree() || inp->rec_idx->ne[0] > 3) && "tree verify needs the tree layout of the deferred commit");
        GGML_ASSERT(head_k_dim == head_v_dim);

        conv_qkv_mix = build_conv_deferred(inp, qkv_mixed, conv_kernel, 2 * num_k_heads, head_k_dim, hparams.f_norm_rms_eps, il);
    } else {
        ggml_tensor * conv_input = build_conv_state_at(inp, conv_states_all, qkv_mixed,
                conv_kernel_size - 1, conv_channels, il);

        state = build_rs(inp, ssm_states_all, hparams.n_embd_s(), n_seqs);

        // a tree (speculative verify) reads each token's window along its path, see ggml_ssm_conv_tree
        ggml_tensor * conv_output_proper = nullptr;
        if (ubatch.is_tree()) {
            std::vector<int32_t> steps(conv_kernel_size - 1);
            for (int64_t l = 0; l < conv_kernel_size - 1; ++l) {
                steps[l] = (int32_t) (conv_kernel_size - 1 - l);
            }
            conv_output_proper = ggml_ssm_conv_tree(ctx0, conv_input, conv_kernel, build_tree_cols(conv_kernel_size - 1, steps));
        } else {
            conv_output_proper = ggml_ssm_conv(ctx0, conv_input, conv_kernel);
        }
        cb(conv_output_proper, "conv_output_raw", il);

        conv_qkv_mix = ggml_silu(ctx0, conv_output_proper);
        cb(conv_qkv_mix, "conv_output_silu", il);
    }

    int64_t nb1_qkv = ggml_row_size(conv_qkv_mix->type, conv_channels);

    // Extract the convolved Q, K, V from conv_output
    ggml_tensor * q_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs_x,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            0);

    ggml_tensor * k_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_k_dim, num_k_heads, n_seq_tokens, n_seqs_x,
            ggml_row_size(conv_qkv_mix->type, head_k_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            head_k_dim * num_k_heads * ggml_element_size(conv_qkv_mix));

    ggml_tensor * v_conv = ggml_view_4d(ctx0, conv_qkv_mix, head_v_dim, num_v_heads, n_seq_tokens, n_seqs_x,
            ggml_row_size(conv_qkv_mix->type, head_v_dim),
            nb1_qkv,
            nb1_qkv * n_seq_tokens,
            ggml_row_size(conv_qkv_mix->type, 2 * head_k_dim * num_k_heads));

    cb(q_conv, "q_conv", il);
    cb(k_conv, "k_conv", il);
    cb(v_conv, "v_conv", il);


    const float eps_norm = hparams.f_norm_rms_eps;

    if (!deferred) {
        q_conv = build_gdn_l2_norm(ctx0, q_conv, eps_norm);
        k_conv = build_gdn_l2_norm(ctx0, k_conv, eps_norm);
    } else {
        // the base states of the cells, brought up to date by the op with their pending rows
        state = build_rs_ssm(inp, ssm_states_all, n_seqs);
    }

    state = ggml_reshape_4d(ctx0, state, head_v_dim, head_v_dim, num_v_heads, n_seqs);
    cb(state, "state_predelta", il);

    cb(q_conv, "q_conv_predelta", il);
    cb(k_conv, "k_conv_predelta", il);
    cb(v_conv, "v_conv_predelta", il);

    ggml_tensor * output = deferred
        ? build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il, model.layers[il].ssm_dt, model.layers[il].ssm_a)
        : build_recurrent_attn(inp, ssm_states_all, q_conv, k_conv, v_conv, gate, beta, state, il);

    ggml_tensor * z_2d = ggml_view_4d(ctx0, z, head_v_dim, num_v_heads, n_seq_tokens, n_seqs_x,
            ggml_row_size(z->type, head_v_dim), z->nb[1], z->nb[1] * n_seq_tokens, 0);

    // gated normalization, as self.norm(core_attn_out, z) in the reference
    ggml_tensor * attn_out_norm = build_norm_gated(output, model.layers[il].ssm_norm, z_2d, il);

    ggml_tensor * final_output = ggml_reshape_2d(ctx0, attn_out_norm, head_v_dim * num_v_heads, n_seq_tokens * n_seqs_x);
    cb(final_output, "final_output", il);

    cur = build_lora_mm(model.layers[il].ssm_out, final_output, model.layers[il].ssm_out_s);
    cb(cur, "linear_attn_out", il);

    return cur;
}

// a weight that the merged gate/up matrix below may stand for. That matrix is a plain tensor over the weight's bytes: it has
// no backend extra, and lookups keyed on the weight do not find it. So the loader must have kept the weight in the file
// layout (not repacked or split across devices: has_backend_layout(), and no extra, which CPU_REPACK, OpenCL and split
// buffers set), and the weight must carry no state of its own: no input rotation (hdmd), activation precision
// (prec_policy) or op_params (an FP8 input scale). -sm tensor is out too: a meta buffer hands out fake addresses and maps a
// tensor to its per-device parts by address, so the merged matrix would map to the gate weight's parts alone
static bool qwen4exp_shexp_weight_plain(const llm_graph_context & g, const llama_model & model, const ggml_tensor * w) {
    if (w->extra != nullptr || model.has_backend_layout(w) || model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        return false;
    }
    for (const int32_t p : w->op_params) {
        if (p != 0) {
            return false;
        }
    }
    if (g.hdmd && g.hdmd->rot.count(w) > 0) {
        return false;
    }
    if (g.prec_policy && (g.prec_policy->prec_src1.count(w) > 0 || g.prec_policy->prec_acc.count(w) > 0)) {
        return false;
    }
    return true;
}

// the shared expert's gate and up weights lie back to back in the GGUF (gate first, as the converter writes them): read as one
// [n_embd, 2*n_ff] matrix over the same bytes, they take one matmul instead of two. null when they are not adjacent or not
// plain (qwen4exp_shexp_weight_plain)
static ggml_tensor * qwen4exp_shexp_gate_up(const llm_graph_context & g, const llama_model & model, ggml_context * ctx,
        const ggml_tensor * gate, const ggml_tensor * up) {
    if (!gate || !up || gate->type != up->type || !ggml_are_same_shape(gate, up) || gate->ne[2] != 1 || gate->ne[3] != 1 ||
        !ggml_is_contiguous(gate) || !ggml_is_contiguous(up) || gate->buffer == nullptr || gate->buffer != up->buffer ||
        gate->view_src || up->view_src || (const char *) up->data != (const char *) gate->data + ggml_nbytes(gate) ||
        !qwen4exp_shexp_weight_plain(g, model, gate) || !qwen4exp_shexp_weight_plain(g, model, up)) {
        return nullptr;
    }

    ggml_tensor * gate_up = ggml_new_tensor_2d(ctx, gate->type, gate->ne[0], 2*gate->ne[1]);
    gate_up->data   = gate->data;
    gate_up->buffer = gate->buffer;
    ggml_format_name(gate_up, "%s+up", gate->name);

    return gate_up;
}

// an I32 input whose elements all hold one value
class llm_graph_input_qwen4exp_const_i32 : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_const_i32(int32_t value) : value(value) {}
    virtual ~llm_graph_input_qwen4exp_const_i32() = default;

    void set_input(const llama_ubatch * ubatch) override {
        GGML_UNUSED(ubatch);
        data.assign(ggml_nelements(t), value);
        ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
    }

    bool can_reuse(const llm_graph_params & params) override {
        return t->ne[1] == params.ubatch.n_tokens;
    }

    ggml_tensor * t = nullptr; // I32 [1, n_tokens]

    const int32_t value;

    std::vector<int32_t> data;
};

ggml_tensor * llama_model_qwen4exp::graph::build_layer_ffn(ggml_tensor * cur, const int il) {
    if (model.layers[il].ffn_gate_inp == nullptr) {
        cur = build_ffn(cur,
            model.layers[il].ffn_up,   NULL, model.layers[il].ffn_up_s,
            model.layers[il].ffn_gate, NULL, model.layers[il].ffn_gate_s,
            model.layers[il].ffn_down, NULL, model.layers[il].ffn_down_s,
            NULL,
            LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);
        return cur;
    }

    const auto & layer = model.layers[il];

    // the shared expert as one more selected expert of every token (Splash runs it the same way): it is the last expert
    // slot of the routed weights (load_shexp_slots), so the routed passes compute it and no shared expert mat-muls run.
    // LLAMA_SHEXP_SLOT=0 keeps the separate mat-muls. An eval callback (imatrix) collects per weight and per expert: the
    // slot would count the shared expert's activations as an extra expert of the routed weights, so it keeps them apart
    const bool shexp_slot = qwen4exp_shexp_slot_enabled() && layer.ffn_shexp_slot && layer.ffn_up_shexp &&
        moe_cache == nullptr && cparams.cb_eval == nullptr && (!loras || loras->empty()) && !layer.ffn_up_exps_s && !layer.ffn_gate_exps_s && !layer.ffn_down_exps_s &&
        !layer.ffn_up_shexp_s && !layer.ffn_gate_shexp_s && !layer.ffn_down_shexp_s &&
        hparams.swiglu_clamp_shexp[il] <= 1e-6f && hparams.swiglu_clamp_exp[il] <= 1e-6f;

    // otherwise a shared expert of another type than the routed experts' (UD-Q4_K_M: q8_0 vs q4_K/q5_K/iq4_xs) runs in
    // the routed passes too, read in its own type (ggml_mul_mat_id_x, cparams.fused_moe_x: the Metal expert tiles of
    // 5-256 tokens). Qwen4-35B-A3B UD-Q4_K_M, M5 Ultra, DFlash2 8-row verify at 16k: see the commit
    const bool moe_x = !shexp_slot && cparams.fused_moe_x && layer.ffn_up_shexp && layer.ffn_gate_shexp &&
        layer.ffn_down_shexp && layer.ffn_up_exps && layer.ffn_gate_exps && layer.ffn_down_exps && !layer.ffn_gate_up_exps &&
        layer.ffn_up_exps->ne[2] == n_expert + 1 && layer.ffn_gate_exps->ne[2] == n_expert + 1 &&
        layer.ffn_down_exps->ne[2] == n_expert + 1 && moe_cache == nullptr && (!loras || loras->empty()) &&
        !layer.ffn_up_exps_s && !layer.ffn_gate_exps_s && !layer.ffn_down_exps_s &&
        !layer.ffn_up_shexp_s && !layer.ffn_gate_shexp_s && !layer.ffn_down_shexp_s &&
        hparams.swiglu_clamp_shexp[il] <= 1e-6f && hparams.swiglu_clamp_exp[il] <= 1e-6f &&
        cur->ne[1] >= 5 && cur->ne[1] <= 256;

    if ((shexp_slot || moe_x) && shexp_ids == nullptr) {
        auto inp = std::make_unique<llm_graph_input_qwen4exp_const_i32>((int32_t) n_expert);
        inp->t = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, 1, n_tokens);
        ggml_set_input(inp->t);
        ggml_set_name(inp->t, "shexp_ids");
        shexp_ids = inp->t;
        res->add_input(std::move(inp));
    }

    // the last layer may run on the output tokens only: the first ids, all equal. in the graph before the routing, so that
    // the concat of build_moe_ffn follows the routing nodes directly
    ggml_tensor * extra_ids = shexp_slot || moe_x ?
        ggml_view_2d(ctx0, shexp_ids, 1, cur->ne[1], shexp_ids->nb[1], 0) : nullptr;
    if (extra_ids) {
        ggml_build_forward_expand(gf, extra_ids);
    }

    // set by build_moe_ffn when the routed passes compute the shared expert (shexp_slot)
    ggml_tensor * shexp_out = nullptr;

    // shared experts, as in the Qwen3Next reference
    auto build_shared = [&]() {
        // scales, a clamp and LoRA deltas apply per weight, and an eval callback names the weights a matmul reads (imatrix
        // collects per weight): these keep the two weights
        ggml_tensor * gate_up = !shexp_out && !layer.ffn_up_shexp_s && !layer.ffn_gate_shexp_s && (!loras || loras->empty()) &&
            cparams.cb_eval == nullptr && hparams.swiglu_clamp_shexp[il] <= 1e-6f ?
            qwen4exp_shexp_gate_up(*this, model, ctx0, layer.ffn_gate_shexp, layer.ffn_up_shexp) : nullptr;

        ggml_tensor * ffn_shexp = shexp_out;
        if (ffn_shexp) {
            // computed by the routed passes
        } else if (gate_up) {
            ffn_shexp = build_lora_mm(gate_up, cur);
            cb(ffn_shexp, "ffn_gate_up_shexp", il);
            ffn_shexp = ggml_swiglu(ctx0, ffn_shexp);
            cb(ffn_shexp, "ffn_swiglu", il);
            ffn_shexp = build_lora_mm(layer.ffn_down_shexp, ffn_shexp, layer.ffn_down_shexp_s);
        } else {
            ffn_shexp = build_ffn(cur,
                layer.ffn_up_shexp, NULL, layer.ffn_up_shexp_s,
                layer.ffn_gate_shexp, NULL, layer.ffn_gate_shexp_s,
                layer.ffn_down_shexp, NULL, layer.ffn_down_shexp_s,
                NULL,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        }
        cb(ffn_shexp, "ffn_shexp", il);

        // shared expert has its own sigmoided gate (ffn_gate_inp_shexp, one value per token)
        ggml_tensor * shared_gate = build_lora_mm(layer.ffn_gate_inp_shexp, cur);
        cb(shared_gate, "shared_expert_gate", il);

        shared_gate = ggml_sigmoid(ctx0, shared_gate);
        cb(shared_gate, "shared_expert_gate_sigmoid", il);

        ffn_shexp = ggml_mul(ctx0, ffn_shexp, shared_gate);
        cb(ffn_shexp, "ffn_shexp_gated", il);
        return ffn_shexp;
    };

    // the MoE cache (Hexagon) may overlap the shared expert with the routed experts' uploads; it excludes shexp_slot
    const bool has_shared = layer.ffn_up_shexp != nullptr;
    ggml_tensor * shared = has_shared && cur->ne[1] == 1 && moe_cache && moe_cache->can_overlap(il) ? build_shared() : nullptr;

    if (moe_x) {
        moe_x_id = (int32_t) n_expert;
        moe_x_il = il;
        this->moe_x[0] = { layer.ffn_gate_exps, layer.ffn_gate_shexp };
        this->moe_x[1] = { layer.ffn_up_exps,   layer.ffn_up_shexp   };
        this->moe_x[2] = { layer.ffn_down_exps, layer.ffn_down_shexp };
    }

    ggml_tensor * moe_out =
        build_moe_ffn(cur,
            layer.ffn_gate_inp,
            layer.ffn_up_exps,
            layer.ffn_gate_exps,
            layer.ffn_down_exps,
            nullptr,
            n_expert, n_expert_used,
            LLM_FFN_SILU, true,
            hparams.expert_weights_scale,
            LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX, il,
            nullptr, layer.ffn_gate_up_exps,
            layer.ffn_up_exps_s,
            layer.ffn_gate_exps_s,
            layer.ffn_down_exps_s,
            nullptr, nullptr, 1e-5f, shared,
            extra_ids,
            shexp_slot || moe_x ? &shexp_out : nullptr);
    cb(moe_out, "ffn_moe_out", il);

    moe_x_id = -1;
    moe_x_il = -1;
    for (auto & x : this->moe_x) {
        x = {};
    }

    if (has_shared) {
        cur = ggml_add(ctx0, moe_out, shared ? shared : build_shared());
        cb(cur, "ffn_out", il);
    } else {
        cur = moe_out;
    }

    return cur;
}

// PLE n-gram hash embedding: each token gathers ple_n_heads rows of a shared table.
//   mixed_n = (t[p]*m[0]) ^ ... ^ (t[p-n+1]*m[n-1]);  row = mixed_n % vocab[h] + offset[h]
// The hash runs host-side because ggml has no int64 and no xor. EOS resets the window.

class llm_graph_input_qwen4exp_ple : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple(const llama_model & model,
                        const llama_kv_cache_context * mctx) : model(model), mctx(mctx) {}
    virtual ~llm_graph_input_qwen4exp_ple() = default;

    void set_input(const llama_ubatch * ubatch) override;

    bool can_reuse(const llm_graph_params & params) override {
        mctx = static_cast<const llama_memory_hybrid_idx_context *>(params.mctx)->get_attn();
        return rows->ne[0] == (int64_t) model.hparams.ple_n_heads * params.ubatch.n_tokens;
    }

    ggml_tensor * rows = nullptr;   // I32 [ple_n_heads * n_tokens]

    // the tree on the device (llama_ubatch::tree_dev): the graph hashes the n-grams along the device's tree
    ggml_tensor * hist = nullptr;   // I32 [ple_ngram_size - 1] the root's predecessors, oldest first (< 0: missing)
    ggml_tensor * hp   = nullptr;   // I32 the hash parameters, see ggml_ngram_hash

    const llama_model & model;

    // the predecessor tokens live in the attention KV cells (ext.tok)
    const llama_kv_cache_context * mctx;

    // scratch, reused across set_input() calls
    std::vector<llama_token> prev;
};

void llm_graph_input_qwen4exp_ple::set_input(const llama_ubatch * ubatch) {
    const auto & hparams = model.hparams;

    // an image arrives as an embd batch, so ubatch->token is null, but every position still needs a row for ggml_get_rows
    // stand in the image token id that the reference hashes, or EOS if the file has no such key
    // gemma3n and gemma4 do the same with a hardcoded row 0 of per_layer_token_embd.
    const llama_token img_tok = hparams.ple_image_token_id != 0
        ? (llama_token) hparams.ple_image_token_id
        : (llama_token) hparams.ple_eos_token_id;
    auto tok_of = [&](int64_t k) -> llama_token {
        const bool is_embd = !ubatch->token || (ubatch->is_mixed() && ubatch->type[k]);
        return is_embd ? img_tok : ubatch->token[k];
    };

    const int64_t n_tokens = ubatch->n_tokens;
    const int64_t n_gram   = hparams.ple_ngram_size;
    const int64_t n_heads  = hparams.ple_n_heads;
    const int64_t per_gram = hparams.ple_heads_per_ngram;
    const int64_t eos      = hparams.ple_eos_token_id;
    const int64_t n_prev   = n_gram - 1;

    std::vector<int32_t> idx(n_heads * n_tokens);

    GGML_ASSERT(mctx != nullptr);

    for (int64_t i = 0; i < n_tokens; ++i) {
        // the preceding tokens would be ambiguous, see get_prev_tokens()
        GGML_ASSERT(ubatch->n_seq_id[i] == 1 && "PLE n-gram embeddings do not support tokens shared by multiple sequences");
    }

    // predecessors come from the KV cells (ext.tok); apply_ubatch() already stored this ubatch, so its own tokens count too
    mctx->get_prev_tokens(*ubatch, n_prev, prev);

    if (hist != nullptr) {
        // the tree on the device: the root's predecessors and the hash parameters, the graph does the rest
        GGML_ASSERT(ubatch->tree_dev && ggml_nelements(hist) == n_prev);
        std::vector<int32_t> h(n_prev);
        for (int64_t k = 0; k < n_prev; ++k) {
            h[k] = prev[k];
        }
        ggml_backend_tensor_set(hist, h.data(), 0, n_prev*sizeof(int32_t));

        std::vector<int32_t> p(2*n_gram + 2*n_heads);
        for (int64_t j = 0; j < n_gram; ++j) {
            const uint64_t m = (uint64_t) hparams.ple_layer_multipliers[j];
            p[2*j + 0] = (int32_t) (uint32_t) (m & 0xffffffffu);
            p[2*j + 1] = (int32_t) (uint32_t) (m >> 32);
        }
        for (int64_t h_i = 0; h_i < n_heads; ++h_i) {
            p[2*n_gram + h_i]           = (int32_t) hparams.ple_head_vocab_sizes[h_i];
            p[2*n_gram + n_heads + h_i] = (int32_t) hparams.ple_head_offsets[h_i];
        }
        ggml_backend_tensor_set(hp, p.data(), 0, p.size()*sizeof(int32_t));
        return;
    }

    // a tree (speculative verify) shares positions between siblings: walk each token's path instead, and past the root
    // of the tree take the root's predecessors (the cells before the ubatch, which the position lookup gets right)
    if (ubatch->is_tree() && n_prev > 0) {
        std::vector<llama_token> tp(n_tokens*n_prev);
        for (int64_t i = 0; i < n_tokens; ++i) {
            int64_t e    = i;  // the token reached so far, -1 once past the root
            int64_t root = -1;
            int64_t k    = 0;  // steps past the root
            for (int64_t s = 1; s <= n_prev; ++s) {
                llama_token t;
                if (e >= 0 && ubatch->tree_parent[e] >= 0) {
                    e = ubatch->tree_parent[e];
                    t = tok_of(e);
                } else {
                    if (e >= 0) {
                        root = e;
                        e    = -1;
                    }
                    ++k;
                    t = prev[root*n_prev + (n_prev - k)];
                }
                tp[i*n_prev + (n_prev - s)] = t;
            }
        }
        prev = std::move(tp);
    }

    for (int64_t i = 0; i < n_tokens; ++i) {
        // an EOS in the window resets everything at or before it
        // a missing predecessor (before the sequence start, or no cached cell) reads as EOS
        // the EOS of the token itself does not cut its own context, as in the reference
        std::vector<int64_t> ctx(n_gram);
        ctx[0] = tok_of(i);
        bool cut = false;
        for (int64_t s = 1; s < n_gram; ++s) {
            // predecessor s positions back; prev[] is oldest-first, missing entries are LLAMA_TOKEN_NULL
            const llama_token t = cut ? LLAMA_TOKEN_NULL : prev[i*n_prev + (n_prev - s)];
            cut = cut || t < 0 || t == eos;
            ctx[s] = cut ? eos : t;
        }

        for (int64_t n = 2; n <= n_gram; ++n) {
            uint64_t mixed = (uint64_t) ctx[0] * hparams.ple_layer_multipliers[0];
            for (int64_t j = 1; j < n; ++j) {
                mixed ^= (uint64_t) ctx[j] * hparams.ple_layer_multipliers[j];
            }
            const int64_t base = (n - 2) * per_gram;
            for (int64_t g = 0; g < per_gram; ++g) {
                const int64_t h_i = base + g;
                idx[i * n_heads + h_i] =
                    (int32_t) (mixed % hparams.ple_head_vocab_sizes[h_i] + hparams.ple_head_offsets[h_i]);
            }
        }
    }

    {
        ggml_tensor * ple = model.per_layer_tok_embd;

        const bool prefetch = model.can_prefetch.count(ple);
        if (prefetch) {
            llama_prefetch_rows(ple, idx.data(), idx.size());
        }
    }

    ggml_backend_tensor_set(rows, idx.data(), 0, idx.size()*ggml_element_size(rows));
}

// Read a conv history out of its own recurrent row and write the new tail back.
// The shared build_conv_state cannot do this: qwen4exp has two such rows per layer.
ggml_tensor * llama_model_qwen4exp::graph::build_conv_state_at(
        llm_graph_input_rs * inp,
        ggml_tensor *        conv_states_all,
        ggml_tensor *        x,
        int64_t              state_cols,
        int64_t              channels,
        int                  il) {
    const int64_t n_seqs    = ubatch.n_seqs;
    const int64_t row_total = conv_states_all->ne[0];

    // the row is exactly this convolution's state, so the gather is reused as a whole
    GGML_ASSERT(state_cols * channels == row_total);

    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, row_total, n_seqs)).first;
    }
    ggml_tensor * rows = it->second;

    ggml_tensor * state = ggml_reshape_3d(ctx0, rows, state_cols, channels, n_seqs);
    cb(state, "conv_state_at", il);

    ggml_tensor * conv_input = ggml_concat(ctx0, state, ggml_transpose(ctx0, x), 0);

    build_conv_state_store(inp, conv_states_all, conv_input, state_cols, 0);

    return conv_input;
}

ggml_tensor * llama_model_qwen4exp::graph::build_inp_ple(
        const llama_memory_hybrid_idx_context * mctx_hyb) {
    const int64_t n_heads = hparams.ple_n_heads;

    // the attention cells see every ubatch regardless of the layer types
    auto ple_inp = std::make_unique<llm_graph_input_qwen4exp_ple>(model, mctx_hyb->get_attn());

    ple_inp->rows = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_heads * n_tokens);
    ggml_set_input(ple_inp->rows);
    ggml_tensor * rows  = ple_inp->rows;
    ggml_tensor * table = model.per_layer_tok_embd;

    if (ubatch.tree_dev && !(llama_tree_dev_off() & 32)) {
        // the tree on the device: each token's window along its path in the device's tree, past the root the root's
        // predecessors, hashed there; the rows are gathered from the device's view of the table
        const int64_t n_gram = hparams.ple_ngram_size;
        GGML_ASSERT(ple_embd_tree != nullptr && n_gram >= 2);
        ple_inp->hist = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_gram - 1);
        ple_inp->hp   = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, 2*n_gram + 2*n_heads);
        ggml_set_input(ple_inp->hist);
        ggml_set_input(ple_inp->hp);
        ggml_tensor * win = ggml_tree_walk(ctx0, build_tree_plane(1), build_tree_plane(0), ple_inp->hist, nullptr, nullptr,
                0, 1, (int32_t) n_gram, 0, 0, -1, 0, 0, 0, 0, 0, 0, 0);
        cb(win, "ple_win_tree", -1);
        rows = ggml_ngram_hash(ctx0, win, ple_inp->hp, (int32_t) hparams.ple_heads_per_ngram, (int32_t) hparams.ple_eos_token_id);
        rows = ggml_reshape_1d(ctx0, rows, n_heads * n_tokens);
        cb(rows, "ple_rows_tree", -1);
        table = ple_embd_tree;
    }
    res->add_input(std::move(ple_inp));

    // gather then flatten the heads: get_rows lays the head dimension out slowest, as the reference does
    ggml_tensor * emb = ggml_get_rows(ctx0, table, rows);
    emb = ggml_reshape_2d(ctx0, emb, hparams.ple_head_dim * n_heads, n_tokens);
    cb(emb, "ple_embd", -1);

    return emb;
}

ggml_tensor * llama_model_qwen4exp::graph::build_ple(
        llm_graph_input_rs * inp,
        ggml_tensor *        emb,
        ggml_tensor *        hidden,
        int                  il) {
    const int64_t hc      = hparams.dsv4_hc_mult;
    const int64_t hc_dim  = hc * n_embd;

    ggml_tensor * key   = build_lora_mm(model.layers[il].ple_key,   emb);
    ggml_tensor * value = build_lora_mm(model.layers[il].ple_value, emb);

    // both norms group over one hc stream, with a [n_embd, hc] weight
    auto grouped_norm = [&](ggml_tensor * x, ggml_tensor * w) {
        ggml_tensor * t = ggml_reshape_3d(ctx0, x, n_embd, hc, n_tokens);
        return ggml_mul(ctx0, ggml_rms_norm(ctx0, t, hparams.f_norm_rms_eps), w);
    };

    key = grouped_norm(key, model.layers[il].ple_norm_key);
    ggml_tensor * query = grouped_norm(hidden, model.layers[il].ple_norm_query);

    // per-stream dot product, then a signed square root before the sigmoid
    ggml_tensor * s = ggml_sum_rows(ctx0, ggml_mul(ctx0, key, query));
    s = ggml_scale(ctx0, s, 1.0f / sqrtf((float) n_embd));

    ggml_tensor * mag  = ggml_sqrt(ctx0, ggml_clamp(ctx0, ggml_abs(ctx0, s), 1e-6f, INFINITY));
    ggml_tensor * gate = ggml_sigmoid(ctx0, ggml_mul(ctx0, ggml_sgn(ctx0, s), mag));
    cb(gate, "ple_gate", il);

    // [n_embd, 1, T] value broadcast across the hc streams, scaled by the gate
    ggml_tensor * v3 = ggml_reshape_3d(ctx0, value, n_embd, 1, n_tokens);
    v3 = ggml_repeat_4d(ctx0, v3, n_embd, hc, n_tokens, 1);

    ggml_tensor * gated = ggml_mul(ctx0, v3, gate);
    cb(gated, "ple_gated_value", il);

    ggml_tensor * normalized = grouped_norm(
            ggml_reshape_2d(ctx0, gated, hc_dim, n_tokens),
            model.layers[il].ple_norm_conv);
    normalized = ggml_reshape_2d(ctx0, normalized, hc_dim, n_tokens);

    // depthwise causal conv, dilated by the n-gram size, as a sum of shifted copies
    // ggml_conv_1d_dw is documented as unreliable:
    //   out[c, t] = sum_k w[k, c] * x[c, t - (K-1-k)*dilation]
    // The history of the earlier ubatches is prepended, so a chunked prefill matches a single-shot one.
    const int64_t kern = hparams.ple_conv_kernel;
    const int64_t dil  = hparams.ple_ngram_size;
    const int64_t hist = (kern - 1) * dil;

    // the conv history is per sequence, so the input carries the sequence axis too
    const int64_t n_seqs       = ubatch.n_seqs;
    const int64_t n_seq_tokens = ubatch.n_seq_tokens;

    // the kernel in f32: a bf16 or f16 one makes the CPU mat-mul round the im2col rows to its type as well (Qwen4-35B-A3B
    // Q4_K_M, bf16 kernel: mean KLD 0.012 against the f32 taps of the graph before upstream #33380)
    ggml_tensor * w = model.layers[il].ple_conv1d;
    if (w->type != GGML_TYPE_F32) {
        w = ggml_cast(ctx0, w, GGML_TYPE_F32);
    }

    ggml_tensor * conv_out = nullptr;
    if (ubatch.is_ragged()) {
        // seqs of different lengths: one column table of all the seqs (see build_ple_conv_ragged)
        conv_out = build_ple_conv_ragged(inp, normalized, hist, kern, dil, il);
    } else {
        // [hist + n_seq_tokens, hc_dim, n_seqs], tokens on ne[0]
        ggml_tensor * padded = build_conv_state_at(inp, inp->mctx->get_p_l(il),
                ggml_reshape_3d(ctx0, normalized, hc_dim, n_seq_tokens, n_seqs),
                hist, hc_dim, il);

        if (ubatch.is_tree()) {
            // a tree (speculative verify): tap k reads the column (kern - 1 - k)*dil tokens back along the token's path
            std::vector<int32_t> steps(kern - 1);
            for (int64_t k = 0; k < kern - 1; ++k) {
                steps[k] = (int32_t) ((kern - 1 - k)*dil);
            }
            // the conv takes F32 taps; the file may keep them in F16/BF16 for the mul_mat
            ggml_tensor * w2 = ggml_reshape_2d(ctx0, w, kern, hc_dim);
            if (w2->type != GGML_TYPE_F32) {
                w2 = ggml_cast(ctx0, w2, GGML_TYPE_F32);
            }
            conv_out = ggml_ssm_conv_tree(ctx0, padded, w2, build_tree_cols(hist, steps));
        } else {
            ggml_tensor * padded2 = ggml_reshape_3d(ctx0, padded, padded->ne[0], 1, hc_dim * n_seqs);
            ggml_tensor * kshape = ggml_new_tensor_2d(ctx0, GGML_TYPE_F32, kern, 1);
            ggml_tensor * im = ggml_im2col(ctx0, kshape, padded2, 1, 0, 0, 0, dil, 0, false, GGML_TYPE_F32);
            ggml_tensor * x = ggml_reshape_4d(ctx0, im, kern, n_seq_tokens, hc_dim, n_seqs);
            ggml_tensor * y = ggml_mul_mat(ctx0, w, x);
            y = ggml_cont(ctx0, ggml_permute(ctx0, y, 2, 1, 0, 3));
            conv_out = ggml_reshape_3d(ctx0, y, hc_dim, n_seq_tokens, n_seqs);
        }
    }

    conv_out = ggml_silu(ctx0, conv_out);
    conv_out = ggml_reshape_3d(ctx0, conv_out, n_embd, hc, n_tokens);
    cb(conv_out, "ple_conv_out", il);

    return ggml_add(ctx0, hidden, ggml_add(ctx0, gated, conv_out));
}

// the column tables of the ragged PLE conv (see build_ple_conv_ragged): the conv reads one table whose columns are the
// hist state columns of each seq, then the new tokens
//   win  : I32 [kern - 1, n_tokens] the columns of the taps 0 .. kern-2 of each token (ggml_ssm_conv_tree)
//   tail : I32 [n_tail*n_seqs]     the last n_tail = K + hist - 1 columns of each seq, the source of its rollback windows
// a ubatch of trees (a tree per seq, speculative verify) reads the taps along each token's path, and the window after
// each token is the hist columns of its path that end at it, for rollback slot n_tok - 1 - t of its seq:
//   widx : I32 [hist*n_tokens]     the window columns of each token, oldest first
//   wdst : I32 [n_tokens]          its row in the conv states from the head cell, slot*size + seq
class llm_graph_input_qwen4exp_ple_ragged : public llm_graph_input_i {
public:
    llm_graph_input_qwen4exp_ple_ragged(int64_t hist, int64_t kern, int64_t dil, int64_t K, bool tree, int64_t size) :
        hist(hist), kern(kern), dil(dil), K(K), tree(tree), size(size) {}
    virtual ~llm_graph_input_qwen4exp_ple_ragged() = default;

    void set_input(const llama_ubatch * ubatch) override {
        GGML_ASSERT(ubatch->is_ragged() && ubatch->is_tree() == tree);

        const int64_t n_seqs   = ubatch->n_seqs;
        const int64_t n_tokens = ubatch->n_tokens;
        const int64_t n_hist   = hist*n_seqs; // the state columns, before the tokens
        const int64_t n_tail   = K + hist - 1;

        GGML_ASSERT(win->ne[1] == n_tokens);
        GGML_ASSERT(tree ? widx->ne[0] == hist*n_tokens && wdst->ne[0] == n_tokens : tail->ne[0] == n_tail*n_seqs);

        // the table column of padded column q of seq s (its hist state columns, then its tokens). a column before the
        // state is never read: it only fills the windows of rollbacks that the memory does not allow (k >= n_tok)
        auto col = [&](int64_t s, int64_t q) -> int32_t {
            if (q < hist) {
                return (int32_t) (s*hist + std::max<int64_t>(q, 0));
            }
            return (int32_t) (n_hist + ubatch->seq_off[s] + (q - hist));
        };

        // one step back from padded column q of seq s, along the path of a tree: a token's parent, past the root the last
        // state column, then the columns before it
        auto back = [&](int64_t s, int64_t q) -> int64_t {
            if (q < hist) {
                return q - 1;
            }
            const int64_t t0 = ubatch->seq_off[s];
            const int32_t p  = ubatch->tree_parent[t0 + q - hist];
            GGML_ASSERT(p < 0 || (p >= t0 && p < ubatch->seq_off[s + 1]));
            return p >= 0 ? hist + (p - t0) : hist - 1;
        };

        std::vector<int32_t> w((kern - 1)*n_tokens);
        std::vector<int32_t> t(tree ? 0 : n_tail*n_seqs);
        std::vector<int32_t> wi(tree ? hist*n_tokens : 0);
        std::vector<int32_t> wd(tree ? n_tokens : 0);
        for (int64_t s = 0; s < n_seqs; ++s) {
            const int64_t t0 = ubatch->seq_off[s];
            const int64_t nt = ubatch->seq_off[s + 1] - t0;
            for (int64_t p = 0; p < nt; ++p) {
                for (int64_t l = 0; l < kern - 1; ++l) {
                    const int64_t steps = (kern - 1 - l)*dil;
                    int64_t q = hist + p - steps;
                    if (tree) {
                        q = hist + p;
                        for (int64_t j = 0; j < steps; ++j) {
                            q = back(s, q);
                        }
                    }
                    w[(t0 + p)*(kern - 1) + l] = col(s, q);
                }
                if (tree) {
                    GGML_ASSERT(nt <= K && "tree verify: a rollback slot per token");
                    int64_t q = hist + p;
                    for (int64_t j = hist - 1; j >= 0; --j) {
                        wi[(t0 + p)*hist + j] = col(s, q);
                        q = back(s, q);
                    }
                    wd[t0 + p] = (int32_t) ((nt - 1 - p)*size + s);
                }
            }
            if (!tree) {
                for (int64_t i = 0; i < n_tail; ++i) {
                    t[s*n_tail + i] = col(s, hist + nt - n_tail + i);
                }
            }
        }

        ggml_backend_tensor_set(win, w.data(), 0, ggml_nbytes(win));
        if (tree) {
            ggml_backend_tensor_set(widx, wi.data(), 0, ggml_nbytes(widx));
            ggml_backend_tensor_set(wdst, wd.data(), 0, ggml_nbytes(wdst));
        } else {
            ggml_backend_tensor_set(tail, t.data(), 0, ggml_nbytes(tail));
        }
    }

    bool can_reuse(const llm_graph_params & params) override {
        if (!params.ubatch.is_ragged() || params.ubatch.is_tree() != tree || win->ne[1] != (int64_t) params.ubatch.n_tokens) {
            return false;
        }
        return tree ? widx->ne[0] == hist*(int64_t) params.ubatch.n_tokens :
            tail->ne[0] == (K + hist - 1)*(int64_t) params.ubatch.n_seqs;
    }

    ggml_tensor * win  = nullptr;
    ggml_tensor * tail = nullptr;
    ggml_tensor * widx = nullptr;
    ggml_tensor * wdst = nullptr;

    const int64_t hist;
    const int64_t kern;
    const int64_t dil;
    const int64_t K;
    const bool    tree;
    const int64_t size; // cells of the conv states
};

ggml_tensor * llama_model_qwen4exp::graph::build_ple_conv_ragged(
        llm_graph_input_rs * inp,
        ggml_tensor *        x,
        int64_t              hist,
        int64_t              kern,
        int64_t              dil,
        int                  il) {
    const auto * mctx_cur = inp->mctx;

    const int64_t channels = x->ne[0];
    const int64_t n_seqs   = ubatch.n_seqs;
    const int64_t K        = (int64_t) cparams.n_rs_seq + 1;
    const int64_t n_tail   = K + hist - 1;
    const bool    tree     = ubatch.is_tree();
    const int64_t size     = (int64_t) mctx_cur->get_size();

    GGML_ASSERT(cparams.n_rs_seq > 0);

    ggml_tensor * conv_states_all = mctx_cur->get_p_l(il);
    GGML_ASSERT(hist * channels == conv_states_all->ne[0]);

    // the tables depend on the ubatch and the hparams only, so the PLE layers share them
    if (ple_ragged == nullptr) {
        auto * inp_r = new llm_graph_input_qwen4exp_ple_ragged(hist, kern, dil, K, tree, size);
        inp_r->win = ggml_new_tensor_2d(ctx0, GGML_TYPE_I32, kern - 1, n_tokens);
        ggml_set_input(inp_r->win);
        if (tree) {
            inp_r->widx = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, hist*n_tokens);
            inp_r->wdst = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tokens);
            ggml_set_input(inp_r->widx);
            ggml_set_input(inp_r->wdst);
        } else {
            inp_r->tail = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_tail*n_seqs);
            ggml_set_input(inp_r->tail);
        }
        res->add_input(llm_graph_input_ptr(inp_r));
        ple_ragged = inp_r;
    }
    auto * inp_r = ple_ragged;
    GGML_ASSERT(inp_r->hist == hist && inp_r->kern == kern && inp_r->dil == dil && inp_r->K == K);

    // the states of the seqs [hist, channels, n_seqs], then the state columns of all the seqs in one row per channel
    auto it = rs_rows.find(conv_states_all);
    if (it == rs_rows.end()) {
        it = rs_rows.emplace(conv_states_all, build_rs(inp, conv_states_all, conv_states_all->ne[0], n_seqs)).first;
    }
    ggml_tensor * st = ggml_reshape_3d(ctx0, it->second, hist, channels, n_seqs);
    st = ggml_cont(ctx0, ggml_permute(ctx0, st, 0, 2, 1, 3));            // [hist, n_seqs, channels]
    st = ggml_reshape_2d(ctx0, st, hist*n_seqs, channels);

    // [hist*n_seqs + n_tokens, channels, 1]: the columns of the table
    ggml_tensor * sx = ggml_concat(ctx0, st, ggml_transpose(ctx0, x), 0);
    sx = ggml_reshape_3d(ctx0, sx, sx->ne[0], channels, 1);
    cb(sx, "ple_conv_table", il);

    // the conv takes F32 taps; the file may keep them in F16/BF16 for the mul_mat
    ggml_tensor * w2 = ggml_reshape_2d(ctx0, model.layers[il].ple_conv1d, kern, channels);
    if (w2->type != GGML_TYPE_F32) {
        w2 = ggml_cast(ctx0, w2, GGML_TYPE_F32);
    }
    ggml_tensor * conv_out = ggml_ssm_conv_tree(ctx0, sx, w2, inp_r->win); // [channels, n_tokens, 1]

    const size_t row_size  = conv_states_all->nb[1];
    const size_t cell_offs = mctx_cur->get_head()*row_size;

    if (tree) {
        // the window after each token, gathered from the table, into its row of the conv states: slot*size + seq from the
        // head cell, a view of the slot-cell rows of hist columns per channel
        ggml_tensor * idx  = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, inp_r->widx, hist*n_tokens, 1), hist*n_tokens, channels, 1, 1);
        ggml_tensor * cols = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, sx, 1, sx->ne[0], channels, 1), idx); // [1, hist*n_tokens, channels, 1]
        cb(cols, "ple_conv_windows", il);

        ggml_tensor * windows = ggml_reshape_3d(ctx0, cols, hist, n_tokens, channels);

        ggml_tensor * rows = ggml_view_3d(ctx0, conv_states_all,
                hist, (K - 1)*size + n_seqs, channels,
                row_size, ggml_row_size(conv_states_all->type, hist),
                cell_offs);

        ggml_build_forward_expand(gf, ggml_set_rows(ctx0, rows, windows, inp_r->wdst));

        return conv_out;
    }

    // the rollback windows: window w of a seq is the tail columns [w, w + hist), the window after its token
    // n_tok - K + w, rollback slot K - 1 - w (see build_conv_state_store)
    ggml_tensor * idx = ggml_repeat_4d(ctx0, ggml_reshape_2d(ctx0, inp_r->tail, n_tail*n_seqs, 1), n_tail*n_seqs, channels, 1, 1);
    ggml_tensor * tail = ggml_get_rows(ctx0, ggml_reshape_4d(ctx0, sx, 1, sx->ne[0], channels, 1), idx); // [1, n_tail*n_seqs, channels, 1]
    cb(tail, "ple_conv_tail", il);

    const size_t es = ggml_element_size(tail);
    ggml_tensor * windows = ggml_view_4d(ctx0, tail, hist, K, channels, n_seqs,
            es, n_tail*n_seqs*es, n_tail*es, 0);

    ggml_tensor * slots = ggml_view_4d(ctx0, conv_states_all,
            hist, K, channels, n_seqs,
            (size_t) mctx_cur->get_size()*row_size, ggml_row_size(conv_states_all->type, hist), row_size,
            cell_offs);

    ggml_build_forward_expand(gf, ggml_set_rows(ctx0, slots, windows, build_inp_slot_rev()));

    return conv_out;
}
