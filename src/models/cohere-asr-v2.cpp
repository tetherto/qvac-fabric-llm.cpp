#include "models.h"

#include <string_view>
#include <tuple>

void llama_cross::allocate_cohere_kv(const llama_model & model, uint32_t frames) {
    GGML_ASSERT(!kv);

    const auto & hp = model.hparams;
    if (hp.n_layer() == 0) {
        return;
    }
    const auto device = model.dev_layer(0);
    if (!device) {
        return;
    }
    const auto reg = ggml_backend_dev_backend_reg(device);
    const std::string_view backend = reg ? ggml_backend_reg_name(reg) : "";
    if (backend != "CUDA" && backend != "Vulkan") {
        return;
    }

    auto cache = std::make_unique<projections>();
    cache->ctx.reset(ggml_init({2 * hp.n_layer() * ggml_tensor_overhead(), nullptr, true}));
    if (!cache->ctx) {
        return;
    }
    for (uint32_t il = 0; il < hp.n_layer(); ++il) {
        if (model.dev_layer(il) != device) {
            return;
        }
        cache->keys.push_back(ggml_new_tensor_3d(cache->ctx.get(), GGML_TYPE_F32, hp.n_embd_head_k(), hp.n_head(), frames));
        cache->values.push_back(ggml_dup_tensor(cache->ctx.get(), cache->keys.back()));
    }
    cache->buffer.reset(ggml_backend_alloc_ctx_tensors_from_buft(cache->ctx.get(), ggml_backend_dev_buffer_type(device)));
    if (cache->buffer) {
        kv = std::move(cache);
    }
}

// decoder of Cohere Transcribe 2, the audio encoder lives in mtmd
// llama_encode() takes the mtmd embeddings and keeps them for the cross attention

void llama_model_cohere_asr_v2::load_arch_hparams(llama_model_loader & ml) {
    ml.get_key(LLM_KV_ATTENTION_LAYERNORM_RMS_EPS, hparams.f_norm_rms_eps);

    uint32_t dec_start_token_id;
    if (ml.get_key(LLM_KV_DECODER_START_TOKEN_ID, dec_start_token_id, false)) {
        hparams.dec_start_token_id = dec_start_token_id;
    }

    type = LLM_TYPE_UNKNOWN;
}

void llama_model_cohere_asr_v2::load_arch_tensors(llama_model_loader &) {
    LLAMA_LOAD_LOCALS;

    const int64_t n_embd_q = n_embd_head_k * n_head;

    tok_embd = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD, "weight"), {n_embd, n_vocab}, 0);

    output_norm = create_tensor(tn(LLM_TENSOR_OUTPUT_NORM, "weight"), {n_embd}, 0);
    output      = create_tensor(tn(LLM_TENSOR_TOKEN_EMBD,  "weight"), {n_embd, n_vocab}, TENSOR_DUPLICATED);

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.attn_norm = create_tensor(tn(LLM_TENSOR_ATTN_NORM, "weight", i), {n_embd}, 0);
        create_tensor_qkv(layer, i, n_embd, n_embd_q, n_embd_gqa, n_embd_gqa, 0);
        layer.wo          = create_tensor(tn(LLM_TENSOR_ATTN_OUT,    "weight", i), {n_embd_q, n_embd}, 0);
        layer.attn_q_norm = create_tensor(tn(LLM_TENSOR_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm = create_tensor(tn(LLM_TENSOR_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        // cross attention has no gqa
        layer.attn_norm_cross   = create_tensor(tn(LLM_TENSOR_DEC_CROSS_ATTN_NORM,   "weight", i), {n_embd}, 0);
        layer.wq_cross          = create_tensor(tn(LLM_TENSOR_DEC_CROSS_ATTN_Q,      "weight", i), {n_embd, n_embd_q}, 0);
        layer.wk_cross          = create_tensor(tn(LLM_TENSOR_DEC_CROSS_ATTN_K,      "weight", i), {n_embd, n_embd_q}, 0);
        layer.wv_cross          = create_tensor(tn(LLM_TENSOR_DEC_CROSS_ATTN_V,      "weight", i), {n_embd, n_embd_q}, 0);
        layer.wo_cross          = create_tensor(tn(LLM_TENSOR_DEC_CROSS_ATTN_OUT,    "weight", i), {n_embd_q, n_embd}, 0);
        layer.attn_q_norm_cross = create_tensor(tn(LLM_TENSOR_DEC_CROSS_ATTN_Q_NORM, "weight", i), {n_embd_head_k}, 0);
        layer.attn_k_norm_cross = create_tensor(tn(LLM_TENSOR_DEC_CROSS_ATTN_K_NORM, "weight", i), {n_embd_head_k}, 0);

        layer.ffn_norm = create_tensor(tn(LLM_TENSOR_FFN_NORM, "weight", i), {n_embd}, 0);
        layer.ffn_gate = create_tensor(tn(LLM_TENSOR_FFN_GATE, "weight", i), {n_embd,   n_ff}, 0);
        layer.ffn_down = create_tensor(tn(LLM_TENSOR_FFN_DOWN, "weight", i), {  n_ff, n_embd}, 0);
        layer.ffn_up   = create_tensor(tn(LLM_TENSOR_FFN_UP,   "weight", i), {n_embd,   n_ff}, 0);
    }
}

template <bool is_enc>
std::pair<ggml_tensor *, ggml_tensor *> llama_model_cohere_asr_v2::graph<is_enc>::project_audio(
        ggml_tensor * audio, int il) const {
    const auto & layer = model.layers[il];
    auto * k = build_lora_mm(layer.wk_cross, audio);
    auto * v = build_lora_mm(layer.wv_cross, audio);
    k = ggml_reshape_3d(ctx0, k, n_embd_head_k, n_head, audio->ne[1]);
    v = ggml_reshape_3d(ctx0, v, n_embd_head_v, n_head, audio->ne[1]);
    k = build_norm(k, layer.attn_k_norm_cross, nullptr, LLM_NORM_RMS, il);
    return {k, v};
}

// decoder
template <>
llama_model_cohere_asr_v2::graph<false>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    const int64_t n_embd_head = hparams.n_embd_head_v();
    const float   kq_scale    = 1.0f / sqrtf(float(n_embd_head));

    GGML_ASSERT(n_embd_head == hparams.n_embd_head_k());

    ggml_tensor * cur;
    ggml_tensor * inpL = build_inp_embd(model.tok_embd);

    const auto * cache = cross && (!loras || loras->empty()) ? cross->kv.get() : nullptr;
    ggml_tensor * embd_enc = cache ? nullptr : build_inp_cross_embd();

    ggml_tensor * inp_pos = build_inp_pos();

    auto * inp_attn_self  = build_attn_inp_kv();
    auto * inp_attn_cross = build_attn_inp_cross();

    ggml_tensor * inp_out_ids = build_inp_out_ids();

    for (int il = 0; il < n_layer; ++il) {
        const auto & layer = model.layers[il];

        // self attention
        cur = build_norm(inpL, layer.attn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm", il);
        {
            auto [Qcur, Kcur, Vcur] = build_qkv(layer, cur, n_embd_head, n_head, n_head_kv, il);

            Qcur = build_norm(Qcur, layer.attn_q_norm, NULL, LLM_NORM_RMS, il);
            Kcur = build_norm(Kcur, layer.attn_k_norm, NULL, LLM_NORM_RMS, il);
            Qcur = build_rope(Qcur, inp_pos, il);
            Kcur = build_rope(Kcur, inp_pos, il);

            cur = build_attn(inp_attn_self,
                    layer.wo, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
        }
        ggml_tensor * inpCA = ggml_add(ctx0, cur, inpL);
        cb(inpCA, "cross_inp", il);

        // cross attention, no rope
        cur = build_norm(inpCA, layer.attn_norm_cross, NULL, LLM_NORM_RMS, il);
        cb(cur, "attn_norm_cross", il);
        {
            ggml_tensor * Qcur = build_lora_mm(layer.wq_cross, cur);
            Qcur = ggml_reshape_3d(ctx0, Qcur, n_embd_head, n_head, n_tokens);
            Qcur = build_norm(Qcur, layer.attn_q_norm_cross, NULL, LLM_NORM_RMS, il);

            ggml_tensor * Kcur;
            ggml_tensor * Vcur;
            if (cache) {
                Kcur = cache->keys[il];
                Vcur = cache->values[il];
            } else {
                std::tie(Kcur, Vcur) = project_audio(embd_enc, il);
            }
            cb(Qcur, "Qcur_cross", il);
            cb(Kcur, "Kcur_cross", il);

            cur = build_attn(inp_attn_cross,
                    layer.wo_cross, nullptr, nullptr,
                    Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, kq_scale, il);
            cb(cur, "kqv_out_cross", il);
        }
        if (il == n_layer - 1 && inp_out_ids) {
            cur   = ggml_get_rows(ctx0,   cur, inp_out_ids);
            inpCA = ggml_get_rows(ctx0, inpCA, inp_out_ids);
        }
        ggml_tensor * ffn_inp = ggml_add(ctx0, cur, inpCA);
        cb(ffn_inp, "ffn_inp", il);

        cur = build_norm(ffn_inp, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
        cb(cur, "ffn_norm", il);

        cur = build_ffn(cur,
                layer.ffn_up,   nullptr, nullptr,
                layer.ffn_gate, nullptr, nullptr,
                layer.ffn_down, nullptr, nullptr,
                nullptr,
                LLM_FFN_SILU, LLM_FFN_PAR, il);
        cb(cur, "ffn_out", il);

        cur = ggml_add(ctx0, cur, ffn_inp);
        cur = build_cvec(cur, il);
        cb(cur, "l_out", il);

        inpL = cur;
    }

    cur = build_norm(inpL, model.output_norm, NULL, LLM_NORM_RMS, -1);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    cur = build_lora_mm(model.output, cur);
    cb(cur, "result_output", -1);
    res->t_logits = cur;

    ggml_build_forward_expand(gf, cur);
}

// encoder: the input embeddings are already the encoder output
template <>
llama_model_cohere_asr_v2::graph<true>::graph(const llm_graph_params & params) : llm_graph_context(params) {
    ggml_tensor * cur = build_inp_embd(model.tok_embd);

    if (cross && cross->kv) {
        for (int il = 0; il < n_layer; ++il) {
            auto [k, v] = project_audio(cur, il);
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, k, cross->kv->keys[il]));
            ggml_build_forward_expand(gf, ggml_cpy(ctx0, v, cross->kv->values[il]));
        }
    }

    // copy, so the output is a graph node and not an input
    cur = ggml_cont(ctx0, cur);
    cb(cur, "result_norm", -1);
    res->t_embd = cur;

    ggml_build_forward_expand(gf, cur);
}

std::unique_ptr<llm_graph_context> llama_model_cohere_asr_v2::build_arch_graph(const llm_graph_params & params) const {
    switch (params.gtype) {
        case LLM_GRAPH_TYPE_ENCODER:
            return std::make_unique<graph<true>>(params);
        case LLM_GRAPH_TYPE_DEFAULT:
        case LLM_GRAPH_TYPE_DECODER:
            return std::make_unique<graph<false>>(params);
        default:
            GGML_ABORT("invalid graph type");
    };
}
