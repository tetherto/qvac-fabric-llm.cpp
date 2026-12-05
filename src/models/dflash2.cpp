#include "models.h"

#include "llama-head-shortlist.h"
#include "llama-impl.h"

// selector codebooks may cover a padded vocabulary; candidates are tokens, so the rows past n_vocab are never read
static int64_t dflash_codebook_rows(llama_model_loader & ml, const std::string & name, int64_t n_vocab) {
    ggml_tensor * meta = ml.get_tensor_meta(name.c_str());
    if (!meta && ml.incremental_splits_tensor_load) {
        ml.incremental_splits_tensor_load->load_tensor_metadata(ml, name.c_str(), &meta);
    }
    return meta && meta->ne[1] > n_vocab ? meta->ne[1] : n_vocab;
}

void llama_model_dflash::load_tensors_dflash2() {
    LLAMA_LOAD_LOCALS;

    const int64_t rank = hparams.dflash_selector_rank;
    if (rank <= 0 || hparams.dflash_block_size <= 0 || hparams.dflash_selector_top_k <= 0 ||
            hparams.dflash_conv_kernel_size <= 0 || hparams.dflash_conv_group_size <= 0) {
        throw std::runtime_error("DFlash2 model is missing conv/selector metadata");
    }
    // exact in uint64 for any uint32 top_k; int64 overflows at UINT32_MAX
    const uint64_t top_k = hparams.dflash_selector_top_k;
    if ((uint64_t) n_embd < top_k * (top_k + 1)) {
        throw std::runtime_error("DFlash2 hidden size is too small for the selector lattice");
    }

    const auto prev_tn = tn(LLM_TENSOR_DFLASH_SELECTOR_PREV, "weight");
    const auto next_tn = tn(LLM_TENSOR_DFLASH_SELECTOR_NEXT, "weight");
    dflash_selector_prev   = create_tensor(prev_tn, { rank, dflash_codebook_rows(*ml, prev_tn.str(), n_vocab) }, 0);
    dflash_selector_next   = create_tensor(next_tn, { rank, dflash_codebook_rows(*ml, next_tn.str(), n_vocab) }, 0);
    dflash_selector_hidden = create_tensor(tn(LLM_TENSOR_DFLASH_SELECTOR_HIDDEN, "weight"), { n_embd, rank }, 0);

    load_tensors_dflash2_conv();

    LLAMA_LOG_INFO("%s: DFlash2 conv kernel = %u, group = %u, selector rank = %u, top-k = %u\n", __func__,
            hparams.dflash_conv_kernel_size, hparams.dflash_conv_group_size,
            hparams.dflash_selector_rank, hparams.dflash_selector_top_k);
}

void llama_model_dflash::load_tensors_dflash2_conv() {
    LLAMA_LOAD_LOCALS;

    const bool conv_meta = hparams.dflash_conv_kernel_size > 0 && hparams.dflash_conv_group_size > 0;
    if (!conv_meta) {
        return;
    }
    if (n_embd % hparams.dflash_conv_group_size != 0) {
        throw std::runtime_error("DFlash hidden size must be divisible by conv_group_size");
    }

    const int64_t kernel = hparams.dflash_conv_kernel_size;
    const int64_t groups = n_embd / hparams.dflash_conv_group_size;
    const int64_t projected = 2 * kernel * groups;

    for (int i = 0; i < n_layer; ++i) {
        auto & layer = layers[i];

        layer.dflash_attn_conv_base = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_attn_conv_proj = create_tensor(tn(LLM_TENSOR_DFLASH_ATTN_CONV_PROJ, "weight", i), { n_embd, projected }, 0);
        layer.dflash_ffn_conv_base  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_BASE, i), { n_embd, kernel, 2 }, 0);
        layer.dflash_ffn_conv_proj  = create_tensor(tn(LLM_TENSOR_DFLASH_FFN_CONV_PROJ,  "weight", i), { n_embd, projected }, 0);
    }
}

ggml_tensor * llama_model_dflash::build_dflash2_conv(
        llm_graph_context & g,
        ggml_tensor * hidden,
        ggml_tensor * dynamic,
        ggml_tensor * base,
        int side) {
    const auto & hparams = g.hparams;
    const int64_t hidden_size = hidden->ne[0];
    const int64_t n_tokens    = hidden->ne[1];
    const int64_t n_blocks    = g.ubatch.n_seqs_unq;
    const int64_t kernel_size = hparams.dflash_conv_kernel_size;
    const int64_t group_size  = hparams.dflash_conv_group_size;
    const int64_t n_groups    = hidden_size / group_size;

    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(dynamic && base && side >= 0 && side < 2);

    const int64_t block_size = n_tokens / n_blocks;
    ggml_context * ctx0 = g.ctx0;
    // ggml_cont copies even when the tensor is already contiguous
    if (!ggml_is_contiguous(hidden) || hidden->ne[1] != n_tokens) {
        hidden = ggml_cont_2d(ctx0, hidden, hidden_size, n_tokens);
    }
    if (!ggml_is_contiguous(dynamic) || dynamic->ne[1] != n_tokens) {
        dynamic = ggml_cont_2d(ctx0, dynamic, dynamic->ne[0], n_tokens);
    }
    ggml_tensor * blocks = ggml_reshape_3d(ctx0, hidden, hidden_size, block_size, n_blocks);
    ggml_tensor * coeffs = ggml_reshape_4d(ctx0, dynamic, n_groups, kernel_size, 2, n_tokens);
    ggml_tensor * coeffs_side = ggml_view_4d(ctx0, coeffs, 1, n_groups, kernel_size, n_tokens,
            coeffs->nb[0], coeffs->nb[1], coeffs->nb[3], side * coeffs->nb[2]);

    ggml_tensor * coeff_all = ggml_repeat_4d(ctx0, coeffs_side, group_size, n_groups, kernel_size, n_tokens);

    ggml_tensor * base_side = ggml_reshape_4d(ctx0,
            ggml_view_1d(ctx0, base, hidden_size * kernel_size, side * base->nb[2]),
            group_size, n_groups, kernel_size, 1);

    ggml_tensor * weight_all = ggml_add(ctx0, coeff_all, base_side);

    // taps at or past block_size only read the left padding and add nothing
    const int64_t n_taps = std::min(kernel_size, block_size);

    ggml_tensor * result = nullptr;
    for (int64_t tap = 0; tap < n_taps; ++tap) {
        ggml_tensor * values = blocks;
        if (tap > 0) {
            ggml_tensor * previous = ggml_view_3d(ctx0, blocks, hidden_size, block_size - tap, n_blocks,
                    blocks->nb[1], blocks->nb[2], 0);
            values = ggml_pad_ext(ctx0, previous, 0, 0, tap, 0, 0, 0, 0, 0);
        }
        values = ggml_reshape_4d(ctx0, values, group_size, n_groups, 1, n_tokens);

        ggml_tensor * weight = ggml_view_4d(ctx0, weight_all, group_size, n_groups, 1, n_tokens,
                weight_all->nb[1], weight_all->nb[2], weight_all->nb[3], tap * weight_all->nb[2]);

        ggml_tensor * term = ggml_reshape_2d(ctx0, ggml_mul(ctx0, values, weight), hidden_size, n_tokens);
        result = result ? ggml_add(ctx0, result, term) : term;
    }
    return result;
}

// with draft_ids, the logit columns are the draft vocabulary and draft_ids maps them to token ids
static llama_head_candidates dflash2_top_k(ggml_context * ctx, ggml_tensor * logits, ggml_tensor * draft_ids, int64_t top_k) {
    const int64_t n_tokens = logits->ne[1];

    llama_head_candidates cand = llama_build_top_k(ctx, logits, top_k);
    if (draft_ids) {
        cand.ids = ggml_reshape_2d(ctx,
                ggml_get_rows(ctx, ggml_reshape_2d(ctx, draft_ids, 1, draft_ids->ne[0]), ggml_reshape_1d(ctx, cand.ids, top_k * n_tokens)),
                top_k, n_tokens);
    }
    return cand;
}

static ggml_tensor * dflash2_block_tail(ggml_context * ctx, ggml_tensor * hidden, int64_t rows, int64_t blocks) {
    const size_t stride = hidden->nb[1];
    if (blocks == 1) {
        return ggml_view_2d(ctx, hidden, hidden->ne[0], rows - 1, stride, stride);
    }
    // Block position varies fastest. Close the gaps between blocks once for both projections.
    ggml_tensor * tail = ggml_view_3d(ctx, hidden, hidden->ne[0], rows - 1, blocks, stride, rows*stride, stride);
    return ggml_cont_2d(ctx, tail, hidden->ne[0], (rows - 1)*blocks);
}

// DFlash2 selector: top-k candidates per block position plus the pairwise
// transition scores, packed into the nextn output slot for the CPU-side walk.
static void build_dflash2_selector(llm_graph_context & g, const llama_model & model, ggml_tensor * tokens,
        ggml_tensor * head_input, const llama_head_candidates & cand) {
    ggml_context * ctx0 = g.ctx0;
    auto         & res  = g.res;

    const auto & hparams = g.hparams;
    const int64_t n_tokens = g.n_tokens;
    const int64_t n_embd   = g.n_embd;

    const int64_t top_k    = hparams.dflash_selector_top_k;
    const int64_t rank     = hparams.dflash_selector_rank;
    const int64_t n_blocks = g.ubatch.n_seqs_unq;
    GGML_ASSERT(n_blocks > 0 && n_tokens % n_blocks == 0);
    GGML_ASSERT(cand.ids->ne[0] == top_k && cand.ids->ne[1] == head_input->ne[1]);
    if (!tokens) {
        return;
    }

    const int64_t tokens_per_block = n_tokens / n_blocks;
    // the head rows are every block row, or only the draft rows after each anchor (the block tail)
    const int64_t first_draft_row = cand.ids->ne[1] == n_tokens ? 1 : 0;
    const int64_t head_rows = tokens_per_block - 1 + first_draft_row;
    GGML_ASSERT(cand.ids->ne[1] == head_rows*n_blocks);
    const int64_t block_size = std::min<int64_t>(tokens_per_block, hparams.dflash_block_size);
    const int64_t row_used   = top_k + top_k * top_k;

    ggml_tensor * candidates  = cand.ids;
    ggml_tensor * unary       = cand.logits;
    ggml_tensor * gate        = g.build_lora_mm(model.dflash_selector_hidden, head_input);

    // Everything below indexes [.., head_rows, n_blocks]: the block
    // position varies fastest, sequences are the outer dimension.
    ggml_tensor * cand_blk  = ggml_reshape_3d(ctx0, candidates, top_k, head_rows, n_blocks);
    ggml_tensor * unary_blk = ggml_reshape_3d(ctx0, unary,      top_k, head_rows, n_blocks);
    ggml_tensor * gate_blk  = ggml_reshape_3d(ctx0, gate,       rank,  head_rows, n_blocks);

    // a position's score reads only the candidate sets at pos-1 and pos, so a run
    // of positions has no internal dependency and scores in one batched matmul
    auto score_run = [&](int64_t beg_pos, int64_t n_pos, ggml_tensor * pred_ids) {
        ggml_tensor * cand_run = ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, n_pos, n_blocks,
                    cand_blk->nb[1], cand_blk->nb[2], beg_pos * cand_blk->nb[1]));
        ggml_tensor * unary_run = ggml_cont(ctx0, ggml_view_3d(ctx0, unary_blk, top_k, n_pos, n_blocks,
                    unary_blk->nb[1], unary_blk->nb[2], beg_pos * unary_blk->nb[1]));
        ggml_tensor * gate_run = ggml_cont(ctx0, ggml_view_3d(ctx0, gate_blk, rank, n_pos, n_blocks,
                    gate_blk->nb[1], gate_blk->nb[2], beg_pos * gate_blk->nb[1]));

        const int64_t n_pred = pred_ids->ne[0] / (n_pos * n_blocks);

        ggml_tensor * successor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_next, ggml_reshape_1d(ctx0, cand_run, top_k * n_pos * n_blocks)),
                rank, top_k, n_pos, n_blocks);
        ggml_tensor * predecessor = ggml_reshape_4d(ctx0,
                ggml_get_rows(ctx0, model.dflash_selector_prev, pred_ids),
                rank, n_pred, n_pos, n_blocks);

        ggml_tensor * gate_bcast = ggml_reshape_4d(ctx0, gate_run, rank, 1, n_pos, n_blocks);
        ggml_tensor * cond  = ggml_mul(ctx0, predecessor, ggml_repeat(ctx0, gate_bcast, predecessor));
        ggml_tensor * score = ggml_mul_mat(ctx0, successor, cond);
        if (n_pred == 1) {
            score = ggml_repeat_4d(ctx0, score, top_k, top_k, n_pos, n_blocks);
        }
        ggml_tensor * unary_bcast = ggml_reshape_4d(ctx0, unary_run, top_k, 1, n_pos, n_blocks);
        score = ggml_add(ctx0, score, ggml_repeat(ctx0, unary_bcast, score));
        // drafts trained with the softcap after the transition correction (Inkling2) cap the score, not the logits
        if (hparams.dflash_selector_softcap_after && hparams.f_final_logit_softcapping > 0.0f) {
            const float cap = hparams.f_final_logit_softcapping;
            score = ggml_scale(ctx0, ggml_tanh(ctx0, ggml_scale(ctx0, score, 1.0f/cap)), cap);
        }

        ggml_tensor * row = ggml_concat(ctx0,
                ggml_cast(ctx0, cand_run, GGML_TYPE_F32),
                ggml_reshape_3d(ctx0, score, top_k * top_k, n_pos, n_blocks), 0);
        return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);
    };

    ggml_tensor * packed = ggml_fill(ctx0,
            ggml_new_tensor_3d(ctx0, GGML_TYPE_F32, n_embd, 1, n_blocks), 0.0f);

    if (block_size > 1) {
        // Position 1 alone: its predecessor is the anchor token, one id per
        // sequence rather than a candidate set.
        ggml_tensor * anchor_ids = ggml_cont_1d(ctx0,
                ggml_view_2d(ctx0, tokens, 1, n_blocks, tokens_per_block * tokens->nb[0], 0), n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(first_draft_row, 1, anchor_ids), 1);
    }
    if (block_size > 2) {
        ggml_tensor * prev_ids = ggml_reshape_1d(ctx0,
                ggml_cont(ctx0, ggml_view_3d(ctx0, cand_blk, top_k, block_size - 2, n_blocks,
                        cand_blk->nb[1], cand_blk->nb[2], first_draft_row*cand_blk->nb[1])),
                top_k * (block_size - 2) * n_blocks);
        packed = ggml_concat(ctx0, packed, score_run(first_draft_row + 1, block_size - 2, prev_ids), 1);
    }

    packed = ggml_reshape_2d(ctx0, packed, n_embd, block_size * n_blocks);
    g.cb(packed, "dflash2_lattice", -1);
    res->t_h_nextn = packed;
    ggml_build_forward_expand(g.gf, packed);
}

llama_model_dflash::graph_dflash2::graph_dflash2(const llm_graph_params & params) : graph_base(params) {
    ASSERT_EMBD_OR_TOKEN(ubatch);
    if (ubatch.embd || ubatch.embd_row) {
        build_inject();
        return;
    }

    ggml_tensor * inp_tokens = build_inp_tokens();
    ggml_tensor * cur        = build_layers(inp_tokens);

    const int64_t top_k = hparams.dflash_selector_top_k;

    // a draft step that reads no logits only needs the head rows the selector ranks
    const bool lattice_only = n_outputs == 0 && samplers.empty() && !model.dspine_codebook && cparams.draft_vocab.empty() && !model.d2t;
    const int64_t n_blocks   = ubatch.n_seqs_unq;
    const int64_t n_blk_rows = n_blocks > 0 ? n_tokens / n_blocks : 0;
    // An anchor-only block packs a single zero row, with neither projection reachable.
    ggml_tensor * head_input = lattice_only && n_blk_rows > 1 ? dflash2_block_tail(ctx0, cur, n_blk_rows, n_blocks) : cur;

    const auto [output, output_s] = get_lm_head(*this, model);
    const llama_model * head_owner = model.output ? &model : llama_get_model(cparams.ctx_other);

    // a draft step that reads no logits ranks the vocabulary with the coarse head copy and rescores its shortlist
    const bool use_head_shortlist = cparams.head_shortlist && !dspine_anchor_codes && cparams.draft_vocab.empty() &&
            !model.d2t && n_outputs == 0 && output_s == nullptr && hparams.f_logit_scale >= 0.0f &&
            n_tokens <= LLAMA_HEAD_SHORTLIST_MAX_ROWS && top_k <= LLAMA_HEAD_SHORTLIST_SIZE &&
            head_rows_viewable(*head_owner, output);
    if (use_head_shortlist) {
        llama_head_candidates cand = llama_build_head_shortlist_top_k(ctx0, output, cparams.head_shortlist, head_input,
                LLAMA_HEAD_SHORTLIST_SIZE, top_k);
        cand.logits = build_selector_transforms(cand.logits);
        build_dflash2_selector(*this, model, inp_tokens, head_input, cand);
        return;
    }

    if (lattice_only) {
        ggml_tensor * logits = build_lora_mm(output, head_input, output_s);
        // a padded lm head (e.g. shared from the target): drop the rows past the vocabulary
        if (logits->ne[0] > (int64_t) model.vocab.n_tokens()) {
            logits = ggml_cont(ctx0, ggml_view_2d(ctx0, logits, model.vocab.n_tokens(), logits->ne[1], logits->nb[1], 0));
        }
        logits = build_selector_transforms(logits);
        build_dflash2_selector(*this, model, inp_tokens, head_input, dflash2_top_k(ctx0, logits, nullptr, top_k));
        return;
    }

    build_logits(cur);

    build_dflash2_selector(*this, model, inp_tokens, cur,
            dflash2_top_k(ctx0, draft_ids ? logits_draft : res->t_logits, draft_ids, top_k));
}
