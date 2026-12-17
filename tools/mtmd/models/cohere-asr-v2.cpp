#include "models.h"
#include "mtmd-coreml-ffn.h"

#include <cmath>
#include <string_view>

namespace {

constexpr std::string_view opencl_registry = "OpenCL";

std::string_view backend_registry(const mtmd_subcontext * ctx) {
    const auto device = ggml_backend_get_device(ctx->backends.backend);
    const auto registry = device ? ggml_backend_dev_backend_reg(device) : nullptr;
    return registry ? ggml_backend_reg_name(registry) : "";
}

}

bool mtmd_graph_cohere_asr_v2::uses_direct_subsampling(std::string_view backend_registry) {
    return backend_registry == opencl_registry;
}

mtmd_graph_cohere_asr_v2::mtmd_graph_cohere_asr_v2(mtmd_subcontext * ctx, const mtmd_image_f32 & img,
                                                   bool align, bool embeddings)
    : mtmd_graph(ctx, img), align(align), embeddings(embeddings), direct_subsampling(uses_direct_subsampling(backend_registry(ctx))) {}

ggml_tensor * mtmd_graph_cohere_asr_v2::subsampling_conv(ggml_tensor * input) const {
    auto * weights = model.pre_encode_conv_X_w[0];
    return direct_subsampling ? ggml_conv_2d_direct(ctx0, weights, input, 2, 2, 1, 1, 1, 1)
                              : ggml_conv_2d(ctx0, weights, input, 2, 2, 1, 1, 1, 1);
}

ggml_tensor * mtmd_graph_cohere_asr_v2::boundary_conv(
        ggml_tensor * input, const mtmd_model::cohere_alignment_head::affine & layer, int dilation) const {
    const int64_t kernel = layer.w->ne[0];
    const auto * w = layer.w;
    auto * weights = ggml_reshape_2d(ctx0, layer.w, kernel * w->ne[1], w->ne[2]);
    if (kernel == 1) {
        return ggml_add(ctx0, build_mm(weights, input), layer.b);
    }
    auto * time_major = ggml_cont(ctx0, ggml_transpose(ctx0, input));
    const int padding = (kernel / 2) * dilation;
    auto * patches = ggml_im2col(ctx0, layer.w, time_major, 1, 0, padding, 0, dilation, 0, false, GGML_TYPE_F32);
    patches = ggml_reshape_2d(ctx0, patches, patches->ne[0], patches->ne[1]);
    return ggml_add(ctx0, build_mm(weights, patches), layer.b);
}

ggml_tensor * mtmd_graph_cohere_asr_v2::boundary_logits(ggml_tensor * mel, ggml_tensor * encoder) const {
    const auto & head = model.cohere_alignment;
    const int64_t width = head.encoder_proj.w->ne[1];
    const int64_t frames = mel->ne[1];
    const int64_t stride = hparams.subsampling_factor;
    auto * x = ggml_add(ctx0, build_mm(head.encoder_proj.w, encoder), head.encoder_proj.b);
    x = ggml_repeat_4d(ctx0, ggml_reshape_3d(ctx0, x, width, 1, encoder->ne[1]), width, stride, encoder->ne[1], 1);
    x = ggml_add(ctx0, x, head.subframes);
    x = ggml_view_2d(ctx0, x, width, frames, x->nb[1], 0);
    x = ggml_add(ctx0, x, boundary_conv(mel, head.mel_proj, 1));
    for (size_t i = 0; i < head.blocks.size(); ++i) {
        const auto & block = head.blocks[i];
        auto * normalized = ggml_norm(ctx0, ggml_reshape_1d(ctx0, x, width * frames), 1e-5f);
        normalized = ggml_reshape_2d(ctx0, normalized, width, frames);
        normalized = ggml_add(ctx0, ggml_mul(ctx0, normalized, block.norm.w), block.norm.b);
        auto * y = boundary_conv(normalized, block.conv, hparams.cohere_boundary_dilations[i]);
        y = boundary_conv(ggml_gelu(ctx0, y), block.pointwise, 1);
        x = ggml_add(ctx0, x, y);
    }
    return boundary_conv(x, head.classifier, 1);
}

// conv subsampling + macaron conformer with rope and qk norm, then a linear bridge to the decoder width
ggml_cgraph * mtmd_graph_cohere_asr_v2::build() {
    const int   n_layer = hparams.n_layer;
    const int   n_embd  = hparams.n_embd;
    const int   n_head  = hparams.n_head;
    const int   d_head  = n_embd / n_head;
    const int   dw_pad  = (hparams.audio_conv_kernel_size - 1) / 2;
    const float eps     = hparams.eps;

    // [time, freq] -> [freq, time]
    ggml_tensor * inp = build_inp_raw(1);
    ggml_tensor * cur = ggml_cont(ctx0, ggml_transpose(ctx0, inp));
    ggml_tensor * mel = cur;

    // [freq, time, chan]
    cur = subsampling_conv(cur);
    cur = ggml_silu(ctx0, ggml_add(ctx0, cur, model.pre_encode_conv_X_b[0]));
    for (int i : {2, 5}) {
        cur = ggml_conv_2d_dw_direct(ctx0, model.pre_encode_conv_X_w[i], cur, 2, 2, 1, 1, 1, 1);
        cur = ggml_add(ctx0, cur, model.pre_encode_conv_X_b[i]);
        cur = ggml_conv_2d(ctx0, model.pre_encode_conv_X_w[i + 1], cur, 1, 1, 0, 0, 1, 1);
        cur = ggml_silu(ctx0, ggml_add(ctx0, cur, model.pre_encode_conv_X_b[i + 1]));
    }
    cb(cur, "pre_conv", -1);

    // [freq, time, chan] -> [freq * chan, time]
    cur = ggml_cont(ctx0, ggml_permute(ctx0, cur, 0, 2, 1, 3));
    cur = ggml_reshape_2d(ctx0, cur, cur->ne[0] * cur->ne[1], cur->ne[2]);
    cur = ggml_add(ctx0, build_mm(model.pre_encode_out_w, cur), model.pre_encode_out_b);
    cb(cur, "pre_enc_out", -1);

    const int64_t n_pos = cur->ne[1];
    ggml_tensor * pos = ggml_new_tensor_1d(ctx0, GGML_TYPE_I32, n_pos);
    ggml_set_name(pos, "positions");
    ggml_set_input(pos);

    for (int il = 0; il < n_layer; il++) {
        const auto & layer = model.layers[il];

        // ffn 1, half step
        ggml_tensor * x = build_norm(cur, layer.ff_norm_w, nullptr, NORM_TYPE_RMS, eps, il);
        auto * offloaded = mtmd_coreml_ffn_build(coreml_ffn, ctx0, gf, x,
            layer.ff_up_w, layer.ff_up_b, layer.ff_down_w, layer.ff_down_b, il, layer.ff_gate_w, layer.ff_gate_b);
        x = offloaded ? offloaded :
            build_ffn(x, layer.ff_up_w, layer.ff_up_b, layer.ff_gate_w, layer.ff_gate_b, layer.ff_down_w, layer.ff_down_b, FFN_SILU, il);
        cur = ggml_add(ctx0, cur, ggml_scale(ctx0, x, 0.5f));
        cb(cur, "ffn1_out", il);

        // self attention, qk norm is applied before rope
        x = build_norm(cur, layer.ln_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        ggml_tensor * q = ggml_reshape_3d(ctx0, build_mm(layer.q_w, x), d_head, n_head, n_pos);
        ggml_tensor * k = ggml_reshape_3d(ctx0, build_mm(layer.k_w, x), d_head, n_head, n_pos);
        ggml_tensor * v = ggml_reshape_3d(ctx0, build_mm(layer.v_w, x), d_head, n_head, n_pos);
        q = build_norm(q, layer.q_norm, nullptr, NORM_TYPE_RMS, eps, il);
        k = build_norm(k, layer.k_norm, nullptr, NORM_TYPE_RMS, eps, il);
        q = ggml_rope_ext(ctx0, q, pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        k = ggml_rope_ext(ctx0, k, pos, nullptr, d_head, GGML_ROPE_TYPE_NEOX, 0, 10000.0f, 1.0f, 0.0f, 1.0f, 0.0f, 0.0f);
        x = build_attn(layer.o_w, layer.o_b, q, k, v, nullptr, 1.0f / sqrtf((float) d_head), il);
        cur = ggml_add(ctx0, cur, x);
        cb(cur, "attn_out", il);

        // conv module
        x = build_norm(cur, layer.norm_conv_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = ggml_add(ctx0, build_mm(layer.conv_pw1_w, x), layer.conv_pw1_b);
        {
            const int64_t d = x->ne[0] / 2;
            ggml_tensor * val  = ggml_view_2d(ctx0, x, d, x->ne[1], x->nb[1], 0);
            ggml_tensor * gate = ggml_view_2d(ctx0, x, d, x->ne[1], x->nb[1], d * x->nb[0]);
            x = ggml_mul(ctx0, val, ggml_sigmoid(ctx0, gate));
        }
        // use ggml_ssm_conv for f32 precision
        x = ggml_cont(ctx0, ggml_transpose(ctx0, x));
        x = ggml_pad_ext(ctx0, x, dw_pad, dw_pad, 0, 0, 0, 0, 0, 0);
        x = ggml_ssm_conv(ctx0, x, layer.conv_dw_w);
        x = ggml_add(ctx0, x, layer.conv_dw_b);
        // batch norm, folded into conv_norm at conversion
        x = ggml_add(ctx0, ggml_mul(ctx0, x, layer.conv_norm_w), layer.conv_norm_b);
        x = ggml_silu(ctx0, x);
        x = ggml_add(ctx0, build_mm(layer.conv_pw2_w, x), layer.conv_pw2_b);
        cur = ggml_add(ctx0, cur, x);
        cb(cur, "conv_out", il);

        // ffn 2, half step
        x = build_norm(cur, layer.ff_norm_1_w, nullptr, NORM_TYPE_RMS, eps, il);
        x = build_ffn(x, layer.ff_up_1_w, layer.ff_up_1_b, layer.ff_gate_1_w, layer.ff_gate_1_b, layer.ff_down_1_w, layer.ff_down_1_b, FFN_SILU, il);
        cur = ggml_add(ctx0, cur, ggml_scale(ctx0, x, 0.5f));
        cb(cur, "layer_out", il);

        if (align && il == hparams.cohere_ctc_layer) {
            const auto & head = model.cohere_alignment.ctc;
            auto * logits = ggml_add(ctx0, build_mm(head.w, cur), head.b);
            ggml_set_name(logits, "alignment_ctc");
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);
        }
        if (align && il == hparams.cohere_boundary_layer) {
            auto * logits = boundary_logits(mel, cur);
            ggml_set_name(logits, "alignment_boundaries");
            ggml_set_output(logits);
            ggml_build_forward_expand(gf, logits);
            if (!embeddings) {
                return gf;
            }
        }
    }

    cur = build_norm(cur, model.post_ln_w, nullptr, NORM_TYPE_RMS, eps, -1);
    cb(cur, "encoder_out", -1);

    cur = build_mm(model.mm_fc_w, cur);
    cb(cur, "projected", -1);

    ggml_build_forward_expand(gf, cur);

    return gf;
}
