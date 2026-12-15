#pragma once

// TranscribePsy2 Clean Mode: a low-rank adapter on the conformer encoder plus
// two decoder biases, stored in the GGUF as `clean.*` tensors next to the
// verbatim weights and applied only when the model is loaded with it enabled.

#include "ggml.h"
#include "gguf.h"

#include <array>
#include <cstring>
#include <stdexcept>
#include <string>

namespace parakeet {

inline constexpr const char * kCleanModeRankKey             = "parakeet.clean_mode.rank";
inline constexpr const char * kCleanModeTensorPrefix        = "clean.";
inline constexpr const char * kCleanModeBlockPrefix         = "clean.blk.";
inline constexpr const char * kCleanModeDownSuffix          = ".down";
inline constexpr const char * kCleanModeUpSuffix            = ".up";
inline constexpr const char * kCleanModeLstmInputBias       = "clean.tdt.predict.lstm.0.b_ih";
inline constexpr const char * kCleanModeJointPredictionBias = "clean.tdt.joint.pred.bias";

struct LowRankUpdate {
    ggml_tensor * down = nullptr;
    ggml_tensor * up   = nullptr;
};

struct CleanModeBlock {
    LowRankUpdate ff1_l1;
    LowRankUpdate ff1_l2;
    LowRankUpdate attn_q;
    LowRankUpdate attn_k;
    LowRankUpdate attn_v;
    LowRankUpdate attn_out;
    LowRankUpdate attn_pos;
    LowRankUpdate conv_pw1;
    LowRankUpdate conv_pw2;
    LowRankUpdate ff2_l1;
    LowRankUpdate ff2_l2;
};

struct CleanModeSite {
    const char * name;
    LowRankUpdate CleanModeBlock::* update;
};

inline constexpr std::array<CleanModeSite, 11> kCleanModeSites = {{
    {"ff1.linear1", &CleanModeBlock::ff1_l1},
    {"ff1.linear2", &CleanModeBlock::ff1_l2},
    {"attn.q",      &CleanModeBlock::attn_q},
    {"attn.k",      &CleanModeBlock::attn_k},
    {"attn.v",      &CleanModeBlock::attn_v},
    {"attn.out",    &CleanModeBlock::attn_out},
    {"attn.pos",    &CleanModeBlock::attn_pos},
    {"conv.pw1",    &CleanModeBlock::conv_pw1},
    {"conv.pw2",    &CleanModeBlock::conv_pw2},
    {"ff2.linear1", &CleanModeBlock::ff2_l1},
    {"ff2.linear2", &CleanModeBlock::ff2_l2},
}};

inline constexpr int kCleanModeNodesPerSite = 3;

inline bool gguf_has_clean_mode(const gguf_context * gguf) {
    return gguf_find_key(gguf, kCleanModeRankKey) >= 0;
}

inline bool is_clean_mode_tensor(const ggml_tensor * tensor) {
    return std::strncmp(ggml_get_name(tensor), kCleanModeTensorPrefix,
                        std::strlen(kCleanModeTensorPrefix)) == 0;
}

inline void mark_externally_allocated(ggml_tensor * tensor) {
    tensor->data = tensor;
}

inline void leave_clean_mode_tensors_unallocated(ggml_context * weights) {
    for (ggml_tensor * tensor = ggml_get_first_tensor(weights); tensor;
         tensor = ggml_get_next_tensor(weights, tensor)) {
        if (is_clean_mode_tensor(tensor)) mark_externally_allocated(tensor);
    }
}

inline ggml_tensor * require_clean_mode_tensor(ggml_context * weights, const std::string & name) {
    ggml_tensor * tensor = ggml_get_tensor(weights, name.c_str());
    if (!tensor) throw std::runtime_error("gguf: missing Clean Mode tensor '" + name + "'");
    return tensor;
}

inline LowRankUpdate load_low_rank_update(ggml_context * weights, const std::string & stem) {
    return LowRankUpdate{require_clean_mode_tensor(weights, stem + kCleanModeDownSuffix),
                         require_clean_mode_tensor(weights, stem + kCleanModeUpSuffix)};
}

inline CleanModeBlock load_clean_mode_block(ggml_context * weights, int layer) {
    const std::string prefix = kCleanModeBlockPrefix + std::to_string(layer) + ".";
    CleanModeBlock block;
    for (const CleanModeSite & site : kCleanModeSites) {
        block.*site.update = load_low_rank_update(weights, prefix + site.name);
    }
    return block;
}

inline ggml_tensor * low_rank_delta(ggml_context * ctx, const LowRankUpdate & update, ggml_tensor * x) {
    return ggml_mul_mat(ctx, update.up, ggml_mul_mat(ctx, update.down, x));
}

inline ggml_tensor * add_low_rank_update(ggml_context * ctx, ggml_tensor * product,
                                         const LowRankUpdate & update, ggml_tensor * x) {
    return update.down ? ggml_add(ctx, product, low_rank_delta(ctx, update, x)) : product;
}

}  // namespace parakeet
