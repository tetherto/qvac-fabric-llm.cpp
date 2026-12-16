// single source of truth for the fusions supported by the Metal backend
//
// every fusable subgraph is declared exactly once as a ggml_metal_fusion entry in
// the table in ggml-metal-fusion.cpp. both the graph optimizer (ggml_metal_fusion_max)
// and the op encoders (ggml_metal_fusion_next) consult this same table with the same device
// properties. a check that passes in FULL mode also passes in STRUCTURAL mode, so the encoders
// fuse only groups that the optimizer may pack.

#pragma once

#include "ggml-impl.h"

#include <stdbool.h>

#ifdef __cplusplus
extern "C" {
#endif

struct ggml_metal_device_props;

// the maximum number of nodes that can be fused in a single kernel
// (also the maximum length of a packed fusion group during graph optimization)
#define GGML_METAL_FUSION_MAX 20

typedef enum ggml_metal_fusion_mode {
    // structural checks for the graph optimizer, which runs before the graph tensors are allocated (weights
    // already are); a check may skip conditions that differ between batch sizes, and so accept more than FULL
    GGML_METAL_FUSION_STRUCTURAL = 0,
    // full checks, including buffer placement; used by the op encoders
    GGML_METAL_FUSION_FULL,
} ggml_metal_fusion_mode;

// identifier of each fusion pattern so the op encoders know which kernel to use
typedef enum ggml_metal_fusion_id {
    GGML_METAL_FUSION_NONE = 0,
    GGML_METAL_FUSION_NORM_MUL,     // NORM/RMS_NORM + MUL
    GGML_METAL_FUSION_NORM_MUL_ADD, // NORM/RMS_NORM + MUL + ADD
    GGML_METAL_FUSION_NORM_SCALE,   // NORM/RMS_NORM + SCALE
    GGML_METAL_FUSION_L2_CLIP,      // [MUL +] L2_NORM + SCALE [+ MUL] (row L2 clip with an optional weight and row factor)
    GGML_METAL_FUSION_ADD_CHAIN,    // ADD x N (N in [2, 7])
    GGML_METAL_FUSION_SNAKE,        // MUL + SIN + SQR + MUL + ADD
    GGML_METAL_FUSION_GDN_CACHE,    // GATED_DELTA_NET + CPY (write snapshots into the recurrent cache)
    GGML_METAL_FUSION_TOPK_MOE,     // SOFT_MAX or SIGMOID + ADD (bias) + ARGSORT + GET_ROWS + norm/scale (MoE routing)
    GGML_METAL_FUSION_MOE_REDUCE,   // MUL + expert VIEWs + ADD chain (MoE output reduction)
    GGML_METAL_FUSION_SSM_CONV_SILU, // SSM_CONV + UNARY (silu)
    GGML_METAL_FUSION_MUL_MAT_ADD,  // MUL_MAT + ADD (residual added in the few-row MMA or one-row PQ2_0/Q4_0/MXFP4 mat-vec store)
    GGML_METAL_FUSION_MUL_MV_GLU,   // MUL_MAT(_ID) up + gate + GLU (swiglu), single-token decode
    GGML_METAL_FUSION_MUL_MV_ID_MUL, // MUL_MAT_ID + MUL (routing weights), mat-vec path; yields to MOE_REDUCE
    GGML_METAL_FUSION_UNARY_MUL,    // UNARY (silu/sigmoid/softplus) + MUL
    GGML_METAL_FUSION_GDN_DEFERRED_CACHE, // GATED_DELTA_NET_DEFERRED + CPY (write the new base into the recurrent cache)
    GGML_METAL_FUSION_FWHT_SIGNED,  // MUL + MUL_MAT(hadamard) (sign vector folded into the FWHT)
    GGML_METAL_FUSION_RMS_NORM_GATE, // RMS_NORM + MUL + UNARY(silu or sigmoid) + MUL (gated norm)
    GGML_METAL_FUSION_RMS_NORM_FWHT, // RMS_NORM + MUL + MUL + MUL_MAT(hadamard) (norm folded into the signed FWHT)
    GGML_METAL_FUSION_CONT_FWHT,     // CONT + MUL + MUL_MAT(hadamard) (gather folded into the signed FWHT)
    GGML_METAL_FUSION_RMS_NORM_MUL_MV, // RMS_NORM + MUL + MUL_MAT x N (norm folded into each single-row mat-vec)
    GGML_METAL_FUSION_RMS_NORM_ROPE,   // RMS_NORM + MUL + ROPE (+ SET_ROWS) (per-head Q/K norms, K-cache write)
    GGML_METAL_FUSION_SSM_CONV_STATE,  // CONCAT + CPY + SSM_CONV + UNARY(silu) (decode conv step with its conv state update)
    GGML_METAL_FUSION_RMS_NORM_MUL_MV_GLU, // RMS_NORM + MUL + MUL_MAT + MUL_MAT + GLU (norm folded into the decode gate/up + swiglu)
    GGML_METAL_FUSION_SSM_CONV_STATE_NORM, // SSM_CONV_STATE + (RMS_NORM + SCALE) x 2 (the q/k L2 norms of the conv output)
    GGML_METAL_FUSION_SSM_CONV_STATE_RESID, // CONCAT + CPY + SSM_CONV + ADD + SCALE (the decode short conv with a residual, as Inkling builds it)
    GGML_METAL_FUSION_GDN_GATES,       // ADD + UNARY(softplus) + MUL + UNARY(sigmoid) + GDN_CACHE (gates activated in the gdn kernel)
    GGML_METAL_FUSION_SITU,            // (SCALE + UNARY(tanh) + SCALE) x 2 + UNARY(sigmoid) + MUL x 2 (MoE situ on the gate_up halves)
    GGML_METAL_FUSION_DEPTH_MIX,       // [RMS_NORM] [CONCAT] [REPEAT] MUL_MAT + SOFT_MAX + CONT + MUL_MAT [+ CONT] (Inkling 2's depth mix)
    GGML_METAL_FUSION_LOOP_CTRL,       // CONCAT + RMS_NORM + MUL_MAT x 3 + UNARY(tanh) x 2 + MUL x 2 + SUB + ADD (Inkling 2 loop controller)
    GGML_METAL_FUSION_HC_POST_GATE,    // UNARY(sigmoid) + SCALE + DSV4_HC_POST (the scatter weights activated in the combine)
    GGML_METAL_FUSION_HC_POST_NORM,    // HC_POST_GATE + RMS_NORM + MUL: the combine and the next mixer's norm in one kernel
    GGML_METAL_FUSION_SSM_CONV_VERIFY, // CONCAT + SET_ROWS + SSM_CONV + UNARY(silu) (the conv of a verify batch with its rollback slot writes)
    GGML_METAL_FUSION_HC_PRE_MM,       // SCALE + UNARY(silu) + MUL_MAT + DSV4_HC_PRE (the up projection of a hyper-connection mixer)
    GGML_METAL_FUSION_DFLASH2_CONV,    // REPEAT + ADD + (MUL, PAD + MUL) + ADD (the DFlash2 drafter's dynamic short conv, kernel 2)
    GGML_METAL_FUSION_DFLASH2_CONV_ADD, // GGML_METAL_FUSION_DFLASH2_CONV + ADD (the residual added to the conv output)
    GGML_METAL_FUSION_DFLASH2_CONV_NORM, // GGML_METAL_FUSION_DFLASH2_CONV_ADD + RMS_NORM + MUL (the sum's norm, one kernel per token)
    GGML_METAL_FUSION_SSM_CONV_VERIFY_TREE, // CONCAT + GET_ROWS + SET_ROWS + SSM_CONV(tree) + UNARY(silu) (the same for a tree verify)
    GGML_METAL_FUSION_SHEXP_GATE,      // MUL_MAT(f32 [K, 1]) + UNARY(sigmoid) + MUL + ADD (a gated shared expert added to the MoE output)
    GGML_METAL_FUSION_HC_MIX,          // MUL_MAT + HC_PRE_MM (the mixer down projection in K slices, added up by the tail)
    GGML_METAL_FUSION_GLU_MUL_MAT,     // GLU(swiglu, one [gate | up] tensor) + MUL_MAT (silu(gate)*up made in the mat-mul's loads)
    GGML_METAL_FUSION_MOE_SRT,         // MUL_MAT_ID (gate) + MUL_MAT_ID (up) + GLU + MUL_MAT_ID (down), one sort of the pairs for both passes
    GGML_METAL_FUSION_KPOOL_ROPE,      // GET_ROWS + ADD x (kpool - 1) or CONT + RMS_NORM + MUL + ROPE + SET_ROWS (qwen4exp's pooled indexer keys)
} ggml_metal_fusion_id;

// the most tokens of a GGML_METAL_FUSION_HC_PRE_MM group: on the scalar kernel, and on kernel_hc_pre_mm_mma (4 streams)
#define GGML_METAL_HC_PRE_MM_MAX_TOKENS     8
#define GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA 64

struct ggml_metal_fusion; // defined in ggml-metal-fusion.cpp

typedef struct ggml_metal_fusion ggml_metal_fusion;

// access the fusion identifier without exposing the full pattern definition
ggml_metal_fusion_id ggml_metal_fusion_get_id(const struct ggml_metal_fusion * fusion);

// identifier of the idx-th table entry (same indexing as the fusion info counters)
ggml_metal_fusion_id ggml_metal_fusion_id_at(int idx);

// move the state copy of each decode short conv next to its SSM_CONV, so GGML_METAL_FUSION_SSM_CONV_STATE_RESID matches,
// and the concat and the rollback slot writes of each verify conv, so GGML_METAL_FUSION_SSM_CONV_VERIFY matches
void ggml_metal_fusion_sink_conv_copies(struct ggml_cgraph * gf);

// apply any alloc-dependencies required by the fused kernels during graph optimize
void ggml_metal_fusion_add_alloc_deps(
        void * user_data,
        void (*add_alloc_dep)(void *, struct ggml_tensor *, struct ggml_tensor *),
        struct ggml_cgraph * gf);

// ---- shared fusion info ---------------------------------------------------

// shared fusion debugging context, owned by the device; newly created backend contexts for that
// device register with it so the fusion counters are race-free and accumulate across contexts.
struct ggml_metal_fusion_info; // defined in ggml-metal-fusion.cpp

struct ggml_metal_fusion_info * ggml_metal_fusion_info_init(bool enabled, int debug);
void ggml_metal_fusion_info_free(struct ggml_metal_fusion_info * finfo);

bool ggml_metal_fusion_info_enabled(const struct ggml_metal_fusion_info * finfo);
bool ggml_metal_fusion_info_stats  (const struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_debug  (const struct ggml_metal_fusion_info * finfo);

int          ggml_metal_fusion_info_n_fusions(const struct ggml_metal_fusion_info * finfo);
const char * ggml_metal_fusion_info_label    (const struct ggml_metal_fusion_info * finfo, int idx);
uint64_t     ggml_metal_fusion_info_count    (const struct ggml_metal_fusion_info * finfo, int idx);

void ggml_metal_fusion_info_count_fusion(struct ggml_metal_fusion_info * finfo, const struct ggml_metal_fusion * fusion);
void ggml_metal_fusion_info_set_enabled (struct ggml_metal_fusion_info * finfo, bool enabled);

void ggml_metal_fusion_info_stats_init (      struct ggml_metal_fusion_info * finfo);
void ggml_metal_fusion_info_stats_reset(      struct ggml_metal_fusion_info * finfo);
int  ggml_metal_fusion_info_stats_get  (const struct ggml_metal_fusion_info * finfo, const char ** labels, uint64_t * counts, int n);
void ggml_metal_fusion_info_labels_init(      struct ggml_metal_fusion_info * finfo);

// compute phase: longest fusion starting at idx (a position in node_idxs) that matches in `mode` on a device with
// props. returns the matching pattern (nullptr if no fusion) and sets *n_out to the number of nodes consumed.
const ggml_metal_fusion * ggml_metal_fusion_next(
        const struct ggml_cgraph * gf,
        const int * node_idxs,
        int n_idxs,
        int idx,
        ggml_metal_fusion_mode mode,
        int * n_out);

// true if the RMS_NORM_FWHT fusion at idx (a position in node_idxs) also writes the weighted norm, which has
// consumers outside the fused group
bool ggml_metal_fusion_rms_norm_fwht_write_norm(const struct ggml_cgraph * gf, const int * node_idxs, int idx);

// the nodes of a DEPTH_MIX group of n non-empty nodes; the optional ones (norm, concat, repeat, tail) are null when absent
struct ggml_metal_depth_mix_nodes {
    const struct ggml_tensor * norm;
    const struct ggml_tensor * concat;
    const struct ggml_tensor * repeat;
    const struct ggml_tensor * scores;
    const struct ggml_tensor * soft_max;
    const struct ggml_tensor * cont;
    const struct ggml_tensor * out;
    const struct ggml_tensor * tail;
};

struct ggml_metal_depth_mix_nodes ggml_metal_fusion_depth_mix_nodes(const struct ggml_tensor * const * nodes, int n);

// the hyper-connection mixer (GGML_METAL_FUSION_HC_MIX): its tail fuses up to this many tokens on the skinny path; past
// it, from ggml_metal_fusion_hc_mix_big_min_tokens(), the prompt-size path takes the whole mixer
#define GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA 64

// the devices of the process can run the prompt-size mixer (has_tensor_mmid; called when a Metal device is initialized,
// all of them must support it).
// Both the fusion check and the encoder (ggml_metal_op_sk_mix_check) read it through
// ggml_metal_fusion_hc_mix_big_min_tokens, so a device without it never matches the pattern past
// GGML_METAL_HC_PRE_MM_MAX_TOKENS_MMA tokens
void ggml_metal_fusion_set_hc_mix_big_supported(bool supported);

// the fewest tokens of a prompt-size mixer: GGML_METAL_HC_MIX_BIG_MINT (65, at least 65); INT64_MAX when
// GGML_METAL_HC_MIX_BIG=0 or the device does not support it
int64_t ggml_metal_fusion_hc_mix_big_min_tokens(void);

// optimize phase: maximum number of nodes starting at idx (a raw sequential graph index) that
// could be fused on a device with props, chaining patterns back-to-back. returns at least 1.
int ggml_metal_fusion_max(const struct ggml_cgraph * gf, int idx);

#ifdef __cplusplus
}
#endif
