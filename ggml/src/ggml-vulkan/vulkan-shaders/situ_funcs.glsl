#include "mmid_fusion_flags.h"

#ifdef MMID_SITU
const uint SITU_FLAG_SCALE = MMID_FUSION_SCALE;
const uint SITU_FLAG_STAGE_F16 = MMID_FUSION_STAGE_F16;

struct situ_params {
    float gate_in_scale; float gate_in_bias; float gate_out_scale; float gate_out_bias;
    float up_in_scale;   float up_in_bias;   float up_out_scale;   float up_out_bias;
};
#endif

// Expressions from scale.comp, unary.comp and mul.comp, in graph order.
float situ_scale(float x, float s, float b) {
    return x * s + b;
}

float op_tanh(float x) {
    return 1.0f - 2.0f / (exp(2.0f*x) + 1.0f);
}

float op_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// No `precise`: the fused epilogues reuse this expression, so the driver contracts it the same way in every shader.
// situ.comp keeps the macro: as a function call its push-constant loads move in the optimized SPIR-V.
#define SITU_STORE(dst, gate, up, gi_scale, gi_bias, go_scale, go_bias, ui_scale, ui_bias, uo_scale, uo_bias) { \
    const float situ_gate_act = situ_scale(op_tanh(situ_scale((gate), (gi_scale), (gi_bias))), (go_scale), (go_bias)) * op_sigmoid(gate); \
    const float situ_up_act   = situ_scale(op_tanh(situ_scale((up), (ui_scale), (ui_bias))), (uo_scale), (uo_bias)); \
    (dst) = situ_gate_act * situ_up_act; \
}

#ifdef MMID_SITU
float situ(float gate, float up, situ_params params) {
    float result;
    SITU_STORE(result, gate, up, params.gate_in_scale, params.gate_in_bias, params.gate_out_scale, params.gate_out_bias,
               params.up_in_scale, params.up_in_bias, params.up_out_scale, params.up_out_bias);
    return result;
}
#endif
