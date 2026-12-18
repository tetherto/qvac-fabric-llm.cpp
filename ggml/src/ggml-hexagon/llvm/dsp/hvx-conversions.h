#pragma once

// Older HVX revisions lack direct integer/float conversions. Normalize the magnitude,
// then round the discarded bits to nearest-even. Adding the leading one
// into the biased exponent also handles a carry from rounding.
typedef uint16_t hvx_conv_u16 __attribute__((vector_size(128)));
typedef uint32_t hvx_conv_u32 __attribute__((vector_size(128)));

static inline HVX_Vector Q6_Vhf_equals_Vh(HVX_Vector x) {
    hvx_conv_u16 mag = (hvx_conv_u16) Q6_Vh_vabs_Vh(x);
    hvx_conv_u16 clz = (hvx_conv_u16) Q6_Vuh_vcl0_Vuh((HVX_Vector) mag);
    hvx_conv_u16 norm = (hvx_conv_u16) Q6_Vh_vasl_VhVh((HVX_Vector) mag, (HVX_Vector) clz);
    hvx_conv_u16 sig = norm >> 5;
    hvx_conv_u16 inc = ((norm & 31) + 15 + (sig & 1)) >> 5;
    hvx_conv_u16 bits = ((29 - clz) << 10) + sig + inc;
    return (HVX_Vector) ((bits | ((hvx_conv_u16) x & 0x8000)) & (hvx_conv_u16) (mag != 0));
}

static inline HVX_Vector Q6_Vsf_equals_Vw(HVX_Vector x) {
    hvx_conv_u32 mag = (hvx_conv_u32) Q6_Vw_vabs_Vw(x);
    hvx_conv_u32 clz = (hvx_conv_u32) Q6_Vuw_vcl0_Vuw((HVX_Vector) mag);
    hvx_conv_u32 norm = (hvx_conv_u32) Q6_Vw_vasl_VwVw((HVX_Vector) mag, (HVX_Vector) clz);
    hvx_conv_u32 sig = norm >> 8;
    hvx_conv_u32 inc = ((norm & 255) + 127 + (sig & 1)) >> 8;
    hvx_conv_u32 bits = ((157 - clz) << 23) + sig + inc;
    return (HVX_Vector) ((bits | ((hvx_conv_u32) x & 0x80000000u)) & (hvx_conv_u32) (mag != 0));
}

// Restore the implicit one, shift by the unbiased exponent and truncate.
// Mask magnitudes below one and saturate out-of-range values before signing.
static inline HVX_Vector Q6_Vh_equals_Vhf(HVX_Vector x) {
    hvx_conv_u16 exp = ((hvx_conv_u16) x >> 10) & 31;
    hvx_conv_u16 sig = ((hvx_conv_u16) x & 1023) | 1024;
    hvx_conv_u16 sign = (hvx_conv_u16) Q6_Vh_vasr_VhR(x, 15);
    hvx_conv_u16 mag = (hvx_conv_u16) Q6_Vh_vasl_VhVh((HVX_Vector) sig, (HVX_Vector) (exp - 25));
    mag &= (hvx_conv_u16) (exp >= 15);
    mag = (hvx_conv_u16) Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VhVh((HVX_Vector) exp, Q6_Vh_vsplat_R(29)),
                                  (HVX_Vector) (32767 - sign), (HVX_Vector) mag);
    return (HVX_Vector) ((mag ^ sign) - sign);
}

static inline HVX_Vector Q6_Vw_equals_Vsf(HVX_Vector x) {
    hvx_conv_u32 exp = ((hvx_conv_u32) x >> 23) & 255;
    hvx_conv_u32 sig = ((hvx_conv_u32) x & 0x7fffff) | 0x800000;
    hvx_conv_u32 sign = (hvx_conv_u32) Q6_Vw_vasr_VwR(x, 31);
    hvx_conv_u32 mag = (hvx_conv_u32) Q6_Vw_vasl_VwVw((HVX_Vector) sig, (HVX_Vector) (exp - 150));
    mag &= (hvx_conv_u32) (exp >= 127);
    mag = (hvx_conv_u32) Q6_V_vmux_QVV(Q6_Q_vcmp_gt_VwVw((HVX_Vector) exp, Q6_V_vsplat_R(157)),
                                  (HVX_Vector) (0x7fffffff - sign), (HVX_Vector) mag);
    return (HVX_Vector) ((mag ^ sign) - sign);
}
