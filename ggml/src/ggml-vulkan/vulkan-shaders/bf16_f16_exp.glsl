// The power-of-two f16 scale of a BF16 weight, from its largest finite biased exponent: the weight is scaled by 2^a_exp
// and the GEMM result by 2^-a_exp.

const int F16_TOP_EXP = 142;        // 2^15: every BF16 value of this binade fits f16
const int F32_MIN_NORMAL_EXP = -126;
const uint BF16_EXP_SHIFT = 7;
const uint EXP_MASK = 0xFFu;

// infinities and NaNs keep their value through the scaling, so they do not set it
uint finite_exp(const uint biased) { return biased == EXP_MASK ? 0u : biased; }
uint bf16_finite_exp(const uint bits) { return finite_exp((bits >> BF16_EXP_SHIFT) & EXP_MASK); }

// the largest weight lands in the top f16 binade; capped so that 2^-a_exp stays a normal float
int weight_scale_exp(const uint max_exp) { return min(F16_TOP_EXP - int(max_exp), -F32_MIN_NORMAL_EXP); }
