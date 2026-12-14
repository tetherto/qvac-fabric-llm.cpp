// provided("chatterbox.relpos"): the S3Gen encoder's relative position table.
//
// scripts/chatterbox_coreml_models.py projects a sinusoidal table through
// each conformer block's linear_pos weight when it builds the encoder at a
// fixed width L (Encoder.__init__), and the projected [2L - 1, 512] tables
// are weights of the exported program. The table is compute_pos_emb of
// chatterbox_tts.cpp (relative_positions in the exporter): row r holds
// relative position p = (L - 1) - r, with
//
//   table[r, 2i]     = sin(p * div_i)
//   table[r, 2i + 1] = cos(p * div_i),   div_i = exp(-(2i * ln(10000) / 512))
//
// evaluated in double and rounded once to float32, as the exporter does. A
// row depends only on its position, so the table of a narrower width L' is
// the rows [L - L', L + L' - 1) of this one: a template declares the table of
// its widest length (shape [2L - 1, 512]) and slices every width's rows from
// it; the recipe's matmul() applies the projection. The table reads no
// tensor, so its call lists no dependency. libm and NumPy may round sin, cos
// or exp differently in the last place of a double, which can move a value
// by one float32 ulp (the recipe language marks provided() blobs `ulp`).

#include "chatterbox.h"

#include "qvac_coreml/recipe.h"

#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace QVAC_COREML_NS {
namespace chatterbox_provided {
namespace {

constexpr char RELPOS_KEY[] = "chatterbox.relpos";
constexpr double POSITION_BASE = 10000.0;

using recipe::ProvidedCall;
using recipe::TensorSource;

Error relpos(TensorSource &, const ProvidedCall & call, std::vector<float> & out) {
    if (call.shape.size() != 2 || call.shape[0] < 1 || call.shape[0] % 2 == 0 || call.shape[1] < 2 ||
        call.shape[1] % 2 != 0) {
        return Error::deterministic(std::string(RELPOS_KEY) +
                                    ": the declared shape must be [2L - 1, D] with L >= 1 and an even D");
    }
    if (!call.tensors.empty() || !call.meta.empty()) {
        return Error::deterministic(std::string(RELPOS_KEY) + " reads no tensor or metadata");
    }
    const int64_t rows = call.shape[0];
    const int64_t width = call.shape[1];
    const int64_t length = (rows + 1) / 2;
    std::vector<double> div(static_cast<size_t>(width / 2));
    for (int64_t i = 0; i < width / 2; ++i) {
        // np.exp(-(np.arange(0, width, 2) * log(10000) / width)), in that order.
        const double k = static_cast<double>(2 * i);
        div[static_cast<size_t>(i)] = std::exp(-(k * std::log(POSITION_BASE) / static_cast<double>(width)));
    }
    out.assign(static_cast<size_t>(rows * width), 0.0f);
    for (int64_t r = 0; r < rows; ++r) {
        const double p = static_cast<double>(length - 1 - r);
        float * row = out.data() + r * width;
        for (int64_t i = 0; i < width / 2; ++i) {
            const double a = p * div[static_cast<size_t>(i)];
            row[2 * i] = static_cast<float>(std::sin(a));
            row[2 * i + 1] = static_cast<float>(std::cos(a));
        }
    }
    return {};
}

// The host tool links this file directly; registering on load gives it the
// key without a call. The tts library calls register_all() itself.
[[maybe_unused]] const bool registered_on_load = (register_all(), true);

}  // namespace

void register_all() { recipe::register_provided(RELPOS_KEY, &relpos); }

}  // namespace chatterbox_provided
}  // namespace QVAC_COREML_NS
