// The fit verdicts of MOSS-Transcribe, apart from the model measurement so
// the Core ML route tests can drive them with the encoder charges the slot
// glue projects.
#include "moss/transcribe_fit.h"
#include "fit_util.h"

#include <limits>
#include <sstream>

namespace parakeet::moss {

using fitutil::sat_add;

bool detail::charge_coreml_encoder(FitResult & result, uint64_t bytes) {
    if (bytes == 0 || !result.device_shares_host_memory) {
        result.status = FitStatus::Error;
        result.fits = false;
        result.reason = "coreml-memory-estimate-unavailable";
        result.report = bytes == 0
            ? "Core ML encoder bundle has no readable weights/weight.bin.\n"
            : "Core ML and ggml use separate memory pools; no common fit budget is available.\n";
        return false;
    }
    result.coreml.bytes = bytes;
    result.host_bytes = sat_add(result.host_bytes, bytes);
    return true;
}

bool detail::apply_coreml_encoder(FitResult & result, const CoremlEncoderProjection & projection) {
    result.coreml.disabled_reason = projection.disabled_reason;
    if (projection.route != "prebuilt" && projection.route != "generate") return true;
    if (!detail::charge_coreml_encoder(result, projection.bytes)) return false;
    result.coreml.encoder_route = projection.route;
    result.coreml.validated = projection.validated;
    return true;
}

void detail::finish_transcribe_fit(FitResult &result, uint64_t margin) {
  result.device.total_bytes =
      sat_add(result.device.weights_bytes,
              sat_add(result.device.decoder_state_bytes,
                      sat_add(result.device.encoder_compute_bytes,
                              result.device.decoder_compute_bytes)));
  uint64_t required = sat_add(result.device.total_bytes, margin);
  if (result.device_shares_host_memory)
    required = sat_add(required, result.host_bytes);
  result.fits = required != std::numeric_limits<uint64_t>::max() &&
                required <= result.device_free_bytes;
  result.status = result.fits ? FitStatus::Success : FitStatus::Failure;
  result.reason = result.fits ? "fits" : "does-not-fit";
  std::ostringstream report;
  report << "model: moss-transcribe\ndevice: " << result.device_name
         << "\nweights: " << result.device.weights_bytes
         << " bytes\nencoder compute: " << result.device.encoder_compute_bytes
         << " bytes\nKV cache: " << result.device.decoder_state_bytes
         << " bytes\nadditional decoder compute: "
         << result.device.decoder_compute_bytes
         << " bytes\nhost: " << result.host_bytes
         << " bytes\n";
  if (result.coreml.bytes > 0)
    report << "Core ML encoder (included in host): " << result.coreml.bytes << " bytes\n";
  report << "margin: " << margin << " bytes\nverdict: " << result.reason
         << '\n';
  result.report = report.str();
}

void detail::finish_coreml_fit(FitResult & result, uint64_t ggml_host_bytes, uint64_t margin,
                               std::optional<uint64_t> budget) {
    detail::finish_transcribe_fit(result, margin);
    result.ggml_required_bytes = sat_add(result.device.total_bytes, margin);
    if (result.device_shares_host_memory) {
        result.ggml_required_bytes = sat_add(result.ggml_required_bytes, ggml_host_bytes);
    }
    result.ggml_only_fits = result.ggml_required_bytes != std::numeric_limits<uint64_t>::max() &&
        result.ggml_required_bytes <= result.device_free_bytes;
    result.coreml.fits = result.fits;
    const uint64_t coreml_required = sat_add(result.ggml_required_bytes, result.coreml.bytes);
    if (budget && result.coreml.bytes > 0 && result.ggml_required_bytes <= *budget && coreml_required > *budget) {
        // Memory-degrade: against this budget the engine resolves Core ML off
        // ("memory") and runs on ggml, so the effective verdict is the ggml
        // one and host memory holds no Core ML charge. coreml.bytes keeps the
        // charge that did not fit.
        const uint64_t charge = result.coreml.bytes;
        result.host_bytes = ggml_host_bytes;
        result.coreml.bytes = 0;
        detail::finish_transcribe_fit(result, margin);
        result.coreml.bytes = charge;
        result.coreml.disabled_reason = "memory";
    }
    result.report += "core ml: " +
        (result.coreml.disabled_reason.empty() ? std::string("enabled") : result.coreml.disabled_reason) +
        ", encoder " + result.coreml.encoder_route +
        ", ggml-only verdict " + (result.ggml_only_fits ? "fits" : "does-not-fit") + "\n";
}

}  // namespace parakeet::moss
