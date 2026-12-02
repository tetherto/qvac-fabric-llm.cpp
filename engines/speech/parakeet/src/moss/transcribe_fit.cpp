#include "moss/transcribe_fit.h"
#include "fit_util.h"
#include "moss/transcribe_audio.h"
#include "moss/transcribe_coreml.h"
#include "moss/transcribe_networks.h"
#include "moss/transcribe_request.h"
#include "parakeet/moss_transcribe_fit.h"
#include "parakeet_ctc.h"

#ifdef PARAKEET_USE_COREML
#include "coreml/parakeet-encoder.h"
#include "moss/transcribe_coreml_slot.h"
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <sstream>
#include <stdexcept>

namespace parakeet::moss {
namespace {

using detail::TranscribeMemory;
using fitutil::sat_add;
using fitutil::sat_mul;
constexpr uint64_t VECTOR_CAPACITY_FACTOR = 2;
constexpr uint64_t TRANSCRIPT_COPIES = 4;
constexpr int MAX_THREADS = 1024;

struct Workload {
    size_t samples;
    int audio_tokens;
    int limit;
    std::vector<int32_t> prompt;
};

void merge_memory(TranscribeMemory & peak, const TranscribeMemory & phase) {
    peak.device_bytes = std::max(peak.device_bytes, phase.device_bytes);
    peak.host_compute_bytes = std::max(peak.host_compute_bytes, phase.host_compute_bytes);
    peak.host_bytes = std::max(peak.host_bytes, phase.host_bytes);
    peak.cpu_work_bytes = std::max(peak.cpu_work_bytes, phase.cpu_work_bytes);
}

bool resolve_workload(FitResult & result, const detail::TranscribeConfig & config,
                      const detail::TranscribeTokenizer & tokenizer, const TranscribeRequest & request,
                      double seconds, Workload & workload) {
    const long double samples = std::ceil((long double) seconds * config.audio.sample_rate);
    const uint64_t max_samples = sat_mul(config.text.n_ctx_train, config.samples_per_token());
    if (samples > max_samples || samples >= (long double) std::numeric_limits<size_t>::max()) {
        result.reason = "workload-too-large";
        return false;
    }
    workload.samples = (size_t) samples;
    workload.audio_tokens = detail::transcribe_audio_tokens(config, workload.samples);
    workload.limit = detail::resolved_transcribe_limit(config, request);
    if (workload.limit > config.text.n_ctx_train || workload.audio_tokens > config.text.n_ctx_train - workload.limit) {
        result.reason = "workload-too-large";
        return false;
    }
    workload.prompt = detail::transcribe_prompt(config, tokenizer, workload.audio_tokens,
        detail::resolved_transcribe_prompt(config, request));
    if (workload.prompt.size() + (uint64_t) workload.limit > (uint64_t) config.text.n_ctx_train) {
        result.reason = "workload-too-large";
        return false;
    }
    return true;
}

TranscribeMemory measure_encoder(detail::TranscribeModel & model, const Workload & workload) {
    const size_t chunk = (size_t) model.config().audio.chunk_samples;
    const int tokens = detail::transcribe_chunk_tokens(model.config(), std::min(workload.samples, chunk));
    auto peak = detail::measure_audio_chunk(model, tokens);
    const size_t tail = workload.samples % chunk;
    if (workload.samples > chunk && tail > 0) {
        merge_memory(peak, detail::measure_audio_chunk(model, detail::transcribe_chunk_tokens(model.config(), tail)));
    }
    return peak;
}

TranscribeMemory measure_prefill(detail::TranscribeDecoder & decoder, const detail::TranscribeConfig & config,
                                 const Workload & workload) {
    TranscribeMemory peak;
    constexpr size_t batch = detail::TRANSCRIBE_PREFILL_BATCH_TOKENS;
    for (size_t first = 0; first < workload.prompt.size(); first += batch) {
        const size_t count = std::min(batch, workload.prompt.size() - first);
        const auto begin = workload.prompt.begin() + (std::ptrdiff_t) first;
        const bool audio = std::find(begin, begin + (std::ptrdiff_t) count, config.tokens.audio_pad)
            != begin + (std::ptrdiff_t) count;
        merge_memory(peak, decoder.measure_batch((int) first, (int) count, audio,
            first + count == workload.prompt.size()));
    }
    if (workload.limit > 1) {
        merge_memory(peak, decoder.measure_batch((int) workload.prompt.size() + workload.limit - 2, 1, false, true));
    }
    return peak;
}

uint64_t mel_storage(const detail::TranscribeAudioConfig & audio) {
    const uint64_t bins = audio.n_fft / 2 + 1;
    return sat_add(sat_mul(sat_mul(bins, audio.n_mels), sizeof(float)),
        sat_mul(audio.n_fft, sizeof(float) + sizeof(std::complex<float>)));
}

uint64_t encoder_payload(const detail::TranscribeConfig & config) {
    const auto & audio = config.audio;
    const uint64_t bins = audio.n_fft / 2 + 1;
    const uint64_t mel = sat_mul(audio.chunk_frames, audio.n_mels);
    const uint64_t power = sat_mul(audio.chunk_frames, bins);
    const uint64_t padded = sat_add(audio.chunk_samples, audio.n_fft);
    const uint64_t fft = sat_mul(audio.n_fft, sizeof(float) + sizeof(std::complex<float>) * 2);
    const uint64_t embeddings = sat_mul(config.encoder.n_ctx / config.merge_size, config.text.n_embd);
    return sat_add(fft, sat_mul(sat_add(sat_add(mel, power), sat_add(padded, embeddings)), sizeof(float)));
}

uint64_t decoder_payload(const detail::TranscribeModel & model, const Workload & workload,
                         const detail::TranscribeTokenizer & tokenizer) {
    const auto & config = model.config();
    const uint64_t batch = std::min<size_t>(detail::TRANSCRIBE_PREFILL_BATCH_TOKENS, workload.prompt.size());
    const uint64_t mask = detail::transcribe_mask_bytes(model, (int64_t) workload.prompt.size(), (int64_t) batch);
    const uint64_t host_rows = model.embeds_on_host() ? config.text.n_embd : 0;
    const uint64_t input = sat_mul(sat_mul(batch, config.text.n_embd + host_rows + 2), sizeof(float));
    uint64_t bytes = sat_add(sat_add(mask, input), sat_mul(batch, sizeof(int32_t) * 2));
    bytes = sat_add(bytes, sat_mul(config.text.vocab, sizeof(float) * 2));
    bytes = sat_add(bytes, sat_mul(workload.limit, sizeof(int32_t) * VECTOR_CAPACITY_FACTOR));
    bytes = sat_add(bytes, sat_mul(sat_mul(workload.limit, tokenizer.max_piece_bytes()), TRANSCRIPT_COPIES));
    bytes = sat_add(bytes, sat_mul(workload.limit, sizeof(TranscriptSegment) * VECTOR_CAPACITY_FACTOR));
    return bytes;
}

void measure_workload(FitResult & result, detail::TranscribeModel & model,
                      const detail::TranscribeTokenizer & tokenizer, const Workload & workload) {
    const auto & config = model.config();
    const auto encoder = measure_encoder(model, workload);
    detail::TranscribeDecoder decoder(model, (int) workload.prompt.size() + workload.limit);
    result.device.decoder_state_bytes = decoder.measure_cache();
    const auto decode = measure_prefill(decoder, config, workload);
    result.device.encoder_compute_bytes = encoder.device_bytes;
    result.device.decoder_compute_bytes = decode.device_bytes > encoder.device_bytes
        ? decode.device_bytes - encoder.device_bytes : 0;
    uint64_t resident = sat_add(tokenizer.storage_bytes(), mel_storage(config.audio));
    resident = sat_add(resident, sat_mul(workload.samples, sizeof(float)));
    resident = sat_add(resident, sat_mul(workload.prompt.capacity(), sizeof(int32_t)));
    resident = sat_add(resident, sat_mul(sat_mul(workload.audio_tokens, config.text.n_embd),
        sizeof(float) * VECTOR_CAPACITY_FACTOR));
    const uint64_t encode_host = sat_add(encoder.host_bytes, encoder_payload(config));
    const uint64_t decode_host = sat_add(decode.host_bytes,
        sat_add(decoder.host_state_bytes(), decoder_payload(model, workload, tokenizer)));
    resident = sat_add(resident, std::max(encode_host, decode_host));
    resident = sat_add(resident, std::max(encoder.host_compute_bytes, decode.host_compute_bytes));
    resident = sat_add(resident,
                       std::max(encoder.cpu_work_bytes, decode.cpu_work_bytes));
    result.host_bytes = sat_add(result.host_bytes, resident);
}

// The Core ML encoder the engine would take (an adjacent bundle, the
// generated encoder, or none), priced through the shared runtime's slot
// (detail::transcribe_encoder_fit) and charged to host memory, so both the
// top-level verdict and coreml.fits include it. The route never depends on
// the Core ML cache, so the projection is the same before and after the
// first load. False, with the result an Error, when the charge has no
// estimate: a bundle without a readable weights file, or a device whose
// memory pool is not the host's.
bool apply_coreml(FitResult & result, const TranscribeOptions & options, const detail::TranscribeModel & model) {
    result.coreml.encoder_route = "none";
#ifdef PARAKEET_USE_COREML
    const CoremlSidecars sidecars(options.coreml, nullptr, false, detail::TRANSCRIBE_COREML_ENV_PREFIX);
    const auto & config = model.config();
    const detail::TranscribeEncoderWindow window{config.audio.n_mels, config.audio.chunk_frames,
                                                 config.encoder.n_ctx / config.merge_size, config.text.n_embd};
    const detail::TranscribeEncoderFit fit = detail::transcribe_encoder_fit(
        sidecars, options.model_path, window, model.encoder_parameters(), parakeet_coreml_declared_io_bytes);
    result.coreml.disabled_reason = fit.enabled ? std::string() : fit.disabled_reason;
    const bool prebuilt = fit.route == pcm::Route::prebuilt;
    if (!prebuilt && fit.route != pcm::Route::generate) return true;
    const uint64_t bytes =
        prebuilt && fit.weight_file_bytes == 0 ? 0 : sat_add(fit.charge.resident, fit.charge.transient);
    if (!detail::charge_coreml_encoder(result, bytes)) return false;
    result.coreml.encoder_route = prebuilt ? "prebuilt" : "generate";
    result.coreml.validated = fit.validated;
#else
    (void) options;
    (void) model;
    result.coreml.disabled_reason = "build";
#endif
    return true;
}

} // namespace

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
                               bool memory_degrade) {
    detail::finish_transcribe_fit(result, margin);
    result.ggml_required_bytes = sat_add(result.device.total_bytes, margin);
    if (result.device_shares_host_memory) {
        result.ggml_required_bytes = sat_add(result.ggml_required_bytes, ggml_host_bytes);
    }
    result.ggml_only_fits = result.ggml_required_bytes != std::numeric_limits<uint64_t>::max() &&
        result.ggml_required_bytes <= result.device_free_bytes;
    result.coreml.fits = result.fits;
    if (memory_degrade && !result.coreml.fits && result.ggml_only_fits && result.coreml.bytes > 0) {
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

FitResult fit_params(const TranscribeOptions & options, const TranscribeRequest & request,
                     double audio_seconds, uint64_t margin_bytes) {
    FitResult result;
    result.model_type = "moss-transcribe";
    if (options.model_path.empty() || options.n_threads < 1 || options.n_threads > MAX_THREADS ||
        !std::isfinite(audio_seconds) || audio_seconds <= 0 || request.max_new_tokens < 0 ||
        request.prompt.size() > detail::TRANSCRIBE_MAX_PROMPT_BYTES) {
        result.reason = "invalid-arguments";
        return result;
    }
#ifdef PARAKEET_USE_COREML
    // Core ML options the engine would refuse (an unknown compute_units, a
    // negative budget or wait) are the caller's to correct, not the model's.
    try {
        (void) resolve_parakeet_coreml(options.coreml, detail::TRANSCRIBE_COREML_ENV_PREFIX);
    } catch (const std::invalid_argument & error) {
        result.reason = "invalid-arguments";
        result.report = error.what();
        return result;
    }
#endif
    if (!options.backends_dir.empty()) ::parakeet::set_backends_directory(options.backends_dir);
    try {
        detail::TranscribeModel model(options.model_path, options.use_gpu, options.n_threads, options.backend, true);
        detail::validate_transcribe_encoder(model);
        detail::validate_transcribe_decoder(model);
        detail::TranscribeTokenizer tokenizer(model);
        Workload workload{};
        try {
            if (!resolve_workload(result, model.config(), tokenizer, request, audio_seconds, workload)) return result;
        } catch (const std::runtime_error & error) {
            result.reason = "invalid-arguments";
            result.report = error.what();
            return result;
        }
        result = model.measure_weights();
        result.model_type = "moss-transcribe";
        // A budget the host assessed fit with replaces the device's free
        // memory reading in both verdicts, as the engine's memory-degrade
        // compares against it.
        const bool budgeted = options.coreml.memory_budget_bytes.has_value() &&
            *options.coreml.memory_budget_bytes >= 0;
        if (budgeted) result.device_free_bytes = (uint64_t) *options.coreml.memory_budget_bytes;
        measure_workload(result, model, tokenizer, workload);
        const uint64_t ggml_host_bytes = result.host_bytes;
        if (!apply_coreml(result, options, model)) return result;
        detail::finish_coreml_fit(result, ggml_host_bytes, margin_bytes, budgeted);
    } catch (const std::exception & error) {
        const std::string message = error.what();
        result.reason = message.find("no compute backend") != std::string::npos ? "no-backend-device"
            : message.find("measurement") != std::string::npos ? "measurement-failed" : "model-unreadable";
        result.report = message;
    }
    return result;
}

}
