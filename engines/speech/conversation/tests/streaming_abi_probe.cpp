#include "streaming_abi_probe.h"
#include "parakeet/streaming.h"

extern "C" bool conversation_accept_legacy_streaming_options(
    const parakeet::StreamingOptions * options, std::size_t caller_size) {
    if (caller_size != sizeof(parakeet::StreamingOptions)) return false;
    const auto copy = *options;
    if (copy.sample_rate != 16000 || copy.chunk_ms != 2000 ||
        copy.left_context_ms != 10000 || copy.right_lookahead_ms != 2000 ||
        !copy.emit_partials || !copy.on_event || !copy.enable_energy_vad ||
        copy.energy_vad_threshold_db != -30.0f || copy.energy_vad_window_ms != 40 ||
        copy.energy_vad_hangover_ms != 321) return false;
    copy.on_event({});
    return true;
}
