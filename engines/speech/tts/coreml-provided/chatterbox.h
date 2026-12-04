#pragma once

// provided() implementations of the Chatterbox S3Gen Core ML templates.
// Compiled into the tts library's Core ML generator and into
// qvac-coreml-tool, each under its own QVAC_COREML_NS.

#ifndef QVAC_COREML_NS
#error "QVAC_COREML_NS must be defined"
#endif

namespace QVAC_COREML_NS {
namespace chatterbox_provided {

// Registers every Chatterbox provided() key (idempotent). The tts library
// calls it before it probes a Chatterbox template; the host tool registers
// on load.
void register_all();

}  // namespace chatterbox_provided
}  // namespace QVAC_COREML_NS
