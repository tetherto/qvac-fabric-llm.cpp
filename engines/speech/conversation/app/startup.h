#pragma once

#include "conversation/pipeline.h"

#include <functional>
#include <string>

namespace qvac::conversation::app {

using StartupStatus = std::function<void(const std::string &)>;

// Exercise native inference before microphone readiness without producing an
// application turn, changing conversation history, or publishing generated PCM.
// Return the synthesis sample rate, or zero if cancelled.
int warm_up_models(Recognizer & recognizer, LanguageModel & language_model,
                    Synthesizer & synthesizer, Cancellation & cancellation,
                    const StartupStatus & on_status = {});

} // namespace qvac::conversation::app
