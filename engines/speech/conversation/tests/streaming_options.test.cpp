#include "parakeet/streaming.h"

#include <stdexcept>

int main() {
    parakeet::StreamingOptions partials{16000, 2000, 10000, 2000, true};
    if (!partials.emit_partials || partials.auto_language_gate_ms != 0) {
        throw std::runtime_error("Legacy partial-stream aggregate changed meaning");
    }
    int received = 0;
    parakeet::StreamingOptions callback{16000, 2000, 10000, 2000, true,
        [&](const parakeet::StreamEvent &) { ++received; }};
    callback.on_event({});
    if (!callback.emit_partials || callback.auto_language_gate_ms != 0 || received != 1) {
        throw std::runtime_error("Legacy capturing callback aggregate changed meaning");
    }
}
