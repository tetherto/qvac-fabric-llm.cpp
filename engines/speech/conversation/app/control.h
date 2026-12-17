#pragma once

#include "conversation/pipeline.h"

#include <atomic>
#include <string>
#include <thread>

namespace qvac::conversation::app {

class ControlCommands {
public:
    bool append(const char * bytes, std::size_t count);
private:
    std::string pending_;
    bool discard_line_ = false;
};

class SessionControl {
public:
    SessionControl(Cancellation & cancellation, bool control_stdin);
    ~SessionControl();
    const std::atomic<bool> & stop() const noexcept { return stop_; }
private:
    Cancellation & cancellation_;
    bool control_stdin_;
    std::atomic<bool> stop_{false};
    std::atomic<bool> done_{false};
    std::thread watcher_;
    using SignalHandler = void (*)(int);
    SignalHandler previous_handler_;
    void watch();
    void request_stop();
};

} // namespace qvac::conversation::app
