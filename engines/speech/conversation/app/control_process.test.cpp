#include "control.h"
#include "events.h"

#include <chrono>
#include <csignal>
#include <iostream>
#include <stdexcept>
#include <thread>

using namespace qvac::conversation;
using namespace qvac::conversation::app;

namespace {
constexpr auto process_test_timeout = std::chrono::seconds(5);
constexpr auto control_poll_interval = std::chrono::milliseconds(10);
constexpr std::size_t stalled_event_bytes = 2 * 1024 * 1024;
constexpr int maximum_backlog_attempts = 4096;

void await_stop(SessionControl & control, const Cancellation & cancellation) {
    const auto deadline = std::chrono::steady_clock::now() + process_test_timeout;
    while (!control.stop().load() && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(control_poll_interval);
    }
    if (!control.stop().load() || !cancellation.cancelled()) {
        throw std::runtime_error("Session did not observe cancellation");
    }
}

void signal_test(bool self_signal) {
    Cancellation cancellation;
    SessionControl control(cancellation, false);
    std::cerr << "ready\n" << std::flush;
    if (self_signal) std::raise(SIGINT);
    await_stop(control, cancellation);
}

void stalled_output_test(bool backlog) {
    Cancellation cancellation;
    SessionControl control(cancellation, !backlog);
    EventWriter events(true, std::cout, true);
    events.notice(std::string(stalled_event_bytes, 'x'));
    std::cerr << "ready\n" << std::flush;
    if (!backlog) { await_stop(control, cancellation); return; }
    try {
        for (int index = 0; index < maximum_backlog_attempts; ++index) events.notice("Pending notice");
    } catch (const std::runtime_error & error) {
        if (std::string(error.what()).find("backlog") != std::string::npos) return;
        throw;
    }
    throw std::runtime_error("Event backlog was not bounded");
}
}

int main(int argc, char ** argv) {
    try {
        const std::string mode = argc > 1 ? argv[1] : "signal-self";
        if (mode == "signal-self" || mode == "signal-external") signal_test(mode == "signal-self");
        else if (mode == "stop-stalled" || mode == "backlog-stalled") stalled_output_test(mode == "backlog-stalled");
        else throw std::invalid_argument("Unknown process test mode");
        return 0;
    } catch (const std::exception & error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
