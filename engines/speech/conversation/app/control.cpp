#include "control.h"

#include <algorithm>
#include <chrono>
#include <csignal>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <poll.h>
#include <unistd.h>
#endif

namespace qvac::conversation::app {
namespace {
constexpr auto control_poll_interval = std::chrono::milliseconds(20);
constexpr std::size_t maximum_command_bytes = 128;
constexpr std::size_t read_buffer_bytes = 256;
static_assert(std::atomic<bool>::is_always_lock_free, "Signal handoff requires lock-free atomic access");
std::atomic<bool> interrupted{false};
void handle_interrupt(int) { interrupted.store(true, std::memory_order_relaxed); }

// Returns -1 at pipe EOF, 0 when no bytes are ready, otherwise bytes read.
int read_stdin(char * bytes, std::size_t capacity) {
#ifdef _WIN32
    const auto input = GetStdHandle(STD_INPUT_HANDLE);
    if (input == INVALID_HANDLE_VALUE || input == nullptr) return -1;
    if (GetFileType(input) != FILE_TYPE_PIPE) return 0;
    DWORD available = 0;
    if (!PeekNamedPipe(input, nullptr, 0, nullptr, &available, nullptr)) return -1;
    if (!available) return 0;
    DWORD read = 0;
    const auto requested = static_cast<DWORD>(std::min<std::size_t>(capacity, available));
    if (!ReadFile(input, bytes, requested, &read, nullptr)) return -1;
    return read ? static_cast<int>(read) : -1;
#else
    pollfd input{STDIN_FILENO, POLLIN, 0};
    const int ready = poll(&input, 1, 0);
    if (ready <= 0) return 0;
    if (!(input.revents & (POLLIN | POLLHUP))) return -1;
    const auto count = read(STDIN_FILENO, bytes, capacity);
    return count > 0 ? static_cast<int>(count) : -1;
#endif
}
}

bool ControlCommands::append(const char * bytes, std::size_t count) {
    for (std::size_t index = 0; index < count; ++index) {
        const char character = bytes[index];
        if (character == '\n') {
            const bool stop = !discard_line_ && (pending_ == "stop" || pending_ == "stop\r");
            pending_.clear();
            discard_line_ = false;
            if (stop) return true;
        } else if (!discard_line_) {
            if (pending_.size() == maximum_command_bytes) {
                pending_.clear();
                discard_line_ = true;
            } else pending_ += character;
        }
    }
    return false;
}

SessionControl::SessionControl(Cancellation & cancellation, bool control_stdin)
    : cancellation_(cancellation), control_stdin_(control_stdin) {
    interrupted.store(false, std::memory_order_relaxed);
    previous_handler_ = std::signal(SIGINT, handle_interrupt);
    watcher_ = std::thread([this] { watch(); });
}

SessionControl::~SessionControl() {
    done_.store(true);
    watcher_.join();
    std::signal(SIGINT, previous_handler_);
}

void SessionControl::request_stop() {
    stop_.store(true);
    cancellation_.cancel();
}

void SessionControl::watch() {
    ControlCommands commands;
    char bytes[read_buffer_bytes];
    while (!done_.load()) {
        if (interrupted.load(std::memory_order_relaxed)) { request_stop(); return; }
        if (control_stdin_) {
            const int count = read_stdin(bytes, sizeof(bytes));
            if (count < 0 || (count > 0 && commands.append(bytes, static_cast<std::size_t>(count)))) {
                request_stop();
                return;
            }
        }
        std::this_thread::sleep_for(control_poll_interval);
    }
}

} // namespace qvac::conversation::app
