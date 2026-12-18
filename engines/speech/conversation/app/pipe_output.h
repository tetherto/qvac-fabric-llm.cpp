#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <io.h>
#include <windows.h>
#else
#include <cerrno>
#include <fcntl.h>
#include <poll.h>
#include <pthread.h>
#include <signal.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace qvac::conversation::app {

// Only the event writer owns stdout while JSON output is enabled.
class PipeOutput {
public:
    explicit PipeOutput(bool use_stdout) {
        if (!use_stdout) return;
#ifdef _WIN32
        handle_ = GetStdHandle(STD_OUTPUT_HANDLE);
        if (GetFileType(handle_) != FILE_TYPE_PIPE) return;
        if (!GetNamedPipeHandleState(handle_, &original_mode_, nullptr, nullptr, nullptr, nullptr, 0)) {
            throw std::runtime_error("Could not query stdout pipe mode");
        }
        DWORD mode = PIPE_NOWAIT;
        if (!SetNamedPipeHandleState(handle_, &mode, nullptr, nullptr)) {
            throw std::runtime_error("Could not enable interruptible stdout pipe output");
        }
#else
        struct stat status{};
        if (fstat(STDOUT_FILENO, &status) != 0 || (!S_ISFIFO(status.st_mode) && !S_ISSOCK(status.st_mode))) return;
        original_mode_ = fcntl(STDOUT_FILENO, F_GETFL);
        if (original_mode_ < 0 || fcntl(STDOUT_FILENO, F_SETFL, original_mode_ | O_NONBLOCK) != 0) {
            throw std::runtime_error("Could not enable interruptible stdout pipe output");
        }
#endif
        active_ = true;
    }

    ~PipeOutput() {
        if (!active_) return;
#ifdef _WIN32
        SetNamedPipeHandleState(handle_, &original_mode_, nullptr, nullptr);
#else
        fcntl(STDOUT_FILENO, F_SETFL, original_mode_);
#endif
    }

    bool active() const noexcept { return active_; }

    void prepare_worker() {
#ifndef _WIN32
        if (active_) {
            sigset_t signals;
            sigemptyset(&signals);
            sigaddset(&signals, SIGPIPE);
            pthread_sigmask(SIG_BLOCK, &signals, nullptr);
        }
#endif
    }

    void request_shutdown() {
        deadline_.store(now_ms() + shutdown_grace_ms, std::memory_order_relaxed);
    }

    bool write_line(const std::string & line) {
        std::size_t offset = 0;
        while (offset < line.size()) {
#ifdef _WIN32
            DWORD written = 0;
            const auto count = static_cast<DWORD>(std::min(line.size() - offset, write_chunk_bytes));
            const bool success = WriteFile(handle_, line.data() + offset, count, &written, nullptr);
            const auto error = success ? ERROR_SUCCESS : GetLastError();
            if (success && written) { offset += written; continue; }
            if (!success && error != ERROR_NO_DATA && error != ERROR_PIPE_BUSY) {
                throw std::runtime_error("Native event pipe write failed: " + std::to_string(error));
            }
#else
            const auto written = ::write(STDOUT_FILENO, line.data() + offset, line.size() - offset);
            if (written > 0) { offset += static_cast<std::size_t>(written); continue; }
            if (written < 0 && errno == EINTR) continue;
            if (written < 0 && errno != EAGAIN && errno != EWOULDBLOCK) {
                throw std::runtime_error("Native event pipe write failed: " + std::to_string(errno));
            }
#endif
            if (shutdown_expired()) return false;
            wait_writable();
        }
        return true;
    }

private:
    static constexpr std::int64_t shutdown_grace_ms = 200;
    static constexpr int write_poll_ms = 10;
    static constexpr std::size_t write_chunk_bytes = 65536;
    bool active_ = false;
    std::atomic<std::int64_t> deadline_{0};
#ifdef _WIN32
    HANDLE handle_ = INVALID_HANDLE_VALUE;
    DWORD original_mode_ = 0;
#else
    int original_mode_ = 0;
#endif

    static std::int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    bool shutdown_expired() const {
        const auto deadline = deadline_.load(std::memory_order_relaxed);
        return deadline && now_ms() >= deadline;
    }

    static void wait_writable() {
#ifdef _WIN32
        std::this_thread::sleep_for(std::chrono::milliseconds(write_poll_ms));
#else
        pollfd output{STDOUT_FILENO, POLLOUT, 0};
        poll(&output, 1, write_poll_ms);
#endif
    }
};

} // namespace qvac::conversation::app
