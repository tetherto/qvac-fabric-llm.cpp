#pragma once

// Child processes for the Core ML device gates that run one Engine per
// process. A child re-executes the test binary (posix_spawn, a `--child` mode
// of its own) instead of continuing after fork(): a forked child that was not
// exec'd cannot reach MTLCompilerService, so ggml's Metal pipeline compile
// returns nil there and ggml aborts (seen on macOS 26 and 27).
//
// The child writes its payload to PAYLOAD_FD; its stdout and stderr stay the
// test's, so its logs show in the test output. The parent gets the payload and
// how the child ended (its exit status or the signal that killed it). A child
// whose status could not be collected (waitpid failed, e.g. with SIGCHLD
// ignored) never counts as a clean exit.

#ifndef _WIN32

#include <cerrno>
#include <csignal>
#include <cstring>
#include <spawn.h>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char ** environ;

namespace parakeet_test {

constexpr int PAYLOAD_FD = 3;

struct ChildRun {
    bool spawned = false;
    int spawn_error = 0;  // errno of a failed pipe or spawn
    int wait_error = 0;   // errno of a waitpid that did not return the child
    int status = 0;       // waitpid status; meaningful only when wait_error is 0
    std::string payload;

    bool exited_cleanly() const { return spawned && wait_error == 0 && WIFEXITED(status) && WEXITSTATUS(status) == 0; }

    // "exited with status 0", "was killed by signal 6 (Abort trap: 6)", ...
    std::string how() const {
        if (!spawned) return std::string("could not be started: ") + std::strerror(spawn_error);
        if (wait_error != 0) return std::string("could not be waited for: ") + std::strerror(wait_error);
        if (WIFEXITED(status)) return "exited with status " + std::to_string(WEXITSTATUS(status));
        if (WIFSIGNALED(status)) {
            const int sig = WTERMSIG(status);
            const char * name = strsignal(sig);
            return "was killed by signal " + std::to_string(sig) + (name ? std::string(" (") + name + ")" : "");
        }
        return "ended with wait status " + std::to_string(status);
    }
};

// Runs `args` (args[0] the executable: a path, or a name searched in PATH)
// with the environment of this process, and collects what it writes to
// PAYLOAD_FD until it ends.
inline ChildRun run_child_process(const std::vector<std::string> & args) {
    ChildRun r;
    if (args.empty()) {
        r.spawn_error = EINVAL;
        return r;
    }
    int fds[2];
    if (pipe(fds) != 0) {
        r.spawn_error = errno;
        return r;
    }
    posix_spawn_file_actions_t actions;
    posix_spawn_file_actions_init(&actions);
    // In this order, so either end of the pipe may already be PAYLOAD_FD.
    posix_spawn_file_actions_addclose(&actions, fds[0]);
    posix_spawn_file_actions_adddup2(&actions, fds[1], PAYLOAD_FD);
    if (fds[1] != PAYLOAD_FD) posix_spawn_file_actions_addclose(&actions, fds[1]);
    std::vector<char *> argv;
    argv.reserve(args.size() + 1);
    for (const std::string & a : args) argv.push_back(const_cast<char *>(a.c_str()));
    argv.push_back(nullptr);
    pid_t pid = 0;
    const char * exe = args[0].c_str();
    const int spawned = std::strchr(exe, '/') != nullptr
                            ? posix_spawn(&pid, exe, &actions, nullptr, argv.data(), environ)
                            : posix_spawnp(&pid, exe, &actions, nullptr, argv.data(), environ);
    posix_spawn_file_actions_destroy(&actions);
    close(fds[1]);
    if (spawned != 0) {
        close(fds[0]);
        r.spawn_error = spawned;
        return r;
    }
    r.spawned = true;
    char chunk[4096];
    for (;;) {
        const ssize_t n = read(fds[0], chunk, sizeof(chunk));
        if (n > 0) {
            r.payload.append(chunk, static_cast<size_t>(n));
        } else if (n < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    close(fds[0]);
    pid_t waited;
    do {
        waited = waitpid(pid, &r.status, 0);
    } while (waited < 0 && errno == EINTR);
    if (waited != pid) r.wait_error = waited < 0 ? errno : ECHILD;
    return r;
}

// In the child: writes the payload to PAYLOAD_FD.
inline void write_payload(const std::string & payload) {
    for (size_t off = 0; off < payload.size();) {
        const ssize_t n = write(PAYLOAD_FD, payload.data() + off, payload.size() - off);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) break;
        off += static_cast<size_t>(n);
    }
    close(PAYLOAD_FD);
}

}  // namespace parakeet_test

#endif  // _WIN32
