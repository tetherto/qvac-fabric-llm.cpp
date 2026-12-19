// run_child_process(), the device gates' way of running one Engine per
// process: the payload and how the child ended, and a child whose exit status
// could not be collected (waitpid failed) never reads as a clean exit.

#include "spawn_child.h"

#include <cerrno>
#include <cstdio>
#include <string>

#include <signal.h>

namespace {

int failures = 0;

void check(bool ok, const std::string & what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what.c_str());
        ++failures;
    }
}

parakeet_test::ChildRun sh(const std::string & script) {
    return parakeet_test::run_child_process({"/bin/sh", "-c", script});
}

}  // namespace

int main() {
    using parakeet_test::ChildRun;
    {
        const ChildRun r = sh("printf ok >&3; exit 0");
        check(r.spawned && r.wait_error == 0 && r.payload == "ok", "clean child: payload");
        check(r.exited_cleanly() && r.how() == "exited with status 0", "clean child: " + r.how());
    }
    {
        const ChildRun r = sh("printf ok >&3; exit 9");
        check(r.payload == "ok" && !r.exited_cleanly(), "failing child: not clean");
        check(r.how() == "exited with status 9", "failing child: " + r.how());
    }
    {
        const ChildRun r = sh("kill -9 $$");
        check(!r.exited_cleanly() && r.how().rfind("was killed by signal 9", 0) == 0, "killed child: " + r.how());
    }
    {
        // With SIGCHLD ignored the kernel reaps the child itself, so waitpid
        // fails (ECHILD) and leaves the status as it was: zero, which reads as
        // a clean exit unless the failure is recorded.
        struct sigaction ignore = {};
        struct sigaction old = {};
        ignore.sa_handler = SIG_IGN;
        sigemptyset(&ignore.sa_mask);
        sigaction(SIGCHLD, &ignore, &old);
        const ChildRun r = sh("printf ok >&3; exit 9");
        sigaction(SIGCHLD, &old, nullptr);
        check(r.spawned && r.payload == "ok", "unwaitable child: payload");
        check(r.wait_error == ECHILD, "unwaitable child: wait_error " + std::to_string(r.wait_error));
        check(!r.exited_cleanly(), "unwaitable child counts as a clean exit");
        check(r.how().rfind("could not be waited for: ", 0) == 0, "unwaitable child: " + r.how());
    }
    {
        const ChildRun r = parakeet_test::run_child_process({"/nonexistent/qvac-no-such-binary"});
        check(!r.spawned && !r.exited_cleanly() && r.how().rfind("could not be started: ", 0) == 0,
              "missing binary: " + r.how());
    }
    if (failures != 0) return 1;
    std::printf("test-spawn-child: ok\n");
    return 0;
}
