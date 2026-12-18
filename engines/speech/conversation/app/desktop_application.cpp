#include "desktop_application.h"

#include <stdexcept>

#ifdef __APPLE__
#include <TargetConditionals.h>
#endif

#if defined(TARGET_OS_OSX) && TARGET_OS_OSX
#include <cerrno>
#include <crt_externs.h>
#include <spawn.h>
#include <sys/wait.h>
#endif

namespace qvac::conversation::app {

#if defined(TARGET_OS_OSX) && TARGET_OS_OSX
namespace {

const char * application_path(DesktopApplication application) {
    switch (application) {
        case DesktopApplication::calculator: return "/System/Applications/Calculator.app";
        case DesktopApplication::calendar: return "/System/Applications/Calendar.app";
        case DesktopApplication::notes: return "/System/Applications/Notes.app";
    }
    return nullptr;
}

bool open_application(DesktopApplication application) {
    const auto * path = application_path(application);
    if (!path) return false;
    char executable[] = "/usr/bin/open";
    char application_option[] = "-a";
    char * arguments[] = {executable, application_option, const_cast<char *>(path), nullptr};
    pid_t child;
    if (posix_spawn(&child, executable, nullptr, nullptr, arguments, *_NSGetEnviron()) != 0) return false;
    int status;
    pid_t waited;
    do {
        waited = waitpid(child, &status, 0);
    } while (waited == -1 && errno == EINTR);
    return waited == child && WIFEXITED(status) && WEXITSTATUS(status) == 0;
}

} // namespace
#endif

std::function<bool(DesktopApplication)> desktop_application_launcher() {
#if defined(TARGET_OS_OSX) && TARGET_OS_OSX
    return open_application;
#else
    throw std::invalid_argument("Desktop tools are available on macOS");
#endif
}

} // namespace qvac::conversation::app
