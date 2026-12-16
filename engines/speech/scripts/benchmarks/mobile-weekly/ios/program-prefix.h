#ifndef SPEECH_BENCH_PROGRAM_PREFIX_H
#define SPEECH_BENCH_PROGRAM_PREFIX_H

#include <stdlib.h>

enum { BENCH_SHELL_UNAVAILABLE_STATUS = -1 };

static inline int bench_shell_unavailable(const char *command) {
    (void)command;
    return BENCH_SHELL_UNAVAILABLE_STATUS;
}

#define system(command) bench_shell_unavailable(command)

#endif
