#include <dlfcn.h>
#include <stdlib.h>

typedef void (*bench_exit_observer)(int code);
typedef void (*system_exit_function)(int code);

static const char *const SYSTEM_EXIT_SYMBOL = "exit";
static bench_exit_observer registered_observer = NULL;

__attribute__((visibility("default"))) void bench_observe_exit(bench_exit_observer observer) {
    registered_observer = observer;
}

__attribute__((visibility("default"), noreturn)) void exit(int code) {
    if (registered_observer != NULL) {
        registered_observer(code);
    }
    system_exit_function system_exit = (system_exit_function)dlsym(RTLD_NEXT, SYSTEM_EXIT_SYMBOL);
    system_exit(code);
    abort();
}
