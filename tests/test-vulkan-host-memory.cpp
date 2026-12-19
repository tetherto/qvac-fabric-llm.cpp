#include "ggml-vulkan/ggml-vulkan-host-memory.h"

#include <cstdio>

namespace {

int failures = 0;

void check(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        ++failures;
    }
}

}

int main() {
    check(ggml_vk_prefer_host_memory_wanted(nullptr, true), "unset: on for the measured part");
    check(!ggml_vk_prefer_host_memory_wanted(nullptr, false), "unset: off for other devices");
    check(!ggml_vk_prefer_host_memory_wanted("0", true), "0 turns it off on the measured part");
    check(ggml_vk_prefer_host_memory_wanted("1", false), "1 turns it on elsewhere");
    check(ggml_vk_prefer_host_memory_wanted("", false), "any value other than 0 turns it on");
    if (failures == 0) {
        std::puts("test-vulkan-host-memory: all checks passed");
    }
    return failures == 0 ? 0 : 1;
}
