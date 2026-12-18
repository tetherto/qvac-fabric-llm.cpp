#pragma once

#include <cstring>

// GGML_VK_PREFER_HOST_MEMORY: "0" off, any other value on; unset: on for RADV gfx1151 with unified memory, where the
// device-local heap is far larger than the VRAM the driver reports and large allocations end up in VRAM-preferred memory
static inline bool ggml_vk_prefer_host_memory_wanted(const char * env, bool measured_part) {
    return env ? std::strcmp(env, "0") != 0 : measured_part;
}
