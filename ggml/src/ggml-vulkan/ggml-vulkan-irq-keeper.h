#pragma once

#include <cctype>
#include <cstdint>
#include <cstdlib>
#include <string>

#ifndef _WIN32
#include <dirent.h>
#include <fstream>
#endif

// GGML_VK_IRQ_KEEPER: "0" off, other values on; unset: on for AMD integrated GPUs, where every host wait on the GPU
// paid the deep idle exit of the CPU that takes its interrupts
static inline bool ggml_vk_irq_keeper_wanted(const char * env, bool amd_integrated) {
    return env ? atoi(env) != 0 : amd_integrated;
}

// the first CPU of a kernel CPU list such as "12", "12-13" or "0-3,8"; -1 when the list names none
static inline int ggml_vk_first_cpu_of_list(const std::string & list) {
    size_t i = 0;
    while (i < list.size() && isspace((unsigned char) list[i])) {
        ++i;
    }
    if (i == list.size() || !isdigit((unsigned char) list[i])) {
        return -1;
    }
    int cpu = 0;
    for (; i < list.size() && isdigit((unsigned char) list[i]); ++i) {
        cpu = cpu * 10 + (list[i] - '0');
    }
    return cpu;
}

// the keeper spins while the host is in the last part of a wait (polling), in the first spin_cap_us of a wait, and for
// grace_us after a wait, which covers the host work between the graphs of one step. a long wait (a prefill) spins only
// at its start and end, so the spinning core does not take package power from the GPU for the whole of it
static inline bool ggml_vk_irq_keeper_busy(int waiters, int pollers, int64_t now_us, int64_t wait_start_us,
                                           int64_t last_wait_end_us, int64_t spin_cap_us, int64_t grace_us) {
    if (pollers > 0) {
        return true;
    }
    if (waiters > 0) {
        return now_us - wait_start_us < spin_cap_us;
    }
    return now_us - last_wait_end_us < grace_us;
}

#ifndef _WIN32
static inline std::string ggml_vk_read_first_line(const std::string & path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    return line;
}

// the CPU that takes every MSI interrupt of the PCI device, from <sys_root>/bus/pci/devices/<pci_id>/msi_irqs and
// <proc_root>/irq/N/effective_affinity_list; -1 when a step is missing or unreadable, or the interrupts are split
static inline int ggml_vk_irq_cpu(const std::string & sys_root, const std::string & proc_root, const std::string & pci_id) {
    DIR * dir = opendir((sys_root + "/bus/pci/devices/" + pci_id + "/msi_irqs").c_str());
    if (!dir) {
        return -1;
    }
    int  cpu = -1;
    bool ok  = true;
    for (struct dirent * e = readdir(dir); e && ok; e = readdir(dir)) {
        if (!isdigit((unsigned char) e->d_name[0])) {
            continue;
        }
        const int c = ggml_vk_first_cpu_of_list(ggml_vk_read_first_line(proc_root + "/irq/" + e->d_name + "/effective_affinity_list"));
        ok  = c >= 0 && (cpu < 0 || c == cpu);
        cpu = c;
    }
    closedir(dir);
    return ok ? cpu : -1;
}
#endif
