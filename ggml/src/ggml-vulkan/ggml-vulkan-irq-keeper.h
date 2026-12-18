#pragma once

#include "ggml.h"

#include <atomic>
#include <cctype>
#include <condition_variable>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <thread>

#ifndef _WIN32
#include <dirent.h>
#include <fstream>
#endif

// GGML_VK_IRQ_KEEPER: "0" off, other values on; unset: on for gfx1151, where every host wait on the GPU
// paid the deep idle exit of the CPU that takes its interrupts
static inline bool ggml_vk_irq_keeper_wanted(const char * env, bool default_on) {
    return env ? atoi(env) != 0 : default_on;
}

// the part the default-on setting was measured on
static inline bool ggml_vk_irq_keeper_measured_part(bool amd, const char * device_name) {
    return amd && strstr(device_name, "GFX1151") != nullptr;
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

// a core in deep idle wakes late for the device's completion interrupt (C3 exit is 350 us on Strix Halo), and every
// fence the host waits on pays that. the keeper thread spins on that core around the host's waits on the device
struct vk_irq_keeper {
    int64_t spin_cap_us = 0;
    int64_t grace_us    = 0;
    std::atomic<int>     waiters {0};
    std::atomic<int>     pollers {0};
    std::atomic<int64_t> wait_start_us {0};
    std::atomic<int64_t> last_wait_end_us {0};
    std::atomic<bool>    asleep {false};
    std::atomic<bool>    stop {false};
    std::mutex              mutex;
    std::condition_variable cv;
    std::thread             thread;
};

static inline void ggml_vk_irq_keeper_wake(vk_irq_keeper * k) {
    if (k->asleep.load()) {
        std::lock_guard<std::mutex> lock(k->mutex);
        k->cv.notify_one();
    }
}

// marks a host wait on the device for the keeper, if there is one
struct vk_irq_keeper_wait {
    vk_irq_keeper * k;

    explicit vk_irq_keeper_wait(vk_irq_keeper * k) : k(k) {
        if (!k) {
            return;
        }
        if (k->waiters.fetch_add(1) == 0) {
            k->wait_start_us.store(ggml_time_us());
        }
        ggml_vk_irq_keeper_wake(k);
    }

    ~vk_irq_keeper_wait() {
        if (!k) {
            return;
        }
        k->last_wait_end_us.store(ggml_time_us());
        k->waiters.fetch_sub(1);
    }
};

// marks the last part of a wait, where the host polls for the end of the graph
struct vk_irq_keeper_poll {
    vk_irq_keeper * k;

    explicit vk_irq_keeper_poll(vk_irq_keeper * k) : k(k) {
        if (!k) {
            return;
        }
        k->pollers.fetch_add(1);
        ggml_vk_irq_keeper_wake(k);
    }

    ~vk_irq_keeper_poll() {
        if (k) {
            k->pollers.fetch_sub(1);
        }
    }
};

static inline bool ggml_vk_irq_keeper_is_busy(const vk_irq_keeper * k) {
    return ggml_vk_irq_keeper_busy(k->waiters.load(), k->pollers.load(), ggml_time_us(), k->wait_start_us.load(),
                                   k->last_wait_end_us.load(), k->spin_cap_us, k->grace_us);
}

template<typename SpinBatch>
static inline void ggml_vk_irq_keeper_cycle(vk_irq_keeper * k, std::atomic<uint64_t> & spins, SpinBatch spin_batch) {
    {
        std::unique_lock<std::mutex> lock(k->mutex);
        k->asleep = true;
        k->cv.wait(lock, [k] { return k->stop.load() || ggml_vk_irq_keeper_is_busy(k); });
        k->asleep = false;
    }
    if (k->stop.load()) {
        return;
    }
    spins.fetch_add(1);
    while (!k->stop.load() && ggml_vk_irq_keeper_is_busy(k)) {
        spin_batch();
    }
}

// ends the keeper thread and waits for it; the keeper can be deleted afterwards
static inline void ggml_vk_irq_keeper_stop(vk_irq_keeper * k) {
    {
        std::lock_guard<std::mutex> lock(k->mutex);
        k->stop.store(true);
    }
    k->cv.notify_all();
    if (k->thread.joinable()) {
        k->thread.join();
    }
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
