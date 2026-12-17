#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-vulkan/ggml-vulkan-irq-keeper.h"

#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifndef _WIN32
#include <sys/stat.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

namespace {

constexpr int64_t GRACE_US    = 2000;
constexpr int64_t SPIN_CAP_US = 50000;
constexpr auto    KEEPER_STEP_TIMEOUT = std::chrono::seconds(10);

void check(bool ok, const char * what) {
    if (!ok) {
        throw std::runtime_error(what);
    }
}

void check_cpu_lists() {
    check(ggml_vk_first_cpu_of_list("12") == 12, "single CPU");
    check(ggml_vk_first_cpu_of_list("12\n") == 12, "trailing newline");
    check(ggml_vk_first_cpu_of_list("12-13") == 12, "range");
    check(ggml_vk_first_cpu_of_list("0-3,8") == 0, "range then CPU");
    check(ggml_vk_first_cpu_of_list("12,28") == 12, "CPU pair");
    check(ggml_vk_first_cpu_of_list(" 7") == 7, "leading space");
    check(ggml_vk_first_cpu_of_list("") == -1, "empty list");
    check(ggml_vk_first_cpu_of_list("\n") == -1, "blank line");
    check(ggml_vk_first_cpu_of_list("x") == -1, "no digits");
}

void check_default_rule() {
    check(ggml_vk_irq_keeper_wanted(nullptr, true), "unset: on when the default says so");
    check(!ggml_vk_irq_keeper_wanted(nullptr, false), "unset: off when the default says so");
    check(!ggml_vk_irq_keeper_wanted("0", true), "0 turns it off");
    check(ggml_vk_irq_keeper_wanted("1", false), "1 turns it on");
    check(ggml_vk_irq_keeper_measured_part(true, "AMD Radeon Graphics (RADV GFX1151)"), "gfx1151 is the measured part");
    check(!ggml_vk_irq_keeper_measured_part(true, "AMD Radeon Graphics (RADV GFX1100)"), "other AMD parts default off");
    check(!ggml_vk_irq_keeper_measured_part(false, "GFX1151"), "a non-AMD vendor never matches");
}

bool busy(int waiters, int pollers, int64_t now, int64_t start, int64_t last_end) {
    return ggml_vk_irq_keeper_busy(waiters, pollers, now, start, last_end, SPIN_CAP_US, GRACE_US);
}

void check_busy_rule() {
    const int64_t t = 10 * SPIN_CAP_US;
    check(busy(1, 0, t + SPIN_CAP_US - 1, t, 0), "spins in the first part of a wait");
    check(!busy(1, 0, t + SPIN_CAP_US, t, 0), "sleeps once a wait outlasts the cap");
    check(busy(1, 1, t + 10 * SPIN_CAP_US, t, 0), "spins while the host polls, however long the wait");
    check(busy(0, 0, t + GRACE_US - 1, 0, t), "spins inside the grace period after a wait");
    check(!busy(0, 0, t + GRACE_US, 0, t), "sleeps once the grace period ends");
    check(!busy(0, 0, t, 0, 0), "sleeps before the first wait");
}

// false if the flag is still clear after KEEPER_STEP_TIMEOUT, so a broken keeper fails fast
bool wait_for_flag(const std::atomic<bool> & flag) {
    const auto deadline = std::chrono::steady_clock::now() + KEEPER_STEP_TIMEOUT;
    while (!flag.load()) {
        if (std::chrono::steady_clock::now() > deadline) {
            return false;
        }
        std::this_thread::yield();
    }
    return true;
}

// a stuck keeper thread cannot be joined, so a failed step reports and aborts instead of unwinding
void require_keeper_step(bool ok, const char * what) {
    if (!ok) {
        std::fprintf(stderr, "test-vulkan-irq-keeper: %s\n", what);
        std::abort();
    }
}

void check_controlled_wait() {
    ggml_time_init();
    vk_irq_keeper keeper; // zero cap and grace: only an active poll can wake the keeper
    vk_irq_keeper_wait wait(&keeper);
    std::atomic<uint64_t> spins {0};
    std::atomic<bool> spun {false};
    std::thread worker([&] {
        ggml_vk_irq_keeper_cycle(&keeper, spins, [&] { spun.store(true); });
    });
    require_keeper_step(wait_for_flag(keeper.asleep), "the keeper did not go to sleep");
    {
        vk_irq_keeper_poll poll(&keeper);
        require_keeper_step(wait_for_flag(spun), "the keeper did not spin for a host poll");
    }
    worker.join();
    check(spins.load() == 1, "expected one spin transition during the controlled host poll");
}

// stopping a sleeping keeper ends its thread, and the keeper can then be deleted
void check_stop_joins() {
    ggml_time_init();
    vk_irq_keeper keeper;
    std::atomic<uint64_t> spins {0};
    keeper.thread = std::thread([&] {
        while (!keeper.stop.load()) {
            ggml_vk_irq_keeper_cycle(&keeper, spins, [] {});
        }
    });
    require_keeper_step(wait_for_flag(keeper.asleep), "the keeper did not go to sleep");
    ggml_vk_irq_keeper_stop(&keeper);
    check(!keeper.thread.joinable(), "the keeper thread was not joined");
    check(spins.load() == 0, "a stopped keeper must not spin");
}

#ifndef _WIN32
// a throwaway sysfs and procfs layout under a temporary directory
struct fixture {
    std::string root;
    std::vector<std::string> files;
    std::vector<std::string> dirs;

    fixture() {
        char tmpl[] = "/tmp/test-vk-irq-keeper-XXXXXX";
        check(mkdtemp(tmpl) != nullptr, "cannot create a fixture directory");
        root = tmpl;
    }

    ~fixture() {
        for (const auto & f : files) {
            unlink(f.c_str());
        }
        for (auto it = dirs.rbegin(); it != dirs.rend(); ++it) {
            rmdir(it->c_str());
        }
        rmdir(root.c_str());
    }

    void make_dirs(const std::string & rel) {
        std::string path = root;
        size_t pos = 0;
        while (pos != std::string::npos) {
            const size_t next = rel.find('/', pos + 1);
            path = root + rel.substr(0, next);
            if (mkdir(path.c_str(), 0755) == 0) {
                dirs.push_back(path);
            }
            pos = next;
        }
    }

    void write(const std::string & rel, const std::string & text) {
        const size_t slash = rel.rfind('/');
        make_dirs(rel.substr(0, slash));
        std::ofstream(root + rel) << text;
        files.push_back(root + rel);
    }

    void msi(const char * irq, const char * affinity) {
        write(std::string("/sys/bus/pci/devices/0000:bd:00.0/msi_irqs/") + irq, "msix\n");
        if (affinity) {
            write(std::string("/proc/irq/") + irq + "/effective_affinity_list", affinity);
        }
    }

    int lookup() const {
        return ggml_vk_irq_cpu(root + "/sys", root + "/proc", "0000:bd:00.0");
    }
};

void check_lookup() {
    {
        fixture f;
        check(f.lookup() == -1, "no msi_irqs directory: off");
        f.msi("176", "12\n");
        check(f.lookup() == 12, "one vector");
        f.msi("177", "12\n");
        check(f.lookup() == 12, "two vectors on one CPU");
        f.msi("178", "3\n");
        check(f.lookup() == -1, "vectors on different CPUs: off");
    }
    {
        fixture f;
        f.msi("176", nullptr);
        check(f.lookup() == -1, "missing affinity file: off");
    }
    {
        fixture f;
        f.msi("176", "\n");
        check(f.lookup() == -1, "empty affinity list: off");
    }
}
#else
void check_lookup() {}
#endif

#if defined(__linux__) && !defined(__ANDROID__)
std::string read_first_line(const std::string & path) {
    std::ifstream f(path);
    std::string line;
    std::getline(f, line);
    return line;
}

// the CPU of a one-CPU set, -2 for any other set
int only_cpu(const cpu_set_t & set) {
    if (CPU_COUNT(&set) != 1) {
        return -2;
    }
    int cpu = 0;
    while (!CPU_ISSET(cpu, &set)) {
        ++cpu;
    }
    return cpu;
}

// the single CPU the named thread of this process may run on: -1 if there is no such thread, -2 if it may run on more
int pinned_cpu_of_thread(const char * name) {
    DIR * dir = opendir("/proc/self/task");
    check(dir != nullptr, "cannot list this process's threads");
    int cpu = -1;
    for (struct dirent * e = readdir(dir); e && cpu == -1; e = readdir(dir)) {
        if (e->d_name[0] < '0' || e->d_name[0] > '9' ||
            read_first_line(std::string("/proc/self/task/") + e->d_name + "/comm") != name) {
            continue;
        }
        cpu_set_t set;
        CPU_ZERO(&set);
        check(sched_getaffinity(atoi(e->d_name), sizeof(set), &set) == 0, "cannot read the keeper's affinity");
        cpu = only_cpu(set);
    }
    closedir(dir);
    return cpu;
}

constexpr const char * KEEPER_THREAD_NAME = "vk-irq-keeper";
constexpr int          KEEPER_BACKEND_ROUNDS = 2;

int count_threads_named(const char * name) {
    DIR * dir = opendir("/proc/self/task");
    check(dir != nullptr, "cannot list this process's threads");
    int count = 0;
    for (struct dirent * e = readdir(dir); e; e = readdir(dir)) {
        count += e->d_name[0] >= '0' && e->d_name[0] <= '9' &&
                 read_first_line(std::string("/proc/self/task/") + e->d_name + "/comm") == name;
    }
    closedir(dir);
    return count;
}

// one small graph through the backend, so the host waits on the device once
void compute_once(ggml_backend_t backend) {
    constexpr int64_t N = 1024;
    ggml_init_params ip = { ggml_tensor_overhead() * 4 + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    ggml_tensor * a = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N);
    ggml_tensor * b = ggml_add(ctx, a, a);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, b);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    check(buf != nullptr, "cannot allocate the test tensors");
    std::vector<float> x(N, 1.0f);
    ggml_backend_tensor_set(a, x.data(), 0, ggml_nbytes(a));
    check(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS, "graph compute failed");
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
}

// A short graph must complete with the keeper pinned, but need not wake it before the wait ends. The device owns the
// keeper until the device is destroyed (unload or exit), so backends on it reuse the one thread.
void check_keeper_thread() {
    setenv("GGML_VK_IRQ_KEEPER", "1", 1);
    ggml_backend_load_all();
    ggml_backend_reg_t reg = ggml_backend_reg_by_name("Vulkan");
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) == 0) {
        std::puts("Vulkan runtime unavailable; helper tests only");
        return;
    }
    ggml_backend_dev_t dev = ggml_backend_reg_dev_get(reg, 0);
    ggml_backend_dev_props props;
    ggml_backend_dev_get_props(dev, &props);
    const int irq_cpu = props.device_id ? ggml_vk_irq_cpu("/sys", "/proc", props.device_id) : -1;
    if (irq_cpu < 0) {
        std::puts("no single readable interrupt CPU for Vulkan device 0; helper tests only");
        return;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    check(backend != nullptr, "cannot init Vulkan device 0");
    const int cpu = pinned_cpu_of_thread(KEEPER_THREAD_NAME);
    compute_once(backend);
    ggml_backend_free(backend);
    check(cpu != -1, "no keeper thread with GGML_VK_IRQ_KEEPER=1");
    check(cpu == irq_cpu, "the keeper thread is not pinned to the interrupt CPU");
    std::printf("keeper thread pinned to CPU %d\n", cpu);
    for (int round = 0; round < KEEPER_BACKEND_ROUNDS; ++round) {
        ggml_backend_t again = ggml_backend_dev_init(dev, nullptr);
        check(again != nullptr, "cannot init Vulkan device 0 again");
        compute_once(again);
        check(count_threads_named(KEEPER_THREAD_NAME) == 1, "a new backend started a second keeper thread");
        check(pinned_cpu_of_thread(KEEPER_THREAD_NAME) == irq_cpu, "the device keeper moved off the interrupt CPU");
        ggml_backend_free(again);
        check(count_threads_named(KEEPER_THREAD_NAME) == 1, "freeing a backend stopped the device's keeper");
    }
}
#else
void check_keeper_thread() {
    std::puts("not desktop Linux; helper tests only");
}
#endif

}

int main() try {
    check_cpu_lists();
    check_default_rule();
    check_busy_rule();
    check_controlled_wait();
    check_stop_joins();
    check_lookup();
    check_keeper_thread();
    std::puts("test-vulkan-irq-keeper: all checks passed");
    return 0;
} catch (const std::exception & error) {
    std::fprintf(stderr, "FAIL: %s\n", error.what());
    return 1;
}
