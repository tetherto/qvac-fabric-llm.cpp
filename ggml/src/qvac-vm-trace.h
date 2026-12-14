#pragma once

#include <cerrno>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#ifdef __APPLE__
#include <algorithm>
#include <mach/mach.h>
#include <mach/vm_statistics.h>
#include <malloc/malloc.h>
#include <os/log.h>
#include <sys/resource.h>
#endif

static inline bool qvac_vm_trace_enabled() {
    const char * enabled = std::getenv("QVAC_VM_TRACE");
    return enabled && std::strcmp(enabled, "1") == 0;
}

template <typename Log>
static void qvac_vm_trace(Log log, const char * event, const void * owner, size_t bytes, uintptr_t address,
                          int error = 0, size_t graph_nodes = 0, bool scan = false) {
    const int saved_errno = errno;
    char record[1024];
#ifdef __APPLE__
    auto task = mach_task_self();
    task_vm_info_data_t vm{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    const bool have_vm = task_info(task, TASK_VM_INFO, reinterpret_cast<task_info_t>(&vm), &count) == KERN_SUCCESS;
    malloc_statistics_t zone{};
    malloc_zone_statistics(malloc_default_zone(), &zone);
    struct rlimit as{}, data{};
    const bool have_as = getrlimit(RLIMIT_AS, &as) == 0;
    const bool have_data = getrlimit(RLIMIT_DATA, &data) == 0;
    vm_address_t region = address;
    vm_size_t region_bytes = 0;
    natural_t depth = 0;
    vm_region_submap_info_data_64_t info{};
    count = VM_REGION_SUBMAP_INFO_COUNT_64;
    const bool address_mapped = address && vm_region_recurse_64(task, &region, &region_bytes, &depth,
        reinterpret_cast<vm_region_recurse_info_t>(&info), &count) == KERN_SUCCESS &&
        region <= address && address - region < region_bytes;

    // A map census records observed holes, not the kernel's eligible range for a particular allocation.
    vm_address_t examined_end = 0;
    uint64_t largest_gap = 0, malloc_large_bytes = 0, external_bytes = 0;
    unsigned entries = 0;
    kern_return_t scan_status = KERN_SUCCESS;
    if (scan) {
        vm_address_t next = 0;
        depth = 0;
        for (; entries < 16384;) {
            vm_size_t length = 0;
            count = VM_REGION_SUBMAP_INFO_COUNT_64;
            scan_status = vm_region_recurse_64(task, &next, &length, &depth,
                reinterpret_cast<vm_region_recurse_info_t>(&info), &count);
            if (scan_status != KERN_SUCCESS || !length || next + length <= next) {
                break;
            }
            if (info.is_submap) {
                if (++depth > 32) {
                    break;
                }
                continue;
            }
            if (examined_end && next > examined_end) {
                largest_gap = std::max(largest_gap, uint64_t(next - examined_end));
            }
            examined_end = next + length;
            next = examined_end;
            ++entries;
            if (info.user_tag == VM_MEMORY_MALLOC_LARGE || info.user_tag == VM_MEMORY_MALLOC_HUGE) {
                malloc_large_bytes += length;
            }
            if (info.external_pager) {
                external_bytes += length;
            }
        }
    }
    std::snprintf(record, sizeof(record),
        "QVAC_VM_TRACE event=%s owner=%p bytes=%zu addr=%#llx errno=%d graph_nodes=%zu "
        "vm_ok=%d va=%llu resident=%llu footprint=%llu regions=%d as_limit=%llu data_limit=%llu "
        "zone_reserved=%llu zone_in_use=%llu address_mapped=%d address_region_bytes=%llu scanned=%u "
        "scan_status=%d largest_internal_gap=%llu malloc_large_bytes=%llu external_bytes=%llu",
        event, owner, bytes, (unsigned long long) address, error, graph_nodes, have_vm,
        (unsigned long long) vm.virtual_size, (unsigned long long) vm.resident_size,
        (unsigned long long) vm.phys_footprint, vm.region_count,
        have_as ? (unsigned long long) as.rlim_cur : 0ULL, have_data ? (unsigned long long) data.rlim_cur : 0ULL,
        (unsigned long long) zone.size_allocated, (unsigned long long) zone.size_in_use, address_mapped,
        address_mapped ? (unsigned long long) region_bytes : 0ULL, entries, scan_status,
        (unsigned long long) largest_gap, (unsigned long long) malloc_large_bytes, (unsigned long long) external_bytes);
    os_log_error(OS_LOG_DEFAULT, "%{public}s", record);
#else
    (void) scan;
    std::snprintf(record, sizeof(record), "QVAC_VM_TRACE event=%s owner=%p bytes=%zu addr=%#llx errno=%d graph_nodes=%zu",
        event, owner, bytes, (unsigned long long) address, error, graph_nodes);
#endif
    log(record);
    errno = saved_errno;
}
