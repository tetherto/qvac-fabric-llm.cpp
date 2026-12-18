#pragma once
#include <stdint.h>
#include <AEEStdDef.h>
#include <AEEStdErr.h>
#ifdef __hexagon__
typedef uint64_t remote_handle64;
#else
#include <remote.h>
#endif
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { uint32_t events[8]; } htp_iface_pmu_conf;
int htp_iface_open(const char *, remote_handle64 *);
int htp_iface_close(remote_handle64);
int htp_iface_start(remote_handle64,uint32_t,uint64_t,uint32_t,uint32_t,uint64_t,uint64_t,uint32_t);
int htp_iface_stop(remote_handle64);
int htp_iface_mmap(remote_handle64,uint32_t,uint64_t);
int htp_iface_munmap(remote_handle64,uint32_t);
int htp_iface_etm(remote_handle64,uint32_t);
int htp_iface_profiler(remote_handle64,uint32_t,const htp_iface_pmu_conf *);
int htp_iface_hwinfo(remote_handle64,uint32_t *,uint32_t *,uint32_t *,unsigned long long *);
#ifdef __cplusplus
}
#endif
