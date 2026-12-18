#pragma once
// Freestanding cDSP interface. Only firmware symbols are
// imported. No compiler sysroot, startup objects, QAIC or static archives.
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <stdarg.h>
#include <limits.h>
#include <AEEStdDef.h>
#include <AEEStdErr.h>
#include "htp_iface.h"
typedef struct dsp_file FILE;
typedef unsigned char boolean;
typedef uint32_t uint32;
enum {TRUE=1,FALSE=0};
#define FARF(level,...) ((void)0)
#define assert(test) ((void)0)
#define memcpy __builtin_memcpy
#define memset __builtin_memset
#define memmove __builtin_memmove
#define INFINITY (__builtin_inff())
#define NAN (__builtin_nanf(""))
#define signbit __builtin_signbit
float frexpf(float,int *);
#define fabsf __builtin_fabsf
#define isfinite __builtin_isfinite
#define isnan __builtin_isnan
#define isinf __builtin_isinf
#define abs __builtin_abs
float sqrtf(float),ceilf(float),floorf(float),sinf(float),cosf(float),expf(float),logf(float),powf(float,float),ldexpf(float,int);
int snprintf(char*,size_t,const char*,...),vsnprintf(char*,size_t,const char*,va_list);
size_t strlcpy(char*,const char*,size_t);
_Noreturn void abort(void);
void *calloc(size_t,size_t),*memalign(size_t,size_t),*malloc(size_t);
void free(void *);
typedef uint32_t qurt_addr_t;
typedef int qurt_thread_t;
typedef struct {
    char name[16];
    uint16_t reserved, priority;
    uint8_t flags, affinity;
    uint16_t mask;
    uint32_t size;
    void *base;
    uint32_t extra;
} qurt_thread_attr_t;
_Static_assert(sizeof(qurt_thread_attr_t)==36,"QuRT thread ABI");
static inline void qurt_thread_attr_init(qurt_thread_attr_t *t){
    *t=(qurt_thread_attr_t){.priority=200,.affinity=255,.mask=65534};
}
#define qurt_thread_attr_set_name(t,s) ((void)strlcpy((t)->name,(s),sizeof((t)->name)))
#define qurt_thread_attr_set_priority(t,p) ((t)->priority=(p))
#define qurt_thread_attr_set_stack_addr(t,p) ((t)->base=(p))
#define qurt_thread_attr_set_stack_size(t,s) ((t)->size=(s))
int qurt_thread_create(int *,const qurt_thread_attr_t *,void (*)(void *),void *);
int qurt_thread_join(int,int*);
int qurt_thread_get_id(void),qurt_thread_get_priority(int);
int qurt_futex_wait(volatile void *,unsigned),qurt_futex_wake(volatile void *,int);
int qurt_mem_cache_clean(unsigned,unsigned,unsigned,unsigned);
int qurt_hvx_unlock(void),qurt_hvx_get_units(void);
void qurt_sleep(unsigned);
typedef struct {uint32_t max_hthreads; uint32_t reserved[3];} qurt_sysenv_max_hthreads_t;
int qurt_sysenv_get_max_hw_threads(qurt_sysenv_max_hthreads_t*);
enum {QURT_LOWEST_PRIO=255,QURT_MEM_CACHE_FLUSH_INVALIDATE_ALL=4,QURT_MEM_DCACHE=1};
void *HAP_mmap(void*,int,unsigned,unsigned,int,int);
int HAP_munmap(void*,int);
void *HAP_mmap2(void*,size_t,unsigned,unsigned,int,int32_t);
int HAP_munmap2(void*,size_t);
enum { HAP_PROT_READ=1,HAP_PROT_WRITE=2 };
static inline uint64_t HAP_perf_get_qtimer_count(void) {
    uint64_t t;
    __asm__ volatile("%0 = c31:30" : "=r"(t)::"memory");
    return t;
}
uint64_t HAP_perf_qtimer_count_to_us(uint64_t);
typedef struct {uint64_t opaque[20];} compute_res_attr_t;
typedef struct {uint64_t opaque[16];} compute_res_vtcm_page_t;
#define RES_FN(ret,name,...) extern ret HAP_compute_res_##name(__VA_ARGS__) __asm__("compute_resource_" #name)
int compute_resource_attr_init(void *);
int compute_resource_attr_init_v2(void *,unsigned,unsigned) __attribute__((weak));
static inline int HAP_compute_res_attr_init(compute_res_attr_t *a){
    if(compute_resource_attr_init_v2 && !compute_resource_attr_init_v2(a,sizeof(*a),0x300)) return 0;
    return compute_resource_attr_init(a);
}
RES_FN(int,attr_set_serialize,void*,int);
RES_FN(int,attr_set_cache_mode,void*,int);
RES_FN(int,attr_set_vtcm_param_v2,void*,unsigned,unsigned,unsigned);
RES_FN(int,attr_set_hmx_param,void*,int) __attribute__((weak));
RES_FN(int,attr_set_release_callback,void*,int (*)(unsigned,void*),void*);
RES_FN(int,attr_get_vtcm_ptr_v2,void*,void**,unsigned*);
RES_FN(unsigned,acquire,void*,unsigned);
RES_FN(int,release,unsigned);
RES_FN(int,acquire_cached,unsigned,unsigned);
RES_FN(int,release_cached,unsigned);
// These optional services depend on the firmware image, even for the same ISA.
int compute_resource_update_priority(unsigned, int) __attribute__((weak));
static inline int HAP_compute_res_update_priority(unsigned ctx, int priority) {
    return compute_resource_update_priority ? compute_resource_update_priority(ctx, priority) : AEE_EUNSUPPORTEDAPI;
}
RES_FN(int,query_VTCM,unsigned,unsigned*,void*,unsigned*,void*);
RES_FN(void,hmx_lock,unsigned) __attribute__((weak));
RES_FN(void,hmx_unlock,unsigned) __attribute__((weak));
#undef RES_FN
// Power vote layout matches the 120-byte request passed to HAP_power_set.
typedef struct {uint8_t min_corner,max_corner,target_corner,pad; uint32_t reserved[3];} corners;
typedef struct {
    uint64_t type;
    union {
        uint64_t storage[14];
        uint32_t apptype;
        struct {uint8_t power_up;} hvx, hmx;
        struct {uint8_t set_power,power_up,set_clock,pad; uint16_t target_corner,min_corner,max_corner,perf_mode;} hmx_v2;
        struct {
            uint8_t set_dcvs_enable,dcvs_enable,pad[6];
            uint32_t set_bus_params;
            corners bus_params;
            uint32_t set_core_params;
            corners core_params;
            uint8_t reserved[28],set_sleep_disable,sleep_disable;
        } dcvs_v3;
    };
} HAP_power_request_t;
_Static_assert(sizeof(HAP_power_request_t)==120 && offsetof(HAP_power_request_t,dcvs_v3.sleep_disable)==85,"power ABI");
enum {HAP_power_set_apptype=3,HAP_POWER_COMPUTE_CLIENT_CLASS=4,HAP_power_set_HVX=2,HAP_power_set_DCVS_v3=12,
    HAP_power_set_HMX=13,HAP_power_set_HMX_v2=14,HAP_CLK_PERF_HIGH=0,
    HAP_DCVS_VCORNER_SVS2=1,HAP_DCVS_VCORNER_SVS=2,HAP_DCVS_VCORNER_SVS_PLUS=3,
    HAP_DCVS_VCORNER_NOM=4,HAP_DCVS_VCORNER_NOM_PLUS=5,HAP_DCVS_VCORNER_TURBO=6,
    HAP_DCVS_VCORNER_TURBO_PLUS=7,HAP_DCVS_VCORNER_MAX=255,
    HAP_DCVS_EXP_VCORNER_MIN_SVS=304,HAP_DCVS_EXP_VCORNER_SVS=384,HAP_DCVS_EXP_VCORNER_SVS_L2=480,
    HAP_DCVS_EXP_VCORNER_NOM=512,HAP_DCVS_EXP_VCORNER_NOM_L1=576,HAP_DCVS_EXP_VCORNER_TUR_L2=688,
    HAP_DCVS_EXP_VCORNER_MAX=65535};
int HAP_power_set(void *,void*);
int HAP_set_dcvs_v3_protected_bus_corners(void*,int) __asm__("sysmon_set_dcvs_v3_protected_bus_corners");
void HAP_setFARFRuntimeLoggingParams(unsigned,void*,unsigned);
int __HAP_user_etm_enable(void) __attribute__((weak));
int __HAP_user_etm_disable(void) __attribute__((weak));
static inline int HAP_user_etm_enable(void) {
    return __HAP_user_etm_enable ? __HAP_user_etm_enable() : AEE_EVERSIONNOTSUPPORT;
}
static inline int HAP_user_etm_disable(void) {
    return __HAP_user_etm_disable ? __HAP_user_etm_disable() : AEE_EVERSIONNOTSUPPORT;
}
int qurt_pmu_enable(int);
int qurt_pmu_set(unsigned,unsigned);
enum {QURT_PMUCFG=4,QURT_PMUEVTCFG=5,QURT_PMUEVTCFG1=10};
#define qurt_pmu_get(reg) __extension__ ({unsigned v; __asm__ volatile("%0 = " reg:"=r"(v)); v;})
#define QURT_PMUCNT0 "upmucnt0"
#define QURT_PMUCNT1 "upmucnt1"
#define QURT_PMUCNT2 "upmucnt2"
#define QURT_PMUCNT3 "upmucnt3"
#define QURT_PMUCNT4 "upmucnt4"
#define QURT_PMUCNT5 "upmucnt5"
#define QURT_PMUCNT6 "upmucnt6"
#define QURT_PMUCNT7 "upmucnt7"
